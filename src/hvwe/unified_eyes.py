"""HVWE v0.3.0 — Unified 3D Eyes engine (pure CPU, zero per-class/scene hardcodes).

Architecture principles:
  1. Single universal loop & minimal config (`UnifiedEyesConfig`) — no scene-specific
     modes or per-class if-hacks.
  2. 3D WorldMap is primary; video frames refine it. Confirmed objects persist across
     brief occlusions and out-of-view transitions without single-frame jumps or dropouts.
  3. Universal probabilistic multi-frame confirmation gate: detections must pass
     positive metric geometry + `canonical_priors.metric_plausibility`, 3D spatial
     consistency across multiple frames, and Bayesian confirmation probability before
     entering the confirmed WorldMap or RightHemisphere.
  4. Always-on world-frame 3D structural occupancy & free-space layer (`StructuralMap`)
     so empty environments (e.g. an empty corridor with 0 objects) still build readable
     3D wall/floor/passage geometry.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .anomaly_gate import aabb_iou_3d, is_same_3d_object
from .canonical_priors import (
    characteristic_size_m,
    lookup_class_prior,
    metric_plausibility,
    normalize_class_label,
)
from .contracts import PolarUncertainty, SensoryPulse
from .ego_motion import SceneStabilizer
from .staticness import SPRT_UP, StaticnessModel, phys_max, speed_llr
from .world_map import StructuralMap


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return math.log(p / (1.0 - p))


def _yaw_from_r2(R: np.ndarray) -> float:
    return float(math.atan2(float(R[1, 0]), float(R[0, 0])))


@dataclass
class UnifiedEyesConfig:
    """Minimal unified configuration for HVWE v0.3.0 3D Eyes."""

    fps: float = 5.0
    fov_deg: float = 70.0
    voxel_size_m: float = 0.20
    confirm_frames: int = 3
    confirm_prob: float = 0.65
    min_det_conf: float = 0.25
    max_miss_in_view: int = 10
    ghost_sigma_max: float = 3.0
    assoc_dist_m: float = 1.20
    assoc_iou_3d: float = 0.15
    plausibility_min: float = 0.20
    max_depth_m: float = 40.0
    cam_height_m: float = 1.50
    cam_height_bounds: Tuple[float, float] = (0.40, 3.00)
    max_cam_speed_mps: float = 6.0
    max_cam_yaw_rad_s: float = 2.5
    min_struct_hits: int = 2
    reliable_frustum_range_m: float = 12.0
    moving_out_of_view_horizon_s: float = 20.0
    enable_depth_scale_calib: bool = True
    depth_scale_bounds: Tuple[float, float] = (0.30, 1.50)
    depth_scale_min_samples: int = 3
    depth_scale_min_conf: float = 0.40
    depth_scale_deadband: Tuple[float, float] = (0.65, 1.60)
    depth_scale_ema: float = 0.25


@dataclass
class Detection3D:
    """Single 3D-lifted observation in camera coordinates (x right, y up, z forward)."""

    label: str
    center_cam: np.ndarray
    half_extents: np.ndarray
    confidence: float
    track_hint: Optional[int] = None
    uncertainty_m: float = 0.25
    essence_vector: Optional[np.ndarray] = None
    bbox_2d: Optional[Tuple[float, float, float, float]] = None


@dataclass
class FramePacket:
    """Sensor-agnostic frame packet fed into UnifiedEyes.step()."""

    timestamp: float
    detections: List[Detection3D] = field(default_factory=list)
    surface_points_cam: Optional[np.ndarray] = None
    surface_labels: Optional[Sequence[Optional[str]]] = None
    bg_flow: Optional[tuple] = None
    camera_pose_world: Optional[Tuple[np.ndarray, np.ndarray]] = None
    is_blur: bool = False


class _Kalman3D:
    """Lightweight 6-state constant-velocity 3D Kalman filter (x, y, z, vx, vy, vz)."""

    __slots__ = ("x", "P")

    def __init__(self, pos: np.ndarray, pos_sigma: float = 0.30) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        self.x = np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0], dtype=np.float64)
        s2 = max(0.04, float(pos_sigma)) ** 2
        self.P = np.diag([s2, s2, s2, 0.5, 0.25, 0.5]).astype(np.float64)

    def predict(self, dt: float, q_acc: float = 1.0) -> np.ndarray:
        dt = max(0.0, float(dt))
        if dt <= 1e-6:
            return self.x[:3].copy()
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        dt2 = dt * dt
        dt3 = dt2 * dt
        Q = np.zeros((6, 6), dtype=np.float64)
        for i, j in ((0, 3), (1, 4), (2, 5)):
            q = q_acc * (0.25 if i == 1 else 1.0)
            Q[i, i] = q * dt3 / 3.0
            Q[i, j] = Q[j, i] = q * dt2 / 2.0
            Q[j, j] = q * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:3].copy()

    def update(self, z_pos: np.ndarray, meas_sigma: float = 0.25) -> np.ndarray:
        z = np.asarray(z_pos, dtype=np.float64).reshape(3)
        r2 = max(0.04, float(meas_sigma)) ** 2
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        innov = z - self.x[:3]
        S = self.P[:3, :3] + r2 * np.eye(3, dtype=np.float64)
        K = self.P[:, :3] @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        I_KH = np.eye(6, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + r2 * (K @ K.T)
        return innov

    def reset_pos(self, pos: np.ndarray, meas_sigma: float = 0.25) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        s2 = max(0.04, float(meas_sigma)) ** 2
        self.x[:3] = p
        self.x[3:] = 0.0
        self.P = np.diag([s2, s2, s2, 0.5, 0.25, 0.5]).astype(np.float64)

    @property
    def pos(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:].copy()

    @property
    def pos_sigma(self) -> float:
        return float(math.sqrt(max(float(self.P[0, 0]), float(self.P[2, 2]), 1e-6)))

    @property
    def vel_sigma(self) -> float:
        return float(math.sqrt(max(float(self.P[3, 3]), float(self.P[5, 5]), 1e-6)))


@dataclass
class WorldObjectTrack:
    """Single 3D object entity owned by the primary WorldMap."""

    obj_id: int
    kf: _Kalman3D
    half_extents: np.ndarray
    label_votes: Dict[str, float]
    confirm_lo: float
    static_lo: float
    t_born: float
    t_last_seen: float
    t_last_step: float
    hits: int = 1
    confirmed: bool = False
    consecutive_misses: int = 0
    contradicted_misses: int = 0
    in_view: bool = True
    confidence_ema: float = 0.5
    plausibility_ema: float = 0.75
    essence_vector: Optional[np.ndarray] = None
    track_hints: Set[int] = field(default_factory=set)
    residuals: Deque[float] = field(default_factory=lambda: deque(maxlen=12))
    pos_history: Deque[Tuple[float, np.ndarray]] = field(default_factory=lambda: deque(maxlen=15))
    pending_anomalies: List[Tuple[float, np.ndarray, float]] = field(default_factory=list)
    last_predicted_flag: int = 0

    @property
    def label(self) -> str:
        if not self.label_votes:
            return "object"
        return max(self.label_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def confirm_prob(self) -> float:
        return _sigmoid(self.confirm_lo)

    @property
    def net_speed_xz(self) -> float:
        """Net ground-plane speed over the observation window (robust against oscillatory jitter)."""
        n = len(self.pos_history)
        if n < 3:
            return 0.0
        t0 = float(self.pos_history[0][0])
        t1 = float(self.pos_history[-1][0])
        span = t1 - t0
        if span < 0.35:
            return 0.0
        if n >= 4:
            p0 = 0.5 * (self.pos_history[0][1] + self.pos_history[1][1])
            p1 = 0.5 * (self.pos_history[-2][1] + self.pos_history[-1][1])
        else:
            p0 = self.pos_history[0][1]
            p1 = self.pos_history[-1][1]
        return float(math.hypot(float(p1[0] - p0[0]), float(p1[2] - p0[2])) / span)

    @property
    def history_span_s(self) -> float:
        if len(self.pos_history) < 2:
            return 0.0
        return max(0.0, float(self.pos_history[-1][0] - self.pos_history[0][0]))

    @property
    def is_static(self) -> bool:
        if self.hits >= 3 and self.static_lo >= SPRT_UP:
            return True
        if self.hits >= 4 and self.static_lo > 0.0:
            v_xz = math.hypot(float(self.kf.x[3]), float(self.kf.x[5]))
            if v_xz < 0.35:
                return True
        if self.hits >= 3 and self.history_span_s >= 0.35 and self.net_speed_xz < 0.25 and self.static_lo > -1.5:
            v_xz = math.hypot(float(self.kf.x[3]), float(self.kf.x[5]))
            if v_xz < 0.45:
                return True
        return False


class UnifiedEyes:
    """Unified HVWE v0.3.0 3D-eyes perception & world-mapping loop.

    Pure CPU (numpy-only). Can be driven either directly by synthetic `FramePacket`s
    in unit tests or by GPU perception adapters in `eyes_runner.py`.
    """

    def __init__(
        self,
        config: Optional[UnifiedEyesConfig] = None,
        hemisphere: Optional[Any] = None,
        staticness_model: Optional[StaticnessModel] = None,
    ) -> None:
        self.cfg = config or UnifiedEyesConfig()
        self.hemisphere = hemisphere
        self.staticness = staticness_model or StaticnessModel()
        fov_half_tan = math.tan(math.radians(self.cfg.fov_deg) * 0.5)
        self.stabilizer = SceneStabilizer(
            model=self.staticness,
            fov_half_tan=fov_half_tan,
            ghost_sigma_max=self.cfg.ghost_sigma_max,
        )
        self.stabilizer.confirm_n = max(1, int(self.cfg.confirm_frames))
        self.structure = StructuralMap(
            voxel_size_m=self.cfg.voxel_size_m,
            min_hits=self.cfg.min_struct_hits,
        )

        self.cam_R: np.ndarray = np.eye(2, dtype=np.float64)
        self.cam_T: np.ndarray = np.zeros(2, dtype=np.float64)
        self.cam_h: float = float(self.cfg.cam_height_m)
        self.cam_R3: Optional[np.ndarray] = None
        self.cam_T3: Optional[np.ndarray] = None
        self.fov_half_tan: float = fov_half_tan

        self.tracks: Dict[int, WorldObjectTrack] = {}
        self.retired_objects: List[Dict[str, Any]] = []
        self.camera_trajectory: List[Tuple[float, float, float, float, float]] = []
        self._next_obj_id: int = 1
        self._t_prev: Optional[float] = None
        self._last_pose_jump_rejected: bool = False
        self._cam_jitter_m: float = 0.0
        self._prev_cam_vel: np.ndarray = np.zeros(2, dtype=np.float64)
        self.depth_scale_factor: float = 1.0
        self._depth_scale_samples: Deque[float] = deque(maxlen=40)
        self._scale_initialized: bool = False
        self.depth_scale_history: List[Tuple[float, float]] = []

        self.stats: Dict[str, int] = {
            "frames": 0,
            "blinks": 0,
            "raw_detections": 0,
            "rejected_low_conf": 0,
            "rejected_implausible": 0,
            "rejected_depth": 0,
            "intra_frame_dedup": 0,
            "tracks_deduped": 0,
            "pose_jumps_rejected": 0,
            "tentative_created": 0,
            "tentative_rejected": 0,
            "confirmed_promoted": 0,
            "glitches_rejected": 0,
            "surprises_accepted": 0,
            "tracker_switches_absorbed": 0,
            "confirmed_retired": 0,
        }

    # ------------------------------------------------------------------ pose & geometry
    def _update_camera_pose(self, packet: FramePacket, dt: float) -> None:
        prev_R = self.cam_R.copy()
        prev_T = self.cam_T.copy()
        self._last_pose_jump_rejected = False
        if packet.camera_pose_world is not None:
            R_in, T_in = packet.camera_pose_world
            R_arr = np.asarray(R_in, dtype=np.float64)
            T_arr = np.asarray(T_in, dtype=np.float64).reshape(-1)
            if R_arr.shape == (3, 3) and T_arr.size >= 3:
                self.cam_R3 = R_arr.copy()
                self.cam_T3 = T_arr[:3].copy()
                # Extract XZ yaw matrix (camera x,z -> world x,z)
                fw = R_arr @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                n = math.hypot(float(fw[0]), float(fw[2])) or 1.0
                fx, fz = float(fw[0]) / n, float(fw[2]) / n
                self.cam_R = np.array([[fz, fx], [-fx, fz]], dtype=np.float64)
                self.cam_T = np.array([float(T_arr[0]), float(T_arr[2])], dtype=np.float64)
                self.cam_h = float(T_arr[1])
            elif R_arr.shape == (2, 2) and T_arr.size >= 2:
                self.cam_R3 = None
                self.cam_T3 = None
                self.cam_R = R_arr.copy()
                self.cam_T = T_arr[:2].copy()
                if T_arr.size >= 3:
                    self.cam_h = float(T_arr[2])
            self.stabilizer.pose_input = (self.cam_R.copy(), self.cam_T.copy())
            if packet.bg_flow is not None:
                self.stabilizer.process([], packet.timestamp, bg=packet.bg_flow)
            if self._t_prev is not None and dt > 1e-3:
                cur_vel = (self.cam_T - prev_T) / max(dt, 0.05)
                accel_jump = float(np.linalg.norm(cur_vel - self._prev_cam_vel)) * dt
                self._cam_jitter_m = 0.75 * self._cam_jitter_m + 0.25 * min(accel_jump, 1.5)
                self._prev_cam_vel = cur_vel
            return

        self.cam_R3 = None
        self.cam_T3 = None
        self.stabilizer.pose_input = None
        if packet.bg_flow is not None:
            bg_in = packet.bg_flow
            s = float(self.depth_scale_factor)
            if abs(s - 1.0) > 1e-4 and isinstance(bg_in, tuple) and len(bg_in) >= 3:
                try:
                    bg_in = (
                        np.asarray(bg_in[0], dtype=np.float64) * s,
                        np.asarray(bg_in[1], dtype=np.float64) * s,
                        np.asarray(bg_in[2], dtype=np.float64) * s,
                        *bg_in[3:],
                    )
                except Exception:
                    bg_in = packet.bg_flow
            # Let VectorMap + SceneStabilizer estimate drift-free camera pose from background flow
            # (with confirmed static tracks as additional anchors when present).
            anchor_pulses = []
            for tr in self.tracks.values():
                if not tr.confirmed or not tr.is_static or not tr.in_view:
                    continue
                c_pos = self.world_to_cam(tr.kf.pos)
                if c_pos[2] <= 0.3:
                    continue
                anchor_pulses.append(
                    SensoryPulse(
                        source_type_id=4,
                        external_ref=tr.obj_id,
                        timestamp=float(packet.timestamp),
                        coords=c_pos.astype(np.float32),
                        confidence=float(tr.confidence_ema),
                        frame_id="ego",
                        half_extents=tr.half_extents.astype(np.float32),
                        name=tr.label,
                    )
                )
            self.stabilizer.process(anchor_pulses, packet.timestamp, bg=bg_in)
            prop_R = self.stabilizer.R.copy()
            prop_T = self.stabilizer.T.copy()

            # Universal VO step-size gating: reject single-frame pose teleports (e.g. dark->bright transitions)
            step_dist = float(np.linalg.norm(prop_T - prev_T))
            step_yaw = abs(math.remainder(_yaw_from_r2(prop_R) - _yaw_from_r2(prev_R), 2.0 * math.pi))
            dt_eff = max(0.05, float(dt))
            max_trans = max(0.80, float(self.cfg.max_cam_speed_mps) * dt_eff)
            max_rot = max(0.35, float(self.cfg.max_cam_yaw_rad_s) * dt_eff)
            if self._t_prev is not None and (step_dist > max_trans or step_yaw > max_rot):
                self._last_pose_jump_rejected = True
                self.stats["pose_jumps_rejected"] += 1
                self.stabilizer.R = prev_R.copy()
                self.stabilizer.T = prev_T.copy()
                self.stabilizer.map.v *= 0.25
                self.stabilizer.last_trel *= 0.25
                self.cam_R = prev_R
                self.cam_T = prev_T
                self._cam_jitter_m = min(1.5, max(self._cam_jitter_m, 0.45))
                return

            self.cam_R = prop_R
            self.cam_T = prop_T
            if self._t_prev is not None:
                cur_vel = (self.cam_T - prev_T) / dt_eff
                accel_jump = float(np.linalg.norm(cur_vel - self._prev_cam_vel)) * dt_eff
                self._cam_jitter_m = 0.75 * self._cam_jitter_m + 0.25 * min(accel_jump, 1.5)
                self._prev_cam_vel = cur_vel

            h_lo, h_hi = float(self.cfg.cam_height_bounds[0]), float(self.cfg.cam_height_bounds[1])
            h_raw = None
            if self.stabilizer.map.H_now is not None and h_lo <= self.stabilizer.map.H_now <= h_hi:
                h_raw = float(self.stabilizer.map.H_now)
            elif self.stabilizer.map.H0 is not None and h_lo <= self.stabilizer.map.H0 <= h_hi:
                h_raw = float(self.stabilizer.map.H0)
            if h_raw is not None:
                self.cam_h = float(np.clip(0.85 * self.cam_h + 0.15 * h_raw, h_lo, h_hi))

    def cam_to_world(self, pts_cam: np.ndarray) -> np.ndarray:
        """Transform (..., 3) camera-frame points (x right, y up, z forward) to world (x, y up, z)."""
        arr = np.asarray(pts_cam, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr.reshape(-1, 3)
        if self.cam_R3 is not None and self.cam_T3 is not None:
            out = pts @ self.cam_R3.T + self.cam_T3[None, :]
        else:
            xz = pts[:, [0, 2]] @ self.cam_R.T + self.cam_T[None, :]
            y = pts[:, 1] + self.cam_h
            out = np.stack([xz[:, 0], y, xz[:, 1]], axis=1)
        return out[0] if single else out

    def world_to_cam(self, pos_world: np.ndarray) -> np.ndarray:
        """Transform a single world 3D point into camera coordinates (x right, y up, z forward)."""
        p = np.asarray(pos_world, dtype=np.float64).reshape(3)
        if self.cam_R3 is not None and self.cam_T3 is not None:
            return self.cam_R3.T @ (p - self.cam_T3)
        xz_c = (p[[0, 2]] - self.cam_T) @ self.cam_R
        return np.array([xz_c[0], p[1] - self.cam_h, xz_c[1]], dtype=np.float64)

    def _in_camera_view(self, pos_world: np.ndarray) -> bool:
        c = self.world_to_cam(pos_world)
        z = float(c[2])
        if z <= 0.35 or z >= self.cfg.max_depth_m * 0.95:
            return False
        return abs(float(c[0])) / z < self.fov_half_tan * 0.95

    def _in_reliable_frustum(self, pos_world: np.ndarray) -> bool:
        """Stricter frustum check (horizontal, vertical, and reliable depth range) for active free-space checks."""
        c = self.world_to_cam(pos_world)
        z = float(c[2])
        max_rel = min(float(self.cfg.reliable_frustum_range_m), float(self.cfg.max_depth_m) * 0.60)
        if z < 0.50 or z > max_rel:
            return False
        if abs(float(c[0])) / z >= self.fov_half_tan * 0.85:
            return False
        if abs(float(c[1])) / z >= self.fov_half_tan * 0.75:
            return False
        return True

    # ------------------------------------------------------------------ online depth-scale calibration
    def _update_depth_scale(self, packet: FramePacket, t: float) -> float:
        """Universal online depth-scale estimator from canonical object-size priors (pre-plausibility).

        Runs before size-based rejection to avoid circularity when monocular depth is systematically
        inflated (e.g. dark outdoor scenes). Uses a calibration deadband around 1.0 so well-calibrated
        sensors stay ~1.0 without chasing natural intra-class size variance.
        """
        if not self.cfg.enable_depth_scale_calib:
            return float(self.depth_scale_factor)

        s_lo, s_hi = float(self.cfg.depth_scale_bounds[0]), float(self.cfg.depth_scale_bounds[1])
        db_lo, db_hi = float(self.cfg.depth_scale_deadband[0]), float(self.cfg.depth_scale_deadband[1])
        alpha = float(np.clip(self.cfg.depth_scale_ema, 0.05, 1.0))

        # 1) Primary cue: raw macro-scale canonical object-size ratios (camera-height-agnostic)
        for det in packet.detections or ():
            conf = float(det.confidence)
            if not math.isfinite(conf) or conf < self.cfg.depth_scale_min_conf:
                continue
            c_cam = np.asarray(det.center_cam, dtype=np.float64).reshape(-1)
            he = np.asarray(det.half_extents, dtype=np.float64).reshape(-1)
            if c_cam.size < 3 or he.size < 3 or not (np.all(np.isfinite(c_cam[:3])) and np.all(np.isfinite(he[:3]))):
                continue
            z_raw = float(c_cam[2])
            if z_raw <= 0.30 or z_raw > self.cfg.max_depth_m * 1.5:
                continue
            dims = 2.0 * np.abs(he[:3])
            min_edge = float(np.min(dims))
            max_edge = float(np.max(dims))
            if min_edge < 0.03 or max_edge > 60.0 or (max_edge / max(min_edge, 1e-6)) > 15.0:
                continue
            prior = lookup_class_prior(det.label)
            if prior is None or prior.get("size_m") is None:
                continue
            prior_size = float(prior["size_m"])
            # Macro-scale canonical objects (>= 0.40 m) give high-SNR metric scale; skip tiny glare-prone items
            if prior_size < 0.40:
                continue
            raw_size = characteristic_size_m(dims)
            if raw_size <= 1e-6:
                continue
            ratio = prior_size / raw_size
            # Exclude extreme per-object misclassifications far outside plausible depth-scale drift
            if math.isfinite(ratio) and 0.22 <= ratio <= 2.20:
                self._depth_scale_samples.append(float(ratio))

        target: Optional[float] = None
        ema_w = alpha
        if len(self._depth_scale_samples) >= int(self.cfg.depth_scale_min_samples):
            arr = np.asarray(self._depth_scale_samples, dtype=np.float64)
            med = float(np.median(arr))
            inliers = arr[(arr >= med / 2.5) & (arr <= med * 2.5)]
            if inliers.size > 0:
                med = float(np.median(inliers))
            if db_lo <= med <= db_hi:
                target = 1.0
            else:
                target = float(np.clip(med, s_lo, s_hi))
        elif (
            packet.camera_pose_world is None
            and packet.surface_points_cam is not None
            and packet.surface_labels is not None
            and len(packet.surface_points_cam) > 0
        ):
            # Weak fallback when no object-size samples exist yet on an unposed ego-camera:
            # only cap extreme floor-height blowup strictly above configured cam_height_bounds[1]
            # (never assumes a fixed handheld height like 1.5 m).
            pts = np.asarray(packet.surface_points_cam, dtype=np.float64).reshape(-1, 3)
            floor_idx = [
                i for i, lbl in enumerate(packet.surface_labels)
                if lbl and str(lbl).strip().lower() in ("floor", "ground", "road", "sidewalk")
            ]
            if len(floor_idx) >= 10:
                fpts = pts[floor_idx]
                ok = np.all(np.isfinite(fpts), axis=1) & (fpts[:, 2] >= 0.5) & (fpts[:, 2] <= 15.0)
                if int(np.sum(ok)) >= 10:
                    h_raw = float(np.median(-fpts[ok, 1]))
                    h_max = float(self.cfg.cam_height_bounds[1])
                    if h_raw > h_max:
                        target = float(np.clip(h_max / h_raw, s_lo, 1.0))
                        ema_w = 0.5 * alpha

        if target is not None:
            if not self._scale_initialized and len(self._depth_scale_samples) >= int(self.cfg.depth_scale_min_samples):
                # Initial calibration lock-in: snap to robust median and rescale any early pre-calibration
                # structural voxels so ghost walls from warmup frames do not persist at uncalibrated depth.
                prev_s = float(self.depth_scale_factor)
                self.depth_scale_factor = float(np.clip(target, s_lo, s_hi))
                self._scale_initialized = True
                if self.structure.frames > 0 and prev_s > 1e-6 and abs(self.depth_scale_factor / prev_s - 1.0) > 0.05:
                    self.structure.rescale(self.depth_scale_factor / prev_s)
            else:
                self.depth_scale_factor = float(
                    np.clip((1.0 - ema_w) * self.depth_scale_factor + ema_w * target, s_lo, s_hi)
                )

        cur_s = round(float(self.depth_scale_factor), 4)
        if (
            not self.depth_scale_history
            or abs(cur_s - self.depth_scale_history[-1][1]) >= 0.005
            or (self.stats["frames"] % 10 == 0)
        ):
            self.depth_scale_history.append((round(float(t), 3), cur_s))
        return float(self.depth_scale_factor)

    @property
    def camera_pos_world(self) -> np.ndarray:
        if self.cam_T3 is not None:
            return self.cam_T3.copy()
        return np.array([self.cam_T[0], self.cam_h, self.cam_T[1]], dtype=np.float64)

    # ------------------------------------------------------------------ detection pre-filter
    def _prepare_detections(self, detections: Sequence[Detection3D]) -> List[Dict[str, Any]]:
        valid: List[Dict[str, Any]] = []
        s = float(self.depth_scale_factor)
        for det in detections or ():
            self.stats["raw_detections"] += 1
            conf = float(det.confidence)
            if not math.isfinite(conf) or conf < self.cfg.min_det_conf:
                self.stats["rejected_low_conf"] += 1
                continue
            c_cam = np.asarray(det.center_cam, dtype=np.float64).reshape(-1)
            he = np.asarray(det.half_extents, dtype=np.float64).reshape(-1)
            if c_cam.size < 3 or he.size < 3 or not (np.all(np.isfinite(c_cam[:3])) and np.all(np.isfinite(he[:3]))):
                self.stats["rejected_implausible"] += 1
                continue
            c_cam_s = c_cam[:3] * s
            he_s = np.abs(he[:3]) * s
            z = float(c_cam_s[2])
            if z <= 0.20 or z > self.cfg.max_depth_m:
                self.stats["rejected_depth"] += 1
                continue

            norm_label = normalize_class_label(det.label)
            size_xyz = 2.0 * he_s
            plaus = metric_plausibility(norm_label, size_xyz)
            if not plaus["plausible"] or float(plaus["score"]) < self.cfg.plausibility_min:
                self.stats["rejected_implausible"] += 1
                continue

            pos_w = self.cam_to_world(c_cam_s)
            raw_sig = float(det.uncertainty_m) if math.isfinite(float(det.uncertainty_m)) else 0.25
            sigma = max(0.08, raw_sig * s)
            valid.append({
                "label": norm_label,
                "pos_w": pos_w,
                "half_extents": he_s.astype(np.float64),
                "size_xyz": size_xyz,
                "confidence": float(np.clip(conf, 0.0, 1.0)),
                "plausibility": float(plaus["score"]),
                "quality": float(np.clip(conf, 0.0, 1.0)) * float(plaus["score"]),
                "sigma": sigma,
                "track_hint": None if det.track_hint is None else int(det.track_hint),
                "essence_vector": det.essence_vector,
            })

        if len(valid) <= 1:
            return valid

        # Intra-frame 3D geometric deduplication (class-agnostic, highest quality wins)
        valid.sort(key=lambda d: d["quality"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for item in valid:
            dup = False
            for ex in kept:
                rad = max(float(np.max(item["half_extents"])), float(np.max(ex["half_extents"])), 0.35)
                if is_same_3d_object(
                    item["pos_w"], item["size_xyz"],
                    ex["pos_w"], ex["size_xyz"],
                    dist_thresh=min(self.cfg.assoc_dist_m, 0.85 * rad + 0.20),
                    iou_thresh=self.cfg.assoc_iou_3d,
                ):
                    dup = True
                    self.stats["intra_frame_dedup"] += 1
                    break
            if not dup:
                kept.append(item)
        return kept

    # ------------------------------------------------------------------ 3D-primary matching & gating
    def _phys_limit(
        self,
        label: str,
        dt: float,
        pos_sigma: float,
        meas_sigma: float,
        vel_sigma: float = 0.5,
        after_gap: bool = False,
    ) -> float:
        ph = phys_max(label)
        vmax = ph[0] if ph is not None else 15.0
        amax = ph[1] if ph is not None else 15.0
        dt_eff = max(0.05, float(dt))
        if after_gap or dt_eff > 0.6:
            return vmax * dt_eff + 3.0 * math.hypot(pos_sigma, meas_sigma) + 0.40
        # Newtonian deviation from constant-velocity prediction x + v*dt: 0.5*a_max*dt^2 + 3*sigma
        sig_total = math.sqrt(pos_sigma ** 2 + (vel_sigma * dt_eff) ** 2 + meas_sigma ** 2)
        return 0.5 * amax * (dt_eff ** 2) + 3.0 * sig_total + 0.40

    def _associate(
        self,
        dets: List[Dict[str, Any]],
        t: float,
        dt: float,
    ) -> Tuple[Dict[int, int], List[int]]:
        """Geometry-first 3D association between incoming detections and primary WorldMap tracks.

        Confirmed tracks are prioritized over tentative tracks so persistent 3D objects
        absorb noisy tracker ID switches instead of spawning duplicate objects.
        """
        if not dets or not self.tracks:
            return {}, list(range(len(dets)))

        # Build candidate (cost, track_id, det_idx) pairs
        pairs: List[Tuple[float, int, int]] = []
        for oid, tr in self.tracks.items():
            pred_pos = tr.kf.pos
            tr_size = 2.0 * tr.half_extents
            tr_rad = float(np.max(tr.half_extents))
            tr_label = tr.label
            dt_since_seen = max(0.05, t - tr.t_last_seen)
            for di, det in enumerate(dets):
                d3 = float(np.linalg.norm(det["pos_w"] - pred_pos))
                iou = aabb_iou_3d(pred_pos, tr_size, det["pos_w"], det["size_xyz"])
                gate = max(
                    self.cfg.assoc_dist_m,
                    tr_rad + float(np.max(det["half_extents"])) + 0.35,
                    2.5 * math.hypot(tr.kf.pos_sigma, det["sigma"]),
                )
                # For moving confirmed objects, allow association up to their physical motion envelope
                if tr.confirmed and not tr.is_static:
                    ph = phys_max(tr_label)
                    vmax = ph[0] if ph is not None else 10.0
                    gate = max(gate, min(6.0, vmax * dt_since_seen + 0.6))
                # Also allow matching by track_hint for glitch inspection on confirmed tracks
                hint_match = (det["track_hint"] is not None and det["track_hint"] in tr.track_hints)
                if d3 > gate and iou < self.cfg.assoc_iou_3d and not (tr.confirmed and hint_match):
                    continue
                same_label = (det["label"] == tr_label)
                # Cost: 3D distance normalized by uncertainty, with small preference for
                # confirmed tracks, matching labels, and matching tracker hints.
                cost = d3 / max(0.25, math.hypot(tr.kf.pos_sigma, det["sigma"]))
                if iou >= self.cfg.assoc_iou_3d:
                    cost -= 1.2 * iou
                if same_label:
                    cost -= 0.40
                if hint_match:
                    cost -= 0.25
                if tr.confirmed:
                    cost -= 0.50
                pairs.append((cost, oid, di))

        pairs.sort(key=lambda item: item[0])
        matched_tracks: Dict[int, int] = {}
        used_dets: Set[int] = set()
        for _cost, oid, di in pairs:
            if oid in matched_tracks or di in used_dets:
                continue
            matched_tracks[oid] = di
            used_dets.add(di)
        unmatched = [i for i in range(len(dets)) if i not in used_dets]
        return matched_tracks, unmatched

    def _update_track(self, tr: WorldObjectTrack, det: Dict[str, Any], t: float) -> None:
        dt_seen = max(0.05, t - tr.t_last_seen)
        pred_pos = tr.kf.pos
        dist = float(np.linalg.norm(det["pos_w"] - pred_pos))
        phys_lim = self._phys_limit(
            tr.label, dt_seen, tr.kf.pos_sigma, det["sigma"],
            vel_sigma=tr.kf.vel_sigma, after_gap=(tr.consecutive_misses > 0),
        )

        # Physical speed / glitch gate: confirmed tracks never teleport on a single-frame spike
        if tr.confirmed and dist > phys_lim:
            self.stats["glitches_rejected"] += 1
            tr.pending_anomalies.append((t, det["pos_w"].copy(), det["sigma"]))
            tr.pending_anomalies = tr.pending_anomalies[-3:]
            # Accept surprise only if 2 consecutive anomalous observations are mutually consistent
            if len(tr.pending_anomalies) >= 2:
                (t1, p1, s1), (t2, p2, s2) = tr.pending_anomalies[-2], tr.pending_anomalies[-1]
                dt_a = max(0.05, t2 - t1)
                if float(np.linalg.norm(p2 - p1)) <= self._phys_limit(tr.label, dt_a, s1, s2):
                    self.stats["surprises_accepted"] += 1
                    tr.kf.reset_pos(p2, s2)
                    tr.pending_anomalies.clear()
                    tr.t_last_seen = t
                    tr.consecutive_misses = 0
                    tr.last_predicted_flag = 0
                    return
            # Otherwise reject glitch and keep track coasting on 3D prediction
            tr.last_predicted_flag = 1
            return

        # Tentative tracks must also be spatially coherent to accumulate confirmation evidence
        if not tr.confirmed and dist > max(self.cfg.assoc_dist_m, 3.0 * math.hypot(tr.kf.pos_sigma, det["sigma"])):
            return

        tr.pending_anomalies.clear()
        if det["track_hint"] is not None:
            if tr.track_hints and det["track_hint"] not in tr.track_hints:
                self.stats["tracker_switches_absorbed"] += 1
            tr.track_hints.add(det["track_hint"])

        eff_sigma = float(math.hypot(det["sigma"], self._cam_jitter_m))
        innov = tr.kf.update(det["pos_w"], eff_sigma)
        innov_norm = float(np.linalg.norm(innov))
        tr.residuals.append(innov_norm)
        tr.pos_history.append((t, det["pos_w"].copy()))

        # Robust EMA for 3D half-extents & metadata
        alpha_sz = 0.25 if tr.confirmed else 0.40
        tr.half_extents = (1.0 - alpha_sz) * tr.half_extents + alpha_sz * det["half_extents"]
        tr.confidence_ema = 0.7 * tr.confidence_ema + 0.3 * det["confidence"]
        tr.plausibility_ema = 0.7 * tr.plausibility_ema + 0.3 * det["plausibility"]
        if det["essence_vector"] is not None:
            tr.essence_vector = det["essence_vector"]

        tr.label_votes[det["label"]] = tr.label_votes.get(det["label"], 0.0) + det["quality"]
        tr.hits += 1
        tr.consecutive_misses = 0
        tr.contradicted_misses = 0
        tr.t_last_seen = t
        tr.in_view = True
        tr.last_predicted_flag = 0

        # Early velocity damping under camera jitter when static prior holds and net displacement is small
        if tr.hits <= 3 and tr.static_lo > 0.0:
            tr.kf.x[3:] *= 0.50

        # Staticness Bayesian update (ground-plane speed likelihood ratio, jitter & net-displacement aware)
        if tr.hits >= 3:
            vel = tr.kf.vel
            v_xz = math.hypot(float(vel[0]), float(vel[2]))
            v_net = tr.net_speed_xz
            if tr.history_span_s >= 0.40 and v_net < 0.35 and v_xz > 1e-6:
                scale_v = min(1.0, max(v_net, 0.35 * v_xz) / v_xz)
                vx_eff, vz_eff = float(vel[0]) * scale_v, float(vel[2]) * scale_v
            else:
                vx_eff, vz_eff = float(vel[0]), float(vel[2])
            eff_vel_sig = float(math.hypot(tr.kf.vel_sigma, self._cam_jitter_m / max(dt_seen, 0.1)))
            lr = float(np.clip(speed_llr(vx_eff, vz_eff, eff_vel_sig), -3.0, 3.0))
            tr.static_lo = float(np.clip(tr.static_lo + 0.45 * lr, -8.0, 8.0))
            if tr.is_static:
                # Damp residual velocity noise on confirmed static objects
                tr.kf.x[3:] *= 0.20
            elif tr.static_lo >= 0.0 and v_xz < 1.5 * eff_vel_sig and v_net < 0.35:
                # Suppress transient velocity blow-up when speed is within camera-jitter uncertainty
                tr.kf.x[3:] *= 0.35

        # Bayesian confirmation log-odds update (evidence weighted by quality * spatial coherence)
        spatial_coh = math.exp(-0.5 * (innov_norm / max(0.35, eff_sigma)) ** 2)
        p_ev = float(np.clip(0.50 + 0.42 * det["quality"] * spatial_coh, 0.52, 0.94))
        tr.confirm_lo = float(np.clip(tr.confirm_lo + _logit(p_ev), -6.0, 10.0))

        # Promotion check: tentative -> confirmed (re-verify track-level metric plausibility)
        if not tr.confirmed and tr.hits >= self.cfg.confirm_frames and tr.confirm_prob >= self.cfg.confirm_prob:
            med_res = float(np.median(tr.residuals)) if tr.residuals else 0.0
            res_cap = max(0.85, 2.5 * max(eff_sigma, 0.25))
            tr_plaus = metric_plausibility(tr.label, 2.0 * tr.half_extents)
            if med_res <= res_cap and tr_plaus["plausible"] and float(tr_plaus["score"]) >= self.cfg.plausibility_min:
                tr.confirmed = True
                self.stats["confirmed_promoted"] += 1

    def _create_tentative(self, det: Dict[str, Any], t: float) -> WorldObjectTrack:
        oid = self._next_obj_id
        self._next_obj_id += 1
        # Start below confirmation threshold so 1 single frame can never enter confirmed WorldMap
        # unless confirm_frames == 1 explicitly.
        init_p = float(np.clip(det["quality"], 0.05, 0.85))
        init_lo = _logit(init_p) - (1.6 if self.cfg.confirm_frames > 1 else 0.0)
        static_prior = float(det["confidence"]) * self.staticness.logodds(det["label"])
        tr = WorldObjectTrack(
            obj_id=oid,
            kf=_Kalman3D(det["pos_w"], det["sigma"]),
            half_extents=det["half_extents"].copy(),
            label_votes={det["label"]: det["quality"]},
            confirm_lo=float(init_lo),
            static_lo=static_prior,
            t_born=t,
            t_last_seen=t,
            t_last_step=t,
            hits=1,
            confirmed=False,
            consecutive_misses=0,
            in_view=True,
            confidence_ema=det["confidence"],
            plausibility_ema=det["plausibility"],
            essence_vector=det["essence_vector"],
            track_hints={det["track_hint"]} if det["track_hint"] is not None else set(),
        )
        tr.pos_history.append((t, det["pos_w"].copy()))
        if self.cfg.confirm_frames <= 1 and tr.confirm_prob >= self.cfg.confirm_prob:
            tr.confirmed = True
            self.stats["confirmed_promoted"] += 1
        self.tracks[oid] = tr
        self.stats["tentative_created"] += 1
        return tr

    def _handle_unmatched_tracks(self, matched_ids: Set[int], t: float) -> None:
        to_remove: List[int] = []
        for oid, tr in self.tracks.items():
            if oid in matched_ids:
                continue
            in_v = self._in_camera_view(tr.kf.pos)
            tr.in_view = in_v
            if not tr.confirmed:
                # Tentative candidate: drop fast if unobserved while in view (or stale out of view)
                tr.consecutive_misses += 1
                tr.confirm_lo -= 1.25 if in_v else 0.50
                if tr.consecutive_misses >= 2 or tr.confirm_lo < -3.0:
                    to_remove.append(oid)
                    self.stats["tentative_rejected"] += 1
                continue

            # Confirmed object: 3D map is primary!
            if in_v:
                tr.consecutive_misses += 1
                tr.last_predicted_flag = 1
                in_rel = self._in_reliable_frustum(tr.kf.pos)
                free_contradicted = in_rel and self.structure.is_free_at(
                    tr.kf.pos, radius_m=min(0.40, float(np.min(tr.half_extents)))
                )
                if free_contradicted:
                    tr.contradicted_misses += 1
                else:
                    tr.contradicted_misses = max(0, tr.contradicted_misses - 1)

                if tr.is_static:
                    # Confirmed static objects are NEVER retired on misses/occlusion alone;
                    # only if actively contradicted by observed free space inside reliable frustum.
                    if tr.contradicted_misses >= self.cfg.max_miss_in_view:
                        to_remove.append(oid)
                        self.stats["confirmed_retired"] += 1
                        self.retired_objects.append(self._serialize_track(tr))
                else:
                    # Moving confirmed object: retire on sustained free-space contradiction or
                    # sustained reliable-frustum absence with excessive uncertainty.
                    if tr.contradicted_misses >= self.cfg.max_miss_in_view or (
                        in_rel
                        and tr.consecutive_misses > self.cfg.max_miss_in_view
                        and tr.kf.pos_sigma > self.cfg.ghost_sigma_max
                    ):
                        to_remove.append(oid)
                        self.stats["confirmed_retired"] += 1
                        self.retired_objects.append(self._serialize_track(tr))
            else:
                # Out of view: confirmed static objects persist in the 3D WorldMap indefinitely!
                tr.last_predicted_flag = 2
                tr.contradicted_misses = 0
                if not tr.is_static:
                    dt_unseen = max(0.0, float(t) - float(tr.t_last_seen))
                    if (
                        dt_unseen >= float(self.cfg.moving_out_of_view_horizon_s)
                        and tr.kf.pos_sigma > self.cfg.ghost_sigma_max * 2.0
                    ):
                        to_remove.append(oid)
                        self.stats["confirmed_retired"] += 1
                        self.retired_objects.append(self._serialize_track(tr))

        for oid in to_remove:
            self.tracks.pop(oid, None)

    @staticmethod
    def _aabb_containment_3d(
        xyz_a: np.ndarray, size_a: np.ndarray, xyz_b: np.ndarray, size_b: np.ndarray
    ) -> float:
        """Intersection volume divided by the smaller AABB volume (in [0, 1])."""
        sa = np.maximum(np.asarray(size_a, dtype=np.float64), 0.0)
        sb = np.maximum(np.asarray(size_b, dtype=np.float64), 0.0)
        min_vol = min(float(np.prod(sa)), float(np.prod(sb)))
        if min_vol <= 1e-9:
            return 0.0
        lo = np.maximum(xyz_a - 0.5 * sa, xyz_b - 0.5 * sb)
        hi = np.minimum(xyz_a + 0.5 * sa, xyz_b + 0.5 * sb)
        inter = float(np.prod(np.maximum(0.0, hi - lo)))
        return float(inter / min_vol)

    def _deduplicate_tracks(self) -> None:
        """Universal cross-track 3D overlap deduplication (higher-evidence track wins)."""
        if len(self.tracks) <= 1:
            return
        ordered = sorted(
            self.tracks.values(),
            key=lambda tr: (int(tr.confirmed), tr.hits * tr.confidence_ema * tr.plausibility_ema, tr.confirm_prob),
            reverse=True,
        )
        kept: List[WorldObjectTrack] = []
        drop_ids: List[int] = []
        for cand in ordered:
            c_pos = cand.kf.pos
            c_size = 2.0 * cand.half_extents
            c_rad = float(np.max(cand.half_extents))
            c_vel = np.zeros(3) if cand.is_static else cand.kf.vel
            merged = False
            for keep in kept:
                k_pos = keep.kf.pos
                k_size = 2.0 * keep.half_extents
                k_rad = float(np.max(keep.half_extents))
                k_vel = np.zeros(3) if keep.is_static else keep.kf.vel
                # Never merge two tracks with clearly different motions
                if (not keep.is_static or not cand.is_static) and float(np.linalg.norm(k_vel - c_vel)) > 0.8:
                    continue
                iou = aabb_iou_3d(k_pos, k_size, c_pos, c_size)
                cont = self._aabb_containment_3d(k_pos, k_size, c_pos, c_size)
                dist = float(np.linalg.norm(k_pos - c_pos))
                if keep.confirmed and cand.confirmed:
                    # Distinct confirmed tracks must NOT merge under moderate depth noise or inflated sizes:
                    # require genuine volumetric overlap relative to position uncertainty or near-coincident centers.
                    comb_sig = math.hypot(keep.kf.pos_sigma, cand.kf.pos_sigma)
                    same_center = min(0.35, 0.30 * min(k_rad, c_rad) + 0.10)
                    should_merge = (
                        iou >= 0.45
                        or (cont >= 0.75 and dist <= max(0.50, 1.8 * comb_sig))
                        or dist <= same_center
                    )
                else:
                    close_lim = min(0.55, 0.55 * min(k_rad, c_rad) + 0.15)
                    should_merge = iou >= max(0.20, self.cfg.assoc_iou_3d) or cont >= 0.45 or dist <= close_lim
                if should_merge:
                    keep.track_hints.update(cand.track_hints)
                    drop_ids.append(cand.obj_id)
                    self.stats["tracks_deduped"] += 1
                    merged = True
                    break
            if not merged:
                kept.append(cand)
        for oid in drop_ids:
            self.tracks.pop(oid, None)

    # ------------------------------------------------------------------ main universal step
    def step(self, packet: FramePacket) -> Dict[str, Any]:
        """Execute ONE unified 3D-eyes cycle for the incoming frame packet."""
        t = float(packet.timestamp)
        dt = (1.0 / max(1.0, self.cfg.fps)) if self._t_prev is None else max(1e-3, t - self._t_prev)
        self.stats["frames"] += 1

        # 1. Predict primary 3D WorldMap forward before integrating new measurements
        for tr in self.tracks.values():
            d_tr = max(0.0, t - tr.t_last_step)
            if d_tr > 0.0:
                if tr.confirmed and tr.is_static:
                    # Static confirmed anchors stay rock-solid (tiny process noise, zero drift)
                    tr.kf.x[3:] = 0.0
                    tr.kf.predict(d_tr, q_acc=0.002)
                else:
                    tr.kf.predict(d_tr, q_acc=1.2)
                tr.t_last_step = t

        if packet.is_blur:
            self.stats["blinks"] += 1
            self.stabilizer.blink(t)
            for tr in self.tracks.values():
                if tr.confirmed:
                    tr.in_view = self._in_camera_view(tr.kf.pos)
                    tr.last_predicted_flag = 1 if tr.in_view else 2
            self._t_prev = t
            world_pulses = self._build_confirmed_pulses(t)
            hemi_out = self._step_hemisphere(world_pulses, dt)
            return {
                "timestamp": t,
                "is_blur": True,
                "confirmed_pulses": world_pulses,
                "confirmed_count": len(world_pulses),
                "tentative_count": sum(1 for tr in self.tracks.values() if not tr.confirmed),
                "camera_pos_world": self.camera_pos_world.tolist(),
                "hemisphere": hemi_out,
            }

        # 2. Online universal depth-scale calibration (before pose, structure & plausibility filtering)
        self._update_depth_scale(packet, t)

        # 3. Update camera pose (3D map / ego-motion)
        self._update_camera_pose(packet, dt)
        cam_p = self.camera_pos_world
        self.camera_trajectory.append(
            (round(t, 3), round(float(cam_p[0]), 3), round(float(cam_p[1]), 3), round(float(cam_p[2]), 3), round(_yaw_from_r2(self.cam_R), 4))
        )

        # 4. Integrate structural 3D environment geometry (skip on rejected VO pose jumps!)
        struct_upd = {"occupied_updates": 0, "free_updates": 0}
        if not self._last_pose_jump_rejected and packet.surface_points_cam is not None and len(packet.surface_points_cam) > 0:
            pts_cam = np.asarray(packet.surface_points_cam, dtype=np.float64).reshape(-1, 3) * float(self.depth_scale_factor)
            finite = np.all(np.isfinite(pts_cam), axis=1)
            depth_ok = finite & (pts_cam[:, 2] >= 0.25) & (pts_cam[:, 2] <= self.cfg.max_depth_m)
            if np.any(depth_ok):
                pts_w = self.cam_to_world(pts_cam[depth_ok])
                s_lbls = None
                if packet.surface_labels is not None:
                    s_lbls = [packet.surface_labels[i] for i, ok in enumerate(depth_ok) if ok]
                struct_upd = self.structure.integrate_points(cam_p, pts_w, surface_labels=s_lbls)

        # 5. Pre-filter detections (confidence + scaled metric plausibility + intra-frame 3D dedup)
        dets = self._prepare_detections(packet.detections)

        # 6. Geometry-first association, Bayesian confirmation gate & cross-track 3D dedup
        matched, unmatched = self._associate(dets, t, dt)
        for oid, di in matched.items():
            self._update_track(self.tracks[oid], dets[di], t)
        for di in unmatched:
            self._create_tentative(dets[di], t)
        self._handle_unmatched_tracks(set(matched.keys()), t)
        self._deduplicate_tracks()

        # 7. Emit ONLY confirmed 3D world objects to RightHemisphere
        world_pulses = self._build_confirmed_pulses(t)
        hemi_out = self._step_hemisphere(world_pulses, dt)
        self._t_prev = t

        return {
            "timestamp": t,
            "is_blur": False,
            "confirmed_pulses": world_pulses,
            "confirmed_count": len(world_pulses),
            "tentative_count": sum(1 for tr in self.tracks.values() if not tr.confirmed),
            "camera_pos_world": cam_p.tolist(),
            "depth_scale_factor": round(float(self.depth_scale_factor), 4),
            "structure_update": struct_upd,
            "hemisphere": hemi_out,
        }

    # ------------------------------------------------------------------ hemisphere & export
    def _build_confirmed_pulses(self, t: float) -> List[SensoryPulse]:
        pulses: List[SensoryPulse] = []
        for oid in sorted(self.tracks):
            tr = self.tracks[oid]
            if not tr.confirmed:
                continue
            pos = tr.kf.pos
            vel = np.zeros(3, dtype=np.float64) if tr.is_static else tr.kf.vel
            sig = max(0.08, tr.kf.pos_sigma)
            kind = self.staticness.kind(tr.label)
            is_ag = (kind == "agent") and not tr.is_static
            pulses.append(
                SensoryPulse(
                    source_type_id=4,
                    external_ref=int(oid),
                    timestamp=float(t),
                    coords=pos.astype(np.float32),
                    velocity=vel.astype(np.float32),
                    essence_vector=tr.essence_vector,
                    confidence=float(np.clip(tr.confidence_ema * tr.confirm_prob, 0.05, 1.0)),
                    frame_id="world",
                    modality="vision",
                    uncertainty=PolarUncertainty("cartesian", (sig, sig, sig)),
                    half_extents=tr.half_extents.astype(np.float32),
                    name=tr.label,
                    is_agent=bool(is_ag),
                    predicted=int(tr.last_predicted_flag),
                )
            )
        return pulses

    def _step_hemisphere(self, world_pulses: List[SensoryPulse], dt: float) -> Optional[dict]:
        if self.hemisphere is None:
            return None
        me = self.hemisphere.core.instances.get(self.hemisphere.self_id)
        if me is not None:
            cam_p = self.camera_pos_world
            if dt > 1e-4:
                me.velocity[0] = float(0.5 * me.velocity[0] + 0.5 * (cam_p[0] - float(me.coords[0])) / dt)
                me.velocity[2] = float(0.5 * me.velocity[2] + 0.5 * (cam_p[2] - float(me.coords[2])) / dt)
            me.coords[0], me.coords[1], me.coords[2] = float(cam_p[0]), 0.0, float(cam_p[2])
        return self.hemisphere.step(world_pulses, dt=dt)

    def rescale(self, k: float) -> None:
        """Uniformly rescale world map, camera pose, tracks, and structural voxels by factor k."""
        k = float(k)
        if not math.isfinite(k) or k <= 0.0 or abs(k - 1.0) < 1e-6:
            return
        self.cam_T = self.cam_T * k
        self.cam_h *= k
        if self.cam_T3 is not None:
            self.cam_T3 = self.cam_T3 * k
        self.stabilizer._rescale(k)
        self.structure.rescale(k)
        for tr in self.tracks.values():
            tr.kf.x = tr.kf.x * k
            tr.kf.P = tr.kf.P * (k * k)
            tr.half_extents = tr.half_extents * k

    def confirmed_objects(self) -> List[Dict[str, Any]]:
        """All currently confirmed 3D objects in the primary WorldMap."""
        return [
            self._serialize_track(self.tracks[oid])
            for oid in sorted(self.tracks)
            if self.tracks[oid].confirmed
        ]

    @staticmethod
    def _serialize_track(tr: WorldObjectTrack) -> Dict[str, Any]:
        pos = tr.kf.pos
        vel = np.zeros(3, dtype=np.float64) if tr.is_static else tr.kf.vel
        size = 2.0 * tr.half_extents
        return {
            "id": str(tr.obj_id),
            "obj_id": int(tr.obj_id),
            "label": tr.label,
            "xyz": [round(float(x), 3) for x in pos],
            "size": [round(float(x), 3) for x in size],
            "velocity": [round(float(x), 3) for x in vel],
            "confidence": round(float(tr.confidence_ema), 3),
            "confirm_prob": round(float(tr.confirm_prob), 3),
            "hits": int(tr.hits),
            "static": bool(tr.is_static),
            "in_view": bool(tr.in_view),
            "predicted": int(tr.last_predicted_flag),
            "tracker_hints": sorted(tr.track_hints),
            "t_born": round(float(tr.t_born), 3),
            "t_last_seen": round(float(tr.t_last_seen), 3),
        }

    def export_scene_graph(self, space_id: Optional[int] = None) -> Dict[str, Any]:
        """Export unified 3D WorldMap (confirmed objects + structural boxes + free space)."""
        sid = int(space_id) if space_id is not None else int(getattr(self.hemisphere, "current_space_id", 1) or 1)
        confirmed = self.confirmed_objects()
        structural = self.structure.export_structural_boxes()
        struct_summary = self.structure.summary()
        return {
            "version": "0.3.0",
            "space_id": sid,
            "objects": structural + confirmed,
            "confirmed_objects": confirmed,
            "structural_objects": structural,
            "structure": struct_summary,
            "camera_trajectory": [list(p) for p in self.camera_trajectory],
            "camera_centers_xyz": [[p[1], p[2], p[3]] for p in self.camera_trajectory],
            "depth_scale_factor": round(float(self.depth_scale_factor), 4),
            "depth_scale_history": [list(p) for p in self.depth_scale_history],
            "stats": dict(self.stats),
        }

    def sync_to_workspace(self, hemisphere: Optional[Any] = None, space_id: Optional[int] = None) -> Optional[dict]:
        """Load the unified 3D WorldMap (structural walls + confirmed objects) into MentalWorkspace."""
        hemi = hemisphere or self.hemisphere
        if hemi is None or not hasattr(hemi, "load_scene_graph_to_workspace"):
            return None
        sg = self.export_scene_graph(space_id=space_id)
        if not sg["objects"]:
            return {"loaded": 0, "space_id": sg["space_id"]}
        return hemi.load_scene_graph_to_workspace(sg, space_id=sg["space_id"], scale_m=1.0)

    def summary(self) -> Dict[str, Any]:
        confirmed = self.confirmed_objects()
        by_label = Counter(o["label"] for o in confirmed)
        return {
            "version": "0.3.0",
            "confirmed_objects": len(confirmed),
            "confirmed_by_label": dict(by_label),
            "tentative_active": sum(1 for tr in self.tracks.values() if not tr.confirmed),
            "structure": self.structure.summary(),
            "depth_scale_factor": round(float(self.depth_scale_factor), 4),
            "depth_scale_samples": int(len(self._depth_scale_samples)),
            "stats": dict(self.stats),
            "camera_frames": len(self.camera_trajectory),
        }
