"""Pure-NumPy external 6-DoF camera pose & intrinsics I/O for HVWE.

Supports SpatialCapture ARKit (`manifest.json` + `frames.jsonl`), Spectacular Rec
(`data.jsonl` + `calibration.json`), SpectacularAI VIO 6-DoF output
(`vio_poses.jsonl` / `poses.jsonl` / `vio_output.jsonl` + sibling
`calibration.json` & `data.jsonl`), universal `poses.json`, header-driven CSV
(`poses.csv`), and TUM RGB-D `.txt`.
Converts arbitrary world/camera conventions into HVWE's native frame:
  - World (`hvwe_yup`): +X right, +Y up, +Z forward
  - Camera (`hvwe_ruf`): +X right, +Y up, +Z forward

Expected SpectacularAI VIO JSONL line schemas (ENU Z-up world):
  1. IMU-to-world (default when `frame` is omitted or `"imu"`, as from `output.asJson()`):
     - `{"time": t, "position": {"x":..,"y":..,"z":..}, "orientation": {"w":..,"x":..,"y":..,"z":..}}`
     - `{"time": t, "pose": {"position": ..., "orientation": ...}}`
     Converted to camera-to-world using `imuToCamera` from `calibration.json`.
  2. Camera-to-world (OpenCV RDF camera frame, no `imuToCamera` applied):
     - `{"time": t, "frame": "camera", "position": ..., "orientation": ...}`
     - `{"time": t, "cameraPose": {"position": ..., "orientation": ...}}` (or `"camera_pose"`)
     - `{"time": t, "cameraToWorld": [[...4x4...]]}` (or `"camera_to_world"`)
"""
from __future__ import annotations

import bisect
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# Exact orthogonal change-of-basis matrices:
#   p_w_hvwe = A_w @ p_w_src
#   p_c_hvwe = A_c @ p_c_src
# Therefore:
#   R_hvwe = A_w @ R_src @ A_c.T
#   t_hvwe = A_w @ t_src
_WORLD_TO_HVWE: Dict[str, np.ndarray] = {
    "hvwe_yup": np.eye(3, dtype=np.float64),
    "enu": np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    ),
    "arkit_yup": np.diag([1.0, 1.0, -1.0]).astype(np.float64),
}

_CAM_TO_HVWE: Dict[str, np.ndarray] = {
    "hvwe_ruf": np.eye(3, dtype=np.float64),
    "opencv_rdf": np.diag([1.0, -1.0, 1.0]).astype(np.float64),
    "arkit_rub": np.diag([1.0, 1.0, -1.0]).astype(np.float64),
}


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics with optional distortion coefficients."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    distortion: Optional[List[float]] = None
    source: str = "external"

    def scaled(self, target_w: int, target_h: int) -> "CameraIntrinsics":
        """Return a new CameraIntrinsics scaled to (target_w, target_h)."""
        tw = int(target_w)
        th = int(target_h)
        if tw <= 0 or th <= 0:
            raise ValueError(f"target dimensions must be positive, got ({target_w}, {target_h})")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"source dimensions must be positive, got ({self.width}, {self.height})")
        sx = float(tw) / float(self.width)
        sy = float(th) / float(self.height)
        return CameraIntrinsics(
            fx=float(self.fx) * sx,
            fy=float(self.fy) * sy,
            cx=float(self.cx) * sx,
            cy=float(self.cy) * sy,
            width=tw,
            height=th,
            distortion=list(self.distortion) if self.distortion is not None else None,
            source=self.source,
        )


@dataclass
class PoseSample:
    """Single 6-DoF camera-to-world pose in HVWE coordinates."""

    timestamp: float
    R_c2w: np.ndarray
    t_c2w: np.ndarray
    cov_pos: Optional[np.ndarray] = None
    tracking_ok: bool = True

    def __post_init__(self) -> None:
        self.timestamp = float(self.timestamp)
        self.R_c2w = np.asarray(self.R_c2w, dtype=np.float64).reshape(3, 3)
        self.t_c2w = np.asarray(self.t_c2w, dtype=np.float64).reshape(3)
        if self.cov_pos is not None:
            self.cov_pos = np.asarray(self.cov_pos, dtype=np.float64)
        self.tracking_ok = bool(self.tracking_ok)


def _quat_xyzw_to_rotmat(q: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError(f"Invalid zero/non-finite quaternion: {q!r}")
    x, y, z, w = arr / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to a unit quaternion (x, y, z, w)."""
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + m[0, 0] - m[1, 1] - m[2, 2]))
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + m[1, 1] - m[0, 0] - m[2, 2]))
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + m[2, 2] - m[0, 0] - m[1, 1]))
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two 3x3 rotation matrices."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return R0.copy()
    if a >= 1.0:
        return R1.copy()
    q0 = _rotmat_to_quat_xyzw(R0)
    q1 = _rotmat_to_quat_xyzw(R1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = (1.0 - a) * q0 + a * q1
        q /= float(np.linalg.norm(q))
        return _quat_xyzw_to_rotmat(q)
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    w0 = math.sin((1.0 - a) * theta) / sin_t
    w1 = math.sin(a * theta) / sin_t
    q = w0 * q0 + w1 * q1
    q /= float(np.linalg.norm(q))
    return _quat_xyzw_to_rotmat(q)


def _so3_exp(rotvec: np.ndarray) -> np.ndarray:
    """Exact Rodrigues exponential map from so(3) rotation vector to SO(3) 3x3 matrix."""
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    K = np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + s * K + c * (K @ K)


def _orthonormalize_so3(R: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation matrix in SO(3)."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    R_out = U @ Vt
    if float(np.linalg.det(R_out)) < 0.0:
        U[:, -1] *= -1.0
        R_out = U @ Vt
    return R_out


def convert_pose_to_hvwe(
    R_src: np.ndarray,
    t_src: Sequence[float],
    world_convention: str,
    cam_convention: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a camera-to-world pose (R_src, t_src) into HVWE (hvwe_yup, hvwe_ruf).

    Verifies that the resulting rotation matrix is proper SO(3) with det(R_hvwe) == +1.
    """
    w_key = str(world_convention).strip().lower()
    c_key = str(cam_convention).strip().lower()
    if w_key not in _WORLD_TO_HVWE:
        raise ValueError(
            f"Unsupported world_convention: {world_convention!r}. "
            f"Expected one of {sorted(_WORLD_TO_HVWE)}"
        )
    if c_key not in _CAM_TO_HVWE:
        raise ValueError(
            f"Unsupported cam_convention: {cam_convention!r}. "
            f"Expected one of {sorted(_CAM_TO_HVWE)}"
        )

    R_in = np.asarray(R_src, dtype=np.float64).reshape(3, 3)
    t_in = np.asarray(t_src, dtype=np.float64).reshape(3)
    A_w = _WORLD_TO_HVWE[w_key]
    A_c = _CAM_TO_HVWE[c_key]

    R_hvwe = A_w @ R_in @ A_c.T
    t_hvwe = A_w @ t_in

    det = float(np.linalg.det(R_hvwe))
    if not math.isfinite(det) or abs(det - 1.0) > 1e-3:
        raise ValueError(
            f"Converted rotation has invalid determinant det(R_hvwe)={det:.6f} "
            f"(world={w_key}, cam={c_key}); expected +1.0"
        )

    # Orthonormalize gently if numerical drift exists while preserving det == +1.
    if float(np.max(np.abs(R_hvwe.T @ R_hvwe - np.eye(3)))) > 1e-6:
        U, _, Vt = np.linalg.svd(R_hvwe)
        R_hvwe = U @ Vt
        if float(np.linalg.det(R_hvwe)) < 0.0:
            U[:, -1] *= -1.0
            R_hvwe = U @ Vt

    return R_hvwe, t_hvwe


_VALID_ROT_CW_DEGS = (0, 90, 180, 270)


def _inplane_cam_rot_hvwe(rot_cw_deg: int) -> np.ndarray:
    """Return exact 3x3 proper rotation R_rot in HVWE camera frame (hvwe_ruf)
    corresponding to a clockwise image rotation by `rot_cw_deg` in {0, 90, 180, 270}.

    Satisfies: d_c'(u', v') = R_rot @ d_c(u, v) and det(R_rot) == +1.0.
    Therefore post-multiplying R_c2w' = R_c2w @ R_rot.T keeps every 3D world ray invariant:
      R_c2w' @ d_c'(u', v') == R_c2w @ d_c(u, v).
    """
    rot = int(rot_cw_deg) % 360
    if rot == 0:
        return np.eye(3, dtype=np.float64)
    if rot == 90:
        return np.array(
            [
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    if rot == 180:
        return np.array(
            [
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    if rot == 270:
        return np.array(
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    raise ValueError(f"rot_cw_deg must be one of {_VALID_ROT_CW_DEGS}, got {rot_cw_deg!r}")


def rotate_intrinsics(intr: CameraIntrinsics, rot_cw_deg: int) -> CameraIntrinsics:
    """Transform pinhole CameraIntrinsics for a discrete clockwise image rotation in {0, 90, 180, 270}.

    Matches OpenCV `cv2.rotate`:
      - 90 CW:  (u', v') = (H - 1 - v, u)     -> W'=H, H'=W, fx'=fy, fy'=fx, cx'=(H-1)-cy, cy'=cx
      - 270 CW: (u', v') = (v, W - 1 - u)     -> W'=H, H'=W, fx'=fy, fy'=fx, cx'=cy,       cy'=(W-1)-cx
      - 180:    (u', v') = (W - 1 - u, H-1-v) -> W'=W, H'=H, fx'=fx, fy'=fy, cx'=(W-1)-cx, cy'=(H-1)-cy
    """
    rot = int(rot_cw_deg) % 360
    if rot not in _VALID_ROT_CW_DEGS:
        raise ValueError(f"rot_cw_deg must be one of {_VALID_ROT_CW_DEGS}, got {rot_cw_deg!r}")
    w = int(intr.width)
    h = int(intr.height)
    dist = list(intr.distortion) if intr.distortion is not None else None
    if rot == 0:
        return CameraIntrinsics(
            fx=float(intr.fx),
            fy=float(intr.fy),
            cx=float(intr.cx),
            cy=float(intr.cy),
            width=w,
            height=h,
            distortion=dist,
            source=intr.source,
        )
    if rot == 90:
        return CameraIntrinsics(
            fx=float(intr.fy),
            fy=float(intr.fx),
            cx=float(h - 1) - float(intr.cy),
            cy=float(intr.cx),
            width=h,
            height=w,
            distortion=dist,
            source=intr.source,
        )
    if rot == 270:
        return CameraIntrinsics(
            fx=float(intr.fy),
            fy=float(intr.fx),
            cx=float(intr.cy),
            cy=float(w - 1) - float(intr.cx),
            width=h,
            height=w,
            distortion=dist,
            source=intr.source,
        )
    return CameraIntrinsics(
        fx=float(intr.fx),
        fy=float(intr.fy),
        cx=float(w - 1) - float(intr.cx),
        cy=float(h - 1) - float(intr.cy),
        width=w,
        height=h,
        distortion=dist,
        source=intr.source,
    )


def detect_upright_rotation_cw_deg(
    pose_track: PoseTrack,
    *,
    min_xy_norm: float = 0.35,
    max_deviation_deg: float = 35.0,
) -> int:
    """Detect discrete clockwise image rotation in {0, 90, 180, 270} needed to make frames upright.

    Uses the median world-up vector expressed in HVWE camera coordinates (`hvwe_ruf`, where
    +X is right, +Y is top/-v, +Z is forward):
      u_c = R_c2w.T @ [0, 1, 0]^T = R_c2w[1, :]

    If ceiling/world-up is on the left (-X_c, floor on right +X_c), returns 90 (90° CW moves
    left to top). Returns 0 when the in-plane gravity projection is weak (`hypot(ux, uy) < min_xy_norm`,
    e.g. camera pointing straight down/up) or not clearly within `max_deviation_deg` of 90/180/270.
    """
    if pose_track is None or not pose_track.poses:
        return 0
    valid = [p for p in pose_track.poses if p.tracking_ok]
    samples = valid if valid else pose_track.poses
    up_vecs = np.asarray([p.R_c2w[1, :] for p in samples], dtype=np.float64)
    if up_vecs.ndim != 2 or up_vecs.shape[1] != 3 or len(up_vecs) == 0:
        return 0
    u_med = np.median(up_vecs, axis=0)
    if not np.all(np.isfinite(u_med)):
        return 0
    ux, uy = float(u_med[0]), float(u_med[1])
    if math.hypot(ux, uy) < float(min_xy_norm):
        return 0

    # Angle of CW image rotation needed to align (ux, uy) with (0, +1) (top of image):
    #   (0, +1) -> 0°, (-1, 0) -> 90°, (0, -1) -> 180°, (+1, 0) -> 270°
    angle_cw = math.degrees(math.atan2(-ux, uy)) % 360.0
    tol = float(max_deviation_deg)
    for target in (90, 180, 270):
        diff = abs(((angle_cw - float(target) + 180.0) % 360.0) - 180.0)
        if diff <= tol:
            return target
    return 0


def rotate_pose_track_upright(pose_track: PoseTrack, rot_cw_deg: int) -> PoseTrack:
    """Return a new PoseTrack whose poses and intrinsics match frames rotated by `rot_cw_deg` CW."""
    rot = int(rot_cw_deg) % 360
    if rot not in _VALID_ROT_CW_DEGS:
        raise ValueError(f"rot_cw_deg must be one of {_VALID_ROT_CW_DEGS}, got {rot_cw_deg!r}")
    R_rot_T = _inplane_cam_rot_hvwe(rot).T
    new_poses = [
        PoseSample(
            timestamp=ps.timestamp,
            R_c2w=(ps.R_c2w @ R_rot_T) if rot != 0 else ps.R_c2w.copy(),
            t_c2w=ps.t_c2w.copy(),
            cov_pos=ps.cov_pos.copy() if ps.cov_pos is not None else None,
            tracking_ok=ps.tracking_ok,
        )
        for ps in pose_track.poses
    ]
    new_intr = (
        rotate_intrinsics(pose_track.intrinsics, rot)
        if pose_track.intrinsics is not None
        else None
    )
    new_frame_intrs: Optional[List[Optional[CameraIntrinsics]]] = None
    if pose_track.frame_intrinsics is not None:
        new_frame_intrs = [
            rotate_intrinsics(fi, rot) if fi is not None else None
            for fi in pose_track.frame_intrinsics
        ]
    return PoseTrack(
        poses=new_poses,
        intrinsics=new_intr,
        frame_timestamps=list(pose_track.frame_timestamps)
        if pose_track.frame_timestamps is not None
        else None,
        source_format=pose_track.source_format,
        pose_mode=pose_track.pose_mode,
        frame_intrinsics=new_frame_intrs,
    )


class PoseTrack:
    """Sorted time-indexed camera pose track with SLERP interpolation and frame sync."""

    def __init__(
        self,
        poses: Sequence[PoseSample],
        intrinsics: Optional[CameraIntrinsics] = None,
        frame_timestamps: Optional[Sequence[float]] = None,
        source_format: str = "unknown",
        pose_mode: str = "pose_6dof",
        frame_intrinsics: Optional[Sequence[Optional[CameraIntrinsics]]] = None,
    ) -> None:
        self.poses: List[PoseSample] = sorted(poses, key=lambda p: p.timestamp)
        self._timestamps: List[float] = [p.timestamp for p in self.poses]
        self.intrinsics: Optional[CameraIntrinsics] = intrinsics
        self.frame_timestamps: Optional[List[float]] = (
            [float(x) for x in frame_timestamps] if frame_timestamps is not None else None
        )
        self.frame_intrinsics: Optional[List[Optional[CameraIntrinsics]]] = (
            list(frame_intrinsics) if frame_intrinsics is not None else None
        )
        self.source_format: str = str(source_format)
        self.pose_mode: str = str(pose_mode)

    @property
    def duration_s(self) -> float:
        if len(self.poses) < 2:
            return 0.0
        return float(self.poses[-1].timestamp - self.poses[0].timestamp)

    def pose_at(self, t: float, max_gap_s: float = 0.25) -> Optional[PoseSample]:
        """Interpolate pose at timestamp `t` (linear on t_c2w, SLERP on R_c2w)."""
        if not self.poses:
            return None
        tq = float(t)
        gap = max(0.0, float(max_gap_s))
        idx = bisect.bisect_left(self._timestamps, tq)

        # Exact or out-of-bounds left
        if idx == 0:
            p0 = self.poses[0]
            if not p0.tracking_ok or abs(p0.timestamp - tq) > gap:
                return None
            return PoseSample(
                timestamp=tq,
                R_c2w=p0.R_c2w.copy(),
                t_c2w=p0.t_c2w.copy(),
                cov_pos=p0.cov_pos.copy() if p0.cov_pos is not None else None,
                tracking_ok=True,
            )

        # Out-of-bounds right
        if idx >= len(self.poses):
            p_last = self.poses[-1]
            if not p_last.tracking_ok or abs(tq - p_last.timestamp) > gap:
                return None
            return PoseSample(
                timestamp=tq,
                R_c2w=p_last.R_c2w.copy(),
                t_c2w=p_last.t_c2w.copy(),
                cov_pos=p_last.cov_pos.copy() if p_last.cov_pos is not None else None,
                tracking_ok=True,
            )

        p0 = self.poses[idx - 1]
        p1 = self.poses[idx]

        # Exact hit on right endpoint
        if abs(p1.timestamp - tq) <= 1e-9:
            if not p1.tracking_ok:
                return None
            return PoseSample(
                timestamp=tq,
                R_c2w=p1.R_c2w.copy(),
                t_c2w=p1.t_c2w.copy(),
                cov_pos=p1.cov_pos.copy() if p1.cov_pos is not None else None,
                tracking_ok=True,
            )

        # Exact hit on left endpoint
        if abs(tq - p0.timestamp) <= 1e-9:
            if not p0.tracking_ok:
                return None
            return PoseSample(
                timestamp=tq,
                R_c2w=p0.R_c2w.copy(),
                t_c2w=p0.t_c2w.copy(),
                cov_pos=p0.cov_pos.copy() if p0.cov_pos is not None else None,
                tracking_ok=True,
            )

        if not p0.tracking_ok or not p1.tracking_ok:
            return None

        dt = p1.timestamp - p0.timestamp
        if dt > gap:
            return None

        alpha = (tq - p0.timestamp) / dt if dt > 1e-12 else 0.0
        t_interp = (1.0 - alpha) * p0.t_c2w + alpha * p1.t_c2w
        R_interp = _slerp_rot(p0.R_c2w, p1.R_c2w, alpha)
        cov_interp = None
        if p0.cov_pos is not None and p1.cov_pos is not None and p0.cov_pos.shape == p1.cov_pos.shape:
            cov_interp = (1.0 - alpha) * p0.cov_pos + alpha * p1.cov_pos
        return PoseSample(
            timestamp=tq,
            R_c2w=R_interp,
            t_c2w=t_interp,
            cov_pos=cov_interp,
            tracking_ok=True,
        )

    def pose_for_frame(
        self,
        frame_idx: int,
        fallback_t: float,
        max_gap_s: float = 0.25,
    ) -> Optional[PoseSample]:
        """Look up pose for video frame index using `frame_timestamps` when available."""
        if (
            self.frame_timestamps is not None
            and 0 <= int(frame_idx) < len(self.frame_timestamps)
        ):
            tq = float(self.frame_timestamps[int(frame_idx)])
        else:
            tq = float(fallback_t)
        return self.pose_at(tq, max_gap_s=max_gap_s)

    def intrinsics_for_frame(
        self,
        frame_idx: int,
        target_w: Optional[int] = None,
        target_h: Optional[int] = None,
    ) -> Optional[CameraIntrinsics]:
        """Return per-frame intrinsics when available, falling back to `self.intrinsics`."""
        intr: Optional[CameraIntrinsics] = None
        idx = int(frame_idx)
        if self.frame_intrinsics is not None and 0 <= idx < len(self.frame_intrinsics):
            intr = self.frame_intrinsics[idx]
        if intr is None:
            intr = self.intrinsics
        if intr is None:
            return None
        if target_w is not None and target_h is not None:
            return intr.scaled(int(target_w), int(target_h))
        return intr

    def summary(self) -> Dict[str, Any]:
        n = len(self.poses)
        n_ok = sum(1 for p in self.poses if p.tracking_ok)
        path_len = 0.0
        for i in range(1, n):
            if self.poses[i - 1].tracking_ok and self.poses[i].tracking_ok:
                path_len += float(np.linalg.norm(self.poses[i].t_c2w - self.poses[i - 1].t_c2w))
        return {
            "source_format": self.source_format,
            "pose_mode": self.pose_mode,
            "n_poses": n,
            "n_tracking_ok": n_ok,
            "n_frame_timestamps": len(self.frame_timestamps) if self.frame_timestamps is not None else 0,
            "duration_s": round(self.duration_s, 4),
            "t_start": float(self.poses[0].timestamp) if n else None,
            "t_end": float(self.poses[-1].timestamp) if n else None,
            "has_intrinsics": self.intrinsics is not None,
            "path_length_m": round(path_len, 4),
        }


# ------------------------------------------------------------------ parsers


def _parse_xyz(obj: Any) -> np.ndarray:
    if isinstance(obj, dict):
        return np.array([float(obj["x"]), float(obj["y"]), float(obj["z"])], dtype=np.float64)
    arr = np.asarray(obj, dtype=np.float64).reshape(3)
    return arr


def _parse_quat_xyzw(obj: Any) -> np.ndarray:
    if isinstance(obj, dict):
        return np.array(
            [float(obj["x"]), float(obj["y"]), float(obj["z"]), float(obj["w"])],
            dtype=np.float64,
        )
    return np.asarray(obj, dtype=np.float64).reshape(4)


def _parse_intrinsics_dict(data: Dict[str, Any], source: str = "external") -> Optional[CameraIntrinsics]:
    if not isinstance(data, dict):
        return None
    w = data.get("imageWidth", data.get("width"))
    h = data.get("imageHeight", data.get("height"))
    fx = data.get("focalLengthX", data.get("fx"))
    fy = data.get("focalLengthY", data.get("fy"))
    cx = data.get("principalPointX", data.get("cx"))
    cy = data.get("principalPointY", data.get("cy"))

    if (fx is None or fy is None or cx is None or cy is None) and ("K" in data or "intrinsics" in data):
        K_raw = data.get("K", data.get("intrinsics"))
        if isinstance(K_raw, (list, tuple)):
            K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
            fx = float(K[0, 0]) if fx is None else fx
            fy = float(K[1, 1]) if fy is None else fy
            cx = float(K[0, 2]) if cx is None else cx
            cy = float(K[1, 2]) if cy is None else cy

    if fx is None or w is None or h is None:
        return None
    fx_f = float(fx)
    fy_f = float(fy) if fy is not None else fx_f
    w_i = int(w)
    h_i = int(h)
    cx_f = float(cx) if cx is not None else w_i * 0.5
    cy_f = float(cy) if cy is not None else h_i * 0.5
    dist = data.get("distortionCoefficients", data.get("distortion"))
    dist_list = [float(x) for x in dist] if isinstance(dist, (list, tuple)) else None
    return CameraIntrinsics(
        fx=fx_f,
        fy=fy_f,
        cx=cx_f,
        cy=cy_f,
        width=w_i,
        height=h_i,
        distortion=dist_list,
        source=source,
    )


def _parse_pose_entry_dict(
    entry: Dict[str, Any],
    world_conv: str,
    cam_conv: str,
) -> Optional[PoseSample]:
    ts = entry.get("timestamp", entry.get("time", entry.get("t")))
    if ts is None:
        return None

    tracking_ok = entry.get("tracking_ok", True)
    status = entry.get("status", entry.get("trackingStatus"))
    if isinstance(status, str) and status.strip():
        st_u = status.strip().upper()
        if "LOST" in st_u or st_u in ("FAILED", "INVALID", "NOT_AVAILABLE"):
            tracking_ok = False

    R_src: Optional[np.ndarray] = None
    t_src: Optional[np.ndarray] = None

    if "T_4x4" in entry and entry["T_4x4"] is not None:
        T = np.asarray(entry["T_4x4"], dtype=np.float64).reshape(4, 4)
        R_src = T[:3, :3]
        t_src = T[:3, 3]
    elif "pose" in entry and isinstance(entry["pose"], (list, tuple)):
        arr = np.asarray(entry["pose"], dtype=np.float64)
        if arr.size == 16:
            T = arr.reshape(4, 4)
            R_src = T[:3, :3]
            t_src = T[:3, 3]
    else:
        src = entry.get("pose") if isinstance(entry.get("pose"), dict) else entry
        if "T_4x4" in src and src["T_4x4"] is not None:
            T = np.asarray(src["T_4x4"], dtype=np.float64).reshape(4, 4)
            R_src = T[:3, :3]
            t_src = T[:3, 3]
        else:
            if "R_3x3" in src and src["R_3x3"] is not None:
                R_src = np.asarray(src["R_3x3"], dtype=np.float64).reshape(3, 3)
            elif "quat_xyzw" in src and src["quat_xyzw"] is not None:
                R_src = _quat_xyzw_to_rotmat(_parse_quat_xyzw(src["quat_xyzw"]))
            elif "quat_wxyz" in src and src["quat_wxyz"] is not None:
                qw, qx, qy, qz = [float(v) for v in src["quat_wxyz"]]
                R_src = _quat_xyzw_to_rotmat([qx, qy, qz, qw])
            elif "orientation" in src and src["orientation"] is not None:
                R_src = _quat_xyzw_to_rotmat(_parse_quat_xyzw(src["orientation"]))

            for t_key in ("t_xyz", "xyz", "position", "translation"):
                if t_key in src and src[t_key] is not None:
                    t_src = _parse_xyz(src[t_key])
                    break

    if R_src is None or t_src is None:
        return None

    R_hvwe, t_hvwe = convert_pose_to_hvwe(R_src, t_src, world_conv, cam_conv)
    cov_raw = entry.get("cov_pos", entry.get("positionCovariance"))
    cov_pos = np.asarray(cov_raw, dtype=np.float64) if cov_raw is not None else None
    return PoseSample(
        timestamp=float(ts),
        R_c2w=R_hvwe,
        t_c2w=t_hvwe,
        cov_pos=cov_pos,
        tracking_ok=bool(tracking_ok),
    )


def _integrate_spectacular_imu(
    gyro_samples: Sequence[Tuple[float, np.ndarray]],
    accel_samples: Sequence[Tuple[float, np.ndarray]],
    R_imu_to_cam: np.ndarray,
    world_conv: str,
    cam_conv: str,
    kp_gravity: float = 1.0,
) -> List[PoseSample]:
    """Integrate raw 100 Hz IMU gyroscope + accelerometer into gravity-aligned 3-DoF camera poses.

    Integrates in a right-handed ENU world frame (+X right, +Y initial camera forward, +Z up)
    using Rodrigues SO(3) updates with Mahony/complementary gravity-tilt correction (active only
    when ||a|| is within +-2.0 m/s^2 of 9.81 m/s^2), applies `imuToCamera`, and converts each
    pose into HVWE (`hvwe_yup`, `hvwe_ruf`) with verified det(R_c2w) == +1.
    """
    gyros = sorted(gyro_samples, key=lambda x: x[0])
    accels = sorted(accel_samples, key=lambda x: x[0])
    if not gyros or not accels:
        return []

    R_c_from_i = _orthonormalize_so3(R_imu_to_cam)
    accel_ts = [a[0] for a in accels]

    # Estimate initial gravity-aligned IMU orientation from early accelerometer samples
    t_a0 = accel_ts[0]
    early_vecs = [v for t, v in accels[:25] if (t - t_a0) <= 0.30]
    if not early_vecs:
        early_vecs = [accels[0][1]]
    calm_vecs = [v for v in early_vecs if abs(float(np.linalg.norm(v)) - 9.81) < 2.5]
    a_init = np.median(np.asarray(calm_vecs if calm_vecs else early_vecs, dtype=np.float64), axis=0)
    a_norm = float(np.linalg.norm(a_init))
    if not math.isfinite(a_norm) or a_norm < 1e-6:
        u_imu = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        u_imu = a_init / a_norm

    # Initial world frame (right-handed ENU): +Z_w = UP (specific force), +Y_w = camera forward (yaw=0)
    z_i = u_imu
    fwd_imu = R_c_from_i.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_i = fwd_imu - float(np.dot(fwd_imu, z_i)) * z_i
    if float(np.linalg.norm(y_i)) < 1e-3:
        for cand in (
            R_c_from_i.T @ np.array([0.0, -1.0, 0.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
        ):
            y_cand = cand - float(np.dot(cand, z_i)) * z_i
            if float(np.linalg.norm(y_cand)) >= 1e-3:
                y_i = y_cand
                break
    y_i = y_i / float(np.linalg.norm(y_i))
    x_i = np.cross(y_i, z_i)
    x_i = x_i / float(np.linalg.norm(x_i))
    R_i2w = np.vstack([x_i, y_i, z_i])  # det == +1, R_i2w @ u_imu == [0, 0, 1]

    def _nearest_accel(tq: float) -> Optional[np.ndarray]:
        idx = bisect.bisect_left(accel_ts, tq)
        best_i = -1
        best_dt = 0.05
        for cand_i in (idx - 1, idx):
            if 0 <= cand_i < len(accel_ts):
                dt_a = abs(accel_ts[cand_i] - tq)
                if dt_a <= best_dt:
                    best_dt = dt_a
                    best_i = cand_i
        return accels[best_i][1] if best_i >= 0 else None

    zero_t = np.zeros(3, dtype=np.float64)
    poses: List[PoseSample] = []

    for i, (t_cur, w_cur) in enumerate(gyros):
        if i > 0:
            t_prev, w_prev = gyros[i - 1]
            dt = float(t_cur - t_prev)
            if dt <= 0.0:
                continue
            dt_eff = min(dt, 0.20)
            omega = 0.5 * (w_prev + w_cur)

            a_vec = _nearest_accel(t_cur)
            if a_vec is not None:
                an = float(np.linalg.norm(a_vec))
                if math.isfinite(an) and abs(an - 9.81) < 2.0:
                    u_meas = a_vec / an
                    u_pred = R_i2w[2, :]  # R_i2w.T @ [0, 0, 1]
                    err_imu = np.cross(u_meas, u_pred)
                    omega = omega + float(kp_gravity) * err_imu

            R_i2w = R_i2w @ _so3_exp(omega * dt_eff)
            if i % 50 == 0:
                R_i2w = _orthonormalize_so3(R_i2w)

        R_c2w_src = R_i2w @ R_c_from_i.T
        R_hvwe, t_hvwe = convert_pose_to_hvwe(R_c2w_src, zero_t, world_conv, cam_conv)
        poses.append(PoseSample(timestamp=float(t_cur), R_c2w=R_hvwe, t_c2w=t_hvwe, tracking_ok=True))

    return poses


_SPECTACULAR_VIO_FILENAMES: Tuple[str, ...] = (
    "vio_poses.jsonl",
    "poses.jsonl",
    "vio_output.jsonl",
)


def _load_spectacular_calibration(
    calib_path: Path,
) -> Tuple[Optional[CameraIntrinsics], np.ndarray, np.ndarray]:
    """Load intrinsics and 4x4 imuToCamera (R_imu_to_cam, t_imu_to_cam) from calibration.json."""
    intrinsics: Optional[CameraIntrinsics] = None
    R_imu_to_cam = np.eye(3, dtype=np.float64)
    t_imu_to_cam = np.zeros(3, dtype=np.float64)
    if not calib_path.exists():
        return intrinsics, R_imu_to_cam, t_imu_to_cam

    with calib_path.open("r", encoding="utf-8") as fh:
        calib = json.load(fh)
    cams = calib.get("cameras") if isinstance(calib, dict) else None
    cam0 = cams[0] if isinstance(cams, list) and cams and isinstance(cams[0], dict) else None
    target = cam0 if cam0 is not None else (calib if isinstance(calib, dict) else None)
    if target is not None:
        intrinsics = _parse_intrinsics_dict(target, source="spectacular_rec")
        if "imuToCamera" in target and target["imuToCamera"] is not None:
            T_i2c = np.asarray(target["imuToCamera"], dtype=np.float64).reshape(4, 4)
            R_imu_to_cam = T_i2c[:3, :3]
            t_imu_to_cam = T_i2c[:3, 3]
    return intrinsics, R_imu_to_cam, t_imu_to_cam


def _extract_rt_from_obj(obj: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract (R_3x3, t_3) from a 4x4 matrix or pose dictionary."""
    if isinstance(obj, (list, tuple)):
        arr = np.asarray(obj, dtype=np.float64)
        if arr.size == 16:
            T = arr.reshape(4, 4)
            return T[:3, :3], T[:3, 3]
        return None, None
    if not isinstance(obj, dict):
        return None, None

    for mat_key in ("cameraToWorld", "camera_to_world", "T_4x4"):
        if mat_key in obj and obj[mat_key] is not None:
            T = np.asarray(obj[mat_key], dtype=np.float64).reshape(4, 4)
            return T[:3, :3], T[:3, 3]

    if "pose" in obj and obj["pose"] is not None:
        r_sub, t_sub = _extract_rt_from_obj(obj["pose"])
        if r_sub is not None and t_sub is not None:
            return r_sub, t_sub

    R_src: Optional[np.ndarray] = None
    t_src: Optional[np.ndarray] = None
    if "R_3x3" in obj and obj["R_3x3"] is not None:
        R_src = np.asarray(obj["R_3x3"], dtype=np.float64).reshape(3, 3)
    elif "quat_xyzw" in obj and obj["quat_xyzw"] is not None:
        R_src = _quat_xyzw_to_rotmat(_parse_quat_xyzw(obj["quat_xyzw"]))
    elif "quat_wxyz" in obj and obj["quat_wxyz"] is not None:
        qw, qx, qy, qz = [float(v) for v in obj["quat_wxyz"]]
        R_src = _quat_xyzw_to_rotmat([qx, qy, qz, qw])
    elif "orientation" in obj and obj["orientation"] is not None:
        R_src = _quat_xyzw_to_rotmat(_parse_quat_xyzw(obj["orientation"]))

    for t_key in ("t_xyz", "xyz", "position", "translation"):
        if t_key in obj and obj[t_key] is not None:
            t_src = _parse_xyz(obj[t_key])
            break

    return R_src, t_src


def _parse_spectacular_vio_entry(
    rec: Dict[str, Any],
    world_conv: str,
    cam_conv: str,
    R_imu_to_cam: np.ndarray,
    t_imu_to_cam: np.ndarray,
    *,
    default_frame: str = "imu",
) -> Optional[PoseSample]:
    """Parse one SpectacularAI VIO JSONL record into an HVWE PoseSample.

    Supports:
      - IMU-to-world: `{"time": t, "position": {...}, "orientation": {...}}` or nested `"pose"`
        (converted to camera-to-world via `imuToCamera` from `calibration.json`).
      - Camera-to-world: `"cameraPose"`, `"camera_pose"`, `"cameraToWorld"`, `"camera_to_world"`,
        or `"frame": "camera"` (already in OpenCV RDF camera frame, no `imuToCamera` applied).
    """
    ts = rec.get("timestamp", rec.get("time", rec.get("t")))
    if ts is None:
        for nest_key in ("cameraPose", "camera_pose", "pose"):
            nest = rec.get(nest_key)
            if isinstance(nest, dict):
                ts = nest.get("timestamp", nest.get("time", nest.get("t")))
                if ts is None and isinstance(nest.get("pose"), dict):
                    ts = nest["pose"].get("timestamp", nest["pose"].get("time", nest["pose"].get("t")))
                if ts is not None:
                    break
    if ts is None:
        return None

    tracking_ok = rec.get("tracking_ok", True)
    status = rec.get("status", rec.get("trackingStatus"))
    if isinstance(status, str) and status.strip():
        st_u = status.strip().upper()
        if "LOST" in st_u or st_u in ("FAILED", "INVALID", "NOT_AVAILABLE"):
            tracking_ok = False

    R_src: Optional[np.ndarray] = None
    t_src: Optional[np.ndarray] = None
    is_camera_frame = False

    if rec.get("cameraToWorld") is not None:
        R_src, t_src = _extract_rt_from_obj(rec["cameraToWorld"])
        is_camera_frame = True
    elif rec.get("camera_to_world") is not None:
        R_src, t_src = _extract_rt_from_obj(rec["camera_to_world"])
        is_camera_frame = True
    elif rec.get("cameraPose") is not None:
        R_src, t_src = _extract_rt_from_obj(rec["cameraPose"])
        is_camera_frame = True
    elif rec.get("camera_pose") is not None:
        R_src, t_src = _extract_rt_from_obj(rec["camera_pose"])
        is_camera_frame = True
    else:
        R_src, t_src = _extract_rt_from_obj(rec)
        frame_tag = rec.get("frame")
        if isinstance(frame_tag, str) and frame_tag.strip():
            ft = frame_tag.strip().lower()
            if ft in ("camera", "cam", "camera_to_world", "c2w"):
                is_camera_frame = True
            elif ft in ("imu", "imu_to_world", "i2w"):
                is_camera_frame = False
            else:
                is_camera_frame = (default_frame == "camera")
        else:
            is_camera_frame = (default_frame == "camera")

    if R_src is None or t_src is None:
        return None

    if not is_camera_frame:
        R_c_from_i = _orthonormalize_so3(R_imu_to_cam)
        R_c2w_src = R_src @ R_c_from_i.T
        t_c2w_src = t_src - R_c2w_src @ np.asarray(t_imu_to_cam, dtype=np.float64).reshape(3)
    else:
        R_c2w_src = R_src
        t_c2w_src = t_src

    R_hvwe, t_hvwe = convert_pose_to_hvwe(R_c2w_src, t_c2w_src, world_conv, cam_conv)
    cov_raw = rec.get("cov_pos", rec.get("positionCovariance"))
    cov_pos = np.asarray(cov_raw, dtype=np.float64) if cov_raw is not None else None
    return PoseSample(
        timestamp=float(ts),
        R_c2w=R_hvwe,
        t_c2w=t_hvwe,
        cov_pos=cov_pos,
        tracking_ok=bool(tracking_ok),
    )


def _extract_spectacular_frame_record(
    rec: Dict[str, Any],
    intrinsics: Optional[CameraIntrinsics],
    frame_records: List[Tuple[int, float, Optional[CameraIntrinsics]]],
    seq_idx: int,
) -> int:
    """Append frame timestamp & optional per-frame intrinsics from a Spectacular Rec JSONL line."""
    if "frames" in rec and isinstance(rec["frames"], list):
        has_per_entry_time = any(
            (isinstance(fr, dict) and "time" in fr) or isinstance(fr, (int, float))
            for fr in rec["frames"]
        )
        if has_per_entry_time:
            for fr in rec["frames"]:
                if isinstance(fr, dict) and "time" in fr:
                    frame_records.append((seq_idx, float(fr["time"]), None))
                    seq_idx += 1
                elif isinstance(fr, (int, float)):
                    frame_records.append((seq_idx, float(fr), None))
                    seq_idx += 1
        elif "time" in rec:
            f_num = int(rec["number"]) if "number" in rec else seq_idx
            seq_idx += 1
            f_intr: Optional[CameraIntrinsics] = None
            chosen_fr = None
            for fr in rec["frames"]:
                if isinstance(fr, dict):
                    if fr.get("cameraInd", 0) == 0:
                        chosen_fr = fr
                        break
                    if chosen_fr is None:
                        chosen_fr = fr
            if chosen_fr is not None and isinstance(chosen_fr.get("calibration"), dict):
                cal_d = dict(chosen_fr["calibration"])
                if intrinsics is not None:
                    cal_d.setdefault("imageWidth", intrinsics.width)
                    cal_d.setdefault("imageHeight", intrinsics.height)
                f_intr = _parse_intrinsics_dict(cal_d, source="spectacular_rec_frame")
            frame_records.append((f_num, float(rec["time"]), f_intr))
    elif (
        "number" in rec
        and "time" in rec
        and "position" not in rec
        and "pose" not in rec
        and "cameraPose" not in rec
        and "camera_pose" not in rec
        and "cameraToWorld" not in rec
        and "camera_to_world" not in rec
    ):
        frame_records.append((int(rec["number"]), float(rec["time"]), None))
        seq_idx += 1
    return seq_idx


def _finalize_frame_records(
    frame_records: List[Tuple[int, float, Optional[CameraIntrinsics]]],
) -> Tuple[Optional[List[float]], Optional[List[Optional[CameraIntrinsics]]]]:
    if not frame_records:
        return None, None
    ordered = sorted(frame_records, key=lambda r: r[0])
    frame_ts = [r[1] for r in ordered]
    frame_intrs = [r[2] for r in ordered] if any(r[2] is not None for r in ordered) else None
    return frame_ts, frame_intrs


def _load_spectacular_frame_metadata(
    data_path: Optional[Path],
    intrinsics: Optional[CameraIntrinsics],
) -> Tuple[Optional[List[float]], Optional[List[Optional[CameraIntrinsics]]]]:
    """Read per-frame timestamps & autofocus intrinsics from a sibling data.jsonl."""
    if data_path is None or not data_path.exists():
        return None, None
    frame_records: List[Tuple[int, float, Optional[CameraIntrinsics]]] = []
    seq_idx = 0
    with data_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if isinstance(rec, dict):
                seq_idx = _extract_spectacular_frame_record(rec, intrinsics, frame_records, seq_idx)
    return _finalize_frame_records(frame_records)


def _load_spectacular_rec(
    path: Path,
    world_conv: Optional[str],
    cam_conv: Optional[str],
) -> PoseTrack:
    """Load a Spectacular Rec directory or SpectacularAI VIO `.jsonl` pose file.

    When `path` is a recording directory containing a 6-DoF VIO output file
    (`vio_poses.jsonl`, `poses.jsonl`, or `vio_output.jsonl`), those 6-DoF poses are
    preferred (`pose_mode="pose_6dof"`, `source_format="spectacular_ai_vio"`), while
    per-frame `frame_timestamps` and `frame_intrinsics` are still read from sibling
    `data.jsonl` + `calibration.json`. Passing a VIO `.jsonl` file directly also
    discovers sibling `calibration.json` and `data.jsonl` automatically.
    """
    vio_path: Optional[Path] = None
    data_path: Optional[Path] = None

    if path.is_dir():
        rec_dir = path
        for cand in _SPECTACULAR_VIO_FILENAMES:
            p_cand = rec_dir / cand
            if p_cand.exists():
                vio_path = p_cand
                break
        p_data = rec_dir / "data.jsonl"
        if p_data.exists():
            data_path = p_data
        if vio_path is None and data_path is None:
            raise FileNotFoundError(
                f"No vio_poses.jsonl, poses.jsonl, vio_output.jsonl, or data.jsonl found in {path}"
            )
    else:
        rec_dir = path.parent
        name_l = path.name.lower()
        p_data = rec_dir / "data.jsonl"
        if name_l in _SPECTACULAR_VIO_FILENAMES or (name_l != "data.jsonl" and p_data.exists()):
            vio_path = path
            if p_data.exists() and p_data.resolve() != path.resolve():
                data_path = p_data
        else:
            data_path = path

    calib_path = rec_dir / "calibration.json"
    w_c = world_conv or "enu"
    c_c = cam_conv or "opencv_rdf"

    intrinsics, R_imu_to_cam, t_imu_to_cam = _load_spectacular_calibration(calib_path)

    # 1. Prefer SpectacularAI 6-DoF VIO poses when present
    if vio_path is not None:
        vio_poses: List[PoseSample] = []
        vio_frame_records: List[Tuple[int, float, Optional[CameraIntrinsics]]] = []
        vio_seq = 0
        with vio_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if not isinstance(rec, dict):
                    continue
                vio_seq = _extract_spectacular_frame_record(rec, intrinsics, vio_frame_records, vio_seq)
                sample = _parse_spectacular_vio_entry(
                    rec,
                    w_c,
                    c_c,
                    R_imu_to_cam,
                    t_imu_to_cam,
                    default_frame="imu",
                )
                if sample is not None:
                    vio_poses.append(sample)

        if vio_poses or data_path is None:
            frame_ts, frame_intrs = _load_spectacular_frame_metadata(data_path, intrinsics)
            if frame_ts is None and vio_frame_records:
                frame_ts, frame_intrs = _finalize_frame_records(vio_frame_records)
            return PoseTrack(
                poses=vio_poses,
                intrinsics=intrinsics,
                frame_timestamps=frame_ts,
                frame_intrinsics=frame_intrs,
                source_format="spectacular_ai_vio",
                pose_mode="pose_6dof",
            )

    # 2. Fallback: load data.jsonl (inline poses or raw 100 Hz IMU integration)
    assert data_path is not None
    poses: List[PoseSample] = []
    frame_records: List[Tuple[int, float, Optional[CameraIntrinsics]]] = []
    gyro_samples: List[Tuple[float, np.ndarray]] = []
    accel_samples: List[Tuple[float, np.ndarray]] = []
    seq_idx = 0

    with data_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if not isinstance(rec, dict):
                continue

            seq_idx = _extract_spectacular_frame_record(rec, intrinsics, frame_records, seq_idx)

            # Extract raw IMU sensor lines (gyroscope / accelerometer)
            sensor = rec.get("sensor")
            if isinstance(sensor, dict) and "time" in rec and "values" in sensor:
                stype = str(sensor.get("type", "")).strip().lower()
                vals = sensor.get("values")
                if isinstance(vals, (list, tuple)) and len(vals) >= 3:
                    v3 = np.array([float(vals[0]), float(vals[1]), float(vals[2])], dtype=np.float64)
                    if np.all(np.isfinite(v3)):
                        if stype == "gyroscope":
                            gyro_samples.append((float(rec["time"]), v3))
                        elif stype == "accelerometer":
                            accel_samples.append((float(rec["time"]), v3))

            # Extract pre-baked 6-DoF pose sample if present
            if (
                "position" in rec
                or "orientation" in rec
                or "pose" in rec
                or "cameraPose" in rec
                or "camera_pose" in rec
                or "cameraToWorld" in rec
                or "camera_to_world" in rec
                or "T_4x4" in rec
            ):
                sample = _parse_spectacular_vio_entry(
                    rec,
                    w_c,
                    c_c,
                    R_imu_to_cam,
                    t_imu_to_cam,
                    default_frame="camera",
                )
                if sample is not None:
                    poses.append(sample)

    frame_ts, frame_intrs = _finalize_frame_records(frame_records)

    if not poses and gyro_samples and accel_samples:
        imu_poses = _integrate_spectacular_imu(
            gyro_samples=gyro_samples,
            accel_samples=accel_samples,
            R_imu_to_cam=R_imu_to_cam,
            world_conv=w_c,
            cam_conv=c_c,
        )
        return PoseTrack(
            poses=imu_poses,
            intrinsics=intrinsics,
            frame_timestamps=frame_ts,
            frame_intrinsics=frame_intrs,
            source_format="spectacular_rec_imu",
            pose_mode="rotation_3dof",
        )

    return PoseTrack(
        poses=poses,
        intrinsics=intrinsics,
        frame_timestamps=frame_ts,
        frame_intrinsics=frame_intrs,
        source_format="spectacular_rec",
        pose_mode="pose_6dof",
    )


def _read_spatialcapture_manifest(manifest_path: Path) -> Optional[Dict[str, Any]]:
    """Return parsed manifest dict if `manifest_path` is a SpatialCapture manifest.json."""
    if not manifest_path.is_file():
        return None
    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    app = data.get("app")
    if isinstance(app, str) and app.strip().lower() == "spatialcapture":
        return data
    return None


def _resolve_spatialcapture_dir(rec_dir: Path) -> Optional[Tuple[Path, Path, Dict[str, Any]]]:
    manifest_path = rec_dir / "manifest.json"
    manifest = _read_spatialcapture_manifest(manifest_path)
    if manifest is None:
        return None
    frames_rel = manifest.get("frames") or "frames.jsonl"
    frames_path = rec_dir / str(frames_rel)
    if not frames_path.is_file():
        fallback = rec_dir / "frames.jsonl"
        if fallback.is_file():
            frames_path = fallback
        else:
            return None
    return manifest_path, frames_path, manifest


def _resolve_spatialcapture_paths(path: Path) -> Optional[Tuple[Path, Path, Dict[str, Any]]]:
    """Detect a SpatialCapture recording from its folder, parent folder, frames.jsonl, or manifest.json."""
    if path.is_dir():
        direct = _resolve_spatialcapture_dir(path)
        if direct is not None:
            return direct
        matches: List[Tuple[Path, Path, Dict[str, Any]]] = []
        for sub in sorted(p for p in path.iterdir() if p.is_dir()):
            resolved = _resolve_spatialcapture_dir(sub)
            if resolved is not None:
                matches.append(resolved)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = [m[0].parent.name for m in matches]
            raise ValueError(
                f"Multiple SpatialCapture sessions found under {path}: {names}; "
                "pass a specific session directory."
            )
        return None

    if path.is_file():
        if path.name.lower() == "manifest.json":
            return _resolve_spatialcapture_dir(path.parent)
        if path.suffix.lower() == ".jsonl":
            manifest_path = path.parent / "manifest.json"
            manifest = _read_spatialcapture_manifest(manifest_path)
            if manifest is not None:
                return manifest_path, path, manifest
    return None


def _load_spatialcapture_arkit(
    path: Path,
    world_conv: Optional[str],
    cam_conv: Optional[str],
) -> PoseTrack:
    """Load a SpatialCapture ARKit 6-DoF recording (`manifest.json` + `frames.jsonl`)."""
    resolved = _resolve_spatialcapture_paths(path)
    if resolved is None:
        raise FileNotFoundError(
            f"SpatialCapture manifest.json (app='SpatialCapture') and frames.jsonl not found for {path}"
        )
    _, frames_path, manifest = resolved
    w_c = world_conv or "arkit_yup"
    c_c = cam_conv or "arkit_rub"
    default_w = manifest.get("videoWidth")
    default_h = manifest.get("videoHeight")

    poses: List[PoseSample] = []
    frame_records: List[Tuple[int, float, Optional[CameraIntrinsics]]] = []
    first_intrinsics: Optional[CameraIntrinsics] = None
    seq_idx = 0

    with frames_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if not isinstance(rec, dict):
                continue

            ts_raw = rec.get("timestamp", rec.get("time", rec.get("t")))
            if ts_raw is None:
                continue
            ts = float(ts_raw)

            R_src, t_src = _extract_rt_from_obj(rec)
            if R_src is None or t_src is None:
                continue

            tracking_ok = bool(rec.get("tracking_ok", True))
            t_state = rec.get("trackingState", rec.get("status", rec.get("trackingStatus")))
            if isinstance(t_state, str) and t_state.strip():
                st_l = t_state.strip().lower()
                if (
                    st_l in ("notavailable", "not_available", "failed", "invalid", "lost")
                    or "notavailable" in st_l
                    or "not_available" in st_l
                    or "lost" in st_l
                    or "initializing" in st_l
                    or "relocalizing" in st_l
                ):
                    tracking_ok = False

            R_hvwe, t_hvwe = convert_pose_to_hvwe(R_src, t_src, w_c, c_c)
            poses.append(
                PoseSample(
                    timestamp=ts,
                    R_c2w=R_hvwe,
                    t_c2w=t_hvwe,
                    tracking_ok=tracking_ok,
                )
            )

            intr_in = dict(rec)
            if default_w is not None:
                intr_in.setdefault("imageWidth", default_w)
            if default_h is not None:
                intr_in.setdefault("imageHeight", default_h)
            f_intr = _parse_intrinsics_dict(intr_in, source="spatialcapture_arkit")
            if f_intr is not None and first_intrinsics is None:
                first_intrinsics = f_intr

            f_idx = int(rec["index"]) if rec.get("index") is not None else seq_idx
            frame_records.append((f_idx, ts, f_intr))
            seq_idx += 1

    frame_ts, frame_intrs = _finalize_frame_records(frame_records)
    return PoseTrack(
        poses=poses,
        intrinsics=first_intrinsics,
        frame_timestamps=frame_ts,
        frame_intrinsics=frame_intrs,
        source_format="spatialcapture_arkit",
        pose_mode="pose_6dof",
    )


def _load_poses_json(
    path: Path,
    world_conv: Optional[str],
    cam_conv: Optional[str],
) -> PoseTrack:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    intrinsics: Optional[CameraIntrinsics] = None
    frame_ts: Optional[List[float]] = None

    if isinstance(data, list):
        raw_poses = data
        w_c = world_conv or "hvwe_yup"
        c_c = cam_conv or "hvwe_ruf"
    elif isinstance(data, dict):
        w_c = world_conv or data.get("world_convention") or "hvwe_yup"
        c_c = cam_conv or data.get("cam_convention") or "hvwe_ruf"
        if isinstance(data.get("intrinsics"), dict):
            intrinsics = _parse_intrinsics_dict(data["intrinsics"], source="poses_json")
        if isinstance(data.get("frame_timestamps"), list):
            frame_ts = [float(x) for x in data["frame_timestamps"]]
        raw_poses = data.get("poses", [])
    else:
        raise ValueError(f"Unsupported poses.json root type: {type(data).__name__}")

    poses: List[PoseSample] = []
    for entry in raw_poses:
        if not isinstance(entry, dict):
            continue
        sample = _parse_pose_entry_dict(entry, w_c, c_c)
        if sample is not None:
            poses.append(sample)

    return PoseTrack(
        poses=poses,
        intrinsics=intrinsics,
        frame_timestamps=frame_ts,
        source_format="poses_json",
    )


def _load_poses_csv(
    path: Path,
    world_conv: Optional[str],
    cam_conv: Optional[str],
) -> PoseTrack:
    w_c = world_conv or "hvwe_yup"
    c_c = cam_conv or "hvwe_ruf"
    poses: List[PoseSample] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return PoseTrack(poses=[], source_format="csv")
        cols = {c.strip().lower(): c for c in reader.fieldnames if c}

        ts_col = next((cols[k] for k in ("timestamp", "time", "t", "ts") if k in cols), None)
        if ts_col is None:
            raise ValueError(f"CSV {path} missing timestamp column (found {reader.fieldnames})")

        if all(k in cols for k in ("tx", "ty", "tz")):
            t_cols = (cols["tx"], cols["ty"], cols["tz"])
        elif all(k in cols for k in ("x", "y", "z")):
            t_cols = (cols["x"], cols["y"], cols["z"])
        elif all(k in cols for k in ("px", "py", "pz")):
            t_cols = (cols["px"], cols["py"], cols["pz"])
        else:
            raise ValueError(f"CSV {path} missing translation columns (tx/ty/tz or x/y/z)")

        if not all(k in cols for k in ("qx", "qy", "qz", "qw")):
            raise ValueError(f"CSV {path} missing quaternion columns (qx, qy, qz, qw)")
        q_cols = (cols["qx"], cols["qy"], cols["qz"], cols["qw"])
        ok_col = cols.get("tracking_ok")

        for row in reader:
            if not row or not row.get(ts_col):
                continue
            ts = float(row[ts_col])
            t_src = np.array([float(row[c]) for c in t_cols], dtype=np.float64)
            q_xyzw = [float(row[c]) for c in q_cols]
            R_src = _quat_xyzw_to_rotmat(q_xyzw)
            R_hvwe, t_hvwe = convert_pose_to_hvwe(R_src, t_src, w_c, c_c)
            tracking_ok = True
            if ok_col is not None and row.get(ok_col) is not None:
                val = str(row[ok_col]).strip().lower()
                tracking_ok = val not in ("0", "false", "no", "lost")
            poses.append(PoseSample(timestamp=ts, R_c2w=R_hvwe, t_c2w=t_hvwe, tracking_ok=tracking_ok))

    return PoseTrack(poses=poses, source_format="csv")


def _load_tum_txt(
    path: Path,
    world_conv: Optional[str],
    cam_conv: Optional[str],
) -> PoseTrack:
    w_c = world_conv or "enu"
    c_c = cam_conv or "opencv_rdf"
    poses: List[PoseSample] = []

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 8:
                continue
            ts = float(parts[0])
            t_src = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            q_xyzw = [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]
            R_src = _quat_xyzw_to_rotmat(q_xyzw)
            R_hvwe, t_hvwe = convert_pose_to_hvwe(R_src, t_src, w_c, c_c)
            poses.append(PoseSample(timestamp=ts, R_c2w=R_hvwe, t_c2w=t_hvwe, tracking_ok=True))

    return PoseTrack(poses=poses, source_format="tum")


def load_poses(
    path: Union[str, Path],
    *,
    format: str = "auto",
    world_convention: Optional[str] = None,
    cam_convention: Optional[str] = None,
    time_offset_s: Optional[float] = None,
    auto_zero_time: bool = True,
    initial_cam_height_m: float = 0.0,
) -> PoseTrack:
    """Load an external 6-DoF pose track and convert it to HVWE coordinates."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pose path does not exist: {p}")

    fmt = str(format or "auto").strip().lower()
    if fmt == "auto":
        if _resolve_spatialcapture_paths(p) is not None:
            fmt = "spatialcapture_arkit"
        elif p.is_dir() or p.suffix.lower() == ".jsonl":
            fmt = "spectacular_rec"
        elif p.suffix.lower() == ".json":
            fmt = "poses_json"
        elif p.suffix.lower() == ".csv":
            fmt = "csv"
        elif p.suffix.lower() == ".txt":
            fmt = "tum"
        else:
            raise ValueError(f"Cannot auto-detect pose format for {p}")

    if fmt in ("spatialcapture_arkit", "spatialcapture", "arkit"):
        track = _load_spatialcapture_arkit(p, world_convention, cam_convention)
    elif fmt in ("spectacular_rec", "spectacular", "jsonl"):
        track = _load_spectacular_rec(p, world_convention, cam_convention)
    elif fmt in ("poses_json", "json"):
        track = _load_poses_json(p, world_convention, cam_convention)
    elif fmt == "csv":
        track = _load_poses_csv(p, world_convention, cam_convention)
    elif fmt in ("tum", "tum_rgbd"):
        track = _load_tum_txt(p, world_convention, cam_convention)
    else:
        raise ValueError(f"Unsupported pose format: {format!r}")

    # Timestamp zero-basing / explicit offset (applied identically to poses & frame_timestamps)
    if track.poses:
        shift = 0.0
        if time_offset_s is not None:
            shift = float(time_offset_s)
        elif auto_zero_time and track.poses[0].timestamp > 1.0:
            shift = -float(track.poses[0].timestamp)

        if shift != 0.0:
            for ps in track.poses:
                ps.timestamp = float(ps.timestamp + shift)
            track._timestamps = [ps.timestamp for ps in track.poses]
            if track.frame_timestamps is not None:
                track.frame_timestamps = [float(ft + shift) for ft in track.frame_timestamps]

        if float(initial_cam_height_m) != 0.0:
            dh = float(initial_cam_height_m)
            for ps in track.poses:
                ps.t_c2w = ps.t_c2w.copy()
                ps.t_c2w[1] += dh

    return track


__all__ = [
    "CameraIntrinsics",
    "PoseSample",
    "PoseTrack",
    "convert_pose_to_hvwe",
    "detect_upright_rotation_cw_deg",
    "load_poses",
    "rotate_intrinsics",
    "rotate_pose_track_upright",
]
