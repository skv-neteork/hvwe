"""Pure-NumPy + SQLite Deep Sleep multi-episode consolidator for HVWE.

Fuses repeated visits to the same space into a compact, uncertainty-tightened
landmark memory with purely evidence-driven Beta(1, 1) permanence priors
(zero hardcoded class lists), 3-tier visibility-aware absence accounting,
displacement detection, transient ghost pruning, and SQLite persistence.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class DeepSleepConfig:
    """Hyperparameters for DeepSleepConsolidator."""

    mahalanobis_thresh: float = 3.0
    max_match_dist_m: float = 1.0
    iou_thresh: float = 0.10
    sigma_min_m: float = 0.03
    default_sigma_m: float = 0.25
    moved_min_dist_m: float = 0.35
    moved_visual_cos_thresh: float = 0.75
    static_presence_thresh: float = 0.65
    static_stability_thresh: float = 0.70
    static_min_visits: int = 2
    movable_stability_max: float = 0.65
    transient_presence_max: float = 0.45
    prune_transient_min_absent: int = 1
    visibility_radius_m: float = 6.0
    distill_to_property_memory: bool = True
    enable_alignment: bool = True
    align_min_inliers: int = 3
    align_min_inlier_ratio: float = 0.35
    align_dist_tol_m: float = 0.45
    align_dy_tol_m: float = 0.45
    align_inlier_thresh_m: float = 0.55
    align_max_residual_m: float = 0.45
    align_min_baseline_m: float = 0.40


@dataclass
class EpisodeObject:
    """Single observed 3D object from a waking episode."""

    label: str
    xyz: np.ndarray
    size: np.ndarray = field(default_factory=lambda: np.array([0.4, 0.4, 0.4], dtype=np.float64))
    sigma_m: float = 0.25
    confidence: float = 0.85
    obs_count: int = 1
    visual_emb: Optional[np.ndarray] = None
    external_ref: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.label = str(self.label).strip()
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape(3)
        self.size = np.maximum(0.05, np.asarray(self.size, dtype=np.float64).reshape(3))
        self.sigma_m = max(1e-3, float(self.sigma_m))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))
        self.obs_count = max(1, int(self.obs_count))
        if self.visual_emb is not None:
            self.visual_emb = np.asarray(self.visual_emb, dtype=np.float64).reshape(-1)


@dataclass
class EpisodeData:
    """Container for one waking visit/episode to be consolidated."""

    episode_id: str
    space_id: int = 1
    timestamp: float = field(default_factory=time.time)
    objects: List[EpisodeObject] = field(default_factory=list)
    structure: Any = None
    observed_bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None
    camera_trajectory: Optional[np.ndarray] = None


@dataclass
class ConsolidatedLandmark:
    """Persistent multi-visit 3D landmark with Beta(1, 1) permanence evidence."""

    landmark_id: str
    space_id: int
    label: str
    xyz: np.ndarray
    size: np.ndarray
    sigma_m: float
    confidence: float
    visits_seen: int = 1
    visits_absent: int = 0
    moved_count: int = 0
    presence_alpha: float = 1.0
    presence_beta: float = 1.0
    stability_alpha: float = 1.0
    stability_beta: float = 1.0
    permanence: str = "unknown"
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    visual_emb: Optional[np.ndarray] = None
    status: str = "active"

    @property
    def presence_prob(self) -> float:
        return float(self.presence_alpha / max(1e-9, self.presence_alpha + self.presence_beta))

    @property
    def stability_prob(self) -> float:
        return float(self.stability_alpha / max(1e-9, self.stability_alpha + self.stability_beta))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "landmark_id": self.landmark_id,
            "space_id": int(self.space_id),
            "label": self.label,
            "xyz": [round(float(x), 4) for x in self.xyz],
            "size": [round(float(x), 4) for x in self.size],
            "sigma_m": round(float(self.sigma_m), 5),
            "confidence": round(float(self.confidence), 4),
            "visits_seen": int(self.visits_seen),
            "visits_absent": int(self.visits_absent),
            "moved_count": int(self.moved_count),
            "presence_prob": round(self.presence_prob, 4),
            "stability_prob": round(self.stability_prob, 4),
            "permanence": self.permanence,
            "status": self.status,
            "first_seen_ts": float(self.first_seen_ts),
            "last_seen_ts": float(self.last_seen_ts),
        }


@dataclass
class AlignmentInfo:
    """Result of gravity-aligned SE(2)+dy episode-to-memory frame alignment."""

    status: str = "first_episode"  # "first_episode" | "aligned" | "unaligned" | "disabled"
    yaw_deg: float = 0.0
    tx: float = 0.0
    tz: float = 0.0
    dy: float = 0.0
    inliers: int = 0
    inlier_ratio: float = 0.0
    residual_m: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": str(self.status),
            "yaw_deg": round(float(self.yaw_deg), 3),
            "tx": round(float(self.tx), 4),
            "tz": round(float(self.tz), 4),
            "dy": round(float(self.dy), 4),
            "inliers": int(self.inliers),
            "inlier_ratio": round(float(self.inlier_ratio), 4),
            "residual_m": round(float(self.residual_m), 4),
            "reason": str(self.reason),
        }


@dataclass
class SleepReport:
    """Summary of a Deep Sleep consolidation pass."""

    merged_count: int = 0
    created_count: int = 0
    promoted_priors: int = 0
    pruned_noise: int = 0
    preserved_anomalies: List[Dict[str, Any]] = field(default_factory=list)
    sigma_before_mean_m: float = 0.0
    sigma_after_mean_m: float = 0.0
    permanence_counts: Dict[str, int] = field(default_factory=dict)
    world_commits_recorded: int = 0
    alignment: AlignmentInfo = field(default_factory=AlignmentInfo)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "merged_count": int(self.merged_count),
            "created_count": int(self.created_count),
            "promoted_priors": int(self.promoted_priors),
            "pruned_noise": int(self.pruned_noise),
            "preserved_anomalies": list(self.preserved_anomalies),
            "sigma_before_mean_m": round(float(self.sigma_before_mean_m), 5),
            "sigma_after_mean_m": round(float(self.sigma_after_mean_m), 5),
            "permanence_counts": dict(self.permanence_counts),
            "world_commits_recorded": int(self.world_commits_recorded),
            "alignment": self.alignment.to_dict(),
        }


def _norm_label(label: str) -> str:
    return str(label or "").strip().lower()


def _aabb_iou_3d(
    c1: np.ndarray,
    s1: np.ndarray,
    c2: np.ndarray,
    s2: np.ndarray,
) -> float:
    lo1, hi1 = c1 - 0.5 * s1, c1 + 0.5 * s1
    lo2, hi2 = c2 - 0.5 * s2, c2 + 0.5 * s2
    inter = np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2))
    vol_i = float(inter[0] * inter[1] * inter[2])
    if vol_i <= 0.0:
        return 0.0
    vol1 = float(s1[0] * s1[1] * s1[2])
    vol2 = float(s2[0] * s2[1] * s2[2])
    denom = vol1 + vol2 - vol_i
    return float(vol_i / denom) if denom > 1e-12 else 0.0


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        return -1.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return -1.0
    return float(np.dot(va, vb) / (na * nb))


class DeepSleepConsolidator:
    """Offline multi-episode spatial & permanence consolidator backed by SQLite."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        property_memory: Any = None,
        world_history: Any = None,
        config: Optional[DeepSleepConfig] = None,
    ) -> None:
        self.conn = conn
        self.property_memory = property_memory
        self.world_history = world_history
        self.config = config or DeepSleepConfig()
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_sleep_landmarks (
                landmark_id     TEXT PRIMARY KEY,
                space_id        INTEGER NOT NULL,
                label           TEXT NOT NULL,
                xyz_json        TEXT NOT NULL,
                size_json       TEXT NOT NULL,
                sigma_m         REAL NOT NULL,
                confidence      REAL NOT NULL,
                visits_seen     INTEGER NOT NULL,
                visits_absent   INTEGER NOT NULL,
                moved_count     INTEGER NOT NULL,
                presence_alpha  REAL NOT NULL,
                presence_beta   REAL NOT NULL,
                stability_alpha REAL NOT NULL,
                stability_beta  REAL NOT NULL,
                permanence      TEXT NOT NULL,
                first_seen_ts   REAL NOT NULL,
                last_seen_ts    REAL NOT NULL,
                visual_emb_json TEXT,
                status          TEXT NOT NULL DEFAULT 'active'
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ds_landmarks_space "
            "ON deep_sleep_landmarks(space_id, label)"
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_sleep_episodes (
                episode_id   TEXT PRIMARY KEY,
                space_id     INTEGER NOT NULL,
                timestamp    REAL NOT NULL,
                n_objects    INTEGER NOT NULL,
                report_json  TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    # ------------------------------------------------------------------ persistence

    def _row_to_landmark(self, row: Tuple[Any, ...]) -> ConsolidatedLandmark:
        emb = json.loads(row[17]) if row[17] else None
        return ConsolidatedLandmark(
            landmark_id=str(row[0]),
            space_id=int(row[1]),
            label=str(row[2]),
            xyz=np.asarray(json.loads(row[3]), dtype=np.float64).reshape(3),
            size=np.asarray(json.loads(row[4]), dtype=np.float64).reshape(3),
            sigma_m=float(row[5]),
            confidence=float(row[6]),
            visits_seen=int(row[7]),
            visits_absent=int(row[8]),
            moved_count=int(row[9]),
            presence_alpha=float(row[10]),
            presence_beta=float(row[11]),
            stability_alpha=float(row[12]),
            stability_beta=float(row[13]),
            permanence=str(row[14]),
            first_seen_ts=float(row[15]),
            last_seen_ts=float(row[16]),
            visual_emb=np.asarray(emb, dtype=np.float64) if emb is not None else None,
            status=str(row[18]),
        )

    def get_landmarks(self, space_id: Optional[int] = None) -> List[ConsolidatedLandmark]:
        if space_id is not None:
            rows = self.conn.execute(
                "SELECT landmark_id, space_id, label, xyz_json, size_json, sigma_m, confidence, "
                "visits_seen, visits_absent, moved_count, presence_alpha, presence_beta, "
                "stability_alpha, stability_beta, permanence, first_seen_ts, last_seen_ts, "
                "visual_emb_json, status FROM deep_sleep_landmarks WHERE space_id = ? "
                "ORDER BY first_seen_ts ASC, landmark_id ASC",
                (int(space_id),),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT landmark_id, space_id, label, xyz_json, size_json, sigma_m, confidence, "
                "visits_seen, visits_absent, moved_count, presence_alpha, presence_beta, "
                "stability_alpha, stability_beta, permanence, first_seen_ts, last_seen_ts, "
                "visual_emb_json, status FROM deep_sleep_landmarks "
                "ORDER BY space_id ASC, first_seen_ts ASC, landmark_id ASC"
            ).fetchall()
        return [self._row_to_landmark(r) for r in rows]

    def _upsert_landmark(self, lm: ConsolidatedLandmark) -> None:
        emb_json = json.dumps(lm.visual_emb.tolist()) if lm.visual_emb is not None else None
        self.conn.execute(
            """
            INSERT INTO deep_sleep_landmarks (
                landmark_id, space_id, label, xyz_json, size_json, sigma_m, confidence,
                visits_seen, visits_absent, moved_count, presence_alpha, presence_beta,
                stability_alpha, stability_beta, permanence, first_seen_ts, last_seen_ts,
                visual_emb_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(landmark_id) DO UPDATE SET
                label=excluded.label,
                xyz_json=excluded.xyz_json,
                size_json=excluded.size_json,
                sigma_m=excluded.sigma_m,
                confidence=excluded.confidence,
                visits_seen=excluded.visits_seen,
                visits_absent=excluded.visits_absent,
                moved_count=excluded.moved_count,
                presence_alpha=excluded.presence_alpha,
                presence_beta=excluded.presence_beta,
                stability_alpha=excluded.stability_alpha,
                stability_beta=excluded.stability_beta,
                permanence=excluded.permanence,
                last_seen_ts=excluded.last_seen_ts,
                visual_emb_json=excluded.visual_emb_json,
                status=excluded.status
            """,
            (
                lm.landmark_id,
                int(lm.space_id),
                lm.label,
                json.dumps(lm.xyz.tolist()),
                json.dumps(lm.size.tolist()),
                float(lm.sigma_m),
                float(lm.confidence),
                int(lm.visits_seen),
                int(lm.visits_absent),
                int(lm.moved_count),
                float(lm.presence_alpha),
                float(lm.presence_beta),
                float(lm.stability_alpha),
                float(lm.stability_beta),
                lm.permanence,
                float(lm.first_seen_ts),
                float(lm.last_seen_ts),
                emb_json,
                lm.status,
            ),
        )

    def _delete_landmark(self, landmark_id: str) -> None:
        self.conn.execute(
            "DELETE FROM deep_sleep_landmarks WHERE landmark_id = ?",
            (str(landmark_id),),
        )

    def _count_prior_episodes(self, space_id: int) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM deep_sleep_episodes WHERE space_id = ?",
            (int(space_id),),
        ).fetchone()
        return int(row[0]) if row else 0

    # ------------------------------------------------------------------ core steps

    @staticmethod
    def _kabsch_2d(src_xz: np.ndarray, dst_xz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Closed-form proper 2D rigid transform R (det=+1) and t minimizing ||R @ src + t - dst||."""
        p_mean = np.mean(src_xz, axis=0)
        q_mean = np.mean(dst_xz, axis=0)
        pc = src_xz - p_mean
        qc = dst_xz - q_mean
        H = pc.T @ qc
        U, _S, Vt = np.linalg.svd(H)
        V = Vt.T
        R = V @ U.T
        if float(np.linalg.det(R)) < 0.0:
            V[:, -1] *= -1.0
            R = V @ U.T
        t = q_mean - R @ p_mean
        return R, t

    @staticmethod
    def _apply_se2_dy_episode(
        episode: EpisodeData,
        R: np.ndarray,
        t_xz: np.ndarray,
        dy: float,
    ) -> EpisodeData:
        """Return a transformed copy of EpisodeData in the memory frame."""
        new_objs: List[EpisodeObject] = []
        for obj in episode.objects:
            xz_new = R @ obj.xyz[[0, 2]] + t_xz
            xyz_new = np.array([float(xz_new[0]), float(obj.xyz[1]) + float(dy), float(xz_new[1])], dtype=np.float64)
            new_objs.append(
                EpisodeObject(
                    label=obj.label,
                    xyz=xyz_new,
                    size=obj.size.copy(),
                    sigma_m=obj.sigma_m,
                    confidence=obj.confidence,
                    obs_count=obj.obs_count,
                    visual_emb=obj.visual_emb.copy() if obj.visual_emb is not None else None,
                    external_ref=obj.external_ref,
                    metadata=dict(obj.metadata),
                )
            )

        new_bounds = episode.observed_bounds
        if episode.observed_bounds is not None:
            bmin = np.asarray(episode.observed_bounds[0], dtype=np.float64).reshape(3)
            bmax = np.asarray(episode.observed_bounds[1], dtype=np.float64).reshape(3)
            corners = np.array(
                [
                    [x, y, z]
                    for x in (bmin[0], bmax[0])
                    for y in (bmin[1], bmax[1])
                    for z in (bmin[2], bmax[2])
                ],
                dtype=np.float64,
            )
            c_xz = corners[:, [0, 2]] @ R.T + t_xz[None, :]
            c_y = corners[:, 1] + float(dy)
            c_all = np.stack([c_xz[:, 0], c_y, c_xz[:, 1]], axis=1)
            new_bounds = (c_all.min(axis=0).tolist(), c_all.max(axis=0).tolist())

        new_traj = episode.camera_trajectory
        if episode.camera_trajectory is not None:
            traj = np.asarray(episode.camera_trajectory, dtype=np.float64).reshape(-1, 3)
            if len(traj) > 0:
                t_xz_all = traj[:, [0, 2]] @ R.T + t_xz[None, :]
                t_y_all = traj[:, 1] + float(dy)
                new_traj = np.stack([t_xz_all[:, 0], t_y_all, t_xz_all[:, 1]], axis=1)
            else:
                new_traj = traj.copy()

        return EpisodeData(
            episode_id=episode.episode_id,
            space_id=episode.space_id,
            timestamp=episode.timestamp,
            objects=new_objs,
            structure=episode.structure,
            observed_bounds=new_bounds,
            camera_trajectory=new_traj,
        )

    def _align_episode_frame(
        self,
        episode: EpisodeData,
        existing: Optional[Sequence[ConsolidatedLandmark]] = None,
    ) -> Tuple[EpisodeData, AlignmentInfo]:
        """Gravity-aligned SE(2)+dy alignment of an episode into memory landmark frame.

        Uses same-label pairwise distance-preservation voting + 2D Kabsch refinement
        with CoMP-style safe refusal when geometrically consistent inliers are insufficient.
        """
        cfg = self.config
        if not cfg.enable_alignment:
            return episode, AlignmentInfo(status="disabled", reason="alignment_disabled")

        mem = list(existing) if existing is not None else self.get_landmarks(space_id=int(episode.space_id))
        if not mem:
            return episode, AlignmentInfo(status="first_episode", reason="empty_memory")
        if not episode.objects:
            return episode, AlignmentInfo(status="unaligned", reason="empty_episode")

        # Candidate same-label correspondences (mem_idx, ep_idx)
        cands: List[Tuple[int, int]] = []
        for li, lm in enumerate(mem):
            lm_lbl = _norm_label(lm.label)
            for oi, obj in enumerate(episode.objects):
                if _norm_label(obj.label) == lm_lbl:
                    cands.append((li, oi))

        min_inliers = max(2, int(cfg.align_min_inliers))
        if len(cands) < min_inliers:
            return episode, AlignmentInfo(
                status="unaligned",
                reason=f"insufficient_candidates:{len(cands)}<{min_inliers}",
            )

        mem_xyz = np.array([lm.xyz for lm in mem], dtype=np.float64)
        ep_xyz = np.array([o.xyz for o in episode.objects], dtype=np.float64)
        inlier_thr = float(cfg.align_inlier_thresh_m)
        dy_tol = float(cfg.align_dy_tol_m)
        dist_tol = float(cfg.align_dist_tol_m)
        min_base = float(cfg.align_min_baseline_m)

        def _score_transform(R_mat: np.ndarray, t_vec: np.ndarray, dy_val: float) -> Tuple[List[Tuple[int, int]], float]:
            pred_xz = ep_xyz[:, [0, 2]] @ R_mat.T + t_vec[None, :]
            pred_y = ep_xyz[:, 1] + dy_val
            pred = np.stack([pred_xz[:, 0], pred_y, pred_xz[:, 1]], axis=1)
            scored: List[Tuple[float, int, int]] = []
            for li, oi in cands:
                if abs(float(pred[oi, 1] - mem_xyz[li, 1])) > dy_tol:
                    continue
                err = float(np.linalg.norm(pred[oi] - mem_xyz[li]))
                if err <= inlier_thr:
                    scored.append((err, li, oi))
            scored.sort(key=lambda x: x[0])
            used_l: set = set()
            used_o: set = set()
            inliers: List[Tuple[int, int]] = []
            sq_errs: List[float] = []
            for err, li, oi in scored:
                if li in used_l or oi in used_o:
                    continue
                used_l.add(li)
                used_o.add(oi)
                inliers.append((li, oi))
                sq_errs.append(err * err)
            rms = math.sqrt(sum(sq_errs) / len(sq_errs)) if sq_errs else float("inf")
            return inliers, rms

        best_inliers: List[Tuple[int, int]] = []
        best_rms: float = float("inf")
        best_tf: Optional[Tuple[np.ndarray, np.ndarray, float]] = None

        # Always evaluate identity hypothesis first (already-aligned frames)
        id_R = np.eye(2, dtype=np.float64)
        id_t = np.zeros(2, dtype=np.float64)
        id_inl, id_rms = _score_transform(id_R, id_t, 0.0)
        if id_inl:
            best_inliers, best_rms, best_tf = id_inl, id_rms, (id_R, id_t, 0.0)

        # Pairwise distance-preservation hypotheses
        n_c = len(cands)
        for a in range(n_c):
            li1, oi1 = cands[a]
            for b in range(a + 1, n_c):
                li2, oi2 = cands[b]
                if li1 == li2 or oi1 == oi2:
                    continue
                vq = mem_xyz[li2, [0, 2]] - mem_xyz[li1, [0, 2]]
                vp = ep_xyz[oi2, [0, 2]] - ep_xyz[oi1, [0, 2]]
                dq = float(np.linalg.norm(vq))
                dp = float(np.linalg.norm(vp))
                if dq < min_base or dp < min_base:
                    continue
                if abs(dq - dp) > dist_tol:
                    continue
                dy_q = float(mem_xyz[li2, 1] - mem_xyz[li1, 1])
                dy_p = float(ep_xyz[oi2, 1] - ep_xyz[oi1, 1])
                if abs(dy_q - dy_p) > dy_tol:
                    continue

                uq = vq / dq
                up = vp / dp
                c_ang = float(np.dot(up, uq))
                s_ccw = float(up[0] * uq[1] - up[1] * uq[0])
                R_h = np.array([[c_ang, -s_ccw], [s_ccw, c_ang]], dtype=np.float64)
                t_h = 0.5 * (
                    (mem_xyz[li1, [0, 2]] - R_h @ ep_xyz[oi1, [0, 2]])
                    + (mem_xyz[li2, [0, 2]] - R_h @ ep_xyz[oi2, [0, 2]])
                )
                dy_h = 0.5 * (
                    float(mem_xyz[li1, 1] - ep_xyz[oi1, 1])
                    + float(mem_xyz[li2, 1] - ep_xyz[oi2, 1])
                )

                inl, rms = _score_transform(R_h, t_h, dy_h)
                if len(inl) > len(best_inliers) or (len(inl) == len(best_inliers) and rms < best_rms):
                    best_inliers, best_rms, best_tf = inl, rms, (R_h, t_h, dy_h)

        denom = max(1, min(len(mem), len(episode.objects)))
        if best_tf is None or len(best_inliers) < min_inliers:
            return episode, AlignmentInfo(
                status="unaligned",
                inliers=len(best_inliers),
                inlier_ratio=float(len(best_inliers) / denom),
                residual_m=0.0 if not math.isfinite(best_rms) else float(best_rms),
                reason=f"insufficient_inliers:{len(best_inliers)}<{min_inliers}",
            )

        # 2D Kabsch least-squares refinement + 1 re-matching pass
        R_ref, t_ref, dy_ref = best_tf
        for _ in range(2):
            src_xz = np.array([ep_xyz[oi, [0, 2]] for _li, oi in best_inliers], dtype=np.float64)
            dst_xz = np.array([mem_xyz[li, [0, 2]] for li, _oi in best_inliers], dtype=np.float64)
            R_ref, t_ref = self._kabsch_2d(src_xz, dst_xz)
            dy_ref = float(np.median([mem_xyz[li, 1] - ep_xyz[oi, 1] for li, oi in best_inliers]))
            new_inl, new_rms = _score_transform(R_ref, t_ref, dy_ref)
            if len(new_inl) >= len(best_inliers):
                best_inliers, best_rms = new_inl, new_rms
            else:
                break

        inlier_ratio = float(len(best_inliers) / denom)
        yaw_deg = float(math.degrees(math.atan2(float(R_ref[0, 1]), float(R_ref[0, 0]))))

        # CoMP-style safe refusal gates
        if len(best_inliers) < min_inliers:
            return episode, AlignmentInfo(
                status="unaligned",
                yaw_deg=yaw_deg,
                tx=float(t_ref[0]),
                tz=float(t_ref[1]),
                dy=float(dy_ref),
                inliers=len(best_inliers),
                inlier_ratio=inlier_ratio,
                residual_m=float(best_rms) if math.isfinite(best_rms) else 0.0,
                reason=f"insufficient_inliers:{len(best_inliers)}<{min_inliers}",
            )
        if inlier_ratio < float(cfg.align_min_inlier_ratio):
            return episode, AlignmentInfo(
                status="unaligned",
                yaw_deg=yaw_deg,
                tx=float(t_ref[0]),
                tz=float(t_ref[1]),
                dy=float(dy_ref),
                inliers=len(best_inliers),
                inlier_ratio=inlier_ratio,
                residual_m=float(best_rms),
                reason=f"low_inlier_ratio:{inlier_ratio:.3f}<{cfg.align_min_inlier_ratio:.3f}",
            )
        if not math.isfinite(best_rms) or best_rms > float(cfg.align_max_residual_m):
            return episode, AlignmentInfo(
                status="unaligned",
                yaw_deg=yaw_deg,
                tx=float(t_ref[0]),
                tz=float(t_ref[1]),
                dy=float(dy_ref),
                inliers=len(best_inliers),
                inlier_ratio=inlier_ratio,
                residual_m=float(best_rms) if math.isfinite(best_rms) else 0.0,
                reason=f"high_residual:{best_rms:.3f}>{cfg.align_max_residual_m:.3f}",
            )

        aligned_ep = self._apply_se2_dy_episode(episode, R_ref, t_ref, dy_ref)
        return aligned_ep, AlignmentInfo(
            status="aligned",
            yaw_deg=yaw_deg,
            tx=float(t_ref[0]),
            tz=float(t_ref[1]),
            dy=float(dy_ref),
            inliers=len(best_inliers),
            inlier_ratio=inlier_ratio,
            residual_m=float(best_rms),
            reason="ok",
        )

    def _is_position_observed(self, pos_world: np.ndarray, episode: EpisodeData) -> bool:
        """3-tier visibility check; returns False (no absence penalty) if no coverage data."""
        p = np.asarray(pos_world, dtype=np.float64).reshape(3)

        # Tier 1: explicit StructuralMap free-space carving
        if episode.structure is not None and hasattr(episode.structure, "is_free_at"):
            return bool(episode.structure.is_free_at(p, radius_m=0.25))

        # Tier 2: explicit observed 3D bounding box
        if episode.observed_bounds is not None:
            bmin = np.asarray(episode.observed_bounds[0], dtype=np.float64).reshape(3)
            bmax = np.asarray(episode.observed_bounds[1], dtype=np.float64).reshape(3)
            return bool(np.all(p >= bmin) and np.all(p <= bmax))

        # Tier 3: camera trajectory proximity
        if episode.camera_trajectory is not None:
            traj = np.asarray(episode.camera_trajectory, dtype=np.float64).reshape(-1, 3)
            if len(traj) > 0:
                dists = np.linalg.norm(traj - p[None, :], axis=1)
                return bool(float(np.min(dists)) <= self.config.visibility_radius_m)

        # No coverage info provided -> unseen = unobserved (zero absence penalty)
        return False

    def _classify_permanence(self, lm: ConsolidatedLandmark) -> str:
        """Purely evidence-driven permanence classification from Beta(1, 1) accumulators."""
        cfg = self.config
        p_pres = lm.presence_prob
        p_stab = lm.stability_prob

        if lm.moved_count >= 1 or (lm.visits_seen >= 2 and p_stab < cfg.movable_stability_max):
            return "movable"
        if (
            lm.visits_seen >= cfg.static_min_visits
            and p_pres >= cfg.static_presence_thresh
            and p_stab >= cfg.static_stability_thresh
        ):
            return "static_landmark"
        if (
            lm.visits_seen <= 1
            and lm.visits_absent >= cfg.prune_transient_min_absent
            and p_pres <= 0.55
        ):
            return "transient"
        if p_pres < cfg.transient_presence_max and lm.visits_absent >= 2:
            return "transient"
        return "unknown"

    def _fuse_landmark(self, lm: ConsolidatedLandmark, obj: EpisodeObject, ts: float) -> None:
        """Inverse-variance (precision-weighted) Gaussian fusion tightening sigma."""
        s_min = self.config.sigma_min_m
        s0 = max(s_min, float(lm.sigma_m))
        s1 = max(s_min, float(obj.sigma_m))
        tau0 = 1.0 / (s0 * s0)
        tau1 = 1.0 / (s1 * s1)
        tau_new = tau0 + tau1

        lm.xyz = (tau0 * lm.xyz + tau1 * obj.xyz) / tau_new
        lm.sigma_m = max(s_min, math.sqrt(1.0 / tau_new))
        lm.size = (tau0 * lm.size + tau1 * obj.size) / tau_new
        lm.confidence = float(np.clip((tau0 * lm.confidence + tau1 * obj.confidence) / tau_new, 0.0, 1.0))

        if obj.visual_emb is not None:
            if lm.visual_emb is not None and lm.visual_emb.shape == obj.visual_emb.shape:
                fused_e = (tau0 * lm.visual_emb + tau1 * obj.visual_emb) / tau_new
                n = float(np.linalg.norm(fused_e))
                lm.visual_emb = fused_e / n if n > 1e-12 else fused_e
            else:
                n = float(np.linalg.norm(obj.visual_emb))
                lm.visual_emb = obj.visual_emb / n if n > 1e-12 else obj.visual_emb.copy()

        lm.visits_seen += 1
        lm.presence_alpha += 1.0
        lm.stability_alpha += 1.0
        lm.last_seen_ts = float(ts)
        lm.status = "active"

    def _distill_prior(self, lm: ConsolidatedLandmark) -> bool:
        if self.property_memory is None or not self.config.distill_to_property_memory:
            return False
        if lm.permanence not in ("static_landmark", "movable"):
            return False
        if hasattr(self.property_memory, "teach_instance"):
            self.property_memory.teach_instance(
                lm.landmark_id,
                lm.label,
                "permanence",
                lm.permanence,
                lod="L2",
                strength=float(lm.visits_seen),
            )
            self.property_memory.teach_instance(
                lm.landmark_id,
                lm.label,
                "movable" if lm.permanence == "movable" else "static_landmark",
                1.0 - lm.stability_prob if lm.permanence == "movable" else lm.stability_prob,
                lod="L2",
                strength=float(lm.visits_seen),
            )
            return True
        return False

    def consolidate_episode(self, episode: EpisodeData) -> SleepReport:
        """Consolidate one waking episode into persistent SQLite landmark memory."""
        cfg = self.config
        space_id = int(episode.space_id)
        ts = float(episode.timestamp)
        prior_episodes = self._count_prior_episodes(space_id)

        existing = self.get_landmarks(space_id=space_id)
        ep, align_info = self._align_episode_frame(episode, existing=existing)
        is_unaligned = align_info.status == "unaligned"

        sigma_before = (
            float(np.mean([lm.sigma_m for lm in existing]))
            if existing
            else (float(np.mean([o.sigma_m for o in ep.objects])) if ep.objects else 0.0)
        )

        # 1. Same-frame Mahalanobis + AABB IoU matching (skipped when episode frame is unaligned)
        candidates: List[Tuple[float, int, int]] = []
        if not is_unaligned:
            for li, lm in enumerate(existing):
                lm_lbl = _norm_label(lm.label)
                for oi, obj in enumerate(ep.objects):
                    if _norm_label(obj.label) != lm_lbl:
                        continue
                    dist = float(np.linalg.norm(obj.xyz - lm.xyz))
                    comb_sigma = math.sqrt(lm.sigma_m ** 2 + obj.sigma_m ** 2)
                    d_maha = dist / max(1e-6, comb_sigma)
                    iou = _aabb_iou_3d(lm.xyz, lm.size, obj.xyz, obj.size)
                    if (d_maha <= cfg.mahalanobis_thresh and dist <= cfg.max_match_dist_m) or (
                        iou >= cfg.iou_thresh and dist <= cfg.max_match_dist_m * 1.5
                    ):
                        score = d_maha - iou
                        candidates.append((score, li, oi))

        candidates.sort(key=lambda x: x[0])
        matched_lms: set = set()
        matched_objs: set = set()
        merged_count = 0
        updated_delta: Dict[str, Any] = {}

        for _score, li, oi in candidates:
            if li in matched_lms or oi in matched_objs:
                continue
            matched_lms.add(li)
            matched_objs.add(oi)
            lm = existing[li]
            self._fuse_landmark(lm, ep.objects[oi], ts)
            merged_count += 1
            updated_delta[lm.landmark_id] = {
                "label": lm.label,
                "xyz": [round(float(x), 4) for x in lm.xyz],
                "sigma_m": round(float(lm.sigma_m), 5),
            }

        # 2. Displaced matching (MOVED_LANDMARK)
        unmatched_lms = [i for i in range(len(existing)) if i not in matched_lms]
        unmatched_objs = [j for j in range(len(ep.objects)) if j not in matched_objs]
        preserved_anomalies: List[Dict[str, Any]] = []

        # 2a. Visual embedding matching first (cos >= 0.75)
        emb_pairs: List[Tuple[float, int, int]] = []
        for li in unmatched_lms:
            lm = existing[li]
            if lm.visual_emb is None:
                continue
            for oi in unmatched_objs:
                obj = ep.objects[oi]
                if obj.visual_emb is None or _norm_label(obj.label) != _norm_label(lm.label):
                    continue
                dist = float(np.linalg.norm(obj.xyz - lm.xyz))
                if dist < cfg.moved_min_dist_m:
                    continue
                csim = _cosine_sim(lm.visual_emb, obj.visual_emb)
                if csim >= cfg.moved_visual_cos_thresh:
                    emb_pairs.append((-csim, li, oi))
        emb_pairs.sort(key=lambda x: x[0])

        moved_lms: set = set()
        moved_objs: set = set()
        for neg_sim, li, oi in emb_pairs:
            if li in moved_lms or oi in moved_objs:
                continue
            moved_lms.add(li)
            moved_objs.add(oi)
            lm = existing[li]
            obj = ep.objects[oi]
            old_xyz = lm.xyz.copy()
            shift_m = float(np.linalg.norm(obj.xyz - old_xyz))
            lm.xyz = obj.xyz.copy()
            lm.sigma_m = max(cfg.sigma_min_m, float(obj.sigma_m))
            lm.moved_count += 1
            lm.visits_seen += 1
            lm.presence_alpha += 1.0
            lm.stability_beta += 1.0
            lm.last_seen_ts = ts
            lm.status = "moved"
            preserved_anomalies.append(
                {
                    "kind": "MOVED_LANDMARK",
                    "landmark_id": lm.landmark_id,
                    "label": lm.label,
                    "from_xyz": [round(float(x), 4) for x in old_xyz],
                    "to_xyz": [round(float(x), 4) for x in lm.xyz],
                    "shift_m": round(shift_m, 4),
                    "visual_cosine_sim": round(-neg_sim, 4),
                }
            )
            updated_delta[lm.landmark_id] = {
                "label": lm.label,
                "xyz": [round(float(x), 4) for x in lm.xyz],
                "moved": True,
            }

        # 2b. Geometry-only fallback: ONLY when aligned, unique 1-to-1 unmatched same-label pair
        #     in same space, AND old position was observed empty.
        if not is_unaligned:
            rem_lms_by_lbl: Dict[str, List[int]] = {}
            for li in unmatched_lms:
                if li not in moved_lms:
                    rem_lms_by_lbl.setdefault(_norm_label(existing[li].label), []).append(li)
            rem_objs_by_lbl: Dict[str, List[int]] = {}
            for oi in unmatched_objs:
                if oi not in moved_objs:
                    rem_objs_by_lbl.setdefault(_norm_label(ep.objects[oi].label), []).append(oi)

            for lbl, l_list in rem_lms_by_lbl.items():
                o_list = rem_objs_by_lbl.get(lbl, [])
                if len(l_list) == 1 and len(o_list) == 1:
                    li = l_list[0]
                    oi = o_list[0]
                    lm = existing[li]
                    obj = ep.objects[oi]
                    # If both have embeddings, they already failed the 0.75 threshold above.
                    if lm.visual_emb is not None and obj.visual_emb is not None:
                        continue
                    dist = float(np.linalg.norm(obj.xyz - lm.xyz))
                    if dist >= cfg.moved_min_dist_m and self._is_position_observed(lm.xyz, ep):
                        moved_lms.add(li)
                        moved_objs.add(oi)
                        old_xyz = lm.xyz.copy()
                        lm.xyz = obj.xyz.copy()
                        lm.sigma_m = max(cfg.sigma_min_m, float(obj.sigma_m))
                        lm.moved_count += 1
                        lm.visits_seen += 1
                        lm.presence_alpha += 1.0
                        lm.stability_beta += 1.0
                        lm.last_seen_ts = ts
                        lm.status = "moved"
                        preserved_anomalies.append(
                            {
                                "kind": "MOVED_LANDMARK",
                                "landmark_id": lm.landmark_id,
                                "label": lm.label,
                                "from_xyz": [round(float(x), 4) for x in old_xyz],
                                "to_xyz": [round(float(x), 4) for x in lm.xyz],
                                "shift_m": round(dist, 4),
                            }
                        )
                        updated_delta[lm.landmark_id] = {
                            "label": lm.label,
                            "xyz": [round(float(x), 4) for x in lm.xyz],
                            "moved": True,
                        }

        matched_lms |= moved_lms
        matched_objs |= moved_objs

        # 3. Remaining unmatched existing landmarks -> 3-tier visibility check (only when aligned)
        if not is_unaligned:
            for li, lm in enumerate(existing):
                if li in matched_lms:
                    continue
                if self._is_position_observed(lm.xyz, ep):
                    lm.visits_absent += 1
                    lm.presence_beta += 1.0
                    if lm.visits_seen >= cfg.static_min_visits or lm.permanence in ("static_landmark", "movable"):
                        lm.status = "missing"
                        preserved_anomalies.append(
                            {
                                "kind": "MISSING_LANDMARK",
                                "landmark_id": lm.landmark_id,
                                "label": lm.label,
                                "xyz": [round(float(x), 4) for x in lm.xyz],
                                "visits_seen": int(lm.visits_seen),
                                "visits_absent": int(lm.visits_absent),
                            }
                        )

        # 4. Remaining unmatched incoming objects -> create new landmarks
        created_lms: List[ConsolidatedLandmark] = []
        added_delta: Dict[str, Any] = {}
        for oi, obj in enumerate(ep.objects):
            if oi in matched_objs:
                continue
            lid = f"lm_{space_id}_{uuid.uuid4().hex[:10]}"
            emb = None
            if obj.visual_emb is not None:
                n = float(np.linalg.norm(obj.visual_emb))
                emb = obj.visual_emb / n if n > 1e-12 else obj.visual_emb.copy()
            new_lm = ConsolidatedLandmark(
                landmark_id=lid,
                space_id=space_id,
                label=obj.label,
                xyz=obj.xyz.copy(),
                size=obj.size.copy(),
                sigma_m=max(cfg.sigma_min_m, float(obj.sigma_m)),
                confidence=float(obj.confidence),
                visits_seen=1,
                visits_absent=0,
                moved_count=0,
                presence_alpha=2.0,  # Beta(1, 1) + 1 observed presence
                presence_beta=1.0,
                stability_alpha=2.0,  # Beta(1, 1) + 1 initial placement
                stability_beta=1.0,
                permanence="unknown",
                first_seen_ts=ts,
                last_seen_ts=ts,
                visual_emb=emb,
                status="active",
            )
            created_lms.append(new_lm)
            added_delta[lid] = {
                "label": new_lm.label,
                "xyz": [round(float(x), 4) for x in new_lm.xyz],
                "sigma_m": round(float(new_lm.sigma_m), 5),
            }
            if prior_episodes >= 1 and not is_unaligned:
                preserved_anomalies.append(
                    {
                        "kind": "NEW_LANDMARK",
                        "landmark_id": lid,
                        "label": new_lm.label,
                        "xyz": [round(float(x), 4) for x in new_lm.xyz],
                    }
                )

        # 5. Classify permanence, prune transient ghosts, distill priors, persist
        all_lms = existing + created_lms
        pruned_noise = 0
        promoted_priors = 0
        removed_ids: List[str] = []
        surviving: List[ConsolidatedLandmark] = []

        for lm in all_lms:
            prev_perm = lm.permanence
            lm.permanence = self._classify_permanence(lm)
            is_transient_ghost = (
                lm.permanence == "transient"
                and lm.visits_seen <= 1
                and lm.visits_absent >= cfg.prune_transient_min_absent
                and lm.moved_count == 0
            )
            if is_transient_ghost:
                self._delete_landmark(lm.landmark_id)
                removed_ids.append(lm.landmark_id)
                pruned_noise += 1
                continue

            self._upsert_landmark(lm)
            surviving.append(lm)
            if lm.permanence != prev_perm and lm.permanence in ("static_landmark", "movable"):
                promoted_priors += 1
                self._distill_prior(lm)
            elif lm.permanence in ("static_landmark", "movable") and lm.landmark_id in updated_delta:
                self._distill_prior(lm)

        if self.property_memory is not None and hasattr(self.property_memory, "flush"):
            self.property_memory.flush()

        # 6. Record episode & optional WorldHistory commit
        sigma_after = float(np.mean([lm.sigma_m for lm in surviving])) if surviving else 0.0
        perm_counts: Dict[str, int] = {}
        for lm in surviving:
            perm_counts[lm.permanence] = perm_counts.get(lm.permanence, 0) + 1

        world_commits = 0
        if self.world_history is not None and hasattr(self.world_history, "record_commit"):
            delta: Dict[str, Any] = {}
            if added_delta:
                delta["added"] = added_delta
            if updated_delta:
                delta["updated"] = updated_delta
            if removed_ids:
                delta["removed"] = removed_ids
            if preserved_anomalies:
                delta["anomalies"] = preserved_anomalies
            if delta:
                self.world_history.record_commit(
                    scene_id=f"space_{space_id}",
                    delta=delta,
                    summary=f"deep_sleep ep={ep.episode_id} merged={merged_count} created={len(created_lms)} pruned={pruned_noise}",
                    timestamp=ts,
                )
                world_commits = 1

        report = SleepReport(
            merged_count=merged_count,
            created_count=len(created_lms),
            promoted_priors=promoted_priors,
            pruned_noise=pruned_noise,
            preserved_anomalies=preserved_anomalies,
            sigma_before_mean_m=sigma_before,
            sigma_after_mean_m=sigma_after,
            permanence_counts=perm_counts,
            world_commits_recorded=world_commits,
            alignment=align_info,
        )

        self.conn.execute(
            """
            INSERT OR REPLACE INTO deep_sleep_episodes (
                episode_id, space_id, timestamp, n_objects, report_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(ep.episode_id),
                space_id,
                ts,
                len(ep.objects),
                json.dumps(report.to_dict(), ensure_ascii=False, separators=(",", ":")),
            ),
        )
        self.conn.commit()
        return report

    def consolidate_episodes(self, episodes: Sequence[EpisodeData]) -> SleepReport:
        """Consolidate a sequence of episodes in chronological order and aggregate the report."""
        ordered = sorted(episodes, key=lambda e: float(e.timestamp))
        if not ordered:
            return SleepReport()
        total_merged = 0
        total_created = 0
        total_promoted = 0
        total_pruned = 0
        total_commits = 0
        all_anomalies: List[Dict[str, Any]] = []
        first_sigma_before: Optional[float] = None
        last_report = SleepReport()

        for ep in ordered:
            rep = self.consolidate_episode(ep)
            if first_sigma_before is None:
                first_sigma_before = rep.sigma_before_mean_m
            total_merged += rep.merged_count
            total_created += rep.created_count
            total_promoted += rep.promoted_priors
            total_pruned += rep.pruned_noise
            total_commits += rep.world_commits_recorded
            all_anomalies.extend(rep.preserved_anomalies)
            last_report = rep

        return SleepReport(
            merged_count=total_merged,
            created_count=total_created,
            promoted_priors=total_promoted,
            pruned_noise=total_pruned,
            preserved_anomalies=all_anomalies,
            sigma_before_mean_m=float(first_sigma_before or 0.0),
            sigma_after_mean_m=last_report.sigma_after_mean_m,
            permanence_counts=last_report.permanence_counts,
            world_commits_recorded=total_commits,
            alignment=last_report.alignment,
        )


__all__ = [
    "DeepSleepConfig",
    "EpisodeObject",
    "EpisodeData",
    "ConsolidatedLandmark",
    "AlignmentInfo",
    "SleepReport",
    "DeepSleepConsolidator",
]
