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
    moved_max_geom_dist_m: float = 3.5
    moved_visual_cos_thresh: float = 0.75
    static_presence_thresh: float = 0.65
    static_stability_thresh: float = 0.70
    static_min_visits: int = 2
    movable_stability_max: float = 0.65
    transient_presence_max: float = 0.45
    prune_transient_min_absent: int = 2
    coverage_dilation_m: float = 0.70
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
    struct_min_wall_cells: int = 15
    struct_min_wall_overlap: float = 0.35
    struct_max_conflict_ratio: float = 0.25
    struct_min_score: float = 0.35
    struct_coarse_yaw_step_deg: float = 4.0
    struct_top_k_peaks: int = 8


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
    wall_xz: Optional[np.ndarray] = None
    floor_xz: Optional[np.ndarray] = None
    voxel_size_m: float = 0.2
    floor_y_world: Optional[float] = None
    geometry_mode: str = "pose_6dof"
    floor_level: Optional[int] = None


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
    room_id: Optional[str] = None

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
            "room_id": self.room_id,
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
class PersistentRoom:
    """Persistent topological room/corridor inside a DeepSleep space_id."""

    room_id: str
    space_id: int
    kind: str  # "room" | "corridor"
    area_m2: float
    center_xz: Tuple[float, float]
    bounds_xz: Tuple[float, float, float, float]
    max_half_width_m: float
    visits_seen: int = 1
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    name: Optional[str] = None
    status: str = "active"
    floor_level: int = 0
    landmark_ids: List[str] = field(default_factory=list)
    cells_q: List[Tuple[int, int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": self.room_id,
            "space_id": int(self.space_id),
            "kind": self.kind,
            "name": self.name,
            "floor_level": int(self.floor_level),
            "area_m2": round(float(self.area_m2), 2),
            "center_xz": [round(float(self.center_xz[0]), 3), round(float(self.center_xz[1]), 3)],
            "bounds_xz": [round(float(v), 3) for v in self.bounds_xz],
            "max_half_width_m": round(float(self.max_half_width_m), 3),
            "visits_seen": int(self.visits_seen),
            "status": self.status,
            "landmark_ids": list(self.landmark_ids),
        }


@dataclass
class AlignmentInfo:
    """Result of gravity-aligned SE(2)+dy episode-to-memory frame alignment."""

    status: str = "first_episode"  # "first_episode" | "aligned" | "unaligned" | "disabled"
    method: str = "none"  # "structural_se2" | "landmark_se2" | "none"
    yaw_deg: float = 0.0
    tx: float = 0.0
    tz: float = 0.0
    dy: float = 0.0
    inliers: int = 0
    inlier_ratio: float = 0.0
    residual_m: float = 0.0
    wall_overlap: float = 0.0
    floor_overlap: float = 0.0
    conflict_ratio: float = 0.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": str(self.status),
            "method": str(self.method),
            "yaw_deg": round(float(self.yaw_deg), 3),
            "tx": round(float(self.tx), 4),
            "tz": round(float(self.tz), 4),
            "dy": round(float(self.dy), 4),
            "inliers": int(self.inliers),
            "inlier_ratio": round(float(self.inlier_ratio), 4),
            "residual_m": round(float(self.residual_m), 4),
            "wall_overlap": round(float(self.wall_overlap), 4),
            "floor_overlap": round(float(self.floor_overlap), 4),
            "conflict_ratio": round(float(self.conflict_ratio), 4),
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
    rooms_total: int = 0
    rooms_matched: int = 0
    rooms_created: int = 0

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
            "rooms_total": int(self.rooms_total),
            "rooms_matched": int(self.rooms_matched),
            "rooms_created": int(self.rooms_created),
        }


_LABEL_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("table", "desk", "coffee table", "dining table", "side table"),
    ("sofa", "couch"),
    ("cabinet", "wardrobe", "shelf", "dresser", "bookcase", "cupboard"),
    ("cup", "mug"),
    ("plant", "potted plant", "houseplant"),
)
_LABEL_TO_GROUP: Dict[str, str] = {
    alias: group[0] for group in _LABEL_SYNONYM_GROUPS for alias in group
}


def _norm_label(label: str) -> str:
    return str(label or "").strip().lower()


def _label_group(label: str) -> str:
    n = _norm_label(label)
    return _LABEL_TO_GROUP.get(n, n)


def _labels_compatible(a: str, b: str) -> bool:
    return _label_group(a) == _label_group(b)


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


def _rot2_yaw(yaw_rad: float) -> np.ndarray:
    """2D XZ rotation matching HVWE 3D R_y(yaw) around +Y up: xz_new = R @ xz."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, s], [-s, c]], dtype=np.float64)


def _yaw_deg_from_rot2(R: np.ndarray) -> float:
    """Extract yaw in degrees (-180, 180] consistent with _rot2_yaw."""
    return float(math.degrees(math.atan2(float(R[0, 1]), float(R[0, 0]))))


def _norm_angle_deg(deg: float) -> float:
    a = ((float(deg) + 180.0) % 360.0) - 180.0
    return 180.0 if a <= -180.0 else a


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(((float(a) - float(b) + 180.0) % 360.0) - 180.0)


def _next_pow2(n: int) -> int:
    return 1 << max(1, (int(n) - 1).bit_length())


def _clean_xz(arr: Any) -> np.ndarray:
    if arr is None:
        return np.zeros((0, 2), dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    a = a.reshape(-1, 2)
    finite = np.all(np.isfinite(a), axis=1)
    return a[finite]


def _dedup_xz(pts: np.ndarray, vs: float) -> np.ndarray:
    pts_c = _clean_xz(pts)
    if len(pts_c) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    v = max(0.05, float(vs))
    q = np.rint(pts_c / v).astype(np.int64)
    uq = np.unique(q, axis=0)
    return uq.astype(np.float64) * v


def _dilate_3x3_weighted(grid: np.ndarray, w_orth: float = 0.65, w_diag: float = 0.40) -> np.ndarray:
    """Pure-NumPy 3x3 weighted max dilation of a 2D float grid."""
    h, w = grid.shape
    padded = np.pad(grid, 1, mode="constant", constant_values=0.0)
    out = grid.copy()
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx == 0 and dz == 0:
                continue
            weight = w_orth if (dx == 0 or dz == 0) else w_diag
            shifted = padded[1 + dx : 1 + dx + h, 1 + dz : 1 + dz + w] * weight
            np.maximum(out, shifted, out=out)
    return out


def _inner_floor_mask(floor_grid: np.ndarray, wall_grid: np.ndarray) -> np.ndarray:
    """Interior free-floor cells strictly separated from any wall cell (no wall in 3x3)."""
    wall_near = _dilate_3x3_weighted(wall_grid, w_orth=1.0, w_diag=1.0) > 0.5
    return np.where((floor_grid > 0.5) & (~wall_near), 1.0, 0.0)


def _wall_dist_grid(wall_grid: np.ndarray, vs: float, radius_cells: int = 2) -> np.ndarray:
    """Approximate 2D Euclidean distance to nearest wall cell within radius_cells (pure NumPy)."""
    h, w = wall_grid.shape
    cap = float(radius_cells + 1) * vs
    dist = np.where(wall_grid > 0.5, 0.0, cap)
    padded = np.pad(wall_grid > 0.5, radius_cells, mode="constant", constant_values=False)
    for dx in range(-radius_cells, radius_cells + 1):
        for dz in range(-radius_cells, radius_cells + 1):
            if dx == 0 and dz == 0:
                continue
            d_m = math.hypot(dx, dz) * vs
            shifted = padded[
                radius_cells + dx : radius_cells + dx + h,
                radius_cells + dz : radius_cells + dz + w,
            ]
            dist = np.where(shifted & (d_m < dist), d_m, dist)
    return dist


def _extract_episode_structure(
    episode: EpisodeData,
) -> Tuple[np.ndarray, np.ndarray, float, Optional[float]]:
    """Extract (wall_xz, floor_xz, voxel_size_m, floor_y_world) from EpisodeData or its structure."""
    vs = max(0.05, float(episode.voxel_size_m or 0.2))
    floor_y = None if episode.floor_y_world is None else float(episode.floor_y_world)
    wall_raw = episode.wall_xz
    floor_raw = episode.floor_xz

    st = episode.structure
    if st is not None:
        if isinstance(st, dict):
            src = st.get("structure") if ("wall_xz" not in st and isinstance(st.get("structure"), dict)) else st
            if "voxel_size_m" in src and src["voxel_size_m"] is not None:
                vs = max(0.05, float(src["voxel_size_m"]))
            if floor_y is None and src.get("floor_y_world") is not None:
                floor_y = float(src["floor_y_world"])
            if wall_raw is None and src.get("wall_xz") is not None:
                wall_raw = src["wall_xz"]
            if floor_raw is None and src.get("floor_xz") is not None:
                floor_raw = src["floor_xz"]
        else:
            if hasattr(st, "voxel_size"):
                vs = max(0.05, float(getattr(st, "voxel_size")))
            if floor_y is None and hasattr(st, "ground_y"):
                floor_y = float(getattr(st, "ground_y"))
            if wall_raw is None and hasattr(st, "wall_footprint"):
                wall_raw = st.wall_footprint()
            if floor_raw is None and hasattr(st, "traversable_footprint"):
                floor_raw = st.traversable_footprint()

    wall_xz = _dedup_xz(_clean_xz(wall_raw), vs)
    floor_xz = _dedup_xz(_clean_xz(floor_raw), vs)
    return wall_xz, floor_xz, vs, floor_y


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
                status          TEXT NOT NULL DEFAULT 'active',
                room_id         TEXT
            )
            """
        )
        # Idempotent migration for existing databases
        lm_cols = {
            r[1] for r in self.conn.execute("PRAGMA table_info(deep_sleep_landmarks)").fetchall()
        }
        if "room_id" not in lm_cols:
            self.conn.execute("ALTER TABLE deep_sleep_landmarks ADD COLUMN room_id TEXT")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ds_landmarks_space "
            "ON deep_sleep_landmarks(space_id, label)"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ds_landmarks_room "
            "ON deep_sleep_landmarks(space_id, room_id)"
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
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_sleep_space_structure (
                space_id          INTEGER PRIMARY KEY,
                voxel_size_m      REAL NOT NULL,
                floor_y_world     REAL,
                wall_xz_json      TEXT NOT NULL,
                floor_xz_json     TEXT NOT NULL,
                updated_ts        REAL NOT NULL,
                wall_counts_json  TEXT NOT NULL DEFAULT '[]',
                floor_counts_json TEXT NOT NULL DEFAULT '[]',
                traj_xz_json      TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        st_cols = {
            r[1] for r in self.conn.execute("PRAGMA table_info(deep_sleep_space_structure)").fetchall()
        }
        for col_name, col_def in (
            ("wall_counts_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("floor_counts_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("traj_xz_json", "TEXT NOT NULL DEFAULT '[]'"),
        ):
            if col_name not in st_cols:
                self.conn.execute(f"ALTER TABLE deep_sleep_space_structure ADD COLUMN {col_name} {col_def}")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_sleep_rooms (
                room_id          TEXT PRIMARY KEY,
                space_id         INTEGER NOT NULL,
                kind             TEXT NOT NULL,
                name             TEXT,
                area_m2          REAL NOT NULL,
                center_xz_json   TEXT NOT NULL,
                bounds_xz_json   TEXT NOT NULL,
                max_half_width_m REAL NOT NULL,
                cells_q_json     TEXT NOT NULL,
                visits_seen      INTEGER NOT NULL DEFAULT 1,
                first_seen_ts    REAL NOT NULL,
                last_seen_ts     REAL NOT NULL,
                status           TEXT NOT NULL DEFAULT 'active',
                floor_level      INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        rm_cols = {
            r[1] for r in self.conn.execute("PRAGMA table_info(deep_sleep_rooms)").fetchall()
        }
        if "floor_level" not in rm_cols:
            self.conn.execute("ALTER TABLE deep_sleep_rooms ADD COLUMN floor_level INTEGER NOT NULL DEFAULT 0")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ds_rooms_space "
            "ON deep_sleep_rooms(space_id, status)"
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_sleep_room_edges (
                space_id       INTEGER NOT NULL,
                room_a         TEXT NOT NULL,
                room_b         TEXT NOT NULL,
                edge_kind      TEXT NOT NULL,
                center_xz_json TEXT NOT NULL,
                span_m         REAL NOT NULL,
                n_cells        INTEGER NOT NULL,
                updated_ts     REAL NOT NULL,
                PRIMARY KEY (space_id, room_a, room_b, edge_kind)
            )
            """
        )
        self.conn.commit()

    # ------------------------------------------------------------------ persistence

    def _row_to_landmark(self, row: Tuple[Any, ...]) -> ConsolidatedLandmark:
        emb = json.loads(row[17]) if row[17] else None
        room_id = str(row[19]) if len(row) > 19 and row[19] is not None else None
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
            room_id=room_id,
        )

    def get_landmarks(
        self,
        space_id: Optional[int] = None,
        room_id: Optional[str] = None,
    ) -> List[ConsolidatedLandmark]:
        cols = (
            "landmark_id, space_id, label, xyz_json, size_json, sigma_m, confidence, "
            "visits_seen, visits_absent, moved_count, presence_alpha, presence_beta, "
            "stability_alpha, stability_beta, permanence, first_seen_ts, last_seen_ts, "
            "visual_emb_json, status, room_id"
        )
        if space_id is not None and room_id is not None:
            rows = self.conn.execute(
                f"SELECT {cols} FROM deep_sleep_landmarks WHERE space_id = ? AND room_id = ? "
                "ORDER BY first_seen_ts ASC, landmark_id ASC",
                (int(space_id), str(room_id)),
            ).fetchall()
        elif space_id is not None:
            rows = self.conn.execute(
                f"SELECT {cols} FROM deep_sleep_landmarks WHERE space_id = ? "
                "ORDER BY first_seen_ts ASC, landmark_id ASC",
                (int(space_id),),
            ).fetchall()
        elif room_id is not None:
            rows = self.conn.execute(
                f"SELECT {cols} FROM deep_sleep_landmarks WHERE room_id = ? "
                "ORDER BY space_id ASC, first_seen_ts ASC, landmark_id ASC",
                (str(room_id),),
            ).fetchall()
        else:
            rows = self.conn.execute(
                f"SELECT {cols} FROM deep_sleep_landmarks "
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
                visual_emb_json, status, room_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                status=excluded.status,
                room_id=excluded.room_id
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
                lm.room_id,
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

    def get_space_structure(self, space_id: int) -> Optional[Dict[str, Any]]:
        """Load persisted 2D wall/floor occupancy structure & counts for a space_id, or None."""
        row = self.conn.execute(
            "SELECT voxel_size_m, floor_y_world, wall_xz_json, floor_xz_json, updated_ts, "
            "wall_counts_json, floor_counts_json, traj_xz_json "
            "FROM deep_sleep_space_structure WHERE space_id = ?",
            (int(space_id),),
        ).fetchone()
        if not row:
            return None
        vs = max(0.05, float(row[0]))
        floor_y = None if row[1] is None else float(row[1])
        wall_xz = _clean_xz(json.loads(row[2])) if row[2] else np.zeros((0, 2), dtype=np.float64)
        floor_xz = _clean_xz(json.loads(row[3])) if row[3] else np.zeros((0, 2), dtype=np.float64)
        wc_raw = json.loads(row[5]) if (len(row) > 5 and row[5]) else []
        fc_raw = json.loads(row[6]) if (len(row) > 6 and row[6]) else []
        traj_xz = _clean_xz(json.loads(row[7])) if (len(row) > 7 and row[7]) else np.zeros((0, 2), dtype=np.float64)
        wall_counts = {(int(a), int(b)): int(c) for a, b, c in wc_raw}
        floor_counts = {(int(a), int(b)): int(c) for a, b, c in fc_raw}
        # Backfill counts for legacy DB rows that only have wall_xz/floor_xz
        if not wall_counts and len(wall_xz) > 0:
            for r in np.rint(wall_xz / vs).astype(np.int64):
                wall_counts[(int(r[0]), int(r[1]))] = 1
        if not floor_counts and len(floor_xz) > 0:
            for r in np.rint(floor_xz / vs).astype(np.int64):
                floor_counts[(int(r[0]), int(r[1]))] = 1
        return {
            "space_id": int(space_id),
            "voxel_size_m": vs,
            "floor_y_world": floor_y,
            "wall_xz": wall_xz,
            "floor_xz": floor_xz,
            "wall_counts": wall_counts,
            "floor_counts": floor_counts,
            "traj_xz": traj_xz,
            "updated_ts": float(row[4]),
        }

    def _upsert_space_structure(
        self,
        space_id: int,
        voxel_size_m: float,
        floor_y_world: Optional[float],
        wall_counts: Dict[Tuple[int, int], int],
        floor_counts: Dict[Tuple[int, int], int],
        traj_xz: np.ndarray,
        ts: float,
    ) -> None:
        vs = max(0.05, float(voxel_size_m))
        t_dedup = _dedup_xz(traj_xz, vs)
        traj_keys = (
            {(int(r[0]), int(r[1])) for r in np.rint(t_dedup / vs).astype(np.int64)}
            if len(t_dedup) > 0
            else set()
        )
        # Majority-vote occupancy: wall wins iff wall_count >= floor_count and camera never walked there
        all_keys = set(wall_counts.keys()) | set(floor_counts.keys()) | traj_keys
        w_pts: List[List[float]] = []
        f_pts: List[List[float]] = []
        for qx, qz in sorted(all_keys):
            wc = wall_counts.get((qx, qz), 0)
            fc = floor_counts.get((qx, qz), 0)
            in_traj = (qx, qz) in traj_keys
            if wc > 0 and wc >= fc and not in_traj:
                w_pts.append([round(qx * vs, 3), round(qz * vs, 3)])
            elif fc > 0 or in_traj:
                f_pts.append([round(qx * vs, 3), round(qz * vs, 3)])

        wc_list = [[qx, qz, cnt] for (qx, qz), cnt in sorted(wall_counts.items()) if cnt > 0]
        fc_list = [[qx, qz, cnt] for (qx, qz), cnt in sorted(floor_counts.items()) if cnt > 0]
        t_list = [[round(float(x), 3), round(float(z), 3)] for x, z in t_dedup]
        self.conn.execute(
            """
            INSERT INTO deep_sleep_space_structure (
                space_id, voxel_size_m, floor_y_world, wall_xz_json, floor_xz_json, updated_ts,
                wall_counts_json, floor_counts_json, traj_xz_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(space_id) DO UPDATE SET
                voxel_size_m=excluded.voxel_size_m,
                floor_y_world=excluded.floor_y_world,
                wall_xz_json=excluded.wall_xz_json,
                floor_xz_json=excluded.floor_xz_json,
                updated_ts=excluded.updated_ts,
                wall_counts_json=excluded.wall_counts_json,
                floor_counts_json=excluded.floor_counts_json,
                traj_xz_json=excluded.traj_xz_json
            """,
            (
                int(space_id),
                vs,
                None if floor_y_world is None else float(floor_y_world),
                json.dumps(w_pts, separators=(",", ":")),
                json.dumps(f_pts, separators=(",", ":")),
                float(ts),
                json.dumps(wc_list, separators=(",", ":")),
                json.dumps(fc_list, separators=(",", ":")),
                json.dumps(t_list, separators=(",", ":")),
            ),
        )

    def _merge_space_structure(
        self,
        space_id: int,
        ep_wall: np.ndarray,
        ep_floor: np.ndarray,
        ep_vs: float,
        ep_floor_y: Optional[float],
        ts: float,
        ep_traj: Optional[np.ndarray] = None,
    ) -> None:
        from hvwe.room_topology import normalize_trajectory_txyz_yaw

        ep_t_norm = normalize_trajectory_txyz_yaw(ep_traj)
        ep_t_xz = ep_t_norm[:, [1, 3]] if len(ep_t_norm) > 0 else np.zeros((0, 2), dtype=np.float64)
        if len(ep_wall) == 0 and len(ep_floor) == 0 and len(ep_t_xz) == 0:
            return
        cur = self.get_space_structure(space_id)
        if cur is None:
            vs = max(0.05, float(ep_vs))
            wall_counts: Dict[Tuple[int, int], int] = {}
            floor_counts: Dict[Tuple[int, int], int] = {}
            merged_traj = ep_t_xz
            floor_y = ep_floor_y
        else:
            vs = cur["voxel_size_m"]
            wall_counts = dict(cur["wall_counts"])
            floor_counts = dict(cur["floor_counts"])
            prev_t = cur["traj_xz"]
            merged_traj = (
                np.vstack([prev_t, ep_t_xz])
                if (len(prev_t) > 0 and len(ep_t_xz) > 0)
                else (prev_t if len(prev_t) > 0 else ep_t_xz)
            )
            floor_y = cur["floor_y_world"] if cur["floor_y_world"] is not None else ep_floor_y

        if len(ep_wall) > 0:
            w_keys = {(int(r[0]), int(r[1])) for r in np.rint(_clean_xz(ep_wall) / vs).astype(np.int64)}
            for k in w_keys:
                wall_counts[k] = wall_counts.get(k, 0) + 1
        if len(ep_floor) > 0:
            f_keys = {(int(r[0]), int(r[1])) for r in np.rint(_clean_xz(ep_floor) / vs).astype(np.int64)}
            for k in f_keys:
                floor_counts[k] = floor_counts.get(k, 0) + 1
        self._upsert_space_structure(space_id, vs, floor_y, wall_counts, floor_counts, merged_traj, ts)

    # ------------------------------------------------------------------ persistent room topology

    def get_rooms(
        self,
        space_id: int,
        include_merged: bool = False,
        floor_level: Optional[int] = None,
    ) -> List[PersistentRoom]:
        """Return persistent topological rooms for a space_id with attached landmark_ids."""
        clauses = ["space_id = ?"]
        params: List[Any] = [int(space_id)]
        if not include_merged:
            clauses.append("status = 'active'")
        if floor_level is not None:
            clauses.append("floor_level = ?")
            params.append(int(floor_level))
        where = " AND ".join(clauses)
        rows = self.conn.execute(
            "SELECT room_id, space_id, kind, name, area_m2, center_xz_json, bounds_xz_json, "
            "max_half_width_m, cells_q_json, visits_seen, first_seen_ts, last_seen_ts, status, floor_level "
            f"FROM deep_sleep_rooms WHERE {where} ORDER BY floor_level ASC, room_id ASC",
            tuple(params),
        ).fetchall()
        lm_rows = self.conn.execute(
            "SELECT landmark_id, room_id FROM deep_sleep_landmarks WHERE space_id = ? AND room_id IS NOT NULL",
            (int(space_id),),
        ).fetchall()
        lms_by_room: Dict[str, List[str]] = {}
        for lid, rid in lm_rows:
            lms_by_room.setdefault(str(rid), []).append(str(lid))
        out: List[PersistentRoom] = []
        for r in rows:
            rid = str(r[0])
            cx, cz = json.loads(r[5])
            b = json.loads(r[6])
            cells = [(int(a), int(b_)) for a, b_ in json.loads(r[8])]
            fl = int(r[13]) if len(r) > 13 and r[13] is not None else 0
            out.append(
                PersistentRoom(
                    room_id=rid,
                    space_id=int(r[1]),
                    kind=str(r[2]),
                    name=None if r[3] is None else str(r[3]),
                    area_m2=float(r[4]),
                    center_xz=(float(cx), float(cz)),
                    bounds_xz=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    max_half_width_m=float(r[7]),
                    visits_seen=int(r[9]),
                    first_seen_ts=float(r[10]),
                    last_seen_ts=float(r[11]),
                    status=str(r[12]),
                    floor_level=fl,
                    landmark_ids=lms_by_room.get(rid, []),
                    cells_q=cells,
                )
            )
        return out

    def rename_room(self, room_id: str, name: str) -> bool:
        """Assign or update a persistent human/semantic room name (preserved across future sleeps)."""
        clean = str(name or "").strip()
        if not clean:
            return False
        cur = self.conn.execute(
            "UPDATE deep_sleep_rooms SET name = ? WHERE room_id = ?",
            (clean, str(room_id)),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def resolve_room(self, name_or_id: str, space_id: Optional[int] = None) -> Optional[PersistentRoom]:
        """Resolve a room by exact room_id, exact case-insensitive name, or substring match."""
        q = str(name_or_id or "").strip()
        if not q:
            return None
        ql = q.lower()
        if space_id is not None:
            rooms = self.get_rooms(int(space_id))
        else:
            sids = [
                int(r[0])
                for r in self.conn.execute("SELECT DISTINCT space_id FROM deep_sleep_rooms ORDER BY space_id ASC").fetchall()
            ]
            rooms = [rm for s in sids for rm in self.get_rooms(s)]
        for rm in rooms:
            if rm.room_id == q:
                return rm
        for rm in rooms:
            if rm.name and rm.name.strip().lower() == ql:
                return rm
        for rm in rooms:
            if rm.name and ql in rm.name.strip().lower():
                return rm
        return None

    def get_room_changes(
        self,
        room_id: str,
        space_id: int,
        limit_episodes: int = 5,
    ) -> List[Dict[str, Any]]:
        """Return recent MOVED/NEW/MISSING anomalies affecting a specific persistent room."""
        lm_ids = {lm.landmark_id for lm in self.get_landmarks(space_id=space_id, room_id=room_id)}
        rows = self.conn.execute(
            "SELECT episode_id, timestamp, report_json FROM deep_sleep_episodes "
            "WHERE space_id = ? ORDER BY timestamp DESC LIMIT ?",
            (int(space_id), max(1, int(limit_episodes))),
        ).fetchall()
        changes: List[Dict[str, Any]] = []
        for eid, ts_val, rjson in rows:
            try:
                rep = json.loads(rjson)
            except Exception:
                continue
            for anom in rep.get("preserved_anomalies") or []:
                lid = str(anom.get("landmark_id") or "")
                in_room = (
                    lid in lm_ids
                    or anom.get("from_room_id") == room_id
                    or anom.get("to_room_id") == room_id
                )
                if in_room:
                    entry = dict(anom)
                    entry["episode_id"] = str(eid)
                    entry["timestamp"] = float(ts_val)
                    changes.append(entry)
        return changes

    def get_room_edges(self, space_id: int) -> List[Dict[str, Any]]:
        """Return persisted portal and shared-wall edges between persistent rooms."""
        rows = self.conn.execute(
            "SELECT room_a, room_b, edge_kind, center_xz_json, span_m, n_cells, updated_ts "
            "FROM deep_sleep_room_edges WHERE space_id = ? ORDER BY edge_kind ASC, room_a ASC, room_b ASC",
            (int(space_id),),
        ).fetchall()
        return [
            {
                "room_a": str(r[0]),
                "room_b": str(r[1]),
                "edge_kind": str(r[2]),
                "center_xz": [round(float(v), 3) for v in json.loads(r[3])],
                "span_m": round(float(r[4]), 3),
                "n_cells": int(r[5]),
                "updated_ts": float(r[6]),
            }
            for r in rows
        ]

    def _next_room_id(self, space_id: int) -> str:
        prefix = f"rm_{int(space_id)}_"
        rows = self.conn.execute(
            "SELECT room_id FROM deep_sleep_rooms WHERE space_id = ?",
            (int(space_id),),
        ).fetchall()
        max_seq = 0
        for (rid,) in rows:
            s = str(rid)
            if s.startswith(prefix):
                try:
                    max_seq = max(max_seq, int(s[len(prefix):]))
                except ValueError:
                    pass
        return f"{prefix}{max_seq + 1:02d}"

    def _upsert_room(self, rm: PersistentRoom) -> None:
        self.conn.execute(
            """
            INSERT INTO deep_sleep_rooms (
                room_id, space_id, kind, name, area_m2, center_xz_json, bounds_xz_json,
                max_half_width_m, cells_q_json, visits_seen, first_seen_ts, last_seen_ts, status, floor_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(room_id) DO UPDATE SET
                kind=excluded.kind,
                name=COALESCE(deep_sleep_rooms.name, excluded.name),
                area_m2=excluded.area_m2,
                center_xz_json=excluded.center_xz_json,
                bounds_xz_json=excluded.bounds_xz_json,
                max_half_width_m=excluded.max_half_width_m,
                cells_q_json=excluded.cells_q_json,
                visits_seen=excluded.visits_seen,
                last_seen_ts=excluded.last_seen_ts,
                status=excluded.status,
                floor_level=excluded.floor_level
            """,
            (
                rm.room_id,
                int(rm.space_id),
                rm.kind,
                rm.name,
                float(rm.area_m2),
                json.dumps([round(float(rm.center_xz[0]), 3), round(float(rm.center_xz[1]), 3)]),
                json.dumps([round(float(v), 3) for v in rm.bounds_xz]),
                float(rm.max_half_width_m),
                json.dumps([[int(a), int(b)] for a, b in rm.cells_q], separators=(",", ":")),
                int(rm.visits_seen),
                float(rm.first_seen_ts),
                float(rm.last_seen_ts),
                rm.status,
                int(rm.floor_level),
            ),
        )

    def _reconcile_rooms_for_level(
        self,
        space_id: int,
        floor_level: int,
        wall_xz: np.ndarray,
        floor_xz: np.ndarray,
        vs: float,
        traj_for_seg: Optional[np.ndarray],
        ep_cells: set,
        level_landmarks: List[ConsolidatedLandmark],
        ts: float,
    ) -> Tuple[int, int, Dict[str, str], List[PersistentRoom]]:
        """Segment and reconcile persistent rooms for one discrete floor_level."""
        from hvwe.room_topology import infer_room_name, segment_rooms_from_structure

        obj_dicts = [{"id": lm.landmark_id, "xyz": lm.xyz.tolist()} for lm in level_landmarks]
        topo = segment_rooms_from_structure(
            wall_xz=wall_xz,
            floor_xz=floor_xz,
            voxel_size_m=vs,
            camera_trajectory=traj_for_seg,
            objects=obj_dicts,
        )
        if not topo.rooms:
            return 0, 0, {}, self.get_rooms(space_id, floor_level=floor_level)

        existing_rooms = self.get_rooms(space_id, floor_level=floor_level)
        existing_sets = {rm.room_id: set(rm.cells_q) for rm in existing_rooms}
        cand_sets = {c.room_id: set(c.cells_q) for c in topo.rooms}
        sw_pairs = {(min(w.room_a, w.room_b), max(w.room_a, w.room_b)) for w in topo.shared_walls}

        pairs: List[Tuple[float, str, int]] = []
        for rm in existing_rooms:
            s_old = existing_sets[rm.room_id]
            if not s_old:
                continue
            for c in topo.rooms:
                s_new = cand_sets[c.room_id]
                if not s_new:
                    continue
                inter = len(s_old & s_new)
                if inter == 0:
                    continue
                union = len(s_old | s_new)
                iou = inter / max(1, union)
                cont = inter / max(1, min(len(s_old), len(s_new)))
                cdist = math.hypot(rm.center_xz[0] - c.center_xz[0], rm.center_xz[1] - c.center_xz[1])
                if iou >= 0.30 or (cont >= 0.55 and cdist <= 1.5):
                    pairs.append((iou + 0.25 * cont, rm.room_id, c.room_id))

        pairs.sort(key=lambda x: -x[0])
        matched_old: set = set()
        cand_to_pid: Dict[int, str] = {}
        for _sc, old_rid, cid in pairs:
            if old_rid in matched_old or cid in cand_to_pid:
                continue
            matched_old.add(old_rid)
            cand_to_pid[cid] = old_rid

        established = {rm.room_id: rm for rm in existing_rooms if rm.visits_seen >= 2}
        pid_to_primary_cand = {pid: cid for cid, pid in cand_to_pid.items()}
        for c in topo.rooms:
            if c.room_id in cand_to_pid:
                continue
            s_new = cand_sets[c.room_id]
            if not s_new:
                continue
            best_host: Optional[str] = None
            best_frac = 0.0
            for old_rid, rm in established.items():
                frac = len(s_new & existing_sets[old_rid]) / max(1, len(s_new))
                if frac >= 0.60 and frac > best_frac:
                    prim_cid = pid_to_primary_cand.get(old_rid)
                    if prim_cid is not None:
                        pair_key = (min(c.room_id, prim_cid), max(c.room_id, prim_cid))
                        if pair_key in sw_pairs:
                            continue
                    best_frac = frac
                    best_host = old_rid
            if best_host is not None:
                cand_to_pid[c.room_id] = best_host

        rooms_created = 0
        rooms_matched = len(matched_old)
        existing_by_id = {rm.room_id: rm for rm in existing_rooms}
        pid_cells: Dict[str, set] = {}
        pid_cands: Dict[str, List[Any]] = {}

        for c in topo.rooms:
            if c.room_id in cand_to_pid:
                pid = cand_to_pid[c.room_id]
            else:
                max_ov = max(
                    (len(cand_sets[c.room_id] & s_old) / max(1, len(cand_sets[c.room_id])) for s_old in existing_sets.values()),
                    default=0.0,
                )
                if existing_rooms and max_ov >= 0.20:
                    pid = max(
                        existing_sets.keys(),
                        key=lambda oid: len(cand_sets[c.room_id] & existing_sets[oid]),
                    )
                    cand_to_pid[c.room_id] = pid
                else:
                    pid = self._next_room_id(space_id)
                    cand_to_pid[c.room_id] = pid
                    rooms_created += 1
                    self._upsert_room(
                        PersistentRoom(
                            room_id=pid,
                            space_id=space_id,
                            kind=c.kind,
                            area_m2=c.area_m2,
                            center_xz=c.center_xz,
                            bounds_xz=c.bounds_xz,
                            max_half_width_m=c.max_half_width_m,
                            visits_seen=1,
                            first_seen_ts=ts,
                            last_seen_ts=ts,
                            floor_level=floor_level,
                            cells_q=c.cells_q,
                        )
                    )
            pid_cells.setdefault(pid, set()).update(cand_sets[c.room_id])
            pid_cands.setdefault(pid, []).append(c)

        lm_by_id = {lm.landmark_id: lm for lm in level_landmarks}
        lm_to_pid: Dict[str, str] = {}
        labels_by_pid: Dict[str, List[str]] = {}
        for c in topo.rooms:
            pid = cand_to_pid.get(c.room_id)
            if not pid:
                continue
            for oid in c.object_ids:
                if oid is not None:
                    s_oid = str(oid)
                    lm_to_pid[s_oid] = pid
                    if s_oid in lm_by_id:
                        labels_by_pid.setdefault(pid, []).append(lm_by_id[s_oid].label)

        for pid, c_list in pid_cands.items():
            cells = sorted(pid_cells[pid])
            xs = np.array([qx * vs for qx, _ in cells], dtype=np.float64)
            zs = np.array([qz * vs for _, qz in cells], dtype=np.float64)
            area_m2 = float(len(cells) * vs * vs)
            cx = float(np.mean(xs)) if len(xs) else c_list[0].center_xz[0]
            cz = float(np.mean(zs)) if len(zs) else c_list[0].center_xz[1]
            bounds = (
                (float(xs.min()), float(zs.min()), float(xs.max()), float(zs.max()))
                if len(xs)
                else c_list[0].bounds_xz
            )
            max_hw = max(float(c.max_half_width_m) for c in c_list)
            kind = "room" if any(c.kind == "room" for c in c_list) else "corridor"
            visited_now = len(pid_cells[pid] & ep_cells) >= 5 if ep_cells else True
            prev = existing_by_id.get(pid)
            inferred = infer_room_name(labels_by_pid.get(pid, []), kind=kind)
            if prev is not None:
                visits_seen = prev.visits_seen + (1 if visited_now else 0)
                first_ts = prev.first_seen_ts
                last_ts = ts if visited_now else prev.last_seen_ts
                name = prev.name if prev.name is not None else inferred
            else:
                visits_seen = 1
                first_ts = ts
                last_ts = ts
                name = inferred
            self._upsert_room(
                PersistentRoom(
                    room_id=pid,
                    space_id=space_id,
                    kind=kind,
                    name=name,
                    area_m2=area_m2,
                    center_xz=(cx, cz),
                    bounds_xz=bounds,
                    max_half_width_m=max_hw,
                    visits_seen=visits_seen,
                    first_seen_ts=first_ts,
                    last_seen_ts=last_ts,
                    status="active",
                    floor_level=floor_level,
                    cells_q=cells,
                )
            )

        # Refresh same-level portal and shared_wall edges (preserving edges on other floor levels and stairways)
        level_pids = set(pid_cands.keys()) | set(existing_by_id.keys())
        if level_pids:
            existing_edges = self.conn.execute(
                "SELECT room_a, room_b, edge_kind FROM deep_sleep_room_edges "
                "WHERE space_id = ? AND edge_kind IN ('portal', 'shared_wall')",
                (int(space_id),),
            ).fetchall()
            for ra, rb, ek in existing_edges:
                if ra in level_pids and rb in level_pids:
                    self.conn.execute(
                        "DELETE FROM deep_sleep_room_edges WHERE space_id=? AND room_a=? AND room_b=? AND edge_kind=?",
                        (int(space_id), ra, rb, ek),
                    )
        edge_map: Dict[Tuple[str, str, str], Tuple[Tuple[float, float], float, int]] = {}
        for p in topo.portals:
            pa, pb = cand_to_pid.get(p.room_a), cand_to_pid.get(p.room_b)
            if pa and pb and pa != pb:
                ra, rb = (pa, pb) if pa < pb else (pb, pa)
                edge_map[(ra, rb, "portal")] = (p.center_xz, float(p.width_m), int(p.n_cells))
        for w in topo.shared_walls:
            wa, wb = cand_to_pid.get(w.room_a), cand_to_pid.get(w.room_b)
            if wa and wb and wa != wb:
                ra, rb = (wa, wb) if wa < wb else (wb, wa)
                edge_map[(ra, rb, "shared_wall")] = (w.center_xz, float(w.length_m), int(w.n_cells))
        for (ra, rb, ekind), (ctr, span_m, n_cells) in edge_map.items():
            self.conn.execute(
                """
                INSERT OR REPLACE INTO deep_sleep_room_edges (
                    space_id, room_a, room_b, edge_kind, center_xz_json, span_m, n_cells, updated_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(space_id),
                    ra,
                    rb,
                    ekind,
                    json.dumps([round(float(ctr[0]), 3), round(float(ctr[1]), 3)]),
                    float(span_m),
                    int(n_cells),
                    float(ts),
                ),
            )

        return rooms_matched, rooms_created, lm_to_pid, self.get_rooms(space_id, floor_level=floor_level)

    def _reconcile_rooms_for_space(
        self,
        space_id: int,
        ep: EpisodeData,
        surviving: List[ConsolidatedLandmark],
        preserved_anomalies: List[Dict[str, Any]],
        ts: float,
    ) -> Tuple[int, int, int]:
        """Segment consolidated space_structure (single- or multi-floor) and reconcile persistent room_ids."""
        from hvwe.room_topology import detect_floor_levels, normalize_trajectory_txyz_yaw

        st = self.get_space_structure(space_id)
        if st is None or len(st["floor_xz"]) == 0:
            return len(self.get_rooms(space_id)), 0, 0

        vs = float(st["voxel_size_m"])
        ep_w, ep_f, _, _ = _extract_episode_structure(ep)
        ep_t = normalize_trajectory_txyz_yaw(ep.camera_trajectory)
        ep_t_xz = ep_t[:, [1, 3]] if len(ep_t) > 0 else np.zeros((0, 2), dtype=np.float64)
        ep_cells: set = set()
        for arr in (ep_f, ep_t_xz):
            if len(arr) > 0:
                for r in np.rint(arr / vs).astype(np.int64):
                    ep_cells.add((int(r[0]), int(r[1])))

        floor_info = detect_floor_levels(ep.camera_trajectory, floor_y_world=ep.floor_y_world)
        total_matched = 0
        total_created = 0
        lm_to_pid: Dict[str, str] = {}

        if floor_info["n_levels"] >= 2 and ep.floor_level is None:
            # Multi-floor episode: segment & reconcile per floor level, then link stairways
            levels = floor_info["levels"]
            level_y_means = [float(lv["y_mean"]) for lv in levels]
            lms_by_lvl: Dict[int, List[ConsolidatedLandmark]] = {int(lv["level"]): [] for lv in levels}
            for lm in surviving:
                best_lvl = min(range(len(levels)), key=lambda i: abs(float(lm.xyz[1]) - level_y_means[i]))
                lms_by_lvl[int(levels[best_lvl]["level"])].append(lm)

            rooms_by_lvl: Dict[int, List[PersistentRoom]] = {}
            for lv in levels:
                lvl_id = int(lv["level"])
                f_idx = lv["frame_indices"]
                lvl_traj = ep_t[f_idx] if f_idx else None
                m_cnt, c_cnt, map_l, lvl_rooms = self._reconcile_rooms_for_level(
                    space_id=space_id,
                    floor_level=lvl_id,
                    wall_xz=st["wall_xz"],
                    floor_xz=st["floor_xz"],
                    vs=vs,
                    traj_for_seg=lvl_traj,
                    ep_cells=ep_cells,
                    level_landmarks=lms_by_lvl[lvl_id],
                    ts=ts,
                )
                total_matched += m_cnt
                total_created += c_cnt
                lm_to_pid.update(map_l)
                rooms_by_lvl[lvl_id] = lvl_rooms

            # Connect floor levels via detected stairway edges
            for sw in floor_info["stairways"]:
                ra_list = rooms_by_lvl.get(int(sw["from_level"]), [])
                rb_list = rooms_by_lvl.get(int(sw["to_level"]), [])
                if not ra_list or not rb_list:
                    continue
                sx, sz = sw["start_xz"]
                ex, ez = sw["end_xz"]
                r_from = min(ra_list, key=lambda r: math.hypot(r.center_xz[0] - sx, r.center_xz[1] - sz))
                r_to = min(rb_list, key=lambda r: math.hypot(r.center_xz[0] - ex, r.center_xz[1] - ez))
                if r_from.room_id != r_to.room_id:
                    a_id, b_id = (r_from.room_id, r_to.room_id) if r_from.room_id < r_to.room_id else (r_to.room_id, r_from.room_id)
                    self.conn.execute(
                        """
                        INSERT OR REPLACE INTO deep_sleep_room_edges (
                            space_id, room_a, room_b, edge_kind, center_xz_json, span_m, n_cells, updated_ts
                        ) VALUES (?, ?, ?, 'stairway', ?, ?, 1, ?)
                        """,
                        (
                            int(space_id),
                            a_id,
                            b_id,
                            json.dumps(sw["center_xz"]),
                            float(sw["delta_y_m"]),
                            float(ts),
                        ),
                    )
        else:
            # Single-floor episode (default floor_level=0, or explicit ep.floor_level)
            cur_lvl = int(ep.floor_level) if ep.floor_level is not None else 0
            if cur_lvl == 0 and ep.floor_level is None and ep.floor_y_world is not None and st["floor_y_world"] is not None:
                dy_lvl = float(ep.floor_y_world) - float(st["floor_y_world"])
                if abs(dy_lvl) >= 1.8:
                    cur_lvl = int(round(dy_lvl / 2.6))
            traj_for_seg = st["traj_xz"] if (cur_lvl == 0 and len(st["traj_xz"]) > 0) else ep.camera_trajectory
            level_lms = [
                lm for lm in surviving
                if lm.room_id is None
                or any(r.room_id == lm.room_id and r.floor_level == cur_lvl for r in self.get_rooms(space_id))
            ]
            w_use = ep_w if (cur_lvl != 0 and len(ep_w) > 0) else st["wall_xz"]
            f_use = ep_f if (cur_lvl != 0 and len(ep_f) > 0) else st["floor_xz"]
            total_matched, total_created, lm_to_pid, _ = self._reconcile_rooms_for_level(
                space_id=space_id,
                floor_level=cur_lvl,
                wall_xz=w_use,
                floor_xz=f_use,
                vs=vs,
                traj_for_seg=traj_for_seg,
                ep_cells=ep_cells,
                level_landmarks=level_lms,
                ts=ts,
            )

        prev_room_by_lm: Dict[str, Optional[str]] = {lm.landmark_id: lm.room_id for lm in surviving}
        for lm in surviving:
            new_pid = lm_to_pid.get(lm.landmark_id)
            if new_pid is not None and new_pid != lm.room_id:
                lm.room_id = new_pid
                self._upsert_landmark(lm)

        for anom in preserved_anomalies:
            if anom.get("kind") == "MOVED_LANDMARK":
                lid = str(anom.get("landmark_id") or "")
                old_r = prev_room_by_lm.get(lid)
                new_r = lm_to_pid.get(lid)
                if old_r is not None:
                    anom["from_room_id"] = old_r
                if new_r is not None:
                    anom["to_room_id"] = new_r

        active_total = len(self.get_rooms(space_id))
        return active_total, total_matched, total_created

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
            from hvwe.room_topology import normalize_trajectory_txyz_yaw

            raw_traj = np.asarray(episode.camera_trajectory, dtype=np.float64)
            if raw_traj.size == 0:
                new_traj = raw_traj.copy()
            elif raw_traj.ndim == 2 and raw_traj.shape[1] >= 4:
                # UnifiedEyes canonical format: [t, x, y, z, (yaw_rad, ...)]
                xyz = raw_traj[:, 1:4]
                t_xz_all = xyz[:, [0, 2]] @ R.T + t_xz[None, :]
                t_y_all = xyz[:, 1] + float(dy)
                new_traj = raw_traj.copy()
                new_traj[:, 1] = t_xz_all[:, 0]
                new_traj[:, 2] = t_y_all
                new_traj[:, 3] = t_xz_all[:, 1]
                if raw_traj.shape[1] >= 5:
                    yaw_delta = math.atan2(float(R[0, 1]), float(R[0, 0]))
                    new_traj[:, 4] = ((raw_traj[:, 4] + yaw_delta + math.pi) % (2.0 * math.pi)) - math.pi
            else:
                norm_t = normalize_trajectory_txyz_yaw(raw_traj)
                xyz = norm_t[:, 1:4]
                t_xz_all = xyz[:, [0, 2]] @ R.T + t_xz[None, :]
                t_y_all = xyz[:, 1] + float(dy)
                new_traj = np.stack([t_xz_all[:, 0], t_y_all, t_xz_all[:, 1]], axis=1)

        ep_wall, ep_floor, ep_vs, ep_floor_y = _extract_episode_structure(episode)
        new_wall = (ep_wall @ R.T + t_xz[None, :]) if len(ep_wall) > 0 else episode.wall_xz
        new_floor = (ep_floor @ R.T + t_xz[None, :]) if len(ep_floor) > 0 else episode.floor_xz
        new_floor_y = (float(ep_floor_y) + float(dy)) if ep_floor_y is not None else episode.floor_y_world
        is_identity = (
            float(np.max(np.abs(R - np.eye(2)))) < 1e-9
            and float(np.max(np.abs(t_xz))) < 1e-9
            and abs(float(dy)) < 1e-9
        )

        return EpisodeData(
            episode_id=episode.episode_id,
            space_id=episode.space_id,
            timestamp=episode.timestamp,
            objects=new_objs,
            structure=episode.structure if is_identity else None,
            observed_bounds=new_bounds,
            camera_trajectory=new_traj,
            wall_xz=new_wall,
            floor_xz=new_floor,
            voxel_size_m=ep_vs,
            floor_y_world=new_floor_y,
        )

    def _align_structural_se2(
        self,
        episode: EpisodeData,
        mem_struct: Dict[str, Any],
        ep_wall: np.ndarray,
        ep_floor: np.ndarray,
        ep_floor_y: Optional[float],
        existing: Sequence[ConsolidatedLandmark],
    ) -> Tuple[EpisodeData, AlignmentInfo]:
        """Pure-NumPy 2D wall+floor occupancy-grid SE(2)+dy alignment via FFT + fine refinement."""
        cfg = self.config
        vs = max(0.05, float(mem_struct["voxel_size_m"]))
        mem_wall = _dedup_xz(mem_struct["wall_xz"], vs)
        mem_floor = _dedup_xz(mem_struct["floor_xz"], vs)
        mem_floor_y = mem_struct.get("floor_y_world")

        # 1. Build memory 2D grids on (Hx, Hz) with 2-cell padding
        mem_all = np.vstack([mem_wall, mem_floor]) if len(mem_floor) > 0 else mem_wall
        mem_q_all = np.rint(mem_all / vs).astype(np.int64)
        mem_min_q = mem_q_all.min(axis=0) - 2
        mem_max_q = mem_q_all.max(axis=0) + 2
        hx = int(mem_max_q[0] - mem_min_q[0] + 1)
        hz = int(mem_max_q[1] - mem_min_q[1] + 1)

        m_wall = np.zeros((hx, hz), dtype=np.float64)
        mw_q = np.rint(mem_wall / vs).astype(np.int64) - mem_min_q[None, :]
        m_wall[mw_q[:, 0], mw_q[:, 1]] = 1.0

        m_floor = np.zeros((hx, hz), dtype=np.float64)
        if len(mem_floor) > 0:
            mf_q = np.rint(mem_floor / vs).astype(np.int64) - mem_min_q[None, :]
            m_floor[mf_q[:, 0], mf_q[:, 1]] = 1.0
            m_floor[m_wall > 0.5] = 0.0

        m_wall_dil = _dilate_3x3_weighted(m_wall, w_orth=0.65, w_diag=0.40)
        m_floor_in = _inner_floor_mask(m_floor, m_wall)

        # Precompute episode's own unrotated inner-floor grid for fast symmetric conflict check
        ep_all0 = np.vstack([ep_wall, ep_floor]) if len(ep_floor) > 0 else ep_wall
        ep_q0 = np.rint(ep_all0 / vs).astype(np.int64)
        ep0_min_q = ep_q0.min(axis=0) - 2
        ep0_max_q = ep_q0.max(axis=0) + 2
        ex0 = int(ep0_max_q[0] - ep0_min_q[0] + 1)
        ez0 = int(ep0_max_q[1] - ep0_min_q[1] + 1)
        e0_wall = np.zeros((ex0, ez0), dtype=np.float64)
        ew0_q = np.rint(ep_wall / vs).astype(np.int64) - ep0_min_q[None, :]
        e0_wall[ew0_q[:, 0], ew0_q[:, 1]] = 1.0
        e0_floor = np.zeros((ex0, ez0), dtype=np.float64)
        if len(ep_floor) > 0:
            ef0_q = np.rint(ep_floor / vs).astype(np.int64) - ep0_min_q[None, :]
            e0_floor[ef0_q[:, 0], ef0_q[:, 1]] = 1.0
            e0_floor[e0_wall > 0.5] = 0.0
        e0_floor_in_bool = _inner_floor_mask(e0_floor, e0_wall) > 0.5
        has_ep_floor_in = bool(np.any(e0_floor_in_bool))

        # 2. Precompute fixed-size FFTs for memory grids ONCE
        ep_diam = float(np.linalg.norm(ep_all0.max(axis=0) - ep_all0.min(axis=0)))
        max_ep_cells = int(math.ceil(ep_diam / vs)) + 6
        nx = _next_pow2(hx + max_ep_cells)
        nz = _next_pow2(hz + max_ep_cells)

        def _rfft_pad(arr: np.ndarray) -> np.ndarray:
            return np.fft.rfft2(arr, s=(nx, nz))

        f_mw_dil = _rfft_pad(m_wall_dil)
        f_mw = _rfft_pad(m_wall)
        f_mf = _rfft_pad(m_floor)
        f_mf_in = _rfft_pad(m_floor_in)

        w_ww = 3.0
        w_ff = 0.6
        w_conf = 2.5

        # 3. Coarse 360-degree yaw sweep via 2D FFT cross-correlation
        step_deg = max(1.0, float(cfg.struct_coarse_yaw_step_deg))
        coarse_peaks: List[Tuple[float, float, float, float]] = []
        yaws = np.arange(0.0, 360.0, step_deg, dtype=np.float64)
        for y_deg in yaws:
            R = _rot2_yaw(math.radians(float(y_deg)))
            rw = ep_wall @ R.T
            rf = (ep_floor @ R.T) if len(ep_floor) > 0 else np.zeros((0, 2), dtype=np.float64)
            r_all = np.vstack([rw, rf]) if len(rf) > 0 else rw
            r_q = np.rint(r_all / vs).astype(np.int64)
            ep_min_q = r_q.min(axis=0) - 1
            ep_max_q = r_q.max(axis=0) + 1
            ex = int(ep_max_q[0] - ep_min_q[0] + 1)
            ez = int(ep_max_q[1] - ep_min_q[1] + 1)

            ew = np.zeros((ex, ez), dtype=np.float64)
            rw_q = np.rint(rw / vs).astype(np.int64) - ep_min_q[None, :]
            ew[rw_q[:, 0], rw_q[:, 1]] = 1.0

            ef = np.zeros((ex, ez), dtype=np.float64)
            if len(rf) > 0:
                rf_q = np.rint(rf / vs).astype(np.int64) - ep_min_q[None, :]
                ef[rf_q[:, 0], rf_q[:, 1]] = 1.0
                ef[ew > 0.5] = 0.0
            ef_in = _inner_floor_mask(ef, ew)

            f_ew = _rfft_pad(ew)
            f_ef = _rfft_pad(ef)
            f_ef_in = _rfft_pad(ef_in)
            f_tot = (
                w_ww * f_mw_dil * np.conj(f_ew)
                + w_ff * f_mf * np.conj(f_ef)
                - w_conf * (f_mf_in * np.conj(f_ew) + f_mw * np.conj(f_ef_in))
            )
            score_map = np.fft.irfft2(f_tot, s=(nx, nz))
            flat_idx = int(np.argmax(score_map))
            sx_raw, sz_raw = divmod(flat_idx, nz)
            peak_val = float(score_map[sx_raw, sz_raw])
            sx = sx_raw if sx_raw < hx else (sx_raw - nx)
            sz = sz_raw if sz_raw < hz else (sz_raw - nz)
            tx = float((mem_min_q[0] - ep_min_q[0] + sx) * vs)
            tz = float((mem_min_q[1] - ep_min_q[1] + sz) * vs)
            coarse_peaks.append((peak_val, float(y_deg), tx, tz))

        # Select top-K distinct yaw peaks (separated by >= 15 deg)
        coarse_peaks.sort(key=lambda item: item[0], reverse=True)
        top_k = max(1, int(cfg.struct_top_k_peaks))
        selected_peaks: List[Tuple[float, float, float, float]] = []
        for cand in coarse_peaks:
            if all(_angle_diff_deg(cand[1], prev[1]) >= 15.0 for prev in selected_peaks):
                selected_peaks.append(cand)
                if len(selected_peaks) >= top_k:
                    break
        if not selected_peaks:
            selected_peaks = coarse_peaks[:1]

        # 4. Precompute exact geometric lookup tables for fine refinement
        m_wall_near = _dilate_3x3_weighted(m_wall, w_orth=1.0, w_diag=1.0) > 0.5
        m_floor_near = _dilate_3x3_weighted(m_floor, w_orth=1.0, w_diag=1.0) > 0.5
        m_floor_in_bool = m_floor_in > 0.5
        m_wall_dist = _wall_dist_grid(m_wall, vs=vs, radius_cells=2)
        has_floor = len(mem_floor) >= 10 and len(ep_floor) >= 10

        # Precompute same-label object pairs for modest secondary symmetry tie-breaker
        obj_cands: List[Tuple[int, int]] = []
        mem_xyz = np.array([lm.xyz for lm in existing], dtype=np.float64) if existing else np.zeros((0, 3), dtype=np.float64)
        ep_xyz = np.array([o.xyz for o in episode.objects], dtype=np.float64) if episode.objects else np.zeros((0, 3), dtype=np.float64)
        if len(mem_xyz) > 0 and len(ep_xyz) > 0:
            for li, lm in enumerate(existing):
                ll = _norm_label(lm.label)
                for oi, obj in enumerate(episode.objects):
                    if _norm_label(obj.label) == ll:
                        obj_cands.append((li, oi))
        obj_denom = max(1, min(len(existing), len(episode.objects))) if obj_cands else 1
        inlier_thr = float(cfg.align_inlier_thresh_m)
        dy_tol = float(cfg.align_dy_tol_m)

        dy_base = (
            float(mem_floor_y - ep_floor_y)
            if (mem_floor_y is not None and ep_floor_y is not None)
            else None
        )
        n_ep_wall = max(1, len(ep_wall))
        n_ep_floor = max(1, len(ep_floor))
        conflict_denom_mw = max(1, min(len(mem_wall), len(ep_wall)))

        def _eval_candidate(
            y_deg: float, tx: float, tz: float
        ) -> Tuple[float, float, float, float, float, float, int, float, float]:
            R = _rot2_yaw(math.radians(y_deg))
            t_vec = np.array([tx, tz], dtype=np.float64)
            tw = ep_wall @ R.T + t_vec[None, :]
            tw_q = np.rint(tw / vs).astype(np.int64) - mem_min_q[None, :]
            in_b = (
                (tw_q[:, 0] >= 0)
                & (tw_q[:, 0] < hx)
                & (tw_q[:, 1] >= 0)
                & (tw_q[:, 1] < hz)
            )
            w_hits = np.zeros(len(ep_wall), dtype=bool)
            c_ew_hits = np.zeros(len(ep_wall), dtype=bool)
            w_dists = np.full(len(ep_wall), 3.0 * vs, dtype=np.float64)
            if np.any(in_b):
                ix = tw_q[in_b, 0]
                iz = tw_q[in_b, 1]
                w_hits[in_b] = m_wall_near[ix, iz]
                c_ew_hits[in_b] = m_floor_in_bool[ix, iz]
                w_dists[in_b] = m_wall_dist[ix, iz]
            wall_ov = float(np.sum(w_hits) / n_ep_wall)
            c_ew_mf = float(np.sum(c_ew_hits) / n_ep_wall)
            res_m = float(np.mean(w_dists[w_hits])) if np.any(w_hits) else float(3.0 * vs)

            floor_ov = 0.0
            if has_floor:
                tf = ep_floor @ R.T + t_vec[None, :]
                tf_q = np.rint(tf / vs).astype(np.int64) - mem_min_q[None, :]
                in_bf = (
                    (tf_q[:, 0] >= 0)
                    & (tf_q[:, 0] < hx)
                    & (tf_q[:, 1] >= 0)
                    & (tf_q[:, 1] < hz)
                )
                if np.any(in_bf):
                    f_hits = m_floor_near[tf_q[in_bf, 0], tf_q[in_bf, 1]]
                    floor_ov = float(np.sum(f_hits) / n_ep_floor)

            c_mw_ef = 0.0
            if has_ep_floor_in:
                mw_ep = (mem_wall - t_vec[None, :]) @ R
                mw_ep_q = np.rint(mw_ep / vs).astype(np.int64) - ep0_min_q[None, :]
                in_be = (
                    (mw_ep_q[:, 0] >= 0)
                    & (mw_ep_q[:, 0] < ex0)
                    & (mw_ep_q[:, 1] >= 0)
                    & (mw_ep_q[:, 1] < ez0)
                )
                if np.any(in_be):
                    n_mw_conf = int(np.sum(e0_floor_in_bool[mw_ep_q[in_be, 0], mw_ep_q[in_be, 1]]))
                    c_mw_ef = float(n_mw_conf / conflict_denom_mw)

            conflict = max(c_ew_mf, c_mw_ef)
            struct_score = (
                (0.65 * wall_ov + 0.35 * floor_ov - 1.5 * conflict)
                if has_floor
                else (wall_ov - 1.5 * conflict)
            )

            # Modest secondary tie-breaker from same-label object proximity
            obj_inliers = 0
            dy_val = dy_base if dy_base is not None else 0.0
            if obj_cands:
                pred_xz = ep_xyz[:, [0, 2]] @ R.T + t_vec[None, :]
                scored_o: List[Tuple[float, int, int]] = []
                for li, oi in obj_cands:
                    dxz = float(np.linalg.norm(pred_xz[oi] - mem_xyz[li, [0, 2]]))
                    if dxz <= inlier_thr:
                        if dy_base is None or abs(float((ep_xyz[oi, 1] + dy_base) - mem_xyz[li, 1])) <= dy_tol:
                            scored_o.append((dxz, li, oi))
                scored_o.sort(key=lambda x: x[0])
                ul: set = set()
                uo: set = set()
                dy_samples: List[float] = []
                for _d, li, oi in scored_o:
                    if li in ul or oi in uo:
                        continue
                    ul.add(li)
                    uo.add(oi)
                    obj_inliers += 1
                    dy_samples.append(float(mem_xyz[li, 1] - ep_xyz[oi, 1]))
                if dy_base is None and dy_samples:
                    dy_val = float(np.median(dy_samples))

            obj_ratio = float(obj_inliers / obj_denom) if obj_cands else 0.0
            rank_score = struct_score + 0.08 * min(1.0, obj_ratio) - 0.05 * (res_m / max(vs, 0.1))
            return (
                rank_score,
                struct_score,
                wall_ov,
                floor_ov,
                conflict,
                res_m,
                obj_inliers,
                obj_ratio,
                dy_val,
            )

        # 5. Fine refinement around each top-K peak
        best: Optional[Tuple[float, float, float, float, float, float, float, float, float, int, float, float]] = None
        # tuple: (rank_score, struct_score, yaw_deg, tx, tz, wall_ov, floor_ov, conflict, res_m, obj_inl, obj_ratio, dy)
        coarse_shift = (-vs, 0.0, vs)
        fine_shift = (-0.5 * vs, 0.0, 0.5 * vs)
        for _pk_val, y0, tx0, tz0 in selected_peaks:
            local_best = None
            for dyaw in range(-4, 5):
                yy = y0 + float(dyaw)
                for dx in coarse_shift:
                    for dz in coarse_shift:
                        ev = _eval_candidate(yy, tx0 + dx, tz0 + dz)
                        if local_best is None or ev[0] > local_best[0]:
                            local_best = (ev[0], ev[1], yy, tx0 + dx, tz0 + dz, ev[2], ev[3], ev[4], ev[5], ev[6], ev[7], ev[8])
            assert local_best is not None
            _, _, yb, txb, tzb, *_ = local_best
            for dyaw_f in (-0.5, 0.0, 0.5):
                yy = yb + dyaw_f
                for dx in fine_shift:
                    for dz in fine_shift:
                        ev = _eval_candidate(yy, txb + dx, tzb + dz)
                        if local_best is None or ev[0] > local_best[0]:
                            local_best = (ev[0], ev[1], yy, txb + dx, tzb + dz, ev[2], ev[3], ev[4], ev[5], ev[6], ev[7], ev[8])
            if best is None or local_best[0] > best[0]:
                best = local_best

        assert best is not None
        (
            _rank_sc,
            struct_sc,
            best_yaw_raw,
            best_tx,
            best_tz,
            best_wall_ov,
            best_floor_ov,
            best_conflict,
            best_res_m,
            best_obj_inl,
            best_obj_ratio,
            best_dy,
        ) = best
        best_yaw = _norm_angle_deg(best_yaw_raw)
        R_best = _rot2_yaw(math.radians(best_yaw))
        t_best = np.array([best_tx, best_tz], dtype=np.float64)

        # 6. CoMP-style strict safe refusal
        refusal_reason = ""
        if best_wall_ov < float(cfg.struct_min_wall_overlap):
            refusal_reason = f"low_wall_overlap:{best_wall_ov:.3f}<{cfg.struct_min_wall_overlap:.3f}"
        elif best_conflict > float(cfg.struct_max_conflict_ratio):
            refusal_reason = f"high_conflict_ratio:{best_conflict:.3f}>{cfg.struct_max_conflict_ratio:.3f}"
        elif struct_sc < float(cfg.struct_min_score):
            refusal_reason = f"low_structural_score:{struct_sc:.3f}<{cfg.struct_min_score:.3f}"

        if refusal_reason:
            return episode, AlignmentInfo(
                status="unaligned",
                method="structural_se2",
                yaw_deg=best_yaw,
                tx=best_tx,
                tz=best_tz,
                dy=best_dy,
                inliers=best_obj_inl,
                inlier_ratio=best_obj_ratio,
                residual_m=best_res_m,
                wall_overlap=best_wall_ov,
                floor_overlap=best_floor_ov,
                conflict_ratio=best_conflict,
                reason=refusal_reason,
            )

        aligned_ep = self._apply_se2_dy_episode(episode, R_best, t_best, best_dy)
        return aligned_ep, AlignmentInfo(
            status="aligned",
            method="structural_se2",
            yaw_deg=best_yaw,
            tx=best_tx,
            tz=best_tz,
            dy=best_dy,
            inliers=best_obj_inl,
            inlier_ratio=best_obj_ratio,
            residual_m=best_res_m,
            wall_overlap=best_wall_ov,
            floor_overlap=best_floor_ov,
            conflict_ratio=best_conflict,
            reason="ok",
        )

    def _align_episode_frame(
        self,
        episode: EpisodeData,
        existing: Optional[Sequence[ConsolidatedLandmark]] = None,
    ) -> Tuple[EpisodeData, AlignmentInfo]:
        """Gravity-aligned SE(2)+dy alignment of an episode into memory frame.

        Prefers universal 2D wall+floor structural occupancy-grid SE(2)+dy alignment
        when both memory and episode carry 2D structure; seamlessly falls back to
        same-label landmark pairwise voting + 2D Kabsch refinement otherwise.
        """
        cfg = self.config
        if not cfg.enable_alignment:
            return episode, AlignmentInfo(status="disabled", method="none", reason="alignment_disabled")

        space_id = int(episode.space_id)
        mem = list(existing) if existing is not None else self.get_landmarks(space_id=space_id)
        mem_struct = self.get_space_structure(space_id)
        ep_wall, ep_floor, _ep_vs, ep_floor_y = _extract_episode_structure(episode)

        if not mem and mem_struct is None:
            return episode, AlignmentInfo(status="first_episode", method="none", reason="empty_memory")

        min_walls = max(1, int(cfg.struct_min_wall_cells))
        if (
            mem_struct is not None
            and len(mem_struct["wall_xz"]) >= min_walls
            and len(ep_wall) >= min_walls
        ):
            return self._align_structural_se2(
                episode=episode,
                mem_struct=mem_struct,
                ep_wall=ep_wall,
                ep_floor=ep_floor,
                ep_floor_y=ep_floor_y,
                existing=mem,
            )

        if not mem:
            return episode, AlignmentInfo(status="first_episode", method="none", reason="empty_memory")
        if not episode.objects:
            return episode, AlignmentInfo(status="unaligned", method="landmark_se2", reason="empty_episode")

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
                method="landmark_se2",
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
                method="landmark_se2",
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
        yaw_deg = _yaw_deg_from_rot2(R_ref)

        # CoMP-style safe refusal gates
        if len(best_inliers) < min_inliers:
            return episode, AlignmentInfo(
                status="unaligned",
                method="landmark_se2",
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
                method="landmark_se2",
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
                method="landmark_se2",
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
            method="landmark_se2",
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
        """Visibility-aware check; returns False (no absence penalty) if outside observed footprint."""
        p = np.asarray(pos_world, dtype=np.float64).reshape(3)

        # Tier 1: explicit StructuralMap free-space carving
        if episode.structure is not None and hasattr(episode.structure, "is_free_at"):
            return bool(episode.structure.is_free_at(p, radius_m=0.25))

        # Tier 2: aligned 2D observed floor/wall coverage footprint (dilated by coverage_dilation_m)
        ep_wall, ep_floor, _ep_vs, _ep_fy = _extract_episode_structure(episode)
        if len(ep_floor) > 0 or len(ep_wall) > 0:
            parts = [arr for arr in (ep_floor, ep_wall) if len(arr) > 0]
            cov_xz = np.vstack(parts)
            dists_xz = np.linalg.norm(cov_xz - p[[0, 2]][None, :], axis=1)
            return bool(float(np.min(dists_xz)) <= float(self.config.coverage_dilation_m))

        # Tier 3: explicit observed 3D bounding box (synthetic / coverage-free episodes)
        if episode.observed_bounds is not None:
            bmin = np.asarray(episode.observed_bounds[0], dtype=np.float64).reshape(3)
            bmax = np.asarray(episode.observed_bounds[1], dtype=np.float64).reshape(3)
            return bool(np.all(p >= bmin) and np.all(p <= bmax))

        # Tier 4: camera trajectory proximity (fallback when no 2D coverage data exists)
        if episode.camera_trajectory is not None:
            from hvwe.room_topology import normalize_trajectory_txyz_yaw

            norm_t = normalize_trajectory_txyz_yaw(episode.camera_trajectory)
            if len(norm_t) > 0:
                dists = np.linalg.norm(norm_t[:, 1:4] - p[None, :], axis=1)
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

        # Persist/merge 2D structural occupancy map ONLY when first episode, aligned, or alignment disabled
        if not is_unaligned:
            ep_w, ep_f, ep_vs, ep_fy = _extract_episode_structure(ep)
            if len(ep_w) > 0 or len(ep_f) > 0 or ep.camera_trajectory is not None:
                self._merge_space_structure(
                    space_id, ep_w, ep_f, ep_vs, ep_fy, ts, ep_traj=ep.camera_trajectory
                )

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
                    if not _labels_compatible(obj.label, lm_lbl):
                        continue
                    dist = float(np.linalg.norm(obj.xyz - lm.xyz))
                    comb_sigma = math.sqrt(lm.sigma_m ** 2 + obj.sigma_m ** 2)
                    d_maha = dist / max(1e-6, comb_sigma)
                    iou = _aabb_iou_3d(lm.xyz, lm.size, obj.xyz, obj.size)
                    if (d_maha <= cfg.mahalanobis_thresh and dist <= cfg.max_match_dist_m) or (
                        iou >= cfg.iou_thresh and dist <= cfg.max_match_dist_m * 1.5
                    ):
                        # Small tie-breaker preferring exact label over synonym group match
                        lbl_pen = 0.0 if _norm_label(obj.label) == lm_lbl else 0.15
                        score = d_maha - iou + lbl_pen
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
                if obj.visual_emb is None or not _labels_compatible(obj.label, lm.label):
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
                    rem_lms_by_lbl.setdefault(_label_group(existing[li].label), []).append(li)
            rem_objs_by_lbl: Dict[str, List[int]] = {}
            for oi in unmatched_objs:
                if oi not in moved_objs:
                    rem_objs_by_lbl.setdefault(_label_group(ep.objects[oi].label), []).append(oi)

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
                    if cfg.moved_min_dist_m <= dist <= cfg.moved_max_geom_dist_m and self._is_position_observed(lm.xyz, ep):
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

        # 5b. Reconcile persistent topological rooms & assign landmark.room_id (only when aligned)
        rooms_total, rooms_matched, rooms_created = (len(self.get_rooms(space_id)), 0, 0)
        if not is_unaligned:
            rooms_total, rooms_matched, rooms_created = self._reconcile_rooms_for_space(
                space_id=space_id,
                ep=ep,
                surviving=surviving,
                preserved_anomalies=preserved_anomalies,
                ts=ts,
            )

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
            rooms_total=rooms_total,
            rooms_matched=rooms_matched,
            rooms_created=rooms_created,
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
        total_rooms_matched = 0
        total_rooms_created = 0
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
            total_rooms_matched += rep.rooms_matched
            total_rooms_created += rep.rooms_created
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
            rooms_total=last_report.rooms_total,
            rooms_matched=total_rooms_matched,
            rooms_created=total_rooms_created,
        )


__all__ = [
    "DeepSleepConfig",
    "EpisodeObject",
    "EpisodeData",
    "ConsolidatedLandmark",
    "PersistentRoom",
    "AlignmentInfo",
    "SleepReport",
    "DeepSleepConsolidator",
]
