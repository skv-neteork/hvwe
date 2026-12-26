"""Pure-NumPy 2D geometric room, portal, and shared-wall segmentation for HVWE.

Extracts topological rooms, traversable portals (doorways / corridor bottlenecks),
shared walls between adjacent rooms, and camera room-transition sequences directly
from ``StructuralMap`` 2D ``wall_xz`` and ``floor_xz`` occupancy grids — zero
external vision/scipy dependencies and zero hardcoded scene rules.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RoomTopologyConfig:
    """Universal geometric parameters for 2D room/portal segmentation."""

    voxel_size_m: float = 0.2
    core_thresholds_m: Tuple[float, ...] = (0.75, 0.65, 0.55, 0.45)
    min_core_area_m2: float = 0.40
    min_room_area_m2: float = 1.60
    corridor_max_half_width_m: float = 0.60
    shared_wall_probe_cells: int = 2
    min_shared_wall_cells: int = 4
    traj_reach_dilation_cells: int = 2
    traj_max_dist_m: float = 4.5
    max_portal_half_width_m: float = 0.70
    saddle_pinch_ratio: float = 0.72
    max_object_snap_dist_m: float = 1.20


@dataclass
class GeometricRoom:
    """One segmented room or corridor region in world XZ."""

    room_id: int
    kind: str  # "room" | "corridor"
    area_m2: float
    center_xz: Tuple[float, float]
    bounds_xz: Tuple[float, float, float, float]  # (min_x, min_z, max_x, max_z)
    max_half_width_m: float
    object_ids: List[Any] = field(default_factory=list)
    cells_q: List[Tuple[int, int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": int(self.room_id),
            "kind": self.kind,
            "area_m2": round(float(self.area_m2), 2),
            "center_xz": [round(float(self.center_xz[0]), 3), round(float(self.center_xz[1]), 3)],
            "bounds_xz": [round(float(v), 3) for v in self.bounds_xz],
            "max_half_width_m": round(float(self.max_half_width_m), 3),
            "object_ids": list(self.object_ids),
        }


@dataclass
class RoomPortal:
    """Traversable doorway / bottleneck connecting two adjacent rooms."""

    room_a: int
    room_b: int
    center_xz: Tuple[float, float]
    width_m: float
    n_cells: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_a": int(self.room_a),
            "room_b": int(self.room_b),
            "center_xz": [round(float(self.center_xz[0]), 3), round(float(self.center_xz[1]), 3)],
            "width_m": round(float(self.width_m), 3),
            "n_cells": int(self.n_cells),
        }


@dataclass
class SharedWall:
    """Wall segment separating two distinct rooms."""

    room_a: int
    room_b: int
    center_xz: Tuple[float, float]
    length_m: float
    n_cells: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_a": int(self.room_a),
            "room_b": int(self.room_b),
            "center_xz": [round(float(self.center_xz[0]), 3), round(float(self.center_xz[1]), 3)],
            "length_m": round(float(self.length_m), 3),
            "n_cells": int(self.n_cells),
        }


@dataclass
class RoomTopologyResult:
    """Complete 2D geometric room topology extracted from a scene."""

    rooms: List[GeometricRoom] = field(default_factory=list)
    portals: List[RoomPortal] = field(default_factory=list)
    shared_walls: List[SharedWall] = field(default_factory=list)
    trajectory_transitions: List[Dict[str, Any]] = field(default_factory=list)
    selected_core_thresh_m: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_rooms": len(self.rooms),
            "rooms": [r.to_dict() for r in self.rooms],
            "portals": [p.to_dict() for p in self.portals],
            "shared_walls": [w.to_dict() for w in self.shared_walls],
            "trajectory_transitions": list(self.trajectory_transitions),
            "selected_core_thresh_m": round(float(self.selected_core_thresh_m), 3),
        }


# ------------------------------------------------------------------ pure-NumPy grid ops


def _chamfer_distance_m(free_mask: np.ndarray, voxel_size_m: float) -> np.ndarray:
    """Fast 2-pass 3x3 chamfer distance transform (in meters) from non-free cells."""
    h, w = free_mask.shape
    inf = 1e6
    d = np.where(free_mask, inf, 0.0).astype(np.float64)
    # Border cells outside grid act as unknown obstacles
    # Forward pass
    for r in range(h):
        for c in range(w):
            if d[r, c] == 0.0:
                continue
            v = d[r, c]
            if r == 0 or c == 0 or r == h - 1 or c == w - 1:
                v = min(v, 1.0)
            if r > 0:
                v = min(v, d[r - 1, c] + 1.0)
                if c > 0:
                    v = min(v, d[r - 1, c - 1] + 1.41421356)
                if c + 1 < w:
                    v = min(v, d[r - 1, c + 1] + 1.41421356)
            if c > 0:
                v = min(v, d[r, c - 1] + 1.0)
            d[r, c] = v
    # Backward pass
    for r in range(h - 1, -1, -1):
        for c in range(w - 1, -1, -1):
            if d[r, c] == 0.0:
                continue
            v = d[r, c]
            if r + 1 < h:
                v = min(v, d[r + 1, c] + 1.0)
                if c > 0:
                    v = min(v, d[r + 1, c - 1] + 1.41421356)
                if c + 1 < w:
                    v = min(v, d[r + 1, c + 1] + 1.41421356)
            if c + 1 < w:
                v = min(v, d[r, c + 1] + 1.0)
            d[r, c] = v
    return d * float(voxel_size_m)


def _connected_components_4(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """4-connected component labeling on a 2D bool mask (pure Python/NumPy)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    for r in range(h):
        for c in range(w):
            if not mask[r, c] or labels[r, c] != 0:
                continue
            cur += 1
            q = collections.deque([(r, c)])
            labels[r, c] = cur
            while q:
                rr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = cur
                        q.append((nr, nc))
    return labels, cur


def _watershed_bfs(free_mask: np.ndarray, seed_labels: np.ndarray) -> np.ndarray:
    """Multi-source geodesic BFS expanding seed room labels across free_mask."""
    h, w = free_mask.shape
    out = seed_labels.copy()
    q = collections.deque()
    sr, sc = np.nonzero(out > 0)
    for r, c in zip(sr.tolist(), sc.tolist()):
        q.append((r, c))
    while q:
        rr, cc = q.popleft()
        lab = out[rr, cc]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = rr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and free_mask[nr, nc] and out[nr, nc] == 0:
                out[nr, nc] = lab
                q.append((nr, nc))
    return out


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    out = mask.copy()
    for _ in range(radius):
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]
        nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]
        nxt[:, :-1] |= out[:, 1:]
        out = nxt
    return out


def normalize_trajectory_txyz_yaw(
    camera_trajectory: Optional[Sequence[Sequence[float]]],
) -> np.ndarray:
    """Canonicalize camera trajectory to shape (N, 5): [t, x, y, z, yaw_rad].

    Supports:
    - (N, >=5): UnifiedEyes format [t, x, y, z, yaw_rad, ...]
    - (N, 4): [t, x, y, z]
    - (N, 3): [x, y, z]
    - (N, 2): [x, z]
    """
    if camera_trajectory is None:
        return np.zeros((0, 5), dtype=np.float64)
    raw = np.asarray(camera_trajectory, dtype=np.float64)
    if raw.size == 0:
        return np.zeros((0, 5), dtype=np.float64)
    if raw.ndim == 1:
        if raw.size in (2, 3, 4, 5):
            raw = raw.reshape(1, -1)
        else:
            return np.zeros((0, 5), dtype=np.float64)
    n, cols = raw.shape
    out = np.zeros((n, 5), dtype=np.float64)
    if cols >= 5:
        out[:, :] = raw[:, :5]
    elif cols == 4:
        out[:, :4] = raw[:, :4]
    elif cols == 3:
        out[:, 0] = np.arange(n, dtype=np.float64)
        out[:, 1:4] = raw[:, :3]
    elif cols == 2:
        out[:, 0] = np.arange(n, dtype=np.float64)
        out[:, 1] = raw[:, 0]
        out[:, 3] = raw[:, 1]
    else:
        return np.zeros((0, 5), dtype=np.float64)
    finite = np.all(np.isfinite(out[:, [1, 3]]), axis=1)
    return out[finite]


def _segment_crosses_wall(
    r0: int, c0: int, r1: int, c1: int, wall_mask: np.ndarray
) -> bool:
    """Check whether discrete grid line (r0,c0)->(r1,c1) crosses any wall cell."""
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps <= 1:
        return False
    h, w = wall_mask.shape
    for s in range(1, steps):
        rr = int(round(r0 + (r1 - r0) * (s / steps)))
        cc = int(round(c0 + (c1 - c0) * (s / steps)))
        if 0 <= rr < h and 0 <= cc < w and wall_mask[rr, cc]:
            return True
    return False


# ------------------------------------------------------------------ main entry point


def segment_rooms_from_structure(
    wall_xz: Sequence[Sequence[float]],
    floor_xz: Sequence[Sequence[float]],
    voxel_size_m: float = 0.2,
    camera_trajectory: Optional[Sequence[Sequence[float]]] = None,
    objects: Optional[Sequence[Dict[str, Any]]] = None,
    config: Optional[RoomTopologyConfig] = None,
) -> RoomTopologyResult:
    """Segment a 2D occupancy map into rooms, corridors, portals, and shared walls."""
    cfg = config or RoomTopologyConfig(voxel_size_m=voxel_size_m)
    vs = max(0.05, float(voxel_size_m or cfg.voxel_size_m))
    cell_area = vs * vs

    w_arr = np.asarray(wall_xz, dtype=np.float64).reshape(-1, 2) if len(wall_xz) else np.zeros((0, 2))
    f_arr = np.asarray(floor_xz, dtype=np.float64).reshape(-1, 2) if len(floor_xz) else np.zeros((0, 2))
    if len(f_arr) == 0:
        return RoomTopologyResult()

    all_pts = np.vstack([w_arr, f_arr]) if len(w_arr) else f_arr
    min_x, min_z = float(all_pts[:, 0].min()) - vs, float(all_pts[:, 1].min()) - vs
    max_x, max_z = float(all_pts[:, 0].max()) + vs, float(all_pts[:, 1].max()) + vs
    nx = int(round((max_x - min_x) / vs)) + 2
    nz = int(round((max_z - min_z) / vs)) + 2

    def _to_rc(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = np.clip(np.rint((pts[:, 0] - min_x) / vs).astype(np.int32), 0, nx - 1)
        r = np.clip(np.rint((pts[:, 1] - min_z) / vs).astype(np.int32), 0, nz - 1)
        return r, c

    def _rc_to_xz(r: float, c: float) -> Tuple[float, float]:
        return (min_x + c * vs, min_z + r * vs)

    wall_mask = np.zeros((nz, nx), dtype=bool)
    if len(w_arr):
        wr, wc = _to_rc(w_arr)
        wall_mask[wr, wc] = True

    free_mask = np.zeros((nz, nx), dtype=bool)
    fr, fc = _to_rc(f_arr)
    free_mask[fr, fc] = True
    free_mask &= ~wall_mask

    # Filter free_mask to regions reachable near the camera trajectory (drops distant outdoor/window rays)
    traj_norm = normalize_trajectory_txyz_yaw(camera_trajectory)
    traj_arr = traj_norm[:, [0, 1, 3]] if len(traj_norm) else np.zeros((0, 3), dtype=np.float64)  # (t, x, z)
    if len(traj_arr):
        tr_r, tr_c = _to_rc(traj_arr[:, 1:3])
        traj_seed = np.zeros((nz, nx), dtype=bool)
        traj_seed[tr_r, tr_c] = True
        # Camera trajectory cannot pass through a solid wall; clear stray wall hits under camera feet
        wall_mask[traj_seed] = False
        free_mask = np.zeros((nz, nx), dtype=bool)
        free_mask[fr, fc] = True
        free_mask &= ~wall_mask
        # Ensure camera path itself is traversable and clip far-away window/hallway tails
        traj_near = _dilate_mask(traj_seed, max(1, int(round(cfg.traj_max_dist_m / vs))))
        free_mask &= traj_near
        free_mask |= traj_seed
        cc_all, _ = _connected_components_4(free_mask)
        seed_dil = _dilate_mask(traj_seed, cfg.traj_reach_dilation_cells)
        reachable_ids = set(np.unique(cc_all[seed_dil & (cc_all > 0)]).tolist())
        if reachable_ids:
            keep = np.isin(cc_all, list(reachable_ids))
            free_mask &= keep

    if not np.any(free_mask):
        return RoomTopologyResult()

    dist_m = _chamfer_distance_m(free_mask, vs)
    min_core_cells = max(2, int(round(cfg.min_core_area_m2 / cell_area)))
    min_room_cells = max(4, int(round(cfg.min_room_area_m2 / cell_area)))

    # Select coarsest threshold yielding >=2 genuinely pinched rooms (Saddle-Pinch anti-fragmentation)
    best_labels: Optional[np.ndarray] = None
    best_thresh = 0.0

    for thresh in cfg.core_thresholds_m:
        core_mask = free_mask & (dist_m >= float(thresh))
        core_cc, n_cc = _connected_components_4(core_mask)
        if n_cc == 0:
            continue
        seeds = np.zeros_like(core_cc)
        kept_id = 0
        for cid in range(1, n_cc + 1):
            if int(np.sum(core_cc == cid)) >= min_core_cells:
                kept_id += 1
                seeds[core_cc == cid] = kept_id
        if kept_id == 0:
            continue
        ws = _watershed_bfs(free_mask, seeds)
        # Saddle-pinch merge: merge adjacent basins whose shared boundary is not genuinely pinched
        changed = True
        while changed:
            changed = False
            ids_now = sorted(int(x) for x in np.unique(ws) if x > 0)
            if len(ids_now) <= 1:
                break
            max_hw_map = {rid: float(np.max(dist_m[ws == rid])) for rid in ids_now}
            area_map = {rid: int(np.sum(ws == rid)) for rid in ids_now}
            saddles: Dict[Tuple[int, int], float] = {}
            for r in range(nz):
                for c in range(nx):
                    la = int(ws[r, c])
                    if la == 0:
                        continue
                    for dr, dc in ((0, 1), (1, 0)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < nz and 0 <= nc < nx:
                            lb = int(ws[nr, nc])
                            if lb > 0 and lb != la:
                                pair = (min(la, lb), max(la, lb))
                                d_edge = 0.5 * (float(dist_m[r, c]) + float(dist_m[nr, nc]))
                                if d_edge > saddles.get(pair, 0.0):
                                    saddles[pair] = d_edge
            for (a, b), d_sad in sorted(saddles.items(), key=lambda kv: -kv[1]):
                pinch_lim = min(
                    float(cfg.max_portal_half_width_m),
                    float(cfg.saddle_pinch_ratio) * min(max_hw_map[a], max_hw_map[b]),
                )
                if d_sad > pinch_lim or min(area_map[a], area_map[b]) < min_room_cells:
                    # Merge smaller basin into larger basin
                    keep_id, drop_id = (a, b) if area_map[a] >= area_map[b] else (b, a)
                    ws[ws == drop_id] = keep_id
                    changed = True
                    break
        valid_rooms = sum(
            1 for rid in np.unique(ws) if rid > 0 and int(np.sum(ws == rid)) >= min_room_cells
        )
        if valid_rooms >= 2:
            best_labels = ws
            best_thresh = float(thresh)
            break

    if best_labels is None:
        # Single-room fallback
        best_labels = np.where(free_mask, 1, 0).astype(np.int32)
        best_thresh = 0.0

    # Merge tiny regions (< min_room_cells) into their most-connected neighbor
    room_ids = sorted(int(x) for x in np.unique(best_labels) if x > 0)
    if len(room_ids) > 1:
        for rid in list(room_ids):
            rm = best_labels == rid
            if int(np.sum(rm)) >= min_room_cells:
                continue
            neigh = _dilate_mask(rm, 1) & (best_labels > 0) & (~rm)
            vals, counts = np.unique(best_labels[neigh], return_counts=True)
            if len(vals):
                target = int(vals[int(np.argmax(counts))])
                best_labels[rm] = target

    # Re-index room IDs cleanly 1..K (ordered by area descending)
    raw_ids = [int(x) for x in np.unique(best_labels) if x > 0]
    raw_ids.sort(key=lambda rid: int(np.sum(best_labels == rid)), reverse=True)
    remap = {old: new for new, old in enumerate(raw_ids, start=1)}
    labels = np.zeros_like(best_labels)
    for old, new in remap.items():
        labels[best_labels == old] = new

    # Build GeometricRoom summaries
    rooms: List[GeometricRoom] = []
    for rid in range(1, len(raw_ids) + 1):
        rr, cc = np.nonzero(labels == rid)
        area = float(len(rr) * cell_area)
        cx, cz = _rc_to_xz(float(np.mean(rr)), float(np.mean(cc)))
        b_min_x, b_min_z = _rc_to_xz(float(rr.min()), float(cc.min()))
        b_max_x, b_max_z = _rc_to_xz(float(rr.max()), float(cc.max()))
        max_hw = float(np.max(dist_m[rr, cc])) if len(rr) else 0.0
        kind = "corridor" if max_hw < cfg.corridor_max_half_width_m else "room"
        xs_world = min_x + cc.astype(np.float64) * vs
        zs_world = min_z + rr.astype(np.float64) * vs
        cells_q = sorted(
            {(int(round(x / vs)), int(round(z / vs))) for x, z in zip(xs_world.tolist(), zs_world.tolist())}
        )
        rooms.append(
            GeometricRoom(
                room_id=rid,
                kind=kind,
                area_m2=area,
                center_xz=(cx, cz),
                bounds_xz=(b_min_x, b_min_z, b_max_x, b_max_z),
                max_half_width_m=max_hw,
                cells_q=cells_q,
            )
        )

    # Extract Portals (4-adjacent traversable boundary between distinct rooms)
    portal_cells: Dict[Tuple[int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    for r in range(nz):
        for c in range(nx):
            la = int(labels[r, c])
            if la == 0:
                continue
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < nz and 0 <= nc < nx:
                    lb = int(labels[nr, nc])
                    if lb > 0 and lb != la:
                        pair = (min(la, lb), max(la, lb))
                        portal_cells[pair].append(_rc_to_xz(0.5 * (r + nr), 0.5 * (c + nc)))

    portals: List[RoomPortal] = []
    for (ra, rb), pts_p in sorted(portal_cells.items()):
        p_arr = np.asarray(pts_p, dtype=np.float64)
        span = float(np.linalg.norm(p_arr.max(axis=0) - p_arr.min(axis=0))) + vs
        portals.append(
            RoomPortal(
                room_a=ra,
                room_b=rb,
                center_xz=(float(p_arr[:, 0].mean()), float(p_arr[:, 1].mean())),
                width_m=span,
                n_cells=len(pts_p),
            )
        )

    # Extract Shared Walls (wall cells touching >=2 distinct rooms within probe radius)
    wall_pair_cells: Dict[Tuple[int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    probe = max(1, int(cfg.shared_wall_probe_cells))
    wr_idx, wc_idx = np.nonzero(wall_mask)
    for r, c in zip(wr_idx.tolist(), wc_idx.tolist()):
        r0, r1 = max(0, r - probe), min(nz, r + probe + 1)
        c0, c1 = max(0, c - probe), min(nx, c + probe + 1)
        adj = sorted(int(x) for x in np.unique(labels[r0:r1, c0:c1]) if x > 0)
        if len(adj) >= 2:
            for i in range(len(adj)):
                for j in range(i + 1, len(adj)):
                    wall_pair_cells[(adj[i], adj[j])].append(_rc_to_xz(float(r), float(c)))

    shared_walls: List[SharedWall] = []
    for (ra, rb), pts_w in sorted(wall_pair_cells.items()):
        if len(pts_w) < cfg.min_shared_wall_cells:
            continue
        wa = np.asarray(pts_w, dtype=np.float64)
        length = float(np.linalg.norm(wa.max(axis=0) - wa.min(axis=0))) + vs
        shared_walls.append(
            SharedWall(
                room_a=ra,
                room_b=rb,
                center_xz=(float(wa[:, 0].mean()), float(wa[:, 1].mean())),
                length_m=length,
                n_cells=len(pts_w),
            )
        )

    # Assign objects to nearest room cell (preferring line-of-sight without crossing a wall)
    room_by_id = {rm.room_id: rm for rm in rooms}
    if objects:
        free_r, free_c = np.nonzero(labels > 0)
        free_xz = np.column_stack([min_x + free_c * vs, min_z + free_r * vs])
        free_labs = labels[free_r, free_c]
        max_snap_sq = float(cfg.max_object_snap_dist_m) ** 2
        for obj in objects:
            xyz = obj.get("xyz") if isinstance(obj, dict) else getattr(obj, "xyz", None)
            oid = obj.get("id", obj.get("obj_id")) if isinstance(obj, dict) else getattr(obj, "id", None)
            if xyz is None or len(xyz) < 3 or len(free_xz) == 0:
                continue
            q = np.array([float(xyz[0]), float(xyz[2])], dtype=np.float64)
            d2 = np.sum((free_xz - q) ** 2, axis=1)
            qr, qc = _to_rc(q.reshape(1, 2))
            q_r, q_c = int(qr[0]), int(qc[0])
            # Check top-K nearest free cells for unobstructed line-of-sight first
            k_top = min(16, len(d2))
            top_idx = np.argpartition(d2, k_top - 1)[:k_top]
            top_idx = top_idx[np.argsort(d2[top_idx])]
            chosen_idx = int(top_idx[0])
            for cand in top_idx.tolist():
                if d2[cand] > max_snap_sq and cand != chosen_idx:
                    break
                if not _segment_crosses_wall(q_r, q_c, int(free_r[cand]), int(free_c[cand]), wall_mask):
                    chosen_idx = cand
                    break
            rid = int(free_labs[chosen_idx])
            if rid in room_by_id:
                room_by_id[rid].object_ids.append(oid)

    # Extract camera room transitions along trajectory
    transitions: List[Dict[str, Any]] = []
    if len(traj_arr):
        prev_rid: Optional[int] = None
        for row in traj_arr:
            t_s, tx, tz = float(row[0]), float(row[1]), float(row[2])
            rr, cc = _to_rc(np.array([[tx, tz]]))
            rid = int(labels[rr[0], cc[0]])
            if rid == 0:
                continue
            if prev_rid is not None and rid != prev_rid:
                transitions.append(
                    {
                        "t": round(t_s, 2),
                        "from_room": int(prev_rid),
                        "to_room": int(rid),
                        "xz": [round(tx, 3), round(tz, 3)],
                    }
                )
            prev_rid = rid

    # If trajectory crossed between two rooms whose free_mask pinched at a narrow doorway,
    # synthesize a portal from the observed trajectory crossing points.
    existing_portal_pairs = {(p.room_a, p.room_b) for p in portals}
    traj_pair_pts: Dict[Tuple[int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    for tr in transitions:
        ra, rb = min(tr["from_room"], tr["to_room"]), max(tr["from_room"], tr["to_room"])
        if (ra, rb) not in existing_portal_pairs:
            traj_pair_pts[(ra, rb)].append((float(tr["xz"][0]), float(tr["xz"][1])))
    for (ra, rb), pts_t in sorted(traj_pair_pts.items()):
        pa = np.asarray(pts_t, dtype=np.float64)
        span = float(np.linalg.norm(pa.max(axis=0) - pa.min(axis=0))) + vs
        portals.append(
            RoomPortal(
                room_a=ra,
                room_b=rb,
                center_xz=(float(pa[:, 0].mean()), float(pa[:, 1].mean())),
                width_m=span,
                n_cells=len(pts_t),
            )
        )

    return RoomTopologyResult(
        rooms=rooms,
        portals=portals,
        shared_walls=shared_walls,
        trajectory_transitions=transitions,
        selected_core_thresh_m=best_thresh,
    )


# ------------------------------------------------------------------ semantic naming & multi-floor


_ROOM_SEMANTIC_WEIGHTS: Dict[str, Dict[str, float]] = {
    "kitchen": {
        "refrigerator": 3.0, "fridge": 3.0, "oven": 3.0, "stove": 3.0,
        "microwave": 2.5, "dishwasher": 2.5, "kettle": 2.0, "toaster": 2.0,
        "sink": 1.5, "dining table": 1.2, "cup": 0.7, "mug": 0.7, "bottle": 0.5,
    },
    "living_room": {
        "sofa": 3.0, "couch": 3.0, "tv": 2.0, "television": 2.0,
        "coffee table": 2.0, "armchair": 1.5, "potted plant": 0.6, "lamp": 0.5,
    },
    "bedroom": {
        "bed": 3.5, "nightstand": 2.0, "pillow": 1.5, "wardrobe": 1.2, "dresser": 1.2,
    },
    "office": {
        "monitor": 2.5, "computer": 2.5, "laptop": 2.0, "keyboard": 2.0,
        "desk": 2.0, "printer": 2.0, "office chair": 1.5,
    },
    "bathroom": {
        "toilet": 3.5, "bathtub": 3.5, "shower": 3.5, "sink": 1.5, "towel": 1.2, "mirror": 0.8,
    },
}


def infer_room_name(
    labels: Sequence[str],
    kind: str = "room",
    min_score: float = 2.0,
) -> Optional[str]:
    """Infer a semantic room label (e.g. 'kitchen', 'living_room') from confirmed object labels.

    Returns None when evidence is too weak or ambiguous (never hallucinates on generic furniture).
    """
    counts: Dict[str, int] = collections.Counter(
        str(lbl or "").strip().lower() for lbl in (labels or []) if str(lbl or "").strip()
    )
    scores: Dict[str, float] = {}
    for room_type, weights in _ROOM_SEMANTIC_WEIGHTS.items():
        s = 0.0
        for lbl, cnt in counts.items():
            w = weights.get(lbl, 0.0)
            if w > 0.0:
                # Diminishing returns for duplicate instances of the same label
                s += w * (1.0 + 0.35 * min(cnt - 1, 3))
        if s > 0.0:
            scores[room_type] = s

    if scores:
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        if best_score >= float(min_score) and (
            second_score == 0.0 or best_score >= second_score + 0.5 or best_score >= 1.25 * second_score
        ):
            if kind == "corridor" and best_score < float(min_score) + 0.5:
                return "corridor"
            return best_name

    if kind == "corridor":
        return "corridor"
    return None


def detect_floor_levels(
    camera_trajectory: Optional[Sequence[Sequence[float]]],
    floor_y_world: Optional[float] = None,
    min_level_gap_m: float = 1.8,
    min_level_frames: int = 3,
) -> Dict[str, Any]:
    """Cluster camera trajectory elevations (Y) into discrete floor levels and stairway transitions.

    For single-floor trajectories (vertical span < ``min_level_gap_m``), returns a single
    level ``0`` with zero overhead.
    """
    norm = normalize_trajectory_txyz_yaw(camera_trajectory)
    if len(norm) == 0:
        y0 = 0.0 if floor_y_world is None else float(floor_y_world)
        return {
            "n_levels": 1,
            "levels": [{"level": 0, "y_mean": round(y0, 3), "y_min": round(y0, 3), "y_max": round(y0, 3), "frame_indices": []}],
            "stairways": [],
        }

    ys = norm[:, 2]
    y_span = float(np.max(ys) - np.min(ys))
    gap = max(0.8, float(min_level_gap_m))
    if y_span < gap:
        return {
            "n_levels": 1,
            "levels": [
                {
                    "level": 0,
                    "y_mean": round(float(np.median(ys)), 3),
                    "y_min": round(float(np.min(ys)), 3),
                    "y_max": round(float(np.max(ys)), 3),
                    "frame_indices": list(range(len(norm))),
                }
            ],
            "stairways": [],
        }

    # 1D histogram peak clustering on Y with 0.35m bins to find flat floor plateaus (ignoring brief stairs)
    bin_w = 0.35
    y_lo = float(np.min(ys))
    n_bins = max(2, int(math.ceil((float(np.max(ys)) - y_lo) / bin_w)) + 1)
    hist, edges = np.histogram(ys, bins=n_bins, range=(y_lo, y_lo + n_bins * bin_w))
    # Greedy peak picking separated by >= gap
    peak_centers: List[float] = []
    for b_idx in np.argsort(-hist).tolist():
        if int(hist[b_idx]) < int(min_level_frames):
            continue
        yc = float(0.5 * (edges[b_idx] + edges[b_idx + 1]))
        if all(abs(yc - pc) >= gap * 0.85 for pc in peak_centers):
            peak_centers.append(yc)
    if len(peak_centers) < 2:
        return {
            "n_levels": 1,
            "levels": [
                {
                    "level": 0,
                    "y_mean": round(float(np.median(ys)), 3),
                    "y_min": round(float(np.min(ys)), 3),
                    "y_max": round(float(np.max(ys)), 3),
                    "frame_indices": list(range(len(norm))),
                }
            ],
            "stairways": [],
        }

    peak_centers.sort()
    # Refine each plateau center using frames within +/- 0.40 * gap
    half_band = 0.40 * gap
    levels: List[Dict[str, Any]] = []
    frame_level = np.full(len(norm), -1, dtype=np.int32)
    for lvl_idx, pc in enumerate(peak_centers):
        in_band = np.where(np.abs(ys - pc) <= half_band)[0]
        if len(in_band) < int(min_level_frames):
            continue
        real_lvl = len(levels)
        frame_level[in_band] = real_lvl
        y_vals = ys[in_band]
        levels.append(
            {
                "level": real_lvl,
                "y_mean": round(float(np.median(y_vals)), 3),
                "y_min": round(float(np.min(y_vals)), 3),
                "y_max": round(float(np.max(y_vals)), 3),
                "frame_indices": in_band.tolist(),
            }
        )

    if len(levels) < 2:
        return {
            "n_levels": 1,
            "levels": [
                {
                    "level": 0,
                    "y_mean": round(float(np.median(ys)), 3),
                    "y_min": round(float(np.min(ys)), 3),
                    "y_max": round(float(np.max(ys)), 3),
                    "frame_indices": list(range(len(norm))),
                }
            ],
            "stairways": [],
        }

    # Detect vertical stairway transitions between distinct floor levels
    stairways: List[Dict[str, Any]] = []
    last_lvl: Optional[int] = None
    last_idx: Optional[int] = None
    seen_pairs: set = set()
    for i in range(len(norm)):
        cur = int(frame_level[i])
        if cur < 0:
            continue
        if last_lvl is not None and cur != last_lvl and last_idx is not None:
            pair = (min(last_lvl, cur), max(last_lvl, cur))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                p_start = norm[last_idx, [1, 3]]
                p_end = norm[i, [1, 3]]
                p_mid = 0.5 * (p_start + p_end)
                stairways.append(
                    {
                        "from_level": int(last_lvl),
                        "to_level": int(cur),
                        "start_xz": [round(float(p_start[0]), 3), round(float(p_start[1]), 3)],
                        "end_xz": [round(float(p_end[0]), 3), round(float(p_end[1]), 3)],
                        "center_xz": [round(float(p_mid[0]), 3), round(float(p_mid[1]), 3)],
                        "delta_y_m": round(abs(float(levels[cur]["y_mean"]) - float(levels[last_lvl]["y_mean"])), 3),
                    }
                )
        last_lvl = cur
        last_idx = i

    return {
        "n_levels": len(levels),
        "levels": levels,
        "stairways": stairways,
    }
