"""
spatial_hash.py — Быстрый пространственный поиск соседей в O(N log N) / O(N).
Использует scipy.spatial.cKDTree при наличии, иначе чистый NumPy + spatial hash grid
(сохраняя требование ядра HVWE: только numpy + sqlite3).
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np

try:
    from scipy.spatial import cKDTree as _cKDTree
except Exception:
    _cKDTree = None


def query_pairs_radius(coords: np.ndarray, radius: float) -> np.ndarray:
    """Возвращает массив пар индексов (M, 2) с i < j и ||coords[i] - coords[j]|| <= radius."""
    pts = np.asarray(coords, dtype=np.float32)
    n = pts.shape[0]
    if n < 2 or radius <= 0.0:
        return np.empty((0, 2), dtype=np.int32)

    if _cKDTree is not None:
        pairs = _cKDTree(pts).query_pairs(r=float(radius), output_type="ndarray")
        return pairs.astype(np.int32, copy=False) if pairs.size > 0 else np.empty((0, 2), dtype=np.int32)

    # Pure NumPy spatial hash grid (работает для 2D и 3D точек)
    r = float(radius)
    r2 = r * r
    dims = pts.shape[1]
    cells = np.floor(pts / r).astype(np.int32)
    buckets: Dict[tuple, List[int]] = {}
    if dims == 2:
        for i in range(n):
            k = (int(cells[i, 0]), int(cells[i, 1]))
            b = buckets.get(k)
            if b is None:
                buckets[k] = [i]
            else:
                b.append(i)
        half_offsets = ((1, 0), (1, 1), (0, 1), (-1, 1))
    else:
        for i in range(n):
            k = (int(cells[i, 0]), int(cells[i, 1]), int(cells[i, 2]))
            b = buckets.get(k)
            if b is None:
                buckets[k] = [i]
            else:
                b.append(i)
        half_offsets = (
            (1, 0, 0), (0, 1, 0), (0, 0, 1),
            (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
            (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
        )

    out_i: List[int] = []
    out_j: List[int] = []
    for k, idxs in buckets.items():
        m = len(idxs)
        if m > 1:
            for a_pos in range(m):
                ia = idxs[a_pos]
                for b_pos in range(a_pos + 1, m):
                    out_i.append(ia)
                    out_j.append(idxs[b_pos])
        for off in half_offsets:
            nk = (k[0] + off[0], k[1] + off[1]) if dims == 2 else (k[0] + off[0], k[1] + off[1], k[2] + off[2])
            nb = buckets.get(nk)
            if nb is not None:
                for ia in idxs:
                    for ib in nb:
                        if ia < ib:
                            out_i.append(ia)
                            out_j.append(ib)
                        else:
                            out_i.append(ib)
                            out_j.append(ia)

    if not out_i:
        return np.empty((0, 2), dtype=np.int32)
    ia_arr = np.asarray(out_i, dtype=np.int32)
    ib_arr = np.asarray(out_j, dtype=np.int32)
    diff = pts[ia_arr] - pts[ib_arr]
    dist2 = np.sum(diff * diff, axis=1)
    keep = dist2 <= r2
    if not np.any(keep):
        return np.empty((0, 2), dtype=np.int32)
    return np.stack((ia_arr[keep], ib_arr[keep]), axis=1)


def query_ball_2d(pts_2d: np.ndarray, query_idx: np.ndarray, radius: float) -> List[List[int]]:
    """Для каждого индекса из query_idx возвращает список индексов в pts_2d в пределах radius."""
    pts = np.asarray(pts_2d, dtype=np.float32)
    q_idx = np.asarray(query_idx, dtype=np.int32)
    if q_idx.size == 0 or pts.shape[0] == 0 or radius <= 0.0:
        return [[] for _ in range(q_idx.size)]

    if _cKDTree is not None:
        return _cKDTree(pts).query_ball_point(pts[q_idx], r=float(radius))

    r = float(radius)
    cells = np.floor(pts / r).astype(np.int32)
    buckets: Dict[Tuple[int, int], List[int]] = {}
    for i in range(pts.shape[0]):
        k = (int(cells[i, 0]), int(cells[i, 1]))
        b = buckets.get(k)
        if b is None:
            buckets[k] = [i]
        else:
            b.append(i)

    res: List[List[int]] = []
    for qi in q_idx.tolist():
        cx, cz = int(cells[qi, 0]), int(cells[qi, 1])
        found: List[int] = []
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nb = buckets.get((cx + dx, cz + dz))
                if nb is not None:
                    found.extend(nb)
        res.append(found)
    return res
