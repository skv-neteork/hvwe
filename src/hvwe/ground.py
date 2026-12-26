"""
Пол и тело: геометрия, которую глаза отдают ядру (a13, eyes3).
  fit_floor       — RANSAC-плоскость пола по 3D-точкам камеры (x вправо, y вверх, z вперёд) -> нормаль, высота камеры, наклон.
  ray_floor       — луч из пикселя до пола -> точка (x, y, z) в системе камеры: опора объекта (ступни, низ рамки).
  posture         — по ключевым точкам скелета COCO-17: рост по цепочке костей (не зависит от позы) и высота позы над полом.
  known_scale     — робастный масштаб по объектам известного размера (кольцо 3.05 м, мяч 0.24 м, дверь 2.0 м, машина 4.5 м).
Рост человека как эталон НЕ используется: дети, присевшие, прыгающие.
"""
from typing import Optional, Sequence, Tuple

import numpy as np

# известные размеры: (метка, что мерим, метры). "h_above_floor" — высота верха над полом, "diam"/"len"/"height" — размер рамки
KNOWN_SIZE = {"basketball hoop": ("h_above_floor", 3.05), "hoop": ("h_above_floor", 3.05),
              "sports ball": ("diam", 0.24), "basketball": ("diam", 0.24), "ball": ("diam", 0.24),
              "door": ("height", 2.0), "car": ("len", 4.5)}


def fit_floor(pts: np.ndarray, iters: int = 200, thr: float = 0.06, rng=None) -> Optional[dict]:
    """pts (n,3) точки нижней части кадра. Плоскость n·X = d, n смотрит вверх (n_y > 0), камера над полом: h = -d.
    Порог — доля глубины (моно-глубина шумит пропорционально расстоянию). None, если точек мало или пол не найден."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 12:
        return None
    rng = rng or np.random.default_rng(0)
    best, best_n = None, 0
    tol = thr * np.maximum(1.0, pts[:, 2])
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n[1] < 0:
            n = -n
        if n[1] < 0.6:                          # пол, а не стена: нормаль ближе к вертикали (камера не лежит на боку)
            continue
        inl = np.abs(pts @ n - n @ a) < tol
        k = int(inl.sum())
        if k > best_n:
            best, best_n = inl, k
    if best is None or best_n < max(10, 0.3 * len(pts)):
        return None
    q = pts[best]
    cen = q.mean(0)
    _, _, vt = np.linalg.svd(q - cen)
    n = vt[2] if vt[2][1] > 0 else -vt[2]
    d = float(n @ cen)
    return {"n": n, "d": d, "cam_h": -d, "pitch_deg": float(np.degrees(np.arctan2(n[2], n[1]))), "inliers": best_n / len(pts)}


def ray_floor(u: float, v: float, K: Tuple[float, float, float], floor: dict, zmax: float = 80.0) -> Optional[np.ndarray]:
    """Пиксель (u, v), K = (f, cx, cy). Луч r = ((u-cx)/f, (cy-v)/f, 1); точка t·r на плоскости n·X = d. None — выше горизонта."""
    f, cx, cy = K
    r = np.array([(u - cx) / f, (cy - v) / f, 1.0])
    den = float(floor["n"] @ r)
    if abs(den) < 1e-9:
        return None
    t = floor["d"] / den
    if t <= 0.2 or t > zmax:
        return None
    return t * r


def height_above(X: np.ndarray, floor: dict) -> float:
    return float(floor["n"] @ np.asarray(X, dtype=np.float64) - floor["d"])


def fit_floor_6dof(
    pts_cam: np.ndarray,
    R_c2w: np.ndarray,
    t_c2w: np.ndarray,
    max_near_z: float = 6.0,
    near_percentile: float = 40.0,
    height_bounds: Tuple[float, float] = (0.35, 3.00),
) -> Optional[dict]:
    """Gravity-aligned floor plane fit in a 6-DoF world frame (+Y up).

    Transforms camera-frame floor points into world coordinates using (R_c2w, t_c2w),
    estimates robust `floor_y_world` via near-range MAD-filtered median, and returns
    a camera-frame floor dict exact in that world frame:
      n_cam = R_c2w.T @ [0, 1, 0],  cam_h = t_c2w[1] - floor_y_world,  d = -cam_h.
    """
    pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(R_c2w, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_c2w, dtype=np.float64).reshape(3)
    if len(pts) < 12:
        return None
    ok = np.all(np.isfinite(pts), axis=1) & (pts[:, 2] > 0.25)
    pts = pts[ok]
    if len(pts) < 12:
        return None

    near_mask = pts[:, 2] <= float(max_near_z)
    if int(near_mask.sum()) >= 12:
        pts_use = pts[near_mask]
    else:
        pts_use = pts

    z_cut = float(np.percentile(pts_use[:, 2], float(np.clip(near_percentile, 15.0, 100.0))))
    sub = pts_use[pts_use[:, 2] <= z_cut]
    if len(sub) >= 12:
        pts_use = sub

    pts_w = pts_use @ R.T + t[None, :]
    ys = pts_w[:, 1]
    med_y = float(np.median(ys))
    mad = float(np.median(np.abs(ys - med_y)))
    if mad > 1e-4:
        inl = np.abs(ys - med_y) <= max(0.08, 2.5 * 1.4826 * mad)
    else:
        inl = np.ones(len(ys), dtype=bool)
    if int(inl.sum()) < 8:
        return None

    floor_y_world = float(np.median(ys[inl]))
    cam_h = float(t[1]) - floor_y_world
    lo, hi = float(height_bounds[0]), float(height_bounds[1])
    if not (lo <= cam_h <= hi):
        return None

    n_cam = R.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    n_norm = float(np.linalg.norm(n_cam))
    if n_norm < 1e-9:
        return None
    n_cam = n_cam / n_norm
    d_cam = -cam_h
    return {
        "n": n_cam,
        "d": d_cam,
        "cam_h": cam_h,
        "floor_y_world": floor_y_world,
        "pitch_deg": float(np.degrees(np.arctan2(n_cam[2], n_cam[1]))),
        "inliers": float(inl.sum()) / float(len(ys)),
    }


def is_object_on_floor(
    floor_dist: Optional[float],
    depth_dist: float,
    bottom_height_above_floor: Optional[float] = None,
    bottom_on_floor_mask: Optional[bool] = None,
    size_kind: Optional[str] = None,
    max_floor_height_m: float = 0.35,
    min_depth_ratio: float = 0.55,
    max_depth_ratio: float = 1.75,
) -> bool:
    """Universal geometry/prior test for whether a 2D detection rests on the floor plane.

    Replaces hardcoded class-name exclusions with physical geometry:
      1. Priors explicitly measured as height above floor (e.g. 'h_above_floor') are not on floor.
      2. A valid ray-floor intersection must exist and roughly agree with metric depth
         (projecting an elevated countertop/wall object to y=0 inflates depth and parallax).
      3. When bottom height above the fitted floor plane is available, reject elevated bottoms.
    """
    if size_kind == "h_above_floor":
        return False
    if floor_dist is None or not np.isfinite(floor_dist) or floor_dist <= 0.2:
        return False
    if bottom_height_above_floor is not None and np.isfinite(bottom_height_above_floor):
        if float(bottom_height_above_floor) > float(max_floor_height_m):
            return False
    if np.isfinite(depth_dist) and depth_dist > 0.25:
        ratio = float(floor_dist) / float(depth_dist)
        if ratio < float(min_depth_ratio) or ratio > float(max_depth_ratio):
            return False
    if bottom_on_floor_mask is False and bottom_height_above_floor is None:
        return False
    return True


# цепочка костей COCO-17: голова-шея ~ (нос→середина плеч)·1.6, плечо→бедро, бедро→колено→лодыжка
_CHAIN = ((5, 11), (6, 12), (11, 13), (12, 14), (13, 15), (14, 16))


def posture(kp3d: np.ndarray, conf: np.ndarray, floor: dict, min_conf: float = 0.4) -> dict:
    """kp3d (17,3) точки скелета в системе камеры (на глубине опоры), conf (17,).
    stature — сумма длин костей (рост не меняется от позы; голова — оценка по носу), posture_h — макс. высота точек над полом.
    None-поля, если точек мало."""
    ok = np.asarray(conf) >= min_conf
    out = {"stature": None, "posture_h": None}
    hs = [height_above(kp3d[i], floor) for i in range(len(kp3d)) if ok[i]]
    if hs:
        out["posture_h"] = float(max(hs)) + (0.12 if ok[0] else 0.0)      # макушка над носом
    sides = []
    for side in ((5, 11, 13, 15), (6, 12, 14, 16)):
        if all(ok[i] for i in side):
            sides.append(sum(float(np.linalg.norm(kp3d[side[j]] - kp3d[side[j + 1]])) for j in range(3)))
    if sides and ok[0] and ok[5] and ok[6]:
        neck = 0.5 * (kp3d[5] + kp3d[6])
        head = 1.6 * float(np.linalg.norm(kp3d[0] - neck))               # шея+голова до макушки ~ 1.6 × (нос − середина плеч)
        out["stature"] = float(np.median(sides)) + head + 0.06            # + стопа
    return out


def known_scale(samples: Sequence[Tuple[float, float]], min_n: int = 5) -> Optional[Tuple[float, int]]:
    """samples: (измерено, эталон). Масштаб = медиана эталон/измерено (робастно к выбросам). None, если образцов мало."""
    r = np.array([ref / m for m, ref in samples if m > 1e-3], dtype=np.float64)
    if len(r) < min_n:
        return None
    med = float(np.median(r))
    r = r[np.abs(np.log(r / med)) < 0.5]
    return (float(np.median(r)), int(len(r))) if len(r) >= min_n else None
