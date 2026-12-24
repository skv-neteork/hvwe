"""
Камера, стоящая на месте (трансляция, наблюдение, штатив): центр неподвижен, меняются только поворот (pan/tilt/roll) и зум (a13b).
  rot_zoom_from_homography — межкадровая гомография H = K2·R·K1^-1 -> поворот R (кадр1 -> кадр2), фокус f2, невязка ортогональности.
  vanishing_points / up_from_horizon — линии пола (разметка, доски, плитка, бордюры) -> точки схода -> горизонт -> «верх» мира и фокус.
  rc2w_from_up — поворот камера->мир по направлению «вверх» в координатах камеры (OpenCV: x вправо, y вниз, z вперёд).
  floor_point / to_pixel — пиксель <-> точка пола (мир: x, y вверх, z), высота камеры h — единственный масштаб сцены.
  height_from_depth — высота камеры по моно-глубине точек пола (робастная медиана ближней половины).
Всё универсально: ничего про баскетбол; движется ли камера, решает невязка модели «только поворот».
"""
import math
from typing import Optional, Sequence, Tuple

import numpy as np


def _center(cx, cy):
    return np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])


def rot_zoom_from_homography(H, f1: float, cx: float, cy: float) -> Tuple[np.ndarray, float, float]:
    """H переводит пиксели кадра 1 в кадр 2. -> (R: направления кадра 1 -> кадра 2, f2, невязка: 0 — чистый поворот)."""
    T = _center(cx, cy)
    M = np.linalg.inv(T) @ np.asarray(H, dtype=np.float64) @ T @ np.diag([f1, f1, 1.0])
    f2 = (np.linalg.norm(M[0]) + np.linalg.norm(M[1])) / (2.0 * max(np.linalg.norm(M[2]), 1e-12))
    A = np.diag([1.0 / f2, 1.0 / f2, 1.0]) @ M
    if np.linalg.det(A) < 0:
        A = -A
    U, S, Vt = np.linalg.svd(A)
    R = U @ Vt
    return R, float(f2), float((S.max() - S.min()) / max(S.mean(), 1e-12))


def homography_from_rot_zoom(R, f1, f2, cx, cy):
    T = _center(cx, cy)
    return T @ np.diag([f2, f2, 1.0]) @ R @ np.diag([1.0 / f1, 1.0 / f1, 1.0]) @ np.linalg.inv(T)


def rc2w_from_up(up_cv) -> np.ndarray:
    """Строки — оси мира в координатах камеры: x_w (вправо), y_w (вверх), z_w (вперёд по полу). Мир = Rc2w @ направление камеры."""
    y = np.asarray(up_cv, dtype=np.float64)
    y = y / np.linalg.norm(y)
    z = np.array([0.0, 0.0, 1.0]) - y * y[2]
    z = z / max(np.linalg.norm(z), 1e-12)
    x = np.cross(z, y)
    return np.stack([x, y, z])


def pitch_roll(rc2w) -> Tuple[float, float]:
    """Наклон вниз и крен, градусы (по «верху» мира в координатах камеры)."""
    up = rc2w[1]
    return float(np.degrees(math.atan2(-up[2], -up[1]))), float(np.degrees(math.atan2(up[0], -up[1])))


def floor_point(u, v, f, cx, cy, rc2w, h) -> Optional[Tuple[np.ndarray, float]]:
    """Пиксель -> точка пола мира (x, 0, z) при камере в (0, h, 0); None — луч выше горизонта. Второе — дальность, м."""
    d = rc2w @ np.array([(u - cx) / f, (v - cy) / f, 1.0])
    if d[1] > -1e-6:
        return None
    t = h / -d[1]
    P = np.array([0.0, h, 0.0]) + t * d
    return P, float(t * np.linalg.norm(d))


def to_pixel(P, f, cx, cy, rc2w, h) -> Optional[Tuple[float, float]]:
    c = rc2w.T @ (np.asarray(P, dtype=np.float64) - np.array([0.0, h, 0.0]))
    if c[2] <= 1e-6:
        return None
    return float(cx + f * c[0] / c[2]), float(cy + f * c[1] / c[2])


def vertical_plane_point(u, v, f, cx, cy, rc2w, h, P_foot) -> Optional[np.ndarray]:
    """Точка тела: пересечение луча пикселя с вертикальной плоскостью через опору, обращённой к камере."""
    C = np.array([0.0, h, 0.0])
    n = np.array([P_foot[0], 0.0, P_foot[2]])
    if np.linalg.norm(n) < 1e-6:
        return None
    n = n / np.linalg.norm(n)
    d = rc2w @ np.array([(u - cx) / f, (v - cy) / f, 1.0])
    den = float(d @ n)
    if abs(den) < 1e-9:
        return None
    t = float((np.asarray(P_foot) - C) @ n) / den
    return C + t * d if t > 0 else None


def height_from_depth(
    us,
    vs,
    z,
    f,
    cx,
    cy,
    rc2w,
    max_near_z: float = 12.0,
    near_percentile: float = 30.0,
    bounds: Optional[Tuple[float, float]] = None,
) -> Optional[float]:
    """Высота камеры над полом по глубине точек пола: h_i = -(Rc2w·z·луч)_y.

    Использует ближние точки пола (нижний перцентиль глубины и z <= max_near_z, если их достаточно)
    и MAD-отсечение выбросов, чтобы дальняя моно-глубина и смещение угла не раздували высоту камеры.
    """
    us, vs, z = map(lambda a: np.asarray(a, dtype=np.float64), (us, vs, z))
    ok = np.isfinite(us) & np.isfinite(vs) & np.isfinite(z) & (z > 0.25)
    us, vs, z = us[ok], vs[ok], z[ok]
    if len(z) < 20:
        return None
    near_cap = z <= float(max_near_z)
    if int(near_cap.sum()) >= 20:
        us, vs, z = us[near_cap], vs[near_cap], z[near_cap]
    r = np.stack([(us - cx) / f, (vs - cy) / f, np.ones_like(us, dtype=np.float64)], 1) * z[:, None]
    hy = -(r @ rc2w.T)[:, 1]
    z_cut = float(np.percentile(z, float(np.clip(near_percentile, 10.0, 50.0))))
    hv = hy[(z <= z_cut) & (hy > 0.2)]
    if len(hv) < 10:
        hv = hy[(z <= np.median(z)) & (hy > 0.2)]
    if len(hv) < 10:
        return None
    med = float(np.median(hv))
    mad = float(np.median(np.abs(hv - med)))
    if mad > 1e-4:
        inliers = hv[np.abs(hv - med) <= 2.5 * 1.4826 * mad]
        if len(inliers) >= 6:
            med = float(np.median(inliers))
    if bounds is not None:
        lo, hi = float(bounds[0]), float(bounds[1])
        med = float(np.clip(med, lo, hi))
    return med


def _seg_lines(segs):
    p1 = np.c_[segs[:, 0:2], np.ones(len(segs))]
    p2 = np.c_[segs[:, 2:4], np.ones(len(segs))]
    return np.cross(p1, p2)


def vanishing_points(segs, n_vp: int = 2, iters: int = 500, ang_deg: float = 1.5, rng=None):
    """Отрезки (n, 4) -> до n_vp точек схода (однородные, w≈0 — на бесконечности) с весом = суммарная длина согласных отрезков."""
    segs = np.asarray(segs, dtype=np.float64)
    rng = rng or np.random.default_rng(0)
    out, left = [], np.ones(len(segs), bool)
    L = np.linalg.norm(segs[:, 2:4] - segs[:, 0:2], axis=1)
    mid = 0.5 * (segs[:, 0:2] + segs[:, 2:4])
    dirs = (segs[:, 2:4] - segs[:, 0:2]) / np.maximum(L[:, None], 1e-9)
    lines = _seg_lines(segs)
    cos_t = math.cos(math.radians(ang_deg))
    for _ in range(n_vp):
        idx = np.nonzero(left)[0]
        if len(idx) < 4:
            break
        best, best_s, best_in = None, 0.0, None
        for _ in range(iters):
            i, j = rng.choice(idx, 2, replace=False)
            vp = np.cross(lines[i], lines[j])
            if np.linalg.norm(vp) < 1e-12:
                continue
            vp = vp / np.linalg.norm(vp)
            if abs(vp[2]) > 1e-9:
                to = vp[:2] / vp[2] - mid
            else:
                to = np.repeat(vp[None, :2], len(mid), 0)
            to = to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
            inl = left & (np.abs((to * dirs).sum(1)) >= cos_t)
            s = float(L[inl].sum())
            if s > best_s:
                best, best_s, best_in = vp, s, inl
        if best is None or best_in.sum() < 4:
            break
        out.append((best, best_s, int(best_in.sum())))
        left &= ~best_in
    return out


def up_from_vps(vps, f_guess, cx, cy, W) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Две точки схода линий пола -> горизонт -> «верх» мира (нормаль пола в камере, OpenCV); фокус — если обе конечны и ортогональны."""
    if len(vps) < 2:
        return None, None
    v1, v2 = vps[0][0], vps[1][0]
    f = None
    if abs(v1[2]) > 1e-9 and abs(v2[2]) > 1e-9:
        a, b = v1[:2] / v1[2] - [cx, cy], v2[:2] / v2[2] - [cx, cy]
        f2 = -float(a @ b)
        if f2 > 0 and 0.3 * W < math.sqrt(f2) < 6.0 * W:
            f = math.sqrt(f2)
    T = _center(cx, cy)
    l = T.T @ np.cross(v1, v2)                        # горизонт в центрированных координатах
    fu = f or f_guess
    up = np.array([fu * l[0], fu * l[1], l[2]])
    if np.linalg.norm(up) < 1e-12:
        return None, f
    up = up / np.linalg.norm(up)
    if up[1] > 0:
        up = -up
    if -up[1] < 0.3:                                  # камера не может смотреть почти отвесно в бок — горизонт неверный
        return None, f
    return up, f


def up_from_pitch_roll(pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    th, ro = math.radians(pitch_deg), math.radians(roll_deg)
    up = np.array([0.0, -math.cos(th), -math.sin(th)])
    c, s_ = math.cos(ro), math.sin(ro)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ up


def people_score(feet, heads, f, cx, cy, rc2w, lean=None) -> float:
    """(1) тренд log(высоты макушки над полом) от log(дальности): рост у всех разный, но не зависит от дальности — при верных
    наклоне и фокусе ~0; (2) если макушка по скелету (не по рамке) — люди вертикальны: макушка должна быть над опорой
    (сходимость вертикалей). Масштаб (h) не влияет — берём h = 1. Меньше — лучше."""
    ys, ds, lr = [], [], []
    for i, ((uf, vf), (uh, vh)) in enumerate(zip(feet, heads)):
        q = floor_point(uf, vf, f, cx, cy, rc2w, 1.0)
        if q is None:
            return 1e9
        X = vertical_plane_point(uh, vh, f, cx, cy, rc2w, 1.0, q[0])
        if X is None or X[1] <= 1e-3:
            return 1e9
        ys.append(math.log(X[1])); ds.append(math.log(q[1]))
        if lean is not None and lean[i]:
            top = to_pixel([q[0][0], X[1], q[0][2]], f, cx, cy, rc2w, 1.0)
            if top is not None:
                lr.append(abs(top[0] - uh) / max(1.0, abs(vh - vf)))
    ys, ds = np.array(ys), np.array(ds)
    dc = ds - ds.mean()
    sxx = float((dc ** 2).sum())
    if sxx < 1e-9:
        return 1e9
    sc = abs(float((dc * (ys - ys.mean())).sum() / sxx))
    return sc + (float(np.median(lr)) if len(lr) >= 10 else 0.0)


def calibrate_from_people(feet, heads, cx, cy, W, H, f_fixed=None, f0=None, roll_deg=0.0, lean=None, allow_free_f=True):
    """Самокалибровка по людям (без заданного роста): наклон (и фокус, если есть скелеты по всей ширине кадра) — минимум оценки.
    feet/heads — пиксели опоры и макушки; lean — флаги «макушка по скелету». -> (наклон°, f, оценка) или None."""
    feet, heads = np.asarray(feet, dtype=np.float64), np.asarray(heads, dtype=np.float64)
    if len(feet) < 15 or np.ptp(feet[:, 1]) < 0.15 * H:
        return None
    nk = int(np.sum(lean)) if lean is not None else 0
    free_f = allow_free_f and f_fixed is None and nk >= 40 and np.ptp(feet[np.asarray(lean, bool), 0]) > 0.4 * W
    f0 = f_fixed or f0 or W / (2 * math.tan(math.radians(35)))
    def search(fs):
        best = None
        for f in fs:
            for p in np.arange(0.0, 80.0, 1.0):
                sc = people_score(feet, heads, f, cx, cy, rc2w_from_up(up_from_pitch_roll(p, roll_deg)), lean)
                if best is None or sc < best[2]:
                    best = (float(p), float(f), sc)
        return best
    fixed = search([f0])
    if not free_f:
        return fixed
    free = search(list(W * np.exp(np.linspace(math.log(0.4), math.log(3.0), 15))))
    return free if free[2] < 0.5 * fixed[2] else fixed          # фокус меняем, только если вертикали явно это требуют


def classify_camera_motion(
    samples: Sequence[Tuple[float, float]],
    min_inlier_ratio: float = 0.75,
    max_rot_residual: float = 0.035,
    min_samples: int = 3,
) -> dict:
    """Distinguish a stationary pan/tilt/zoom camera from a translating (moving) camera.

    `samples` is a sequence of `(homography_inlier_ratio, rot_zoom_orthogonality_residual)`.
    A stationary camera must satisfy BOTH high homography inlier consensus AND low
    pure-rotation residual; parallax from camera translation violates at least one.
    """
    valid = [
        (float(inl), float(res))
        for inl, res in (samples or ())
        if math.isfinite(float(inl)) and math.isfinite(float(res))
    ]
    if len(valid) < int(min_samples):
        return {
            "fixed": False,
            "median_inlier_ratio": float(np.median([a for a, _ in valid])) if valid else 0.0,
            "median_residual": float(np.median([b for _, b in valid])) if valid else 1.0,
            "n_samples": len(valid),
        }
    med_inl = float(np.median([a for a, _ in valid]))
    med_res = float(np.median([b for _, b in valid]))
    is_fixed = bool(med_inl >= float(min_inlier_ratio) and med_res <= float(max_rot_residual))
    return {
        "fixed": is_fixed,
        "median_inlier_ratio": round(med_inl, 4),
        "median_residual": round(med_res, 4),
        "n_samples": len(valid),
    }


def resolve_fixed_camera_mode(
    cam_motion_fixed: bool,
    camera_env: str = "auto",
    pose_mode: Optional[str] = None,
) -> bool:
    """Resolve whether the 2D-homography stationary-camera (CamRot) branch should run.

    When external 6-DoF poses are supplied (`pose_mode == "pose_6dof"`), the runner
    must NOT activate the 2D-homography fixed-camera branch (even if the camera
    starts stationary for the first second): `UnifiedEyes` already transforms
    camera-frame detections using the exact 6-DoF `(R_c2w, t_c2w)`, whereas
    `FIXED=True` pre-rotates detections with `CamRot` and skips 6-DoF floor updates.
    """
    env = str(camera_env or "auto").strip().lower()
    if env in ("fixed", "moving"):
        return env == "fixed"
    if str(pose_mode or "").strip().lower() == "pose_6dof":
        return False
    return bool(cam_motion_fixed)
