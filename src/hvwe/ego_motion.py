"""
Собственное движение (зрительная половина «вестибулярного аппарата») + стабилизация сцены.
  EgoMotionEstimator  — робастный консенсус (RANSAC, жёсткое движение на плоскости земли: сдвиг + рыскание) по ВСЕМ трекам
                        с весами = апостериор «статичен»; большинство жёсткого фона = своё движение (эфферентная копия).
  SceneStabilizer     — переводит треки в устойчивую мировую систему координат (вычитает своё движение), ведёт байесовский
                        апостериор подвижности по каждому экземпляру (из остаточной скорости и ошибки прогнозов «стоит»/«едет»),
                        сглаживает Калманом, подтверждённые якоря держит как неподвижные «коробки».
Сюда же можно подмешать акселерометр/гироскоп (accel_hint) — точка расширения, пока не используется.
"""
import dataclasses
import math
import time
from collections import deque
from typing import Dict, Optional

import numpy as np

from .scene_graph import SizeModel, ThreadGraph
from .staticness import SPRT_LOW, SPRT_UP, StaticnessModel, phys_max, speed_llr
from .identity import SignatureBank
from .constraints import ModeIMM, project_state, push_apart
from .contracts import EyeRequest
from .world_map import VectorMap


def _procrustes(src: np.ndarray, dst: np.ndarray, w: np.ndarray, allow_yaw: bool = True):
    """R, t: dst ~ R src + t (2D, взвешенно). Рыскание отбрасывается, если опорные точки близко (плохо обусловлено)."""
    w = w / max(1e-9, w.sum())
    cs, cd = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    S, D = src - cs, dst - cd
    yaw = 0.0
    if allow_yaw and len(src) >= 2 and (w * (S ** 2).sum(1)).sum() >= 0.25:
        a = (w * (S[:, 0] * D[:, 0] + S[:, 1] * D[:, 1])).sum()
        b = (w * (S[:, 0] * D[:, 1] - S[:, 1] * D[:, 0])).sum()
        yaw = math.atan2(b, a)
        if abs(yaw) > 0.2:
            yaw = 0.0
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return R, cd - R @ cs


@dataclasses.dataclass
class EgoEstimate:
    R: np.ndarray
    t: np.ndarray
    inliers: np.ndarray
    weight: float
    res: Optional[np.ndarray] = None    # a8: невязка направления на точку (доля фокусного)
    var: Optional[np.ndarray] = None    # a8: дисперсия (tx, tz, рыскание) из невязок


class EgoMotionEstimator:
    def __init__(self, thr0: float = 0.15, thr_z: float = 0.04, n_iter: int = 60, seed: int = 0, max_shift: float = 3.0):
        self.thr0, self.thr_z, self.n_iter, self.max_shift = thr0, thr_z, n_iter, max_shift
        self.rng = np.random.default_rng(seed)

    def estimate(self, prev: np.ndarray, cur: np.ndarray, zs: np.ndarray, ws: np.ndarray) -> Optional[EgoEstimate]:
        """cur -> prev: R cur + t = prev для неподвижных точек. prev, cur: (n,2); zs: дальности; ws: веса «статичен»."""
        n = len(prev)
        if n < 1:
            return None
        ws = ws / (1.0 + (zs / 5.0) ** 2)                      # далёкие точки с большим шумом глубины весят меньше
        thr = self.thr0 + self.thr_z * zs
        cands = [(np.eye(2), prev[i] - cur[i]) for i in range(n)]
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if len(pairs) > self.n_iter:
            pairs = [pairs[k] for k in self.rng.choice(len(pairs), self.n_iter, replace=False)]
        for i, j in pairs:
            if np.linalg.norm(cur[i] - cur[j]) > 0.8:
                cands.append(_procrustes(cur[[i, j]], prev[[i, j]], np.ones(2)))
        best, best_s = None, -1.0
        for R, t in cands:
            if np.linalg.norm(t) > self.max_shift:
                continue
            inl = np.linalg.norm(cur @ R.T + t - prev, axis=1) < thr
            sc = float((ws * inl).sum()) * (0.5 + 0.5 * int(inl.sum()))      # согласие нескольких точек важнее одной «сильной»
            if sc > best_s:
                best, best_s = (R, t, inl), sc
        if best is None:
            return None
        R, t, inl = best
        for _ in range(2):                                    # уточнение по инлайерам
            if inl.sum() >= 1:
                R, t = _procrustes(cur[inl], prev[inl], ws[inl] + 1e-3)
                inl = np.linalg.norm(cur @ R.T + t - prev, axis=1) < thr
        wsum = float((ws * inl).sum())
        if not (inl.sum() >= 2 or (inl.sum() == 1 and wsum >= 0.35)) or np.linalg.norm(t) > self.max_shift:
            return None
        return EgoEstimate(R, t, inl, wsum)


def _yaw(R):
    return math.atan2(R[1, 0], R[0, 0])


def _rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def bearing_residual(R, t, prev, cur):
    """a11: невязка позы по точкам фона: прошлые точки (x, z) переводятся в текущую систему (prev = R cur + t) и сравниваются
    с НАПРАВЛЕНИЕМ, где их видно сейчас (доля фокусного; моно-глубина текущего кадра не нужна). Медиана."""
    cp = (np.asarray(prev, float) - t) @ R
    cu = np.asarray(cur, float)
    ok = (cp[:, 1] > 0.3) & (cu[:, 1] > 0.3)
    if ok.sum() < 5:
        return float("inf")
    return float(np.median(np.abs(cp[ok, 0] / cp[ok, 1] - cu[ok, 0] / cu[ok, 1])))


def background_ego(prev: np.ndarray, cur: np.ndarray, thr: float = 0.004, n_iter: int = 80, rng=None,
                   sig: Optional[np.ndarray] = None) -> Optional[EgoEstimate]:
    """Своё движение по точкам фона, RANSAC. prev — точки прошлого кадра (x, z) с глубиной (масштаб); cur — в текущем кадре берётся
    только НАПРАВЛЕНИЕ x/z (пиксель точен, моно-глубина шумит). Модель: prev = R cur + t (рыскание th, сдвиг tx, tz по земле);
    линеаризация по th: tx - b*tz - th*(Pz + b*Px) = Px - b*Pz. Невязка — в направлении (доля фокусного), порог thr.
    a8: sig — своя сигма направления у каждой точки (из неопределённости ориентира карты); тогда порог = 3 sig (хи-квадрат,
    1 ст. св.), подгонка взвешенная. prev может быть ориентирами карты в предсказанной системе камеры (кадр -> карта)."""
    n = len(prev)
    if n < 3:
        return None
    rng = rng if rng is not None else np.random.default_rng(0)
    b = cur[:, 0] / np.maximum(cur[:, 1], 1e-3)
    Px, Pz = prev[:, 0], np.maximum(prev[:, 1], 1e-3)
    A = np.stack([np.ones(n), -b, -(Pz + b * Px)], 1)
    y = Px - b * Pz
    lim = np.full(n, thr) if sig is None else 3.0 * np.asarray(sig, float)
    w = np.ones(n) if sig is None else 1.0 / (Pz * lim)       # без sig — как в a7 (невзвешенно)

    def fit(m):
        return np.linalg.lstsq(A[m] * w[m, None], y[m] * w[m], rcond=None)[0]

    def inl(s, k=1.0):
        return np.abs(A @ s - y) / Pz < k * lim
    best, best_n = None, 2
    for _ in range(n_iter):
        s = fit(rng.choice(n, 3, replace=False))
        if abs(s[2]) > 0.3 or np.hypot(s[0], s[1]) > 3.0:
            continue
        m = inl(s)
        if m.sum() > best_n:
            best, best_n = s, int(m.sum())
    if best is None:
        return None
    m = inl(best)
    for k in (1.0, 0.5):                                     # уточнение по инлайерам, затем по более тесному порогу
        if m.sum() >= 3:
            best = fit(m)
            m = inl(best, k) if inl(best, k).sum() >= 3 else m
    m = inl(best)
    res = (A @ best - y) / Pz
    Aw = (A * (3.0 / (Pz * lim))[:, None])[m]               # 1/(Pz sig): нормированная невязка ~ N(0, 1)
    try:
        var = np.diag(np.linalg.inv(Aw.T @ Aw))
    except np.linalg.LinAlgError:
        var = np.full(3, 1e3)
    c, s_ = math.cos(best[2]), math.sin(best[2])
    return EgoEstimate(np.array([[c, -s_], [s_, c]]), np.array([best[0], best[1]]), m, float(m.sum()), res, var)


class _KF:
    """Калман, состояние (x, z, vx, vz); шум ускорения q задаёт «подвижность» трека."""

    def __init__(self, xz, r0=0.3):
        self.x = np.array([xz[0], xz[1], 0.0, 0.0])
        self.P = np.diag([1.0, 1.0, 1.5, 1.5])
        self.P[:2, :2] = r0 if np.ndim(r0) == 2 else r0 * np.eye(2)

    def step(self, dt, z, r, q):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Q = np.zeros((4, 4))
        for a, b in ((0, 2), (1, 3)):
            Q[a, a], Q[a, b], Q[b, a], Q[b, b] = q * dt ** 3 / 3, q * dt ** 2 / 2, q * dt ** 2 / 2, q * dt
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + (r if np.ndim(r) == 2 else r * np.eye(2))   # a11: r может быть 2x2 (вдоль луча шумнее)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P

    def predict(self, dt, q):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Q = np.zeros((4, 4))
        for a, b in ((0, 2), (1, 3)):
            Q[a, a], Q[a, b], Q[b, a], Q[b, b] = q * dt ** 3 / 3, q * dt ** 2 / 2, q * dt ** 2 / 2, q * dt
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def vel(self):
        return self.x[2:].copy()

    @property
    def vel_sigma(self):
        return float(math.sqrt(max(self.P[2, 2], self.P[3, 3])))


class _Track:
    def __init__(self, label, logodds):
        self.label, self.logodds, self.age = label, logodds, 0
        self.free = self.hold = self.evid = None
        self.hist = deque(maxlen=12)
        self.sizes = deque(maxlen=8)         # (t, видимый угловой размер) для рефлекса приближения
        self.t_last = self.t_seen = self.t_born = None
        self.last_pulse = None
        self.miss = 0
        self.speeds = deque(maxlen=600)      # измеренная мировая скорость (медленный фильтр) — для отчёта
        self.cls_conf = 1.0
        self.innov = None
        self.heading = None
        self.imm = None
        self.anom, self.skip = [], False
        self.last_seen_pos = None
        self.gate_hist = deque(maxlen=3)
        self.exit = None                     # a13: как ушёл из вида: border / occluded / unexplained
        self.n_obs = 0


class SceneStabilizer:
    """process(pulses, timestamp) -> пульсы в стабилизированной мировой системе (x, z — плоскость земли), сглаженные.
    Мир живёт на карте: невидимые объекты продолжают жить по прогнозу с растущей неопределённостью (постоянство объектов),
    камера лишь поправляет (при возврате объект узнаётся по прогнозируемому положению, ошибка — сигнал обучения)."""

    def __init__(self, model: Optional[StaticnessModel] = None, tau: float = 0.5, w_vel: float = 0.25, w_fc: float = 0.10,
                 smooth: bool = True, use_ego: bool = True, hold_static: bool = True, graph: Optional[ThreadGraph] = None,
                 size_blend: float = 0.0, fov_half_tan: float = 0.7, ghost_sigma_max: float = 3.0, permanence: bool = True,
                 tau_horizon: float = 1.0):
        self.model = model or StaticnessModel()
        self.ego = EgoMotionEstimator()
        self.ego_bg = EgoMotionEstimator(seed=1)  # фон (точки вне рамок объектов): главный источник своего движения
        self.has_bg = False                      # был ли вообще поток фона (иначе — правило a6)
        self.bg_min = 8                          # a7 (кадр -> кадр, без номеров точек): минимум согласных точек фона
        self.map = VectorMap()                   # a8: векторная карта-трафарет; поза камеры — по карте, если у точек есть номера
        self.map_frames = 0
        self.tau, self.w_vel, self.w_fc, self.smooth, self.use_ego, self.hold_static = tau, w_vel, w_fc, smooth, use_ego, hold_static
        self.graph = graph if graph is not None else ThreadGraph()
        if graph is not None:
            graph.reset_scene()           # новый проход/ролик: номера объектов другие (консолидация по классам остаётся)
        self.size = SizeModel(self.model.props)
        self.size_blend, self.fov_half_tan, self.ghost_sigma_max, self.permanence = size_blend, fov_half_tan, ghost_sigma_max, permanence
        self.tau_horizon = tau_horizon
        self.R, self.T = np.eye(2), np.zeros(2)
        self.ego_gain = 0.6
        self.ego_bias = np.zeros(2)        # м/с; сторож ошибки может поправить дрейф собственного движения
        self.prev_cam: Dict[int, np.ndarray] = {}
        self.tracks: Dict[int, _Track] = {}
        self.info: Dict[int, dict] = {}
        self.alias: Dict[int, int] = {}    # осколок трека / вернувшийся объект -> главный номер
        self.place_memory: list = []       # объекты, неопределённость которых стала слишком большой (память места)
        self.reentry_errors: list = []
        self.world_core: set = set()
        self.last_seen_set: set = set()
        self.cut_streak = 0
        self.t_prev: Optional[float] = None
        self.last_trel = np.zeros(2)
        self.pose_input = None             # a12: (R 2x2, T) внешняя абсолютная поза камеры на этот кадр (иначе — карта)
        self.pose_sources = []             # a11: внешние источники позы (одометрия OpenCV, IMU, ROS odom...): .name, .relative(bg, dt)
        self.pose_stats = {}               # a11: по источнику: кадры, скорость камеры, невязка, вес; и то же у карты
        self.stats = {"frames": 0, "ego_from_tracks": 0, "ego_from_bg": 0, "bg_inliers": 0, "cam_speed_sum": 0.0, "cam_speed_n": 0, "frames_anchor2": 0, "anchor_sum": 0, "fallback": 0,
                      "merged_fragments": 0, "reentries": 0, "ghost_dropped": 0, "hard_resets": 0, "rejected_jumps": 0,
                      "skipped_glitches": 0, "accepted_surprises": 0, "id_splits": 0, "camera_corrections": 0, "constrained": 0, "escalations": 0, "pushed_apart": 0,
                      "unconfirmed_dropped": 0}
        self.confirm_n = 1                          # a13b: новый объект — кандидат, пока не подтвердится N кадрами ядра
        self._sm_cur = 0.3
        # a13: закон ядра — объекты не телепортируются и не исчезают. Физический шлюз, подписи, выходы по типу, уровни детализации.
        self.phys_gate = True
        self.sig = SignatureBank()
        self.sig_w, self.sig_reject, self.sig_accept = 0.5, 3.0, 1.5      # вклад подписи в цену возврата; дальше sig_reject сигм — точно другой объект
        self.exits = {"border": 0, "occluded": 0, "door": 0, "unexplained": 0}
        self.anomaly_mn = (2, 3)                    # принять отклонение, если держится M из N кадров
        self.attention = set()
        self.callosum = None                        # callosum_v2.Callosum: устойчивая аномалия -> асинхронный запрос L2 (LLM); None — заглушка
        self.escalations = []
        self.tier_cfg = {"focus_k": 8, "focus_min": 1.5, "bg_far_m": 8.0, "bg_every": 5}
        self.tier_counts = {"focus": 0, "normal": 0, "background": 0}
        self.tier = {}
        self.info_prev = {}
        self.MODAL = {"sports ball", "ball", "basketball", "мяч"}   # режимы: в руках / полёт / качение                      # объекты с аномалией: глазам — LOOK_FOR/DETAIL
        self.exit_zones = []                        # (x, z, радиус) в мире: двери/проходы от разметки пространства
        self.jump_log = []
        self.lod = {"l2_s": 2.0, "l3_s": 15.0, "imp_agent": 2.0, "imp_moving": 1.5}   # порог уровня: время жизни × важность
        self._next_split = 10 ** 9

    # --- доступ
    def p_static(self, ref: int) -> float:
        tr = self.tracks.get(ref)
        return 0.5 if tr is None else 1.0 / (1.0 + math.exp(-tr.logodds))

    def is_still(self, tr: _Track) -> bool:
        return tr.age >= 3 and tr.logodds >= SPRT_UP

    def observe_forecast_error(self, ref: int, e_model: float, e_still: float, weight: Optional[float] = None):
        """Внешний прогноз (полушарие) vs «стоит» на тот же горизонт: кто точнее, тот и двигает подвижность."""
        tr = self.tracks.get(self.alias.get(ref, ref))
        if tr is not None:
            ev = math.log((e_model + 0.2) / (e_still + 0.2))
            tr.logodds += (self.w_fc if weight is None else weight) * float(np.clip(ev, -1.5, 1.5))

    def _w_base(self, label: str) -> float:
        """Врождённый вес узла для поиска неподвижного мира: статика 1, пассив 0.15 (может быть в руках), самодвижущийся ~0."""
        return {"static": 1.0, "passive": 0.15}.get(self.model.kind(label), 0.05)

    # --- осколки треков и постоянство
    @staticmethod
    def _radius(p) -> float:
        he = p.half_extents
        return 0.3 if he is None else max(0.3, float(he[0]), float(he[2]))

    def _merge_fragments(self, pulses):
        by_raw = {p.external_ref: p for p in pulses}
        for dup, can in list(self.alias.items()):                          # осколок разошёлся с главным — снова отдельный объект
            a, b = by_raw.get(dup), by_raw.get(can)
            if a is not None and b is not None and np.linalg.norm(np.asarray(a.coords)[[0, 2]] - np.asarray(b.coords)[[0, 2]]) > 2 * self._radius(b) + 0.5:
                self.alias.pop(dup)
        if self.tracks:                                                    # новые в этом же тике, тот же класс, внутри размера объекта
            new = [p for p in pulses if p.external_ref not in self.tracks and p.external_ref not in self.alias]
            for i, a in enumerate(new):
                for b in new[i + 1:]:
                    if a.external_ref in self.alias or b.external_ref in self.alias or (a.name or "") != (b.name or ""):
                        continue
                    d = np.linalg.norm(np.asarray(a.coords)[[0, 2]] - np.asarray(b.coords)[[0, 2]])
                    va, vb = a.velocity, b.velocity
                    same_v = va is None or vb is None or np.linalg.norm(np.asarray(va) - np.asarray(vb)) < 0.5 + 0.3 * float(np.linalg.norm(va))
                    if d < max(self._radius(a), self._radius(b)) and same_v:
                        keep, drop = (a, b) if a.external_ref < b.external_ref else (b, a)
                        self.alias[drop.external_ref] = keep.external_ref
                        self.stats["merged_fragments"] += 1
        out = {}
        self._raw = {}
        for p in pulses:
            r = self.alias.get(p.external_ref, p.external_ref)
            self._raw[r] = p.external_ref
            q = p if r == p.external_ref else dataclasses.replace(p, external_ref=r)
            if r not in out or q.confidence > out[r].confidence:
                out[r] = q
        return list(out.values())

    def _blend_depth(self, p):
        """Глубина по размеру: z' = z*(H_класса/H_кадра), смесь с моно-глубиной (вес растёт с уверенностью в размере класса)."""
        if self.size_blend <= 0 or p.half_extents is None:
            return p
        lb = (p.name or "").lower()
        h_est, hc = 2.0 * float(p.half_extents[1]), self.size.height(lb)
        if h_est <= 0.1:
            return p
        if hc is not None:
            r = 1.0 + self.size_blend * self.size.confidence(lb) * (float(np.clip(hc / h_est, 0.7, 1.4)) - 1.0)
            p = dataclasses.replace(p, coords=(np.asarray(p.coords) * r).astype(np.float32), half_extents=(np.asarray(p.half_extents) * r).astype(np.float32))
        self.size.observe(lb, h_est)
        return p

    @staticmethod
    def _app_size(p) -> float:
        he = p.half_extents
        return 0.0 if he is None or p.coords[2] < 0.3 else 2.0 * math.sqrt(max(1e-6, float(he[0]) * float(he[1]))) / float(p.coords[2])

    def _tau(self, tr: _Track) -> float:
        """Время до столкновения из роста видимого размера (без абсолютных чисел). Обратный размер 1/s линеен во времени при
        постоянном сближении: tau = (1/s) / (-d(1/s)/dt) = s / (ds/dt) в текущий момент; inf, если не растёт."""
        if len(tr.sizes) < 4:
            return math.inf
        ts, ss = np.array([x[0] for x in tr.sizes]), np.array([x[1] for x in tr.sizes])
        if ss.min() <= 1e-6:
            return math.inf
        inv = 1.0 / ss
        tc = ts - ts.mean()
        sxx = float((tc ** 2).sum())
        if sxx < 1e-6:
            return math.inf
        slope = float((tc * (inv - inv.mean())).sum() / sxx)
        res = float(np.sqrt(max(0.0, ((inv - inv.mean() - slope * tc) ** 2).sum() / max(1, len(inv) - 2))))
        if slope >= 0 or -slope < 2.0 * max(res, 0.01 * inv.mean()) / math.sqrt(sxx):
            return math.inf
        return float(max(0.0, inv.mean() + slope * tc[-1]) / -slope)

    def _in_view(self, pos_world: np.ndarray) -> bool:
        c = self.R.T @ (pos_world - self.T)
        return 0.3 < c[1] < 60.0 and abs(c[0]) / c[1] < self.fov_half_tan

    def _match_ghost(self, comp, name, taken, t=None, vec=None):
        best, best_c = None, 1e9
        for ref, tr in self.tracks.items():
            if tr.miss < 1 or ref in taken or tr.label != name or tr.free is None:
                continue
            kf = tr.hold if self.is_still(tr) else tr.free
            s2 = max(kf.P[0, 0], kf.P[1, 1]) + 0.3 ** 2
            d = float(np.linalg.norm(comp - kf.pos))
            c = d / math.sqrt(s2)
            ph = self._phys(tr)                                     # a13b: достижимость: vmax·(время невидимости) + k·σ ИЗМЕРЕНИЯ
            if ph is not None and t is not None and tr.t_seen is not None and d > ph[0] * max(0.0, t - tr.t_seen) + 3.0 * self._sm_cur + 0.3:
                continue
            ds = self.sig.distance(self.sig.mean.get(ref), vec) if vec is not None else None
            if ds is not None:
                if ds > self.sig_reject:
                    continue
                c += self.sig_w * ds
            if d < 5.0 and c < 3.0 + (self.sig_w * ds if ds is not None else 0.0) and c < best_c:
                best, best_c = ref, c
        return best

    NONHOLO = {"car", "truck", "bus", "bicycle", "motorcycle", "автомобиль", "машина"}
    V_NEUTRAL = (20.0, 30.0)                      # a13: класс не уверен — физика широкая

    CARRIERS = {"motorcycle", "bicycle", "scooter", "car", "bus", "truck", "skateboard", "horse"}

    def _phys(self, tr):
        ph = phys_max(tr.label) if self.phys_gate else None
        if ph is None:
            return None
        # Связка «носитель + пассажир»: если рядом носитель с близкой скоростью — наследуем его кинематику
        if tr.label not in self.CARRIERS and tr.free is not None:
            p0, v0 = tr.free.pos, tr.free.vel
            for other in self.tracks.values():
                if other is tr or other.label not in self.CARRIERS or other.free is None or other.miss > 2:
                    continue
                if float(np.linalg.norm(other.free.pos - p0)) <= 1.8:
                    vo = other.free.vel
                    if float(np.linalg.norm(vo)) > 1.0 and float(np.linalg.norm(vo - v0)) <= max(2.5, 0.5 * float(np.linalg.norm(vo))):
                        cph = phys_max(other.label)
                        if cph is not None:
                            ph = (max(ph[0], cph[0]), max(ph[1], cph[1]))
                            break
        c = getattr(tr, "cls_conf", 1.0)
        if c >= 0.40:
            return ph
        w = max(0.0, min(1.0, c / 0.40))
        return tuple(w * a + (1.0 - w) * max(a, b) for a, b in zip(ph, self.V_NEUTRAL))

    def blink(self, t):
        """a13: моргание — кадр без данных (выпал, смазан). Мир живёт только прогнозом: поза — по инерции карты, объекты —
        по своим фильтрам; промахи и выходы не считаются (глаза закрыты — никто не ушёл)."""
        t = float(t)
        dt = 0.0 if self.t_prev is None else t - self.t_prev
        self.stats["blinks"] = self.stats.get("blinks", 0) + 1
        if self.map.ids and self.use_ego and 0.0 < dt <= 1.0:
            self.R, self.T = self.map.coast(self.R, self.T, dt)
        out = []
        for ref, tr in self.tracks.items():
            if tr.free is None or tr.last_pulse is None or dt <= 0:
                continue
            d = max(1e-3, t - tr.t_last)
            tr.free.predict(d, 1.5); tr.hold.predict(d, 0.005); tr.evid.predict(d, 0.3)
            tr.t_last = t
            still = self.is_still(tr)
            kf = tr.hold if still else tr.free
            lp = tr.last_pulse
            out.append(dataclasses.replace(lp, coords=np.array([kf.pos[0], lp.coords[1], kf.pos[1]], dtype=np.float32),
                                           velocity=np.array([0.0 if still else kf.vel[0], 0.0, 0.0 if still else kf.vel[1]], dtype=np.float32),
                                           predicted=1 if self._in_view(kf.pos) else 2))
        self.t_prev = t
        return out

    def _gate(self, ref, comp, t, z=0.0) -> bool:
        """a13: физический шлюз. True — наблюдение возможно для этого трека; False — прыжок невозможен (ошибка глаз/трекера)."""
        tr = self.tracks.get(ref)
        ph = self._phys(tr) if tr is not None else None
        if ph is None or tr.free is None or tr.t_seen is None:
            return True
        dt = t - tr.t_seen
        if dt <= 0:
            return True
        sm = self._sm_cur                                                        # шум измерения этого наблюдения
        if tr.miss > 0 or dt > 1.0:      # a13b: тот же номер после пропуска — только если достижимо за время невидимости
            pred = tr.last_seen_pos if tr.last_seen_pos is not None else tr.free.pos
            lim = ph[0] * dt + 3.0 * sm + 0.3
        else:
            pred = tr.free.pos + tr.free.vel * dt
            sg = min(0.5, math.sqrt(max(tr.free.P[0, 0], tr.free.P[1, 1])))
            lim = ph[0] * dt + 0.5 * ph[1] * dt * dt + 3.0 * math.hypot(sg, sm) + 0.3
        e = float(np.linalg.norm(comp - pred - getattr(self, '_common', 0.0)))
        if e <= lim:
            return True
        self.stats["rejected_jumps"] += 1
        if len(self.jump_log) < 200:
            self.jump_log.append({"ref": ref, "label": tr.label, "jump_m": round(e, 2), "limit_m": round(lim, 2), "t": round(t, 2),
                                  "from": [round(float(x), 2) for x in pred], "to": [round(float(x), 2) for x in comp]})
        return False

    def _meas_sigma(self, p, z) -> float:
        """a13b: σ положения наблюдения: у опоры на полу — от глаз (пиксель -> пол), иначе — моно-глубина ~ z."""
        if p.uncertainty is not None and p.uncertainty.mode == "ground":
            return float(p.uncertainty.sigma[0])
        return 0.06 + max(0.05, self.map.k_d if self.map_frames else 0.05) * z

    def _anomaly(self, ref, comp, t, z, vec) -> str:
        """a13: политика обновления. Наблюдение вне физики/подвижности объекта к миру НЕ применяется — поднимает внимание.
        Следующие кадры вернулись к прогнозу -> сбой глаз (пропущен). Отклонение держится M из N кадров и внимание подтвердило
        (подпись та же или её нет) -> принять: перезапуск состояния + свидетельство подвижности экземпляру (и медленно классу).
        Подпись другая -> другой объект (ошибка трекера). -> "ok" | "skip" | "accept" | "split"."""
        tr = self.tracks[ref]
        good = self._gate(ref, comp, t, z)
        tr.gate_hist.append(good)
        if good:
            if tr.anom:
                self.stats["skipped_glitches"] += 1
                tr.anom = []
            self.attention.discard(ref)
            return "ok"
        tr.anom.append((t, comp.copy()))
        self.attention.add(ref)
        ds = self.sig.distance(self.sig.mean.get(ref), vec) if vec is not None else None
        if ds is not None and ds > self.sig_reject:
            self.stats["id_splits"] += 1
            tr.anom = []; self.attention.discard(ref)
            return "split"
        m, _ = self.anomaly_mn
        if sum(1 for g in tr.gate_hist if not g) >= m and len(tr.anom) >= 2:
            (t1, a1), (t2, a2) = tr.anom[-2], tr.anom[-1]
            ph = self._phys(tr)
            if ph is None or np.linalg.norm(a2 - a1) <= ph[0] * max(t2 - t1, 1e-3) + 1.0:   # новое место устойчиво само с собой
                if ds is not None and ds > self.sig_accept:  # a13b: внимание не подтвердило, что это он -> другой объект, не телепорт
                    self.stats["id_splits"] += 1
                    tr.anom = []; tr.gate_hist.clear(); self.attention.discard(ref)
                    return "split"
                self.stats["accepted_surprises"] += 1
                self._escalate(ref, tr, a2)
                tr.t_last = None                       # перезапуск фильтров на новом месте (ветка gap)
                tr.logodds = float(np.clip(tr.logodds - 1.5, -8.0, 8.0))
                self.model.observe_class(tr.label, -1.0)
                tr.anom = []; tr.gate_hist.clear(); self.attention.discard(ref)
                return "accept"
        tr.skip = True
        return "skip"

    def _escalate(self, ref, tr, observed):
        """a13: устойчивая аномалия: внимание -> детально -> вопрос L2 через мозолистое тело (асинхронно; мир живёт рефлексами)."""
        rec = {"ref": ref, "label": tr.label, "expected": [round(float(x), 2) for x in tr.free.pos],
               "observed": [round(float(x), 2) for x in observed]}
        self.escalations.append(rec)
        self.stats["escalations"] += 1
        if self.callosum is not None:
            try:
                self.callosum.surprise_report(str(ref), rec["expected"], rec["observed"])
            except Exception:
                pass

    def _modes_and_contacts(self, out, matched):
        """a13: мяч — IMM-lite (в руках у ближайшего агента / полёт / качение); агенты не проникают друг в друга."""
        agents = {r: self.info[r]["filt"] for r in matched if r in self.info and self.info[r]["kind"] == "agent"}
        for r in matched:
            tr = self.tracks.get(r)
            if tr is None or tr.label not in self.MODAL or r not in self.info or tr.innov is None:
                continue
            tr.imm = tr.imm or ModeIMM()
            pos = self.info[r]["comp"]
            err = {"flight": (float(np.linalg.norm(tr.innov)), 0.5)}
            dt = 0.1
            err["rolling"] = (float(np.linalg.norm(tr.innov + 0.5 * tr.free.vel * dt)), 0.4)
            if agents:
                h, hp = min(agents.items(), key=lambda kv: float(np.linalg.norm(kv[1] - pos)))
                err["held"] = (max(0.0, float(np.linalg.norm(hp - pos)) - 0.4), 0.3)
            pr = tr.imm.update(err)
            self.info[r]["modes"] = pr
            self.info[r]["held_by"] = h if (agents and pr["held"] > 0.6) else None
        if len(agents) >= 2:
            by_ref = {p.external_ref: p for p in out}
            rads = {}
            for r in agents:
                p_r = by_ref.get(r)
                he = getattr(p_r, "half_extents", None) if p_r is not None else None
                if he is not None:
                    rads[r] = float(np.clip(min(float(he[0]), float(he[2])) * 0.65, 0.12, 0.35))
                else:
                    rads[r] = 0.22
            new = push_apart(agents, rads)
            for i, p in enumerate(out):
                q = new.get(p.external_ref)
                if q is not None and p.predicted == 0 and float(np.linalg.norm(q - agents[p.external_ref])) > 1e-6:
                    out[i] = dataclasses.replace(p, coords=np.array([q[0], p.coords[1], q[1]], dtype=np.float32))
                    self.stats["pushed_apart"] += 1

    def _exit_kind(self, ref, pos, cam_pos, sizes) -> str:
        """a13: исчезнуть нельзя — только уйти: за край кадра (border), за кого-то ближе (occluded), иначе unexplained."""
        for zx, zz, zr in self.exit_zones:               # дверь/проход — место, где можно уйти из мира
            if math.hypot(pos[0] - zx, pos[1] - zz) < zr:
                return "door"
        if not self._in_view(pos):
            return "border"
        c = self.R.T @ (pos - self.T)
        if c[1] <= 0.3:
            return "border"
        tr = self.tracks[ref]
        own = tr.sizes[-1][1] if tr.sizes else 0.05
        for r2, xz in cam_pos.items():
            if r2 == ref or xz[1] >= c[1] + 0.2:
                continue
            da = abs(math.atan2(xz[0], xz[1]) - math.atan2(c[0], c[1]))
            if da < 0.5 * (sizes.get(r2, 0.05) + own) + 0.02:
                return "occluded"
        return "unexplained"

    def detail_level(self, ref, t) -> int:
        """a13: уровень детализации по (время жизни × важность): 1 — врождённое класса, 2 — подпись/рост/цвета, 3 — статистика движения."""
        tr = self.tracks.get(ref)
        if tr is None or tr.t_born is None:
            return 1
        imp = 1.0 + (self.lod["imp_agent"] - 1.0) * (self.model.kind(tr.label) == "agent")
        if tr.logodds <= SPRT_LOW:
            imp *= self.lod["imp_moving"]
        dw = (t - tr.t_born) * imp
        return 3 if dw >= self.lod["l3_s"] else (2 if dw >= self.lod["l2_s"] else 1)

    def plan_requests(self, t, queue, geometry_ok: bool = True, max_look: int = 8):
        """a13: что ядру не хватает — в очередь глазам. GEOMETRY: пол/ориентиры, пока карта не уверена или опор мало;
        LOOK_FOR: объект должен быть в кадре у прогноза, но не найден (после заслона) — искать до создания нового;
        DETAIL: объект прожил достаточно (× важность) и его уровень выше, чем уже описан."""
        if not geometry_ok or self.stats["frames"] <= 3:
            queue.push(EyeRequest("GEOMETRY", 3.0, t=t, reason="floor/landmarks unsure"))
        look = []
        for ref in list(self.attention):                # аномалия: проверить объект (найти у прогноза + детально)
            tr = self.tracks.get(ref)
            if tr is None or tr.free is None:
                self.attention.discard(ref); continue
            queue.push(EyeRequest("LOOK_FOR", 50.0, ref=ref, label=tr.label, xz=(float(tr.free.pos[0]), float(tr.free.pos[1])),
                                  radius=2.0, t=t, reason="anomaly"))
            queue.push(EyeRequest("DETAIL", 50.0, ref=ref, label=tr.label, level=2, t=t, reason="anomaly"))
        for ref, tr in self.tracks.items():
            if tr.free is None:
                continue
            if tr.miss >= 1 and tr.exit != "border":
                kf = tr.hold if self.is_still(tr) else tr.free
                if not self._in_view(kf.pos):
                    continue
                sg = math.sqrt(max(kf.P[0, 0], kf.P[1, 1]))
                imp = 2.0 if self.model.kind(tr.label) == "agent" else 1.0
                dwell = min(10.0, (tr.t_seen - tr.t_born) if tr.t_seen is not None else 0.0)
                look.append(EyeRequest("LOOK_FOR", imp * (1.0 + dwell) * (1.0 + sg), ref=ref, label=tr.label,
                                       xz=(float(kf.pos[0]), float(kf.pos[1])), radius=float(min(3.0, 0.5 + 3.0 * sg)), t=t,
                                       reason=tr.exit or "missing"))
            elif tr.miss == 0:
                lv = self.detail_level(ref, t)
                if lv > getattr(tr, "described", 1):
                    queue.push(EyeRequest("DETAIL", float(lv) * (1.0 + min(10.0, t - tr.t_born)), ref=ref, label=tr.label, level=lv, t=t))
                    tr.described = lv
        for r in sorted(look, key=lambda r: -r.priority)[:max_look]:
            queue.push(r)

    def _hard_reset(self):
        self.tracks.clear(); self.alias.clear(); self.prev_cam.clear(); self.graph.reset_scene(); self.world_core = set()
        self.stats["hard_resets"] += 1

    # --- основной шаг
    def _bg_estimate(self, bg, dt):
        """bg = (prev_xz, cur_xz, z): точки фона в системе камеры в прошлом/текущем кадре (как треки). -> (оценка, подтверждён?)."""
        if bg is None or not self.use_ego:
            return None, False
        self.has_bg = True
        bp, bc, bz = (np.asarray(x, dtype=np.float64) for x in bg[:3])
        if not (0.0 < dt <= 1.0) or len(bp) < self.bg_min:
            return None, False
        e = background_ego(bp, bc, rng=self.ego_bg.rng)
        n = 0 if e is None else int(e.inliers.sum())
        return e, n >= max(self.bg_min, 0.3 * len(bp))

    def _rescale(self, k):
        """Мир ×k: карта, поза, треки (положения, скорости, ковариации)."""
        self.map.rescale(k)
        self.T = self.T * k; self.last_trel = self.last_trel * k
        for tr in self.tracks.values():
            for kf in (tr.free, tr.hold, tr.evid):
                if kf is not None:
                    kf.x = kf.x * k; kf.P = kf.P * k * k
            tr.hist = deque(((a, b * k, c * k) for a, b, c in tr.hist), maxlen=tr.hist.maxlen)
            tr.speeds = deque((x * k for x in tr.speeds), maxlen=tr.speeds.maxlen)
            if getattr(tr, 'last_seen_pos', None) is not None:
                tr.last_seen_pos = tr.last_seen_pos * k

    def _fuse_pose_sources(self, bg, Rn, Tn, dt):
        """a11: поза по карте и внешние источники (относительное движение prev = R cur + t) на ОДНИХ И ТЕХ ЖЕ точках фона:
        вес каждого 1/невязка² направлений (bearing_residual). Источник без оценки в этом кадре просто не участвует."""
        xa = self.map.calib_xz(np.asarray(bg[0], float)); xb = self.map.calib_xz(np.asarray(bg[1], float))
        Rm, tm = self.R.T @ Rn, self.R.T @ (Tn - self.T)
        cand = [("карта", Rm, tm)]
        for src in self.pose_sources:
            try:
                v = src.relative(bg, xa, xb, dt)
            except Exception:
                v = None
            if v is not None:                            # t = None — источник только поворота (гироскоп): сдвиг от карты
                cand.append((src.name, v[0], tm if v[1] is None else v[1]))
        res = [bearing_residual(R, t, xa, xb) for _, R, t in cand]
        ok = [k for k, e in enumerate(res) if np.isfinite(e)]
        if len(ok) < 2 or 0 not in ok:
            return Rn, Tn
        w = np.array([1.0 / (res[k] ** 2 + 1e-18) for k in ok]); w /= w.sum()
        for k, wk in zip(ok, w):
            st = self.pose_stats.setdefault(cand[k][0], {"frames": 0, "speed": 0.0, "residual": 0.0, "weight": 0.0})
            st["frames"] += 1; st["speed"] += float(np.linalg.norm(cand[k][2])) / dt; st["residual"] += res[k]; st["weight"] += float(wk)
        y0 = _yaw(Rm)
        yaw = y0 + sum(wk * math.remainder(_yaw(cand[k][1]) - y0, 2 * math.pi) for k, wk in zip(ok, w))
        t = sum(wk * cand[k][2] for k, wk in zip(ok, w))
        return self.R @ _rot2(yaw), self.T + self.R @ t

    def _calib_pulse(self, p):
        z = float(p.coords[2])
        if z <= 0.05:
            return p
        k = float(self.map.zmap(z)) / z
        he = None if p.half_extents is None else (np.asarray(p.half_extents) * k).astype(np.float32)
        return dataclasses.replace(p, coords=(np.asarray(p.coords) * k).astype(np.float32), half_extents=he)

    def _map_step(self, bg, cur, dt, t):
        """a8: кадр -> карта. bg = (prev, cur, z, ids). Якоря-объекты: любой трек, сам подтвердивший неподвижность дольше горизонта
        (без списков классов). -> (R, T, подтверждён?, номера объектов-инлайеров) или None (карта пуста / мало точек)."""
        if bg is None or len(bg) < 4 or not self.use_ego or not (0.0 < dt <= 1.0):
            return None
        self.has_bg = True
        hz = max(3, int(round(self.tau_horizon / dt)))
        refs = [r for r in cur if r in self.tracks and self.tracks[r].hold is not None and self.is_still(self.tracks[r])
                and self.tracks[r].age >= hz and self.tracks[r].t_last is not None and t - self.tracks[r].t_last <= 1.0]
        extra = None
        if refs:
            extra = (np.array([self.tracks[r].hold.pos for r in refs]),
                     np.array([self.tracks[r].hold.P[:2, :2] + (0.06 + 0.05 * cur[r][1]) ** 2 * np.eye(2) for r in refs]),
                     np.array([cur[r][0] for r in refs]))
        res = self.map.register(self.R, self.T, dt, np.asarray(bg[3]), np.asarray(bg[1], dtype=np.float64), extra, t)
        if res is None:
            return None
        Rn, Tn, ok, m_ids, m_obj, _ = res
        self.stats["bg_inliers"] += float(m_ids.sum())
        return Rn, Tn, ok, {r for r, f in zip(refs, m_obj) if f}

    def process(self, pulses, timestamp: float, fallback_shift: Optional[np.ndarray] = None, bg=None):
        t0 = time.perf_counter()
        out = self._process(pulses, timestamp, fallback_shift, bg)
        ms = 1000.0 * (time.perf_counter() - t0)
        self.stats["core_ms_sum"] = self.stats.get("core_ms_sum", 0.0) + ms
        self.stats["core_ms_max"] = max(self.stats.get("core_ms_max", 0.0), ms)
        return out

    def _tiers(self, refs, t):
        """a13: многоскоростной уровень детализации, O(N) и дёшево. Важность = движется + близко + аномалия + агент/мяч + время жизни.
        focus — top-K важных (режимы IMM, контакты, прогноз дальше); background — уверенно статичные и далёкие: шаг раз в N кадров."""
        sc, tier = {}, {}
        for r in refs:
            tr = self.tracks.get(r)
            if tr is None or tr.free is None:
                tier[r] = "normal"; continue
            c = self.R.T @ (tr.free.pos - self.T)
            moving = tr.logodds <= SPRT_LOW
            sc[r] = (2.0 * moving + 1.5 * (r in self.attention) + 1.0 * (tr.label in self.MODAL)
                     + 1.0 * (self.model.kind(tr.label) == "agent") + 2.0 / (1.0 + max(0.0, float(c[1])) / 5.0)
                     + 0.1 * min(10.0, t - (tr.t_born or t)))
            tier[r] = "background" if (tr.logodds >= SPRT_UP and not moving and c[1] > self.tier_cfg["bg_far_m"] and r not in self.attention) else "normal"
        top = sorted(sc, key=lambda r: -sc[r])[:self.tier_cfg["focus_k"]]
        for r in top:
            if sc[r] >= self.tier_cfg["focus_min"]:
                tier[r] = "focus"
        return tier

    def _process(self, pulses, timestamp: float, fallback_shift: Optional[np.ndarray] = None, bg=None):
        t = float(timestamp)
        dt = 0.0 if self.t_prev is None else t - self.t_prev
        pulses = [self._blend_depth(p) for p in self._merge_fragments(pulses)]
        if self.map.cal_on or self.map.s != 1.0:     # a9/a11: глубина объектов — в единицах карты (калибровка или масштаб земли)
            pulses = [self._calib_pulse(p) for p in pulses]
        cur = {}
        for p in pulses:
            cur[p.external_ref] = (np.array([p.coords[0], p.coords[2]], dtype=np.float64), float(p.coords[2]), p)
        self.stats["frames"] += 1
        # узлы графа: вес жёсткого ядра -> допуск в опоры (на каждый экземпляр, не на класс)
        wb = {r: self._w_base((v[2].name or "").lower()) for r, v in cur.items()}
        core, mem = self.graph.rigid_core(cur.keys(), wb)
        static_core = any(wb[r] >= 1.0 for r in core)
        self.world_core = set(core)
        # врождённое: самодвижущийся (agent) никогда не опора и не задаёт своё движение
        agent = {r: self.model.kind((v[2].name or "").lower()) == "agent" for r, v in cur.items()}
        if self.map_frames:                           # a8: есть карта — опора по своей согласованности, не по классу
            agent = {r: False for r in cur}
        elig = {r: 0.0 if agent[r] else (1.0 if (r in core and static_core) or wb[r] >= 1.0 else 0.05) for r in cur}
        est = None
        # a12: внешняя абсолютная поза (GT, VIO, ROS odom — PoseWithCovarianceStamped) заменяет регистрацию по карте
        mp = (self.pose_input[0], self.pose_input[1], True, set()) if self.pose_input is not None else self._map_step(bg, cur, dt, t)
        if mp is None and self.map.ids and self.use_ego and 0.0 < dt <= 1.0:   # a9: карта есть, фона нет — мир едет сам
            Rc, Tc = self.map.coast(self.R, self.T, dt)
            mp = (Rc, Tc, False, set())
        bg_est, bg_ok = (None, mp[2]) if mp is not None else self._bg_estimate(bg, dt)
        inl_refs = set()
        if mp is not None:                            # a8: поза — по карте (абсолютно, без накопления дрейфа)
            Rn, Tn, _, inl_refs = mp
            if self.pose_sources and bg is not None and 0.0 < dt <= 1.0:
                Rn, Tn = self._fuse_pose_sources(bg, Rn, Tn, dt)
            if dt > 0:
                self.stats["cam_speed_sum"] += float(np.linalg.norm(Tn - self.T)) / dt; self.stats["cam_speed_n"] += 1
            self.last_trel = self.R.T @ (Tn - self.T)
            self.stats["ego_from_bg"] += int(bg_ok)
            self.R, self.T = Rn, Tn
        else:
            corr = [r for r in cur if r in self.prev_cam and r in self.tracks and 0.0 < dt <= 1.0 and elig[r] > 0]
            if self.use_ego and len(corr) >= 1:
                prev = np.array([self.prev_cam[r] for r in corr])
                cu = np.array([cur[r][0] for r in corr])
                zs = np.array([cur[r][1] for r in corr])
                ws = np.array([max(0.02, self.p_static(r) ** 2) * elig[r] * (1.0 if (not core or r in core) else 0.15) for r in corr])
                est = self.ego.estimate(prev, cu, zs, ws)
            inl_refs = set()
            if est is not None:
                inl_refs = {r for r, f in zip(corr, est.inliers) if f}
            if bg_ok:                                   # фон — главный; опоры-объекты — вторичны (вес ~ число согласных), если согласны с фоном
                nb = float(bg_est.inliers.sum())
                self.stats["ego_from_bg"] += 1; self.stats["bg_inliers"] += nb
                yaw = math.atan2(bg_est.R[1, 0], bg_est.R[0, 0])
                trel = bg_est.t
                if est is not None:
                    zt = float(np.median([cur[r][1] for r in corr]))
                    if np.linalg.norm(est.t - bg_est.t) < self.ego.thr0 + self.ego.thr_z * zt:
                        wt = 3.0 * float(est.inliers.sum())
                        yaw = (nb * yaw + wt * math.atan2(est.R[1, 0], est.R[0, 0])) / (nb + wt)
                        trel = (nb * bg_est.t + wt * est.t) / (nb + wt)
                    else:
                        inl_refs = set()
                c, s = math.cos(yaw), math.sin(yaw)
                est = EgoEstimate(np.array([[c, -s], [s, c]]), trel, bg_est.inliers, nb)
            if est is not None:
                Rrel, trel = est.R, est.t
                if dt > 0 and self.stats["ego_from_tracks"] + self.stats["ego_from_bg"] > 3:   # ход камеры плавный: сливаем с инерцией
                    trel = self.ego_gain * trel + (1.0 - self.ego_gain) * self.last_trel
                self.stats["ego_from_tracks"] += int(not bg_ok)
                self.last_trel = trel
            else:
                Rrel = np.eye(2)
                if dt > 0 and self.use_ego:
                    self.stats["fallback"] += 1                          # прежняя компенсация (пан) + инерция прошлого шага
                    trel = 0.8 * self.last_trel
                    if fallback_shift is not None:
                        trel = trel + np.array([-float(fallback_shift[0]), 0.0])
                    self.last_trel = trel
                else:
                    trel = np.zeros(2)
            if dt > 0:
                self.stats["cam_speed_sum"] += float(np.linalg.norm(trel)) / dt; self.stats["cam_speed_n"] += 1
            self.T = self.R @ trel + self.T - self.ego_bias * dt
            self.R = self.R @ Rrel
        if bg is not None and len(bg) >= 4 and self.use_ego:   # a8: карта учится по принятой позе
            self.map.update(self.R, self.T, np.asarray(bg[3]), np.asarray(bg[1], dtype=np.float64), t, trust=bool(mp is not None and bg_ok) or not self.map.ids)
            self.map_frames += 1
            if len(bg) >= 9 and bg[8] is not None:              # a12: плотная сетка глубины нижней половины кадра
                k = self.map.ground_scale(np.asarray(bg[8], dtype=np.float64))
            elif len(bg) >= 5 and bg[4] is not None:            # a10: высота камеры над землёй держит масштаб мира (по точкам фона)
                k = self.map.ground_scale(np.asarray(bg[1], dtype=np.float64), np.asarray(bg[4], dtype=np.float64))
            else:
                k = 1.0
            if k != 1.0:
                self._rescale(k)
        # --- жёсткая склейка смены сцены: почти все видимые в прошлый раз должны быть в поле зрения, но их нет
        if self.tracks and self.last_seen_set and dt > 0:
            gone = [r for r in self.last_seen_set if r not in cur and r in self.tracks and self.tracks[r].free is not None]
            inview = [r for r in gone if self._in_view((self.tracks[r].hold if self.is_still(self.tracks[r]) else self.tracks[r].free).pos)]
            newr = [r for r in cur if r not in self.tracks]
            if len(self.last_seen_set) >= 2 and len(inview) >= 0.75 * len(self.last_seen_set) and newr:
                self.cut_streak += 1
            else:
                self.cut_streak = 0
            if self.cut_streak >= 3:
                self._hard_reset(); self.cut_streak = 0
        # a13: общий сдвиг всех видимых = ошибка позы камеры (глаза), а не прыжок объектов — вычитаем до физического шлюза
        res = []
        for r_, (xz_, _, _) in cur.items():
            tr_ = self.tracks.get(r_)
            if (tr_ is not None and tr_.free is not None and tr_.t_seen is not None and tr_.miss == 0 and 0 < t - tr_.t_seen <= 1.0
                    and (tr_.logodds >= SPRT_UP or self.model.kind(tr_.label) != "agent")):     # по неподвижным/пассивным, не по идущим
                res.append(self.R @ xz_ + self.T - (tr_.free.pos + tr_.free.vel * (t - tr_.t_seen)))
        self._common = np.median(np.array(res), 0) if len(res) >= 3 else np.zeros(2)
        if len(res) >= 3 and float(np.linalg.norm(self._common)) > 0.5:     # почти все сдвинулись разом — ошибка камеры/кадра
            self.stats["camera_corrections"] += 1
        self.tier = self._tiers(list(cur), t)
        for v in self.tier.values():
            self.tier_counts[v] += 1
        n_anchor = 0
        out, self.info = [], {}
        matched = set()
        cam_pos, sizes, labels, zmap = {}, {}, {}, {}
        for ref0, (xz, z, p) in cur.items():
            ref = ref0
            comp = self.R @ xz + self.T
            name = (p.name or "").lower()
            tr_b = self.tracks.get(ref)
            if (self.tier.get(ref0) == "background" and tr_b is not None and tr_b.last_pulse is not None and tr_b.miss == 0
                    and self.stats["frames"] % self.tier_cfg["bg_every"] and ref in self.info_prev):
                tr_b.t_last = tr_b.t_seen = t                                # фон: стоит, шаг фильтра — раз в N кадров
                matched.add(ref); out.append(tr_b.last_pulse); self.info[ref] = self.info_prev[ref]
                cam_pos[ref], sizes[ref], labels[ref], zmap[ref] = xz, self._app_size(p), name, z
                continue
            if ref in self.tracks:                                         # a13: правило аномалии
                self._sm_cur = self._meas_sigma(p, z)
                act = self._anomaly(ref, comp, t, z, p.essence_vector)
                if act == "skip":                                          # не применяем к миру, внимание поднято
                    continue
                if act == "split":                                         # внимание: подпись другая — это другой объект
                    self.alias[getattr(self, "_raw", {}).get(ref0, ref0)] = ref = self._next_split; self._next_split += 1
                    p = dataclasses.replace(p, external_ref=ref)
            self._sm_cur = self._meas_sigma(p, z)
            if ref not in self.tracks and self.permanence:                 # вернулся ли объект, ушедший из кадра?
                g = self._match_ghost(comp, name, matched | set(cur), t, p.essence_vector)
                if g is not None:
                    gtr = self.tracks[g]
                    kf = gtr.hold if self.is_still(gtr) else gtr.free
                    e = float(np.linalg.norm(comp - kf.pos))
                    sg = math.sqrt(max(kf.P[0, 0], kf.P[1, 1]))
                    self.alias[ref], ref = g, g
                    p = dataclasses.replace(p, external_ref=g)
                    gtr.logodds -= 0.1 * float(np.clip(math.log((e + 0.2) / (sg + 0.2)), -1.5, 1.5))   # ошибка возврата — сигнал обучения
                    self.reentry_errors.append({"ref": g, "label": name, "err_m": round(e, 3), "pred_sigma_m": round(sg, 3), "t": round(t, 2)})
                    self.stats["reentries"] += 1
            matched.add(ref)
            tr = self.tracks.get(ref)
            if tr is None:
                # a13: свойства класса — ставка с поправкой на уверенность детектора в классе (40% «стул» — почти нейтрально)
                cc = float(np.clip(p.confidence if p.confidence is not None else 1.0, 0.0, 1.0))
                tr = self.tracks[ref] = _Track(name, cc * self.model.logodds(name))
                tr.t_born, tr.cls_conf = t, cc
            gap = tr.t_last is None or (t - tr.t_last) > 1.0
            # a11: шум положения объекта — вдоль луча доля ИЗМЕРЕННОЙ ошибки моно-глубины (карта), поперёк — направление
            sl = 0.06 + 0.05 * z
            sa = 0.06 + max(0.05, self.map.k_d if self.map_frames else 0.05) * z
            if p.uncertainty is not None and p.uncertainty.mode == "ground":     # a13b: опора на полу — свой шум (пиксель -> пол)
                sl = sa = float(p.uncertainty.sigma[0])
            dw = self.R @ (xz / max(float(np.linalg.norm(xz)), 1e-6))
            r = sl ** 2 * np.eye(2) + (sa ** 2 - sl ** 2) * np.outer(dw, dw)
            if gap:
                tr.free, tr.hold, tr.evid, tr.age = _KF(comp, r), _KF(comp, r), _KF(comp, r), 0
            else:
                d = max(1e-3, t - tr.t_last)
                v_prev = tr.free.vel.copy()
                tr.innov = comp - (tr.free.pos + tr.free.vel * d)          # ошибка прогноза до шага (для режимов)
                tr.free.step(d, comp, r, 1.5)
                # a13: свойства — ограничения внутри модели: уверенно статичный — v=0; иначе |v|<=vmax, |Δv|<=amax·dt; машина — неголономна
                lb_kind = self.model.kind(tr.label)
                tr.heading = 0.8 * tr.heading + 0.2 * tr.free.vel if tr.heading is not None else tr.free.vel.copy()
                if project_state(tr.free, d, self._phys(tr), v_prev, static=(lb_kind == "static" and tr.logodds >= SPRT_UP),
                                 nonholonomic=tr.label in self.NONHOLO, heading=tr.heading):
                    self.stats["constrained"] += 1
                tr.hold.step(d, comp, r, 0.005)
                tr.evid.step(d, comp, r, 0.3)       # медленный фильтр: точная скорость для свидетельства подвижности
                tr.age += 1
                if tr.age >= 3:
                    v, sv = tr.evid.vel, tr.evid.vel_sigma
                    lr = float(np.clip(speed_llr(v[0], v[1], sv), -3.0, 3.0))
                    tr.logodds += self.w_vel * lr
                    old = next((h for h in tr.hist if abs((t - h[0]) - self.tau) < 0.06), None)
                    if old is not None:
                        e_still, e_cv = np.linalg.norm(comp - old[1]), np.linalg.norm(comp - (old[1] + old[2] * self.tau))
                        tr.logodds += self.w_fc * float(np.clip(math.log((e_cv + 0.2) / (e_still + 0.2)), -1.5, 1.5))
                    tr.logodds = float(np.clip(tr.logodds, -8.0, 8.0))
                    # свидетельство о КЛАССЕ — только мировое: не от тех, кто сам задаёт систему отсчёта (инлайеры оценки
                    # собственного движения), если независимых инлайеров меньше трёх; стояние относительно камеры класс не учит
                    # a7: если есть поток фона — класс учится только в кадрах, где своё движение подтверждено фоном
                    # (тогда «стоит относительно камеры» = едет вместе с камерой = свидетельство движения, а не статики)
                    world_ok = bg_ok if self.has_bg else (ref not in inl_refs or len(inl_refs) >= 3)
                    if tr.age >= 5 and world_ok:
                        self.model.observe_class(tr.label, lr)
                    tr.speeds.append(float(np.linalg.norm(tr.evid.vel)))
            tr.t_last = tr.t_seen = t
            tr.miss = 0
            tr.exit = None
            tr.last_seen_pos = comp.copy()
            tr.n_obs += 1
            if p.essence_vector is not None and len(p.essence_vector):
                self.sig.observe(ref, p.essence_vector)
            tr.hist.append((t, tr.free.pos, tr.free.vel))
            tr.sizes.append((t, self._app_size(p)))
            still = self.is_still(tr) and self.hold_static
            anchor = still and elig.get(ref0, 1.0) >= 0.5
            n_anchor += int(anchor)
            if not self.smooth:
                pos, vel = comp, np.zeros(2)
            elif still:                                  # уверенно статичный: ровно нулевая скорость, без сглаживания скорости
                pos, vel = tr.hold.pos, np.zeros(2)
            else:
                pos, vel = tr.free.pos, tr.free.vel
                vel = vel / (1.0 + math.exp(tr.logodds))     # a11: прогноз = среднее по гипотезам: P(движется)·v + P(стоит)·0
                cap = self.model.speed_cap(tr.label)
                sp = float(np.linalg.norm(vel))
                if cap is not None and sp > cap:
                    vel = vel * cap / sp
            kind = "static" if anchor else (self.model.kind(tr.label) if self.model.kind(tr.label) != "static" else "passive")
            tau_c = self._tau(tr)
            self.info[ref] = {"cls": name, "cam": xz.copy(), "comp": comp, "filt": pos, "anchor": anchor, "kind": kind, "still": still,
                              "p_static": 1.0 / (1.0 + math.exp(-tr.logodds)), "ego_inlier": ref in inl_refs,
                              "elig": elig.get(ref0, 1.0), "in_core": ref0 in core, "tau": tau_c, "looming_alarm": tau_c < self.tau_horizon}
            cam_pos[ref], sizes[ref], labels[ref], zmap[ref] = xz, self._app_size(p), name, z
            po = dataclasses.replace(
                p, coords=np.array([pos[0], p.coords[1], pos[1]], dtype=np.float32),
                velocity=np.array([vel[0], 0.0, vel[1]], dtype=np.float32), is_agent=(kind == "agent"))
            tr.last_pulse = po
            out.append(po)
        # --- невидимые объекты живут на карте: прогноз с растущей ковариацией; сильно неопределённые уходят в память места
        if self.permanence and dt > 0:
            for ref in [r for r in self.tracks if r not in matched]:
                tr = self.tracks[ref]
                if tr.free is None or tr.last_pulse is None:
                    continue
                if tr.n_obs < self.confirm_n and not tr.skip:   # a13b: кандидат не подтвердился — не объект мира, без призрака
                    self.tracks.pop(ref); self.graph.forget(ref); self.sig.forget(ref); self.stats["unconfirmed_dropped"] += 1
                    continue
                d = max(1e-3, t - tr.t_last)
                tr.free.predict(d, 1.5); tr.hold.predict(d, 0.005); tr.evid.predict(d, 0.3)
                tr.t_last = t
                if tr.skip:                                    # a13: наблюдение отложено как аномалия — объект на прогнозе, не ушёл
                    tr.skip = False
                    kf = tr.hold if self.is_still(tr) else tr.free
                    lp = tr.last_pulse
                    out.append(dataclasses.replace(lp, coords=np.array([kf.pos[0], lp.coords[1], kf.pos[1]], dtype=np.float32),
                                                   velocity=np.array([kf.vel[0], 0.0, kf.vel[1]], dtype=np.float32), predicted=1))
                    continue
                tr.miss += 1
                still = self.is_still(tr)
                kf = tr.hold if still else tr.free
                if tr.miss == 1:                               # a13: в момент ухода — как ушёл
                    tr.exit = self._exit_kind(ref, kf.pos, cam_pos, sizes)
                    self.exits[tr.exit] += 1
                sg = math.sqrt(max(kf.P[0, 0], kf.P[1, 1]))
                if sg > self.ghost_sigma_max or tr.miss > 6000:
                    self.place_memory.append({"label": tr.label, "pos": [round(float(x), 2) for x in kf.pos], "t": round(t, 1), "static": still})
                    self.tracks.pop(ref); self.graph.forget(ref); self.sig.forget(ref); self.stats["ghost_dropped"] += 1
                    continue
                vis = self._in_view(kf.pos)
                if vis and tr.miss > 3:
                    continue                                   # должен быть виден, но не найден: держим внутри, наружу не шлём
                lp = tr.last_pulse
                out.append(dataclasses.replace(
                    lp, coords=np.array([kf.pos[0], lp.coords[1], kf.pos[1]], dtype=np.float32),
                    velocity=np.array([0.0 if still else kf.vel[0], 0.0, 0.0 if still else kf.vel[1]], dtype=np.float32),
                    predicted=1 if vis else 2, confidence=float(lp.confidence) * math.exp(-sg / 2.0)))
        self._modes_and_contacts(out, {r for r in matched if self.tier.get(r) == "focus"})
        self.info_prev = dict(self.info)
        self.graph.update(t, cam_pos, labels, zmap, sizes)
        self.stats["anchor_sum"] += n_anchor
        self.stats["frames_anchor2"] += int(n_anchor >= 2)
        self.prev_cam = {ref: v[0] for ref, v in cur.items()}
        self.last_seen_set = set(cur)
        self.t_prev = t
        return out

    def finish(self):
        """Конец прохода: устойчивые нити усиливают связь классов (сохраняется в БД)."""
        self.graph.consolidate()

    def summary(self) -> dict:
        s, f = self.stats, max(1, self.stats["frames"])
        kinds = {}
        for tr in self.tracks.values():
            k = "static" if tr.logodds >= SPRT_UP else ("moving" if tr.logodds <= SPRT_LOW else "undecided")
            kinds[k] = kinds.get(k, 0) + 1
        sp = [{"ref": r, "label": tr.label, "t_born": round(tr.t_born, 1), "speed": round(float(np.median(tr.speeds)), 2), "n": len(tr.speeds)}
              for r, tr in self.tracks.items() if len(tr.speeds) >= 10]
        return {"frames": s["frames"], "share_ego_from_tracks": s["ego_from_tracks"] / f, "share_ego_from_bg": s["ego_from_bg"] / f,
                "mean_bg_inliers": s["bg_inliers"] / max(1, s["ego_from_bg"]), "cam_speed": s["cam_speed_sum"] / max(1, s["cam_speed_n"]),
                "track_speeds": sp, "share_fallback": s["fallback"] / f,
                "share_frames_with_2plus_anchors": s["frames_anchor2"] / f, "mean_anchors_per_frame": s["anchor_sum"] / f,
                "tracks_by_final_state": kinds, "merged_fragments": s["merged_fragments"], "reentries": s["reentries"],
                "ghost_dropped": s["ghost_dropped"], "hard_resets": s["hard_resets"], "rejected_jumps": s["rejected_jumps"],
                "skipped_glitches": s["skipped_glitches"], "accepted_surprises": s["accepted_surprises"], "id_splits": s["id_splits"],
                "camera_corrections": s["camera_corrections"], "blinks": s.get("blinks", 0),
                "constrained_updates": s["constrained"], "core_ms_mean": round(s.get("core_ms_sum", 0.0) / f, 2),
                "core_ms_max": round(s.get("core_ms_max", 0.0), 1), "tier_object_frames": dict(self.tier_counts), "escalations": s["escalations"], "pushed_apart": s["pushed_apart"],
                "unconfirmed_dropped": s["unconfirmed_dropped"],
                "exits": dict(self.exits), "world_core_size": len(self.world_core),
                "pose_sources": {k: {"frames": v["frames"], "cam_speed": v["speed"] / v["frames"], "residual": v["residual"] / v["frames"],
                                     "weight": v["weight"] / v["frames"]} for k, v in self.pose_stats.items() if v["frames"]},
                **(self.map.summary() if self.map_frames else {})}


def sync_to_brain(brain, stab: SceneStabilizer, source_type_id: int = 4, cut_confirm_ticks: int = 3):
    """Якоря -> foresight.static_iids (неподвижные «коробки», не учатся, стоят ровно на месте); живой/неживой -> inst.is_agent и
    SocialProfile. Склейка сцены подтверждается только если старые объекты не вернулись за cut_confirm_ticks кадров."""
    brain.scene_cut_confirm_ticks = max(getattr(brain, "scene_cut_confirm_ticks", 0), cut_confirm_ticks)
    ids = set()
    for ref, inf in stab.info.items():
        iid = brain.core.ext_refs.get((source_type_id, ref))
        inst = brain.core.instances.get(iid) if iid is not None else None
        if inst is None:
            continue
        if inf["anchor"]:
            ids.add(iid)
        if inf.get("still"):
            inst.velocity[:] = 0.0                                   # уверенно статичный: ровно нулевая скорость
            if inf["anchor"]:
                inst.coords[0], inst.coords[2] = float(inf["filt"][0]), float(inf["filt"][1])
        inst.is_agent = inf["kind"] == "agent"
        cap = stab.model.props.get(inf["cls"], {}).get("typical_speed_mps")
        if inst.is_agent and cap:
            try:
                brain.ctrl.social.profile(iid).max_speed = max(0.2, float(cap))
            except Exception:
                pass
    brain.ctrl.foresight.static_iids = ids
    return ids


class BlueprintExperience:
    """Свойства чертежа (Blueprint.static_prob / typical_speed) вычисляются и поправляются ОПЫТОМ, без LLM
    (по образцу EMA mass_default в space.py). LLM/врождённое — лишь априор, который опыт перекрывает.
      static_prob: событие «экземпляр решён SPRT как статичен/движется» двигает оценку чертежа (EMA 0.8/0.2);
      typical_speed: медиана скоростей (> 0.3 м/с; сглаженных, без своего движения) нестатичных экземпляров, EMA 0.8/0.2."""

    def __init__(self, brain, stab: SceneStabilizer, source_type_id: int = 4, every: int = 10, min_samples: int = 20):
        self.brain, self.stab, self.src, self.every, self.min_samples = brain, stab, source_type_id, every, min_samples
        self.decided: Dict[int, int] = {}          # iid -> +1 статичен / -1 движется (уже учтён)
        self.speeds: Dict[int, deque] = {}         # bp_id -> скорости
        self.events = 0
        self._n = 0
        self.speed_learned = set()          # a12: чертежи, чья скорость уже из опыта (иначе — априори карточки коры)
        self.label_of_bp: Dict[int, str] = {}
        self.cur_state: Dict[int, list] = {}

    def update(self):
        core = self.brain.core
        for ref, inf in self.stab.info.items():
            iid = core.ext_refs.get((self.src, ref))
            inst = core.instances.get(iid) if iid is not None else None
            tr = self.stab.tracks.get(ref)
            if inst is None or tr is None or tr.age < 5:
                continue
            bp = core.blueprints.get(inst.blueprint_id)
            if bp is None:
                continue
            self.label_of_bp[bp.id] = inf["cls"]
            if bp.static_prob < 0:                                   # без LLM: начальное значение из класса (врождённое/опыт)
                bp.static_prob = float(self.stab.model.ensure(inf["cls"]).posterior_mean)
            if bp.typical_speed < 0:
                sp = self.stab.model.props.get(inf["cls"], {}).get("typical_speed_mps")
                bp.typical_speed = float(sp) if sp is not None else -1.0
            state = 1 if tr.logodds >= SPRT_UP else (-1 if tr.logodds <= SPRT_LOW else 0)
            if state:
                self.decided[iid] = state
                self.cur_state.setdefault(bp.id, []).append(state)
                if state > 0 and bp.typical_speed < 0:
                    bp.typical_speed = 0.0                          # решён «статичен» и скорости не наблюдалось
            if state < 0:
                self.speeds.setdefault(bp.id, deque(maxlen=300)).append(float(np.linalg.norm(tr.evid.vel)))
        self._n += 1
        if self._n % self.every == 0:
            for bid, st in self.cur_state.items():                      # EMA 0.8/0.2 к доле статичных среди решённых экземпляров
                bp = core.blueprints.get(bid)
                if bp is not None:
                    bp.static_prob = round(0.8 * bp.static_prob + 0.2 * (sum(1 for x in st if x > 0) / len(st)), 4)
                    self.events += 1
            self.cur_state = {}
            for bid, dq in self.speeds.items():
                bp = core.blueprints.get(bid)
                if bp is None or len(dq) < self.min_samples:
                    continue
                mv = np.array([x for x in dq if x > 0.3])             # медиана скоростей, когда объект реально едет
                if len(mv) < self.min_samples // 2:
                    continue
                est = float(np.median(mv))
                bp.typical_speed = round(est if bp.typical_speed <= 0 else 0.8 * bp.typical_speed + 0.2 * est, 3)
                self.speed_learned.add(bid)
                dq.clear()
                lb = self.label_of_bp.get(bid)
                if lb is not None and bp.typical_speed >= 0:         # скорость класса -> модель (ограничение прогноза)
                    self.stab.model.props.setdefault(lb, {})["typical_speed_mps"] = bp.typical_speed
