"""
a8: векторная 3D-карта мира как трафарет (frame-to-map registration).
Карта — только векторы: точки-ориентиры (x, z на плоскости земли + ковариация 2x2 + уверенность «стоит»), объекты —
примитивы трекера (положение, размер, курс, скорость) подмешиваются как ориентиры, когда сами подтвердили неподвижность.
Земля — плоскость y=0 (поза камеры: x, z, рыскание). Никаких сеток/вокселей/картинок.

Шаг кадра: мир сам предсказывает позу камеры (модель движения) -> ориентиры карты переводятся в предсказанную систему камеры
-> RANSAC-поправка позы по направлениям на ориентиры (background_ego, порог на точку из её неопределённости, хи-квадрат)
-> согласные с трафаретом набирают «стоит» и уточняются (слияние лучей = триангуляция), несогласные — движущиеся.
Пороги — из статистики: шум направления и доля шума глубины оцениваются по согласным точкам, «подтверждён» — доля согласных
относительно ожидаемой (скользящее среднее), размер карты — кратен числу точек в кадре.
"""
import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CHI2_1, CHI2_2 = 9.0, 11.8          # 3 сигмы для 1 и 2 степеней свободы (статистика, не подгонка)
LO_MAX, LO_USE = 6.0, 0.0           # логарифм шансов «стоит»: предел; с какого ориентир участвует в позе


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class VectorMap:
    def __init__(self, s_b: float = 0.004, k_d: float = 0.05, q_acc: float = 4.0, q_yaw: float = 1.0, rng=None):
        self.W = np.zeros((0, 2)); self.C = np.zeros((0, 2, 2)); self.lo = np.zeros(0); self.n = np.zeros(0, int)
        self.last = np.zeros(0); self.row = {}; self.ids = []
        # a9: триангуляция по лучам с разных поз (на ориентир: сумма (I - d dᵀ)/σ² и та же сумма × центр камеры) -> «глубина набрана»
        self.Ai = np.zeros((0, 2, 2)); self.bi = np.zeros((0, 2)); self.tri = np.zeros(0, bool)
        # a9: калибровка моно-глубины по триангулированным ориентирам: 1/z = θ·(1/z_m, 1, z_m) (тождество — θ = (1, 0, 0);
        # Depth-Anything-подобная карта «линейно по диспарантности» — тоже в этом семействе). Нормальные уравнения с забыванием.
        self.theta = np.array([1.0, 0.0, 0.0]); self.Mc = np.zeros((3, 3)); self.vc = np.zeros(3); self.cal_n = 0; self.cal_t = 0.0; self.cal_on = False
        self.s_b, self.k_d = s_b, k_d       # шум направления (доля фокусного) и доля шума моно-глубины — уточняются по данным
        self.share = None                   # ожидаемая доля согласных (скользящее среднее)
        self.per_frame = None               # среднее число точек в кадре -> предел размера карты
        self.q_acc, self.q_yaw = q_acc, q_yaw
        self.rng = rng if rng is not None else np.random.default_rng(2)
        self.v = np.zeros(3); self.P = np.full(3, 1.0)   # скорость позы (x, z, рыскание) и дисперсия позы (альфа-бета/Калман)
        self._T = np.zeros(2); self.P_lost = np.zeros(3)
        self.H0, self.H_hist, self.H_now = None, [], None     # a10: высота камеры над землёй (одна пропорция масштаба мира)
        self.up = None                                        # a11: «вверх» в системе камеры от IMU (гравитация), если есть
        self.s = 1.0                                          # a11: масштаб мира, когда калибровка выключена (держит земля)
        self.H_fixed = False                                  # высота задана снаружи (--cam_height) — не переизмеряется
        self.H_var = None                                     # a11: разброс поштучных оценок высоты (доля, квадрат)
        self.H_tries = 0
        self.H_why = {}                                       # a11: почему высота не измерена в кадре (счётчики причин)
        self.cal_pq = []                                      # a11: прогнозная (до подгонки) проверка калибровки: выигрыш по кадрам
        self.stats = {"frames": 0, "confirmed": 0, "inliers": 0, "obj_inliers": 0}

    # --- a9: калибровка глубины (тот же масштаб, что у карты)
    def calib_z(self, z):
        """Моно-глубина -> единицы карты: 1/z_map = θ0/z + θ1 + θ2·z (регрессия триангулированной на моно, a9–a11).
        a12: проверена «классическая» обратная форма (моно как функция точной) против разбавления регрессии: на стерео KITTI
        обе ≈ тождество, на синтетике сжатия моно хуже ближняя зона, при шуме моно ~40% обе остаются выключены (ворота) —
        оставлена прежняя; вопрос «кто искажён — моно или триангуляция» решает проверка по лидару (eval_kitti.py)."""
        z = np.maximum(np.asarray(z, float), 1e-3)
        inv = self.theta[0] / z + self.theta[1] + self.theta[2] * z
        return 1.0 / np.maximum(inv, 1e-3 / np.maximum(z, 1.0))          # неположительная обратная глубина -> «очень далеко»

    def zmap(self, z):
        """a11: моно-глубина -> единицы карты: калибровка, если включена, иначе общий масштаб мира s (земля держит его)."""
        return self.calib_z(z) if self.cal_on else self.s * np.maximum(np.asarray(z, float), 1e-3)

    def calib_xz(self, xz):
        xz = np.asarray(xz, float)
        if not len(xz) or (not self.cal_on and self.s == 1.0):
            return xz
        return xz * (self.zmap(xz[:, 1]) / np.maximum(xz[:, 1], 1e-3))[:, None]

    def _fit_calib(self, z_raw, z_tri, s_rel=None):
        """Моно-глубина -> триангулированная (масштаб карты). Робастно: выбросы > 3 MAD (по этому кадру) не идут.
        a11: вес точки — точность её триангуляции (s_rel — доля σ вдоль луча); включение — только по ПРОГНОЗНОЙ проверке:
        кривая, подогнанная по прошлым кадрам, должна уменьшать невязку с триангуляцией на НОВОМ кадре (до подгонки по нему).
        По умолчанию — тождество (метрическая глубина остаётся как есть)."""
        ok = (z_tri > 0.3) & (z_raw > 0.05)
        rel = np.log(self.zmap(z_raw) / np.maximum(z_tri, 1e-3))
        med = np.median(rel[ok]) if ok.any() else 0.0
        ok &= np.abs(rel - med) < 3.0 * 1.4826 * np.median(np.abs(rel[ok] - med)) + 0.02 if ok.any() else ok
        if ok.sum() < 10:
            return
        zr, y = z_raw[ok], 1.0 / z_tri[ok]
        sr = np.full(len(zr), 0.1) if s_rel is None else np.maximum(np.asarray(s_rel, float)[ok], 1e-3)
        # прогнозная проверка (кривая прошлых кадров на этом кадре; вес — точность триангуляции): выигрыш против тождества
        wq = 1.0 / sr ** 2
        d = np.abs(np.log(self.s * zr * y)) - np.abs(np.log(self.calib_z(zr) * y))
        dm = float((wq * d).sum() / wq.sum())
        dsd = float(np.sqrt((wq * (d - dm) ** 2).sum() / wq.sum()) / math.sqrt(len(d)))
        tstat = dm / (dsd + 1e-9)
        F = np.stack([1.0 / zr, np.ones_like(zr), zr], 1)
        w = 1.0 / (y * sr) ** 2                                            # ошибка в долях глубины × точность триангуляции
        self.Mc = 0.97 * self.Mc + (F * w[:, None]).T @ F
        self.vc = 0.97 * self.vc + (F * w[:, None]).T @ y
        L = 1e-4 * np.diag(np.diag(self.Mc))                               # слабая тяга к тождеству (масштабно-инвариантная)
        self.theta = np.linalg.solve(self.Mc + L, self.vc + L @ np.array([1.0 / self.s, 0.0, 0.0]))
        self.cal_n += 1
        # калибровка включается, только если она ЗНАЧИМО лучше тождества на новых данных (t-статистика > 2)
        self.cal_t = 0.9 * self.cal_t + 0.1 * tstat
        self.cal_pq.append(dm)
        # включение — значимо (t > 2) И ощутимо (выигрыш > 10% измеренной ошибки моно), иначе тождество
        gain = float(np.mean(self.cal_pq[-20:]))
        on = self.cal_t > 2.0 and gain > 0.1 * self.k_d
        if on != self.cal_on and self.H0 is not None and not self.H_fixed:
            self.H0, self.H_hist, self.H_now = None, [], None          # единицы глубины сменились -> высоту камеры заново
        self.cal_on = on

    # --- a10: масштаб мира от земли
    def ground_height(self, cur_raw, y_raw=None):
        """a11: высота камеры над землёй по этому кадру (ед. карты) -> (высота | None, причина | None).
        Земля — плоскость по 3D-точкам фона (RANSAC): почти горизонтальная (нормаль в пределах 30° от вертикали — наклон камеры
        учитывает сама плоскость), нижняя огибающая (под ней точек почти нет). Допуск — измеренная доля ошибки глубины × высота.
        (a10 брал перцентиль высот при нулевом наклоне камеры: на реальном видео наклон и шум глубины разносили полосу земли.)"""
        if y_raw is None:                                   # a12: готовые 3D-точки (x, y, z) — плотная сетка карты глубины
            P = np.asarray(cur_raw, float).reshape(-1, 3)
        else:
            xz = np.asarray(cur_raw, float); y = np.asarray(y_raw, float)
            if len(y) != len(xz):
                return None, "нет высот у точек"
            P = np.stack([xz[:, 0], y, xz[:, 1]], 1)
        if len(P) < 8:
            return None, "меньше 8 точек с глубиной вне рамок объектов"
        P = P * (self.zmap(P[:, 2]) / np.maximum(P[:, 2], 1e-3))[:, None]
        low_near = P[(P[:, 1] < 0) & (P[:, 2] <= 12.0)]
        low = low_near if len(low_near) >= 12 else P[P[:, 1] < 0]
        if len(low) < 8:
            return None, "меньше 8 точек ниже оси камеры"
        tolk = float(np.clip(self.k_d, 0.1, 0.4))
        rng = np.random.default_rng(len(self.H_hist) + 7)
        best, best_s = None, -1.0
        for _ in range(60):
            p = low[rng.choice(len(low), 3, replace=False)]
            if self.up is not None:                     # гравитация известна (IMU): нормаль земли задана, ищется только высота
                n = np.asarray(self.up, float)
            else:
                n = np.cross(p[1] - p[0], p[2] - p[0]); nn = np.linalg.norm(n)
                if nn < 1e-9:
                    continue
                n = n / nn * (1.0 if n[1] >= 0 else -1.0)
                if n[1] < 0.866:
                    continue
            H = -float(n @ p[0])
            if H <= 0:
                continue
            r = P @ n + H                                   # знаковое расстояние до плоскости (над землёй +)
            inl = np.abs(r) < tolk * H
            s = inl.sum() - (r < -3.0 * tolk * H).sum()
            if s > best_s:
                best, best_s = (n, inl), s
        if best is None or best[1].sum() < max(6, 0.1 * len(low)):
            return None, "нет плоскости земли среди точек фона"
        n, inl = best
        return float(np.median(-(P[inl] @ n))), None

    def ground_scale(self, cur_raw, y_raw=None):
        """Высота камеры задаётся один раз (медиана первых 20 кадров, в единицах метрической глубины) и дальше держится:
        -> множитель масштаба мира k (плавно, ~10% расхождения за кадр), 1.0 если нечего мерить."""
        self.H_tries += 1
        hf, why = self.ground_height(cur_raw, y_raw)
        if hf is None:
            self.H_why[why] = self.H_why.get(why, 0) + 1
            return 1.0
        if self.H0 is None:
            self.H_hist.append(hf)
            if len(self.H_hist) >= 20:
                self.H0 = float(np.median(self.H_hist))
            return 1.0
        self.H_now = hf if self.H_now is None else 0.9 * self.H_now + 0.1 * hf
        e = math.log(hf / self.H_now)
        self.H_var = e * e if self.H_var is None else 0.95 * self.H_var + 0.05 * e * e
        # a11: поправка — только если расхождение значимо (больше 2 стандартных ошибок среднего по ~20 кадрам), и медленно
        g = math.log(self.H0 / self.H_now)
        if abs(g) < 2.0 * math.sqrt(self.H_var / 20.0):
            return 1.0
        return float(np.clip(math.exp(0.05 * g), 0.99, 1.01))   # ~20 кадров на сведение, не больше 1% за кадр

    def rescale(self, k):
        """Весь мир ×k (векторы и неопределённости); калибровка глубины — в новый масштаб."""
        self.W *= k; self.C *= k * k; self.bi *= k; self._T = self._T * k
        self.theta = self.theta / k
        self.s *= k                               # a11: общий масштаб мира (единицы карты на единицу моно-глубины)
        self.Mc *= k * k; self.vc *= k            # a11: накопленные уравнения калибровки — тоже в новый масштаб (иначе спор с землёй)
        self.v[:2] *= k
        if self.H_now is not None:
            self.H_now *= k

    # --- модель движения: мир идёт впереди камеры
    def predict(self, R, T, dt):
        yaw = math.atan2(R[1, 0], R[0, 0])
        return _rot(yaw + self.v[2] * dt), T + self.v[:2] * dt

    def coast(self, R, T, dt):
        """Нет наблюдений фона: мир едет по своей модели движения, неопределённость позы растёт."""
        dq = np.array([self.q_acc, self.q_acc, self.q_yaw]) * max(dt, 1e-3) ** 2
        self.P = self.P + dq
        self.P_lost = self.P_lost + dq
        return self.predict(R, T, dt)

    def ahead(self, R, T, dt=0.25):
        """Поза камеры через dt (>= 250 мс): прогноз мира, камера потом лишь поправляет."""
        return self.predict(R, T, dt)

    # --- регистрация кадра по карте
    def register(self, R, T, dt, ids, cur, extra=None, t=0.0):
        """ids, cur (n,2: x, z в системе камеры; направление точно, глубина шумит). extra = (W, C, cur) — объекты-якоря.
        -> (R, T, подтверждён?, маска согласных по ids, маска по extra) или None, если карта ещё пуста."""
        from .ego_motion import background_ego
        Rp, Tp = self.predict(R, T, dt)
        rows = np.array([self.row.get(i, -1) for i in ids], int)
        use = (rows >= 0)
        known = use.copy()
        use[known] = (self.n[rows[known]] >= 2) & (self.lo[rows[known]] >= LO_USE)
        if use.sum() < 6:                                    # старт карты: годятся и виденные один раз
            use[known] = self.lo[rows[known]] >= LO_USE
        Wm, Cm, cm = self.W[rows[use]], self.C[rows[use]].copy(), self.calib_xz(cur)[use]
        ne = 0
        if extra is not None and len(extra[0]):
            Wm, Cm, cm = np.vstack([Wm, extra[0]]), np.concatenate([Cm, extra[1]]), np.vstack([cm, extra[2]])
            ne = len(extra[0])
        if len(cm) < 6:
            return None
        P = (Wm - Tp) @ Rp                                   # ориентиры в предсказанной системе камеры (Rp^T (W - Tp))
        z = np.maximum(P[:, 1], 1e-3)
        lat = np.array([-P[:, 1], P[:, 0]]).T / z[:, None] ** 2  # градиент направления x/z по положению
        var_dir = np.einsum("ni,nij,nj->n", lat, np.einsum("ij,njk,kl->nil", Rp.T, Cm, Rp), lat)
        Pp = self.P + np.array([self.q_acc, self.q_acc, self.q_yaw]) * max(dt, 1e-3) ** 2
        PL = self.P_lost                                    # позу давно не подтверждали: допуск растёт (переобнаружение)
        sig = np.sqrt(self.s_b ** 2 + var_dir + (PL[0] + PL[1]) / z ** 2 + PL[2])
        e = background_ego(P, cm, rng=self.rng, sig=sig)
        if e is None:
            return None
        inl = e.inliers
        yaw_c = math.atan2(e.R[1, 0], e.R[0, 0])
        Rm, Tm = Rp @ e.R, Rp @ e.t + Tp
        # альфа-бета (Калман): предсказание против измерения, вес — из дисперсий
        z_meas = np.array([Tm[0], Tm[1], math.atan2(Rm[1, 0], Rm[0, 0])])
        yp = math.atan2(Rp[1, 0], Rp[0, 0])
        z_pred = np.array([Tp[0], Tp[1], yp])
        Rv = np.maximum(e.var, 1e-8)
        nin, share = int(inl.sum()), float(inl.mean())
        ok = nin >= 6 and (self.share is None or share >= 0.5 * self.share)   # доля согласных относительно ожидаемой
        g = Pp / (Pp + Rv) if ok else np.zeros(3)                              # не подтверждён — едем по прогнозу мира
        innov = z_meas - z_pred
        innov[2] = (innov[2] + math.pi) % (2 * math.pi) - math.pi
        x = z_pred + g * innov
        if dt > 0:
            self.v = self.v + (g ** 2 / (2 - g)) * innov / dt
            v_lin = float(np.hypot(self.v[0], self.v[1]))
            if v_lin > 8.0:
                self.v[:2] *= 8.0 / v_lin
            self.v[2] = float(np.clip(self.v[2], -3.0, 3.0))
        self.P = (1 - g) * Pp
        self.P_lost = np.zeros(3) if ok else self.P_lost + (Pp - self.P)
        if ok:
            self.share = share if self.share is None else 0.9 * self.share + 0.1 * share
            r = np.abs(e.res[inl])
            self.s_b = float(np.clip(0.9 * self.s_b + 0.1 * 1.4826 * np.median(r), 1e-4, 0.05))
        self.stats["frames"] += 1; self.stats["confirmed"] += int(ok); self.stats["inliers"] += nin
        self.stats["obj_inliers"] += int(inl[len(inl) - ne:].sum()) if ne else 0
        m_ids = np.zeros(len(ids), bool); m_ids[np.where(use)[0]] = inl[:len(inl) - ne]
        return _rot(x[2]), x[:2], ok, m_ids, (inl[len(inl) - ne:] if ne else np.zeros(0, bool)), abs(yaw_c)

    # --- обновление карты по принятой позе
    def update(self, R, T, ids, cur, t, trust=True):
        """Согласные с трафаретом набирают «стоит» и копят лучи для триангуляции; несогласные теряют; новые добавляются.
        Пока глубина не набрана, положение — слияние моно-глубины (с измеренной долей ошибки моно k_d: при большой ошибке
        такая точка почти не влияет на сдвиг, только на поворот). Набрана (триангуляция точнее моно) — положение из лучей.
        trust=False (поза не подтверждена) — только добавление новых, без обучения."""
        raw = np.asarray(cur, float)
        if not len(raw):
            return
        self._T = T.copy()
        cur = self.calib_xz(raw)
        z = np.maximum(cur[:, 1], 1e-3)
        Wo = cur @ R.T + T
        dirs = cur / np.linalg.norm(cur, axis=1, keepdims=True)
        d_w, l_w = dirs @ R.T, np.stack([-dirs[:, 1], dirs[:, 0]], 1) @ R.T
        DD, LL = np.einsum("ni,nj->nij", d_w, d_w), np.einsum("ni,nj->nij", l_w, l_w)
        Co = (self.k_d * z)[:, None, None] ** 2 * DD + (self.s_b * z)[:, None, None] ** 2 * LL
        rows = np.array([self.row.get(i, -1) for i in ids], int)
        old = rows >= 0
        if old.any():
            r = rows[old]
            S = self.C[r] + Co[old]
            dv = Wo[old] - self.W[r]
            Si = np.linalg.inv(S)
            chi = np.einsum("ni,nij,nj->n", dv, Si, dv)
            cons = chi < CHI2_2
            f = cons & trust
            if trust:
                self.lo[r] = np.clip(self.lo[r] + np.where(cons, 1.0, -2.0), -LO_MAX, LO_MAX)
            # положение = слияние лучей и калиброванной моно-глубины (вдоль луча с измеренной долей ошибки моно k_d): пока моно
            # врёт сильно, вдоль луча решают лучи с разных поз (триангуляция), поперёк — направление. Старое забывается (0.97).
            rf = r[f]
            Cf = self.C[rf] / 0.97
            K = np.einsum("nij,njk->nik", Cf, np.linalg.inv(Cf + Co[old][f]))
            self.W[rf] = self.W[rf] + np.einsum("nij,nj->ni", K, dv[f])
            self.C[rf] = Cf - np.einsum("nij,njk->nik", K, Cf)
            # триангуляция: луч из центра камеры T по направлению d_w, вес 1/(σ направления × дальность)²; старые лучи забываются
            rt = r[f]
            if len(rt):
                M = np.eye(2)[None] - DD[old][f]
                w = 1.0 / (self.s_b * np.maximum(np.linalg.norm(self.W[rt] - T, axis=1), 0.3)) ** 2
                self.Ai[rt] = 0.97 * self.Ai[rt] + w[:, None, None] * M
                self.bi[rt] = 0.97 * self.bi[rt] + w[:, None] * (M @ T)
                det = np.linalg.det(self.Ai[rt])
                good = det > 1e-9 * np.einsum("nii->n", self.Ai[rt]) ** 2
                if good.any():
                    rg = rt[good]
                    Ci = np.linalg.inv(self.Ai[rg])
                    X = np.einsum("nij,nj->ni", Ci, self.bi[rg])
                    rng_ = X - T
                    zc = rng_ @ R[:, 1]                                   # глубина в системе камеры
                    u = self.W[rg] - T                                     # дальность — по слитой оценке, не по самим лучам
                    dist = np.linalg.norm(u, axis=1)                       # (иначе отбор «случайно ближних» смещает калибровку)
                    along = np.sqrt(np.einsum("ni,nij,nj->n", u / dist[:, None], Ci, u / dist[:, None])) / np.maximum(dist, 1e-3)
                    st = (zc > 0.3) & (along < self.k_d) & (self.n[rg] >= 3)   # триангуляция точнее моно-глубины
                    self.tri[rg] = st                                      # «глубина набрана»: лучи точнее моно
                    # калибровка моно-глубины и измеренная доля ошибки моно (по триангулированным, видимым сейчас)
                    jj = np.where(old)[0][f][good][st]
                    if len(jj) >= 10:
                        self._fit_calib(raw[jj, 1], zc[st], along[st])
                        rel = self.zmap(raw[jj, 1]) / zc[st] - 1.0
                        self.k_d = float(np.clip(0.9 * self.k_d + 0.1 * 1.4826 * np.median(np.abs(rel)), 0.01, 0.5))
            if trust and not self.tri.any():                    # до триангуляции: доля ошибки глубины — по согласным
                rel = (np.einsum("ni,ni->n", dv, d_w[old]) / z[old])[cons]
                if len(rel) >= 6:
                    self.k_d = float(np.clip(0.95 * self.k_d + 0.05 * 1.4826 * np.median(np.abs(rel)), 0.005, 0.5))
            self.n[r] += 1; self.last[r] = t
            bad = (~cons) & (self.lo[r] <= -LO_MAX + 1e-9) if trust else np.zeros(len(r), bool)
            if bad.any():                                   # стабильно несогласный: новое место (переехал/сдвинулся) — заново
                rb = r[bad]; self.W[rb] = Wo[old][bad]; self.C[rb] = Co[old][bad]; self.n[rb] = 1
                self.Ai[rb] = 0.0; self.bi[rb] = 0.0; self.tri[rb] = False
        new = ~old
        if new.any():
            k = len(self.ids)
            for j, i in enumerate(np.asarray(ids)[new]):
                self.row[i] = k + j; self.ids.append(i)
            m = int(new.sum())
            self.W = np.vstack([self.W, Wo[new]]); self.C = np.concatenate([self.C, Co[new]])
            self.lo = np.concatenate([self.lo, np.zeros(m)]); self.n = np.concatenate([self.n, np.ones(m, int)])
            self.last = np.concatenate([self.last, np.full(m, t)])
            M = np.eye(2)[None] - DD[new]
            w = 1.0 / (self.s_b * z[new]) ** 2
            self.Ai = np.concatenate([self.Ai, w[:, None, None] * M]); self.bi = np.concatenate([self.bi, w[:, None] * (M @ T)])
            self.tri = np.concatenate([self.tri, np.zeros(m, bool)])
        self.per_frame = len(cur) if self.per_frame is None else 0.95 * self.per_frame + 0.05 * len(cur)
        self._prune(t)

    def _prune(self, t):
        cap = int(8 * max(self.per_frame or 0, 20))          # карта ограничена: кратна числу точек в кадре
        if len(self.ids) <= cap:
            return
        score = self.last + 0.05 * self.lo                   # сначала давно не виденные, при равенстве — движущиеся
        keep = np.sort(np.argsort(-score)[:int(0.8 * cap)])
        self.W, self.C, self.lo, self.n, self.last = self.W[keep], self.C[keep], self.lo[keep], self.n[keep], self.last[keep]
        self.Ai, self.bi, self.tri = self.Ai[keep], self.bi[keep], self.tri[keep]
        self.ids = [self.ids[k] for k in keep]
        self.row = {i: k for k, i in enumerate(self.ids)}

    def summary(self):
        f = max(1, self.stats["frames"])
        return {"map_size": len(self.ids), "map_static_share": float((self.lo >= 2.0).mean()) if len(self.lo) else 0.0,
                "map_confirmed_share": self.stats["confirmed"] / f, "map_mean_inliers": self.stats["inliers"] / f,
                "map_obj_inliers_per_frame": self.stats["obj_inliers"] / f, "noise_dir": self.s_b, "noise_depth_share": self.k_d,
                "map_tri_share": float(self.tri[self.lo >= 2.0].mean()) if (self.lo >= 2.0).any() else 0.0,
                "map_median_depth": float(np.median(np.linalg.norm(self.W[self.tri] - self._T, axis=1))) if self.tri.any() else 0.0,
                "depth_calib": [round(float(x), 4) for x in self.theta] if self.cal_on else "нет (тождество)", "depth_calib_fits": self.cal_n,
                "cam_height0": self.H0, "cam_height_now": self.H_now,
                "cam_height_why": (max(self.H_why, key=self.H_why.get) + f" — в {max(self.H_why.values())} из {self.H_tries} кадров") if self.H_why else None,
                "depth_calib_on": self.cal_on, "world_scale": self.s, "zmap_5_10_20_40": [round(float(v), 2) for v in self.zmap(np.array([5.0, 10.0, 20.0, 40.0]))],
                "depth_calib_gain": float(np.mean(self.cal_pq[-50:])) if self.cal_pq else None}


_SURFACE_KINDS = ("floor", "wall", "ceiling", "structure")


class StructuralMap:
    """Sparse 3D world-frame structural occupancy & free-space map (pure NumPy).

    Fuses multi-frame surface points (floor, walls, ceiling, static structure) into
    Bayesian occupancy log-odds voxels and carves traversable free space along camera rays.
    Operates independently of dynamic object detections so empty rooms/corridors still
    produce readable 3D geometry and traversable corridors.
    """

    def __init__(
        self,
        voxel_size_m: float = 0.20,
        min_hits: int = 2,
        occ_lo_thresh: float = 0.85,
        free_lo_thresh: float = -0.45,
        l_occ: float = 0.90,
        l_free: float = 0.35,
        l_min: float = -3.0,
        l_max: float = 5.0,
        ground_y: float = 0.0,
    ) -> None:
        self.voxel_size = max(0.05, float(voxel_size_m))
        self.min_hits = max(1, int(min_hits))
        self.occ_lo_thresh = float(occ_lo_thresh)
        self.free_lo_thresh = float(free_lo_thresh)
        self.l_occ = float(l_occ)
        self.l_free = float(l_free)
        self.l_min = float(l_min)
        self.l_max = float(l_max)
        self.ground_y = float(ground_y)

        self.cells: Dict[Tuple[int, int, int], float] = {}
        self.hits: Dict[Tuple[int, int, int], int] = {}
        self.surface_votes: Dict[Tuple[int, int, int], Dict[str, int]] = {}
        self.free_xz_hits: Dict[Tuple[int, int], int] = {}
        self.frames: int = 0

    def _quantize(self, pts: np.ndarray) -> np.ndarray:
        return np.rint(np.asarray(pts, dtype=np.float64) / self.voxel_size).astype(np.int32)

    @staticmethod
    def _infer_surface_kind(y_world: float, raw_label: Optional[str], ground_y: float = 0.0) -> str:
        if raw_label:
            lb = str(raw_label).strip().lower()
            if lb in ("floor", "ground", "road", "sidewalk", "stairs"):
                return "floor"
            if lb in ("ceil", "ceiling"):
                return "ceiling"
            if lb in ("wall", "door", "window", "structure"):
                return "wall"
        y_rel = float(y_world) - float(ground_y)
        if y_rel <= 0.22:
            return "floor"
        if y_rel >= 2.30:
            return "ceiling"
        return "wall"

    def integrate_points(
        self,
        cam_pos_world: Sequence[float],
        points_world: np.ndarray,
        surface_labels: Optional[Sequence[Optional[str]]] = None,
        carve_free: bool = True,
        max_ray_m: float = 20.0,
        max_ray_steps: int = 40,
    ) -> Dict[str, int]:
        """Integrate one frame of world-frame surface points and carve free-space rays."""
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return {"occupied_updates": 0, "free_updates": 0}
        cam = np.asarray(cam_pos_world, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(cam)):
            return {"occupied_updates": 0, "free_updates": 0}

        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) == 0:
            return {"occupied_updates": 0, "free_updates": 0}
        if surface_labels is not None:
            labels_list: List[Optional[str]] = [
                surface_labels[i] for i, ok in enumerate(finite) if ok
            ]
        else:
            labels_list = [None] * len(pts)

        self.frames += 1
        vs = self.voxel_size
        q_pts = self._quantize(pts)

        # Deduplicate per frame so multiple pixels hitting one voxel count as 1 frame hit.
        frame_occ: Dict[Tuple[int, int, int], str] = {}
        ray_targets: List[np.ndarray] = []
        for idx, (key_arr, p, raw_lbl) in enumerate(zip(q_pts, pts, labels_list)):
            key = (int(key_arr[0]), int(key_arr[1]), int(key_arr[2]))
            surf = self._infer_surface_kind(float(p[1]), raw_lbl, ground_y=self.ground_y)
            if key not in frame_occ:
                frame_occ[key] = surf
                ray_targets.append(p)

        occ_updates = 0
        for key, surf in frame_occ.items():
            self.cells[key] = min(self.l_max, self.cells.get(key, 0.0) + self.l_occ)
            self.hits[key] = self.hits.get(key, 0) + 1
            votes = self.surface_votes.setdefault(key, {})
            votes[surf] = votes.get(surf, 0) + 1
            occ_updates += 1

        free_updates = 0
        if carve_free and ray_targets:
            frame_free: set = set()
            frame_free_xz: set = set()
            targets = np.asarray(ray_targets, dtype=np.float64)
            vecs = targets - cam[None, :]
            dists = np.linalg.norm(vecs, axis=1)
            for p, v, d in zip(targets, vecs, dists):
                if d < 1.5 * vs or d > max_ray_m:
                    continue
                n_steps = min(max_ray_steps, max(1, int((d - 1.2 * vs) / vs)))
                if n_steps <= 0:
                    continue
                ts = np.linspace(vs / d, max(vs / d, (d - 1.2 * vs) / d), n_steps)
                rpts = cam[None, :] + ts[:, None] * v[None, :]
                rq = np.rint(rpts / vs).astype(np.int32)
                for rx, ry, rz in rq:
                    rk = (int(rx), int(ry), int(rz))
                    if rk not in frame_occ:
                        frame_free.add(rk)
                        yw = rk[1] * vs
                        y_rel = yw - self.ground_y
                        if 0.15 <= y_rel <= 2.20:
                            frame_free_xz.add((rk[0], rk[2]))

            for rk in frame_free:
                self.cells[rk] = max(self.l_min, self.cells.get(rk, 0.0) - self.l_free)
                free_updates += 1
            for xz in frame_free_xz:
                self.free_xz_hits[xz] = self.free_xz_hits.get(xz, 0) + 1

        return {"occupied_updates": occ_updates, "free_updates": free_updates}

    def voxel_surface(self, key: Tuple[int, int, int]) -> str:
        votes = self.surface_votes.get(key)
        if not votes:
            return self._infer_surface_kind(key[1] * self.voxel_size, None, ground_y=self.ground_y)
        return max(votes.items(), key=lambda kv: kv[1])[0]

    def _confirmed_keys(self, surface: Optional[str] = None) -> List[Tuple[int, int, int]]:
        out = []
        for k, lo in self.cells.items():
            if lo >= self.occ_lo_thresh and self.hits.get(k, 0) >= self.min_hits:
                if surface is None or self.voxel_surface(k) == surface:
                    out.append(k)
        return out

    def confirmed_voxels(self, surface: Optional[str] = None) -> np.ndarray:
        keys = self._confirmed_keys(surface=surface)
        if not keys:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(keys, dtype=np.float64) * self.voxel_size

    def free_voxels(self) -> np.ndarray:
        keys = [k for k, lo in self.cells.items() if lo <= self.free_lo_thresh]
        if not keys:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(keys, dtype=np.float64) * self.voxel_size

    def is_free_at(self, pos_world: Sequence[float], radius_m: float = 0.0) -> bool:
        """Return True if the voxel(s) at pos_world have been actively carved as free space."""
        p = np.asarray(pos_world, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return False
        q = self._quantize(p)
        key = (int(q[0]), int(q[1]), int(q[2]))
        lo = self.cells.get(key)
        if lo is not None and lo >= self.occ_lo_thresh:
            return False
        if lo is not None and lo <= self.free_lo_thresh:
            return True
        if radius_m > 0.0:
            free_cnt = 0
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nk = (key[0] + dx, key[1] + dy, key[2] + dz)
                nlo = self.cells.get(nk)
                if nlo is not None and nlo >= self.occ_lo_thresh:
                    return False
                if nlo is not None and nlo <= self.free_lo_thresh:
                    free_cnt += 1
            if free_cnt >= 3:
                return True
        return False

    def wall_footprint(self) -> np.ndarray:
        """World (x, z) centres of confirmed wall/structure columns (unique 2D XZ cells)."""
        wall_xz = {
            (k[0], k[2])
            for k in (self._confirmed_keys(surface="wall") + self._confirmed_keys(surface="structure"))
        }
        if not wall_xz:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(sorted(wall_xz), dtype=np.float64) * self.voxel_size

    def export_2d_layers(self) -> Dict[str, Any]:
        """Export compact deduplicated 2D XZ wall and floor occupancy layers in world meters."""
        walls = self.wall_footprint()
        floors = self.traversable_footprint()
        return {
            "voxel_size_m": float(self.voxel_size),
            "floor_y_world": round(float(self.ground_y), 4),
            "wall_xz": [[round(float(x), 3), round(float(z), 3)] for x, z in walls],
            "floor_xz": [[round(float(x), 3), round(float(z), 3)] for x, z in floors],
        }

    def traversable_footprint(self) -> np.ndarray:
        """World (x, z) centres of confirmed walkable free space (excluding occupied wall columns)."""
        wall_xz = set()
        for k in self._confirmed_keys(surface="wall"):
            y_rel = k[1] * self.voxel_size - self.ground_y
            if 0.20 <= y_rel <= 2.10:
                wall_xz.add((k[0], k[2]))
        floor_xz = {(k[0], k[2]) for k in self._confirmed_keys(surface="floor")}
        free_xz = {
            xz for xz, cnt in self.free_xz_hits.items()
            if cnt >= self.min_hits and xz not in wall_xz
        }
        walkable = (free_xz | (floor_xz - wall_xz))
        if not walkable:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(sorted(walkable), dtype=np.float64) * self.voxel_size

    def export_structural_boxes(self, min_voxels: int = 2, max_boxes: int = 64) -> List[Dict[str, Any]]:
        """Cluster confirmed wall/structure voxels into compact 3D AABB primitives for workspace planning."""
        wall_keys = set(self._confirmed_keys(surface="wall")) | set(self._confirmed_keys(surface="structure"))
        if not wall_keys:
            return []
        visited = set()
        clusters: List[List[Tuple[int, int, int]]] = []
        nbrs = (
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
        )
        for seed in sorted(wall_keys):
            if seed in visited:
                continue
            comp: List[Tuple[int, int, int]] = []
            q = deque([seed])
            visited.add(seed)
            while q:
                cur = q.popleft()
                comp.append(cur)
                cx, cy, cz = cur
                for dx, dy, dz in nbrs:
                    nk = (cx + dx, cy + dy, cz + dz)
                    if nk in wall_keys and nk not in visited:
                        visited.add(nk)
                        q.append(nk)
            if len(comp) >= int(min_voxels):
                clusters.append(comp)

        clusters.sort(key=len, reverse=True)
        boxes: List[Dict[str, Any]] = []
        vs = self.voxel_size
        for idx, comp in enumerate(clusters[:max_boxes]):
            arr = np.asarray(comp, dtype=np.float64) * vs
            lo = arr.min(axis=0) - 0.5 * vs
            hi = arr.max(axis=0) + 0.5 * vs
            center = 0.5 * (lo + hi)
            size = np.maximum(hi - lo, vs)
            boxes.append({
                "id": f"struct_wall_{idx}",
                "label": "wall",
                "xyz": [round(float(x), 3) for x in center],
                "size": [round(float(x), 3) for x in size],
                "movable": False,
                "structural": True,
                "voxels": int(len(comp)),
            })
        return boxes

    def rescale(self, k: float) -> None:
        """Rescale world geometry by factor k (e.g. after metric scale refinement)."""
        k = float(k)
        if not math.isfinite(k) or k <= 0.0 or abs(k - 1.0) < 1e-6:
            return
        new_cells: Dict[Tuple[int, int, int], float] = {}
        new_hits: Dict[Tuple[int, int, int], int] = {}
        new_votes: Dict[Tuple[int, int, int], Dict[str, int]] = {}
        for (ix, iy, iz), lo in self.cells.items():
            nk = (int(round(ix * k)), int(round(iy * k)), int(round(iz * k)))
            new_cells[nk] = float(np.clip(max(new_cells.get(nk, lo), lo), self.l_min, self.l_max))
            new_hits[nk] = new_hits.get(nk, 0) + self.hits.get((ix, iy, iz), 0)
            if (ix, iy, iz) in self.surface_votes:
                dst = new_votes.setdefault(nk, {})
                for s, c in self.surface_votes[(ix, iy, iz)].items():
                    dst[s] = dst.get(s, 0) + c
        new_free_xz: Dict[Tuple[int, int], int] = {}
        for (ix, iz), cnt in self.free_xz_hits.items():
            nxz = (int(round(ix * k)), int(round(iz * k)))
            new_free_xz[nxz] = new_free_xz.get(nxz, 0) + cnt
        self.cells, self.hits, self.surface_votes, self.free_xz_hits = (
            new_cells, new_hits, new_votes, new_free_xz
        )

    def summary(self) -> Dict[str, Any]:
        counts = {k: 0 for k in _SURFACE_KINDS}
        confirmed = self._confirmed_keys()
        for k in confirmed:
            s = self.voxel_surface(k)
            counts[s] = counts.get(s, 0) + 1
        free_n = sum(1 for lo in self.cells.values() if lo <= self.free_lo_thresh)
        walls = self.wall_footprint()
        walk = self.traversable_footprint()
        free_area = float(len(walk)) * (self.voxel_size ** 2)
        if confirmed:
            pts = np.asarray(confirmed, dtype=np.float64) * self.voxel_size
            bmin = [round(float(x), 3) for x in pts.min(axis=0)]
            bmax = [round(float(x), 3) for x in pts.max(axis=0)]
        else:
            bmin, bmax = None, None
        span_xz = None
        if len(walk) >= 2:
            wmin, wmax = walk.min(axis=0), walk.max(axis=0)
            span_xz = [round(float(wmax[0] - wmin[0] + self.voxel_size), 3),
                       round(float(wmax[1] - wmin[1] + self.voxel_size), 3)]
        boxes = self.export_structural_boxes()
        return {
            "voxel_size_m": self.voxel_size,
            "floor_y_world": round(float(self.ground_y), 4),
            "frames": int(self.frames),
            "total_voxels": int(len(self.cells)),
            "confirmed_occupied": int(len(confirmed)),
            "confirmed_free": int(free_n),
            "counts_by_surface": counts,
            "traversable_cells": int(len(walk)),
            "free_area_m2": round(free_area, 3),
            "traversable_span_xz_m": span_xz,
            "bounds_min": bmin,
            "bounds_max": bmax,
            "structural_boxes_count": int(len(boxes)),
            "wall_xz": [[round(float(x), 3), round(float(z), 3)] for x, z in walls],
            "floor_xz": [[round(float(x), 3), round(float(z), 3)] for x, z in walk],
        }
