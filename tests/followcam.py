"""Синтетика a6: камера идёт вперёд 1.4 м/с вместе с двумя пешеходами (с зонтами), скамейка и припаркованные машины,
бегун догоняет сзади (и «осыпается» на три трека), встречная машина (рефлекс приближения), проезжающая машина.
Размеры в кадре согласованы с пиксельной проекцией (half_extents = реальный размер * z_измеренная / z_истинная)."""
import numpy as np
from hvwe.contracts import SensoryPulse

FPS, DT, N = 10.0, 0.1, 10
V_CAM = 1.4
SIZE = {"person": (0.6, 1.7), "umbrella": (1.0, 0.9), "bench": (1.5, 0.9), "car": (1.8, 1.5)}


def cam_pos(t, bob=True):
    b = 0.04 if bob else 0.0
    return np.array([b * np.sin(2 * np.pi * 1.8 * t), V_CAM * t + b * 0.8 * np.sin(2 * np.pi * 1.8 * t + 1.0)])


def mono_inv(z):
    """a10: честный выход «обратной глубины» (метрическая/относительная Depth Anything после перевода z = s/raw): масштаб и сдвиг
    неизвестны: 1/z_m = 1.25/z + 0.01 (2 м -> 1.6, 10 м -> 7.3, 25 м -> 14.3)."""
    return 1.0 / (1.25 / np.maximum(z, 1e-3) + 0.01)


def mono_depth(z):
    """Как DepthProvider._mono_depth: Depth Anything даёт обратную глубину, карта строится ЛИНЕЙНО по ней (1.5–7.5 м) —
    дальнее сжато (реальный провал a8: 25 м -> 7.5 м). Пиксель тот же: x и z масштабируются вместе."""
    dn = (1.0 / np.maximum(z, 1e-3) - 1.0 / 25.0) / (1.0 / 2.0 - 1.0 / 25.0)
    return np.clip(1.5 + (1.0 - dn) * 6.0, 0.35, 12.0)


NOISE = [None]                                   # a11: scene(depth_noise=доля) — шум моно-глубины у объектов и фона (по кадрам)
MONO = [False]                                   # scene(mono=True|"inv") включает искажение для пульсов и точек фона
_MD = lambda z: mono_inv(z) if MONO[0] == "inv" else mono_depth(z)


def make_pulse(ref, name, rel, z_true, rng, noise=0.012):
    noise = NOISE[0] or noise
    zm = z_true + rng.normal(0, noise * z_true)
    if MONO[0]:
        zm = float(_MD(zm))
    w, h = SIZE.get(name, (0.6, 1.7))
    k = zm / z_true
    ess = np.zeros(512, np.float32); ess[sum(map(ord, name)) % 500 + 1] = 1.0
    xm = rel[0] * k + rng.normal(0, 0.02)
    return SensoryPulse(source_type_id=4, external_ref=ref, timestamp=0.0, coords=np.array([xm, 0.9, zm], np.float32),
                        essence_vector=ess, name=name, half_extents=np.array([0.5 * w * k, 0.5 * h * k, 0.3], np.float32), confidence=0.9)


class Pulses(list):
    """Список пульсов кадра + .bg = (prev_xz, cur_xz, z) — точки фона (как BackgroundFlow в адаптере) или None."""
    bg = None


CAM_H = 1.5                                      # высота камеры над землёй, м


def _bg_height(n, seed=0):
    """a10: половина точек фона на земле, остальные — стены/столбы/кроны 0.3–6 м (не на земле)."""
    r = np.random.default_rng(seed + 999)
    return np.where(r.random(n) < 0.5, 0.0, r.uniform(0.3, 6.0, n))


def _bg_world(seed, n=700, length=80.0):
    """Текстура неподвижного фона: точки на земле/фасадах по обе стороны и впереди (без привязки к объектам)."""
    r = np.random.default_rng(seed + 777)
    return np.stack([r.uniform(-9.0, 9.0, n), r.uniform(-5.0, length, n)], 1)


def _bg_pairs(bgw, c0, y0, c1, y1, rng, far=25.0, n_max=150, depth_noise=0.04, outliers=0.1, with_cam=0.1):
    """Пары точек фона прошлый/текущий кадр в системе камеры: шум моно-глубины (доля z, независимо в каждом кадре),
    доля выбросов (ошибки потока) и доля точек, едущих вместе с камерой (одежда идущих рядом вне рамок)."""
    def rel(w, c, y):
        d = w - c
        cy, sy = np.cos(y), np.sin(y)
        return np.stack([cy * d[:, 0] - sy * d[:, 1], sy * d[:, 0] + cy * d[:, 1]], 1)
    a, b = rel(bgw, c0, y0), rel(bgw, c1, y1)
    ids = np.arange(len(bgw))
    vis = (a[:, 1] > 1.0) & (b[:, 1] > 1.0) & (a[:, 1] < far) & (b[:, 1] < far) & (np.abs(a[:, 0]) / np.maximum(a[:, 1], 1e-3) < 0.7) & (np.abs(b[:, 0]) / np.maximum(b[:, 1], 1e-3) < 0.7)
    a, b, ids = a[vis], b[vis], ids[vis]
    if len(a) > n_max:
        k = rng.choice(len(a), n_max, replace=False); a, b, ids = a[k], b[k], ids[k]
    b0z = b[:, 1].copy()
    n = len(a)
    if n == 0:
        return None
    hw0 = _bg_height(len(bgw))[ids % len(bgw)] - CAM_H                 # a11: пиксели (истинная геометрия) для одометрии
    FPX, CX, CY = 600.0, 640.0, 360.0
    px = lambda p, y: np.stack([FPX * p[:, 0] / p[:, 1] + CX, CY - FPX * y / p[:, 1]], 1) + rng.normal(0, 0.5, (len(p), 2))
    pa, pb = px(a, hw0), px(b, hw0)
    ka, kb = 1 + rng.normal(0, depth_noise, n), 1 + rng.normal(0, depth_noise, n)
    a, b = a * ka[:, None], b * kb[:, None]                           # пиксель тот же, глубина шумит -> x и z масштабируются вместе
    if MONO[0]:
        a, b = a * (_MD(a[:, 1]) / a[:, 1])[:, None], b * (_MD(b[:, 1]) / b[:, 1])[:, None]
    m = rng.random(n)
    o = m < outliers
    b[o] += rng.normal(0, 1.0, (int(o.sum()), 2))
    pb[o] += rng.normal(0, 30.0, (int(o.sum()), 2))
    wc = (m >= outliers) & (m < outliers + with_cam)
    nw = int(wc.sum())                                                # едут с камерой: свои точки (одежда рядом), свои номера
    cam_pts = np.stack([np.linspace(-1.5, 1.5, 24), 2.0 + (np.arange(24) % 6) * 1.5], 1)
    kc = rng.choice(24, min(nw, 24), replace=False)
    idx = np.where(wc)[0][:len(kc)]
    a[idx] = cam_pts[kc] * (1 + rng.normal(0, depth_noise, (len(kc), 1)))
    b[idx] = cam_pts[kc] * (1 + rng.normal(0, 0.02, (len(kc), 1)))
    ids[idx] = 900000 + kc
    pa[idx] = px(cam_pts[kc], np.full(len(kc), -0.6)); pb[idx] = pa[idx] + rng.normal(0, 0.5, (len(kc), 2))
    hw = _bg_height(len(bgw))[ids % len(bgw)]                         # a10: высота точки над землёй (земля / стены / столбы)
    yb = (hw - CAM_H) * (b[:, 1] / np.maximum(b0z, 1e-3))             # высота в системе камеры, тот же пиксель -> ∝ глубине
    yb[idx] = -0.6 * b[idx, 1] / np.maximum(cam_pts[kc][:, 1], 1e-3)  # точки на одежде рядом — на уровне пояса
    if MONO[0] is True:                                               # старый адаптер a9 (сжатие 1.5–7.5 м) высот не давал
        return a, b, b[:, 1].copy(), ids
    return a, b, b[:, 1].copy(), ids, yb, pa, pb, (FPX, CX, CY)       # + номера (a8) + высоты (a10) + пиксели, K (a11)


def scene(secs=14.0, seed=0, runner=True, oncoming=True, split_runner=True, turn=None, passing=True, reref_gap=None, sparse=False,
          follow=False, far=45.0, bg=True, mono=False, depth_noise=None):
    """-> (t, пульсы в системе камеры, мир {ref: xz}).
    turn=(t0, t1, t2, t3, градусы): камера стоит и поворачивается: 0 -> градусы за [t0,t1], держит до t2, назад за [t2,t3].
    reref_gap: объект, не виденный дольше этого (с), получает НОВЫЙ номер (как трекер, потерявший трек).
    follow: провал реального a6 — неподвижных объектов всего три (скамейка в начале, припаркованная машина появляется ~5.5 с,
    вторая скамейка позже), детектор видит объекты лишь до far (=20 м), люди с зонтами всё время рядом и идут с камерой.
    bg: точки неподвижного фона в pl.bg (иначе None)."""
    rng = np.random.default_rng(seed)
    MONO[0] = mono
    NOISE[0] = depth_noise
    statics = [(1, "bench", (-3.0, 9.0)), (4, "car", (1.9, 15.0))]
    statics += [(100 + k, "car", (3.6 + 0.2 * (k % 2), 12.0 + 9.0 * k)) for k in range(12)]            # ряд припаркованных машин
    statics += [(200 + k, "bench", (-3.0, 21.0 + 13.0 * k)) for k in range(6)]
    if sparse:                                   # мало неподвижных: скамейка и три машины рядом с дорожкой (пара людей перевешивает по счёту)
        statics = [(1, "bench", (-3.0, 9.0)), (2, "car", (3.6, 12.0)), (3, "car", (3.8, 17.0)), (4, "car", (1.9, 15.0))]
    if follow:
        far = min(far, 20.0)
        statics = [(1, "bench", (-3.0, 9.0)), (2, "car", (3.8, V_CAM * 5.5 + 20.0)), (3, "bench", (-3.2, 34.0))]
    bgw, rng_bg, prev_pose = _bg_world(seed), np.random.default_rng(seed + 1), None
    seen_t, rename, nxt = {}, {}, [10000]
    for i in range(int(secs * FPS)):
        t = i * DT
        c = cam_pos(t) if turn is None else np.array([0.0, 0.0])
        yaw = 0.0
        if turn is not None:
            t0, t1, t2, t3, deg = turn
            a = np.clip((t - t0) / (t1 - t0), 0, 1) - np.clip((t - t2) / (t3 - t2), 0, 1)
            yaw = np.deg2rad(deg) * a
        items = [(r, n, np.array(w, float)) for r, n, w in statics]
        if turn is None:
            wz = 4.0 + V_CAM * t
            items += [(10, "person", np.array([-0.5, wz])), (11, "person", np.array([0.7, wz + 0.2])),
                      (20, "umbrella", np.array([-0.5, wz + 0.5])), (21, "umbrella", np.array([0.7, wz + 0.7]))]
            if oncoming and t >= 2.0:
                items.append((40, "car", np.array([0.3, 32.0 - 5.0 * (t - 2.0)])))
            if passing:
                items.append((30, "car", np.array([9.0 - 3.0 * t, 12.0])))
            if runner and t >= 5.0:
                rz = c[1] + 1.5 + 2.6 * (t - 5.0)
                items.append((13, "person", np.array([2.2, rz])))
                if split_runner:
                    items += [(14, "person", np.array([2.25, rz + 0.1])), (15, "person", np.array([2.15, rz - 0.05]))]
        else:
            items += [(300 + k, "car" if k % 2 else "bench", (12.0 + 6.0 * k, 1.0 + 2.0 * (k % 3))) for k in range(5)]   # справа, видны только после поворота
        ps, world = Pulses(), {}
        if bg and prev_pose is not None:
            ps.bg = _bg_pairs(bgw, prev_pose[0], prev_pose[1], c, yaw, rng_bg, depth_noise=NOISE[0] or 0.04)
        prev_pose = (c.copy(), yaw)
        cy, sy = np.cos(yaw), np.sin(yaw)                        # поворот камеры: мир -> камера
        for r, n, w in items:
            d = w - c
            rel = np.array([cy * d[0] - sy * d[1], sy * d[0] + cy * d[1]])
            if rel[1] < 0.8 or rel[1] > far or abs(rel[0]) / rel[1] > 0.7:
                continue
            if reref_gap is not None:
                if r in seen_t and t - seen_t[r] > reref_gap:
                    nxt[0] += 1; rename[r] = nxt[0]
                seen_t[r] = t
            rr = rename.get(r, r)
            ps.append(make_pulse(rr, n, rel, rel[1], rng))
            world[rr] = w
        yield t, ps, world
