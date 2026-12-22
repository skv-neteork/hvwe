"""a8: векторная карта-трафарет, поза камеры по карте (кадр -> карта), неподвижность ориентиров — из своей согласованности."""
import math
import numpy as np
from hvwe.world_map import VectorMap
from hvwe.ego_motion import SceneStabilizer
from followcam import scene


def _cam(W, c, yaw):
    d = W - c
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.stack([cy * d[:, 0] - sy * d[:, 1], sy * d[:, 0] + cy * d[:, 1]], 1)


def test_vector_map_registration_no_drift_and_staticness():
    rng = np.random.default_rng(0)
    W = np.stack([rng.uniform(-8, 8, 300), rng.uniform(3, 60, 300)], 1)          # неподвижные точки
    mover0 = np.stack([rng.uniform(-2, 2, 30), rng.uniform(4, 12, 30)], 1)      # 30 точек идут вперёд 1.0 м/с
    m, R, T, dt = VectorMap(), np.eye(2), np.zeros(2), 0.1
    for i in range(80):
        c, yaw = np.array([0.02 * math.sin(i * 0.5), 1.4 * i * dt]), 0.1 * math.sin(i * 0.05)
        Wv = np.vstack([W, mover0 + [0.0, 1.0 * i * dt]])
        ids = np.arange(len(Wv))
        cur = _cam(Wv, c, yaw)
        vis = (cur[:, 1] > 1.0) & (cur[:, 1] < 25) & (np.abs(cur[:, 0]) < 0.7 * cur[:, 1])
        cur = cur[vis] * (1 + rng.normal(0, 0.04, (int(vis.sum()), 1)))            # шум моно-глубины 4%
        ids = ids[vis]
        if i:
            r = m.register(R, T, dt, ids, cur, t=i * dt)
            assert r is not None
            R, T, ok = r[0], r[1], r[2]
        else:
            R, T = np.eye(2), c.copy()
        m.update(R, T, ids, cur, i * dt, trust=True)
    assert np.linalg.norm(T - c) < 0.03 * c[1]                                  # без накопления дрейфа (< 3% пути)
    assert abs(math.atan2(R[1, 0], R[0, 0]) + yaw) < 0.02                      # R: камера -> мир = поворот на -yaw
    lo_static = m.lo[[m.row[k] for k in range(300) if k in m.row]]
    lo_move = m.lo[[m.row[k] for k in range(300, 330) if k in m.row]]
    assert np.median(lo_static) > 2 and np.median(lo_move) < 0                 # согласные набрали «стоит», идущие — нет
    assert m.W.shape[1] == 2 and m.C.shape[1:] == (2, 2)                       # карта векторная: точки + ковариации
    assert len(m.ids) <= 8 * max(m.per_frame, 20)                              # размер ограничен
    assert 0.01 < m.k_d < 0.1                                                  # доля шума глубины оценена по данным (~0.04)


def test_without_point_ids_falls_back_to_frame_to_frame():
    s = SceneStabilizer()
    for t, pl, w in scene(4.0, seed=2, follow=True, runner=False, oncoming=False, passing=False):
        s.process(pl, t, bg=None if pl.bg is None else pl.bg[:3])
    st = s.summary()
    assert "map_size" not in st and st["share_ego_from_bg"] > 0.5 and abs(st["cam_speed"] - 1.4) < 0.3


def test_map_mode_summary_and_ahead_pose():
    s = SceneStabilizer()
    for t, pl, w in scene(4.0, seed=3, follow=True, runner=False, oncoming=False, passing=False):
        s.process(pl, t, bg=pl.bg)
    st = s.summary()
    assert st["map_size"] > 50 and st["map_confirmed_share"] > 0.8 and st["map_static_share"] > 0.3
    R2, T2 = s.map.ahead(s.R, s.T, 0.25)                                        # мир впереди камеры на 250 мс
    assert 0.25 < T2[1] - s.T[1] < 0.45


def test_a9_triangulation_recovers_shape_under_mono_compression():
    from followcam import _bg_world, cam_pos
    s = SceneStabilizer()
    bgw = _bg_world(0)
    for t, pl, w in scene(8.0, seed=0, follow=True, runner=False, oncoming=False, passing=False, mono=True):
        s.process(pl, t, bg=pl.bg)
    m, c = s.map, cam_pos(t)
    k = s.T[1] / c[1]                                               # масштаб карты (калибровочный)
    rat = [(np.linalg.norm(bgw[i] - c), np.linalg.norm(m.W[j] - s.T) / np.linalg.norm(bgw[i] - c)) for i, j in m.row.items()
           if i < 900000 and m.tri[j] and m.lo[j] > 1]
    near = [r for d, r in rat if d < 10]; far = [r for d, r in rat if d >= 10]
    assert len(rat) > 50 and len(near) > 5 and len(far) > 5
    assert abs(np.median(near) / k - 1) < 0.15 and abs(np.median(far) / k - 1) < 0.15   # форма верна: ближние и дальние в одном масштабе
    st = s.summary()
    assert st["map_tri_share"] > 0.5 and st["map_median_depth"] > 0


def test_a10_known_camera_height_gives_true_scale():
    """a10: моно с ошибкой масштаба (обратная глубина ×0.8 + сдвиг); заданная высота камеры над землёй (1.5 м) -> мир в метрах."""
    import followcam as F
    s = SceneStabilizer()
    s.map.H0, s.map.H_fixed = F.CAM_H, True
    T2 = None
    for t, pl, w in scene(12.0, seed=0, follow=True, runner=False, oncoming=False, passing=False, mono="inv"):
        s.process(pl, t, bg=pl.bg)
        if abs(t - 2.0) < 1e-6:
            T2 = s.T.copy()
    assert abs(np.linalg.norm(s.T - T2) / (t - 2.0) - F.V_CAM) < 0.1 * F.V_CAM
    assert s.map.H_now is not None and abs(s.map.H_now / F.CAM_H - 1) < 0.1
