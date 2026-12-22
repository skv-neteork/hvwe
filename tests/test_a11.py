"""a11: земля плоскостью (наклон камеры), калибровка только при прогнозном выигрыше, шум глубины измеренный (вдоль луча),
одометрия OpenCV как второй источник позы."""
import math
import sys, os

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from hvwe.world_map import VectorMap
from hvwe.ego_motion import bearing_residual
from hvwe_adapters.sensors import essential_vo, StereoDepth, CameraInfo, ImuState, ImuGyroPose, Imu, Header, load_rig, camera, relative_pose
import test_a7 as T


def _ground_cloud(H=1.5, pitch_deg=6.0, noise=0.1, n=200, seed=0):
    r = np.random.default_rng(seed)
    g = r.random(n) < 0.5
    X = np.stack([r.uniform(-8, 8, n), np.where(g, -H, r.uniform(0.3, 6.0, n) - H), r.uniform(3, 40, n)], 1)
    a = math.radians(pitch_deg)                        # камера наклонена вниз: мир -> камера поворотом вокруг x
    Rx = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    P = X @ Rx.T
    P = P * (1 + r.normal(0, noise, n))[:, None]       # моно-глубина шумит вдоль луча
    P = P[P[:, 2] > 0.5]
    return P[:, [0, 2]], P[:, 1]


def test_a11_ground_plane_handles_pitch_and_reports_reason():
    for pitch in (0.0, 6.0, -4.0):
        m = VectorMap(); m.k_d = 0.1
        xz, y = _ground_cloud(pitch_deg=pitch)
        H, why = m.ground_height(xz, y)
        assert why is None and abs(H - 1.5) < 0.15, (pitch, H)
    m = VectorMap()
    H, why = m.ground_height(np.array([[0.0, 5.0]] * 20), np.full(20, 1.0))       # всё выше горизонта
    assert H is None and "ниже оси" in why
    assert m.ground_height(np.zeros((3, 2)), np.zeros(3))[1] is not None


def _calib_run(z_fn, frames=60, seed=0):
    m = VectorMap()
    r = np.random.default_rng(seed)
    for _ in range(frames):
        zt = r.uniform(2, 40, 60)
        zr = z_fn(zt) * (1 + r.normal(0, 0.05, 60))
        m._fit_calib(zr, zt * (1 + r.normal(0, 0.02, 60)), np.full(60, 0.03))
        m.k_d = 0.05
    return m


def test_a11_calibration_only_when_it_predicts_better():
    assert not _calib_run(lambda z: z).cal_on                        # честная (метрическая) глубина -> тождество
    assert _calib_run(lambda z: 1.0 / (1.25 / z + 0.01)).cal_on      # сжатие дальнего -> калибровка включается


def test_a11_essential_vo_recovers_yaw_and_metric_shift():
    r = np.random.default_rng(3)
    n = 150
    Pw = np.stack([r.uniform(-10, 10, n), r.uniform(-1.5, 4, n), r.uniform(4, 40, n)], 1)   # точки в системе прошлого кадра
    yaw, t = math.radians(2.0), np.array([0.05, 0.0, 0.14])                                 # камера: поворот и шаг вперёд
    Ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    Pc = (Pw - t) @ Ry                                   # prev = Ry cur + t  ->  cur = Ryᵀ (prev − t)
    f, cx, cy = 600.0, 640.0, 360.0
    px = lambda P: np.stack([f * P[:, 0] / P[:, 2] + cx, cy - f * P[:, 1] / P[:, 2]], 1) + r.normal(0, 0.3, (len(P), 2))
    pa, pb = px(Pw), px(Pc)
    pa[:, 1], pb[:, 1] = 2 * cy - pa[:, 1], 2 * cy - pb[:, 1]          # OpenCV: y вниз
    R2, t2 = essential_vo(pa, pb, (f, cx, cy), Pw[:, [0, 2]], Pc[:, [0, 2]])
    assert abs(math.atan2(R2[1, 0], R2[0, 0]) - (-yaw)) < 0.005 or abs(math.atan2(R2[1, 0], R2[0, 0]) - yaw) < 0.005
    assert np.linalg.norm(t2 - t[[0, 2]]) < 0.03, t2
    assert bearing_residual(R2, t2, Pw[:, [0, 2]], Pc[:, [0, 2]]) < 0.002


def test_a11_measured_depth_noise_keeps_parked_car_anchor():
    """Шум моно-глубины 15% по кадрам (как реальная метрическая модель): раньше всё «ехало» (опор 0, машина ~0.7 м/с).
    Шум положения вдоль луча — измеренная доля ошибки моно -> машина стоит и опора, HVWE лучше п.с. и не хуже «стоит»."""
    out = T.run_follow(True, noise=0.15)
    for o in out:
        assert o["car_anchor"] > 0.5 and o["car"] < 0.35 * o["cam"] and o["p_person"] < 0.2
    a, ov = out[0]["anchors"], out[0]["overall"]
    assert a["hvwe"] <= 1.03 * a["still"] and a["hvwe"] < a["cv"]
    assert ov["hvwe"] < ov["cv"] and ov["hvwe"] < ov["still"]


def test_a11_vo_pose_source_runs_and_agrees():
    out = T.run_follow(True, vo=True)                      # одометрия OpenCV как внешний источник позы (взвешивание с картой)
    for o in out:
        assert abs(o["cam"] - T.V_CAM) < 0.05 * T.V_CAM and o["car_anchor"] > 0.5
    assert out[0]["overall"]["hvwe"] < out[0]["overall"]["cv"]


def test_a11_stereo_depth_from_rig_extrinsics():
    """Стерео-пара из конфига стенда: база — из внешних параметров; плоскость на 8 м -> глубина 8 м."""
    rig = load_rig({"cameras": [
        {"name": "L", "source": "0", "width": 320, "height": 240, "K": [300, 0, 160, 0, 300, 120, 0, 0, 1]},
        {"name": "R", "source": "1", "width": 320, "height": 240, "K": [300, 0, 160, 0, 300, 120, 0, 0, 1],
         "T_rig_cam": [[1, 0, 0, 0.12], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}], "stereo": ["L", "R"]})
    L, R = camera(rig, "L"), camera(rig, "R")
    sd = StereoDepth(L["info"], R["info"], relative_pose(L["T"], R["T"]))
    assert abs(sd.baseline_m - 0.12) < 1e-9
    r = np.random.default_rng(0)
    tex = (r.random((240, 400)) * 255).astype(np.uint8)
    import cv2
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    d = 300 * 0.12 / 8.0                                   # 4.5 пикс
    left = tex[:, 40:360]
    M = np.float32([[1, 0, -d], [0, 1, 0]])                # правый: точка левее на d
    right = cv2.warpAffine(tex, M, (400, 240))[:, 40:360]
    rgb = lambda g: np.dstack([g] * 3)
    _, z = sd.prepare([rgb(left), rgb(right)])
    zc = z[60:180, 100:280]
    assert abs(np.median(zc[zc > 0]) - 8.0) < 0.4


def test_a11_imu_gravity_sets_ground_normal_and_gyro_rotation():
    st = ImuState()                                        # IMU совпадает с камерой (оптическая система: y вниз)
    a = math.radians(8.0)                                  # камера наклонена вниз на 8°: «вверх» в оптической системе
    up_opt = np.array([0.0, -math.cos(a), -math.sin(a)])  # смотрит вниз -> «вверх» отклонён назад
    for k in range(200):
        st.feed(Imu(Header(0.01 * k), np.array([0.0, 0.05, 0.0]), 9.81 * up_opt))
    m = VectorMap(); m.k_d = 0.1; m.up = st.up_core()
    xz, y = _ground_cloud(pitch_deg=8.0)
    H, why = m.ground_height(xz, y)
    assert why is None and abs(H - 1.5) < 0.15
    R2, t2 = ImuGyroPose(st).relative(None, None, None, 0.1)
    assert t2 is None and abs(math.atan2(R2[1, 0], R2[0, 0]) - (-0.05 * 1.99)) < 0.01
