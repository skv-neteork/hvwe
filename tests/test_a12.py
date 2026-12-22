"""a12: высота камеры по плотной сетке карты глубины, внешняя поза (pose_input), разбор KITTI raw."""
import os, sys, math
import numpy as np
from hvwe.world_map import VectorMap
from hvwe.ego_motion import SceneStabilizer
from hvwe.contracts import SensoryPulse
from hvwe_adapters.vision_yolo_clip import BackgroundFlow

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_kitti as K


def _ground_depth(h=120, w=160, f=100.0, H=1.5, pitch_deg=0.0, wall=25.0):
    """Плоская земля под камерой высоты H с наклоном вниз pitch; выше горизонта — стена на дальности wall."""
    th = math.radians(pitch_deg)
    n = np.array([0.0, math.cos(th), -math.sin(th)])          # «вверх» мира в осях камеры
    v, u = np.mgrid[0:h, 0:w].astype(float)
    d = np.stack([(u - w / 2) / f, (h / 2 - v) / f, np.ones_like(u)], -1)
    nd = d @ n
    z = np.where(nd < -1e-6, -H / np.minimum(nd, -1e-6), wall)
    return np.minimum(z, wall).astype(np.float32)


def test_dense_ground_measures_height_with_pitch_and_objects():
    for pitch in (0.0, 8.0):
        D = _ground_depth(pitch_deg=pitch)
        mask = np.full(D.shape, 255, np.uint8)
        mask[50:120, 60:110] = 0                                # большая рамка человека закрывает низ кадра
        P = BackgroundFlow.ground_samples(D, mask, 100.0, 80.0)
        H, why = VectorMap().ground_height(P)
        assert why is None and abs(H - 1.5) < 0.08, (pitch, H, why)


def test_ground_reasons_are_truthful():
    m = VectorMap()
    assert m.ground_height(np.zeros((3, 3)))[1].startswith("меньше 8 точек с глубиной")
    up = np.c_[np.linspace(-2, 2, 20), np.full(20, 1.0), np.linspace(3, 9, 20)]   # все выше оси камеры
    assert m.ground_height(up)[1] == "меньше 8 точек ниже оси камеры"
    m.ground_scale(np.zeros((3, 3)))
    assert "в 1 из 1 кадров" in m.summary()["cam_height_why"]


def test_pose_input_replaces_map_registration():
    st = SceneStabilizer()
    c, s = math.cos(0.3), math.sin(0.3)
    for k in range(3):
        R, T = np.array([[c, -s], [s, c]]), np.array([1.0 + k, 2.0])
        st.pose_input = (R, T)
        p = SensoryPulse(source_type_id=4, external_ref=1, timestamp=0.1 * k, coords=np.array([0.0, 0.0, 5.0], np.float32), name="car")
        st.process([p], 0.1 * k)
        assert np.allclose(st.R, R) and np.allclose(st.T, T)
        assert np.allclose(st.info[1]["comp"], R @ np.array([0.0, 5.0]) + T)


def test_kitti_pose_convention_and_tracklets(tmp_path):
    north = np.eye(4); north[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])     # оси камеры: x восток, y вниз, z север
    R2, T2 = K.cam_pose_2d(north, np.eye(4), np.zeros(2))
    assert np.allclose(R2, np.eye(2)) and np.allclose(T2, 0)
    east = np.eye(4); east[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])      # x юг, z восток
    R2, _ = K.cam_pose_2d(east, np.eye(4), np.zeros(2))
    assert np.allclose(R2, [[0, 1], [-1, 0]])
    xml = ("<boost_serialization><tracklets><count>1</count><item><objectType>Car</objectType><h>1.5</h><w>1.6</w><l>4</l>"
           "<first_frame>2</first_frame><poses><count>1</count><item><tx>10</tx><ty>1</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry>"
           "<rz>0.1</rz></item></poses></item></tracklets></boost_serialization>")
    f = tmp_path / "t.xml"; f.write_text(xml)
    fr, n = K.load_tracklets(str(f))
    assert n == 1 and list(fr) == [2]
    tid, typ, c, hwl, rz = fr[2][0]
    assert typ == "Car" and abs(c[2] - (-1.7 + 0.75)) < 1e-9 and hwl == (1.5, 1.6, 4.0) and rz == 0.1
    ts = tmp_path / "ts.txt"; ts.write_text("2011-09-26 13:04:32.345808896\n2011-09-26 13:04:32.449188864\n")
    assert np.allclose(K.load_timestamps(str(ts)), [0.0, 0.10338], atol=1e-4)
