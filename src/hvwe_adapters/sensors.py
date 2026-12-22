"""
a11: входной слой, не зависящий от железа. Ядро (карта, объекты, якоря, прогноз) получает только стандартные измерения
с меткой времени и неопределённостью; откуда они — файл, камера, стерео, IMU, ROS 2 — решает этот модуль и файл конфигурации
стенда (rig). Сообщения повторяют смысл ROS 2: sensor_msgs/Image + CameraInfo, sensor_msgs/Imu,
geometry_msgs/PoseWithCovarianceStamped (rclpy не нужен; мост — sensors_ros2.py).

Системы координат: камеры и IMU в конфиге — как в ROS (оптическая система камеры: x вправо, y вниз, z вперёд; внешние
параметры T_rig_<датчик> — 4x4, датчик -> стенд). Внутри ядра система камеры x вправо, y вверх, z вперёд (y меняет знак).

Источники кадров: путь к файлу, номер устройства OpenCV ("0") или URL (rtsp://, http://) — cv2.VideoCapture.
Глубина: моно-модель (DepthProvider) или стерео (OpenCV StereoSGBM, база — из внешних параметров пары).
Поза: карта (ядро) + любые внешние источники с методом relative(bg, prev_xz, cur_xz, dt) -> (R 2x2, t | None):
визуальная одометрия OpenCV, гироскоп IMU (только поворот), позже VIO / колёсная одометрия / ROS odom.
"""
import json
import math
import time
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import numpy as np


# ---------- сообщения (смысл ROS 2)
@dataclass
class Header:
    stamp: float                      # секунды
    frame_id: str = ""


@dataclass
class CameraInfo:                     # sensor_msgs/CameraInfo (K, D; модель plumb_bob)
    width: int
    height: int
    K: np.ndarray                     # 3x3
    D: np.ndarray = field(default_factory=lambda: np.zeros(5))
    frame_id: str = ""

    @property
    def fx(self):
        return float(self.K[0, 0])

    @staticmethod
    def from_dict(d, width=None, height=None):
        w, h = int(d.get("width", width or 0)), int(d.get("height", height or 0))
        if "K" in d:
            K = np.asarray(d["K"], float).reshape(3, 3)
        else:                         # без калибровки: фокус из горизонтального угла обзора (по умолчанию 60°), центр — середина
            f = d.get("fx") or (0.5 * w / math.tan(math.radians(d.get("hfov_deg", 60.0)) / 2.0) if w else 600.0)
            K = np.array([[f, 0, d.get("cx", w / 2.0)], [0, d.get("fy", f), d.get("cy", h / 2.0)], [0, 0, 1.0]])
        return CameraInfo(w, h, K, np.asarray(d.get("D", np.zeros(5)), float), d.get("name", ""))


@dataclass
class Image:                          # sensor_msgs/Image (RGB, HxWx3 uint8) + его CameraInfo
    header: Header
    data: np.ndarray
    info: Optional[CameraInfo] = None


@dataclass
class Imu:                            # sensor_msgs/Imu (без ориентации: гироскоп рад/с, акселерометр м/с², в системе IMU)
    header: Header
    angular_velocity: np.ndarray
    linear_acceleration: np.ndarray


@dataclass
class PoseWithCovarianceStamped:      # geometry_msgs/PoseWithCovarianceStamped (на плоскости земли: x, z, рыскание)
    header: Header
    R: np.ndarray                     # 2x2
    T: np.ndarray                     # (2,)
    covariance: np.ndarray = field(default_factory=lambda: np.diag([1e-2, 1e-2, 1e-3]))


# ---------- конфигурация стенда
def load_rig(path_or_dict):
    """JSON: {"cameras": [{"name", "source", "width", "height", "K" | "fx"/"hfov_deg", "D", "T_rig_cam" (4x4)}],
    "stereo": ["left", "right"] (необязательно), "imu": {"source": "file.csv", "T_rig_imu": 4x4} (необязательно)}.
    База стерео — из внешних параметров (расстояние между камерами), не задаётся руками."""
    rig = path_or_dict if isinstance(path_or_dict, dict) else json.load(open(path_or_dict, encoding="utf-8"))
    for c in rig.get("cameras", []):
        c["info"] = CameraInfo.from_dict(c)
        c["T"] = np.asarray(c.get("T_rig_cam", np.eye(4)), float).reshape(4, 4)
    if rig.get("imu"):
        rig["imu"]["T"] = np.asarray(rig["imu"].get("T_rig_imu", np.eye(4)), float).reshape(4, 4)
    return rig


def camera(rig, name):
    return next(c for c in rig["cameras"] if c["name"] == name)


def relative_pose(T_rig_a, T_rig_b):
    """T_b_a: точка в системе a -> в системе b."""
    return np.linalg.inv(T_rig_b) @ T_rig_a


# ---------- источники кадров
class OpenCVSource:
    """Файл, номер устройства или URL потока. Файл — время по номеру кадра (с прореживанием до sample_fps); живой поток —
    по часам, кадры, не успевшие обработаться, пропускаются (всегда свежий)."""
    def __init__(self, uri, info: Optional[CameraInfo] = None, sample_fps: Optional[float] = None, max_sec: Optional[float] = None, name="cam0"):
        import cv2
        self.cv2, self.name, self.info, self.max_sec = cv2, name, info, max_sec
        self.live = str(uri).isdigit() or "://" in str(uri)
        self.cap = cv2.VideoCapture(int(uri) if str(uri).isdigit() else uri)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Не удалось открыть источник кадров: {uri}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.step = 1 if (self.live or not sample_fps) else max(1, int(round(self.fps / sample_fps)))
        self.idx, self.t0 = 0, time.monotonic()

    def read(self) -> Optional[Image]:
        while True:
            ok, bgr = self.cap.read()
            if not ok:
                return None
            t = (time.monotonic() - self.t0) if self.live else self.idx / self.fps
            self.idx += 1
            if self.max_sec is not None and t > self.max_sec:
                return None
            if self.live or (self.idx - 1) % self.step == 0:
                rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
                info = self.info or CameraInfo.from_dict({}, rgb.shape[1], rgb.shape[0])
                return Image(Header(t, self.name), rgb, info)

    def close(self):
        self.cap.release()


class FrameSet:
    """N камер одного стенда -> на каждом шаге список Image (по одному с каждой), время — первой камеры."""
    def __init__(self, sources: List[OpenCVSource]):
        self.sources = sources

    def __iter__(self) -> Iterator[List[Image]]:
        try:
            while True:
                ims = [s.read() for s in self.sources]
                if any(i is None for i in ims):
                    return
                yield ims
        finally:
            for s in self.sources:
                s.close()


# ---------- глубина
class StereoDepth:
    """Стерео-пара -> карта глубины (м) в ректифицированной левой камере: OpenCV stereoRectify + StereoSGBM, z = f·B/d.
    Отдаёт и ректифицированное левое изображение (детектор и поток точек работают в той же геометрии). Интерфейс как у
    DepthProvider: prepare(images) -> (rgb, глубина), focal_px, metric, sample_box_depth, pixel_to_3d."""
    metric = True

    def __init__(self, left: CameraInfo, right: CameraInfo, T_right_left: np.ndarray, num_disp: int = 128, block: int = 5):
        import cv2
        self.cv2 = cv2
        size = (left.width, left.height)
        R, t = np.ascontiguousarray(T_right_left[:3, :3], np.float64), np.asarray(T_right_left[:3, 3], np.float64).reshape(3, 1)
        D1, D2 = np.asarray(left.D, np.float64).reshape(1, -1), np.asarray(right.D, np.float64).reshape(1, -1)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(np.asarray(left.K, np.float64), D1, np.asarray(right.K, np.float64), D2, size, R, t, alpha=0)
        self.maps = (cv2.initUndistortRectifyMap(np.asarray(left.K, np.float64), D1, R1, P1, size, cv2.CV_32FC1),
                     cv2.initUndistortRectifyMap(np.asarray(right.K, np.float64), D2, R2, P2, size, cv2.CV_32FC1))
        self.focal_px, self.baseline_m = float(P1[0, 0]), float(np.linalg.norm(t))
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                          P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2, uniquenessRatio=10)

    def prepare(self, images):
        cv2 = self.cv2
        l, r = (np.asarray(getattr(i, "data", i)) for i in images[:2])
        lr = cv2.remap(l, self.maps[0][0], self.maps[0][1], cv2.INTER_LINEAR)
        rr = cv2.remap(r, self.maps[1][0], self.maps[1][1], cv2.INTER_LINEAR)
        d = self.sgbm.compute(cv2.cvtColor(lr, cv2.COLOR_RGB2GRAY), cv2.cvtColor(rr, cv2.COLOR_RGB2GRAY)).astype(np.float32) / 16.0
        z = np.where(d > 0.5, self.focal_px * self.baseline_m / np.maximum(d, 0.5), 0.0)   # 0 — нет глубины (окклюзия/текстура)
        return lr, z.astype(np.float32)

    def get_depth_map(self, frames, anchors=None):
        return self.prepare(frames)[1]

    @staticmethod
    def sample_box_depth(depth_map, xyxy):
        h, w = depth_map.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
        p = depth_map[max(0, y1):max(1, min(h, y2)), max(0, x1):max(1, min(w, x2))]
        p = p[p > 0]
        return float(np.median(p)) if p.size else 3.0

    def pixel_to_3d(self, u, v, z, w, h):
        return np.array([(u - w / 2.0) * z / self.focal_px, (h / 2.0 - v) * z / self.focal_px, z], dtype=np.float32)


# ---------- источники позы (внешние для ядра; ядро взвешивает их с картой по невязке направлений)
class OpenCVVO:
    """Визуальная одометрия: пиксели точек фона -> существенная матрица (RANSAC) -> поворот и направление сдвига; величина
    сдвига — по глубине тех же точек (метры моно/стерео, масштаб карты)."""
    name = "одометрия OpenCV"

    def relative(self, bg, prev_xz, cur_xz, dt):
        if len(bg) < 8 or bg[5] is None:
            return None
        return essential_vo(bg[5], bg[6], bg[7], prev_xz, cur_xz)


class ImuState:
    """IMU -> направление «вверх» в системе камеры (по среднему ускорению: в покое акселерометр показывает +g вверх) и
    поворот камеры между кадрами (интеграл гироскопа). Внешние параметры — T_cam_imu из конфига."""
    def __init__(self, T_cam_imu=np.eye(4)):
        self.Rci = np.asarray(T_cam_imu, float)[:3, :3]
        self.g, self.t_last, self.rot = None, None, np.eye(3)

    def feed(self, m: Imu):
        a = self.Rci @ np.asarray(m.linear_acceleration, float)
        self.g = a if self.g is None else 0.98 * self.g + 0.02 * a      # медленный фильтр: ускорения стенда усредняются
        if self.t_last is not None and m.header.stamp > self.t_last:
            import cv2
            Rk, _ = cv2.Rodrigues((self.Rci @ np.asarray(m.angular_velocity, float)) * (m.header.stamp - self.t_last))
            self.rot = self.rot @ Rk                                    # R_prev_cur (оптическая система)
        self.t_last = m.header.stamp

    def up_core(self):
        """Единичный «вверх» в системе ядра (x вправо, y вверх, z вперёд) или None."""
        if self.g is None or np.linalg.norm(self.g) < 1e-6:
            return None
        u = self.g / np.linalg.norm(self.g)
        return np.array([u[0], -u[1], u[2]])

    def take_rotation(self):
        R, self.rot = self.rot, np.eye(3)
        return R


class ImuGyroPose:
    """Поворот между кадрами по гироскопу (сдвиг — от карты): источник только поворота."""
    name = "гироскоп IMU"

    def __init__(self, state: ImuState):
        self.state = state

    def relative(self, bg, prev_xz, cur_xz, dt):
        R = self.state.take_rotation()
        return _rot2(math.atan2(R[2, 0], R[0, 0])), None


def read_imu_csv(path, frame_id="imu") -> Iterator[Imu]:
    """CSV: t, ax, ay, az, gx, gy, gz (с, м/с², рад/с) — запись IMU; живой IMU подключается так же — генератором Imu."""
    for row in np.atleast_2d(np.loadtxt(path, delimiter=",", comments="#")):
        yield Imu(Header(float(row[0]), frame_id), row[4:7], row[1:4])


def _rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def essential_vo(pa, pb, K, prev_xz, cur_xz):
    """Пиксели прошлый/текущий кадр -> существенная матрица (RANSAC) -> поворот и НАПРАВЛЕНИЕ сдвига; величина — по глубине
    прошлого кадра и направлению в текущем. -> (R 2x2, t (2,)) в модели prev = R cur + t (как background_ego) или None."""
    import cv2
    pa, pb = np.asarray(pa, np.float64).reshape(-1, 2), np.asarray(pb, np.float64).reshape(-1, 2)
    if len(pa) < 8:
        return None
    f, cx, cy = (float(x) for x in K)
    Km = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    E, m = cv2.findEssentialMat(pa, pb, Km, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None or E.shape != (3, 3):
        return None
    _, R3, t3, m2 = cv2.recoverPose(E, pa, pb, Km, mask=m)
    inl = m2.ravel() > 0
    if inl.sum() < 8:
        return None
    Rp, tp = R3.T, (-R3.T @ t3).ravel()                  # OpenCV: x_cur = R x_prev + t  ->  prev = Rᵀ cur − Rᵀ t
    R2 = _rot2(math.atan2(Rp[2, 0], Rp[0, 0]))         # блок (x, z) поворота вокруг вертикали
    d = np.array([tp[0], tp[2]])
    if float(d @ d) < 1e-8:
        return R2, np.zeros(2)
    # величина: Rᵀ(a − s d) ∥ луч b -> s = (b × Rᵀa)/(b × Rᵀd) по точке; взвешенная медиана, вес (b × Rᵀd)²
    a, b = np.asarray(prev_xz, float)[inl], np.asarray(cur_xz, float)[inl]
    cr = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    bd = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    c = cr(bd, np.tile(d @ R2, (len(bd), 1)))
    ok = np.abs(c) > 1e-9
    if ok.sum() < 5:
        return None
    si = cr(bd, a @ R2)[ok] / c[ok]
    w = c[ok] ** 2
    o = np.argsort(si); cw = np.cumsum(w[o])
    s = float(si[o][np.searchsorted(cw, 0.5 * cw[-1])])
    return R2, s * d
