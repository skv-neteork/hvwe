import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

@dataclass(slots=True)
class PolarUncertainty:
    """Ошибка сенсора в его родных координатах (сферических для слуха/радара или декартовых для камеры)."""
    mode: str = "cartesian"  # "cartesian" (sx, sy, sz) или "spherical" (s_azim_rad, s_elev_rad, s_range_m)
    sigma: Tuple[float, float, float] = (0.15, 0.15, 0.25)

    def to_cartesian_cov(self, local_coords: np.ndarray) -> np.ndarray:
        """
        Переводит родную ошибку в 3x3 декартову ковариационную матрицу Sigma_xyz.
        Для сферического слуха строит точный Якобиан дуги ("банана") ошибки:
        x = r * cos(el) * sin(az), y = r * sin(el), z = r * cos(el) * cos(az).
        """
        s0, s1, s2 = float(self.sigma[0]), float(self.sigma[1]), float(self.sigma[2])
        if self.mode != "spherical":
            return np.diag(np.array(list((s0 * s0, s1 * s1, s2 * s2)), dtype=np.float32))

        x, y, z = float(local_coords[0]), float(local_coords[1]), float(local_coords[2])
        r_xz = max(1e-3, float(np.hypot(x, z)))
        r = max(1e-3, float(np.hypot(r_xz, y)))

        sin_az, cos_az = x / r_xz, z / r_xz
        sin_el, cos_el = y / r, r_xz / r

        # Матрица Якоби J = d(x, y, z) / d(az, el, r)
        J = np.array(list((
            list(( r * cos_el * cos_az, -r * sin_el * sin_az, cos_el * sin_az)),
            list(( 0.0,                  r * cos_el,          sin_el)),
            list((-r * cos_el * sin_az, -r * sin_el * cos_az, cos_el * cos_az)),
        )), dtype=np.float32)

        cov_sph = np.diag(np.array(list((s0 * s0, s1 * s1, s2 * s2)), dtype=np.float32))
        return (J @ cov_sph @ J.T).astype(np.float32)

@dataclass(slots=True)
class SensoryPulse:
    """Единый контракт импульса от любого внешнего органа чувств к Правому полушарию."""
    source_type_id: int
    external_ref: int
    timestamp: float
    coords: np.ndarray
    velocity: Optional[np.ndarray] = None
    essence_vector: Optional[np.ndarray] = None
    confidence: float = 0.90
    frame_id: str = "ego"       # "ego" (относительно головы/камеры) или "world" (глобальные)
    modality: str = "vision"    # "vision" | "audio" | "text" | "proprio"
    uncertainty: PolarUncertainty = field(default_factory=PolarUncertainty)
    space_id: int = 1
    blueprint_id: Optional[int] = None
    half_extents: Optional[np.ndarray] = None
    mass: Optional[float] = None
    state_code: int = 1
    name: Optional[str] = None
    pulse_id: int = 0
    props: Optional[np.ndarray] = None  # [r,g,b,hardness,fragility,restitution,thermal,solidity]
    is_agent: Optional[bool] = None
    predicted: int = 0         # 0 наблюдение; 1 прогноз (должен быть виден, не найден); 2 прогноз, объект вне поля зрения (ушёл из-за своего движения)

    def to_world_coords_and_cov(self, ego_pos: Optional[np.ndarray] = None,
                                ego_yaw_rad: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        c_local = np.asarray(self.coords, dtype=np.float32)
        cov_local = self.uncertainty.to_cartesian_cov(c_local)
        if self.frame_id == "world":
            return c_local.copy(), cov_local

        cy, sy = float(np.cos(ego_yaw_rad)), float(np.sin(ego_yaw_rad))
        R = np.array(list((
            list(( cy, 0.0, sy)),
            list((0.0, 1.0, 0.0)),
            list((-sy, 0.0, cy)),
        )), dtype=np.float32)
        offset = np.asarray(ego_pos, dtype=np.float32) if ego_pos is not None else np.zeros(3, dtype=np.float32)
        c_world = (R @ c_local) + offset
        cov_world = (R @ cov_local @ R.T).astype(np.float32)
        return c_world, cov_world

    def sensor_weight(self) -> float:
        """Вес достоверности наблюдения (0..1) с учётом confidence и следа ковариации."""
        cov = self.uncertainty.to_cartesian_cov(np.asarray(self.coords, dtype=np.float32))
        trace_var = float(np.trace(cov))
        return float(np.clip(self.confidence / (1.0 + 0.5 * trace_var), 0.05, 1.0))

class BaseAdapter(ABC):
    """Абстрактный базовый класс для всех подключаемых органов чувств (зрение, слух, текст)."""
    modality: str = "unknown"
    source_type_id: int = 0

    @abstractmethod
    def poll(self, raw_input: Any, timestamp: float) -> List[SensoryPulse]:
        """Преобразует сырой сигнал сенсора в список стандартизированных SensoryPulse."""
        raise NotImplementedError


# a13: нисходящий канал ядро -> глаза (симметрично callosum_v2.send_up). Ядро решает, что ему не хватает
# (важность × время жизни × неопределённость), глаза обслуживают запросы в пределах бюджета кадра.
EYE_REQUEST_KINDS = ("GEOMETRY", "LOOK_FOR", "DETAIL")


@dataclass(slots=True)
class EyeRequest:
    kind: str                                  # GEOMETRY — пол/углы/ориентиры; LOOK_FOR — найди объект у прогноза; DETAIL — уровень 2/3
    priority: float                            # важность × время жизни × неопределённость
    ref: Optional[int] = None                  # о каком объекте (LOOK_FOR, DETAIL)
    label: str = ""
    xz: Optional[Tuple[float, float]] = None   # прогноз положения в мире (LOOK_FOR)
    radius: float = 0.0                        # где искать, м (растёт с неопределённостью)
    level: int = 0                             # DETAIL: 2 — подпись/рост/цвета, 3 — статистика движения, текст, VLM
    t: float = 0.0
    reason: str = ""


class EyeRequestQueue:
    """Очередь запросов: один запрос на (вид, объект), выдача по приоритету в пределах бюджета; счётчики по видам."""
    def __init__(self):
        self.items: Dict[Tuple[str, Optional[int]], EyeRequest] = {}
        self.issued: Dict[str, int] = {k: 0 for k in EYE_REQUEST_KINDS}
        self.served: Dict[str, int] = {k: 0 for k in EYE_REQUEST_KINDS}

    def push(self, req: EyeRequest) -> None:
        key = (req.kind, req.ref)
        old = self.items.get(key)
        if old is None:
            self.issued[req.kind] = self.issued.get(req.kind, 0) + 1
        if old is None or req.priority >= old.priority:
            self.items[key] = req

    def pop(self, budget: int) -> List[EyeRequest]:
        out = sorted(self.items.values(), key=lambda r: -r.priority)[:max(0, int(budget))]
        for r in out:
            self.items.pop((r.kind, r.ref), None)
            self.served[r.kind] = self.served.get(r.kind, 0) + 1
        return out

    def drop_stale(self, t: float, max_age: float = 1.0) -> None:
        for k in [k for k, r in self.items.items() if t - r.t > max_age]:
            self.items.pop(k)
