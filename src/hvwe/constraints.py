"""
Свойства объекта как ограничения ВНУТРИ его модели движения (a13): Калман + проекция на допустимое множество.
  project_state — после шага фильтра: статичный (уверенно) -> скорость 0; |v| <= vmax; |Δv| <= amax·dt; машина — без бокового
                  скольжения (неголономность, упрощённо). Наблюдение вне множества даёт ближайшее допустимое состояние.
  ModeIMM       — IMM-lite: 2–3 режима объекта (мяч: в руках / полёт / качение), вероятности по правдоподобию наблюдения.
  push_apart    — простое непроникновение: следы (круги на полу) не перекрываются. Стены — точка расширения (пока нет).
Положение и так на полу: состояние фильтра — (x, z) плоскости земли; высота объекта — от роста/позы (глаза).
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np


def project_state(kf, dt: float, phys: Optional[Tuple[float, float]], v_prev, static: bool = False, nonholonomic: bool = False,
                  heading: Optional[np.ndarray] = None) -> bool:
    """Проекция состояния kf.x = (x, z, vx, vz) на ограничения класса. True — пришлось поправить."""
    v = kf.x[2:4].copy()
    if static:
        kf.x[2:4] = 0.0
        return bool(np.any(v != 0.0))
    if nonholonomic and heading is not None and float(np.linalg.norm(v)) > 1.0:
        h = heading / max(float(np.linalg.norm(heading)), 1e-9)
        v = h * float(v @ h) + 0.2 * (v - h * float(v @ h))           # боковое скольжение почти запрещено
    if phys is not None:
        vmax, amax = phys
        if v_prev is not None and dt > 0:
            dv = v - np.asarray(v_prev, dtype=np.float64)
            n = float(np.linalg.norm(dv))
            if n > amax * dt:
                v = np.asarray(v_prev, dtype=np.float64) + dv * (amax * dt / n)
        s = float(np.linalg.norm(v))
        if s > vmax:
            v = v * (vmax / s)
    changed = bool(np.any(np.abs(v - kf.x[2:4]) > 1e-9))
    kf.x[2:4] = v
    return changed


class ModeIMM:
    """Режимы объекта и их вероятности: прогноз каждого режима против наблюдения (гауссово правдоподобие), липкие переходы."""
    def __init__(self, modes=("held", "flight", "rolling"), stay: float = 0.9):
        self.modes = tuple(modes)
        n = len(self.modes)
        self.p = np.full(n, 1.0 / n)
        self.T = np.full((n, n), (1.0 - stay) / max(1, n - 1))
        np.fill_diagonal(self.T, stay)

    def update(self, err: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
        """err: режим -> (ошибка прогноза м, сигма м); режим без прогноза (нет держателя) получает малое правдоподобие."""
        prior = self.T.T @ self.p
        lik = np.array([math.exp(-0.5 * (err[m][0] / err[m][1]) ** 2) / err[m][1] if m in err else 1e-3 for m in self.modes])
        post = prior * np.maximum(lik, 1e-12)
        self.p = post / post.sum()
        return self.probs()

    def probs(self) -> Dict[str, float]:
        return {m: float(x) for m, x in zip(self.modes, self.p)}

    def best(self) -> str:
        return self.modes[int(np.argmax(self.p))]


def push_apart(pos: Dict[int, np.ndarray], radius: Dict[int, float], iters: int = 2) -> Dict[int, np.ndarray]:
    """Следы на полу не перекрываются: пары ближе суммы радиусов раздвигаются поровну вдоль линии центров."""
    out = {k: np.asarray(v, dtype=np.float64).copy() for k, v in pos.items()}
    ks = list(out)
    for _ in range(iters):
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                d = out[b] - out[a]
                n = float(np.linalg.norm(d))
                m = radius.get(a, 0.25) + radius.get(b, 0.25)
                if 1e-6 < n < m:
                    s = 0.5 * (m - n) * d / n
                    out[a] -= s; out[b] += s
    return out
