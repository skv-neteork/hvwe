"""
Опознание по признакам (a13, eyes3). Подпись = вектор признаков (ReID-эмбеддинг, цвета верха/низа/обуви, волосы, тон кожи, сумка...).
Вес признака = насколько он РАЗЛИЧАЕТ объекты в этой сцене сейчас: дисперсия между объектами / дисперсия внутри объекта
(Фишер, пересчёт онлайн). Одинаковая форма команды -> малая дисперсия между игроками -> малый вес сама собой.
Ни один признак не ключ: расстояние — взвешенная сумма по всем.
"""
from typing import Dict, Optional

import numpy as np


class SignatureBank:
    def __init__(self, ema: float = 0.15, w_min: float = 0.02):
        self.ema, self.w_min = ema, w_min
        self.mean: Dict[int, np.ndarray] = {}
        self.var: Dict[int, np.ndarray] = {}
        self.n: Dict[int, int] = {}
        self._w = None

    def observe(self, ref: int, vec) -> None:
        if vec is None:
            return
        v = np.asarray(vec, dtype=np.float64).ravel()
        m = self.mean.get(ref)
        if m is None or m.shape != v.shape:
            self.mean[ref], self.var[ref], self.n[ref] = v.copy(), np.full_like(v, 0.01), 1
        else:
            a = max(self.ema, 1.0 / (self.n[ref] + 1))
            d = v - m
            self.mean[ref] = m + a * d
            self.var[ref] = (1 - a) * (self.var[ref] + a * d * d)
            self.n[ref] += 1
        self._w = None

    def forget(self, ref: int) -> None:
        for d in (self.mean, self.var, self.n):
            d.pop(ref, None)
        self._w = None

    def weights(self) -> Optional[np.ndarray]:
        if self._w is not None:
            return self._w
        refs = [r for r in self.mean if self.n[r] >= 2]
        if len(refs) < 2:
            return None
        dims = {self.mean[r].shape for r in refs}
        if len(dims) != 1:
            return None
        M = np.stack([self.mean[r] for r in refs])
        within = np.mean(np.stack([self.var[r] for r in refs]), 0) + 1e-4
        between = M.var(0)
        w = between / within
        w = w / max(float(w.max()), 1e-9)
        self._w = np.maximum(w, self.w_min)
        return self._w

    def distance(self, a, b) -> Optional[float]:
        """Нормированное расстояние ~ в сигмах внутриобъектного разброса (0 — тот же, >3 — точно другой). None — нечем сравнить."""
        if a is None or b is None:
            return None
        a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
        w = self.weights()
        if w is None or a.shape != w.shape or b.shape != w.shape:
            return None
        refs = [r for r in self.mean if self.n[r] >= 2]
        within = np.mean(np.stack([self.var[r] for r in refs]), 0) + 1e-4
        return float(np.sqrt(np.sum(w * (a - b) ** 2 / within) / np.sum(w)))
