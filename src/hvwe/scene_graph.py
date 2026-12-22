"""
Граф нитей сцены (v7.7.0a6). Объекты — узлы; нить между двумя объектами несёт расстояние в 3D (плоскость земли) и
отношение размеров. Расстояние между двумя объектами НЕ зависит от движения камеры: если нить сохраняет длину, объекты
неподвижны друг относительно друга. Самая большая взаимно-жёсткая группа нитей = неподвижный мир (опоры для собственного
движения); всё остальное движется относительно неё. Пара людей, идущих вместе с камерой, сама жёсткая (расстояние между ними
постоянно), но нить «человек-скамейка» растягивается — и скамейка с машинами перевешивает.
  ThreadGraph — нити, консолидация (устойчивые нити усиливаются; сила по паре КЛАССОВ хранится в SQLite, обратно совместимо),
                поиск жёсткого ядра.
  SizeModel   — масштаб из размеров: структура строится с точностью до масштаба (по глубине моно), известные/выученные размеры
                классов лишь фиксируют масштаб (глубина по размеру = фокус*реальная высота/высота в пикселях, смешивается с моно).
"""
import math
import sqlite3
from .world_history import enable_wal
from collections import deque
from typing import Dict, Iterable, Optional, Set, Tuple

import numpy as np

LINK_RIGID = 0.5          # нить считается жёсткой, если консолидированная сила >= порога
LINK_UNKNOWN = 0.4        # априор нити без истории (не связывает до появления свидетельства)

# слабые врождённые «задатки» размеров (высота ограничивающего прямоугольника, м); карточка Коры/опыт их заменяют
INNATE_HEIGHT = {"person": 1.7, "car": 1.5, "truck": 2.6, "bus": 3.0, "bicycle": 1.1, "motorcycle": 1.2, "bench": 0.9,
                 "dog": 0.55, "chair": 0.9, "umbrella": 0.9, "potted plant": 0.6}


class ThreadGraph:
    def __init__(self, path: Optional[str] = None, win: int = 15, min_samples: int = 6, rate: float = 0.15):
        self.win, self.min_samples, self.rate = win, min_samples, rate
        self.dist: Dict[Tuple[int, int], deque] = {}
        self.strength: Dict[Tuple[int, int], float] = {}
        self.ratio: Dict[Tuple[int, int], float] = {}                # отношение размеров (без масштаба)
        self.labels: Dict[int, str] = {}
        self.pair: Dict[Tuple[str, str], Tuple[float, int]] = {}      # консолидация по парам классов (между проходами/видео)
        self.path, self.db = path, None
        if path:
            self.db = sqlite3.connect(path, timeout=30.0)
            enable_wal(self.db)
            self.db.execute("CREATE TABLE IF NOT EXISTS thread_links (la TEXT, lb TEXT, strength REAL, n INTEGER, PRIMARY KEY (la, lb))")
            for la, lb, s, n in self.db.execute("SELECT la, lb, strength, n FROM thread_links"):
                self.pair[(la, lb)] = (s, n)

    @staticmethod
    def _key(a: int, b: int):
        return (a, b) if a < b else (b, a)

    def _pkey(self, a: int, b: int):
        la, lb = self.labels.get(a, ""), self.labels.get(b, "")
        return (la, lb) if la <= lb else (lb, la)

    def reset_scene(self):
        self.dist.clear(); self.strength.clear(); self.ratio.clear()

    def forget(self, ref: int):
        for k in [k for k in self.dist if ref in k]:
            self.dist.pop(k, None); self.strength.pop(k, None); self.ratio.pop(k, None)

    def update(self, t: float, pos: Dict[int, np.ndarray], labels: Dict[int, str], zs: Dict[int, float],
               sizes: Optional[Dict[int, float]] = None):
        """pos: положения в системе камеры (x, z). Обновляет длины нитей и их жёсткость (наклон расстояния во времени)."""
        self.labels.update(labels)
        refs = sorted(pos)
        for i, a in enumerate(refs):
            for b in refs[i + 1:]:
                k = (a, b)
                dq = self.dist.get(k)
                if dq is None:
                    dq = self.dist[k] = deque(maxlen=self.win)
                    self.strength[k] = self.pair.get(self._pkey(a, b), (LINK_UNKNOWN, 0))[0]
                dq.append((t, float(np.linalg.norm(pos[a] - pos[b]))))
                if sizes and sizes.get(a) and sizes.get(b):
                    r = sizes[a] / sizes[b]
                    self.ratio[k] = r if k not in self.ratio else 0.9 * self.ratio[k] + 0.1 * r
                if len(dq) < self.min_samples:
                    continue
                ts, ds = np.array([x[0] for x in dq]), np.array([x[1] for x in dq])
                tc = ts - ts.mean()
                sxx = float((tc ** 2).sum())
                if sxx < 1e-6:
                    continue
                slope = float((tc * (ds - ds.mean())).sum() / sxx)
                res = float(np.sqrt(max(0.0, ((ds - ds.mean() - slope * tc) ** 2).sum() / max(1, len(ds) - 2))))
                se = max(0.15, res) / math.sqrt(sxx)                   # ошибка наклона, м/с (пол 0.15 м на отсчёт)
                r = math.exp(-0.5 * (slope / (1.6 * se)) ** 2)
                self.strength[k] += self.rate * (r - self.strength[k])
        for k in [k for k in self.dist if k[0] not in pos and k[1] not in pos and len(self.dist[k]) and t - self.dist[k][-1][0] > 3.0]:
            self.dist.pop(k, None); self.strength.pop(k, None); self.ratio.pop(k, None)

    def s(self, a: int, b: int) -> float:
        return 1.0 if a == b else self.strength.get(self._key(a, b), LINK_UNKNOWN)

    def rigid_core(self, refs: Iterable[int], weight: Dict[int, float]) -> Tuple[Set[int], Dict[int, float]]:
        """Самая «весомая» взаимно-жёсткая группа: сумма весов узлов (живые узлы весят почти ноль). -> (ядро, членство 0..1)."""
        refs = list(refs)
        n = len(refs)
        if n < 2:
            return set(), {j: 0.0 for j in refs}
        S = np.array([[self.s(a, b) for b in refs] for a in refs])
        A = S >= LINK_RIGID
        np.fill_diagonal(A, False)
        w = np.array([weight.get(j, 1.0) for j in refs])
        best, best_sc = np.zeros(n, bool), 0.0
        for i in range(n):
            cand = A[i].copy(); cand[i] = True
            while cand.sum() > 1:
                idx = np.where(cand)[0]
                frac = A[np.ix_(idx, idx)].sum(1) / (len(idx) - 1)
                k = int(np.lexsort((-w[idx], frac))[0])          # самый слабосвязанный (при равенстве — самый лёгкий)
                if frac[k] >= 0.7:
                    break
                cand[idx[k]] = False
            if cand.sum() >= 2 and w[cand].sum() > best_sc:
                best, best_sc = cand.copy(), float(w[cand].sum())
        core = {refs[k] for k in np.where(best)[0]}
        mem = {refs[k]: (float(np.mean([S[k, m] for m in np.where(best)[0] if m != k])) if best[k] else 0.0) for k in range(n)}
        return core, mem

    def consolidate(self, min_len: int = 10):
        """Нити, которые держались, усиливают связь классов; растянувшиеся ослабляют (EMA 0.8/0.2). В БД — по парам классов."""
        for k, dq in self.dist.items():
            if len(dq) < min_len:
                continue
            pk = self._pkey(*k)
            s0, n0 = self.pair.get(pk, (LINK_UNKNOWN, 0))
            self.pair[pk] = (0.8 * s0 + 0.2 * self.strength[k], n0 + 1)
        if self.db is not None:
            for (la, lb), (s, n) in self.pair.items():
                self.db.execute("INSERT OR REPLACE INTO thread_links VALUES (?,?,?,?)", (la, lb, float(s), int(n)))
            self.db.commit()


class SizeModel:
    """Высота класса (м): врождённый слабый задаток / карточка Коры -> уточняется опытом (EMA). Уверенность растёт с числом наблюдений."""

    def __init__(self, props: Optional[Dict[str, dict]] = None):
        self.props = props if props is not None else {}
        self.n: Dict[str, int] = {}

    def height(self, label: str):
        h = self.props.get(label, {}).get("height_m")
        if h is None and label in INNATE_HEIGHT:
            h = INNATE_HEIGHT[label]
        return h

    def confidence(self, label: str) -> float:
        base = 0.5 if self.height(label) is not None else 0.0
        return base + 0.5 * self.n.get(label, 0) / (self.n.get(label, 0) + 50.0) if base or self.n.get(label) else 0.0

    def observe(self, label: str, h_est: float, rate: float = 0.02):
        h = self.height(label)
        if h is None:
            self.props.setdefault(label, {})["height_m"] = float(h_est)
        else:
            self.props.setdefault(label, {})["height_m"] = float((1 - rate) * h + rate * h_est)
        self.n[label] = self.n.get(label, 0) + 1
