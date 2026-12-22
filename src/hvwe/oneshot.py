"""oneshot — обучение с одного промаха и учёт неопределённости для планирования через воображение.
ProvisionalWorld хранит по клеткам трения среднее и неопределённость (непроверенные клетки — широкий априор), упругость борта и смещение
центра масс. После реальной попытки: diagnose() ищет точку расхождения воображаемой и наблюдённой траекторий; one-shot записывает
ПРЕДВАРИТЕЛЬНУЮ поправку (умеренная уверенность: σ увеличена вдвое) только для клеток, пройденных после расхождения; SPRT на следующих
наблюдениях подтверждает её или откатывает. sample() даёт выборки параметров для робастного планирования."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bayes_laws import HypothesisEvidence

SIG_MU, SIG_E = 0.078, 0.12          # шум измерения трения (по кадру) и упругости


@dataclass
class Provisional:
    prev: Tuple[float, float]
    est: Tuple[float, float]
    ev: HypothesisEvidence = field(default_factory=HypothesisEvidence)
    status: str = "pending"


def _fuse(m, s, meas, sig):
    p0, p1 = 1.0 / s ** 2, 1.0 / sig ** 2
    return (m * p0 + meas * p1) / (p0 + p1), 1.0 / math.sqrt(p0 + p1)


def com_from_tip(obs_pos: np.ndarray, side: int, table_z: float = 0.4, edge: float = 1.0) -> Optional[float]:
    """Смещение центра масс по моменту опрокидывания: на старте наклона ЦМ у края, значит c ≈ side*(edge - side*x_geom)."""
    z = obs_pos[:, 2]
    low = np.where(z < table_z + 0.045)[0]
    if len(low) == 0 or low[0] == 0:
        return None
    return float(side * (edge - side * obs_pos[low[0] - 1, 0]))


class ProvisionalWorld:
    def __init__(self, n: int = 10, cell_w: float = 0.2, x_min: float = -1.0, mu0: float = 0.30, mu_std0: float = 0.25,
                 e0: float = 0.20, e_std0: float = 0.30, c0: float = 0.0):
        self.n, self.cw, self.x0 = n, cell_w, x_min
        self.mu, self.mu_std = np.full(n, mu0), np.full(n, mu_std0)
        self.seen = np.zeros(n, int)
        self.e, self.e_std, self.c = e0, e_std0, c0
        self.prov: Dict[int, Provisional] = {}
        self.e_prov: Optional[Provisional] = None
        self.stats = {"one_shot": 0, "confirmed": 0, "rolled_back": 0}

    def cell(self, x: float) -> int:
        return min(self.n - 1, max(0, int((x - self.x0) / self.cw)))

    def unverified(self, max_seen: int = 0) -> List[int]:
        return [k for k in range(self.n) if self.seen[k] <= max_seen and self.mu_std[k] > 0.15]

    # --- диагностика расхождения
    def diagnose(self, pred: np.ndarray, obs: np.ndarray, thr: float = 0.05) -> Optional[dict]:
        d = np.linalg.norm(pred[:, :2] - obs[:, :2], axis=1)
        bad = np.where(d > thr)[0]
        if len(bad) == 0:
            return None
        k = int(bad[0])
        return {"frame": k, "cell": self.cell(float(obs[k, 0])), "cells_after": sorted({self.cell(float(x)) for x in obs[k:, 0]}),
                "gap": float(d[k:].max())}

    # --- обучение
    def update_regular(self, mu_m, bounces, skip: Sequence[int] = ()):
        for k, m in mu_m:
            if k in skip:
                continue
            self.mu[k], self.mu_std[k] = _fuse(self.mu[k], max(self.mu_std[k], 0.02), m, SIG_MU)
            self.seen[k] += 1
        for b in bounces:
            self.e, self.e_std = _fuse(self.e, max(self.e_std, 0.03), b, SIG_E)

    def _verify_one(self, pv: Provisional, ms: List[float], sig: float, tol_rel: float, tol_abs: float):
        if len(ms) < 3:
            return None
        se = sig / math.sqrt(len(ms))
        ok = abs(float(np.mean(ms)) - pv.est[0]) < tol_rel * pv.est[0] + tol_abs + 2.5 * se
        r = pv.ev.observe_support() if ok else pv.ev.observe_opportunity_miss()
        if r == "CONFIRMED":
            pv.status = "confirmed"
        elif r == "DEBUNKED":
            pv.status = "rejected"
        return pv.status

    def observe(self, mu_m, bounces, diag: Optional[dict], one_shot: bool = True) -> dict:
        """Одно реальное наблюдение: 1) SPRT по ранее записанным предварительным поправкам (откат при провале),
        2) новая предварительная поправка из этого прогона для клеток после точки расхождения, 3) остальное — обычное обновление."""
        by: Dict[int, List[float]] = {}
        for k, m in mu_m:
            by.setdefault(k, []).append(m)
        skip: List[int] = []
        for k, pv in list(self.prov.items()):
            if k in by:
                st = self._verify_one(pv, by[k], SIG_MU, 0.3, 0.03)
                if st == "confirmed":
                    self.stats["confirmed"] += 1
                    del self.prov[k]
                elif st == "rejected":
                    self.mu[k], self.mu_std[k] = pv.prev
                    self.stats["rolled_back"] += 1
                    del self.prov[k]
        if self.e_prov is not None and bounces:
            st = self._verify_one(self.e_prov, bounces, SIG_E, 0.3, 0.1)
            if st == "confirmed":
                self.stats["confirmed"] += 1
                self.e_prov = None
            elif st == "rejected":
                self.e, self.e_std = self.e_prov.prev
                self.stats["rolled_back"] += 1
                self.e_prov = None
        new = []
        if one_shot and diag is not None:
            for k, ms in by.items():
                if k in self.prov or k not in diag["cells_after"] or len(ms) < 2:
                    continue
                m, se = float(np.mean(ms)), SIG_MU / math.sqrt(len(ms))
                if abs(m - self.mu[k]) > max(0.04, 2.0 * se):
                    self.prov[k] = Provisional((float(self.mu[k]), float(self.mu_std[k])), (m, 2 * se))
                    self.mu[k], self.mu_std[k] = m, max(2 * se, 0.04)     # умеренная уверенность: σ вдвое шире
                    self.seen[k] += len(ms)
                    skip.append(k)
                    new.append(k)
            if bounces and self.e_prov is None:
                b = float(np.mean(bounces))
                if abs(b - self.e) > 0.15:
                    self.e_prov = Provisional((self.e, self.e_std), (b, 0.1))
                    self.e, self.e_std, bounces = b, 0.1, []
                    new.append("e")
            self.stats["one_shot"] += len(new)
        self.update_regular(mu_m, bounces, skip)
        return {"provisional": new}

    # --- неопределённость
    def sample(self, rng: np.random.Generator, k: int) -> List[Tuple[List[float], float]]:
        out = [(list(self.mu), float(self.e))]
        for _ in range(k - 1):
            mu = np.clip(self.mu + rng.normal(0, 1, self.n) * self.mu_std, 0.02, 1.0)
            out.append((list(mu), float(np.clip(self.e + rng.normal(0, 1) * self.e_std, 0.05, 0.95))))
        return out
