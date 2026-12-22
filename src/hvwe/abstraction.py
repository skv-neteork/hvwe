"""abstraction — простое абстрактное мышление: правило «наблюдаемый признак поверхности/предмета -> параметр физики», обобщённое из
поправок конкретных мест и проверяемое SPRT. Правило не привязано к координатам, поэтому переносится на новое место (другой стол).
Признаки — наблюдаемые теги (wet/glossy/rough/plain, heavy-side), а не позиции. LLM даёт правилу имя (понятие)."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .bayes_laws import HypothesisEvidence


@dataclass
class SurfaceRule:
    tag: str
    value: float
    sigma: float
    name: str = ""
    ev: HypothesisEvidence = field(default_factory=HypothesisEvidence)
    status: str = "pending"      # pending | confirmed | rejected


def name_concept(tag: str, value: float, default: float = 0.30) -> str:
    """Заглушка LLM: даёт понятию имя (настоящая LLM привязала бы его к другим понятиям)."""
    kind = "скользкая" if value < 0.6 * default else ("цепкая/шершавая" if value > 1.4 * default else "обычная")
    return f"поверхность «{tag}» — {kind} (трение ≈{value:.2f})"


def induce_surface_rules(cells: Iterable[Tuple[str, float, float]], default: float = 0.30, min_cells: int = 2,
                         max_std: float = 0.06, min_dev: float = 0.08) -> List[SurfaceRule]:
    """cells: (тег, среднее трения клетки, std). Берутся только хорошо изученные клетки; правило — по тегу, если >=min_cells клеток
    согласны и значение заметно отличается от умолчания."""
    g: Dict[str, List[Tuple[float, float]]] = {}
    for tag, m, s in cells:
        if s <= max_std:
            g.setdefault(tag, []).append((m, s))
    out = []
    for tag, v in g.items():
        if len(v) < min_cells:
            continue
        w = [1.0 / max(s, 0.01) ** 2 for _, s in v]
        mean = sum(wi * m for wi, (m, _) in zip(w, v)) / sum(w)
        spread = math.sqrt(sum((m - mean) ** 2 for m, _ in v) / len(v))
        if abs(mean - default) >= min_dev and spread < 0.5 * abs(mean - default) + 0.03:
            out.append(SurfaceRule(tag, mean, max(0.04, spread), name_concept(tag, mean, default)))
    return out


class RuleBook:
    def __init__(self, rules: Iterable[SurfaceRule] = ()):
        self.rules: Dict[str, SurfaceRule] = {r.tag: r for r in rules}

    def predict(self, tag: str) -> Optional[Tuple[float, float]]:
        r = self.rules.get(tag)
        return (r.value, r.sigma) if r is not None and r.status != "rejected" else None

    def verify(self, tag: str, measurements: List[float]) -> Optional[str]:
        """Измерения трения в клетках с этим тегом; SPRT подтверждает/отвергает правило. Возвращает статус, если он изменился."""
        r = self.rules.get(tag)
        if r is None or r.status != "pending" or len(measurements) < 4:
            return None
        m = sum(measurements) / len(measurements)
        se = 0.078 / math.sqrt(len(measurements))
        ok = abs(m - r.value) < 0.3 * r.value + 0.03 + 2.5 * se
        res = r.ev.observe_support() if ok else r.ev.observe_opportunity_miss()
        if res == "CONFIRMED":
            r.status = "confirmed"
        elif res == "DEBUNKED":
            r.status = "rejected"
        return r.status if r.status != "pending" else None
