"""Сценарии с эталоном от независимого физдвижка (PyBullet).

Каждый сценарий: параметры -> (вопрос для LLM, эталон из PyBullet, сцена для HVWE).
Эталон НЕ считается формулами HVWE и не зашит в код: он получается прогоном PyBullet.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List

MU = 0.25       # коэффициент трения, одинаковый для обоих движков и указан в вопросе
G = 9.81


@dataclass
class Scenario:
    id: str
    kind: str
    prompt: str
    answer_type: str            # "number" | "bool"
    unit: str
    truth: Any = None           # заполняется physics_gt.py
    rel_tol: float = 0.15
    abs_tol: float = 0.0
    hvwe_objects: List[dict] = field(default_factory=list)
    hvwe_actions: List[dict] = field(default_factory=list)
    hvwe_duration: float = 1.0
    params: Dict[str, Any] = field(default_factory=dict)


def make_slide(rng: random.Random, i: int) -> Scenario:
    v = round(rng.uniform(0.6, 2.0), 2)
    return Scenario(
        id=f"slide-{i}", kind="slide", answer_type="number", unit="см", rel_tol=0.15, abs_tol=1.0,
        prompt=(f"Кубик 10x10x10 см, массой 1 кг, лежит на горизонтальном полу. Коэффициент трения скольжения {MU}. "
                f"Кубику дают начальную скорость {v} м/с вдоль пола. Сколько сантиметров он проедет до полной остановки?"),
        hvwe_objects=[{"name": "b", "pos": [0, 0.05, 0], "size": [0.1, 0.1, 0.1], "mass": 1.0}],
        hvwe_actions=[{"do": "push", "target": "b", "vel": [v, 0, 0]}], hvwe_duration=3.0,
        params={"v": v},
    )


def make_tip(rng: random.Random, i: int) -> Scenario:
    d = round(rng.uniform(0.38, 0.62), 3)   # смещение центра кубика от центра стола; край на 0.5
    return Scenario(
        id=f"tip-{i}", kind="tip", answer_type="bool", unit="да/нет",
        prompt=(f"Неподвижный стол: столешница 1.0 x 1.0 м, высота 0.8 м. На столешницу кладут кубик 20 см, 1 кг; центр кубика "
                f"находится на {d} м от центра столешницы по оси X (край столешницы на 0.5 м). Кубик отпускают без толчка. "
                f"Упадёт ли кубик со стола в течение 2 секунд? Ответ: да или нет."),
        hvwe_objects=[{"name": "t", "pos": [0, 0.4, 0], "size": [1.0, 0.8, 1.0], "static": True},
                      {"name": "o", "pos": [d, 0.9, 0], "size": [0.2, 0.2, 0.2], "mass": 1.0}],
        hvwe_actions=[], hvwe_duration=2.0, params={"d": d},
    )


def make_collision(rng: random.Random, i: int) -> Scenario:
    v = round(rng.uniform(1.0, 3.0), 2)
    m = round(rng.choice([0.5, 1.0, 2.0, 4.0]), 1)
    return Scenario(
        id=f"collision-{i}", kind="collision", answer_type="number", unit="см", rel_tol=0.25, abs_tol=2.0,
        prompt=(f"Два кубика 10 см на горизонтальном полу (трение {MU} для всех контактов). Кубик A (1 кг) стоит в точке x=-0.5 м и "
                f"получает скорость {v} м/с вдоль +X, кубик B ({m} кг) покоится в точке x=0. Столкновение частично упругое "
                f"(коэффициент восстановления 0.4). Какая координата x кубика B (в сантиметрах) будет через 0.8 с после старта?"),
        hvwe_objects=[{"name": "a", "pos": [-0.5, 0.05, 0], "size": [0.1] * 3, "mass": 1.0},
                      {"name": "b", "pos": [0, 0.05, 0], "size": [0.1] * 3, "mass": m}],
        hvwe_actions=[{"do": "push", "target": "a", "vel": [v, 0, 0]}], hvwe_duration=0.8,
        params={"v": v, "m": m},
    )


MAKERS = {"slide": make_slide, "tip": make_tip, "collision": make_collision}


def generate(n_per_kind: int = 10, seed: int = 0, kinds=None) -> List[Scenario]:
    rng = random.Random(seed)
    out = []
    for kind in (kinds or MAKERS):
        out += [MAKERS[kind](rng, i) for i in range(n_per_kind)]
    return out
