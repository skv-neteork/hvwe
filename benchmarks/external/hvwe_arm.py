"""Результат HVWE для сценария: сырой вывод imagine() + прямой ответ движка."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hvwe import RightHemisphere  # noqa: E402

_brain = None


def _get():
    global _brain
    if _brain is None:
        _brain = RightHemisphere(vector_dim=64)
    return _brain


def simulate(s) -> dict:
    return _get().imagine(s.hvwe_objects, s.hvwe_actions, s.hvwe_duration)


def direct_answer(s, sim: dict):
    """Ответ самого HVWE (без LLM) в тех же единицах, что и эталон."""
    fs = sim["final_state"]
    if s.kind == "slide":
        return fs["b"]["coords"][0] * 100.0
    if s.kind == "tip":
        return fs["o"]["coords"][1] < 0.7
    if s.kind == "collision":
        return fs["b"]["coords"][0] * 100.0
    raise ValueError(s.kind)


def hint_text(sim: dict) -> str:
    """Что видит LLM во второй руке: координаты в метрах и события симуляции."""
    short = {"events": sim["events"],
             "final_positions_m": {k: [round(c, 3) for c in v["coords"]] for k, v in sim["final_state"].items()}}
    return ("Результат физической симуляции (HVWE, оси x/y/z в метрах, y - вверх; может быть неточным, оцени критически):\n"
            + json.dumps(short, ensure_ascii=False))
