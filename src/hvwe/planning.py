"""planning — планирование через воображение: LLM (кора) предлагает план, HVWE (подкорка) прокручивает его в модели мира
(с физикой мест и риском) и возвращает предупреждения по шагам с якорями; LLM правит план; до N итераций, ДО первого реального действия.
imagine(plan) -> {"ok": bool, "warnings": [{"step","kind","anchor","detail"}...], ...}   kind: fall | wall | slippery | miss | obstacle"""
from __future__ import annotations
from typing import Callable, List, Optional, Tuple


def plan_by_imagination(propose: Callable[[], dict], imagine: Callable[[dict], dict], revise: Callable[[dict, dict], dict],
                        n_iter: int = 4, cc=None) -> Tuple[dict, List[dict]]:
    """Цикл «предложить -> прокрутить -> предупреждения -> исправить». cc (Callosum) — журнал мысленных экспериментов и тревог на доске."""
    plan, hist = propose(), []
    for i in range(n_iter):
        res = imagine(plan)
        hist.append({"iter": i, "plan": plan, "res": res})
        if cc is not None:
            cc.bb.experiments.append({"q": f"plan iter {i}", "result": {"ok": res["ok"], "warnings": res["warnings"]}})
            for w in res["warnings"]:
                cc.bb.alert("plan_warning", warn=w["kind"], **{k: v for k, v in w.items() if k != "kind"})
        if res["ok"]:
            return plan, hist
        plan = revise(plan, res)
    return plan, hist
