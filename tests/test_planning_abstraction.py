import sys
from pathlib import Path
import numpy as np

from hvwe.planning import plan_by_imagination
from hvwe.callosum_v2 import Callosum
from hvwe.abstraction import induce_surface_rules, RuleBook
from hvwe.physics_map import PlacePhysics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "learning_stand"))
from model import rollout, rollout_adaptive  # noqa: E402


def test_plan_loop_revises_until_ok_and_logs_warnings():
    cc = Callosum()
    imagine = lambda p: {"ok": p["v"] <= 1.0, "warnings": [] if p["v"] <= 1.0 else [{"step": 3, "kind": "fall", "anchor": 9, "detail": "край"}], "fell": p["v"] > 1.0}
    plan, hist = plan_by_imagination(lambda: {"v": 2.0}, imagine, lambda p, r: {"v": p["v"] * 0.7}, n_iter=4, cc=cc)
    assert plan["v"] <= 1.0 and len(hist) == 3 and hist[-1]["res"]["ok"]       # 2.0 -> 1.4 -> 0.98
    assert [a["kind"] for a in cc.bb.alerts] == ["plan_warning"] * 2 and cc.bb.alerts[0]["warn"] == "fall" and cc.bb.alerts[0]["anchor"] == 9
    assert len(cc.bb.experiments) == 3


def test_plan_loop_gives_up_after_n_iter():
    plan, hist = plan_by_imagination(lambda: {"v": 5}, lambda p: {"ok": False, "warnings": []}, lambda p, r: p, n_iter=3)
    assert len(hist) == 3


def test_auto_risk_and_adaptive_rollout():
    pm = PlacePhysics()
    pm.update(pm.key(1, 0.5), "mu", 0.04, 0.02)               # масло
    pm.register_fall(1, 0.95)                                 # наблюдённое падение у края
    assert pm.auto_mark(1) == 1
    assert pm.priority(1, 0.5) > 0.6 and pm.priority(1, 0.95) == 1.0 and pm.priority(1, -0.5) == 0.0
    mu = [0.3] * 10
    mu[5] = 0.04
    prio = lambda x: pm.priority(1, x, 0.0)
    tr_a, f_a, steps = rollout_adaptive(0.1, 0, 0.9, 0, mu, 0.2, 0.0, prio)
    tr_u, f_u = rollout(0.1, 0, 0.9, 0, mu, 0.2, 0.0, dt=1 / 240)
    assert f_a == f_u and np.abs(tr_a[-1] - tr_u[-1]).max() < 0.03          # точность как у мелкого шага
    assert steps < 720                                                       # дешевле равномерно мелкого


def test_abstraction_rule_induction_sprt_and_transfer():
    cells = [("wet", 0.05, 0.02), ("wet", 0.04, 0.02), ("plain", 0.30, 0.02), ("plain", 0.31, 0.02), ("glossy", 0.12, 0.03), ("glossy", 0.50, 0.03), ("rough", 0.5, 0.2)]
    rules = induce_surface_rules(cells)
    tags = {r.tag for r in rules}
    assert tags == {"wet"}                                    # glossy — клетки не согласны, rough — не изучена, plain — норма
    book = RuleBook(rules)
    assert "поверхность" in rules[0].name and book.predict("wet")[0] < 0.1 and book.predict("plain") is None
    for _ in range(3):
        book.verify("wet", [0.05] * 6)
    assert book.rules["wet"].status == "confirmed"
    bad = RuleBook(induce_surface_rules(cells))
    for _ in range(3):
        bad.verify("wet", [0.30] * 6)                         # на новом столе «мокрое» оказалось сухим
    assert bad.rules["wet"].status == "rejected" and bad.predict("wet") is None
    assert PlacePhysics().recall(2) == {}                     # память по месту на новом месте пуста — переносит только правило
