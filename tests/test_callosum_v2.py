import time
import numpy as np
from hvwe.callosum_v2 import (Callosum, Blackboard, StubLLM, Trust, INSPECT, HYPOTHESIS, NAVIGATE, BLUEPRINT,
                              THOUGHT_EXPERIMENT, PULSE)
from hvwe.hippocampus_map import TopologicalHippocampus


class NeverLLM:
    def ask(self, intent):
        raise AssertionError("L1 не должен вызывать LLM")


class SlowLLM:
    def ask(self, intent):
        time.sleep(0.4)
        return []


def test_l1_reflex_never_calls_llm():
    c = Callosum(llm=NeverLLM())
    assert c.reflex(lambda x: x * 2, 21) == 42
    assert c.stats["L1_calls"] == 1 and c.stats["L2_sent"] == 0


def test_l2_async_timeout_does_not_block():
    c = Callosum(llm=SlowLLM(), timeout_s=0.05)
    t0 = time.perf_counter()
    c.inspect("box", {"x": 1}, force=True)
    assert time.perf_counter() - t0 < 0.1          # отправка не блокирует
    time.sleep(0.1)
    assert c.poll() == [] and c.stats["L2_timeout"] == 1
    c.close()


def test_inspect_trigger_rules():
    c = Callosum(llm=StubLLM())
    assert c.inspect("b", {}, salience=0.1, uncertainty=0.1) is None
    assert c.inspect("b", {}, salience=0.9, uncertainty=0.9) is not None      # заметно и неясно
    assert c.inspect("b", {}, surprise_streak=2) is not None                    # упорный сюрприз


def test_l2_hypothesis_roundtrip_weak_prior_callback():
    got = []
    c = Callosum(llm=StubLLM(p_wrong=0.0), on_hypothesis=lambda h, s: got.append((h, s)))
    card = {"slide_ratio": 3.0, "mu_pred": 0.3, "cells": [2, 3]}
    c.inspect("box", card, force=True)
    out = c.poll(wait=True)
    h = out[0]
    assert h.topic == "friction" and abs(h.value - 0.1) < 1e-6 and h.status == "pending"
    assert got and got[0][1] > 0 and h.id in c.bb.hypotheses


def test_trust_update_and_hypothesis_rejection():
    rejected = []
    c = Callosum(on_reject=rejected.append)
    h = c.apply_down({"type": HYPOTHESIS, "topic": "friction", "obj": "b", "prop": "mu", "value": 0.9})
    base = c.bb.trust.score("friction")
    assert c.verify(h.id, False) == "pending"
    assert c.verify(h.id, False) == "rejected"          # две неудачи подряд -> SPRT отвергает
    assert rejected and c.bb.trust.score("friction") < base
    h2 = c.apply_down({"type": HYPOTHESIS, "topic": "friction", "obj": "b", "prop": "mu", "value": 0.05})
    assert h2.trust_at_issue < base                       # доверие к теме уже упало -> априор слабее
    for _ in range(3):
        c.verify(h2.id, True)
    assert h2.status == "confirmed" and c.bb.trust.score("friction") == 0.5


def test_trust_class():
    t = Trust()
    assert t.score("x") == 0.5
    t.update("x", True); t.update("x", True)
    assert t.score("x") == 0.75


def test_navigate_preloads_along_route():
    hip = TopologicalHippocampus()
    hip.adj_graph = {1: {2}, 2: {1, 3, 9}, 3: {2, 4}, 4: {3, 5}, 5: {4}, 9: {2}}
    c = Callosum(hippocampus=hip)
    r = c.apply_down({"type": NAVIGATE, "from": 1, "to": 5, "radius": 1})
    assert r["route"] == [1, 2, 3, 4, 5]
    assert set(r["route"]) <= set(r["preload"]) and 9 in r["preload"]
    assert c.bb.goals


def test_thought_experiment_runner_and_blueprint_l3():
    c = Callosum(experiment_runner=lambda sc: {"final_x": sc["v"] * 2})
    r = c.apply_down({"type": THOUGHT_EXPERIMENT, "q": "что если?", "scenario": {"v": 3}})
    assert r["result"]["final_x"] == 6 and c.bb.experiments
    b = c.apply_down({"type": BLUEPRINT, "obj": "key", "recipe": {"prim": "sphere", "center": [0, 0, 0], "r": 0.5}})
    assert b["bytes"] > 0 and c.stats["L3_blueprints"] == 1
    bp = c.blueprint("key")
    assert bp.sdf.shape == (32, 32, 32) and bp.sdf[16, 16, 16] < 0


def test_pulse_summary():
    c = Callosum(llm=StubLLM(), pulse_period_s=1.0)
    c.bb.set_belief("box/mu/3", 0.04, 0.02)
    assert c.maybe_pulse(now=100.0) is not None
    assert c.maybe_pulse(now=100.5) is None
    assert "box/mu/3" in c.bb.summary()["uncertain"]
    assert c.bb.log[0]["type"] == PULSE
    c.close()
