"""Tests for HVWE clean_v2 Mode-1 Brain (2-of-3 PersistenceGate, FamiliarSceneMonitor, 4-Phase Demo)."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
for p in (_ROOT, _SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from hvwe.anomaly_gate import PersistenceGate, build_llm_delta, estimate_tokens
from run_hvwe_brain_demo import run_brain_demo, DEFAULT_LOCAL_SG


def test_persistence_gate_suppresses_1frame_and_confirms_2of3():
    gate = PersistenceGate(confirm_k=2, window_m=3, cooldown_ticks=10)

    # 1-frame glitch -> never confirmed, counted as suppressed after window clears
    newly, active = gate.update(1, {"DISPLACED_OBJECT:2"})
    assert not newly and not active
    newly, active = gate.update(2, set())
    assert not newly and not active
    newly, active = gate.update(3, set())
    assert not newly and not active
    newly, active = gate.update(4, set())
    assert not newly and not active
    assert gate.suppressed_glitches == 1

    # 2-of-3 non-consecutive ([True, False, True]) -> confirmed once, no duplicate on tick 8
    assert gate.update(5, {"NEW_OBJECT:901"}) == (set(), set())
    assert gate.update(6, set()) == (set(), set())
    newly, active = gate.update(7, {"NEW_OBJECT:901"})
    assert newly == {"NEW_OBJECT:901"} and active == {"NEW_OBJECT:901"}
    newly2, active2 = gate.update(8, {"NEW_OBJECT:901"})
    assert newly2 == set() and active2 == {"NEW_OBJECT:901"}


def test_mode1_4phase_brain_on_real_scene_graph():
    assert os.path.isfile(DEFAULT_LOCAL_SG), f"Missing {DEFAULT_LOCAL_SG}"
    rep = run_brain_demo(DEFAULT_LOCAL_SG, save_artifacts=False, seed=42)

    assert rep["baseline_objects"] == 27
    # Phase 1: habituation drops surprise to 0 and triggers 0 LLM calls
    p1 = rep["phases"]["P1_Habituation"]
    assert p1["llm_calls"] == 0
    assert p1["end_mean_surprise"] < 0.05
    assert p1["end_max_surprise"] < 0.05

    # Phase 2: 1-frame teleport + phantom suppressed -> 0 LLM calls
    p2 = rep["phases"]["P2_GlitchSuppression"]
    assert p2["llm_calls"] == 0
    assert rep["suppressed_glitches"] >= 2

    # Phase 3: persistent new object + displaced object -> exactly 2 compact LLM deltas
    p3 = rep["phases"]["P3_RealAnomalies"]
    assert p3["llm_calls"] == 2
    kinds_p3 = [d["deltas"][0]["kind"] for d in p3["deltas"]]
    assert kinds_p3 == ["NEW_OBJECT", "DISPLACED_OBJECT"]

    # Phase 4: dynamic approaching agent -> predict_horizon triggers 1 compact hazard alert
    p4 = rep["phases"]["P4_DynamicHazard"]
    assert p4["llm_calls"] == 1
    assert p4["deltas"][0]["deltas"][0]["kind"] == "DYNAMIC_HAZARD"

    # Compactness check: every delta packet < 120 tokens
    for tok in rep["tokens"]["delta_tokens_per_call"]:
        assert 20 <= tok <= 120, f"Unexpected delta token count: {tok}"
    assert rep["tokens"]["compression_vs_full_scene_graph_x"] >= 30.0


def test_familiar_scene_monitor_scale_and_residual_calibration():
    from hvwe.anomaly_gate import FamiliarSceneMonitor

    mon = FamiliarSceneMonitor.from_scene_extent(scene_extent=1.2, reference_extent_m=4.0)
    assert abs(mon.scene_scale - 0.3) < 1e-6
    assert abs(mon.hazard_dist_m - 0.27) < 1e-6
    assert abs(mon.hazard_min_speed_mps - 0.075) < 1e-6

    cal = mon.calibrate_from_residuals(
        residuals=[0.01, 0.02, 0.03, 0.05, 0.06, 0.07],
        scene_extent=1.2,
        noise_quantile=0.90,
        noise_mult=2.5,
        extent_ratio=0.16,
    )
    assert cal["extent_floor"] == round(0.16 * 1.2, 6)
    assert abs(mon.displacement_thresh_m - max(cal["noise_floor"], cal["extent_floor"])) < 1e-6

    # High-noise baseline should automatically raise threshold above extent_floor
    cal_noisy = mon.calibrate_from_residuals(
        residuals=[0.05, 0.08, 0.10, 0.12, 0.15],
        scene_extent=1.2,
        noise_quantile=0.90,
        noise_mult=2.5,
        extent_ratio=0.16,
    )
    assert mon.displacement_thresh_m > 0.16 * 1.2
    assert abs(mon.displacement_thresh_m - cal_noisy["noise_floor"]) < 1e-6
