"""
Tests for HVWE Step 1:
  - Deterministic blake2b _concept_vec across different PYTHONHASHSEED subprocesses + SQLite reload
  - Orthogonal PropertyMemory (Blueprint + Instance x LOD L1/L2/L3)
  - Bottom-up learning & automatic distillation to Blueprint (SPRT)
  - Top-down prior + bottom-up SPRT refutation -> Instance override
  - Pairwise interaction matrix (SPRT) + SQLite persistence
  - Integration with FamiliarSceneMonitor (DISPLACED_OBJECT -> movable=True)
  - Lightweight RightHemisphere(lightweight=True) Mode-1 parity & speedup
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

from hvwe import PropertyMemory, RightHemisphere, SensoryPulse, INNATE_AXES


def test_concept_vec_blake2b_deterministic_across_hashseeds(tmp_path):
    """_concept_vec must produce byte-identical vectors under different PYTHONHASHSEEDs and survive SQLite reload."""
    db_path = str(tmp_path / "det_concept.db")
    src_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    code = (
        "import json, sys, numpy as np; "
        f"sys.path.insert(0, {src_dir!r}); "
        "from hvwe.sdk import RightHemisphere; "
        "from hvwe.contracts import SensoryPulse; "
        f"b = RightHemisphere(memory_path={db_path!r}, vector_dim=64, lightweight=True); "
        "v1 = b._concept_vec('traffic_light'); "
        "v2 = b._concept_vec('chair'); "
        "b.step([SensoryPulse(4, 10, 0.1, np.array([1.0, 0.0, 2.0], dtype=np.float32), name='chair')]); "
        "b.close(); "
        "print(json.dumps({'tl': int(np.argmax(v1)), 'ch': int(np.argmax(v2))}))"
    )
    env1 = dict(os.environ, PYTHONHASHSEED="11")
    env2 = dict(os.environ, PYTHONHASHSEED="987654")
    r1 = subprocess.run([sys.executable, "-c", code], env=env1, capture_output=True, text=True, check=True)
    r2 = subprocess.run([sys.executable, "-c", code], env=env2, capture_output=True, text=True, check=True)
    d1 = json.loads(r1.stdout.strip().splitlines()[-1])
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d1 == d2
    assert d1["tl"] != 0 and d1["ch"] != 0

    # Reload from SQLite and verify blueprint persisted and concept vector matches
    b3 = RightHemisphere(memory_path=db_path, vector_dim=64, lightweight=True)
    try:
        assert int(np.argmax(b3._concept_vec("chair"))) == d1["ch"]
        assert len(b3.core.blueprints) >= 1
    finally:
        b3.close()


def test_orthogonal_blueprint_instance_and_lod_filtering(tmp_path):
    """Blueprint + Instance inheritance is strictly orthogonal to LOD (L1 / L2 / L3)."""
    db_path = str(tmp_path / "ortho.db")
    pm = PropertyMemory(db_path=db_path)
    try:
        # Universal L1 class signal + L2 physical axis + L3 part schema
        pm.teach_blueprint("signal_post", "signals", ["red", "yellow", "green"], lod="L1", strength=3.0)
        pm.teach_blueprint("signal_post", "solid", True, lod="L2", strength=3.0)
        pm.teach_blueprint("signal_post", "part_schema", {"parts": ["pole", "lamp_head"]}, lod="L3", strength=3.0)

        # (a) Brand-new instance immediately sees universal L1 class signals at L1, WITHOUT loading L2/L3
        eff_l1 = pm.get_effective_properties("post_new", "signal_post", max_lod="L1")
        assert "signals" in eff_l1
        assert eff_l1["signals"]["value"] == ["red", "yellow", "green"]
        assert eff_l1["signals"]["scope"] == "blueprint"
        assert "solid" not in eff_l1
        assert "part_schema" not in eff_l1

        # (b) Personal L1 override on one broken instance does NOT mutate the class Blueprint
        pm.teach_instance("post_broken", "signal_post", "faulty", True, lod="L1", strength=3.0)
        pm.teach_instance("post_broken", "signal_post", "signals", ["off"], lod="L1", strength=3.0)
        eff_broken = pm.get_effective_properties("post_broken", "signal_post", max_lod="L1")
        eff_other = pm.get_effective_properties("post_healthy", "signal_post", max_lod="L1")
        assert eff_broken["faulty"]["scope"] == "instance_override"
        assert eff_broken["signals"]["value"] == ["off"]
        assert "faulty" not in eff_other
        assert eff_other["signals"]["value"] == ["red", "yellow", "green"]

        # (c) Prefetch L2 for route loads L1+L2 (and not L3); L3 loads only on DETAIL request
        pref = pm.prefetch_for_route([("post_healthy", "signal_post")], goal_keys=["solid"], max_lod="L2")
        assert "signals" in pref["post_healthy"]
        assert "solid" in pref["post_healthy"]
        assert "part_schema" not in pref["post_healthy"]
        assert pm.get_prefetched("post_healthy") is not None

        eff_l3 = pm.get_effective_properties("post_healthy", "signal_post", max_lod="L3")
        assert "part_schema" in eff_l3
        assert eff_l3["part_schema"]["value"]["parts"] == ["pole", "lamp_head"]
    finally:
        pm.close()

    # Verify SQLite persistence after reopen
    pm2 = PropertyMemory(db_path=db_path)
    try:
        reloaded = pm2.get_effective_properties("post_broken", "signal_post", max_lod="L1")
        assert reloaded["signals"]["value"] == ["off"]
        assert reloaded["faulty"]["scope"] == "instance_override"
    finally:
        pm2.close()


def test_bottom_up_distillation_to_blueprint():
    """When >= 3 distinct instances confirm a property via SPRT, it distills into the class Blueprint."""
    pm = PropertyMemory(db_path=":memory:", min_instances_to_generalize=3)
    try:
        assert "movable" in INNATE_AXES
        # 2 instances are not enough to generalize yet
        for oid in ("box_1", "box_2"):
            pm.observe_property(oid, "crate", "movable", True, lod="L1", weight=1.0)
            res = pm.observe_property(oid, "crate", "movable", True, lod="L1", weight=1.0)
            assert res["status"] == "CONFIRMED"
            assert res["distilled_to_blueprint"] is False

        assert "movable" not in pm.get_effective_properties("box_new", "crate", max_lod="L1")

        # 3rd instance confirms -> triggers automatic distillation to Blueprint
        pm.observe_property("box_3", "crate", "movable", True, lod="L1", weight=1.0)
        res3 = pm.observe_property("box_3", "crate", "movable", True, lod="L1", weight=1.0)
        assert res3["status"] == "CONFIRMED"
        assert res3["distilled_to_blueprint"] is True

        # Brand-new 4th instance now inherits movable from the distilled Blueprint!
        eff4 = pm.get_effective_properties("box_4", "crate", max_lod="L1")
        assert "movable" in eff4
        assert eff4["movable"]["source"] == "distilled"
        assert eff4["movable"]["status"] == "CONFIRMED"
        assert eff4["movable"]["scope"] == "blueprint"
        assert eff4["movable"]["prob"] > 0.7
    finally:
        pm.close()


def test_top_down_prior_refuted_by_experience_creates_instance_override():
    """A soft top-down Blueprint prior can be refuted by bottom-up experience on one instance via SPRT."""
    pm = PropertyMemory(db_path=":memory:")
    try:
        pm.teach_blueprint("seat", "supportive", 0.9, lod="L2", strength=2.0)

        # Fresh instance inherits the supportive prior
        eff_ok = pm.get_effective_properties("seat_good", "seat", max_lod="L2")
        assert eff_ok["supportive"]["prob"] > 0.65
        assert eff_ok["supportive"]["scope"] == "blueprint"

        # Broken instance fails support repeatedly -> SPRT DEBUNKED + instance_override
        last = None
        for _ in range(3):
            last = pm.observe_property("seat_wobbly", "seat", "supportive", False, lod="L2", weight=1.0, note="wobbled")
        assert last["status"] == "DEBUNKED"
        assert last["is_override"] is True
        assert last["prob"] < 0.5

        eff_bad = pm.get_effective_properties("seat_wobbly", "seat", max_lod="L2")
        assert eff_bad["supportive"]["scope"] == "instance_override"
        assert eff_bad["supportive"]["status"] == "DEBUNKED"

        # L3 history is attached only at L3
        assert "_l3_history" not in eff_bad
        eff_bad_l3 = pm.get_effective_properties("seat_wobbly", "seat", max_lod="L3")
        assert len(eff_bad_l3["_l3_history"]) == 3

        # Class Blueprint remains supportive for other instances
        eff_still_ok = pm.get_effective_properties("seat_good", "seat", max_lod="L2")
        assert eff_still_ok["supportive"]["prob"] > 0.65
        assert eff_still_ok["supportive"]["scope"] == "blueprint"
    finally:
        pm.close()


def test_pairwise_interaction_matrix_sprt_and_persistence(tmp_path):
    """Compact pairwise interaction matrix learns CONFIRMED / DEBUNKED outcomes via SPRT without hardcoding."""
    db_path = str(tmp_path / "inter.db")
    pm = PropertyMemory(db_path=db_path)
    try:
        unk = pm.predict_interaction("robot", "door", "opens_on_push")
        assert unk["known"] is False and unk["status"] == "UNKNOWN"

        for _ in range(2):
            pm.observe_interaction("robot", "door", "opens_on_push", True, weight=1.0)
        pred_ok = pm.predict_interaction("robot", "door", "opens_on_push")
        assert pred_ok["known"] is True
        assert pred_ok["status"] == "CONFIRMED"
        assert pred_ok["prob"] > 0.65

        for _ in range(2):
            pm.observe_interaction("robot", "wall", "opens_on_push", False, weight=1.0)
        pred_no = pm.predict_interaction("robot", "wall", "opens_on_push")
        assert pred_no["status"] == "DEBUNKED"
        assert pred_no["prob"] < 0.4
    finally:
        pm.close()

    pm2 = PropertyMemory(db_path=db_path)
    try:
        assert pm2.predict_interaction("robot", "door", "opens_on_push")["status"] == "CONFIRMED"
        assert pm2.predict_interaction("robot", "wall", "opens_on_push")["status"] == "DEBUNKED"
    finally:
        pm2.close()


def test_familiar_monitor_displaced_object_auto_learns_movable(tmp_path):
    """Confirmed DISPLACED_OBJECT in FamiliarSceneMonitor automatically feeds observe_property(movable=True)."""
    db_path = str(tmp_path / "mon_learn.db")
    baseline = [
        {"id": 1, "label": "stool", "xyz": [1.0, 0.0, 2.0], "size": [0.4, 0.5, 0.4], "conf": 0.9},
        {"id": 2, "label": "table", "xyz": [2.0, 0.0, 2.5], "size": [1.0, 0.7, 0.6], "conf": 0.9},
    ]
    brain = RightHemisphere(memory_path=db_path, vector_dim=64, dt=0.1, lightweight=True)
    try:
        mon = brain.attach_familiar_monitor(baseline_objects=baseline, displacement_thresh_m=0.25, confirm_k=2, window_m=3)
        brain.enrich_object(1, {"locked": False}, lod="L1")

        # 2 baseline frames
        for t in range(2):
            brain.step([
                SensoryPulse(4, 1, t * 0.1, np.array([1.0, 0.0, 2.0], dtype=np.float32), name="stool"),
                SensoryPulse(4, 2, t * 0.1, np.array([2.0, 0.0, 2.5], dtype=np.float32), name="table"),
            ])

        # Move object 1 by +0.8m for 2 frames -> 2-of-3 PersistenceGate confirms DISPLACED_OBJECT
        for t in range(2, 5):
            brain.step([
                SensoryPulse(4, 1, t * 0.1, np.array([1.8, 0.0, 2.0], dtype=np.float32), name="stool"),
                SensoryPulse(4, 2, t * 0.1, np.array([2.0, 0.0, 2.5], dtype=np.float32), name="table"),
            ])

        eff = mon.get_effective_properties(1, max_lod="L1")
        assert "movable" in eff
        assert eff["movable"]["confirmations"] >= 1
        assert eff["movable"]["prob"] > 0.55
        assert eff["movable"]["source"] == "experience"
        assert "locked" in eff
    finally:
        brain.close()

    # Verify persisted across SQLite reload
    brain2 = RightHemisphere(memory_path=db_path, vector_dim=64, dt=0.1, lightweight=True)
    try:
        eff2 = brain2.get_effective_properties(1, cls="stool", max_lod="L1")
        assert "movable" in eff2 and eff2["movable"]["confirmations"] >= 1
        assert "locked" in eff2
    finally:
        brain2.close()


def test_lightweight_right_hemisphere_speedup_on_real_26_object_scene():
    """RightHemisphere(lightweight=True) is significantly faster than full legacy mode on the 26-object real scene."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sg_path = os.path.join(root, "scene_graph_latest.json")
    assert os.path.isfile(sg_path)
    with open(sg_path) as f:
        objs = json.load(f)["objects"]
    assert len(objs) == 27

    def _bench(lightweight: bool) -> float:
        b = RightHemisphere(memory_path=":memory:", vector_dim=64, dt=0.1, lightweight=lightweight)
        b.attach_familiar_monitor(baseline_objects=objs)
        rng = np.random.default_rng(7)
        ts = []
        try:
            for i in range(30):
                pulses = [
                    SensoryPulse(
                        source_type_id=4,
                        external_ref=int(o["id"]),
                        timestamp=i * 0.1,
                        coords=np.asarray(o["xyz"], dtype=np.float32) + rng.normal(0.0, 0.01, 3).astype(np.float32),
                        name=str(o.get("label", "obj")),
                        confidence=float(o.get("conf", 0.9)),
                    )
                    for o in objs
                ]
                t0 = time.perf_counter()
                out = b.step(pulses)
                ts.append((time.perf_counter() - t0) * 1000.0)
                if lightweight:
                    assert out["decision"]["mode"] == "LIGHTWEIGHT"
        finally:
            b.close()
        return statistics.median(ts[5:])

    full_ms = _bench(False)
    lite_ms = _bench(True)
    assert lite_ms < full_ms, f"Expected lightweight ({lite_ms:.3f}ms) < full ({full_ms:.3f}ms)"
