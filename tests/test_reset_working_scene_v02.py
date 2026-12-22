"""v0.2.0 regressions: reset_working_scene, scene cuts, and eyes_runner RightHemisphere attrs."""
from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np

from hvwe.contracts import SensoryPulse
from hvwe.sdk import RightHemisphere


EYES_RUNNER = Path(__file__).resolve().parents[1] / "src" / "hvwe" / "eyes_runner.py"
EYES_RUNNER_ATTRS = (
    "_max_space_id",
    "close",
    "core",
    "cortical_memory",
    "current_space_id",
    "hippocampus",
    "lod_levels",
    "neural_field",
    "reset_working_scene",
    "self_id",
    "sleep_consolidate",
    "step",
)


def _pulse(ref: int, xyz, name: str = "obj") -> SensoryPulse:
    return SensoryPulse(
        source_type_id=4,
        external_ref=int(ref),
        timestamp=0.1 * int(ref),
        coords=np.asarray(xyz, dtype=np.float32),
        name=name,
    )


def test_reset_working_scene_is_defined_on_sdk_right_hemisphere():
    method = getattr(RightHemisphere, "reset_working_scene", None)
    assert callable(method)
    assert inspect.getfile(method).endswith("sdk.py")


def test_reset_working_scene_clears_transient_state_and_returns_cut_info():
    brain = RightHemisphere(memory_path=":memory:", vector_dim=16, lightweight=True)
    try:
        brain.step([_pulse(1, [0.4, 0.2, 1.0], "chair"), _pulse(2, [1.1, 0.2, 1.4], "desk")])
        assert any(iid != brain.self_id for iid in brain.core.instances)
        brain._prev_visible_refs.add((4, 1))
        brain._cut_pending = {"refs": {(4, 1)}, "wait": 1, "ess": [], "bps": []}
        brain._surprise_streak[7] = 3
        old_sid = int(brain.current_space_id)
        labels_before = dict(brain.observed_labels)

        info = brain.reset_working_scene(new_space_id=4)

        assert info["old_space_id"] == old_sid
        assert info["new_space_id"] == 4
        assert info["cleared_objects"] >= 1
        assert brain.current_space_id == 4
        assert brain._max_space_id >= 4
        assert brain.core.instances[brain.self_id].space_id == 4
        assert set(brain.core.instances) == {brain.self_id}
        assert brain._prev_visible_refs == set()
        assert brain._cut_pending is None
        assert brain._surprise_streak == {}
        assert brain.observed_labels == {}
        assert getattr(brain.workspace, "_scene_objects", []) == []
        stored = brain.world_history.load_instance_labels()
        for iid, label in labels_before.items():
            assert stored.get(int(iid)) == label
    finally:
        brain.close()


def test_do_scene_cut_resets_working_scene_and_emits_cut_info():
    brain = RightHemisphere(memory_path=":memory:", vector_dim=16, lightweight=True)
    try:
        brain.step([
            _pulse(801, [1.0, 0.0, 3.0], "chair"),
            _pulse(802, [2.0, 0.0, 3.0], "desk"),
            _pulse(803, [3.0, 0.0, 3.0], "box"),
        ])
        old_sid = int(brain.current_space_id)
        prev_ess = [o.essence for i, o in brain.core.instances.items() if i != brain.self_id]
        prev_bps = [o.blueprint_id for i, o in brain.core.instances.items() if i != brain.self_id]
        pulses = [_pulse(999, [-1.0, 0.0, 5.0], "lamp")]

        assert brain._do_scene_cut(prev_ess, prev_bps, pulses) is True
        assert brain.current_space_id != old_sid
        assert brain.core.instances[brain.self_id].space_id == brain.current_space_id
        assert brain._prev_visible_refs == set()
        msgs = brain.callosum.poll_for_llm(brain.tick)
        cut_msgs = [m for m in msgs if getattr(m, "kind", None) == "SCENE_CUT"]
        assert cut_msgs, "SCENE_CUT was not emitted"
        payload = cut_msgs[-1].payload
        assert payload["old_space_id"] == old_sid
        assert payload["new_space_id"] == brain.current_space_id
        assert "recognized_known_room" in payload
    finally:
        brain.close()


def test_step_scene_cut_does_not_raise_missing_reset_working_scene():
    brain = RightHemisphere(memory_path=":memory:", vector_dim=16)
    try:
        brain.step([
            SensoryPulse(4, 801, 4.0, np.array([1.0, 0.0, 3.0], np.float32)),
            SensoryPulse(4, 802, 4.0, np.array([2.0, 0.0, 3.0], np.float32)),
            SensoryPulse(4, 803, 4.0, np.array([3.0, 0.0, 3.0], np.float32)),
        ])
        cut_step = brain.step([SensoryPulse(4, 999, 5.0, np.array([-1.0, 0.0, 5.0], np.float32))])
        assert cut_step["scene_cut"] is True
        assert brain.current_space_id >= 2
    finally:
        brain.close()


def test_eyes_runner_right_hemisphere_attributes_exist():
    source = EYES_RUNNER.read_text(encoding="utf-8")
    referenced = set(re.findall(r"hemisphere\.([A-Za-z_][A-Za-z0-9_]*)", source))
    referenced.update(re.findall(r"getattr\(\s*hemisphere\s*,\s*['\"]([^'\"]+)['\"]", source))
    missing_from_audit = [name for name in EYES_RUNNER_ATTRS if name not in referenced]
    assert missing_from_audit == [], f"eyes_runner.py no longer references: {missing_from_audit}"

    brain = RightHemisphere(memory_path=":memory:", vector_dim=16, lightweight=True)
    try:
        missing = [name for name in sorted(referenced) if not hasattr(brain, name)]
        assert missing == [], f"RightHemisphere is missing eyes_runner attributes: {missing}"
        assert hasattr(brain.hippocampus, "db")
        assert hasattr(brain.core, "instances")
        assert hasattr(brain.core, "blueprints")
        assert hasattr(brain.neural_field, "set_concept_features")
        assert hasattr(brain.neural_field, "last_resonances")
        assert hasattr(brain.cortical_memory, "_novel_queue")
        assert inspect.getfile(RightHemisphere.reset_working_scene).endswith("sdk.py")
    finally:
        brain.close()
