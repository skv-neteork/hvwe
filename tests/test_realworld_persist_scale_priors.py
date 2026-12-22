"""Real-world regressions: scene persistence, metric scale, and data-driven priors."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from hvwe.canonical_priors import estimate_metric_scale, infer_movable_prior
from hvwe.mcp_server import HVWEMCPServer
from hvwe.sdk import RightHemisphere


def _tiny_workshop_scene():
    """Uncalibrated monocular-like workshop: ~1.0 x 0.15 x 1.6 raw units, like IMG_0256.MOV."""
    return {
        "objects": [
            {"id": "1", "label": "car", "xyz": [-0.28, 0.00, -0.40], "size": [0.42, 0.12, 0.18]},
            {"id": "2", "label": "car", "xyz": [0.26, 0.00, -0.35], "size": [0.40, 0.11, 0.17]},
            {"id": "3", "label": "chair", "xyz": [-0.10, 0.00, 0.22], "size": [0.08, 0.07, 0.08]},
            {"id": "4", "label": "desk", "xyz": [0.18, 0.00, 0.28], "size": [0.13, 0.05, 0.08]},
            {"id": "5", "label": "box", "xyz": [0.02, 0.00, 0.05], "size": [0.04, 0.03, 0.04]},
            {"id": "6", "label": "trash can", "xyz": [-0.32, 0.00, 0.30], "size": [0.05, 0.06, 0.05]},
            {"id": "7", "label": "door", "xyz": [0.00, 0.00, -0.90], "size": [0.18, 0.16, 0.03]},
        ],
        "camera_centers_xyz": [[0.0, 0.04, 0.55], [0.1, 0.03, 0.40]],
    }


def _metric_room_scene():
    return [
        {"id": "wall_n", "label": "wall", "xyz": [0.0, 1.0, 2.0], "size": [4.0, 2.0, 0.2], "movable": False},
        {"id": "wall_s", "label": "wall", "xyz": [0.0, 1.0, -2.0], "size": [4.0, 2.0, 0.2], "movable": False},
        {"id": "chair_1", "label": "chair", "xyz": [0.8, 0.45, 0.0], "size": [0.5, 0.9, 0.5]},
        {"id": "desk_1", "label": "desk", "xyz": [-0.9, 0.4, 0.2], "size": [1.4, 0.75, 0.7]},
        {"id": "box_1", "label": "box", "xyz": [0.2, 0.2, -0.8], "size": [0.4, 0.4, 0.4]},
    ]


def test_estimate_metric_scale_on_uncalibrated_workshop_bounds():
    scene = _tiny_workshop_scene()
    est = estimate_metric_scale(scene["objects"])
    assert est is not None
    assert est["n_matches"] >= 3
    # Cars ~0.42 raw vs 4.5 m prior => scale around 10, not 1.
    assert 6.0 <= est["scale_m"] <= 16.0

    brain = RightHemisphere(lightweight=True)
    try:
        meta = brain.load_scene_graph_to_workspace(scene, space_id=1, scale_m="auto")
        assert meta["scale_source"] == "auto_prior"
        assert meta["scale_m"] == est["scale_m"]
        span = np.asarray(meta["bounds_max"]) - np.asarray(meta["bounds_min"])
        assert float(np.max(span)) > 4.0
        car = next(o for o in brain.workspace._scene_objects if o["label"] == "car")
        assert float(np.max(car["size"])) > 3.0
    finally:
        brain.close()


def test_explicit_scale_m_stays_verbatim_and_none_keeps_metric_scenes():
    scene = _metric_room_scene()
    brain = RightHemisphere(lightweight=True)
    try:
        explicit = brain.load_scene_graph_to_workspace(scene, space_id=1, scale_m=1.0)
        assert explicit["scale_source"] == "explicit"
        assert explicit["scale_m"] == 1.0
        chair = next(o for o in brain.workspace._scene_objects if o["id"] == "chair_1")
        assert abs(float(chair["size"][1]) - 0.9) < 1e-6

        auto_none = brain.load_scene_graph_to_workspace(scene, space_id=1, scale_m=None)
        assert auto_none["scale_source"] == "default"
        assert auto_none["scale_m"] == 1.0
    finally:
        brain.close()


def test_scene_persist_roundtrip_and_human_labels(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    scene = _metric_room_scene()
    brain = RightHemisphere(memory_path=db_file, lightweight=True, vector_dim=64)
    try:
        meta = brain.load_scene_graph_to_workspace(scene, space_id=1, scale_m=1.0)
        assert meta["loaded"] == 5
        pulses = []
        from hvwe.contracts import SensoryPulse
        for i, obj in enumerate(scene):
            pulses.append(SensoryPulse(
                source_type_id=4,
                external_ref=100 + i,
                timestamp=0.0,
                coords=np.asarray(obj["xyz"], dtype=np.float32),
                frame_id="world",
                name=obj["label"],
            ))
        brain.step(pulses)
        labels_before = {
            lab for iid, lab in brain.observed_labels.items() if iid != brain.self_id
        }
        assert "chair" in labels_before
        n_scene = len(brain.workspace._scene_objects)
        brain.close()
    except Exception:
        brain.close()
        raise

    brain2 = RightHemisphere(memory_path=db_file, lightweight=True, vector_dim=64)
    try:
        assert len(brain2.workspace._scene_objects) == n_scene
        restored_labels = {o["label"] for o in brain2.workspace._scene_objects}
        assert {"chair", "desk", "box", "wall"} <= restored_labels
        active = [
            brain2.resolve_instance_label(oid)
            for oid, inst in brain2.core.instances.items()
            if oid != brain2.self_id and inst.vis_state != 3
        ]
        assert active
        assert all(not str(lab).startswith("bp_") for lab in active)
        assert "chair" in active
        carry = brain2.imagine_carry_in_scene(
            obj_size=[0.3, 0.3, 0.3],
            start_xyz=[0.0, 0.0, -1.2],
            goal_xyz=[0.0, 0.0, 1.2],
        )
        assert "can_pass" in carry
    finally:
        brain2.close()


def test_hvwe_mcp_db_subprocess_world_state_and_carry(tmp_path):
    db_file = str(tmp_path / "box_world.hvwe.db")
    scene = _metric_room_scene()
    brain = RightHemisphere(memory_path=db_file, lightweight=True, vector_dim=64)
    try:
        brain.load_scene_graph_to_workspace(scene, space_id=1, scale_m=1.0)
        from hvwe.contracts import SensoryPulse
        brain.step([
            SensoryPulse(4, 201, 0.0, np.array([0.8, 0.45, 0.0], dtype=np.float32), frame_id="world", name="chair"),
            SensoryPulse(4, 202, 0.0, np.array([-0.9, 0.4, 0.2], dtype=np.float32), frame_id="world", name="desk"),
        ])
    finally:
        brain.close()

    proc = subprocess.Popen(
        [sys.executable, "-m", "hvwe.mcp_server", "--db", db_file],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        def rpc(method, params=None, req_id=1):
            req = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                req["params"] = params
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, proc.stderr.read()
            return json.loads(line)

        init = rpc("initialize", {"protocolVersion": "2024-11-05"}, 1)
        assert init["result"]["serverInfo"]["name"] == "hvwe-mcp"

        st_raw = rpc("tools/call", {"name": "hvwe_world_state", "arguments": {}}, 2)
        state = json.loads(st_raw["result"]["content"][0]["text"])
        assert state["scene_objects_count"] == 5
        labels = [o["label"] for o in state["active_objects"]]
        assert "chair" in labels
        assert "desk" in labels
        assert all(not str(lab).startswith("bp_") for lab in labels)

        carry_raw = rpc(
            "tools/call",
            {
                "name": "hvwe_imagine_carry",
                "arguments": {
                    "obj_size": [0.3, 0.3, 0.3],
                    "start_xyz": [0.0, 0.0, -1.2],
                    "goal_xyz": [0.0, 0.0, 1.2],
                },
            },
            3,
        )
        carry = json.loads(carry_raw["result"]["content"][0]["text"])
        assert carry_raw["result"]["isError"] is False
        assert "can_pass" in carry

        walk_raw = rpc(
            "tools/call",
            {
                "name": "hvwe_imagine_walk",
                "arguments": {"start_xyz": [0.0, 0.0, -1.2], "goal_xyz": [0.0, 0.0, 1.2]},
            },
            4,
        )
        walk = json.loads(walk_raw["result"]["content"][0]["text"])
        assert walk_raw["result"]["isError"] is False
        assert "feasible" in walk or "can_pass" in walk
    finally:
        proc.stdin.close()
        proc.terminate()
        proc.wait(timeout=10)


def test_movability_priors_overridden_by_property_memory():
    scene = _metric_room_scene()
    brain = RightHemisphere(lightweight=True)
    try:
        meta = brain.load_scene_graph_to_workspace(scene, space_id=1, scale_m=1.0)
        by_id = {o["id"]: o for o in brain.workspace._scene_objects}
        assert by_id["chair_1"]["movable"] is True
        assert by_id["box_1"]["movable"] is True
        assert by_id["desk_1"]["movable"] is False
        assert by_id["wall_n"]["movable"] is False
        assert meta["movable"] >= 2

        # Learned observation overrides the chair prior.
        brain.property_memory.teach_instance("chair_1", "chair", "movable", False, lod="L1")
        brain.workspace._refresh_scene_properties()
        chair = next(o for o in brain.workspace._scene_objects if o["id"] == "chair_1")
        assert chair["movable"] is False

        # Unknown bulky item stays immovable; unknown tiny item uses the size heuristic.
        assert infer_movable_prior("unknown_item_b", [0.8, 1.0, 0.4]) is False
        assert infer_movable_prior("unknown_widget", [0.2, 0.2, 0.2]) is True
    finally:
        brain.close()


def test_mcp_inprocess_restores_persisted_scene(tmp_path):
    db_file = str(tmp_path / "mcp_restore.db")
    brain = RightHemisphere(memory_path=db_file, lightweight=True)
    try:
        brain.load_scene_graph_to_workspace(_metric_room_scene(), space_id=1, scale_m=1.0)
    finally:
        brain.close()

    server = HVWEMCPServer(memory_path=db_file, lightweight=True)
    try:
        resp = server.handle_request({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "hvwe_world_state", "arguments": {}},
        })
        state = json.loads(resp["result"]["content"][0]["text"])
        assert state["scene_objects_count"] == 5
        carry = server.handle_request({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "hvwe_imagine_carry",
                "arguments": {
                    "obj_size": [0.3, 0.3, 0.3],
                    "start_xyz": [0.0, 0.0, -1.2],
                    "goal_xyz": [0.0, 0.0, 1.2],
                },
            },
        })
        payload = json.loads(carry["result"]["content"][0]["text"])
        assert carry["result"]["isError"] is False
        assert "can_pass" in payload
    finally:
        server.close()
