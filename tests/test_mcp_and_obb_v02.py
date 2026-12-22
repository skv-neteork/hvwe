"""Tests for HVWE v0.2 Epic 2: 2D OBB SAT in imagine_carry_in_scene & thin MCP stdio server."""
import io
import json
import math
import numpy as np

from hvwe.mcp_server import HVWEMCPServer
from hvwe.mental_workspace import _obb_aabb_clearance_xz
from hvwe.sdk import RightHemisphere


def _make_doorway_scene(gap_width_m: float, corridor_half_x: float = 1.6):
    """Стена на z=0 с проёмом шириной gap_width_m по центру x=0 и боковыми стенами коридора (без обхода)."""
    half_gap = gap_width_m / 2.0
    left_w = max(0.2, corridor_half_x - half_gap)
    right_w = max(0.2, corridor_half_x - half_gap)
    return [
        {
            "id": "wall_left",
            "label": "wall",
            "xyz": [-(half_gap + left_w / 2.0), 1.0, 0.0],
            "size": [left_w, 2.0, 0.2],
            "solid": True,
            "movable": False,
        },
        {
            "id": "wall_right",
            "label": "wall",
            "xyz": [+(half_gap + right_w / 2.0), 1.0, 0.0],
            "size": [right_w, 2.0, 0.2],
            "solid": True,
            "movable": False,
        },
        {
            "id": "corridor_left",
            "label": "wall",
            "xyz": [-corridor_half_x, 1.0, 0.0],
            "size": [0.2, 2.0, 5.2],
            "solid": True,
            "movable": False,
        },
        {
            "id": "corridor_right",
            "label": "wall",
            "xyz": [+corridor_half_x, 1.0, 0.0],
            "size": [0.2, 2.0, 5.2],
            "solid": True,
            "movable": False,
        },
        {
            "id": "corridor_back",
            "label": "wall",
            "xyz": [0.0, 1.0, -2.6],
            "size": [corridor_half_x * 2.0 + 0.2, 2.0, 0.2],
            "solid": True,
            "movable": False,
        },
        {
            "id": "corridor_front",
            "label": "wall",
            "xyz": [0.0, 1.0, +2.6],
            "size": [corridor_half_x * 2.0 + 0.2, 2.0, 0.2],
            "solid": True,
            "movable": False,
        },
    ]


def test_obb_sat_narrow_doorway_passes_rotated_90_and_fails_crosswise(tmp_path):
    """Стол 1.4x0.6 м не проходит поперёк (0°) через проём 0.9 м, но проходит боком (90°)."""
    brain = RightHemisphere(memory_path=str(tmp_path / "obb.db"), lightweight=True)
    try:
        scene = _make_doorway_scene(gap_width_m=0.9)
        brain.load_scene_graph_to_workspace(scene)

        res_0 = brain.workspace._plan_scene_footprint_path(
            np.array([0.0, 0.0, -1.5]),
            np.array([0.0, 0.0, 1.5]),
            footprint_hx=0.7,
            footprint_hz=0.3,
            obb_angles_deg=[0.0],
        )
        assert res_0["feasible"] is False

        res_carry = brain.imagine_carry_in_scene(
            obj_size=[1.4, 0.8, 0.6],
            start_xyz=[0.0, 0.0, -1.5],
            goal_xyz=[0.0, 0.0, 1.5],
            scene_graph=scene,
        )
        assert res_carry["can_pass"] is True
        assert res_carry["fits_straight"] is False
        assert res_carry["rotation_required"] is True
        assert res_carry["yaw_deg"] == 90
        assert res_carry["chosen_yaw_deg"] == 90.0
    finally:
        brain.close()


def test_obb_sat_too_narrow_doorway_fails_at_all_angles(tmp_path):
    """Через проём 0.4 м стол 1.4x0.6 м не проходит ни под каким углом."""
    brain = RightHemisphere(memory_path=str(tmp_path / "obb_fail.db"), lightweight=True)
    try:
        scene = _make_doorway_scene(gap_width_m=0.4)
        res = brain.imagine_carry_in_scene(
            obj_size=[1.4, 0.8, 0.6],
            start_xyz=[0.0, 0.0, -1.5],
            goal_xyz=[0.0, 0.0, 1.5],
            scene_graph=scene,
        )
        assert res["can_pass"] is False
        assert res["chosen_yaw_deg"] is None
    finally:
        brain.close()


def test_obb_sat_45deg_exact_separation():
    """Проверка 2D SAT под углом 45°: диагональный зазор точнее консервативного AABB."""
    clr = _obb_aabb_clearance_xz(0.0, 0.0, 0.5, 0.1, math.radians(45.0), 0.35, -0.35, 0.1, 0.1)
    assert clr > 0.0


def test_mcp_server_all_6_tools_and_jsonrpc_stdio(tmp_path):
    """Интеграционный тест всех 6 MCP-инструментов через JSON-RPC 2.0 + stdio."""
    db_file = str(tmp_path / "mcp_world.db")
    server = HVWEMCPServer(memory_path=db_file, lightweight=True)
    try:
        init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp["result"]["serverInfo"]["name"] == "hvwe-mcp"

        list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        assert tool_names == [
            "hvwe_world_state",
            "hvwe_recognize_room",
            "hvwe_imagine_walk",
            "hvwe_imagine_carry",
            "hvwe_world_diff",
            "hvwe_checkout_at",
        ]

        emb = np.zeros(384, dtype=np.float32)
        emb[:64] = 1.0 / 8.0
        room_objs = [{"id": "c1", "label": "chair", "xyz": [1.0, 0.0, 1.0], "size": [0.5, 0.8, 0.5], "visual_emb": emb}]
        server.brain.register_room_from_scene_graph("kitchen", room_objs)
        c1 = server.brain.world_history.record_commit(
            "space_1", {"snapshot": {"1": {"label": "chair", "xyz": [1.0, 0.0, 1.0]}}}, timestamp=1000.0
        )
        c2 = server.brain.world_history.record_commit(
            "space_1", {"added": {"2": {"label": "cup", "xyz": [0.2, 0.8, 0.3]}}}, timestamp=1010.0
        )

        def call(tool_name, arguments, req_id):
            r = server.handle_request({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            })
            return r["result"]["isError"], json.loads(r["result"]["content"][0]["text"])

        is_err, st = call("hvwe_world_state", {}, 3)
        assert not is_err
        assert st["commits_count"] >= 2
        assert any(r["name"] == "kitchen" for r in st["rooms"])

        is_err, rec = call("hvwe_recognize_room", {"objects_or_vec": emb.tolist(), "min_sim": 0.5}, 4)
        assert not is_err
        assert rec["matched"] is True
        assert rec["room"]["room_name"] == "kitchen"

        door_scene = _make_doorway_scene(0.9)
        is_err, wres = call("hvwe_imagine_walk", {"start_xyz": [0, 0, -1.5], "goal_xyz": [0, 0, 1.5], "scene_graph": door_scene}, 5)
        assert not is_err
        assert (wres.get("can_pass") if "can_pass" in wres else wres.get("feasible")) is True

        is_err, cres = call(
            "hvwe_imagine_carry",
            {"obj_size": [1.4, 0.8, 0.6], "start_xyz": [0, 0, -1.5], "goal_xyz": [0, 0, 1.5], "scene_graph": door_scene},
            6,
        )
        assert not is_err
        assert cres["can_pass"] is True
        assert cres["chosen_yaw_deg"] == 90.0

        is_err, dres = call("hvwe_world_diff", {"t1": c1, "t2": c2}, 7)
        assert not is_err
        assert "2" in dres["added"]
        assert dres["n_changes"] == 1

        is_err, co = call("hvwe_checkout_at", {"commit_id_or_ts": c1}, 8)
        assert not is_err
        assert list(co["objects"].keys()) == ["1"]

        is_err, err_obj = call("hvwe_checkout_at", {"commit_id_or_ts": "nonexistent_commit"}, 9)
        assert is_err is True
        assert "error" in err_obj

        in_buf = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}) + "\n")
        out_buf = io.StringIO()
        server.serve_stdio(stdin=in_buf, stdout=out_buf)
        out_msg = json.loads(out_buf.getvalue().strip())
        assert out_msg == {"jsonrpc": "2.0", "id": 10, "result": {}}
    finally:
        server.close()


def test_mcp_non_dict_json_returns_invalid_request(tmp_path):
    """Non-object JSON-RPC payloads must return -32600 instead of crashing."""
    server = HVWEMCPServer(memory_path=str(tmp_path / "mcp_invalid.db"), lightweight=True)
    try:
        for bad in ("str", [1, 2, 3], 123):
            resp = server.handle_request(bad)
            assert resp is not None
            assert resp["id"] is None
            assert resp["error"]["code"] == -32600
            assert resp["error"]["message"] == "Invalid Request"

        in_buf = io.StringIO('"str"\n[1, 2, 3]\n123\n')
        out_buf = io.StringIO()
        server.serve_stdio(stdin=in_buf, stdout=out_buf)
        lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        assert len(lines) == 3
        for msg in lines:
            assert msg["id"] is None
            assert msg["error"]["code"] == -32600
    finally:
        server.close()


def test_mcp_notification_without_id_produces_no_response(tmp_path):
    """JSON-RPC notifications without an id must be ignored and write nothing to stdout."""
    server = HVWEMCPServer(memory_path=str(tmp_path / "mcp_notify.db"), lightweight=True)
    try:
        assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None
        assert server.handle_request({"jsonrpc": "2.0", "method": "unknown/notify"}) is None

        in_buf = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled"}) + "\n"
        )
        out_buf = io.StringIO()
        server.serve_stdio(stdin=in_buf, stdout=out_buf)
        assert out_buf.getvalue() == ""
    finally:
        server.close()
