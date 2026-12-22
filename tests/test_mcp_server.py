"""MCP-сервер: протокол JSON-RPC, валидация, лимиты, устойчивость к мусору."""
import io
import json

import pytest
from hvwe_adapters.mcp_server import HVWEMCPServer


@pytest.fixture(scope="module")
def srv():
    return HVWEMCPServer(vector_dim=64, max_objects=4, max_actions=3, max_duration_sec=2.0)


def rpc(srv, method, params=None, id=1, **extra):
    req = {"jsonrpc": "2.0", "id": id, "method": method}
    if params is not None:
        req["params"] = params
    req.update(extra)
    return srv.handle_request(req)


def call(srv, name, args):
    return rpc(srv, "tools/call", {"name": name, "arguments": args})


def code(resp):
    return resp["error"]["code"]


GOOD_OBJ = [{"name": "b", "pos": [0, 0.05, 0], "size": [0.1, 0.1, 0.1]}]
GOOD_ACT = [{"do": "push", "target": "b", "vel": [1, 0, 0]}]


def test_initialize_ping_list(srv):
    r = rpc(srv, "initialize", {"protocolVersion": "2024-11-05"})
    assert r["result"]["serverInfo"]["name"] == "hvwe-right-hemisphere"
    assert rpc(srv, "ping")["result"] == {}
    names = {t["name"] for t in rpc(srv, "tools/list")["result"]["tools"]}
    assert names == {"hvwe_imagine_3d", "hvwe_get_world_and_drives", "hvwe_propose_hypothesis", "hvwe_filter_action"}


def test_notifications_get_no_response(srv):
    assert srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.handle_request({"jsonrpc": "2.0", "method": "no/such"}) is None
    assert srv.handle_request({"jsonrpc": "2.0", "method": "tools/call", "params": "bad"}) is None


@pytest.mark.parametrize("bad", [[1, 2], "str", 5, None, []])
def test_non_dict_request_is_invalid(srv, bad):
    assert code(srv.handle_request(bad)) == -32600


def test_bad_envelope(srv):
    assert code(srv.handle_request({"id": 1, "method": "ping"})) == -32600           # нет jsonrpc
    assert code(srv.handle_request({"jsonrpc": "2.0", "id": 1})) == -32600            # нет method
    assert code(srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": 5})) == -32600
    assert code(srv.handle_request({"jsonrpc": "2.0", "id": [1], "method": "ping"})) == -32600


def test_unknown_method(srv):
    assert code(rpc(srv, "does/not/exist")) == -32601


@pytest.mark.parametrize("params", ["str", [1], 5])
def test_non_dict_params(srv, params):
    assert code(rpc(srv, "tools/call", params)) == -32602


def test_tools_call_bad_params(srv):
    assert code(rpc(srv, "tools/call", {})) == -32602
    assert code(rpc(srv, "tools/call", {"name": 5})) == -32602
    assert code(rpc(srv, "tools/call", {"name": "hvwe_imagine_3d", "arguments": [1]})) == -32602
    assert code(rpc(srv, "tools/call", {"name": "nope", "arguments": {}})) == -32602


def test_imagine_happy_path(srv):
    r = call(srv, "hvwe_imagine_3d", {"objects": GOOD_OBJ, "actions": GOOD_ACT, "duration_sec": 1.0})
    out = json.loads(r["result"]["content"][0]["text"])
    assert out["final_state"]["b"]["coords"][0] > 0.05


@pytest.mark.parametrize("args", [
    {"objects": "x", "actions": []},
    {"objects": [1], "actions": []},
    {"objects": [{"name": "b", "size": [0, 1, 1]}], "actions": []},
    {"objects": [{"name": "b", "pos": [0, 0]}], "actions": []},
    {"objects": [{"name": "b", "pos": [0, "a", 0]}], "actions": []},
    {"objects": [{"name": "b", "pos": [0, float("nan"), 0]}], "actions": []},
    {"objects": [{"name": "b", "pos": [0, True, 0]}], "actions": []},
    {"objects": [{"name": "b", "hack": 1}], "actions": []},
    {"objects": [{"name": ""}], "actions": []},
    {"objects": [{"name": "b"}, {"name": "b"}], "actions": []},
    {"objects": GOOD_OBJ, "actions": [{"do": "teleport", "target": "b"}]},
    {"objects": GOOD_OBJ, "actions": [{"do": "push", "target": "b"}]},
    {"objects": GOOD_OBJ, "actions": [{"do": "push", "target": "b", "vel": [1e9, 0, 0]}]},
    {"objects": GOOD_OBJ, "actions": "x"},
    {"objects": GOOD_OBJ},
    {"objects": GOOD_OBJ, "actions": [], "extra": 1},
    {"objects": GOOD_OBJ, "actions": [], "duration_sec": "1"},
    {"objects": GOOD_OBJ, "actions": [], "duration_sec": -1},
])
def test_imagine_rejects_bad_arguments(srv, args):
    assert code(call(srv, "hvwe_imagine_3d", args)) == -32602


def test_limits(srv):
    too_many = [{"name": f"o{i}"} for i in range(5)]
    assert code(call(srv, "hvwe_imagine_3d", {"objects": too_many, "actions": []})) == -32602
    assert code(call(srv, "hvwe_imagine_3d", {"objects": GOOD_OBJ, "actions": GOOD_ACT * 4})) == -32602
    assert code(call(srv, "hvwe_imagine_3d", {"objects": GOOD_OBJ, "actions": [], "duration_sec": 2.5})) == -32602
    ok = call(srv, "hvwe_imagine_3d", {"objects": GOOD_OBJ, "actions": [], "duration_sec": 2.0})
    assert "result" in ok


def test_filter_action_validation(srv):
    assert code(call(srv, "hvwe_filter_action", {})) == -32602
    assert code(call(srv, "hvwe_filter_action", {"target_id": "1"})) == -32602
    assert code(call(srv, "hvwe_filter_action", {"target_id": 1, "urgency": 5})) == -32602
    assert code(call(srv, "hvwe_filter_action", {"target_id": 1, "critical_override": "yes"})) == -32602
    r = call(srv, "hvwe_filter_action", {"target_id": 1, "urgency": 0.3})
    assert "result" in r and not r["result"].get("isError")


def test_propose_hypothesis_validation(srv):
    assert code(call(srv, "hvwe_propose_hypothesis", {"snapshot_id": 1})) == -32602
    assert code(call(srv, "hvwe_propose_hypothesis",
                     {"snapshot_id": "x", "source_a": "a", "target_b": "b", "outcome_val": 1})) == -32602


def test_world_snapshot_runs(srv):
    r = call(srv, "hvwe_get_world_and_drives", {})
    assert "result" in r
    assert code(call(srv, "hvwe_get_world_and_drives", {"x": 1})) == -32602


def test_response_id_is_echoed(srv):
    assert rpc(srv, "ping", id="abc")["id"] == "abc"


def run_stdio(srv, text):
    out = io.StringIO()
    srv.serve_stdio(stdin=io.StringIO(text), stdout=out)
    return [json.loads(l) for l in out.getvalue().splitlines()]


def test_stdio_survives_garbage(srv):
    lines = [
        "{not json",
        "",
        "[1,2,3]",
        '"just a string"',
        '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":"x"}',
        '{"jsonrpc":"2.0","method":"notifications/initialized"}',
        '{"jsonrpc":"2.0","id":8,"method":"nope"}',
        '{"jsonrpc":"2.0","id":9,"method":"ping"}',
    ]
    resp = run_stdio(srv, "\n".join(lines) + "\n")
    codes = [r.get("error", {}).get("code") for r in resp]
    assert codes == [-32700, -32600, -32600, -32602, -32601, None]
    assert resp[-1]["id"] == 9 and resp[-1]["result"] == {}


def test_stdio_oversized_line():
    small = HVWEMCPServer(vector_dim=64, max_line_bytes=200)
    big = '{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":"' + "a" * 1000 + '"}}'
    resp = run_stdio(small, big + '\n{"jsonrpc":"2.0","id":2,"method":"ping"}\n')
    assert resp[0]["error"]["code"] == -32600
    assert resp[1]["id"] == 2
