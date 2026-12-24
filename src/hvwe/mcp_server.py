"""HVWE v0.2 — Thin pure-CPU JSON-RPC 2.0 / MCP stdio server over RightHemisphere."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, TextIO

from .sdk import RightHemisphere

SERVER_NAME = "hvwe-mcp"
SERVER_VERSION = "0.3.0"
PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "hvwe_world_state",
        "description": "Compact state of the current HVWE world: known rooms, active objects, and commit count.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_objects": {"type": "boolean", "default": True},
                "space_id": {"type": "integer"},
            },
        },
    },
    {
        "name": "hvwe_recognize_room",
        "description": "Recognize the current room from observed objects or a visual embedding vector.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "objects_or_vec": {"description": "List of object dicts or numeric embedding vector."},
                "min_sim": {"type": "number", "default": 0.55},
            },
            "required": ["objects_or_vec"],
        },
    },
    {
        "name": "hvwe_imagine_walk",
        "description": "Check walkability of a path from start_xyz to goal_xyz in the loaded or provided 3D scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "goal_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "scene_graph": {"type": "array"},
                "agent_radius_m": {"type": "number", "default": 0.25},
                "allow_push_movable": {"type": "boolean", "default": True},
                "slope_deg": {"type": "number", "default": 0.0},
            },
            "required": ["start_xyz", "goal_xyz"],
        },
    },
    {
        "name": "hvwe_imagine_carry",
        "description": "Check carrying a bulky object [w, h, d] from start_xyz to goal_xyz using 2D OBB SAT rotation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "obj_size": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "start_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "goal_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "scene_graph": {"type": "array"},
                "allow_tilt": {"type": "boolean", "default": True},
                "allow_push_movable": {"type": "boolean", "default": True},
                "cargo_mass_kg": {"type": "number", "default": 0.0},
            },
            "required": ["obj_size", "start_xyz", "goal_xyz"],
        },
    },
    {
        "name": "hvwe_world_diff",
        "description": "Return compact diff of world state between two commit IDs or timestamps (t1, t2).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "t1": {"description": "Start commit_id or unix timestamp."},
                "t2": {"description": "End commit_id or unix timestamp."},
                "scene_id": {"type": "string"},
            },
            "required": ["t1", "t2"],
        },
    },
    {
        "name": "hvwe_checkout_at",
        "description": "Non-destructive snapshot of world state at a past commit_id or timestamp.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "commit_id_or_ts": {"description": "Target commit_id or unix timestamp."},
                "scene_id": {"type": "string"},
            },
            "required": ["commit_id_or_ts"],
        },
    },
]


class HVWEMCPServer:
    """Thin JSON-RPC 2.0 / MCP stdio server wrapping a RightHemisphere instance."""

    def __init__(
        self,
        brain: Optional[RightHemisphere] = None,
        memory_path: str = ":memory:",
        lightweight: bool = True,
    ) -> None:
        self._owns_brain = brain is None
        self.brain = brain if brain is not None else RightHemisphere(
            memory_path=memory_path, lightweight=lightweight
        )

    def close(self) -> None:
        if self._owns_brain and self.brain is not None:
            self.brain.close()

    def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        b = self.brain
        if name == "hvwe_world_state":
            include_objects = bool(args.get("include_objects", True))
            rooms = [
                {"space_id": int(sid), "name": str(rname)}
                for sid, rname in sorted(getattr(b.hippocampus, "space_names", {}).items())
            ]
            commits_count = int(
                b.property_memory.conn.execute("SELECT COUNT(*) FROM world_commits").fetchone()[0]
            )
            state: Dict[str, Any] = {
                "tick": int(b.tick),
                "current_space_id": int(b.current_space_id),
                "rooms": rooms,
                "scene_objects_count": len(getattr(b.workspace, "_scene_objects", [])),
                "commits_count": commits_count,
            }
            if include_objects:
                state["active_objects"] = [
                    {
                        "id": int(oid),
                        "label": b.resolve_instance_label(oid),
                        "blueprint_id": int(inst.blueprint_id),
                        "xyz": [round(float(x), 4) for x in inst.coords],
                    }
                    for oid, inst in b.core.instances.items()
                    if oid != b.self_id and inst.vis_state != 3
                ]
                ds = getattr(b, "deep_sleep", None)
                if ds is not None and hasattr(ds, "get_landmarks"):
                    sid_arg = args.get("space_id")
                    lms = ds.get_landmarks(space_id=int(sid_arg) if sid_arg is not None else None)
                    state["landmarks"] = [lm.to_dict() for lm in lms]
            ws = getattr(b, "workspace", None)
            if ws is not None:
                state["scale_m"] = float(getattr(ws, "_scene_scale_m", 1.0))
                state["scale_source"] = str(getattr(ws, "_scene_scale_source", "default"))
            return state

        if name == "hvwe_recognize_room":
            if "objects_or_vec" not in args:
                raise ValueError("Missing required parameter: objects_or_vec")
            min_sim = float(args.get("min_sim", 0.55))
            res = b.recognize_current_room(args["objects_or_vec"], min_sim=min_sim)
            return {"matched": res is not None, "room": res}

        if name == "hvwe_imagine_walk":
            for k in ("start_xyz", "goal_xyz"):
                if k not in args:
                    raise ValueError(f"Missing required parameter: {k}")
            return b.imagine_walk_in_scene(
                start_xyz=args["start_xyz"],
                goal_xyz=args["goal_xyz"],
                scene_graph=args.get("scene_graph"),
                agent_radius_m=float(args.get("agent_radius_m", 0.25)),
                allow_push_movable=bool(args.get("allow_push_movable", True)),
                slope_deg=float(args.get("slope_deg", 0.0)),
            )

        if name == "hvwe_imagine_carry":
            for k in ("obj_size", "start_xyz", "goal_xyz"):
                if k not in args:
                    raise ValueError(f"Missing required parameter: {k}")
            return b.imagine_carry_in_scene(
                obj_size=args["obj_size"],
                start_xyz=args["start_xyz"],
                goal_xyz=args["goal_xyz"],
                scene_graph=args.get("scene_graph"),
                allow_tilt=bool(args.get("allow_tilt", True)),
                allow_push_movable=bool(args.get("allow_push_movable", True)),
                cargo_mass_kg=float(args.get("cargo_mass_kg", 0.0)),
            )

        if name == "hvwe_world_diff":
            for k in ("t1", "t2"):
                if k not in args:
                    raise ValueError(f"Missing required parameter: {k}")
            res = b.diff(args["t1"], args["t2"], scene_id=args.get("scene_id"))
            if res.get("from_commit") is None and res.get("to_commit") is None:
                raise KeyError(f"No commits found for t1={args['t1']!r}, t2={args['t2']!r}")
            return res

        if name == "hvwe_checkout_at":
            if "commit_id_or_ts" not in args:
                raise ValueError("Missing required parameter: commit_id_or_ts")
            res = b.checkout_at(args["commit_id_or_ts"], scene_id=args.get("scene_id"))
            if res.get("commit_id") is None:
                raise KeyError(f"Unknown commit or timestamp: {args['commit_id_or_ts']!r}")
            return res

        raise KeyError(f"Unknown tool: {name}")

    def handle_request(self, req: Any) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC 2.0 request dict; returns response dict or None for notifications."""
        if not isinstance(req, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        # JSON-RPC notifications omit the "id" member and must produce no response.
        if "id" not in req:
            return None

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                err_payload = {"error": type(exc).__name__, "message": str(exc)}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        """Run line-delimited JSON-RPC 2.0 loop over stdio with guaranteed DB flush + close."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        try:
            for raw_line in in_stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError as exc:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                else:
                    resp = self.handle_request(req)
                if resp is not None:
                    out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    out_stream.flush()
        finally:
            self.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="hvwe-mcp", description="HVWE MCP stdio server")
    parser.add_argument(
        "--db",
        default=os.environ.get("HVWE_DB_PATH", ":memory:"),
        help="Path to SQLite world DB (default: $HVWE_DB_PATH or :memory:)",
    )
    args = parser.parse_args(argv)
    server = HVWEMCPServer(memory_path=args.db, lightweight=True)
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
