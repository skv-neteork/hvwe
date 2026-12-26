"""End-to-end CPU test: DeepSleepConsolidator -> SQLite DB -> sdk.py & mcp_server.py.

Verifies that an agent querying a persisted SQLite world DB via RightHemisphere (sdk.py)
and HVWEMCPServer (mcp_server.py) can answer:
  - What landmarks are in the space?
  - Which landmarks are static?
  - What moved?
While ensuring an unseen out-of-footprint landmark is NOT pruned.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hvwe.deep_sleep import DeepSleepConfig, EpisodeData, EpisodeObject
from hvwe.mcp_server import HVWEMCPServer
from hvwe.sdk import RightHemisphere


def test_deep_sleep_to_sqlite_sdk_and_mcp_query_e2e(tmp_path: Path):
    db_path = str(tmp_path / "office_world.db")

    # Observed floor footprints in XZ (meters)
    xs_full, zs_full = np.meshgrid(np.linspace(0.0, 6.0, 25), np.linspace(0.0, 6.0, 25))
    floor_v1 = np.stack([xs_full.ravel(), zs_full.ravel()], axis=1)
    # Visit 2 only observes x in [0, 3.5], z in [0, 3.5] (far_cabinet at (5.5, 5.5) is outside footprint!)
    floor_v2 = floor_v1[(floor_v1[:, 0] <= 3.5) & (floor_v1[:, 1] <= 3.5)]

    chair_emb = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float64)

    # 1. Consolidate 2 visits into SQLite DB via RightHemisphere.sleep_consolidate
    brain_write = RightHemisphere(memory_path=db_path, lightweight=True)
    brain_write.deep_sleep.config = DeepSleepConfig(enable_alignment=False)
    try:
        ep1 = EpisodeData(
            episode_id="visit_1",
            space_id=1,
            timestamp=1000.0,
            floor_xz=floor_v1,
            objects=[
                EpisodeObject("desk", np.array([1.2, 0.4, 1.5]), sigma_m=0.20),
                EpisodeObject("chair", np.array([1.5, 0.45, 2.2]), sigma_m=0.20, visual_emb=chair_emb),
                EpisodeObject("cabinet", np.array([5.5, 0.6, 5.5]), sigma_m=0.22),
            ],
        )
        rep1 = brain_write.sleep_consolidate(episodes=ep1)["deep_sleep"]
        assert rep1["created_count"] == 3

        # Visit 2: desk stays static, chair moves +1.2m -> MOVED_LANDMARK, cabinet is out-of-footprint -> NOT pruned
        ep2 = EpisodeData(
            episode_id="visit_2",
            space_id=1,
            timestamp=2000.0,
            floor_xz=floor_v2,
            objects=[
                EpisodeObject("desk", np.array([1.22, 0.4, 1.48]), sigma_m=0.18),
                EpisodeObject("chair", np.array([2.7, 0.45, 2.2]), sigma_m=0.18, visual_emb=chair_emb),
            ],
        )
        rep2 = brain_write.sleep_consolidate(episodes=ep2)["deep_sleep"]
        assert rep2["merged_count"] == 1
        assert rep2["pruned_noise"] == 0
        assert any(a["kind"] == "MOVED_LANDMARK" and a["label"] == "chair" for a in rep2["preserved_anomalies"])
    finally:
        brain_write.close()

    # 2. Reopen SQLite DB via sdk.py (RightHemisphere) and verify agent-level queries
    brain_read = RightHemisphere(memory_path=db_path, lightweight=True)
    try:
        landmarks = {lm.label: lm for lm in brain_read.deep_sleep.get_landmarks(space_id=1)}
        # What landmarks are in the space? (all 3 present, out-of-footprint cabinet NOT pruned!)
        assert set(landmarks.keys()) == {"desk", "chair", "cabinet"}
        # Which are static?
        static_labels = [lbl for lbl, lm in landmarks.items() if lm.permanence == "static_landmark"]
        assert static_labels == ["desk"]
        # What moved?
        moved_labels = [lbl for lbl, lm in landmarks.items() if lm.moved_count >= 1 and lm.permanence == "movable"]
        assert moved_labels == ["chair"]
        assert landmarks["cabinet"].visits_absent == 0

        # WorldHistory diff between visit 1 and visit 2 timestamps
        diff_sdk = brain_read.diff(1000.0, 2000.0, scene_id="space_1")
        assert diff_sdk["removed"] == []
        moved_in_diff = [
            v["after"]["label"]
            for v in diff_sdk["changed"].values()
            if v["after"].get("moved") is True
        ]
        assert moved_in_diff == ["chair"]
    finally:
        brain_read.close()

    # 3. Query the exact same SQLite DB via HVWEMCPServer (JSON-RPC 2.0 / MCP tools)
    srv = HVWEMCPServer(memory_path=db_path, lightweight=True)
    try:
        resp_state = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "hvwe_world_state", "arguments": {"include_objects": True, "space_id": 1}},
            }
        )
        assert resp_state is not None and not resp_state["result"]["isError"]
        state_payload = json.loads(resp_state["result"]["content"][0]["text"])
        mcp_lms = {lm["label"]: lm for lm in state_payload["landmarks"]}
        assert set(mcp_lms.keys()) == {"desk", "chair", "cabinet"}
        assert mcp_lms["desk"]["permanence"] == "static_landmark"
        assert mcp_lms["chair"]["permanence"] == "movable"
        assert mcp_lms["chair"]["status"] == "moved"
        assert mcp_lms["cabinet"]["visits_absent"] == 0

        resp_diff = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "hvwe_world_diff",
                    "arguments": {"t1": 1000.0, "t2": 2000.0, "scene_id": "space_1"},
                },
            }
        )
        assert resp_diff is not None and not resp_diff["result"]["isError"]
        diff_payload = json.loads(resp_diff["result"]["content"][0]["text"])
        assert diff_payload["removed"] == []
        assert any(
            entry["after"].get("label") == "chair" and entry["after"].get("moved") is True
            for entry in diff_payload["changed"].values()
        )
    finally:
        srv.close()
