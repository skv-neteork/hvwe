"""Tests for HVWE v0.2 Epic 1: SQLite WAL, world_commits (diff/checkout_at), TTL pruning, batch flush."""
import sqlite3
import time
import pytest

from hvwe.property_memory import PropertyMemory
from hvwe.sdk import RightHemisphere
from hvwe.world_history import WorldDBConfig, WorldHistory, enable_wal


def test_sqlite_wal_mode_on_file_db(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    pm = PropertyMemory(db_path=db_file, auto_commit=False)
    try:
        mode = pm.conn.execute("PRAGMA journal_mode;").fetchone()[0].lower()
        assert mode == "wal"
    finally:
        pm.close()


def test_world_commits_diff_and_checkout_no_mutation(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    brain = RightHemisphere(memory_path=db_file, lightweight=True)
    try:
        wh = brain.world_history
        c1 = wh.record_commit(
            scene_id="room_1",
            delta={"snapshot": {"1": {"label": "chair", "xyz": [0.0, 0.0, 1.0]}}},
            summary="initial scan",
            timestamp=1000.0,
        )
        c2 = wh.record_commit(
            scene_id="room_1",
            delta={
                "updated": {"1": {"xyz": [0.5, 0.0, 1.0]}},
                "added": {"2": {"label": "mug", "xyz": [0.2, 0.8, 0.4]}},
            },
            summary="chair moved, mug added",
            timestamp=1010.0,
        )
        c3 = wh.record_commit(
            scene_id="room_1",
            delta={"removed": ["2"]},
            summary="mug removed",
            timestamp=1020.0,
        )

        # checkout_at по commit_id и по timestamp
        snap1 = brain.checkout_at(c1)
        assert snap1["commit_id"] == c1
        assert list(snap1["objects"].keys()) == ["1"]
        assert snap1["objects"]["1"]["xyz"] == [0.0, 0.0, 1.0]

        snap2 = brain.checkout_at(1015.0, scene_id="room_1")
        assert snap2["commit_id"] == c2
        assert set(snap2["objects"].keys()) == {"1", "2"}

        # Мутация возвращённого словаря не влияет на последующий checkout
        snap2["objects"]["1"]["xyz"][0] = 999.0
        snap2_again = brain.checkout_at(c2)
        assert snap2_again["objects"]["1"]["xyz"] == [0.5, 0.0, 1.0]

        # diff(t1, t2)
        d12 = brain.diff(c1, c2)
        assert d12["added"] == {"2": {"label": "mug", "xyz": [0.2, 0.8, 0.4]}}
        assert d12["removed"] == []
        assert "1" in d12["changed"]
        assert d12["n_changes"] == 2

        d23 = brain.diff(1010.0, 1020.0, scene_id="room_1")
        assert d23["removed"] == ["2"]
        assert d23["n_changes"] == 1
    finally:
        brain.close()


def test_ttl_pruning_commits_and_unconfirmed_properties(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    pm = PropertyMemory(db_path=db_file, auto_commit=True)
    wh = WorldHistory(pm.conn, config=WorldDBConfig(delta_ttl_sec=60.0))
    try:
        wh.record_commit("room_1", {"snapshot": {"1": {"xyz": [0, 0, 0]}}}, timestamp=100.0)
        wh.record_commit("room_1", {"added": {"2": {"xyz": [1, 0, 0]}}}, timestamp=110.0)
        wh.record_commit("room_1", {"added": {"3": {"xyz": [2, 0, 0]}}}, timestamp=200.0)

        res = wh.prune(now_ts=220.0, delta_ttl_sec=60.0)
        assert res["deleted_ttl"] == 2
        # Последний коммит (t=200) сохранён
        cnt = pm.conn.execute("SELECT COUNT(*) FROM world_commits").fetchone()[0]
        assert cnt == 1

        # Прунинг неподтверждённых наблюдений в PropertyMemory
        pm.observe_property("inst_old", "chair", "movable", True)
        pm.conn.execute("UPDATE prop_instances SET updated_at = 100.0")
        pm.conn.commit()
        pruned = pm.prune_stale(ttl_sec=60.0, now_ts=500.0)
        assert pruned >= 1
    finally:
        pm.close()


def test_property_memory_batch_flush(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    pm = PropertyMemory(db_path=db_file, auto_commit=False)
    try:
        for i in range(10):
            pm.teach_instance(f"obj_{i}", "chair", "movable", True)
        assert pm._dirty_writes == 10
        flushed = pm.flush()
        assert flushed == 10
        assert pm._dirty_writes == 0
    finally:
        pm.close()

    # Проверяем, что данные реально сохранились на диске
    pm2 = PropertyMemory(db_path=db_file, auto_commit=True)
    try:
        props = pm2.get_effective_properties("obj_9", "chair")
        assert props["movable"]["value"] is True
    finally:
        pm2.close()
