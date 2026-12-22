"""Tests for HVWE v0.2 Epic 1: SQLite WAL, world_commits (diff/checkout_at), TTL pruning, batch flush."""
import sqlite3
import pytest

from hvwe.property_memory import PropertyMemory
from hvwe.sdk import RightHemisphere
from hvwe.world_history import WorldDBConfig, WorldHistory, enable_wal


def test_sqlite_wal_mode_and_busy_timeout(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    pm = PropertyMemory(db_path=db_file, auto_commit=False)
    try:
        mode = pm.conn.execute("PRAGMA journal_mode;").fetchone()[0].lower()
        timeout = pm.conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert mode == "wal"
        assert int(timeout) == 30000
        with pytest.raises(ValueError):
            enable_wal(pm.conn, synchronous="INVALID_MODE")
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

        snap1 = brain.checkout_at(c1)
        assert snap1["commit_id"] == c1
        assert list(snap1["objects"].keys()) == ["1"]
        assert snap1["objects"]["1"]["xyz"] == [0.0, 0.0, 1.0]

        snap2 = brain.checkout_at(1015.0, scene_id="room_1")
        assert snap2["commit_id"] == c2
        assert set(snap2["objects"].keys()) == {"1", "2"}

        snap2["objects"]["1"]["xyz"][0] = 999.0
        snap2_again = brain.checkout_at(c2)
        assert snap2_again["objects"]["1"]["xyz"] == [0.5, 0.0, 1.0]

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


def test_prune_squash_preserves_all_objects_in_checkout(tmp_path):
    """После prune() checkout_at() на выживший коммит не теряет объекты из удалённых ранних коммитов."""
    db_file = str(tmp_path / "world.hvwe.db")
    pm = PropertyMemory(db_path=db_file, auto_commit=True)
    wh = WorldHistory(pm.conn, config=WorldDBConfig(delta_ttl_sec=60.0))
    try:
        wh.record_commit("room_1", {"snapshot": {"1": {"label": "table", "xyz": [0, 0, 0]}}}, timestamp=100.0)
        wh.record_commit("room_1", {"added": {"2": {"label": "chair", "xyz": [1, 0, 0]}}}, timestamp=110.0)
        c3 = wh.record_commit("room_1", {"added": {"3": {"label": "lamp", "xyz": [2, 0, 0]}}}, timestamp=200.0)

        res = wh.prune(now_ts=220.0, delta_ttl_sec=60.0)
        assert res["deleted_ttl"] == 2
        assert pm.conn.execute("SELECT COUNT(*) FROM world_commits").fetchone()[0] == 1

        # parent_id первого выжившего коммита сброшен в NULL, а все 3 объекта сохранены
        parent_id = pm.conn.execute("SELECT parent_id FROM world_commits WHERE commit_id = ?", (c3,)).fetchone()[0]
        assert parent_id is None
        snap = wh.checkout_at(c3)
        assert set(snap["objects"].keys()) == {"1", "2", "3"}
        assert snap["objects"]["1"]["label"] == "table"
        assert snap["objects"]["2"]["label"] == "chair"
        assert snap["objects"]["3"]["label"] == "lamp"
    finally:
        pm.close()


def test_prune_stale_preserves_prior_and_clears_prefetch_cache(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    pm = PropertyMemory(db_path=db_file, auto_commit=True)
    try:
        # Неподтверждённое наблюдение -> должно удалиться
        pm.observe_property("inst_old", "chair", "movable", True)
        # Явно обученный PRIOR -> должен выжить
        pm.teach_instance("inst_prior", "chair", "movable", True)
        pm.conn.execute("UPDATE prop_instances SET updated_at = 100.0")
        pm.conn.commit()

        if hasattr(pm, "_prefetch_cache") and isinstance(pm._prefetch_cache, dict):
            pm._prefetch_cache["dummy"] = {"k": "v"}

        pruned = pm.prune_stale(ttl_sec=60.0, now_ts=500.0)
        assert pruned == 1

        rows = pm.conn.execute("SELECT obj_id, status FROM prop_instances").fetchall()
        obj_ids = {r[0] for r in rows}
        assert "inst_old" not in obj_ids
        assert "inst_prior" in obj_ids
        if hasattr(pm, "_prefetch_cache"):
            assert len(pm._prefetch_cache) == 0
    finally:
        pm.close()


def test_property_memory_batch_flush_and_idempotent_close(tmp_path):
    db_file = str(tmp_path / "world.hvwe.db")
    pm = PropertyMemory(db_path=db_file, auto_commit=False)
    for i in range(10):
        pm.teach_instance(f"obj_{i}", "chair", "movable", True)
    assert pm._dirty_writes == 10
    flushed = pm.flush()
    assert flushed == 10
    assert pm._dirty_writes == 0

    # Повторные close() и flush() после close() не падают
    pm.close()
    pm.close()
    assert pm.flush() == 0

    pm2 = PropertyMemory(db_path=db_file, auto_commit=True)
    try:
        props = pm2.get_effective_properties("obj_9", "chair")
        assert props["movable"]["value"] is True
    finally:
        pm2.close()


def test_right_hemisphere_e2e_world_commits_and_consolidation(tmp_path):
    """E2E: RightHemisphere -> step() наполняет world_commits -> diff()/checkout_at() + sleep_consolidate()."""
    db_file = str(tmp_path / "world.hvwe.db")
    brain = RightHemisphere(memory_path=db_file, lightweight=True)
    try:
        assert brain.property_memory.auto_commit is False
        brain.step([
            {"external_ref": 1, "name": "chair", "local_coords": [1.0, 0.0, 2.0]},
            {"external_ref": 2, "name": "table", "local_coords": [2.0, 0.0, 3.0]},
        ])
        cnt1 = brain.property_memory.conn.execute("SELECT COUNT(*) FROM world_commits").fetchone()[0]
        assert cnt1 >= 1

        c1 = brain.property_memory.conn.execute(
            "SELECT commit_id FROM world_commits ORDER BY timestamp ASC, rowid ASC LIMIT 1"
        ).fetchone()[0]
        snap1 = brain.checkout_at(c1)
        assert len(snap1["objects"]) == 2

        # Записываем второе состояние и проверяем diff
        c2 = brain.world_history.record_commit(
            scene_id=snap1["scene_id"],
            delta={"added": {"99": {"label": "cup", "xyz": [0.5, 0.8, 1.0]}}},
            summary="cup appeared",
        )
        d = brain.diff(c1, c2)
        assert "99" in d["added"]
        assert d["n_changes"] == 1

        # sleep_consolidate() безопасно делает flush + prune
        brain.sleep_consolidate()
    finally:
        brain.close()
        brain.close()
