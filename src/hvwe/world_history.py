"""HVWE v0.2 — SQLite WAL + Git-like event-sourcing history for the physical world."""
from __future__ import annotations

import copy
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class WorldDBConfig:
    """Единый конфиг для world.hvwe.db (WAL, TTL/decay прунинг, batching)."""
    wal_mode: bool = True
    synchronous: str = "NORMAL"
    unconfirmed_ttl_sec: float = 3600.0
    delta_ttl_sec: float = 86400.0 * 7
    max_commits_per_scene: int = 10000
    min_confidence_keep: float = 0.55
    auto_commit_properties: bool = False


def enable_wal(conn: sqlite3.Connection, synchronous: str = "NORMAL") -> str:
    """Переводит SQLite-соединение в WAL mode (безопасно для :memory: и файловых БД)."""
    cur = conn.execute("PRAGMA journal_mode=WAL;")
    mode = cur.fetchone()
    conn.execute(f"PRAGMA synchronous={synchronous};")
    return str(mode[0]).lower() if mode else "unknown"


class WorldHistory:
    """Event-sourcing журнал коммитов состояния мира (`world_commits`)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        config: Optional[WorldDBConfig] = None,
    ) -> None:
        self.conn = conn
        self.config = config or WorldDBConfig()
        if self.config.wal_mode:
            enable_wal(self.conn, synchronous=self.config.synchronous)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS world_commits (
                commit_id  TEXT PRIMARY KEY,
                parent_id  TEXT,
                timestamp  REAL NOT NULL,
                scene_id   TEXT NOT NULL,
                delta_json TEXT NOT NULL,
                summary    TEXT NOT NULL DEFAULT ''
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_world_commits_scene_ts "
            "ON world_commits(scene_id, timestamp)"
        )
        self.conn.commit()

    def _latest_commit_id(self, scene_id: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT commit_id FROM world_commits WHERE scene_id = ? "
            "ORDER BY timestamp DESC, rowid DESC LIMIT 1",
            (str(scene_id),),
        ).fetchone()
        return row[0] if row else None

    def record_commit(
        self,
        scene_id: str,
        delta: Dict[str, Any],
        summary: str = "",
        timestamp: Optional[float] = None,
        parent_id: Optional[str] = None,
        commit_id: Optional[str] = None,
    ) -> str:
        """Записывает новый коммит дельты в world_commits."""
        cid = commit_id or uuid.uuid4().hex[:12]
        ts = float(time.time() if timestamp is None else timestamp)
        pid = parent_id if parent_id is not None else self._latest_commit_id(scene_id)
        payload = json.dumps(delta, ensure_ascii=False, separators=(",", ":"))
        self.conn.execute(
            "INSERT INTO world_commits (commit_id, parent_id, timestamp, scene_id, delta_json, summary) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (cid, pid, ts, str(scene_id), payload, summary),
        )
        self.conn.commit()
        return cid

    def _resolve_ref(
        self, ref: Union[str, float, int], scene_id: Optional[str] = None
    ) -> Optional[Tuple[str, float, str]]:
        """Возвращает (commit_id, timestamp, scene_id) по commit_id или timestamp."""
        if isinstance(ref, str):
            row = self.conn.execute(
                "SELECT commit_id, timestamp, scene_id FROM world_commits WHERE commit_id = ?",
                (ref,),
            ).fetchone()
            if row:
                return (row[0], float(row[1]), str(row[2]))
            try:
                ts_val = float(ref)
            except ValueError:
                return None
        else:
            ts_val = float(ref)

        if scene_id is not None:
            row = self.conn.execute(
                "SELECT commit_id, timestamp, scene_id FROM world_commits "
                "WHERE scene_id = ? AND timestamp <= ? "
                "ORDER BY timestamp DESC, rowid DESC LIMIT 1",
                (str(scene_id), ts_val),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT commit_id, timestamp, scene_id FROM world_commits "
                "WHERE timestamp <= ? ORDER BY timestamp DESC, rowid DESC LIMIT 1",
                (ts_val,),
            ).fetchone()
        return (row[0], float(row[1]), str(row[2])) if row else None

    def _apply_delta(self, state: Dict[str, Dict[str, Any]], delta: Dict[str, Any]) -> None:
        """Применяет одну дельту к локальному словарю объектов (без мутации внешних структур)."""
        if "snapshot" in delta and isinstance(delta["snapshot"], dict):
            state.clear()
            for oid, obj in delta["snapshot"].items():
                state[str(oid)] = copy.deepcopy(obj)
        for oid, obj in (delta.get("added") or {}).items():
            state[str(oid)] = copy.deepcopy(obj)
        for oid, patch in (delta.get("updated") or {}).items():
            key = str(oid)
            if key in state and isinstance(state[key], dict) and isinstance(patch, dict):
                state[key].update(copy.deepcopy(patch))
            else:
                state[key] = copy.deepcopy(patch)
        for oid in (delta.get("removed") or []):
            state.pop(str(oid), None)
        # Поддержка формата FamiliarSceneMonitor deltas
        for ev in (delta.get("deltas") or []):
            kind = ev.get("kind")
            ref = str(ev.get("ref", ev.get("id", "")))
            if not ref:
                continue
            if kind in ("NEW_OBJECT", "DISPLACED_OBJECT"):
                entry = state.get(ref, {"id": ref})
                if "label" in ev:
                    entry["label"] = ev["label"]
                if "to" in ev:
                    entry["xyz"] = copy.deepcopy(ev["to"])
                elif "xyz" in ev:
                    entry["xyz"] = copy.deepcopy(ev["xyz"])
                state[ref] = entry
            elif kind == "MISSING_OBJECT":
                state.pop(ref, None)

    def checkout_at(
        self,
        commit_id_or_ts: Union[str, float, int],
        scene_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Восстанавливает неизменяемый срез 3D-карты на прошлый момент без мутации текущего состояния."""
        resolved = self._resolve_ref(commit_id_or_ts, scene_id=scene_id)
        if resolved is None:
            return {
                "commit_id": None,
                "timestamp": None,
                "scene_id": scene_id,
                "objects": {},
                "commits_replayed": 0,
            }
        target_cid, target_ts, sid = resolved
        rows = self.conn.execute(
            "SELECT commit_id, timestamp, delta_json FROM world_commits "
            "WHERE scene_id = ? AND timestamp <= ? "
            "ORDER BY timestamp ASC, rowid ASC",
            (sid, target_ts),
        ).fetchall()

        state: Dict[str, Dict[str, Any]] = {}
        replayed = 0
        for cid, _ts, djson in rows:
            self._apply_delta(state, json.loads(djson))
            replayed += 1
            if cid == target_cid:
                break

        return {
            "commit_id": target_cid,
            "timestamp": target_ts,
            "scene_id": sid,
            "objects": copy.deepcopy(state),
            "commits_replayed": replayed,
        }

    def diff(
        self,
        t1: Union[str, float, int],
        t2: Union[str, float, int],
        scene_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Возвращает компактную дельту изменений между двумя коммитами или метками времени."""
        s1 = self.checkout_at(t1, scene_id=scene_id)
        s2 = self.checkout_at(t2, scene_id=scene_id or s1.get("scene_id"))
        o1: Dict[str, Any] = s1["objects"]
        o2: Dict[str, Any] = s2["objects"]

        added = {k: o2[k] for k in o2.keys() - o1.keys()}
        removed = sorted(o1.keys() - o2.keys())
        changed: Dict[str, Dict[str, Any]] = {}
        for k in o1.keys() & o2.keys():
            if o1[k] != o2[k]:
                changed[k] = {"before": o1[k], "after": o2[k]}

        return {
            "from_commit": s1["commit_id"],
            "to_commit": s2["commit_id"],
            "scene_id": s2["scene_id"] or s1["scene_id"],
            "added": added,
            "removed": removed,
            "changed": changed,
            "n_changes": len(added) + len(removed) + len(changed),
        }

    def prune(
        self,
        now_ts: Optional[float] = None,
        delta_ttl_sec: Optional[float] = None,
        max_commits_per_scene: Optional[int] = None,
    ) -> Dict[str, int]:
        """Удаляет устаревшие дельты старше TTL (оставляя последний коммит каждой сцены)."""
        now = float(time.time() if now_ts is None else now_ts)
        ttl = self.config.delta_ttl_sec if delta_ttl_sec is None else float(delta_ttl_sec)
        cutoff = now - ttl
        max_n = (
            self.config.max_commits_per_scene
            if max_commits_per_scene is None
            else int(max_commits_per_scene)
        )

        # Всегда сохраняем последний коммит каждой сцены
        cur = self.conn.execute(
            """
            DELETE FROM world_commits
            WHERE timestamp < ?
              AND commit_id NOT IN (
                  SELECT commit_id FROM (
                      SELECT commit_id,
                             ROW_NUMBER() OVER (PARTITION BY scene_id ORDER BY timestamp DESC, rowid DESC) AS rn
                      FROM world_commits
                  ) WHERE rn = 1
              )
            """,
            (cutoff,),
        )
        deleted_ttl = cur.rowcount

        deleted_cap = 0
        if max_n > 0:
            cur2 = self.conn.execute(
                """
                DELETE FROM world_commits
                WHERE commit_id IN (
                    SELECT commit_id FROM (
                        SELECT commit_id,
                               ROW_NUMBER() OVER (PARTITION BY scene_id ORDER BY timestamp DESC, rowid DESC) AS rn
                        FROM world_commits
                    ) WHERE rn > ?
                )
                """,
                (max_n,),
            )
            deleted_cap = cur2.rowcount

        self.conn.commit()
        return {"deleted_ttl": deleted_ttl, "deleted_cap": deleted_cap}
