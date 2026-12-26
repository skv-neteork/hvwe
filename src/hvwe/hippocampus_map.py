import json, sqlite3
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
import numpy as np


def _extract_room_objects(objects: Sequence[Any]) -> List[Tuple[str, str]]:
    """Извлекает стабильный список (obj_id, cls) из объектов scene_graph."""
    out: List[Tuple[str, str]] = []
    if not objects:
        return out
    for idx, obj in enumerate(objects):
        if isinstance(obj, dict):
            oid = obj.get("obj_id", obj.get("id", obj.get("ref", f"obj_{idx}")))
            cls = obj.get("cls", obj.get("class", obj.get("label", "unknown")))
        elif isinstance(obj, (tuple, list)) and len(obj) >= 2:
            oid, cls = obj[0], obj[1]
        else:
            oid = getattr(obj, "obj_id", getattr(obj, "id", f"obj_{idx}"))
            cls = getattr(obj, "cls", getattr(obj, "label", "unknown"))
        out.append((str(oid), str(cls).strip().lower() or "unknown"))
    return out


def _compute_class_counts(room_objects: Sequence[Tuple[str, str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for _, cls in room_objects:
        c = str(cls).strip().lower()
        if c:
            counts[c] = counts.get(c, 0) + 1
    return counts


def _class_count_cosine(a: Dict[str, int], b: Dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(float(a[k]) * float(b[k]) for k in common)
    na = float(np.sqrt(sum(float(v) * float(v) for v in a.values())))
    nb = float(np.sqrt(sum(float(v) * float(v) for v in b.values())))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return float(dot / (na * nb))


def compute_room_visual_fingerprint(objects: Sequence[Any]) -> Optional[np.ndarray]:
    """
    L2-нормированное confidence-взвешенное среднее visual_emb объектов комнаты (DINOv2 384D или любая другая размерность).
    Защищено от пустых списков, NaN/Inf, нулевых векторов и расхождения размерностей.
    """
    if not objects:
        return None
    vecs: List[np.ndarray] = []
    weights: List[float] = []
    target_dim: Optional[int] = None

    for obj in objects:
        if isinstance(obj, dict):
            raw = obj.get("visual_emb")
            if raw is None:
                raw = obj.get("embedding", obj.get("dino_emb"))
            w_raw = obj.get("conf", obj.get("max_conf", 1.0))
        else:
            raw = getattr(obj, "visual_emb", None)
            w_raw = getattr(obj, "conf", 1.0)

        if raw is None:
            continue
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            continue
        n = float(np.linalg.norm(arr))
        if n <= 1e-6:
            continue
        if target_dim is None:
            target_dim = int(arr.size)
        elif int(arr.size) != target_dim:
            continue
        try:
            w = float(w_raw)
            if not np.isfinite(w) or w <= 0.0:
                w = 1.0
        except (TypeError, ValueError):
            w = 1.0
        vecs.append(arr / n)
        weights.append(w)

    if not vecs:
        return None
    w_arr = np.asarray(weights, dtype=np.float32)[:, None]
    mat = np.stack(vecs, axis=0)
    mean_v = (mat * w_arr).sum(axis=0) / float(w_arr.sum())
    norm = float(np.linalg.norm(mean_v))
    if norm <= 1e-6 or not np.all(np.isfinite(mean_v)):
        return None
    return (mean_v / norm).astype(np.float32)


class TopologicalHippocampus:
    _WORLD_COLS = (
        "space_id, region, zone, fp_blob, bp_ids_json, dwell_ticks, "
        "name, visual_fingerprint, room_objects_json, class_counts_json"
    )

    def __init__(self, match_tau: float = 0.88, db_path: str = ':memory:', min_dwell_ticks: int = 12, conn: Optional[sqlite3.Connection] = None):
        self.match_tau, self.min_dwell_ticks = float(match_tau), int(min_dwell_ticks)
        self.place_fingerprints: Dict[int, np.ndarray] = {}
        self.visual_fingerprints: Dict[int, np.ndarray] = {}
        self.adj_graph: Dict[int, Set[int]] = {}
        self.room_objects_summary: Dict[int, List[int]] = {}
        self.room_objects: Dict[int, List[Tuple[str, str]]] = {}
        self.room_class_counts: Dict[int, Dict[str, int]] = {}
        self.space_names: Dict[int, str] = {}
        self.name_to_space: Dict[str, int] = {}
        self.place_hierarchy: Dict[int, Tuple[str, str]] = {}
        self.dwell_ticks: Dict[int, int] = {}
        self.active_chunk_spaces: Set[int] = {1}

        self.db = conn if conn is not None else sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self.db.execute('PRAGMA journal_mode=WAL;')
        self.db.execute('PRAGMA synchronous=NORMAL;')
        self.db.executescript(
            'CREATE TABLE IF NOT EXISTS world_places ('
            'space_id INTEGER PRIMARY KEY, region TEXT, zone TEXT, fp_blob BLOB, bp_ids_json TEXT, dwell_ticks INTEGER);'
            'CREATE TABLE IF NOT EXISTS place_edges ('
            'from_space INTEGER, to_space INTEGER, PRIMARY KEY (from_space, to_space));'
        )
        self._migrate_schema()
        self.db.commit()

        for a, b in self.db.execute('SELECT from_space, to_space FROM place_edges').fetchall():
            self.adj_graph.setdefault(int(a), set()).add(int(b))
        for sid, nm in self.db.execute('SELECT space_id, name FROM world_places').fetchall():
            sid_i = int(sid)
            if nm:
                self.space_names[sid_i] = str(nm)
                self.name_to_space[str(nm)] = sid_i
        r0 = self.db.execute('SELECT space_id FROM world_places ORDER BY space_id ASC LIMIT 1').fetchone()
        if r0:
            self.load_chunk_around(int(r0[0]), radius_hops=2)

    def _migrate_schema(self):
        cols = {row[1] for row in self.db.execute('PRAGMA table_info(world_places)').fetchall()}
        migrations = [
            ('name', 'TEXT'),
            ('visual_fingerprint', 'BLOB'),
            ('room_objects_json', 'TEXT'),
            ('class_counts_json', 'TEXT'),
        ]
        for col, col_type in migrations:
            if col not in cols:
                self.db.execute(f'ALTER TABLE world_places ADD COLUMN {col} {col_type}')

    def _in_db(self, sid: int) -> bool:
        return self.db.execute('SELECT 1 FROM world_places WHERE space_id=?', (int(sid),)).fetchone() is not None

    def resolve_space_id(self, room_or_id: Union[int, str]) -> Optional[int]:
        if isinstance(room_or_id, (int, np.integer)):
            return int(room_or_id)
        key = str(room_or_id)
        if key in self.name_to_space:
            return self.name_to_space[key]
        row = self.db.execute('SELECT space_id FROM world_places WHERE name=?', (key,)).fetchone()
        if row is not None:
            sid = int(row[0])
            self.space_names[sid] = key
            self.name_to_space[key] = sid
            return sid
        if key.isdigit():
            return int(key)
        return None

    def get_space_name(self, space_id: int) -> str:
        sid = int(space_id)
        if sid in self.space_names:
            return self.space_names[sid]
        row = self.db.execute('SELECT name FROM world_places WHERE space_id=?', (sid,)).fetchone()
        if row is not None and row[0]:
            self.space_names[sid] = str(row[0])
            self.name_to_space[str(row[0])] = sid
            return str(row[0])
        return f"space_{sid}"

    def get_room_objects(self, space_id: int, load_from_db: bool = True) -> List[Tuple[str, str]]:
        sid = int(space_id)
        if sid in self.room_objects:
            return list(self.room_objects[sid])
        if not load_from_db:
            return []
        row = self.db.execute('SELECT room_objects_json FROM world_places WHERE space_id=?', (sid,)).fetchone()
        if row is not None and row[0]:
            return [(str(x[0]), str(x[1])) for x in json.loads(row[0])]
        return []

    def record_dwell(self, space_id: int, ticks: int = 1, region: str = 'default', zone: str = 'local'):
        sid = int(space_id)
        self.dwell_ticks[sid] = self.dwell_ticks.get(sid, 0) + int(ticks)
        if sid not in self.place_hierarchy or region != 'default':
            self.place_hierarchy[sid] = (str(region), str(zone))
        if self.dwell_ticks[sid] >= self.min_dwell_ticks:
            self._persist_place(sid)

    def _persist_place(self, sid: int):
        sid = int(sid)
        if self.dwell_ticks.get(sid, 0) < self.min_dwell_ticks:
            return
        has_ram_payload = (
            sid in self.place_fingerprints
            or sid in self.visual_fingerprints
            or sid in self.room_objects
            or sid in self.room_objects_summary
        )
        if not has_ram_payload and self._in_db(sid):
            # Комната уже выгружена из ОЗУ в SQLite — обновляем только рёбра, не затирая BLOB-ы
            for nb in self.adj_graph.get(sid, set()):
                if self.dwell_ticks.get(nb, 0) >= self.min_dwell_ticks or self._in_db(nb):
                    self.db.execute('INSERT OR IGNORE INTO place_edges VALUES (?,?)', (sid, int(nb)))
                    self.db.execute('INSERT OR IGNORE INTO place_edges VALUES (?,?)', (int(nb), sid))
            self.db.commit()
            return
        fp = self.place_fingerprints.get(sid)
        fb = fp.astype(np.float32).tobytes() if fp is not None else None
        vfp = self.visual_fingerprints.get(sid)
        vfb = vfp.astype(np.float32).tobytes() if vfp is not None else None
        bj = json.dumps(self.room_objects_summary.get(sid, []))
        roj = json.dumps(self.room_objects.get(sid, [])) if sid in self.room_objects else None
        ccj = json.dumps(self.room_class_counts.get(sid, {})) if sid in self.room_class_counts else None
        reg, zn = self.place_hierarchy.get(sid, ('default', 'local'))
        nm = self.space_names.get(sid)
        self.db.execute(
            f'INSERT OR REPLACE INTO world_places ({self._WORLD_COLS}) VALUES (?,?,?,?,?,?,?,?,?,?)',
            (sid, reg, zn, fb, bj, int(self.dwell_ticks.get(sid, 0)), nm, vfb, roj, ccj),
        )
        for nb in self.adj_graph.get(sid, set()):
            if self.dwell_ticks.get(nb, 0) >= self.min_dwell_ticks or self._in_db(nb):
                self.db.execute('INSERT OR IGNORE INTO place_edges VALUES (?,?)', (sid, int(nb)))
                self.db.execute('INSERT OR IGNORE INTO place_edges VALUES (?,?)', (int(nb), sid))
        self.db.commit()

    def _evict_from_ram(self, sid: int):
        self._persist_place(sid)
        if self._in_db(sid):
            self.place_fingerprints.pop(sid, None)
            self.visual_fingerprints.pop(sid, None)
            self.room_objects_summary.pop(sid, None)
            self.room_objects.pop(sid, None)
            self.room_class_counts.pop(sid, None)

    def _hydrate(self, targets: Set[int]):
        loaded_keys = (
            set(self.place_fingerprints.keys())
            | set(self.visual_fingerprints.keys())
            | set(self.room_objects.keys())
        )
        for old in list(loaded_keys):
            if old not in targets:
                self._evict_from_ram(old)
        miss = [
            int(s) for s in targets
            if (s not in self.place_fingerprints and s not in self.visual_fingerprints and s not in self.room_objects)
        ]
        if miss:
            qm = ','.join('?' for _ in miss)
            rows = self.db.execute(
                f'SELECT {self._WORLD_COLS} FROM world_places WHERE space_id IN ({qm})', miss
            ).fetchall()
            for sid, reg, zn, bl, bj, dw, nm, vbl, roj, ccj in rows:
                sid = int(sid)
                self.place_hierarchy[sid] = (str(reg), str(zn))
                self.dwell_ticks[sid] = max(self.dwell_ticks.get(sid, 0), int(dw))
                if nm:
                    self.space_names[sid] = str(nm)
                    self.name_to_space[str(nm)] = sid
                if bl is not None:
                    self.place_fingerprints[sid] = np.frombuffer(bl, dtype=np.float32).copy()
                if bj:
                    self.room_objects_summary[sid] = [int(x) for x in json.loads(bj)]
                if vbl is not None:
                    self.visual_fingerprints[sid] = np.frombuffer(vbl, dtype=np.float32).copy()
                if roj:
                    self.room_objects[sid] = [(str(x[0]), str(x[1])) for x in json.loads(roj)]
                if ccj:
                    self.room_class_counts[sid] = {str(k): int(v) for k, v in json.loads(ccj).items()}
        self.active_chunk_spaces = set(int(x) for x in targets)

    def load_chunk_around(self, center: int, radius_hops: int = 2, extra_corridor: Optional[List[int]] = None) -> Set[int]:
        vis, q = {int(center)}, deque([(int(center), 0)])
        while q:
            c, d = q.popleft()
            if d < radius_hops:
                for nb in self.adj_graph.get(c, set()):
                    if nb not in vis:
                        vis.add(nb)
                        q.append((nb, d + 1))
        if extra_corridor:
            vis.update(int(x) for x in extra_corridor)
        self._hydrate(vis)
        return set(self.active_chunk_spaces)

    def get_active_context_blueprints(self) -> Set[int]:
        out = set()
        for s in self.active_chunk_spaces:
            out.update(self.room_objects_summary.get(s, []))
        return out

    def _next_space_id(self) -> int:
        ids = set(self.place_fingerprints.keys()) | set(self.visual_fingerprints.keys()) | set(self.space_names.keys()) | set(self.adj_graph.keys())
        row = self.db.execute('SELECT MAX(space_id) FROM world_places').fetchone()
        if row is not None and row[0] is not None:
            ids.add(int(row[0]))
        return (max(ids) + 1) if ids else 1

    def register_place_from_scene_graph(
        self,
        name: str,
        objects: Sequence[Any],
        edges: Optional[Sequence[Union[int, str]]] = None,
        space_id: Optional[int] = None,
        region: str = 'default',
        zone: str = 'local',
    ) -> int:
        """Регистрирует комнату по scene_graph: сохраняет DINOv2-отпечаток, список (obj_id, cls), счётчик классов и рёбра."""
        nm = str(name)
        if space_id is not None:
            sid = int(space_id)
        elif nm in self.name_to_space:
            sid = self.name_to_space[nm]
        else:
            existing = self.resolve_space_id(nm)
            sid = existing if existing is not None else self._next_space_id()

        self.space_names[sid] = nm
        self.name_to_space[nm] = sid
        self.place_hierarchy[sid] = (str(region), str(zone))

        room_objs = _extract_room_objects(objects)
        self.room_objects[sid] = room_objs
        self.room_class_counts[sid] = _compute_class_counts(room_objs)

        vfp = compute_room_visual_fingerprint(objects)
        if vfp is not None:
            self.visual_fingerprints[sid] = vfp

        self.dwell_ticks[sid] = max(self.dwell_ticks.get(sid, 0), self.min_dwell_ticks)
        self.adj_graph.setdefault(sid, set())

        if edges:
            for nb in edges:
                nb_id = self.resolve_space_id(nb)
                if nb_id is not None and nb_id != sid:
                    self.adj_graph[sid].add(nb_id)
                    self.adj_graph.setdefault(nb_id, set()).add(sid)

        self._persist_place(sid)
        self.active_chunk_spaces.add(sid)
        return sid

    def _iter_stored_candidates(self) -> Dict[int, Tuple[str, Optional[np.ndarray], Optional[Dict[str, int]], Optional[np.ndarray]]]:
        """Собирает кандидатов из ОЗУ и SQLite без принудительной гидратации далёких комнат."""
        cands: Dict[int, Tuple[str, Optional[np.ndarray], Optional[Dict[str, int]], Optional[np.ndarray]]] = {}
        rows = self.db.execute(
            'SELECT space_id, name, visual_fingerprint, class_counts_json, fp_blob FROM world_places'
        ).fetchall()
        for sid, nm, vbl, ccj, bl in rows:
            sid_i = int(sid)
            name = str(nm) if nm else self.space_names.get(sid_i, f"space_{sid_i}")
            vfp = np.frombuffer(vbl, dtype=np.float32).copy() if vbl is not None else None
            cc = {str(k): int(v) for k, v in json.loads(ccj).items()} if ccj else None
            fp = np.frombuffer(bl, dtype=np.float32).copy() if bl is not None else None
            cands[sid_i] = (name, vfp, cc, fp)

        mem_ids = (
            set(self.visual_fingerprints.keys())
            | set(self.room_class_counts.keys())
            | set(self.place_fingerprints.keys())
        )
        for sid_i in mem_ids:
            old = cands.get(sid_i, (self.space_names.get(sid_i, f"space_{sid_i}"), None, None, None))
            name = self.space_names.get(sid_i, old[0])
            vfp = self.visual_fingerprints.get(sid_i, old[1])
            cc = self.room_class_counts.get(sid_i, old[2])
            fp = self.place_fingerprints.get(sid_i, old[3])
            cands[sid_i] = (name, vfp, cc, fp)
        return cands

    def recognize_place_visual(
        self,
        query_objects_or_vec: Any,
        min_sim: float = 0.55,
    ) -> Optional[Tuple[int, str, float]]:
        """
        Узнаёт комнату по реальным DINOv2-отпечаткам (или любому float32-вектору).
        При отсутствии visual_emb мягко откатывается к составу классов (cosine) или старому 64D-отпечатку.
        Возвращает (space_id, name, similarity) или None.
        """
        cands = self._iter_stored_candidates()
        if not cands:
            return None

        q_vec: Optional[np.ndarray] = None
        q_class_counts: Optional[Dict[str, int]] = None

        if isinstance(query_objects_or_vec, np.ndarray) or (
            isinstance(query_objects_or_vec, (list, tuple))
            and len(query_objects_or_vec) > 0
            and isinstance(query_objects_or_vec[0], (int, float, np.number))
        ):
            arr = np.asarray(query_objects_or_vec, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(arr))
            if arr.size > 0 and np.all(np.isfinite(arr)) and n > 1e-6:
                q_vec = (arr / n).astype(np.float32)
        elif isinstance(query_objects_or_vec, (list, tuple)):
            q_vec = compute_room_visual_fingerprint(query_objects_or_vec)
            q_class_counts = _compute_class_counts(_extract_room_objects(query_objects_or_vec))

        # 1. Основной путь: cosine similarity по visual_fingerprint (DINOv2 384D и др.)
        if q_vec is not None:
            best_sid, best_name, best_sim = None, "", -1.0
            compared_visual = 0
            for sid, (nm, vfp, _, _) in cands.items():
                if vfp is not None and vfp.shape == q_vec.shape:
                    compared_visual += 1
                    sim = float(np.dot(q_vec, vfp))
                    if sim > best_sim:
                        best_sid, best_name, best_sim = sid, nm, sim
            if compared_visual > 0:
                if best_sid is not None and best_sim >= float(min_sim):
                    return (int(best_sid), str(best_name), round(float(best_sim), 6))
                return None

            # Fallback на старые 64D fp_blob, если visual_fingerprint нужной размерности нет
            best_sid, best_name, best_sim = None, "", -1.0
            for sid, (nm, _, _, fp) in cands.items():
                if fp is not None and fp.shape == q_vec.shape:
                    sim = float(np.dot(q_vec, fp))
                    if sim > best_sim:
                        best_sid, best_name, best_sim = sid, nm, sim
            if best_sid is not None and best_sim >= float(min_sim):
                return (int(best_sid), str(best_name), round(float(best_sim), 6))
            return None

        # 2. Fallback по составу классов (если в сцене нет visual_emb)
        if q_class_counts:
            best_sid, best_name, best_sim = None, "", -1.0
            for sid, (nm, _, cc, _) in cands.items():
                if cc:
                    sim = _class_count_cosine(q_class_counts, cc)
                    if sim > best_sim:
                        best_sid, best_name, best_sim = sid, nm, sim
            if best_sid is not None and best_sim >= float(min_sim):
                return (int(best_sid), str(best_name), round(float(best_sim), 6))
        return None

    def compute_scene_fingerprint(self, essences: List[np.ndarray]) -> Optional[np.ndarray]:
        if not essences:
            return None
        mat = np.stack([e / (float(np.linalg.norm(e)) + 1e-6) for e in essences], axis=0)
        mean_v = mat.mean(axis=0).astype(np.float32)
        n = float(np.linalg.norm(mean_v))
        return (mean_v / n) if n > 1e-6 else None

    def register_or_recognize_place(self, prev_space_id: int, prev_essences: List[np.ndarray],
                                    prev_bp_ids: List[int], new_essences: List[np.ndarray],
                                    next_fresh_id: int) -> Tuple[int, bool]:
        fp_prev = self.compute_scene_fingerprint(prev_essences)
        if fp_prev is not None and prev_space_id not in self.place_fingerprints:
            self.place_fingerprints[prev_space_id] = fp_prev
        if prev_bp_ids:
            self.room_objects_summary[prev_space_id] = sorted(set(prev_bp_ids))

        fp_new = self.compute_scene_fingerprint(new_essences)
        chosen_id, recognized = next_fresh_id, False
        if fp_new is not None and self.place_fingerprints:
            best_sid, best_sim = None, self.match_tau
            for sid, s_fp in self.place_fingerprints.items():
                if sid != prev_space_id and len(s_fp) == len(fp_new):
                    sim = float(np.dot(fp_new, s_fp))
                    if sim > best_sim:
                        best_sim, best_sid = sim, sid
            if best_sid is not None:
                chosen_id, recognized = best_sid, True

        if fp_new is not None and not recognized:
            self.place_fingerprints[chosen_id] = fp_new
        self.adj_graph.setdefault(prev_space_id, set()).add(chosen_id)
        self.adj_graph.setdefault(chosen_id, set()).add(prev_space_id)
        return chosen_id, recognized

    def find_room_route(self, start_space: int, target_space: int) -> List[int]:
        if start_space == target_space:
            return [start_space]
        q, parent = deque([start_space]), {start_space: None}
        while q:
            cur = q.popleft()
            if cur == target_space:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                return list(reversed(path))
            for nb in sorted(self.adj_graph.get(cur, set())):
                if nb not in parent:
                    parent[nb] = cur
                    q.append(nb)
        return []

    @staticmethod
    def plan_local_detour(start_xz: Tuple[float, float], goal_xz: Tuple[float, float],
                          obstacles: List[dict], safety_margin: float = 0.45) -> dict:
        p0 = np.array([float(start_xz[0]), float(start_xz[1])], dtype=np.float32)
        p1 = np.array([float(goal_xz[0]), float(goal_xz[1])], dtype=np.float32)
        waypoints = [p0]
        cur = p0.copy()
        detours = 0

        for _ in range(8):
            seg = p1 - cur
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 1e-4:
                break
            u = seg / seg_len
            nearest_hit = None
            for ob in obstacles:
                c = np.array([float(ob['pos'][0]), float(ob['pos'][2])], dtype=np.float32)
                r = float(np.hypot(ob['half_extents'][0], ob['half_extents'][2])) + safety_margin
                t_proj = float(np.dot(c - cur, u))
                if 0.0 < t_proj < seg_len:
                    closest = cur + u * t_proj
                    d_perp = float(np.linalg.norm(c - closest))
                    if d_perp < r:
                        if nearest_hit is None or t_proj < nearest_hit[0]:
                            nearest_hit = (t_proj, c, r, ob)
            if nearest_hit is None:
                break
            _, c_ob, r_ob, _ = nearest_hit
            n_left = np.array([-u[1], u[0]], dtype=np.float32)
            cand_l = c_ob + n_left * (r_ob + 0.15)
            cand_r = c_ob - n_left * (r_ob + 0.15)
            wp = cand_l if float(np.linalg.norm(p1 - cand_l)) <= float(np.linalg.norm(p1 - cand_r)) else cand_r
            waypoints.append(wp)
            cur = wp
            detours += 1

        waypoints.append(p1)
        tot_d = sum(float(np.linalg.norm(waypoints[i+1] - waypoints[i])) for i in range(len(waypoints)-1))
        return {
            'direct_clear': (detours == 0),
            'detour_points_count': detours,
            'total_distance_m': round(tot_d, 3),
            'waypoints_xz': [[round(float(w[0]), 3), round(float(w[1]), 3)] for w in waypoints],
        }

    def load_route_corridor(self, start_space: int, goal_space: int, radius_hops: int = 1) -> list:
        """Кратчайший путь по графу мест + подгрузка только узкого коридора (без всей страны в ОЗУ)."""
        s, g = int(start_space), int(goal_space)
        if s == g:
            self.load_chunk_around(s, radius_hops=radius_hops)
            return [s]
        prev = {s: None}
        q = deque([s])
        while q:
            cur = q.popleft()
            if cur == g:
                break
            for nb in sorted(self.adj_graph.get(cur, ())):
                if nb not in prev:
                    prev[nb] = cur
                    q.append(nb)
        if g not in prev:
            self.load_chunk_around(s, radius_hops=radius_hops)
            return [s]
        path = []
        cur = g
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        self.load_chunk_around(s, radius_hops=radius_hops, extra_corridor=path)
        return path

    def unload_distant_spaces(self, keep_spaces: set):
        """Выгружает из ОЗУ отпечатки и объекты комнат вне активного окна и коридора после сохранения в SQLite."""
        keep = {int(x) for x in keep_spaces}
        loaded_keys = (
            set(self.place_fingerprints.keys())
            | set(self.visual_fingerprints.keys())
            | set(self.room_objects.keys())
        )
        for sid in list(loaded_keys):
            if sid not in keep:
                self._evict_from_ram(sid)
        self.active_chunk_spaces = set(keep)


HippocampusMap = TopologicalHippocampus
