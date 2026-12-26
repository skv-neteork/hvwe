import copy
import heapq
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Set, Tuple
from collections import deque
import sqlite3
from .world_history import enable_wal
import json
import time
import numpy as np
import tempfile
import os


TAU_SAME = 0.92
TAU_BLUEPRINT = 0.80
TAU_CONF = 0.70
EPS_MASS = 1e-5
K_PROMOTE = 3
MAX_FOCUS_WINDOW = 16
TOP_K_ANOMALIES = 3
SNAPSHOT_INTERVAL = 100
MAX_SEEN_PULSES = 200_000
DT = 0.05

CONFLICT_PARENT = 1
CONFLICT_STATE_EXCL = 2
CONFLICT_MASS = 3
CONFLICT_UNKNOWN_BP = 4
CONFLICT_SPACE = 5
CONFLICT_STALE = 6
CONFLICT_LOW_EVIDENCE = 7
CONFLICT_DEPENDENCY = 8


@dataclass(slots=True)
class Blueprint:
    id: int
    space_id: int
    essence_anchor: np.ndarray
    mass_default: float
    evidence: float
    state_matrix: np.ndarray
    transition_rules: Dict[int, Set[int]]
    excl_groups: Dict[int, int]
    props: np.ndarray = field(default_factory=lambda: np.full(8, np.nan, dtype=np.float32))
    l1_actions: Dict[int, dict] = field(default_factory=dict)
    l2_ref: Optional[str] = None
    part_schema: List[dict] = field(default_factory=list)
    status: int = 1
    observations: int = 1
    default_fragments: int = 0
    parent_bp_id: Optional[int] = None
    err_n: int = 0
    err_mean: float = 0.15
    err_m2: float = 0.02
    state_anchors: Dict[int, dict] = field(default_factory=dict)
    # Подвижность класса (из «коробочки» L1 Коры): -1 = неизвестно. static_prob: P(сам не двигается), м/с, опасность 0..1
    static_prob: float = -1.0
    typical_speed: float = -1.0
    danger: float = -1.0


@dataclass(slots=True)
class ContainerAgg:
    mass_sum: float = 0.0
    moment_p: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    momentum: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    state_hist: Dict[int, int] = field(default_factory=dict)
    child_count: int = 0
    top_k_anomalies: List[Tuple[int, int]] = field(default_factory=list)
    event_offset: int = 0
    dirty: bool = False


@dataclass(slots=True)
class Instance:
    id: int
    parent_id: int
    depth: int
    blueprint_id: int
    space_id: int
    essence: np.ndarray
    coords: np.ndarray
    velocity: np.ndarray
    mass: float
    evidence: float
    state_code: int
    last_tick: int
    last_event_offset: int = 0
    salience: float = 0.0
    observed_coords: Optional[np.ndarray] = None
    observed_velocity: Optional[np.ndarray] = None
    children_ids: Set[int] = field(default_factory=set)
    agg: Optional[ContainerAgg] = None
    half_extents: np.ndarray = field(default_factory=lambda: np.array([0.2, 0.2, 0.2], dtype=np.float32))
    vis_state: int = 1
    is_agent: bool = False
    props: np.ndarray = field(default_factory=lambda: np.full(8, np.nan, dtype=np.float32))
    lod_expanded: bool = False
    is_lod_part: bool = False
    bound_ref: Optional[tuple] = None
    carried_by: Optional[int] = None



class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


class HierarchicalVectorWorldEngine:
    def __init__(self, db_path: str = ":memory:",
                 default_blueprints: Optional[List[Blueprint]] = None,
                 conn: Optional[sqlite3.Connection] = None):
        self.db_path = db_path
        self.db = conn if conn is not None else sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        enable_wal(self.db)
        self.db.execute('PRAGMA journal_mode=WAL;'); self.db.execute('PRAGMA synchronous=NORMAL;')

        self.blueprints: Dict[int, Blueprint] = {}
        if default_blueprints:
            for bp in default_blueprints:
                self.blueprints[bp.id] = bp

        self.instances: Dict[int, Instance] = {}
        self.root_children: Set[int] = set()

        self.ext_refs: Dict[Tuple[int, int], int] = {}
        self.dependents: Dict[int, Set[int]] = {}
        self.dep_rules: Dict[Tuple[int, int], Set[int]] = {}

        self._dirty_containers: Set[int] = set()
        self._hot_salience_ids: Set[int] = set()
        self._seen_set: Set[Tuple[int, int]] = set()
        self._seen_queue: deque = deque()

        self.focus_window: List[int] = []

        self.next_instance_id = 1
        self.next_blueprint_id = 1000
        self.event_offset = 0
        self.tick_counter = 0

        self._init_db()
        self._load_state()

    # ---------------------------------------------------------------- storage
    def _init_db(self):
        cur = self.db.cursor()
        cur.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;

            CREATE TABLE IF NOT EXISTS event_log (
                offset INTEGER PRIMARY KEY AUTOINCREMENT,
                tick INTEGER,
                pulse_id INTEGER,
                instance_id INTEGER,
                old_state INTEGER,
                new_state INTEGER,
                payload_json TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_event_tick ON event_log(tick);

            CREATE TABLE IF NOT EXISTS ext_refs (
                source_type_id INTEGER,
                external_ref INTEGER,
                instance_id INTEGER,
                PRIMARY KEY (source_type_id, external_ref)
            );

            CREATE TABLE IF NOT EXISTS snapshots (
                tick INTEGER PRIMARY KEY,
                state_blob TEXT
            ); CREATE TABLE IF NOT EXISTS cold_blueprints (bp_id INTEGER PRIMARY KEY, essence_blob BLOB, bp_json TEXT);
        """)
        self.db.commit()

    def _record_seen_pulse(self, key: Tuple[int, int]):
        if key in self._seen_set:
            return
        if len(self._seen_queue) >= MAX_SEEN_PULSES:
            old = self._seen_queue.popleft()
            self._seen_set.discard(old)
        self._seen_queue.append(key)
        self._seen_set.add(key)

    def register_blueprint(self, bp: Blueprint):
        self.blueprints[bp.id] = bp

    def add_dependency(self, dependent_id: int, dependency_id: int,
                       required_states: Set[int]):
        if dependent_id in self.instances and dependency_id in self.instances:
            self.dependents.setdefault(dependency_id, set()).add(dependent_id)
            d_bp = self.instances[dependent_id].blueprint_id
            x_bp = self.instances[dependency_id].blueprint_id
            self.dep_rules[(d_bp, x_bp)] = set(required_states)

    # --------------------------------------------------------------- snapshot
    @staticmethod
    def _encode_props(arr: np.ndarray) -> list:
        return [None if np.isnan(x) else float(x) for x in arr]

    @staticmethod
    def _decode_props(raw) -> np.ndarray:
        if not raw:
            return np.full(8, np.nan, dtype=np.float32)
        return np.array([np.nan if x is None else float(x) for x in raw], dtype=np.float32)

    def save_now(self):
        if self.db is not None:
            self._save_snapshot()
            self.db.commit()

    def _save_snapshot(self):
        bp_blob = {}
        for bp_id, bp in self.blueprints.items():
            l1_ser = {}
            for sc, ent in bp.l1_actions.items():
                b_obj = ent.get("bayes")
                l1_ser[str(sc)] = {
                    "action": ent.get("action"),
                    "status": int(ent.get("status", 1)),
                    "source": ent.get("source", "book"),
                    "bayes": (
                        {
                            "alpha": float(b_obj.alpha), "beta": float(b_obj.beta),
                            "llr": float(b_obj.llr), "om": int(b_obj.opportunity_misses),
                            "conf": int(b_obj.confirmations),
                        } if b_obj is not None else None
                    ),
                }
            anc_ser = {}
            for sc, anc in bp.state_anchors.items():
                anc_ser[str(sc)] = {
                    "vec": np.asarray(anc["vec"], dtype=np.float32).tolist(),
                    "mask": np.asarray(anc["mask"], dtype=np.float32).tolist(),
                    "radius": float(anc["radius"]),
                    "urgent": bool(anc.get("urgent", False)),
                }
            bp_blob[bp_id] = {
                "sp": bp.space_id,
                "ea": bp.essence_anchor.tolist(),
                "md": bp.mass_default,
                "ev": bp.evidence,
                "sm": bp.state_matrix.tolist(),
                "tr": {str(k): list(v) for k, v in bp.transition_rules.items()},
                "eg": {str(k): int(v) for k, v in bp.excl_groups.items()},
                "st": bp.status,
                "ob": bp.observations,
                "df": bp.default_fragments,
                "pr": self._encode_props(bp.props),
                "l1": l1_ser,
                "l2": bp.l2_ref,
                "ps": bp.part_schema,
                "pb": bp.parent_bp_id,
                "en": int(bp.err_n),
                "em": float(bp.err_mean),
                "e2": float(bp.err_m2),
                "sa": anc_ser,
                "mb": [float(bp.static_prob), float(bp.typical_speed), float(bp.danger)],
            }

        inst_blob = {}
        for iid, inst in self.instances.items():
            inst_blob[iid] = {
                "p": inst.parent_id,
                "d": inst.depth,
                "bp": inst.blueprint_id,
                "sp": inst.space_id,
                "e": inst.essence.tolist(),
                "c": inst.coords.tolist(),
                "v": inst.velocity.tolist(),
                "m": inst.mass,
                "ev": inst.evidence,
                "sc": inst.state_code,
                "lt": inst.last_tick,
                "eo": inst.last_event_offset,
                "sal": inst.salience,
                "oc": inst.observed_coords.tolist() if inst.observed_coords is not None else None,
                "ov": inst.observed_velocity.tolist() if inst.observed_velocity is not None else None,
                "he": inst.half_extents.tolist(),
                "vs": int(inst.vis_state),
                "ag": bool(inst.is_agent),
                "pr": self._encode_props(inst.props),
                "le": bool(inst.lod_expanded),
                "lp": bool(inst.is_lod_part),
                "br": list(inst.bound_ref) if inst.bound_ref is not None else None,
            }

        full_blob = {
            "blueprints": bp_blob,
            "next_instance_id": self.next_instance_id,
            "next_blueprint_id": self.next_blueprint_id,
            "event_offset": self.event_offset,
            "dependents": {str(k): list(v) for k, v in self.dependents.items()},
            "dep_rules": {f"{k[0]}:{k[1]}": list(v) for k, v in self.dep_rules.items()},
            "instances": inst_blob,
        }

        self.db.execute(
            "INSERT OR REPLACE INTO snapshots (tick, state_blob) VALUES (?, ?)",
            (self.tick_counter, json.dumps(full_blob))
        )
        self.db.execute("DELETE FROM snapshots WHERE tick < ?", (max(0, self.tick_counter - 200),))
        self.db.execute("DELETE FROM event_log WHERE tick < ?", (max(0, self.tick_counter - 500),))

    def _load_state(self):
        cur = self.db.cursor()

        for src_t, ext_r, iid in cur.execute(
            "SELECT source_type_id, external_ref, instance_id FROM ext_refs"
        ):
            self.ext_refs[(src_t, ext_r)] = iid

        row = cur.execute(
            "SELECT tick, state_blob FROM snapshots ORDER BY tick DESC LIMIT 1"
        ).fetchone()

        start_tick = 0
        if row:
            start_tick, blob_str = row
            full_blob = json.loads(blob_str)

            self.tick_counter = start_tick
            self.next_instance_id = full_blob.get("next_instance_id", 1)
            self.next_blueprint_id = full_blob.get("next_blueprint_id", 1000)
            self.event_offset = full_blob.get("event_offset", 0)

            from .bayes_laws import HypothesisEvidence
            for bp_id_str, d in full_blob.get("blueprints", {}).items():
                bp_id = int(bp_id_str)
                l1_restored = {}
                for sc_str, ent in d.get("l1", {}).items():
                    bd = ent.get("bayes")
                    b_obj = (
                        HypothesisEvidence(
                            alpha=float(bd["alpha"]), beta=float(bd["beta"]),
                            llr=float(bd["llr"]), opportunity_misses=int(bd.get("om", 0)),
                            confirmations=int(bd.get("conf", 0)),
                        ) if bd is not None else HypothesisEvidence()
                    )
                    l1_restored[int(sc_str)] = {
                        "action": ent.get("action"),
                        "status": int(ent.get("status", 1)),
                        "source": ent.get("source", "book"),
                        "bayes": b_obj,
                    }
                anc_restored = {}
                for sc_str, anc in d.get("sa", {}).items():
                    anc_restored[int(sc_str)] = {
                        "vec": np.array(anc["vec"], dtype=np.float32),
                        "mask": np.array(anc["mask"], dtype=np.float32),
                        "radius": float(anc["radius"]),
                        "urgent": bool(anc.get("urgent", False)),
                    }
                self.blueprints[bp_id] = Blueprint(
                    id=bp_id,
                    space_id=d["sp"],
                    essence_anchor=np.array(d["ea"], dtype=np.float32),
                    mass_default=float(d["md"]),
                    evidence=float(d["ev"]),
                    state_matrix=np.array(d["sm"], dtype=np.float32),
                    transition_rules={int(k): set(v) for k, v in d.get("tr", {}).items()},
                    excl_groups={int(k): int(v) for k, v in d.get("eg", {}).items()},
                    props=self._decode_props(d.get("pr")),
                    l1_actions=l1_restored,
                    l2_ref=d.get("l2"),
                    part_schema=list(d.get("ps", [])),
                    status=int(d.get("st", 1)),
                    observations=int(d.get("ob", 1)),
                    default_fragments=int(d.get("df", 0)),
                    parent_bp_id=d.get("pb"),
                    err_n=int(d.get("en", 0)),
                    err_mean=float(d.get("em", 0.15)),
                    err_m2=float(d.get("e2", 0.02)),
                    state_anchors=anc_restored,
                    static_prob=float((d.get("mb") or [-1, -1, -1])[0]),
                    typical_speed=float((d.get("mb") or [-1, -1, -1])[1]),
                    danger=float((d.get("mb") or [-1, -1, -1])[2]),
                )

            self.dependents = {
                int(k): set(v) for k, v in full_blob.get("dependents", {}).items()
            }

            self.dep_rules = {}
            for k_str, v_list in full_blob.get("dep_rules", {}).items():
                a, b = map(int, k_str.split(":"))
                self.dep_rules[(a, b)] = set(v_list)

            for iid_str, d in full_blob.get("instances", {}).items():
                iid = int(iid_str)
                oc_raw = d.get("oc")
                ov_raw = d.get("ov")
                self.instances[iid] = Instance(
                    id=iid,
                    parent_id=d["p"],
                    depth=d["d"],
                    blueprint_id=d["bp"],
                    space_id=d["sp"],
                    essence=np.array(d["e"], dtype=np.float32),
                    coords=np.array(d["c"], dtype=np.float32),
                    velocity=np.array(d["v"], dtype=np.float32),
                    mass=float(d["m"]),
                    evidence=float(d["ev"]),
                    state_code=int(d["sc"]),
                    last_tick=int(d["lt"]),
                    last_event_offset=int(d.get("eo", 0)),
                    salience=float(d.get("sal", 0.0)),
                    observed_coords=np.array(oc_raw, dtype=np.float32) if oc_raw is not None else None,
                    observed_velocity=np.array(ov_raw, dtype=np.float32) if ov_raw is not None else None,
                    half_extents=np.array(d["he"], dtype=np.float32) if "he" in d else np.array([0.2, 0.2, 0.2], dtype=np.float32),
                    vis_state=int(d.get("vs", 1)),
                    is_agent=bool(d.get("ag", False)),
                    props=self._decode_props(d.get("pr")),
                    lod_expanded=bool(d.get("le", False)),
                    is_lod_part=bool(d.get("lp", False)),
                    bound_ref=tuple(d["br"]) if d.get("br") is not None else None,
                )

            for iid, inst in self.instances.items():
                if inst.parent_id == 0:
                    self.root_children.add(iid)
                elif inst.parent_id in self.instances:
                    self.instances[inst.parent_id].children_ids.add(iid)
                else:
                    self.root_children.add(iid)
                self._hot_salience_ids.add(iid)

        for p_json, in cur.execute(
            "SELECT payload_json FROM event_log WHERE tick <= ? ORDER BY offset ASC",
            (start_tick,)
        ):
            p = json.loads(p_json)
            self._record_seen_pulse((p["source_type_id"], p["pulse_id"]))

        tail = cur.execute(
            "SELECT tick, payload_json FROM event_log WHERE tick > ? ORDER BY offset ASC",
            (start_tick,)
        ).fetchall()

        for t_val, p_json in tail:
            self.tick_counter = max(self.tick_counter, t_val)
            self.commit([json.loads(p_json)], is_replay=True)

        containers = [obj for obj in self.instances.values() if obj.children_ids]
        containers.sort(key=lambda x: x.depth, reverse=True)
        for cont in containers:
            self._recompute_container_agg(cont)

    # ---------------------------------------------------------------- helpers
    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _resolve_instance(
        self,
        p: dict,
        container_id: int,
        is_replay: bool = False
    ) -> Tuple[Optional[Instance], List[dict]]:
        _st_cur = p.get('source_type_id')
        _er_cur = p.get('external_ref')
        alerts: List[dict] = []

        src_type = p["source_type_id"]
        ext_ref = p.get("external_ref")
        space_id = p["space_id"]
        essence = np.asarray(p["essence_vector"], dtype=np.float32)

        parent = None
        if container_id != 0:
            parent = self.instances.get(container_id)
            if parent is None:
                alerts.append({"code": CONFLICT_PARENT, "container_id": container_id})
                return None, alerts

        # 1) idempotent lookup by adapter external id
        if ext_ref is not None and (src_type, ext_ref) in self.ext_refs:
            iid = self.ext_refs[(src_type, ext_ref)]
            if iid in self.instances:
                inst = self.instances[iid]
                if inst.space_id != space_id:
                    alerts.append({"code": CONFLICT_SPACE, "instance_id": inst.id})
                    return None, alerts
                return inst, alerts
            del self.ext_refs[(src_type, ext_ref)]
            if not is_replay and self.db is not None:
                self.db.execute(
                    "DELETE FROM ext_refs WHERE source_type_id=? AND external_ref=?",
                    (src_type, ext_ref)
                )

        # 2) Поиск по вектору сути (всегда, если не нашли по ext_ref)
        candidates = parent.children_ids if parent else self.root_children
        best_inst, best_score = None, -1.0
        t_c = np.asarray(p.get("local_coords", [0.0, 0.0, 0.0]), dtype=np.float32)
        for cid in candidates:
            if cid not in self.instances or (_er_cur is not None and self.instances[cid].bound_ref is not None and self.instances[cid].bound_ref[0] == _st_cur and self.instances[cid].bound_ref[1] != _er_cur):
                continue
            child = self.instances[cid]
            if child.space_id != space_id:
                continue
            if child.state_code == 0:
                continue
            score = 0.75 * self._cosine(essence, child.essence) + 0.25 / (1.0 + float(np.linalg.norm(t_c - child.coords)))
            if score > best_score:
                best_score, best_inst = score, child
        if best_inst is not None and best_score >= TAU_SAME:
            if ext_ref is not None:
                self.ext_refs[(src_type, ext_ref)] = best_inst.id
                if not is_replay:
                    self.db.execute(
                        "INSERT OR REPLACE INTO ext_refs VALUES (?, ?, ?)",
                        (src_type, ext_ref, best_inst.id)
                    )
            return best_inst, alerts

        has_local = "local_coords" in p
        target_coords = np.asarray(p.get("local_coords", [0.0, 0.0, 0.0]), dtype=np.float32)
        init_obs_coords = target_coords.copy() if has_local else None
        init_obs_vel = (
            np.asarray(p["observed_velocity"], dtype=np.float32)
            if "observed_velocity" in p else None
        )

        # 3) create new instance
        bp_id = p.get("blueprint_id")
        if bp_id is None or bp_id not in self.blueprints:
            bp_id, is_new_candidate = self._match_or_create_candidate_bp(space_id, essence)
            if is_new_candidate:
                alerts.append({"code": CONFLICT_UNKNOWN_BP, "blueprint_id": bp_id})

        bp = self.blueprints[bp_id]
        depth = (parent.depth + 1) if parent else 0
        new_id = self.next_instance_id
        self.next_instance_id += 1

        state_code = int(p.get("state_code", 1)) % len(bp.state_matrix)
        mass_val = float(p.get("mass", bp.mass_default))
        evidence_val = float(p.get("confidence", 0.5)) * 100.0
        base_imp = float(np.log1p(mass_val) * (evidence_val / 50.0))

        he_raw = p.get("half_extents")
        he_vec = np.asarray(he_raw, dtype=np.float32) if he_raw is not None else np.array([0.2, 0.2, 0.2], dtype=np.float32)
        inst = Instance(
            id=new_id,
            half_extents=he_vec,
            parent_id=container_id,
            depth=depth,
            blueprint_id=bp_id,
            space_id=space_id,
            essence=essence,
            coords=target_coords,
            velocity=init_obs_vel.copy() if init_obs_vel is not None else np.zeros(3, dtype=np.float32),
            mass=mass_val,
            evidence=evidence_val,
            state_code=state_code,
            last_tick=p["timestamp"],
            last_event_offset=self.event_offset,
            salience=base_imp + 1.0,
            observed_coords=init_obs_coords,
            observed_velocity=init_obs_vel,
        )
        self.instances[new_id] = inst

        if parent:
            parent.children_ids.add(new_id)
        else:
            self.root_children.add(new_id)

        if ext_ref is not None:
            self.ext_refs[(src_type, ext_ref)] = new_id
            if not is_replay and self.db is not None:
                self.db.execute(
                    "INSERT OR REPLACE INTO ext_refs VALUES (?, ?, ?)",
                    (src_type, ext_ref, new_id)
                )

        return inst, alerts

    def sync_context_blueprints(self, context_bp_ids: Set[int], max_hot_bps: int = 96) -> dict:
        if self.db is None: return {'loaded': 0, 'offloaded': 0, 'hot_total': len(self.blueprints)}
        loaded, miss = 0, [int(b) for b in context_bp_ids if int(b) not in self.blueprints]
        for bid in miss:
            r = self.db.execute('SELECT bp_json FROM cold_blueprints WHERE bp_id=?', (bid,)).fetchone()
            if r:
                d = json.loads(r[0]); loaded += 1
                self.blueprints[bid] = Blueprint(id=bid, space_id=d['sp'], essence_anchor=np.array(d['ea'], np.float32), mass_default=d['md'],
                    evidence=d['ev'], state_matrix=np.array(d['sm'], np.float32), transition_rules={int(k): set(v) for k, v in d['tr'].items()},
                    excl_groups={int(k): int(v) for k, v in d['eg'].items()}, props=self._decode_props(d.get('pr')), status=d['st'], observations=d['ob'],
                    static_prob=float((d.get('mb') or [-1, -1, -1])[0]), typical_speed=float((d.get('mb') or [-1, -1, -1])[1]), danger=float((d.get('mb') or [-1, -1, -1])[2]))
        keep = {o.blueprint_id for o in self.instances.values()} | set(context_bp_ids) | {b for b in self.blueprints if b < 1000}
        off = 0
        for bid in list(self.blueprints.keys()):
            if len(self.blueprints) <= max_hot_bps: break
            if bid not in keep:
                bp = self.blueprints.pop(bid); off += 1
                d = {'sp': bp.space_id, 'ea': bp.essence_anchor.tolist(), 'md': bp.mass_default, 'ev': bp.evidence, 'sm': bp.state_matrix.tolist(),
                     'tr': {str(k): list(v) for k, v in bp.transition_rules.items()}, 'eg': {str(k): int(v) for k, v in bp.excl_groups.items()}, 'st': bp.status, 'ob': bp.observations, 'pr': self._encode_props(bp.props), 'mb': [bp.static_prob, bp.typical_speed, bp.danger]}
                self.db.execute('INSERT OR REPLACE INTO cold_blueprints VALUES (?,?,?)', (bid, bp.essence_anchor.astype(np.float32).tobytes(), json.dumps(d)))
        if off: self.db.commit()
        return {'loaded': loaded, 'offloaded': off, 'hot_total': len(self.blueprints)}
    def _match_or_create_candidate_bp(self, space_id: int,
                                      essence: np.ndarray) -> Tuple[int, bool]:
        for bp_id, bp in self.blueprints.items():
            if True:
                sim = self._cosine(essence, bp.essence_anchor)
                if sim >= TAU_BLUEPRINT:
                    bp.observations += 1
                    if bp.status == 0 and bp.observations >= K_PROMOTE:
                        bp.status = 1
                    return bp_id, False

        new_bp_id = self.next_blueprint_id
        self.next_blueprint_id += 1
        eye = np.eye(4, max(4, len(essence)), dtype=np.float32)
        self.blueprints[new_bp_id] = Blueprint(
            id=new_bp_id,
            space_id=space_id,
            essence_anchor=essence,
            mass_default=1.0,
            evidence=10.0,
            state_matrix=eye,
            transition_rules={0: {1}, 1: {0, 2}, 2: {0, 1}},
            excl_groups={0: 1, 1: 1, 2: 1},
            status=0,
            observations=1,
        )
        return new_bp_id, True

    def _check_orthogonal_conflict(self, bp: Blueprint,
                                   state_vec: np.ndarray) -> bool:
        norm = np.linalg.norm(state_vec)
        if norm == 0.0:
            return False
        proj = bp.state_matrix @ (state_vec / norm)
        high = [i for i, val in enumerate(proj) if val > 0.65]
        return any(
            bp.excl_groups.get(high[i]) == bp.excl_groups.get(high[j]) and
            bp.excl_groups.get(high[i]) is not None
            for i in range(len(high))
            for j in range(i + 1, len(high))
        )

    def _apply_delta_upward(self, parent_id: int, child_id: int, child_mass: float,
                            d_mass: float, d_px: float, d_py: float, d_pz: float,
                            d_vx: float, d_vy: float, d_vz: float,
                            state_remove: Optional[int] = None,
                            state_add: Optional[int] = None,
                            d_count: int = 0):
        curr = parent_id
        while curr != 0 and curr in self.instances:
            node = self.instances[curr]
            if node.agg is None:
                node.agg = ContainerAgg()
            agg = node.agg
            agg.mass_sum += d_mass
            agg.child_count += d_count
            agg.moment_p[0] += d_px
            agg.moment_p[1] += d_py
            agg.moment_p[2] += d_pz
            agg.momentum[0] += d_vx
            agg.momentum[1] += d_vy
            agg.momentum[2] += d_vz

            if state_remove is not None and state_remove in agg.state_hist:
                agg.state_hist[state_remove] -= 1
                if agg.state_hist[state_remove] <= 0:
                    del agg.state_hist[state_remove]
                if state_remove == 0 and child_id > 0:
                    agg.top_k_anomalies = [t for t in agg.top_k_anomalies if t[0] != child_id]

            if state_add is not None:
                agg.state_hist[state_add] = agg.state_hist.get(state_add, 0) + 1
                if state_add == 0 and child_id > 0:
                    if not any(t[0] == child_id for t in agg.top_k_anomalies):
                        if len(agg.top_k_anomalies) < TOP_K_ANOMALIES:
                            agg.top_k_anomalies.append((child_id, 0))
                        else:
                            worst_i = min(
                                range(len(agg.top_k_anomalies)),
                                key=lambda i: self.instances[agg.top_k_anomalies[i][0]].mass
                                if agg.top_k_anomalies[i][0] in self.instances else 0.0
                            )
                            w_id = agg.top_k_anomalies[worst_i][0]
                            w_mass = self.instances[w_id].mass if w_id in self.instances else 0.0
                            if child_mass > w_mass:
                                agg.top_k_anomalies[worst_i] = (child_id, 0)

            curr = node.parent_id

    def _mark_ancestors_dirty(self, parent_id: int):
        curr = parent_id
        while curr != 0 and curr in self.instances:
            if self.instances[curr].agg is None:
                self.instances[curr].agg = ContainerAgg()
            self.instances[curr].agg.dirty = True
            self._dirty_containers.add(curr)
            curr = self.instances[curr].parent_id

    def _recompute_container_agg(self, container: Instance):
        agg = ContainerAgg()
        anomalies = []
        max_off = container.last_event_offset

        for cid in container.children_ids:
            ch = self.instances[cid]
            agg.mass_sum += ch.mass
            agg.moment_p += ch.mass * ch.coords
            agg.momentum += ch.mass * ch.velocity
            agg.state_hist[ch.state_code] = agg.state_hist.get(ch.state_code, 0) + 1
            agg.child_count += 1
            max_off = max(max_off, ch.last_event_offset,
                          ch.agg.event_offset if ch.agg is not None else 0)
            if ch.state_code == 0:
                anomalies.append((ch.id, ch.state_code, ch.mass))

        anomalies.sort(key=lambda x: x[2], reverse=True)
        agg.top_k_anomalies = [(a[0], a[1]) for a in anomalies[:TOP_K_ANOMALIES]]
        agg.event_offset = max_off
        agg.dirty = False
        container.agg = agg
        self._dirty_containers.discard(container.id)

    def transform_on_destroy(
        self,
        instance_id: int,
        fragments_count: int = 3,
        override_frag_mass: Optional[float] = None,
        is_replay: bool = False
    ) -> Tuple[List[int], List[dict]]:
        inst = self.instances[instance_id]
        parent_id = inst.parent_id
        m_old = inst.mass
        c_old = inst.coords
        v_old = inst.velocity
        st_old = inst.state_code

        for k in [k for k, v in self.ext_refs.items() if v == instance_id]:
            del self.ext_refs[k]
        if not is_replay and self.db is not None:
            self.db.execute("DELETE FROM ext_refs WHERE instance_id=?", (instance_id,))

        self.dependents.pop(instance_id, None)
        for deps in self.dependents.values():
            deps.discard(instance_id)

        self._hot_salience_ids.discard(instance_id)
        self._dirty_containers.discard(instance_id)

        if parent_id in self.instances:
            self.instances[parent_id].children_ids.discard(instance_id)
            self._apply_delta_upward(
                parent_id, inst.id, m_old,
                -m_old,
                -m_old * float(c_old[0]), -m_old * float(c_old[1]), -m_old * float(c_old[2]),
                -m_old * float(v_old[0]), -m_old * float(v_old[1]), -m_old * float(v_old[2]),
                state_remove=st_old,
                state_add=None,
                d_count=-1,
            )
        else:
            self.root_children.discard(instance_id)

        if fragments_count <= 0:
            del self.instances[instance_id]
            return [], []

        frag_mass = override_frag_mass if override_frag_mass is not None else m_old / fragments_count
        created_ids = []
        total_new_mass = 0.0

        for i in range(fragments_count):
            fid = self.next_instance_id
            self.next_instance_id += 1
            frag_coords = c_old + np.array([0.05 * i, 0.0, 0.0], dtype=np.float32)

            frag = Instance(
                id=fid,
                parent_id=parent_id,
                depth=inst.depth,
                blueprint_id=inst.blueprint_id,
                space_id=inst.space_id,
                essence=inst.essence * 0.95,
                coords=frag_coords,
                velocity=np.zeros(3, dtype=np.float32),
                mass=frag_mass,
                evidence=inst.evidence,
                state_code=0,
                last_tick=inst.last_tick,
                last_event_offset=self.event_offset,
                salience=float(np.log1p(frag_mass) * (inst.evidence / 50.0)) + 1.0,
            )
            self.instances[fid] = frag
            self._hot_salience_ids.add(fid)
            total_new_mass += frag.mass

            if parent_id in self.instances:
                self.instances[parent_id].children_ids.add(fid)
                self._apply_delta_upward(
                    parent_id, fid, frag_mass,
                    frag_mass,
                    frag_mass * float(frag_coords[0]),
                    frag_mass * float(frag_coords[1]),
                    frag_mass * float(frag_coords[2]),
                    0.0, 0.0, 0.0,
                    state_remove=None,
                    state_add=0,
                    d_count=1,
                )
            else:
                self.root_children.add(fid)

            created_ids.append(fid)

        alerts = []
        if abs(total_new_mass - m_old) > EPS_MASS:
            alerts.append({"code": CONFLICT_MASS, "instance_id": instance_id})

        del self.instances[instance_id]
        return created_ids, alerts

    # ------------------------------------------------------------------ commit
    def commit(self, pulses: List[dict], is_replay: bool = False,
               defer_db: bool = False, _event_buf: Optional[list] = None) -> dict:
        if not is_replay:
            self.tick_counter += 1

        changed = []
        created = []
        destroyed = []
        conflicts = []

        tick_claims: Dict[int, Set[int]] = {}
        db_events = []

        for p in sorted(pulses, key=lambda x: x["timestamp"]):
            key = (p["source_type_id"], p["pulse_id"])
            if key in self._seen_set:
                continue
            self._record_seen_pulse(key)

            container_id = int(p.get("container_id", 0))
            prev_max_id = self.next_instance_id

            inst, res_alerts = self._resolve_instance(p, container_id, is_replay=is_replay)
            conflicts.extend(res_alerts)
            if inst is None:
                continue
            if p.get('external_ref') is not None:
                inst.bound_ref = (p.get('source_type_id'), p.get('external_ref'))

            is_new = inst.id >= prev_max_id
            if is_new:
                created.append({
                    "instance_id": inst.id,
                    "container_id": inst.parent_id,
                    "state": inst.state_code,
                })

            # stale pulse
            if not is_new and p["timestamp"] < inst.last_tick:
                conflicts.append({"code": CONFLICT_STALE, "instance_id": inst.id})
                continue

            # container uniqueness
            if not is_new and container_id != inst.parent_id:
                conflicts.append({
                    "code": CONFLICT_PARENT,
                    "instance_id": inst.id,
                    "container_id": container_id,
                })
                continue

            bp = self.blueprints.get(inst.blueprint_id)
            if bp is None:
                conflicts.append({"code": CONFLICT_UNKNOWN_BP, "instance_id": inst.id})
                continue

            new_state = int(p.get("state_code", inst.state_code))
            if len(bp.state_matrix) > 0:
                new_state %= len(bp.state_matrix)

            conf = float(p.get("confidence", 0.5))

            if "state_vector" in p:
                svec = np.asarray(p["state_vector"], dtype=np.float32)
                if self._check_orthogonal_conflict(bp, svec):
                    conflicts.append({"code": CONFLICT_STATE_EXCL, "instance_id": inst.id})
                    continue

            if new_state != inst.state_code:
                claimed = tick_claims.setdefault(inst.id, set())
                if claimed and new_state not in claimed:
                    conflicts.append({"code": CONFLICT_STATE_EXCL, "instance_id": inst.id})
                    continue
                if conf < TAU_CONF and inst.evidence > 20.0:
                    conflicts.append({"code": CONFLICT_LOW_EVIDENCE, "instance_id": inst.id})
                    continue
                allowed = bp.transition_rules.get(inst.state_code, set())
                if new_state not in allowed:
                    conflicts.append({"code": CONFLICT_STATE_EXCL, "instance_id": inst.id})
                    continue
                claimed.add(new_state)

            old_state = inst.state_code
            old_coords = inst.coords.copy()
            old_velocity = inst.velocity.copy()

            # 1) internal physics integration (never overwritten by raw sensor coords)
            action = np.asarray(p.get("action_vector", [0.0, 0.0, 0.0]), dtype=np.float32)
            force = float(p.get("force_magnitude", 0.0))
            inst.velocity += action * (force / max(inst.mass, EPS_MASS))
            inst.coords += inst.velocity * DT

            # 2) passive sensor channel (B2)
            if not is_new:
                if "local_coords" in p:
                    inst.observed_coords = np.asarray(p["local_coords"], dtype=np.float32)
                if "observed_velocity" in p:
                    inst.observed_velocity = np.asarray(p["observed_velocity"], dtype=np.float32)

            inst.state_code = new_state
            inst.evidence = min(100.0, inst.evidence * 0.8 + conf * 20.0)
            inst.last_tick = p["timestamp"]
            self.event_offset += 1
            inst.last_event_offset = self.event_offset

            base_imp = float(np.log1p(inst.mass) * (inst.evidence / 50.0))
            inst.salience = (
                base_imp
                + float(np.linalg.norm(inst.velocity))
                + (2.0 if old_state != new_state else 0.0)
            )
            if old_state != inst.state_code:
                self._hot_salience_ids.add(inst.id)

            # dependency check
            for dep_id in self.dependents.get(inst.id, ()):
                dep = self.instances.get(dep_id)
                if dep:
                    allowed_states = self.dep_rules.get((dep.blueprint_id, inst.blueprint_id))
                    if allowed_states is not None and inst.state_code not in allowed_states:
                        conflicts.append({
                            "code": CONFLICT_DEPENDENCY,
                            "instance_id": dep_id,
                            "cause": inst.id,
                        })

            # destroy / transform
            if p.get("destroy", False):
                # sync current state into parent aggregate before destroy subtracts
                if is_new:
                    m, c, v = inst.mass, inst.coords, inst.velocity
                    self._apply_delta_upward(
                        inst.parent_id, inst.id, m, m,
                        m * float(c[0]), m * float(c[1]), m * float(c[2]),
                        m * float(v[0]), m * float(v[1]), m * float(v[2]),
                        None, inst.state_code, d_count=1,
                    )
                else:
                    m = inst.mass
                    c_old, v_old = old_coords, old_velocity
                    c_new, v_new = inst.coords, inst.velocity
                    self._apply_delta_upward(
                        inst.parent_id, inst.id, m, 0.0,
                        m * float(c_new[0] - c_old[0]),
                        m * float(c_new[1] - c_old[1]),
                        m * float(c_new[2] - c_old[2]),
                        m * float(v_new[0] - v_old[0]),
                        m * float(v_new[1] - v_old[1]),
                        m * float(v_new[2] - v_old[2]),
                        old_state if old_state != new_state else None,
                        new_state if old_state != new_state else None,
                    )

                fc = p.get("fragments_count")
                if fc is None:
                    fc = bp.default_fragments

                frags, d_alerts = self.transform_on_destroy(
                    inst.id,
                    fragments_count=fc,
                    override_frag_mass=p.get("override_frag_mass"),
                    is_replay=is_replay,
                )
                destroyed.append(inst.id)
                created.extend(
                    {"instance_id": fid, "container_id": inst.parent_id, "state": 0}
                    for fid in frags
                )
                conflicts.extend(d_alerts)
            else:
                d_coords = (inst.coords - old_coords).tolist()
                if old_state != new_state or any(abs(x) > 1e-6 for x in d_coords):
                    changed.append({
                        "instance_id": inst.id,
                        "container_id": inst.parent_id,
                        "old_state": old_state,
                        "new_state": new_state,
                    })

                if is_new:
                    m, c, v = inst.mass, inst.coords, inst.velocity
                    self._apply_delta_upward(
                        inst.parent_id, inst.id, m, m,
                        m * float(c[0]), m * float(c[1]), m * float(c[2]),
                        m * float(v[0]), m * float(v[1]), m * float(v[2]),
                        None, inst.state_code, d_count=1,
                    )
                else:
                    m = inst.mass
                    c_old, v_old = old_coords, old_velocity
                    c_new, v_new = inst.coords, inst.velocity
                    self._apply_delta_upward(
                        inst.parent_id, inst.id, m, 0.0,
                        m * float(c_new[0] - c_old[0]),
                        m * float(c_new[1] - c_old[1]),
                        m * float(c_new[2] - c_old[2]),
                        m * float(v_new[0] - v_old[0]),
                        m * float(v_new[1] - v_old[1]),
                        m * float(v_new[2] - v_old[2]),
                        old_state if old_state != new_state else None,
                        new_state if old_state != new_state else None,
                    )

            db_events.append((
                self.tick_counter,
                p["pulse_id"],
                inst.id,
                old_state,
                new_state,
                json.dumps(p, cls=NumpyEncoder),
            ))

        # focus window
        if self._hot_salience_ids:
            top = heapq.nlargest(
                MAX_FOCUS_WINDOW,
                (self.instances[i] for i in self._hot_salience_ids if i in self.instances),
                key=lambda x: x.salience,
            )
            self.focus_window = [o.id for o in top]
            new_hot = set()
            for obj in top:
                base = float(np.log1p(obj.mass) * (obj.evidence / 50.0))
                kin = max(0.0, obj.salience - base) * 0.7
                obj.salience = base + kin
                if kin > 0.01:
                    new_hot.add(obj.id)
            self._hot_salience_ids = new_hot

        if db_events and not is_replay and self.db is not None:
            if defer_db and _event_buf is not None:
                _event_buf.extend(db_events)
            else:
                self.db.executemany(
                    "INSERT INTO event_log (tick, pulse_id, instance_id, old_state, new_state, payload_json) VALUES (?,?,?,?,?,?)",
                    db_events,
                )
                if self.tick_counter % SNAPSHOT_INTERVAL == 0:
                    self._save_snapshot()
                self.db.commit()

        return {
            "tick": self.tick_counter,
            "changed": changed,
            "created": created,
            "destroyed": destroyed,
            "conflicts": conflicts,
            "focus_window": self.focus_window,
        }


    @staticmethod
    def rotate_offset_by_velocity(offset: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        horiz_sp = float(np.hypot(velocity[0], velocity[2]))
        if horiz_sp < 0.15:
            return offset.astype(np.float32)
        sin_a = float(velocity[0]) / horiz_sp
        cos_a = float(velocity[2]) / horiz_sp
        rx = offset[0] * cos_a + offset[2] * sin_a
        rz = -offset[0] * sin_a + offset[2] * cos_a
        return np.array([rx, float(offset[1]), rz], dtype=np.float32)

    def expand_lod(self, iid: int) -> List[int]:
        """Раскрывает составной объект в дерево дочерних узлов по Blueprint.part_schema (L1 -> L2)."""
        inst = self.instances.get(iid)
        if inst is None or inst.lod_expanded:
            return list(inst.children_ids) if inst else []
        bp = self.blueprints.get(inst.blueprint_id)
        if bp is None or not bp.part_schema:
            return []

        next_id = max(self.instances.keys(), default=0) + 1
        created_parts = []
        for idx, part in enumerate(bp.part_schema):
            pid = next_id + idx
            for id_attr in ("_next_instance_id", "next_instance_id"):
                if hasattr(self, id_attr):
                    setattr(self, id_attr, max(getattr(self, id_attr), pid + 1))

            offset = np.asarray(part.get("offset", (0.0, 0.0, 0.0)), dtype=np.float32)
            he = np.asarray(part.get("half_extents", (0.1, 0.1, 0.1)), dtype=np.float32)
            part_mass = max(0.01, float(part.get("mass_ratio", 0.1)) * float(inst.mass))

            child = copy.copy(inst)
            child.id = pid
            child.coords = (inst.coords + self.rotate_offset_by_velocity(offset, inst.velocity)).astype(np.float32)
            child.velocity = inst.velocity.copy()
            child.essence = inst.essence.copy()
            child.half_extents = he
            child.mass = part_mass
            child.parent_id = iid
            child.children_ids = set()
            child.lod_expanded = False
            child.is_lod_part = True
            child.props = inst.props.copy()

            self.instances[pid] = child
            inst.children_ids.add(pid)
            created_parts.append(pid)

        inst.lod_expanded = True
        return created_parts

    def collapse_lod(self, iid: int) -> int:
        """Схлопывает дочерние узлы LOD обратно в 1 лёгкую коробку (экономия ОЗУ и CPU)."""
        inst = self.instances.get(iid)
        if inst is None or not inst.lod_expanded:
            return 0
        count = 0
        for cid in list(inst.children_ids):
            if cid in self.instances:
                self.transform_on_destroy(cid, fragments_count=0, is_replay=True)
                count += 1
        inst.children_ids.clear()
        inst.lod_expanded = False
        return count

    def observe_prediction_error_and_fork(self, iid: int, pred_error_m: float) -> Optional[int]:
        """
        Био-тех гибрид (Уэлфорд + Predictive Coding):
        Копит статистику ошибки прогноза чертежа. Если экземпляр даёт физическую аномалию > 3 sigma
        (например, кресло на колёсиках покатилось в отличие от обычных стульев) — отщепляет дочерний Blueprint!
        """
        inst = self.instances.get(iid)
        if inst is None:
            return None
        bp = self.blueprints.get(inst.blueprint_id)
        if bp is None:
            return None

        err = float(max(0.0, pred_error_m))
        # Проверяем порог 3-сигма после накопления минимальной базы (>= 8 наблюдений)
        if bp.err_n >= 8 and len(self.blueprints) < 512:
            variance = max(1e-4, bp.err_m2 / max(1, bp.err_n - 1))
            sigma = float(np.sqrt(variance))
            if err > (bp.err_mean + 3.0 * sigma) and err > 0.45:
                new_bp_id = max(self.blueprints.keys(), default=0) + 1
                self.next_blueprint_id = max(self.next_blueprint_id, new_bp_id + 1)
                child_bp = copy.copy(bp)
                child_bp.id = new_bp_id
                child_bp.parent_bp_id = bp.id
                child_bp.essence_anchor = inst.essence / (float(np.linalg.norm(inst.essence)) + 1e-6)
                bp.essence_anchor = bp.essence_anchor - 0.18 * child_bp.essence_anchor
                bp.essence_anchor /= (float(np.linalg.norm(bp.essence_anchor)) + 1e-6)
                child_bp.mass_default = inst.mass
                child_bp.props = inst.props.copy()
                child_bp.l1_actions = dict(bp.l1_actions)
                child_bp.part_schema = list(bp.part_schema)
                child_bp.err_n = 1
                child_bp.err_mean = err * 0.5
                child_bp.err_m2 = 0.01
                self.blueprints[new_bp_id] = child_bp
                inst.blueprint_id = new_bp_id
                return new_bp_id

        # Штатное обновление среднего и дисперсии Уэлфорда
        bp.err_n += 1
        delta = err - bp.err_mean
        bp.err_mean += delta / bp.err_n
        bp.err_m2 += delta * (err - bp.err_mean)
        return None

    def extract_feature_9d(self, inst: Instance) -> np.ndarray:
        """Собирает единый 9D-вектор наблюдаемых признаков объекта: [props(8), speed(1)]."""
        feat = np.zeros(9, dtype=np.float32)
        p = np.nan_to_num(inst.props, nan=0.0)
        feat[:8] = p[:8]
        feat[8] = float(np.linalg.norm(inst.velocity))
        return feat

    def match_habit_state(self, iid: int) -> dict:
        """
        Чисто векторное сопоставление состояния без текстовых правил:
        Находит ближайший центроид состояния по взвешенной L2-метрике ||(feat - vec) * mask||.
        Если ни один якорь не подошёл (d > radius) — возвращает unhandled=True для вызова внешнего Агента.
        """
        inst = self.instances.get(iid)
        if inst is None:
            return {"matched": False, "unhandled": False}
        bp = self.blueprints.get(inst.blueprint_id)
        if bp is None or not bp.state_anchors:
            return {"matched": False, "unhandled": False}

        feat = self.extract_feature_9d(inst)
        # Если по маске требуются цветовые/физические оси, но сенсор их вообще не прислал (все NaN) — пропускаем
        best_sc, best_dist, best_meta = None, 1e9, None
        for sc, anc in bp.state_anchors.items():
            mask = anc["mask"]
            raw_check = inst.props[:8]
            if np.any((mask[:8] > 0) & np.isnan(raw_check)):
                continue
            diff = (feat - anc["vec"]) * mask
            dist = float(np.linalg.norm(diff))
            if dist <= anc["radius"] and dist < best_dist:
                best_dist, best_sc, best_meta = dist, int(sc), anc

        if best_sc is not None:
            inst.state_code = best_sc
            l1 = bp.l1_actions.get(best_sc)
            return {
                "matched": True,
                "unhandled": False,
                "state_code": best_sc,
                "distance": round(best_dist, 4),
                "action": l1["action"] if l1 else None,
                "urgent": bool(best_meta.get("urgent", False)),
                "status": l1.get("status", 1) if l1 else 1,
            }

        # У объекта есть таблица привычек state_anchors, но текущее состояние выпало из всех радиусов (аномалия/поломка!)
        inst.state_code = 0
        return {"matched": False, "unhandled": True, "feature_9d": feat.round(3).tolist()}

    def register_state_habit(self, bp_id: int, state_code: int, target_features: Dict[int, float],
                             action: str, radius: float = 0.35, urgent: bool = False, from_book: bool = True):
        """Регистрирует векторный якорь состояния: target_features = {индекс_оси_0..8: значение}."""
        bp = self.blueprints.get(bp_id)
        if bp is None:
            return
        vec = np.zeros(9, dtype=np.float32)
        mask = np.zeros(9, dtype=np.float32)
        for axis_idx, val in target_features.items():
            ax = int(axis_idx)
            if 0 <= ax < 9:
                vec[ax] = float(val)
                mask[ax] = 1.0
        bp.state_anchors[int(state_code)] = {"vec": vec, "mask": mask, "radius": float(radius), "urgent": bool(urgent)}
        if int(state_code) not in bp.l1_actions:
            from .bayes_laws import HypothesisEvidence
            bp.l1_actions[int(state_code)] = {
                "action": str(action),
                "status": 1 if from_book else 2,
                "bayes": HypothesisEvidence(alpha=1.4, beta=1.0, llr=0.2),
                "source": "book" if from_book else "obs",
            }

    def fork(self) -> "HierarchicalVectorWorldEngine":
        """Мгновенный клон мира в ОЗУ (для мысленной симуляции / воображения)."""
        from collections import deque as _deque
        clone = object.__new__(HierarchicalVectorWorldEngine)
        clone.db = None
        clone.blueprints = self.blueprints
        clone.instances = {}
        for iid, inst in self.instances.items():
            clone.instances[iid] = Instance(
                id=inst.id, parent_id=inst.parent_id, depth=inst.depth,
                blueprint_id=inst.blueprint_id, space_id=inst.space_id,
                essence=inst.essence.copy(), coords=inst.coords.copy(),
                velocity=inst.velocity.copy(), mass=inst.mass,
                evidence=inst.evidence, state_code=inst.state_code,
                last_tick=inst.last_tick, last_event_offset=inst.last_event_offset,
                salience=inst.salience,
                observed_coords=inst.observed_coords.copy() if inst.observed_coords is not None else None,
                observed_velocity=inst.observed_velocity.copy() if inst.observed_velocity is not None else None,
                children_ids=set(inst.children_ids), agg=None,
                half_extents=inst.half_extents.copy(),
                vis_state=inst.vis_state, is_agent=inst.is_agent,
                props=inst.props.copy(),
                lod_expanded=inst.lod_expanded,
                is_lod_part=inst.is_lod_part,
                bound_ref=inst.bound_ref,
            )
        clone.root_children = set(self.root_children)
        clone.ext_refs = dict(self.ext_refs)
        clone.dependents = {k: set(v) for k, v in self.dependents.items()}
        clone.dep_rules = {k: set(v) for k, v in self.dep_rules.items()}
        clone._dirty_containers = set()
        clone._hot_salience_ids = set(self._hot_salience_ids)
        clone._seen_set = set()
        clone._seen_queue = _deque()
        clone.focus_window = list(self.focus_window)
        clone.next_instance_id = self.next_instance_id
        clone.next_blueprint_id = self.next_blueprint_id
        clone.event_offset = self.event_offset
        clone.tick_counter = self.tick_counter
        return clone

    def commit_batch(self, ticks: List[List[dict]]) -> List[dict]:
        results = []
        event_buf = []
        need_snapshot = False
        for pulses in ticks:
            res = self.commit(pulses, is_replay=False, defer_db=True, _event_buf=event_buf)
            results.append(res)
            if self.tick_counter % SNAPSHOT_INTERVAL == 0:
                need_snapshot = True
        if event_buf:
            self.db.executemany(
                "INSERT INTO event_log (tick, pulse_id, instance_id, old_state, new_state, payload_json) VALUES (?,?,?,?,?,?)",
                event_buf,
            )
            if need_snapshot:
                self._save_snapshot()
            self.db.commit()
        return results


# ------------------------------------------------------------------ tests
if __name__ == "__main__":
    eye = np.eye(4, 64, dtype=np.float32)

    bps = [
        Blueprint(
            id=i,
            space_id=1,
            essence_anchor=eye[i],
            mass_default=m,
            evidence=100.0,
            state_matrix=eye,
            transition_rules={0: {1}, 1: {0, 2}, 2: {0, 1}},
            excl_groups={0: 1, 1: 1, 2: 1},
            default_fragments=3,
        )
        for i, m in [(1, 100.0), (2, 10.0), (3, 1.0)]
    ]

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_file = tmp.name

    try:
        w = HierarchicalVectorWorldEngine(db_path=db_file, default_blueprints=bps)
        t0 = time.perf_counter()

        # 1. hierarchy
        r1 = w.commit([
            {"pulse_id": 1, "timestamp": 1000, "source_type_id": 3, "external_ref": 101,
             "confidence": 0.95, "space_id": 1, "blueprint_id": 1, "container_id": 0,
             "essence_vector": eye[1].tolist(), "state_code": 1},
            {"pulse_id": 2, "timestamp": 1001, "source_type_id": 3, "external_ref": 102,
             "confidence": 0.95, "space_id": 1, "blueprint_id": 2, "container_id": 1,
             "essence_vector": eye[2].tolist(), "state_code": 1},
            {"pulse_id": 3, "timestamp": 1002, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.95, "space_id": 1, "blueprint_id": 3, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 1},
        ])
        assert len(r1["created"]) == 3

        # 2. dedup
        r2 = w.commit([
            {"pulse_id": 3, "timestamp": 1003, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.95, "space_id": 1, "blueprint_id": 3, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 0},
        ])
        assert len(r2["changed"]) == 0

        # 3. LLM hallucination filter
        r3 = w.commit([
            {"pulse_id": 4, "timestamp": 1004, "source_type_id": 1, "external_ref": 103,
             "confidence": 0.25, "space_id": 1, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 0},
        ])
        assert any(c["code"] == CONFLICT_LOW_EVIDENCE for c in r3["conflicts"])

        # 4. port down + anomaly
        w.commit([
            {"pulse_id": 5, "timestamp": 1005, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.99, "space_id": 1, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 0},
        ])
        assert w.instances[3].state_code == 0
        assert (3, 0) in w.instances[2].agg.top_k_anomalies

        # 5. same-tick conflict
        r5 = w.commit([
            {"pulse_id": 6, "timestamp": 1006, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.95, "space_id": 1, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 1},
            {"pulse_id": 7, "timestamp": 1006, "source_type_id": 2, "external_ref": 103,
             "confidence": 0.95, "space_id": 1, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 0},
        ])
        assert any(c["code"] == CONFLICT_STATE_EXCL for c in r5["conflicts"])

        # 6. stale pulse
        r6 = w.commit([
            {"pulse_id": 8, "timestamp": 1005, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.99, "space_id": 1, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 0},
        ])
        assert any(c["code"] == CONFLICT_STALE for c in r6["conflicts"])

        # 7. orthogonal state vector conflict
        bad_vec = (eye[0] + eye[1]).tolist()
        r7 = w.commit([
            {"pulse_id": 9, "timestamp": 1010, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.99, "space_id": 1, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_vector": bad_vec},
        ])
        assert any(c["code"] == CONFLICT_STATE_EXCL for c in r7["conflicts"])

        # 8. space conflict
        r8 = w.commit([
            {"pulse_id": 10, "timestamp": 1011, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.99, "space_id": 99, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 1},
        ])
        assert any(c["code"] == CONFLICT_SPACE for c in r8["conflicts"])

        # 9. unknown blueprint -> candidate
        unk = np.roll(eye[3], 10).tolist()
        r9 = w.commit([
            {"pulse_id": 11, "timestamp": 1012, "source_type_id": 2, "external_ref": 999,
             "confidence": 0.85, "space_id": 1, "container_id": 2,
             "essence_vector": unk, "state_code": 1},
        ])
        assert any(c["code"] == CONFLICT_UNKNOWN_BP for c in r9["conflicts"])

        # 10. destroy with fragments: mass conserved in aggregate
        mass_before = w.instances[2].agg.mass_sum
        r10 = w.commit([
            {"pulse_id": 12, "timestamp": 1013, "source_type_id": 3, "external_ref": 999,
             "confidence": 0.99, "space_id": 1, "container_id": 2,
             "essence_vector": unk, "destroy": True, "fragments_count": 3},
        ])
        assert len(r10["created"]) == 3
        assert 4 in r10["destroyed"]
        assert abs(w.instances[2].agg.mass_sum - mass_before) < EPS_MASS

        # 10b. destroy with fragments=0: no NameError, aggregate consistent
        r10b_create = w.commit([
            {"pulse_id": 120, "timestamp": 1013, "source_type_id": 3, "external_ref": 998,
             "confidence": 0.99, "space_id": 1, "container_id": 2,
             "essence_vector": unk, "state_code": 1},
        ])
        temp_id = r10b_create["created"][0]["instance_id"]
        r10b_del = w.commit([
            {"pulse_id": 121, "timestamp": 1013, "source_type_id": 3, "external_ref": 998,
             "confidence": 0.99, "space_id": 1, "container_id": 2,
             "essence_vector": unk, "destroy": True, "fragments_count": 0},
        ])
        assert temp_id in r10b_del["destroyed"]
        assert abs(w.instances[2].agg.mass_sum - mass_before) < EPS_MASS

        # 11. dependency setup
        aid = w.commit([
            {"pulse_id": 13, "timestamp": 1014, "source_type_id": 3, "external_ref": 200,
             "confidence": 0.99, "space_id": 1, "blueprint_id": 2, "container_id": 0,
             "essence_vector": eye[2].tolist(), "state_code": 1},
        ])["created"][0]["instance_id"]
        w.add_dependency(dependent_id=aid, dependency_id=3, required_states={1})

        # 12. dependency conflict
        r12 = w.commit([
            {"pulse_id": 14, "timestamp": 1015, "source_type_id": 3, "external_ref": 103,
             "confidence": 0.99, "space_id": 1, "container_id": 2,
             "essence_vector": eye[3].tolist(), "state_code": 0},
        ])
        assert any(c["code"] == CONFLICT_DEPENDENCY for c in r12["conflicts"])

        # 13. focus window
        assert 3 in w.focus_window

        w.db.close()

        # 14. restart restores state
        w2 = HierarchicalVectorWorldEngine(db_path=db_file, default_blueprints=bps)
        assert w2.instances[3].state_code == 0
        assert (3, 0) in w2.instances[2].agg.top_k_anomalies

        # 15. mass conservation violation via override_frag_mass
        r15 = w2.commit([
            {"pulse_id": 15, "timestamp": 1016, "source_type_id": 3, "external_ref": 200,
             "confidence": 0.99, "space_id": 1, "container_id": 0,
             "essence_vector": eye[2].tolist(), "destroy": True,
             "fragments_count": 3, "override_frag_mass": 999.0},
        ])
        assert any(c["code"] == CONFLICT_MASS for c in r15["conflicts"])

        # 16. B2: sensor blackout — physics and observation stay separate
        ball_res = w2.commit([
            {"pulse_id": 16, "timestamp": 1020, "source_type_id": 4, "external_ref": 500,
             "confidence": 0.99, "space_id": 1, "blueprint_id": 3, "container_id": 0,
             "essence_vector": eye[3].tolist(),
             "local_coords": [10.0, 5.0, 0.0],
             "observed_velocity": [2.0, 0.0, 0.0]},
        ])
        ball_id = ball_res["created"][0]["instance_id"]

        # sensor silent — physics continues
        w2.commit([
            {"pulse_id": 17, "timestamp": 1021, "source_type_id": 4, "external_ref": 500,
             "confidence": 0.99, "space_id": 1, "container_id": 0,
             "essence_vector": eye[3].tolist()},
        ])
        # sensor returns with stale-looking observation
        w2.commit([
            {"pulse_id": 18, "timestamp": 1022, "source_type_id": 4, "external_ref": 500,
             "confidence": 0.99, "space_id": 1, "container_id": 0,
             "essence_vector": eye[3].tolist(),
             "local_coords": [10.0, 5.0, 0.0]},
        ])

        ball = w2.instances[ball_id]
        assert np.allclose(ball.coords, [10.3, 5.0, 0.0], atol=1e-4), \
            f"physics drifted: {ball.coords}"
        assert np.allclose(ball.observed_coords, [10.0, 5.0, 0.0], atol=1e-4), \
            f"observation overwritten: {ball.observed_coords}"

        w2.db.close()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Все 16 тестов ядра (включая B2 blackout и fragments=0) пройдены! Время: {elapsed_ms:.2f} мс")

    finally:
        if os.path.exists(db_file):
            os.remove(db_file)
