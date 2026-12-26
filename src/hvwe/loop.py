from .bayes_laws import HypothesisEvidence
"""hvwe_loop.py — Layer 3: prediction loop with law learning.

Reads from hvwe_core:
  - inst.coords, inst.velocity            (physics)
  - inst.observed_coords, inst.observed_velocity  (sensor, B2)

Writes back to hvwe_core:
  - inst.coords = observed_coords  (reconciliation after surprise)
  - inst.velocity = observed_velocity

Does NOT modify core internals. Law learning happens in LawDB.
No words, no pixels here.
"""

import os
import json
import sqlite3
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Set, Union, Any

import logging as _logging
_log = _logging.getLogger(__name__)


# --------------------------------------------------------------- constants
PRIOR_INNATE = 1000.0
PRIOR_EMERGENT = 1.0
K_LAW = 15
K_MEAN_DIFF = 5.0
TTL = 1000
DECAY = 0.995
CONTRA_W = 2.5
THETA_SUPPORT = 2.0
WARMUP_TICKS = 2
N_ABDUCT = 10
COOLDOWN_ABDUCT = 20
BOREDOM_N = 30
BOREDOM_THETA = 0.5
TAU_ESSENCE = 0.8
DEFAULT_DT = 0.05
VELOCITY_EMA = 0.7  # сглаживание скорости (0 = только старое, 1 = только новое)

DEFAULT_SEED = {
    "gravity": {"value": [0.0, -9.8, 0.0], "prior": PRIOR_INNATE}
}


# ------------------------------------------------------------------- law
@dataclass
class Law:
    name: str
    value: np.ndarray
    prior: float
    evidence: float
    status: int = 0
    scope: Optional[Tuple[str, int]] = None
    observations: int = 0
    supports: int = 0
    contradictions: int = 0
    created_at: int = 0


# -------------------------------------------------------------------- db
class LawDB:
    def __init__(self, seed_config: Union[str, dict, None] = "seed_config.json", db_path: str = ":memory:", conn: Optional[sqlite3.Connection] = None):
        self.tick = 0
        self.laws: Dict[Tuple, Law] = {}
        self.db = conn if conn is not None else sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self.db.execute("PRAGMA journal_mode=WAL;")
        self.db.execute("PRAGMA synchronous=NORMAL;")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS learned_laws (
                name TEXT,
                scope_kind TEXT,
                scope_id INTEGER,
                val_blob BLOB,
                prior REAL,
                evidence REAL,
                status INTEGER,
                observations INTEGER,
                supports INTEGER,
                contradictions INTEGER,
                PRIMARY KEY (name, scope_kind, scope_id)
            );
            CREATE TABLE IF NOT EXISTS law_bayes (
                name TEXT,
                scope_kind TEXT,
                scope_id INTEGER,
                alpha REAL,
                beta REAL,
                llr REAL,
                opportunity_misses INTEGER,
                confirmations INTEGER,
                PRIMARY KEY (name, scope_kind, scope_id)
            );
        """)
        self.db.commit()
        seed = self._load_seed(seed_config)
        for name, cfg in seed.items():
            value = np.asarray(cfg["value"], np.float32).copy()
            prior = float(cfg.get("prior", PRIOR_INNATE))
            self.laws[(name, None)] = Law(
                name=name, value=value, prior=prior,
                evidence=prior, status=2,
            )
        self._load_from_db()

    def _save_law(self, law: Law):
        sk = law.scope[0] if law.scope else ""
        sid = int(law.scope[1]) if law.scope else -1
        self.db.execute(
            "INSERT OR REPLACE INTO learned_laws VALUES (?,?,?,?,?,?,?,?,?,?)",
            (law.name, sk, sid, law.value.astype(np.float32).tobytes(),
             float(law.prior), float(law.evidence), int(law.status),
             int(law.observations), int(law.supports), int(law.contradictions))
        )
        ev = getattr(law, "_bayes", None)
        if ev is not None:
            self.db.execute(
                "INSERT OR REPLACE INTO law_bayes VALUES (?,?,?,?,?,?,?,?)",
                (law.name, sk, sid, float(ev.alpha), float(ev.beta), float(ev.llr),
                 int(ev.opportunity_misses), int(ev.confirmations))
            )
        self.db.commit()

    def _load_from_db(self):
        bayes_map = {}
        for row in self.db.execute("SELECT name, scope_kind, scope_id, alpha, beta, llr, opportunity_misses, confirmations FROM law_bayes").fetchall():
            name, sk, sid, al, bt, llr, om, cf = row
            scope = (sk, int(sid)) if sk else None
            bayes_map[(name, scope)] = HypothesisEvidence(
                alpha=float(al), beta=float(bt), llr=float(llr),
                opportunity_misses=int(om), confirmations=int(cf)
            )
        for row in self.db.execute("SELECT * FROM learned_laws").fetchall():
            name, sk, sid, blob, pr, ev, st, obs, sup, con = row
            scope = (sk, int(sid)) if sk else None
            val = np.frombuffer(blob, dtype=np.float32).copy()
            law = Law(
                name=name, value=val, prior=pr, evidence=ev, status=st,
                scope=scope, observations=obs, supports=sup, contradictions=con
            )
            if (name, scope) in bayes_map:
                law._bayes = bayes_map[(name, scope)]
            self.laws[(name, scope)] = law

    def _load_seed(self, seed_config: Union[str, dict, None]) -> dict:
        if isinstance(seed_config, dict):
            return seed_config
        if isinstance(seed_config, str) and os.path.exists(seed_config):
            try:
                with open(seed_config) as f:
                    return json.load(f)
            except Exception:
                _log.debug("Не удалось прочитать seed_config, использую DEFAULT_SEED", exc_info=True)
                pass
        return DEFAULT_SEED

    def _scope(self, bp_id, container_id):
        if container_id is not None and container_id != 0:
            return ("container", container_id)
        if bp_id is not None:
            return ("bp", bp_id)
        return None

    def lookup(self, name, bp_id=None, container_id=None) -> Optional[Law]:
        if container_id is not None and container_id != 0:
            k = (name, ("container", container_id))
            if k in self.laws and self.laws[k].status == 2:
                return self.laws[k]
        if bp_id is not None:
            k = (name, ("bp", bp_id))
            if k in self.laws and self.laws[k].status == 2:
                return self.laws[k]
        return self.laws.get((name, None))

    def value(self, name, bp_id=None, container_id=None) -> Optional[np.ndarray]:
        law = self.lookup(name, bp_id, container_id)
        return law.value if law else None

    def observe_support(self, name, bp_id=None, container_id=None):
        law = self.lookup(name, bp_id, container_id)
        if law is not None:
            law.supports += 1
            if law.prior < PRIOR_INNATE:
                law.evidence += 1.0

    def observe_contradiction(self, name, dv, bp_id=None, container_id=None):
        scope = self._scope(bp_id, container_id)
        global_law = self.laws.get((name, None))

        # contradiction to global (no scope) — only affects emergent globals
        if scope is None:
            if global_law is not None and global_law.prior < PRIOR_INNATE:
                global_law.contradictions += 1
                global_law.evidence -= CONTRA_W
                if global_law.evidence < 5.0 and global_law.status == 2:
                    global_law.status = 1
            return

        # contradiction to emergent global → decrement, don't create scoped
        if global_law is None or global_law.prior < PRIOR_INNATE:
            if global_law is not None:
                global_law.contradictions += 1
                global_law.evidence -= CONTRA_W
                if global_law.evidence < 5.0 and global_law.status == 2:
                    global_law.status = 1
            return

        # contradiction to innate global → create/update scoped candidate
        k = (name, scope)
        cand = self.laws.get(k)
        if cand is None:
            self.laws[k] = Law(
                name=name,
                value=np.asarray(dv, np.float32).copy(),
                prior=PRIOR_EMERGENT,
                evidence=0.0,
                scope=scope,
                observations=1,
                created_at=self.tick,
            )
            return

        n = cand.observations
        cand.value = (cand.value * n + dv) / (n + 1)
        cand.observations += 1

        current = self.lookup(name, bp_id, container_id)
        if current is None:
            return
        diff = float(np.linalg.norm(cand.value - current.value))
        if cand.observations >= K_LAW and diff > K_MEAN_DIFF:
            cand.status = 2
            cand.evidence = PRIOR_INNATE
            self._save_law(cand)

    def inherit_from(self, bp_id: int, progenitor_bp_id: int,
                     similarity: float) -> int:
        """Copy scoped bp laws from progenitor with 0.5*K_LAW evidence warm start."""
        if similarity < TAU_ESSENCE:
            return 0
        count = 0
        for (name, scope), law in list(self.laws.items()):
            if scope is None:
                continue
            if scope[0] != "bp":
                continue
            if scope[1] != progenitor_bp_id:
                continue
            new_scope = ("bp", bp_id)
            if (name, new_scope) in self.laws:
                continue
            self.laws[(name, new_scope)] = Law(
                name=name,
                value=law.value.copy(),
                prior=law.prior,
                evidence=0.5 * K_LAW,
                status=0,
                scope=new_scope,
                observations=0,
                created_at=self.tick,
            )
            count += 1
        return count

    def observe_bounce(self, bp_id: int, measured_e: float):
        if bp_id is None:
            return
        k = ("restitution", ("bp", bp_id))
        val = np.array([np.clip(measured_e, 0.0, 0.98)], dtype=np.float32)
        cand = self.laws.get(k)
        if cand is None:
            self.laws[k] = Law(name="restitution", value=val, prior=PRIOR_EMERGENT,
                               evidence=5.0, status=2, scope=("bp", bp_id),
                               observations=1, created_at=self.tick)
        else:
            n = cand.observations
            cand.value = (cand.value * n + val) / (n + 1)
            cand.observations += 1
            cand.supports += 1
            cand.evidence = min(PRIOR_INNATE, cand.evidence + 10.0)
            cand.status = 2
        self._save_law(self.laws[k])


    def learn_material_from_book(self, bp_id: int, prop: str, val: float):
        """Книжная теория о физике материала (prop: mass, restitution, friction, break_speed) -> строго status=1!"""
        k = (prop, ("bp", int(bp_id)))
        existing = self.laws.get(k)
        if existing is not None and existing.status == 2:
            return existing
        law = Law(name=prop, value=np.array(list((float(val),)), dtype=np.float32),
                  prior=10.0, evidence=10.0, status=1, scope=("bp", int(bp_id)), observations=1)
        self.laws[k] = law
        self._save_law(law)
        return law

    def observe_material_in_world(self, bp_id: int, prop: str, measured_val: float, survived_impact: bool = False):
        """Обучение физике материала на реальном опыте просмотра/контакта -> переводит в твёрдый Закон status=2!"""
        k = (prop, ("bp", int(bp_id)))
        cand = self.laws.get(k)
        # Если предмет ВЫДЕРЖАЛ сильный удар (survived_impact=True) вопреки книжному мифу о хрупкости — развенчиваем миф!
        if prop == "break_speed" and survived_impact:
            if cand is not None and float(cand.value[0]) <= measured_val:
                if cand.status == 1:
                    del self.laws[k]
                    self.db.execute("DELETE FROM learned_laws WHERE name=? AND scope_kind='bp' AND scope_id=?", (prop, int(bp_id)))
                    self.db.commit()
                    return None
                cand.value[0] = float(measured_val) + 1.5
                self._save_law(cand)
            return cand

        v_arr = np.array(list((float(measured_val),)), dtype=np.float32)
        if cand is None or cand.status == 1:
            law = Law(name=prop, value=v_arr, prior=50.0, evidence=80.0,
                      status=2, scope=("bp", int(bp_id)), observations=1, supports=1)
            self.laws[k] = law
        else:
            cand.observations += 1
            cand.supports += 1
            cand.value = 0.70 * cand.value + 0.30 * v_arr
            cand.status = 2
            law = cand
        self._save_law(law)
        return law


    def register_law_hypothesis(self, name: str, value: np.ndarray, scope: tuple = ("global", 0),
                                from_book: bool = True) -> Law:
        """Регистрирует гипотезу закона в карантине (status=1) с байесовским счётчиком SPRT."""
        k = (name, scope)
        existing = self.laws.get(k)
        if existing is not None and existing.status == 2:
            return existing
        ev = HypothesisEvidence(alpha=1.4 if from_book else 1.0, beta=1.0, llr=0.2 if from_book else 0.0)
        law = Law(name=name, value=np.asarray(value, dtype=np.float32), prior=10.0, evidence=10.0,
                  status=1, scope=scope, observations=1)
        law._bayes = ev
        self.laws[k] = law
        self._save_law(law)
        return law

    def update_law_evidence(self, name: str, scope: tuple, matched: bool, sensor_weight: float = 1.0) -> str:
        """Обновляет Beta-апостериор и SPRT закона; затухание идёт только при opportunity_miss."""
        k = (name, scope)
        law = self.laws.get(k)
        if law is None:
            return "MISSING"
        ev = getattr(law, "_bayes", None)
        if ev is None:
            ev = HypothesisEvidence(alpha=2.5 if law.status == 2 else 1.2, beta=1.0,
                                    llr=2.3 if law.status == 2 else 0.0)
            law._bayes = ev
        verdict = ev.observe_support(sensor_weight) if matched else ev.observe_opportunity_miss(sensor_weight)
        law.evidence = round(ev.posterior_mean * 100.0, 2)
        if verdict == "CONFIRMED":
            law.status = 2
            self._save_law(law)
        elif verdict == "DEMOTE_TO_QUARANTINE":
            law.status = 1
            self._save_law(law)
        elif verdict == "DEBUNKED":
            del self.laws[k]
            self.db.execute("DELETE FROM learned_laws WHERE name=? AND scope_kind=? AND scope_id=?",
                            (name, str(scope[0]), int(scope[1])))
            self.db.execute("DELETE FROM law_bayes WHERE name=? AND scope_kind=? AND scope_id=?",
                            (name, str(scope[0]), int(scope[1])))
            self.db.commit()
        else:
            self._save_law(law)
        return verdict


    def distill_l1_l2(self, bp, state_code: int, quick_action: str,
                      deep_payload: Optional[dict] = None, from_book: bool = True,
                      external_memory=None, learned_props: Optional[dict] = None) -> dict:
        """
        Расщепляет новое знание (из сети, LLM или наблюдения):
        - Короткое правило -> в быстрый кэш Blueprint.l1_actions (status=1, карантин).
        - Глубокая информация -> в L2 (SQLite или внешний SKV через external_memory).
        """
        sc = int(state_code)
        existing = bp.l1_actions.get(sc)
        if existing is not None and existing.get("status") == 2 and from_book:
            return existing  # книга не перезаписывает проверенный практикой рефлекс!

        ev = HypothesisEvidence(alpha=1.4 if from_book else 1.1, beta=1.0, llr=0.2 if from_book else 0.0)
        entry = {"action": str(quick_action), "status": 1, "bayes": ev, "source": "book" if from_book else "obs"}
        bp.l1_actions[sc] = entry

        if deep_payload is not None:
            l2_key = f"bp_{bp.id}"
            bp.l2_ref = l2_key
            if external_memory is not None and hasattr(external_memory, "store_fact"):
                external_memory.store_fact(l2_key, deep_payload)
            else:
                self.db.execute(
                    "CREATE TABLE IF NOT EXISTS l2_knowledge (l2_key TEXT PRIMARY KEY, payload_json TEXT)"
                )
                self.db.execute(
                    "INSERT OR REPLACE INTO l2_knowledge VALUES (?, ?)",
                    (l2_key, json.dumps(deep_payload, ensure_ascii=False)),
                )
                self.db.commit()
        if learned_props is not None and hasattr(bp, "props"):
            if "hardness" in learned_props and np.isnan(bp.props[3]):
                bp.props[3] = float(np.clip(learned_props["hardness"], 0.0, 1.0))
            if "fragility" in learned_props and np.isnan(bp.props[4]):
                bp.props[4] = float(np.clip(learned_props["fragility"], 0.0, 1.0))
            if "thermal" in learned_props and np.isnan(bp.props[6]):
                bp.props[6] = float(np.clip(learned_props["thermal"], -1.0, 1.0))
        return entry

    def verify_l1_action(self, bp, state_code: int, succeeded: bool, sensor_weight: float = 1.0) -> str:
        """Проверяет L1-действие практикой через SPRT: успех -> status=2 (мгновенный рефлекс), провал -> запрос L2."""
        sc = int(state_code)
        entry = bp.l1_actions.get(sc)
        if entry is None:
            return "NO_L1_RULE"
        ev = entry["bayes"]
        verdict = ev.observe_support(sensor_weight) if succeeded else ev.observe_opportunity_miss(sensor_weight)
        if verdict == "CONFIRMED":
            entry["status"] = 2
        elif verdict == "DEMOTE_TO_QUARANTINE":
            entry["status"] = 1
        elif verdict == "DEBUNKED":
            del bp.l1_actions[sc]
        return verdict

    def fetch_l2(self, bp, external_memory=None) -> Optional[dict]:
        """Ленивая подгрузка глубокой карточки L2 (только при поломке L1 или явной задаче)."""
        if not bp.l2_ref:
            return None
        if external_memory is not None and hasattr(external_memory, "recall_facts"):
            res = external_memory.recall_facts(bp.l2_ref, limit=1)
            if res:
                return res[0]
        try:
            row = self.db.execute("SELECT payload_json FROM l2_knowledge WHERE l2_key=?", (bp.l2_ref,)).fetchone()
            return json.loads(row[0]) if row else None
        except Exception:
            _log.warning("Не удалось загрузить L2-карточку из БД", exc_info=True)
            return None

    def tick_forward(self):
        self.tick += 1
        dead = []
        for k, law in list(self.laws.items()):
            if law.prior >= PRIOR_INNATE or getattr(law, "_bayes", None) is not None:
                continue
            law.evidence *= DECAY
            if law.status == 0 and (self.tick - law.created_at) > TTL:
                dead.append(k)
        for k in dead:
            del self.laws[k]


# ------------------------------------------------------------- track state
class _TrackState:
    __slots__ = (
        "age", "warmup_done", "prev_obs", "prev_obs_vel", "v_smooth",
        "high_ticks", "last_abduct", "abduct_count",
    )

    def __init__(self):
        self.age = 0
        self.warmup_done = False
        self.prev_obs: Optional[np.ndarray] = None
        self.prev_obs_vel: Optional[np.ndarray] = None
        self.v_smooth: Optional[np.ndarray] = None
        self.high_ticks = 0
        self.last_abduct = -10000
        self.abduct_count = 0


# ------------------------------------------------------------------ loop
class InferenceLoop:
    def __init__(self, core, seed_config: Union[str, dict, None] = "seed_config.json",
                 sigma: float = 0.05, dt: float = DEFAULT_DT, oracle=None, db_path: str = ":memory:",
                 conn: Optional[sqlite3.Connection] = None):
        self.core = core
        self.laws = LawDB(seed_config, db_path=db_path, conn=conn)
        self.sigma = sigma
        self.dt = dt
        self.oracle = oracle

        self.tracks: Dict[int, _TrackState] = {}
        self.tick_count = 0
        self.boredom_count = 0
        self.last_curiosity: Optional[int] = None
        self._known_blueprints: Set[int] = set(core.blueprints.keys())

    def _track(self, iid: int) -> _TrackState:
        tr = self.tracks.get(iid)
        if tr is None:
            tr = _TrackState()
            self.tracks[iid] = tr
        return tr

    def predict(self, x_prev: np.ndarray, v_prev: np.ndarray,
                bp_id: Optional[int] = None,
                container_id: Optional[int] = None):
        """Euler: v' = v + g*dt; x' = x + v'*dt. Matches the observation scheme."""
        g = self.laws.value("gravity", bp_id=bp_id, container_id=container_id)
        if g is None:
            g = np.zeros(3, np.float32)
        v_pred = v_prev + g * self.dt
        x_pred = x_prev + v_pred * self.dt
        return x_pred, v_pred

    def _surprise(self, x_pred, v_pred, x_obs, v_obs, sigma, collision):
        if collision:
            return 0.0
        err_x = float(np.linalg.norm(x_obs - x_pred))
        s_x = 0.0 if err_x < THETA_SUPPORT * sigma else err_x / sigma
        if v_obs is not None:
            err_v = float(np.linalg.norm(v_obs - v_pred))
            s_v = 0.0 if err_v < THETA_SUPPORT * sigma else err_v / sigma
        else:
            s_v = 0.0
        return max(s_x, s_v)

    def find_progenitor(self, essence: np.ndarray,
                        blueprints: Dict[int, Any]) -> Tuple[Optional[int], float]:
        best_id, best_sim = None, 0.0
        en = float(np.linalg.norm(essence))
        if en == 0.0:
            return None, 0.0
        for bp_id, bp in blueprints.items():
            if bp.status not in (1, 2):
                continue
            bn = float(np.linalg.norm(bp.essence_anchor))
            if bn == 0.0:
                continue
            sim = float(np.dot(essence, bp.essence_anchor) / (en * bn))
            if sim > best_sim:
                best_sim, best_id = sim, bp_id
        return best_id, best_sim

    def curiosity_target(self) -> Optional[int]:
        if self.boredom_count < BOREDOM_N:
            return None
        candidates = []
        for iid, inst in self.core.instances.items():
            bp = self.core.blueprints.get(inst.blueprint_id)
            if bp is not None and bp.status == 0:
                unc = max(0.0, 1.0 - bp.evidence / 100.0)
                candidates.append((unc, iid))
        if not candidates:
            self.last_curiosity = None
            return None
        candidates.sort(reverse=True)
        self.last_curiosity = candidates[0][1]
        return self.last_curiosity

    def step(self, observations: List[dict]) -> dict:
        """Batched step. observations = [{iid, pulse, sigma?, collision?}, ...]

        pulse is the dict that goes to core.commit().
        """
        result = {
            "surprises": {},
            "abductions": [],
            "curiosity": None,
            "support": [],
            "contradiction": [],
        }

        if not observations:
            self.boredom_count += 1
            result["curiosity"] = self.curiosity_target()
            self.tick_count += 1
            self.laws.tick_forward()
            return result

        # 1. Predict BEFORE commit (from current physics state)
        predictions = {}
        for obs in observations:
            iid = obs.get("iid")
            if iid is None or iid not in self.core.instances:
                continue
            inst = self.core.instances[iid]
            tr = self._track(iid)
            if not tr.warmup_done:
                continue
            x_pred, v_pred = self.predict(
                inst.coords, inst.velocity,
                bp_id=inst.blueprint_id, container_id=inst.parent_id,
            )
            predictions[iid] = (x_pred, v_pred)

        # 2. Commit — advances physics, sets observed_* (passive B2 channel)
        pulses = [obs.get("pulse", obs) for obs in observations]
        self.core.commit(pulses, defer_db=(getattr(self.core, 'db_path', '') == ':memory:'))

        # Подтягиваем iid для только что созданных объектов, чтобы не терять 1-й тик прогрева
        for obs in observations:
            if obs.get("iid") is None:
                p = obs.get("pulse", obs)
                ext = p.get("external_ref")
                if ext is not None:
                    obs["iid"] = self.core.ext_refs.get((p["source_type_id"], ext))

        # 3. Inherit laws for new blueprints (only if they are candidates)
        for bp_id, bp in self.core.blueprints.items():
            if bp_id in self._known_blueprints:
                continue
            self._known_blueprints.add(bp_id)
            if bp.status != 0:
                continue
            prog_id, sim = self.find_progenitor(bp.essence_anchor, self.core.blueprints)
            if prog_id is not None and prog_id != bp_id:
                self.laws.inherit_from(bp_id, prog_id, sim)

        # 4. Per-object surprise + local learning
        dv_by_iid: Dict[int, List[np.ndarray]] = {}
        for obs in observations:
            iid = obs.get("iid")
            if iid is None or iid not in self.core.instances:
                continue
            inst = self.core.instances[iid]
            tr = self._track(iid)
            tr.age += 1

            if inst.observed_coords is None:
                continue

            obs_c = inst.observed_coords
            obs_v = inst.observed_velocity

            if not tr.warmup_done:
                if obs.get("collision", False) and obs_v is not None and tr.prev_obs_vel is not None:
                    v_in = float(np.linalg.norm(tr.prev_obs_vel))
                    v_out = float(np.linalg.norm(obs_v))
                    if v_in > 0.8 and float(np.dot(tr.prev_obs_vel, obs_v)) < -0.15:
                        meas_e = min(0.98, v_out / v_in)
                        known_e = self.laws.value("restitution", bp_id=inst.blueprint_id)
                        exp_e = float(known_e[0]) if known_e is not None else 0.0
                        err_e = abs(meas_e - exp_e) * v_in
                        result["surprises"][iid] = 0.0 if err_e < THETA_SUPPORT * self.sigma else err_e / self.sigma
                        self.laws.observe_bounce(inst.blueprint_id, meas_e)
                tr.prev_obs = obs_c.copy()
                tr.prev_obs_vel = obs_v.copy() if obs_v is not None else None
                if tr.age >= WARMUP_TICKS:
                    tr.warmup_done = True
                continue

            if tr.prev_obs is None:
                tr.prev_obs = obs_c.copy()
                tr.prev_obs_vel = obs_v.copy() if obs_v is not None else None
                continue

            if iid not in predictions:
                tr.prev_obs = obs_c.copy()
                tr.prev_obs_vel = obs_v.copy() if obs_v is not None else None
                continue

            x_pred, v_pred = predictions[iid]
            sigma = obs.get("sigma", self.sigma)
            collision = obs.get("collision", False)
            if collision and obs_v is not None and tr.prev_obs_vel is not None:
                v_in = float(np.linalg.norm(tr.prev_obs_vel))
                v_out = float(np.linalg.norm(obs_v))
                # Реальный удар на скорости > 0.8 м/с с разворотом вектора (отскок от стены/пола!)
                if v_in > 0.8 and float(np.dot(tr.prev_obs_vel, obs_v)) < -0.15:
                    meas_e = min(0.98, v_out / v_in)
                    known_e = self.laws.value("restitution", bp_id=inst.blueprint_id)
                    exp_e = float(known_e[0]) if known_e is not None else 0.0
                    err_e = abs(meas_e - exp_e) * v_in
                    s = 0.0 if err_e < THETA_SUPPORT * sigma else err_e / sigma
                    self.laws.observe_bounce(inst.blueprint_id, meas_e)
                else:
                    s = 0.0
            else:
                s = self._surprise(x_pred, v_pred, obs_c, obs_v, sigma, collision)
            result["surprises"][iid] = s

            if s == 0.0:
                self.laws.observe_support(
                    "gravity", bp_id=inst.blueprint_id, container_id=inst.parent_id,
                )
                tr.high_ticks = 0
                result["support"].append(iid)
            else:
                result["contradiction"].append(iid)
                if obs_v is not None and tr.prev_obs_vel is not None:
                    dv = (obs_v - tr.prev_obs_vel) / self.dt
                    dv_by_iid.setdefault(iid, []).append(dv)

                tr.high_ticks += 1
                if (tr.high_ticks >= N_ABDUCT
                        and (self.tick_count - tr.last_abduct) >= COOLDOWN_ABDUCT
                        and self.oracle is not None):
                    tr.last_abduct = self.tick_count
                    tr.abduct_count += 1
                    result["abductions"].append(iid)
                    try:
                        self.oracle(iid, self)
                    except Exception:
                        _log.warning("Oracle упал при абдукции iid=%s", iid, exc_info=True)
                        pass
                    tr.high_ticks = 0

            if obs_v is not None:
                if tr.v_smooth is None:
                    tr.v_smooth = obs_v.copy()
                else:
                    is_bounce_y = (
                        (float(tr.v_smooth[1]) < -0.8 and float(obs_v[1]) > 0.2)
                        or (float(tr.v_smooth[1]) > 0.8 and float(obs_v[1]) < -0.2)
                    )
                    tr.v_smooth = (1.0 - VELOCITY_EMA) * tr.v_smooth + VELOCITY_EMA * obs_v
                    if is_bounce_y:
                        tr.v_smooth[1] = float(obs_v[1])

            tr.prev_obs = obs_c.copy()
            tr.prev_obs_vel = obs_v.copy() if obs_v is not None else None

        # 5. Average dv per tick (one physical event per object, not N)
        for iid, dv_list in dv_by_iid.items():
            if not dv_list or iid not in self.core.instances:
                continue
            inst = self.core.instances[iid]
            avg_dv = np.mean(np.stack(dv_list, axis=0), axis=0)
            self.laws.observe_contradiction(
                "gravity", avg_dv,
                bp_id=inst.blueprint_id, container_id=inst.parent_id,
            )

        # 6. Reconcile: jump physics to observation
        for obs in observations:
            iid = obs.get("iid")
            if iid is None or iid not in self.core.instances:
                continue
            inst = self.core.instances[iid]
            if inst.observed_coords is not None:
                inst.coords = inst.observed_coords.copy()
            tr = self.tracks.get(iid)
            if tr is not None and tr.v_smooth is not None:
                inst.velocity = tr.v_smooth.copy()
            elif inst.observed_velocity is not None:
                inst.velocity = inst.observed_velocity.copy()

        # 7. Boredom + curiosity
        max_s = max(result["surprises"].values()) if result["surprises"] else 0.0
        if max_s > BOREDOM_THETA:
            self.boredom_count = 0
        else:
            self.boredom_count += 1

        result["curiosity"] = self.curiosity_target()
        self.tick_count += 1
        self.laws.tick_forward()
        return result


# ----------------------------------------------------------------- tests
if __name__ == "__main__":
    import time
    from .core import HierarchicalVectorWorldEngine, Blueprint

    eye = np.eye(4, 64, dtype=np.float32)

    def make_core():
        bps = [
            Blueprint(
                id=i, space_id=1, essence_anchor=eye[i], mass_default=m,
                evidence=100.0, state_matrix=eye,
                transition_rules={0: {1}, 1: {0, 2}, 2: {0, 1}},
                excl_groups={0: 1, 1: 1, 2: 1}, default_fragments=0,
            )
            for i, m in [(1, 100.0), (2, 10.0), (3, 1.0)]
        ]
        return HierarchicalVectorWorldEngine(db_path=":memory:", default_blueprints=bps)

    def add_ball(core, pos, vel=None, bp_id=3, ext_ref=500, parent=0):
        vel = vel or [0.0, 0.0, 0.0]
        core.commit([{
            "pulse_id": 700000 + ext_ref,
            "timestamp": 0,
            "source_type_id": 4,
            "external_ref": ext_ref,
            "confidence": 0.99,
            "space_id": 1,
            "blueprint_id": bp_id,
            "container_id": parent,
            "essence_vector": eye[bp_id].tolist(),
            "state_code": 1,
            "local_coords": list(pos),
            "observed_velocity": list(vel),
        }])
        return core.ext_refs[(4, ext_ref)]

    def ball_pulse(iid, ts, core, pos, vel):
        inst = core.instances[iid]
        ext_ref = next(k[1] for k, v in core.ext_refs.items() if v == iid)
        return {
            "pulse_id": ts * 1000 + iid,
            "timestamp": ts,
            "source_type_id": 4,
            "external_ref": ext_ref,
            "confidence": 0.99,
            "space_id": 1,
            "container_id": inst.parent_id,
            "essence_vector": inst.essence.tolist(),
            "local_coords": list(pos),
            "observed_velocity": list(vel),
        }

    def test_noise():
        """T1: noisy sensor does not break innate gravity."""
        print("[T1] noise vs innate gravity (collision=True)")
        core = make_core()
        iid = add_ball(core, (0, 0, 0))
        loop = InferenceLoop(core, seed_config=None, sigma=0.05)
        rng = np.random.default_rng(42)
        for t in range(1000):
            pos = (0, 0, 0) + rng.normal(0, 0.05, 3)
            vel = (0, 0, 0) + rng.normal(0, 0.05, 3)
            pulse = ball_pulse(iid, t + 1, core, pos, vel)
            loop.step([{"iid": iid, "collision": True,
                        "pulse": pulse, "sigma": 0.05}])
        g = loop.laws.laws[("gravity", None)]
        assert g.status == 2, f"innate broken: {g.status}"
        scoped = [k for k in loop.laws.laws if k[1] == ("bp", 3)]
        assert not scoped, f"false scoped law: {scoped}"
        print(f"  innate status={g.status}, scoped={len(scoped)}, PASS")

    def test_antigravity():
        """T2: scoped anti-gravity law is learned via contradictions."""
        print("[T2] antigravity inside container")
        core = make_core()
        cid_res = core.commit([{
            "pulse_id": 800001, "timestamp": 0, "source_type_id": 4,
            "external_ref": 800, "confidence": 0.99, "space_id": 1,
            "blueprint_id": 2, "container_id": 0,
            "essence_vector": eye[2].tolist(), "state_code": 1,
            "local_coords": [0, 0, 0],
        }])
        cid = cid_res["created"][0]["instance_id"]
        iid = add_ball(core, (0, 5, 0), parent=cid)

        loop = InferenceLoop(core, seed_config=None, sigma=0.05)
        g_up = np.array([0.0, 9.8, 0.0], np.float32)
        dt = 0.05
        x = np.array([0.0, 5.0, 0.0], np.float32)
        v = np.array([0.0, 0.0, 0.0], np.float32)
        surprises = []
        for t in range(100):
            v = v + g_up * dt
            x = x + v * dt
            pulse = ball_pulse(iid, t + 1, core, x, v)
            r = loop.step([{"iid": iid, "pulse": pulse,
                            "collision": False, "sigma": 0.05}])
            surprises.append(r["surprises"].get(iid, 0.0))

        sk = ("gravity", ("container", cid))
        assert sk in loop.laws.laws, f"no scoped law: {list(loop.laws.laws.keys())}"
        scoped = loop.laws.laws[sk]
        print(f"  scoped: status={scoped.status}, value={scoped.value.tolist()}, obs={scoped.observations}")
        assert scoped.status == 2, f"scoped not activated: {scoped.status}"
        assert scoped.value[1] > 5.0, f"scoped value wrong: {scoped.value}"

        g_global = loop.laws.laws[("gravity", None)]
        assert g_global.status == 2 and g_global.value[1] < 0, "innate damaged"

        first10 = float(np.mean(surprises[:10]))
        last10 = float(np.mean(surprises[-10:]))
        print(f"  surprise: first10={first10:.2f} last10={last10:.2f}")
        assert last10 < first10 * 0.3, f"surprise no drop: {first10:.2f}->{last10:.2f}"
        print("  PASS")

    def test_transfer():
        """T3: inheritance gives warm start via essence similarity."""
        print("[T3] transfer via essence inheritance")
        core = make_core()
        loop = InferenceLoop(core, seed_config={})
        # manually plant a scoped law at bp=3
        loop.laws.laws[("gravity", ("bp", 3))] = Law(
            name="gravity",
            value=np.array([0.0, 9.8, 0.0], np.float32),
            prior=PRIOR_INNATE, evidence=PRIOR_INNATE, status=2,
            scope=("bp", 3),
        )
        # progenitor should be bp=3 for essence similar to eye[3]
        essence = eye[3] + 0.01 * np.random.default_rng(1).standard_normal(64).astype(np.float32)
        prog_id, sim = loop.find_progenitor(essence, core.blueprints)
        assert prog_id == 3, f"progenitor wrong: {prog_id}, sim={sim}"

        new_bp_id = 9001
        count = loop.laws.inherit_from(new_bp_id, 3, sim)
        assert count >= 1, f"no inheritance: {count}"
        new_key = ("gravity", ("bp", new_bp_id))
        assert new_key in loop.laws.laws, "inherited law missing"
        new_law = loop.laws.laws[new_key]
        assert new_law.evidence == 0.5 * K_LAW, f"wrong evidence: {new_law.evidence}"
        assert new_law.status == 0, f"should be candidate: {new_law.status}"
        print(f"  inherited: evidence={new_law.evidence}, status={new_law.status}, PASS")

    def test_curiosity():
        """T4: curiosity fires on boredom when candidates exist."""
        print("[T4] curiosity on boredom")
        core = make_core()
        core.blueprints[9001] = Blueprint(
            id=9001, space_id=1, essence_anchor=eye[3] + 0.3,
            mass_default=1.0, evidence=10.0, state_matrix=eye,
            transition_rules={0: {1}, 1: {0, 2}, 2: {0, 1}},
            excl_groups={0: 1, 1: 1, 2: 1}, status=0,
        )
        core.commit([{
            "pulse_id": 910001, "timestamp": 0, "source_type_id": 4,
            "external_ref": 910, "confidence": 0.99, "space_id": 1,
            "blueprint_id": 9001, "container_id": 0,
            "essence_vector": (eye[3] + 0.3).tolist(),
            "state_code": 1, "local_coords": [5, 5, 0],
        }])
        cand_iid = core.ext_refs[(4, 910)]

        loop = InferenceLoop(core, seed_config={})
        for _ in range(30):
            loop.step([])
        assert loop.boredom_count >= BOREDOM_N, f"boredom not reached: {loop.boredom_count}"
        target = loop.curiosity_target()
        assert target == cand_iid, f"curiosity wrong: {target} vs {cand_iid}"
        print(f"  boredom={loop.boredom_count}, target={target}, PASS")

    def test_abduction_throttle():
        """T5: abduction is throttled, not called every tick."""
        print("[T5] abduction throttle")
        core = make_core()
        iid = add_ball(core, (0, 10, 0), vel=[0, 0, 0])
        calls = {"n": 0}

        def oracle(iid, loop):
            calls["n"] += 1

        loop = InferenceLoop(core, seed_config=None, oracle=oracle)
        x = np.array([0.0, 10.0, 0.0], np.float32)
        v = np.array([0.0, 0.0, 0.0], np.float32)
        for t in range(200):
            v = v + np.array([0.0, 9.8, 0.0], np.float32) * 0.05
            x = x + v * 0.05
            pulse = ball_pulse(iid, t + 1, core, x, v)
            loop.step([{"iid": iid, "pulse": pulse, "collision": False}])
        print(f"  oracle calls: {calls['n']} in 200 ticks")
        assert 1 <= calls["n"] < 20, f"throttle broken: {calls['n']}"
        print("  PASS")

    t0 = time.perf_counter()
    test_noise()
    test_antigravity()
    test_transfer()
    test_curiosity()
    test_abduction_throttle()
    print(f"\nAll 5 loop tests passed in {(time.perf_counter() - t0) * 1000:.1f} ms")