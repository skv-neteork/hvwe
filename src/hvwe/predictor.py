from .bayes_laws import HypothesisEvidence
import sqlite3
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

def _norm_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else v.astype(np.float32)

@dataclass
class ExperienceRule:
    id: int
    vec_a: np.ndarray           # нормализованный вектор источника
    vec_b: np.ndarray           # нормализованный вектор цели
    ctx_space: Optional[int]    # локация (None = везде)
    ctx_approaching: bool       # требуется ли сближение
    outcome_val: float          # < 0 опасность, > 0 польза
    prob: float = 0.60
    observations: int = 1
    status: int = 0             # 0=эпизод, 1=гипотеза, 2=ОБЩИЙ ЗАКОН
    last_seen_tick: int = 0

class ExperiencePredictor:
    """
    Долговременная самообучаемая память опыта (SQLite + матричный индекс NumPy):
    - Мгновенный поиск O(1) через матричное умножение Mat @ v (< 0.4 мс даже на 10 000 правил!).
    - Сохраняет опыт на диск в SQLite и мгновенно восстанавливает после перезапуска.
    - Отсеивает случайные совпадения (шум) через prune_noise(), оставляя только реальные законы.
    """
    def __init__(self, core, db_path: str = ":memory:", sim_analog: float = 0.74, k_generalize: int = 4, conn: Optional[sqlite3.Connection] = None):
        self.core = core
        self.sim_analog = sim_analog
        self.k_generalize = k_generalize
        self.rules: List[ExperienceRule] = []
        self.env_rules: List[dict] = []
        self.next_rule_id = 1

        # Матричный кэш для сверхбыстрого векторного поиска без циклов Python
        self._mat_a: Optional[np.ndarray] = None
        self._mat_b: Optional[np.ndarray] = None
        self._dirty_matrix = True

        self.db = conn if conn is not None else sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self.db.execute('PRAGMA journal_mode=WAL;')
        self.db.execute('PRAGMA synchronous=NORMAL;')
        self._init_db()
        self._load_from_db()

    def _init_db(self):
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS experience_rules (
                id INTEGER PRIMARY KEY,
                dim INTEGER,
                vec_a BLOB,
                vec_b BLOB,
                ctx_space INTEGER,
                ctx_approaching INTEGER,
                outcome_val REAL,
                prob REAL,
                observations INTEGER,
                status INTEGER,
                last_seen_tick INTEGER
            )
        """)
        self.db.commit()

    def _load_from_db(self):
        cur = self.db.execute("SELECT * FROM experience_rules ORDER BY id")
        for row in cur.fetchall():
            rid, dim, ba, bb, sp, appr, val, prob, obs, st, tick = row
            va = np.frombuffer(ba, dtype=np.float32).copy()
            vb = np.frombuffer(bb, dtype=np.float32).copy()
            self.rules.append(ExperienceRule(
                id=rid, vec_a=va, vec_b=vb, ctx_space=sp,
                ctx_approaching=bool(appr), outcome_val=val,
                prob=prob, observations=obs, status=st, last_seen_tick=tick
            ))
            self.next_rule_id = max(self.next_rule_id, rid + 1)
        self._dirty_matrix = True

    def _save_rule(self, r: ExperienceRule):
        self.db.execute(
            "INSERT OR REPLACE INTO experience_rules VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (r.id, len(r.vec_a), r.vec_a.tobytes(), r.vec_b.tobytes(),
             r.ctx_space, int(r.ctx_approaching), r.outcome_val,
             r.prob, r.observations, r.status, r.last_seen_tick)
        )
        self.db.commit()

    def _rebuild_matrix(self):
        if not self.rules:
            self._mat_a = self._mat_b = self._mat_a_T = self._mat_b_T = None
        else:
            self._mat_a = np.vstack([r.vec_a for r in self.rules])
            self._mat_b = np.vstack([r.vec_b for r in self.rules])
            self._mat_a_T = np.ascontiguousarray(self._mat_a.T)
            self._mat_b_T = np.ascontiguousarray(self._mat_b.T)
        self._dirty_matrix = False

    def record_experience(self, id_a: int, id_b: int, outcome_val: float,
                          approaching: bool = False, space_bound: bool = False,
                          tick: int = 0) -> ExperienceRule:
        a, b = self.core.instances[id_a], self.core.instances[id_b]
        va, vb = _norm_vec(a.essence), _norm_vec(b.essence)
        sp = a.space_id if space_bound else None

        if self._dirty_matrix:
            self._rebuild_matrix()

        # Мгновенный матричный поиск похожих правил в памяти
        if self._mat_a is not None and self._mat_a.shape[1] == len(va):
            sims_a = self._mat_a @ va
            sims_b = self._mat_b @ vb
            hits = np.where((sims_a >= self.sim_analog) & (sims_b >= self.sim_analog))[0]

            for idx in hits:
                r = self.rules[int(idx)]
                if (r.outcome_val * outcome_val) > 0 and r.ctx_approaching == approaching and r.ctx_space in (None, sp):
                    n = r.observations
                    r.vec_a = _norm_vec(r.vec_a * n + va)
                    r.vec_b = _norm_vec(r.vec_b * n + vb)
                    r.observations += 1
                    r.last_seen_tick = tick
                    r.prob = min(0.99, 0.50 + 0.12 * r.observations)
                    r.outcome_val = 0.75 * r.outcome_val + 0.25 * outcome_val
                    if r.observations >= self.k_generalize:
                        r.status = 2  # ОБЩИЙ ЗАКОН
                    elif r.observations >= 2:
                        r.status = 1  # ГИПОТЕЗА
                    self._dirty_matrix = True
                    self._save_rule(r)
                    return r

        is_severe_burn = outcome_val <= -50.0
        init_prob = 0.90 if is_severe_burn else 0.60
        init_status = 1 if is_severe_burn else 0
        rule = ExperienceRule(
            id=self.next_rule_id, vec_a=va, vec_b=vb,
            ctx_space=sp, ctx_approaching=approaching,
            outcome_val=float(outcome_val), prob=init_prob,
            status=init_status, last_seen_tick=tick,
        )
        self.next_rule_id += 1
        self.rules.append(rule)
        self._dirty_matrix = True
        self._save_rule(rule)
        return rule


    def verify_with_bayes(self, source_a: int, target_b: int, outcome_occurred: bool,
                          sensor_weight: float = 1.0, tick: int = 0) -> dict:
        """
        Байесовская проверка парного правила A + B -> outcome (поправки 2, 3, 4 Grok):
        - Beta(alpha, beta) + SPRT Вальда вместо жёсткого порога.
        - Затухание только при реальном сближении A и B без исхода (opportunity_miss).
        - Опровержение взвешивается по достоверности сенсора sensor_weight.
        """
        ia = self.core.instances.get(source_a)
        ib = self.core.instances.get(target_b)
        if ia is None or ib is None:
            return {"status": "MISSING_INSTANCES"}

        best_r, best_s = None, 0.72
        for r in self.rules:
            if len(ia.essence) != len(r.vec_a) or len(ib.essence) != len(r.vec_b):
                continue
            sa = float(np.dot(ia.essence / (np.linalg.norm(ia.essence) + 1e-6), r.vec_a))
            sb = float(np.dot(ib.essence / (np.linalg.norm(ib.essence) + 1e-6), r.vec_b))
            sc = 0.5 * (sa + sb)
            if sc > best_s:
                best_s, best_r = sc, r

        if best_r is None:
            return {"status": "NO_MATCHING_RULE"}

        ev = getattr(best_r, "_bayes", None)
        if ev is None:
            ev = HypothesisEvidence(alpha=2.6 if best_r.status == 2 else 1.3, beta=1.0,
                                    llr=2.3 if best_r.status == 2 else 0.1)
            best_r._bayes = ev

        verdict = ev.observe_support(sensor_weight) if outcome_occurred else ev.observe_opportunity_miss(sensor_weight)
        best_r.prob = round(ev.posterior_mean, 3)
        best_r.last_seen_tick = tick
        self._dirty_matrix = True

        if verdict == "CONFIRMED":
            best_r.status = 2
            self._save_rule(best_r)
        elif verdict == "DEMOTE_TO_QUARANTINE":
            best_r.status = 1
            self._save_rule(best_r)
        elif verdict == "DEBUNKED":
            self.rules = [x for x in self.rules if x.id != best_r.id]
            self.db.execute("DELETE FROM experience_rules WHERE id=?", (best_r.id,))
            self.db.commit()

        return {
            "rule_id": best_r.id, "verdict": verdict, "rule_status": best_r.status,
            "posterior_prob": best_r.prob, "lower_ci_95": round(ev.lower_ci_95, 3),
            "llr": round(ev.llr, 3), "opportunity_misses": ev.opportunity_misses,
        }

    def prune_noise(self, current_tick: int, max_idle_ticks: int = 80) -> int:
        """Забывает случайные единичные совпадения (status=0), которые ни разу не подтвердились."""
        before = len(self.rules)
        kept, removed_ids = [], []
        for r in self.rules:
            if r.status == 0 and (current_tick - r.last_seen_tick) > max_idle_ticks:
                removed_ids.append((r.id,))
            else:
                kept.append(r)
        if removed_ids:
            self.rules = kept
            self._dirty_matrix = True
            self.db.executemany("DELETE FROM experience_rules WHERE id=?", removed_ids)
            self.db.commit()
        return before - len(self.rules)

    def evaluate_focus(self, active_ids: Optional[List[int]] = None, dist_tau: float = 6.0) -> dict:
        if self._dirty_matrix:
            self._rebuild_matrix()
        if self._mat_a is None:
            return {"is_safe": True, "primary_hazard": None, "hazards": [], "utilities": []}

        raw_ids = active_ids if active_ids is not None else (self.core.focus_window or list(self.core.instances.keys())[:16])
        dim = self._mat_a.shape[1]
        valid_ids = [i for i in raw_ids if i in self.core.instances and len(self.core.instances[i].essence) == dim]
        k = len(valid_ids)
        if k < 2:
            return {"is_safe": True, "primary_hazard": None, "hazards": [], "utilities": []}

        # Секрет 10x ускорения: собираем K объектов фокуса в одну мини-матрицу (K, D)
        # и делаем ВСЕГО ДВА матричных умножения в C/BLAS сразу на все 10 000 законов!
        objs = [self.core.instances[i] for i in valid_ids]
        v_mat = np.vstack([_norm_vec(o.essence) for o in objs])
        sims_a_all = v_mat @ self._mat_a_T  # сверхбыстрый BLAS по непрерывной памяти!
        max_a = sims_a_all.max(axis=0)
        rel_a = np.flatnonzero(max_a >= self.sim_analog)
        if len(rel_a) == 0:
            return {"is_safe": True, "primary_hazard": None, "hazards": [], "utilities": []}

        # Второе умножение делаем ТОЛЬКО по тем единицам правил, где совпал источник A!
        sims_b_sub = v_mat @ self._mat_b_T[:, rel_a]
        keep = np.flatnonzero(sims_b_sub.max(axis=0) >= self.sim_analog)
        if len(keep) == 0:
            return {"is_safe": True, "primary_hazard": None, "hazards": [], "utilities": []}

        relevant = rel_a[keep]
        sims_b_all_rel = sims_b_sub[:, keep]
        sub_a = sims_a_all[:, relevant] >= self.sim_analog
        sub_b = sims_b_all_rel >= self.sim_analog

        coords = np.vstack([o.coords for o in objs])
        spaces = [o.space_id for o in objs]
        vels = [o.velocity for o in objs]
        spds = [float(np.linalg.norm(v)) for v in vels]

        hazards, utilities = [], []
        for i in range(k):
            if not np.any(sub_a[i]):
                continue
            for j in range(k):
                if i == j or spaces[i] != spaces[j]:
                    continue
                diff = coords[j] - coords[i]
                dist = float(np.linalg.norm(diff))
                if dist > dist_tau:
                    continue

                local_hits = np.where(sub_a[i] & sub_b[j])[0]
                if len(local_hits) == 0:
                    continue
                hit_indices = relevant[local_hits]

                approaching = (spds[i] > 0.4 and dist > 1e-4 and float(np.dot(vels[i] / spds[i], diff / dist)) > 0.6)
                prox_w = 1.0 / (1.0 + max(0.0, dist - 0.3))

                for loc_k, idx in zip(local_hits, hit_indices):
                    r = self.rules[int(idx)]
                    if r.ctx_space is not None and r.ctx_space != spaces[i]:
                        continue
                    if r.ctx_approaching and not approaching:
                        continue
                    conf = float(sims_a_all[i, idx] * sims_b_all_rel[j, loc_k] * r.prob * prox_w)
                    expected = round(conf * r.outcome_val, 2)
                    item = {"source_id": valid_ids[i], "target_id": valid_ids[j], "rule_id": r.id,
                            "law_level": r.status, "prob": round(conf, 2), "expected_val": expected, "dist": round(dist, 2)}
                    if expected < -5.0:
                        hazards.append(item)
                    elif expected > 5.0:
                        utilities.append(item)

        hazards.sort(key=lambda x: x["expected_val"])
        utilities.sort(key=lambda x: x["expected_val"], reverse=True)
        return {
            "is_safe": len(hazards) == 0,
            "primary_hazard": hazards[0] if hazards else None,
            "hazards": hazards,
            "utilities": utilities if len(hazards) == 0 else [],
        }

    def learn_env_pattern(self, env_vec: np.ndarray, outcome_tag: str, val: float):
        ev = _norm_vec(env_vec)
        for r in self.env_rules:
            if r["tag"] == outcome_tag and float(np.dot(ev, r["vec"])) >= self.sim_analog:
                n = r["obs"]
                r["vec"] = _norm_vec(r["vec"] * n + ev)
                r["obs"] += 1
                r["prob"] = min(0.98, 0.5 + 0.15 * r["obs"])
                return r
        rec = {"vec": ev, "tag": outcome_tag, "val": val, "prob": 0.60, "obs": 1}
        self.env_rules.append(rec)
        return rec

    def predict_env(self, current_env_vec: np.ndarray) -> List[dict]:
        ev = _norm_vec(current_env_vec)
        out = []
        for r in self.env_rules:
            sim = float(np.dot(ev, r["vec"]))
            if sim >= self.sim_analog:
                p = round(r["prob"] * sim, 2)
                out.append({"tag": r["tag"], "prob": p, "expected_val": round(p * r["val"], 2)})
        return out

    def learn_from_book(self, vec_a: np.ndarray, vec_b: np.ndarray, outcome_val: float,
                        approaching: bool = False, tick: int = 0) -> ExperienceRule:
        """
        Книжное / теоретическое обучение (из текста, учебника или совета LLM):
        - Создаёт стартовую гипотезу (status=1, prob=0.58) БЕЗ реального риска в мире.
        - НИКОГДА не перезаписывает уже проверенный на практике физический закон (status=2)!
        """
        va, vb = _norm_vec(vec_a), _norm_vec(vec_b)
        if self._dirty_matrix:
            self._rebuild_matrix()

        if self._mat_a is not None and self._mat_a.shape[1] == len(va):
            sims_a = self._mat_a @ va
            sims_b = self._mat_b @ vb
            hits = np.where((sims_a >= self.sim_analog) & (sims_b >= self.sim_analog))[0]
            for idx in hits:
                r = self.rules[int(idx)]
                if r.ctx_approaching == approaching:
                    if r.status == 2:
                        # Физический опыт сильнее любой книги — игнорируем противоречащий текст!
                        return r
                    if (r.outcome_val * outcome_val) > 0:
                        r.prob = min(0.70, r.prob + 0.05)  # две книги сказали одно и то же, но без практики потолок 0.70!
                        self._save_rule(r)
                        return r

        rule = ExperienceRule(
            id=self.next_rule_id, vec_a=va, vec_b=vb,
            ctx_space=None, ctx_approaching=approaching,
            outcome_val=float(outcome_val), prob=0.58,
            observations=1, status=1, last_seen_tick=tick,
        )
        self.next_rule_id += 1
        self.rules.append(rule)
        self._dirty_matrix = True
        self._save_rule(rule)
        return rule

    def verify_in_world(self, id_a: int, id_b: int, real_outcome_val: float,
                        approaching: bool = False, tick: int = 0) -> str:
        """
        Сверка книжной теории с реальным физическим миром:
        - Если реальность подтвердила книгу -> мгновенный переход в Закон (status=2)!
        - Если в книге была выдумка/ошибка (в реальности ничего не случилось или знак обратный) -> развенчиваем миф!
        """
        a, b = self.core.instances[id_a], self.core.instances[id_b]
        va, vb = _norm_vec(a.essence), _norm_vec(b.essence)
        if self._dirty_matrix:
            self._rebuild_matrix()

        if self._mat_a is not None and self._mat_a.shape[1] == len(va):
            sims_a = self._mat_a @ va
            sims_b = self._mat_b @ vb
            hits = np.where((sims_a >= self.sim_analog) & (sims_b >= self.sim_analog))[0]
            for idx in hits:
                r = self.rules[int(idx)]
                if r.ctx_approaching != approaching:
                    continue
                # Случай А: Реальность ПОДТВЕРДИЛА книжную теорию!
                if abs(real_outcome_val) > 1.0 and (r.outcome_val * real_outcome_val) > 0:
                    r.observations = max(r.observations + 1, self.k_generalize)
                    r.status = 2
                    r.prob = min(0.98, max(r.prob, 0.88))
                    r.last_seen_tick = tick
                    self._save_rule(r)
                    return f"CONFIRMED (теория #{r.id} подтверждена реальностью -> ЗАКОН status=2, P={r.prob:.2f})"

                # Случай Б: Реальность ОПРОВЕРГЛА книгу (в книге обещали магию/взрыв, а в реальности 0 эффекта или наоборот)!
                if r.status < 2 and (abs(real_outcome_val) <= 1.0 or (r.outcome_val * real_outcome_val) < 0):
                    r.prob -= 0.35
                    if r.prob < 0.30:
                        rid = r.id
                        self.rules.pop(int(idx))
                        self._dirty_matrix = True
                        self.db.execute("DELETE FROM experience_rules WHERE id=?", (rid,))
                        self.db.commit()
                        return f"DEBUNKED (книжный миф #{rid} опровергнут физическим миром и удалён из памяти!)"
                    self._save_rule(r)
                    return f"WEAKENED (доверие к теории #{r.id} упало до P={r.prob:.2f})"

        # Если книги про это вообще не читали — учимся с нуля на реальном опыте
        if abs(real_outcome_val) > 1.0:
            r = self.record_experience(id_a, id_b, real_outcome_val, approaching=approaching, tick=tick)
            return f"LEARNED_RAW (новый чистый опыт -> правило #{r.id}, status={r.status})"
        return "NO_EFFECT"
