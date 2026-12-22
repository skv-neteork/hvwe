"""
neural_field.py — Экономное нейронно-физическое поле подкорки (~24 КБ ОЗУ, <0.3 мс на CPU).
Соединяет:
  1) Врождённую инженерию: 4 моды Ньютона (STATIC, GROUNDED, BALLISTIC, ATTACHED), 3D-капсулы, TTC и k-WTA (top-8).
  2) Перекрёст волн свойств в 3D: W[32, 32, 6] * пространственный затвор K(d, TTC) с обучаемым дальнодействием field_reach.
  3) Двустороннее обучение:
     - Сверху вниз: признаки классов от LLM и гипотезы правил в карантин SPRT.
     - Снизу вверх: двухступенчатый Хебб + забывание единичного шума во сне.
  4) Четырёхканальный привратник ночного сна с асимметричным карантином безопасности:
     - NEAR_MISS_HAZARD (опасные встречи без аварии), FAILED_ACTION (срывы/блокировки),
       REPEATED_ROUTINE (автокомпиляция в 9D-рефлекс Blueprint), PHYSICS_ANOMALY (устойчивые парадоксы).
     - Усиление защиты принимается сразу; ослабление защиты запирается в relaxation_quarantine до подтверждения дневным SPRT.
"""
from __future__ import annotations
import json
import time
from typing import Dict, List, Tuple
import numpy as np
from ..bayes_laws import HypothesisEvidence

F_SPEED     = 0
F_MASS      = 1
F_ELEV      = 2
F_ELASTIC   = 3
F_FRAGILE   = 4
F_THERMAL   = 5
F_ELECTRIC  = 6
F_LIQUID    = 7
F_VOLATILE  = 8
F_FLAMMABLE = 9
F_CONDUCTOR = 10
F_AGENT     = 11

FEAT_NAMES = {
    "speed": F_SPEED, "mass": F_MASS, "elev": F_ELEV, "elastic": F_ELASTIC, "restitution": F_ELASTIC,
    "fragile": F_FRAGILE, "fragility": F_FRAGILE, "thermal": F_THERMAL, "fire": F_THERMAL, "ignition": F_THERMAL,
    "electric": F_ELECTRIC, "liquid": F_LIQUID, "volatile": F_VOLATILE,
    "flammable": F_FLAMMABLE, "conductor": F_CONDUCTOR, "agent": F_AGENT,
}

OUT_HAZARD  = 0
OUT_IMPACT  = 1
OUT_ATTACH  = 2
OUT_SHATTER = 3
OUT_BOUNCE  = 4
OUT_CURIOUS = 5
OUT_NAMES = ("HAZARD", "IMPACT", "ATTACH", "SHATTER", "BOUNCE", "CURIOUS")


class NeuralField:
    MODES = ("STATIC", "GROUNDED", "BALLISTIC", "ATTACHED")

    def __init__(self, cap: int = 256, top_k: int = 8, n_feat: int = 32, n_out: int = 6):
        self.cap, self.top_k, self.n_feat, self.n_out = int(cap), int(top_k), int(n_feat), int(n_out)
        self.alive = np.zeros(self.cap, dtype=bool)
        self.iid = np.full(self.cap, -1, dtype=np.int32)
        self.parent_slot = np.full(self.cap, -1, dtype=np.int32)
        self.pos = np.zeros((self.cap, 3), dtype=np.float32)
        self.vel = np.zeros((self.cap, 3), dtype=np.float32)
        self.radius = np.full(self.cap, 0.30, dtype=np.float32)
        self.slot_reach = np.full(self.cap, -1.0, dtype=np.float32)
        self.mu = np.zeros((self.cap, 4), dtype=np.float32)
        self.act = np.zeros(self.cap, dtype=np.float32)
        self.top_bias = np.zeros(self.cap, dtype=np.float32)
        self.feat = np.zeros((self.cap, self.n_feat), dtype=np.float32)

        self.W = np.zeros((self.n_feat, self.n_feat, self.n_out), dtype=np.float32)
        self.W_innate_floor = np.zeros_like(self.W)
        self.W_episodic = np.zeros_like(self.W)
        self.W_episodic_hits = np.zeros((self.n_feat, self.n_feat, self.n_out), dtype=np.int16)
        self.W_quarantine = np.zeros_like(self.W)
        self.top_down_rules: Dict[Tuple[int, int, int], HypothesisEvidence] = {}

        self.blueprint_features: Dict[int, np.ndarray] = {}
        self.label_features: Dict[str, np.ndarray] = {}
        self.important_bps: set = set()

        # Обучаемое дальнодействие полей свойств + индивидуальные уточнения и карантин ослаблений
        self.field_reach = np.full(self.n_feat, 0.08, dtype=np.float32)
        self.field_reach_min = np.full(self.n_feat, 0.04, dtype=np.float32)
        self.field_reach[F_VOLATILE] = 0.85
        self.field_reach_min[F_VOLATILE] = 0.30
        self.field_reach[F_THERMAL] = 0.25
        self.field_reach_min[F_THERMAL] = 0.10
        self.field_reach[F_ELECTRIC] = 0.25
        self.field_reach_min[F_ELECTRIC] = 0.04

        self.label_reach_override: Dict[str, float] = {}
        self.relaxation_quarantine: Dict[tuple, dict] = {}
        self.sleep_candidates: Dict[tuple, dict] = {}
        self.action_journal: Dict[tuple, dict] = {}

        self.last_resonances: List[dict] = []
        self.cortical = None  # единый слой с CorticalPairMemory
        self.focus_iids: List[int] = []
        self.last_ms: float = 0.0
        self._init_innate_synapses()

    def _init_innate_synapses(self):
        def bind(fa: int, fb: int, out_ch: int, w: float):
            self.W[fa, fb, out_ch] = self.W[fb, fa, out_ch] = w
            self.W_innate_floor[fa, fb, out_ch] = self.W_innate_floor[fb, fa, out_ch] = w

        bind(F_FLAMMABLE, F_THERMAL, OUT_HAZARD, 1.35)
        bind(F_VOLATILE, F_THERMAL, OUT_HAZARD, 0.85)
        bind(F_CONDUCTOR, F_ELECTRIC, OUT_HAZARD, 1.30)
        bind(F_LIQUID, F_ELECTRIC, OUT_HAZARD, 0.95)
        bind(F_MASS, F_FRAGILE, OUT_SHATTER, 0.95)
        bind(F_SPEED, F_FRAGILE, OUT_SHATTER, 1.05)
        bind(F_SPEED, F_MASS, OUT_IMPACT, 0.90)
        bind(F_ELASTIC, F_SPEED, OUT_BOUNCE, 1.00)

    def set_concept_features(self, label_or_bp, features: Dict[str, float], important: bool = False) -> np.ndarray:
        vec = np.zeros(self.n_feat, dtype=np.float32)
        for k, val in features.items():
            if val is None:
                continue
            ks = str(k).lower().strip()
            idx = FEAT_NAMES.get(ks)
            if idx is None and ks.startswith("col_"):
                idx = int(ks.split("_")[1])
            if idx is not None and 0 <= idx < self.n_feat:
                v = max(0.0, float(val)) if ks == "thermal" else float(val)
                vec[idx] = float(np.clip(v, 0.0, 1.0))
        if isinstance(label_or_bp, int):
            self.blueprint_features[label_or_bp] = np.maximum(
                self.blueprint_features.get(label_or_bp, np.zeros(self.n_feat, dtype=np.float32)), vec
            )
            if important:
                self.important_bps.add(int(label_or_bp))
        else:
            key = str(label_or_bp).lower().strip()
            if key:
                self.label_features[key] = np.maximum(
                    self.label_features.get(key, np.zeros(self.n_feat, dtype=np.float32)), vec
                )
        return vec

    def teach_rule_top_down(self, feat_a: str | int, feat_b: str | int, outcome: int = OUT_HAZARD, weight: float = 1.1) -> Tuple[int, int, int]:
        ia = FEAT_NAMES[feat_a] if isinstance(feat_a, str) else int(feat_a)
        ib = FEAT_NAMES[feat_b] if isinstance(feat_b, str) else int(feat_b)
        key = (min(ia, ib), max(ia, ib), int(outcome))
        if key not in self.top_down_rules:
            self.top_down_rules[key] = HypothesisEvidence()
        w = float(np.clip(weight, 0.1, 2.0))
        self.W_quarantine[ia, ib, outcome] = self.W_quarantine[ib, ia, outcome] = w
        return key

    def verify_top_down_rule(self, key: Tuple[int, int, int], happened: bool, sensor_conf: float = 1.0) -> str:
        ev = self.top_down_rules.get(key)
        if ev is None:
            return "UNKNOWN"
        ia, ib, out_ch = key
        verdict = ev.observe_support(sensor_conf) if happened else ev.observe_opportunity_miss(sensor_conf)
        if verdict == "CONFIRMED":
            w = self.W_quarantine[ia, ib, out_ch]
            self.W[ia, ib, out_ch] = max(self.W[ia, ib, out_ch], w)
            self.W[ib, ia, out_ch] = max(self.W[ib, ia, out_ch], w)
            self.W_quarantine[ia, ib, out_ch] = self.W_quarantine[ib, ia, out_ch] = 0.0
        elif verdict == "DEBUNKED":
            self.W_quarantine[ia, ib, out_ch] = self.W_quarantine[ib, ia, out_ch] = 0.0
        return verdict

    def learn_hebbian_bottom_up(self, iid_a: int, iid_b: int, outcome: int, strength: float = 0.45, k_consolidate: int = 2):
        slot_map = {int(self.iid[i]): int(i) for i in np.where(self.alive)[0]}
        sa, sb = slot_map.get(int(iid_a)), slot_map.get(int(iid_b))
        if sa is None or sb is None:
            return
        fa, fb = self.feat[sa].copy(), self.feat[sb].copy()
        if outcome == OUT_HAZARD:
            fa[[F_SPEED, F_MASS]] *= 0.15
            fb[[F_SPEED, F_MASS]] *= 0.15
        outer = 0.5 * (np.outer(fa, fb) + np.outer(fb, fa))
        np.fill_diagonal(outer, 0.0)
        active_mask = outer > 0.20
        self.W_episodic_hits[:, :, outcome][active_mask] += 1
        peak_outer = float(np.max(outer)) + 1e-6
        delta = float(strength) * (outer / peak_outer) * min(1.35, peak_outer * 1.4)

        if strength >= 0.85:
            self.W[:, :, outcome] = np.clip(self.W[:, :, outcome] + delta, 0.0, 2.0)
        else:
            self.W_episodic[:, :, outcome] = np.clip(self.W_episodic[:, :, outcome] + delta, -1.0, 1.5)
            promote = self.W_episodic_hits[:, :, outcome] >= int(k_consolidate)
            if np.any(promote):
                self.W[:, :, outcome][promote] = np.clip(
                    np.maximum(self.W[:, :, outcome][promote], self.W_episodic[:, :, outcome][promote]), 0.0, 2.0
                )
                self.W_episodic[:, :, outcome][promote] = 0.0

    def adapt_field_radius_from_experience(self, iid_a: int, iid_b: int, incident_happened: bool, lr_calm: float = 0.12):
        slot_map = {int(self.iid[i]): int(i) for i in np.where(self.alive)[0]}
        sa, sb = slot_map.get(int(iid_a)), slot_map.get(int(iid_b))
        if sa is None or sb is None:
            return
        diff = self.pos[sa] - self.pos[sb]
        d_eff = float(np.hypot(np.hypot(diff[0], diff[2]), max(0.0, abs(diff[1]) - 0.85)))
        gap = max(0.02, d_eff - float(self.radius[sa] + self.radius[sb]))
        active_f = np.maximum(self.feat[sa], self.feat[sb])
        mask = active_f > 0.35
        if not np.any(mask):
            return
        if incident_happened:
            needed = (gap * 0.65) / np.maximum(active_f[mask], 0.35)
            self.field_reach[mask] = np.clip(np.maximum(self.field_reach[mask], needed * 1.25), self.field_reach_min[mask], 3.5)
        else:
            too_wide = mask & ((self.field_reach * active_f) > gap * 0.42)
            if np.any(too_wide):
                target = (gap * 0.38) / np.maximum(active_f[too_wide], 0.35)
                shrunk = (1.0 - float(lr_calm)) * self.field_reach[too_wide] + float(lr_calm) * target
                self.field_reach[too_wide] = np.maximum(self.field_reach_min[too_wide], shrunk)

    # ---------------- ЧЕТЫРЁХКАНАЛЬНЫЙ ПРИВРАТНИК СНА И КАРАНТИН ОСЛАБЛЕНИЙ ----------------
    def record_near_miss(self, label_a: str, label_b: str, dist_m: float, hazard_strength: float):
        a, b = sorted([label_a.strip().lower(), label_b.strip().lower()])
        if not a or not b:
            return
        key = ("NEAR_MISS", a, b)
        d, s = round(float(dist_m), 2), round(float(hazard_strength), 2)
        rec = self.sleep_candidates.get(key)
        if rec is None:
            self.sleep_candidates[key] = {
                "category": "NEAR_MISS_HAZARD", "obj_a": a, "obj_b": b,
                "min_dist_m": d, "max_strength": s, "observations": 1,
            }
        else:
            rec["observations"] += 1
            rec["min_dist_m"] = min(rec["min_dist_m"], d)
            rec["max_strength"] = max(rec["max_strength"], s)

    def record_action_outcome(self, target_label: str, action_name: str, succeeded: bool,
                              fail_reason: str = "", bp_id: int = 0, feat_9d: tuple = ()):
        lbl = target_label.strip().lower() or f"bp_{bp_id}"
        act = action_name.strip().upper()
        if not act:
            return
        q_state = tuple(round(float(x), 1) for x in feat_9d[:8]) if feat_9d else ()
        key = (lbl, act, int(bp_id), q_state)
        rec = self.action_journal.get(key)
        if rec is None:
            rec = {
                "obj": lbl, "action": act, "bp_id": int(bp_id), "feat_8d": list(q_state),
                "successes": 0, "failures": 0, "last_reason": "",
            }
            self.action_journal[key] = rec
        if succeeded:
            rec["successes"] += 1
        else:
            rec["failures"] += 1
            if fail_reason:
                rec["last_reason"] = str(fail_reason)

    def record_anomaly_for_sleep(self, label_a: str, label_b: str, dist_m: float,
                                 expected_hazard: bool, actual_incident: bool, resolved_locally: bool = False):
        if expected_hazard == actual_incident or resolved_locally:
            return
        a, b = sorted([label_a.strip().lower(), label_b.strip().lower()])
        key = ("ANOMALY", a, b, bool(expected_hazard), bool(actual_incident))
        d = round(float(dist_m), 2)
        rec = self.sleep_candidates.get(key)
        if rec is None:
            self.sleep_candidates[key] = {
                "category": "PHYSICS_ANOMALY", "obj_a": a, "obj_b": b,
                "min_dist_m": d, "max_dist_m": d,
                "expected_hazard": bool(expected_hazard), "actual_incident": bool(actual_incident),
                "observations": 1,
            }
        else:
            rec["observations"] += 1
            rec["min_dist_m"] = min(rec["min_dist_m"], d)
            rec["max_dist_m"] = max(rec["max_dist_m"], d)

    def verify_relaxation_in_daytime(self, obj_name: str, safe_observed: bool, sensor_conf: float = 1.0) -> List[tuple]:
        name = obj_name.strip().lower()
        verdicts = []
        for key in [k for k in list(self.relaxation_quarantine.keys()) if k[0] == name]:
            q = self.relaxation_quarantine[key]
            if not safe_observed:
                del self.relaxation_quarantine[key]
                verdicts.append((key, "DEBUNKED"))
                continue
            v = q["ev"].observe_support(sensor_conf)
            if v == "CONFIRMED":
                if q["kind"] == "reach":
                    self.label_reach_override[name] = float(q["target_val"])
                elif q["kind"] == "prop":
                    vec = self.label_features.setdefault(name, np.zeros(self.n_feat, dtype=np.float32))
                    vec[q["feat_idx"]] = float(q["target_val"])
                del self.relaxation_quarantine[key]
            verdicts.append((key, v))
        return verdicts

    def _apply_asymmetric_sleep_update(self, name: str, new_reach, new_props: dict) -> dict:
        applied_now, quarantined = [], []
        cur_vec = self.label_features.setdefault(name, np.zeros(self.n_feat, dtype=np.float32))
        cur_def_reach = float(np.max(cur_vec * self.field_reach)) if np.any(cur_vec > 0) else 0.15
        cur_reach = float(self.label_reach_override.get(name, cur_def_reach))

        if new_reach is not None:
            r_val = float(np.clip(float(new_reach), 0.04, 3.0))
            if r_val >= cur_reach - 1e-3:
                self.label_reach_override[name] = r_val
                applied_now.append(f"reach_expanded:{r_val:.2f}m")
            else:
                self.relaxation_quarantine[(name, "reach", -1)] = {
                    "kind": "reach", "target_val": r_val, "feat_idx": -1, "ev": HypothesisEvidence(),
                }
                quarantined.append(f"reach_shrink_quarantined:{cur_reach:.2f}->{r_val:.2f}m")

        danger_feats = {F_THERMAL, F_ELECTRIC, F_VOLATILE, F_FLAMMABLE, F_FRAGILE}
        for pk, pv in (new_props or {}).items():
            idx = FEAT_NAMES.get(str(pk).lower().strip())
            if idx is None or pv is None:
                continue
            v_new = float(np.clip(float(pv), 0.0, 1.0))
            v_old = float(cur_vec[idx])
            if idx in danger_feats and v_new < v_old - 0.10:
                self.relaxation_quarantine[(name, "prop", idx)] = {
                    "kind": "prop", "target_val": v_new, "feat_idx": idx, "ev": HypothesisEvidence(),
                }
                quarantined.append(f"{pk}_drop_quarantined:{v_old:.2f}->{v_new:.2f}")
            else:
                cur_vec[idx] = v_new
                applied_now.append(f"{pk}:{v_new:.2f}")

        return {"applied_immediately": applied_now, "quarantined_for_sprt": quarantined}

    def select_worthy_for_sleep(self, core=None, min_calm_repeats: int = 3, habit_repeats: int = 8, max_llm_items: int = 8) -> dict:
        compiled_habits, scored_for_llm = [], []
        dropped = 0

        for rec in self.action_journal.values():
            tot = rec["successes"] + rec["failures"]
            if rec["failures"] > 0 and (rec["failures"] >= 2 or rec["successes"] / max(1, tot) < 0.85):
                prio = 850 + 25 * rec["failures"]
                scored_for_llm.append((prio, {"category": "FAILED_ACTION", **rec}))
            elif rec["successes"] >= int(habit_repeats) and rec["failures"] == 0:
                bp_id = rec["bp_id"]
                if core is not None and bp_id in core.blueprints:
                    bp = core.blueprints[bp_id]
                    next_sc = max(bp.state_anchors.keys(), default=1) + (1 if bp.state_anchors else 0)
                    fmap = {ax: val for ax, val in enumerate(rec["feat_8d"]) if not np.isnan(val) and abs(val) > 1e-4}
                    if not fmap:
                        fmap = {8: 0.0}
                    core.register_state_habit(
                        bp_id=bp_id, state_code=next_sc, target_features=fmap,
                        action=rec["action"], radius=0.35, urgent=False, from_book=False,
                    )
                    compiled_habits.append({"obj": rec["obj"], "bp_id": bp_id, "state_code": next_sc, "action": rec["action"], "reps": rec["successes"]})
                else:
                    compiled_habits.append({"obj": rec["obj"], "action": rec["action"], "reps": rec["successes"]})
            else:
                dropped += 1

        for rec in self.sleep_candidates.values():
            cat = rec.get("category")
            if cat == "NEAR_MISS_HAZARD":
                prio = 600 + int(rec["max_strength"] * 50) + rec["observations"]
                scored_for_llm.append((prio, rec))
            elif cat == "PHYSICS_ANOMALY":
                if rec["actual_incident"] or rec["observations"] >= int(min_calm_repeats):
                    prio = (1000 if rec["actual_incident"] else 400) + rec["observations"]
                    scored_for_llm.append((prio, rec))
                else:
                    dropped += 1

        scored_for_llm.sort(key=lambda x: -x[0])
        selected = [item for _, item in scored_for_llm[: int(max_llm_items)]]
        dropped += max(0, len(scored_for_llm) - len(selected))
        return {"for_llm": selected, "compiled_habits": compiled_habits, "dropped_noise": dropped}

    def consolidate_with_cloud_llm(self, ask_fn=None, core=None, min_calm_repeats: int = 3, habit_repeats: int = 8, max_items: int = 8) -> dict:
        total_raw = len(self.sleep_candidates) + len(self.action_journal)
        packet = self.select_worthy_for_sleep(core=core, min_calm_repeats=min_calm_repeats, habit_repeats=habit_repeats, max_llm_items=max_items)
        self.sleep_candidates.clear()
        self.action_journal.clear()

        selected, habits = packet["for_llm"], packet["compiled_habits"]
        if not selected or ask_fn is None:
            return {
                "raw_day_records": total_raw, "sent_to_llm": 0,
                "compiled_l1_habits": habits, "dropped_routine_and_noise": packet["dropped_noise"],
                "immediate_updates": {}, "quarantined_relaxations": {}, "safety_policies": [],
            }

        sys_prompt = (
            "You are the Night Sleep Consolidation Cortex of an embodied robot. "
            "Analyze daytime events (NEAR_MISS_HAZARD, FAILED_ACTION, PHYSICS_ANOMALY). "
            "Propose refined object properties (0..1), aura reach_m (0.05..2.0), and short tactical safety_policies. "
            "Return strictly JSON: "
            '{"updates":[{"obj":"name","reach_m":0.2,"props":{"thermal":0..1,"flammable":0..1,"volatile":0..1}}],'
            '"safety_policies":["short rule"]}'
        )
        raw = ask_fn(sys_prompt, json.dumps({"day_summary": selected}, ensure_ascii=False))
        from hvwe_adapters.cortex_knowledge import extract_json_block
        parsed = extract_json_block(raw) or {}

        immediate_map, quarantine_map = {}, {}
        for u in (parsed.get("updates") or []):
            name = str(u.get("obj", "")).strip().lower()
            if not name:
                continue
            res_u = self._apply_asymmetric_sleep_update(name, u.get("reach_m"), u.get("props") if isinstance(u.get("props"), dict) else {})
            if res_u["applied_immediately"]:
                immediate_map[name] = res_u["applied_immediately"]
            if res_u["quarantined_for_sprt"]:
                quarantine_map[name] = res_u["quarantined_for_sprt"]

        return {
            "raw_day_records": total_raw,
            "sent_to_llm": len(selected),
            "sent_categories": [x["category"] for x in selected],
            "compiled_l1_habits": habits,
            "dropped_routine_and_noise": packet["dropped_noise"],
            "immediate_updates": immediate_map,
            "quarantined_relaxations": quarantine_map,
            "safety_policies": parsed.get("safety_policies", []),
        }

    def prune_synaptic_noise(self, episodic_decay: float = 0.25, min_keep: float = 0.12) -> int:
        before = int(np.count_nonzero(self.W_episodic > min_keep))
        self.W_episodic *= float(episodic_decay)
        drop = self.W_episodic < float(min_keep)
        self.W_episodic[drop] = 0.0
        self.W_episodic_hits[drop] = 0
        self.W = np.maximum(self.W, self.W_innate_floor)
        after = int(np.count_nonzero(self.W_episodic > min_keep))
        return max(0, before - after)

    def evict_cold_features(self, hot_bp_ids: set):
        for bid in [b for b in self.blueprint_features if b not in hot_bp_ids and b not in self.important_bps]:
            del self.blueprint_features[bid]

    def step_from_core(self, core, labels: Dict[int, str], self_id: int, dt: float = 0.05) -> dict:
        t0 = time.perf_counter()
        cur_slots = {int(self.iid[i]): int(i) for i in np.where(self.alive)[0]}
        seen_slots = np.zeros(self.cap, dtype=bool)
        born_slots = np.zeros(self.cap, dtype=bool)
        obs_pos = np.zeros((self.cap, 3), dtype=np.float32)

        for iid, inst in core.instances.items():
            if iid == self_id or getattr(inst, "is_lod_part", False) or getattr(inst, "vis_state", 1) == 3:
                continue
            if iid in cur_slots:
                s = cur_slots[iid]
            else:
                free = np.where(~self.alive)[0]
                if not len(free):
                    continue
                s = int(free[0])
                self.alive[s], self.iid[s], born_slots[s] = True, int(iid), True
                self.pos[s], self.vel[s] = inst.coords, inst.velocity
                self.mu[s] = [0.25, 0.55, 0.10, 0.10]
                self.parent_slot[s] = -1

            seen_slots[s] = True
            obs_pos[s] = inst.coords
            self.radius[s] = float(max(0.12, np.hypot(inst.half_extents[0], inst.half_extents[2])))

            fvec = np.zeros(self.n_feat, dtype=np.float32)
            bp = core.blueprints.get(inst.blueprint_id)
            cur_bp = bp
            while cur_bp is not None:
                if cur_bp.id in self.blueprint_features:
                    fvec = np.maximum(fvec, self.blueprint_features[cur_bp.id])
                cur_bp = core.blueprints.get(cur_bp.parent_bp_id) if getattr(cur_bp, "parent_bp_id", None) else None

            lbl = labels.get(iid, "").lower().strip()
            if lbl in self.label_features:
                fvec = np.maximum(fvec, self.label_features[lbl])

            for src_p in (getattr(bp, "props", None), getattr(inst, "props", None)):
                if src_p is not None and len(src_p) >= 7:
                    if not np.isnan(src_p[4]):
                        fvec[F_FRAGILE] = max(fvec[F_FRAGILE], float(np.clip(src_p[4], 0.0, 1.0)))
                    if not np.isnan(src_p[6]) and src_p[6] > 0:
                        fvec[F_THERMAL] = max(fvec[F_THERMAL], float(np.clip(src_p[6], 0.0, 1.0)))

            spd = float(np.linalg.norm(inst.velocity))
            fvec[F_SPEED] = float(np.clip(spd / 5.0, 0.0, 1.0))
            fvec[F_MASS] = float(np.clip(np.log1p(max(0.0, inst.mass)) / 4.5, 0.0, 1.0))
            fvec[F_ELEV] = float(np.clip(max(0.0, inst.coords[1] - inst.half_extents[1]) / 1.5, 0.0, 1.0))
            if inst.is_agent:
                fvec[F_AGENT] = 1.0
            self.feat[s] = fvec
            self.slot_reach[s] = float(self.label_reach_override.get(lbl, -1.0))

        dead = self.alive & (~seen_slots)
        if dead.any():
            self.alive[dead] = False
            self.act[dead] = 0.0
            self.iid[dead] = -1

        idx = np.where(self.alive)[0]
        if not len(idx):
            self.last_resonances, self.focus_iids = [], []
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            return {"focus_iids": [], "resonances": [], "hazards": [], "attached": [], "ms": round(self.last_ms, 3)}

        dt_s = max(float(dt), 1e-3)
        p_stat = self.pos[idx]
        p_gnd = self.pos[idx] + self.vel[idx] * dt_s
        p_gnd[:, 1] = obs_pos[idx, 1]
        p_bal = self.pos[idx] + self.vel[idx] * dt_s
        p_bal[:, 1] = np.maximum(0.0, p_bal[:, 1] - 0.5 * 9.81 * dt_s * dt_s)
        p_att = p_gnd.copy()
        valid_p = (self.parent_slot[idx] >= 0) & self.alive[np.maximum(0, self.parent_slot[idx])]
        if valid_p.any():
            p_att[valid_p] = self.pos[self.parent_slot[idx][valid_p]]

        preds = np.stack([p_stat, p_gnd, p_bal, p_att], axis=1)
        pred = (preds * self.mu[idx, :, None]).sum(axis=1)
        err = np.linalg.norm(obs_pos[idx] - pred, axis=1)
        d_modes = np.linalg.norm(obs_pos[idx, None, :] - preds, axis=2)
        lik = np.exp(-2.5 * d_modes) + 1e-3
        self.mu[idx] = 0.82 * self.mu[idx] + 0.18 * (lik / lik.sum(axis=1, keepdims=True))
        new_v = np.where(born_slots[idx, None], self.vel[idx], (obs_pos[idx] - self.pos[idx]) / dt_s)
        self.vel[idx] = 0.5 * self.vel[idx] + 0.5 * new_v
        self.pos[idx] = obs_pos[idx]

        me = core.instances.get(self_id)
        me_p = me.coords if me is not None else np.zeros(3, dtype=np.float32)
        rel_me = self.pos[idx] - me_p[None, :]
        dist_me = np.linalg.norm(rel_me, axis=1) + 1e-4
        closing_me = -np.sum(rel_me * self.vel[idx], axis=1) / dist_me
        ttc_drive = np.where(closing_me > 0.2, np.clip(1.5 / (dist_me / np.maximum(closing_me, 0.2) + 0.1), 0.0, 3.0), 0.0)

        chem_salience = 0.6 * np.max(self.feat[idx, 5:11], axis=1)
        prox_boost = chem_salience / (1.0 + 0.25 * dist_me)
        drive = err + 0.25 * np.linalg.norm(self.vel[idx], axis=1) + ttc_drive + prox_boost + self.top_bias[idx]

        if len(drive) > self.top_k:
            thresh = np.partition(drive, -self.top_k)[-self.top_k]
            act_raw = np.maximum(0.0, drive - thresh * 0.99)
        else:
            act_raw = drive
        self.act[idx] = 0.55 * self.act[idx] + 0.45 * act_raw
        foc = idx[np.argsort(-self.act[idx])[: self.top_k]]
        self.focus_iids = [int(self.iid[s]) for s in foc]

        resonances, hazards, attached_pairs = [], [], []
        if len(foc) >= 2:
            pf, vf, ff = self.pos[foc], self.vel[foc], self.feat[foc]
            diff = pf[:, None, :] - pf[None, :, :]
            d_horiz = np.hypot(diff[..., 0], diff[..., 2])
            d_eff = np.hypot(d_horiz, np.maximum(0.0, np.abs(diff[..., 1]) - 0.85))

            def_reach = np.max(ff * self.field_reach[None, :], axis=1)
            ovr_reach = self.slot_reach[foc]
            r_field = self.radius[foc] + np.where(ovr_reach >= 0.0, ovr_reach, def_reach)
            r_pair = r_field[:, None] + r_field[None, :]

            dv_vec = vf[:, None, :] - vf[None, :, :]
            closing_ab = -np.sum(diff * dv_vec, axis=-1) / np.maximum(d_eff, 1e-3)
            ttc_ab = np.where(closing_ab > 0.25, d_eff / np.maximum(closing_ab, 0.25), 99.0)

            k_prox = np.exp(-((np.maximum(0.0, d_eff - 0.35 * r_pair)) ** 2) / np.maximum(0.18, (0.65 * r_pair) ** 2))
            k_prox_cut = np.where(d_eff > 1.65 * r_pair, 0.0, k_prox)
            k_ttc = np.where(ttc_ab < 1.5, np.clip(1.0 - ttc_ab / 1.5, 0.0, 1.0), 0.0)
            K_gate = np.clip(np.maximum(k_prox_cut, k_ttc), 0.0, 1.0)
            np.fill_diagonal(K_gate, 0.0)

            W_eff = np.maximum(self.W_innate_floor, self.W + self.W_episodic) + 0.85 * self.W_quarantine
            wave_scores = np.einsum("ai,ijo,bj->abo", ff, W_eff, ff) * K_gate[:, :, None]

            M = len(foc)
            for a in range(M):
                for b in range(a + 1, M):
                    if K_gate[a, b] < 0.12:
                        continue
                    sa, sb = int(foc[a]), int(foc[b])
                    ia, ib = int(self.iid[sa]), int(self.iid[sb])
                    scores = wave_scores[a, b]
                    best_ch = int(np.argmax(scores))
                    peak = float(scores[best_ch])

                    dv_mag = float(np.linalg.norm(vf[a] - vf[b]))
                    if d_eff[a, b] < 1.25 * (self.radius[sa] + self.radius[sb]) and dv_mag < 1.2:
                        if ff[a, F_AGENT] > 0.5 and ff[b, F_AGENT] < 0.5 and self.radius[sb] < 0.6 * self.radius[sa]:
                            self.parent_slot[sb] = sa
                            attached_pairs.append((ib, ia))
                        elif ff[b, F_AGENT] > 0.5 and ff[a, F_AGENT] < 0.5 and self.radius[sa] < 0.6 * self.radius[sb]:
                            self.parent_slot[sa] = sb
                            attached_pairs.append((ia, ib))

                    if peak >= 0.45:
                        ev_item = {
                            "a": ia, "b": ib,
                            "label_a": labels.get(ia, f"#{ia}"),
                            "label_b": labels.get(ib, f"#{ib}"),
                            "outcome": OUT_NAMES[best_ch],
                            "strength": round(peak, 3),
                            "dist_m": round(float(d_eff[a, b]), 2),
                            "gate": round(float(K_gate[a, b]), 3),
                        }
                        resonances.append(ev_item)
                        if float(scores[OUT_HAZARD]) >= 0.50:
                            hazards.append({**ev_item, "outcome": "HAZARD", "strength": round(float(scores[OUT_HAZARD]), 3)})
                            self.record_near_miss(ev_item["label_a"], ev_item["label_b"], ev_item["dist_m"], float(scores[OUT_HAZARD]))

        self.last_resonances = resonances
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "focus_iids": self.focus_iids,
            "resonances": resonances,
            "hazards": hazards,
            "attached": attached_pairs,
            "ms": round(self.last_ms, 3),
        }

    def attach_cortical(self, cortical_memory) -> None:
        """Объединяет NeuralField и CorticalPairMemory в единый слой памяти взаимодействий."""
        self.cortical = cortical_memory

    def sleep_consolidate_unified(self, context: str = "default", decay: float = 0.85, top_k: int = 256) -> dict:
        """Единая консолидация сна: чистка синаптического шума поля + гомеостаз CorticalPairMemory."""
        pruned = self.prune_synaptic_noise()
        replayed = self.cortical.sleep_homeostasis(context=context, decay=decay, top_k=top_k) if self.cortical is not None else 0
        return {"pruned_field": pruned, "cortical_replayed": replayed}
