import sqlite3
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass(slots=True)
class DriveSignal:
    polarity: str
    drive: str
    strength: float
    target_id: Optional[int] = None
    target_pos: Optional[List[float]] = None
    cautious: bool = False
    reason: str = ""

@dataclass(slots=True)
class DriveGenome:
    space_id: int = 1
    integrity: float = 1.0     # вес осторожности / самосохранения
    curiosity: float = 1.0     # вес тяги к новому
    mastery: float = 1.0       # вес упорства в навыке
    social: float = 1.0        # вес стаи и взаимопомощи
    homeostasis: float = 1.0   # чувствительность к голоду/усталости
    pain: float = 1.0          # чувствительность к прошлой боли
    reps: int = 0
    mastery_level: float = 0.05

class LimbicEngine:
    def __init__(self, core, space, loop, predictor, social, foresight, db_path: str = ":memory:"):
        self.core, self.space, self.loop = core, space, loop
        self.predictor, self.social, self.foresight = predictor, social, foresight
        self.energy: float = 1.0
        self.loneliness: float = 0.2
        self.frustration: Dict[int, int] = {}
        self.pain_tags: Dict[int, int] = {}
        self.genomes: Dict[int, DriveGenome] = {}

        self.db = sqlite3.connect(db_path, timeout=30.0)
        self.db.execute('PRAGMA journal_mode=WAL;')
        self.db.execute('PRAGMA synchronous=NORMAL;')
        self._init_db()

    def _init_db(self):
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS drive_genomes (
                space_id INTEGER PRIMARY KEY,
                integrity REAL, curiosity REAL, mastery REAL,
                social REAL, homeostasis REAL, pain REAL,
                reps INTEGER, mastery_level REAL
            )
        """)
        self.db.commit()
        for row in self.db.execute("SELECT * FROM drive_genomes").fetchall():
            sp, itg, cur, mst, soc, hom, pn, rps, mlv = row
            self.genomes[int(sp)] = DriveGenome(
                space_id=int(sp), integrity=float(itg), curiosity=float(cur),
                mastery=float(mst), social=float(soc), homeostasis=float(hom),
                pain=float(pn), reps=int(rps), mastery_level=float(mlv)
            )

    def get_genome(self, space_id: int = 1) -> DriveGenome:
        g = self.genomes.get(space_id)
        if g is None:
            g = DriveGenome(space_id=space_id)
            self.genomes[space_id] = g
        return g

    def _save_genome(self, g: DriveGenome):
        self.db.execute(
            "INSERT OR REPLACE INTO drive_genomes VALUES (?,?,?,?,?,?,?,?,?)",
            (g.space_id, g.integrity, g.curiosity, g.mastery, g.social,
             g.homeostasis, g.pain, g.reps, g.mastery_level)
        )
        self.db.commit()

    def record_pain(self, bp_id: int, tick: int, ttl_ticks: int = 1000):
        self.pain_tags[bp_id] = tick + ttl_ticks

    def clear_pain_if_verified_safe(self, bp_id: int):
        self.pain_tags.pop(bp_id, None)

    def _get_soc_profile(self, iid: int):
        if hasattr(self.social, "ensure_profile"):
            return self.social.ensure_profile(iid)
        return self.social.profiles.get(iid)

    def _ally_support_bonus(self, self_id: int, soc_weight: float = 1.0) -> tuple:
        me = self.core.instances[self_id]
        allies, aggressors = list(), list()
        for iid, inst in self.core.instances.items():
            if iid == self_id or inst.space_id != me.space_id or inst.vis_state == 3 or not inst.is_agent:
                continue
            dist = float(np.linalg.norm(inst.coords - me.coords))
            prof = self._get_soc_profile(iid)
            val = prof.valence if prof is not None else 0.0
            if val < -0.25:
                aggressors.append((iid, dist, prof))
            elif dist < 8.0:
                allies.append((iid, dist, prof))

        if allies:
            self.loneliness = max(0.0, self.loneliness - 0.05 * len(allies))
            raw_c = sum(0.15 + 0.25 * max(0.0, (p.trust if p else 0.0)) for _, d, p in allies if d < 4.5)
            courage = min(0.50, raw_c * soc_weight)
        else:
            self.loneliness = min(1.0, self.loneliness + 0.015)
            courage = 0.0
        return allies, aggressors, courage
    def evaluate_drives(self, tick: int, self_id: int, forecast: Optional[dict] = None) -> dict:
        me = self.core.instances[self_id]
        gen = self.get_genome(me.space_id)
        wants: List[DriveSignal] = list()
        dont_wants: List[DriveSignal] = list()

        allies, aggressors, flock_courage = self._ally_support_bonus(self_id, gen.social)
        spd = float(np.linalg.norm(me.velocity))
        self.energy = float(np.clip(self.energy - 0.002 * spd + (0.004 if spd < 0.1 else 0.0), 0.02, 1.0))

        for iid, inst in self.core.instances.items():
            exp_tk = self.pain_tags.get(inst.blueprint_id)
            if exp_tk is not None:
                if tick > exp_tk:
                    del self.pain_tags[inst.blueprint_id]
                elif iid != self_id and inst.space_id == me.space_id:
                    p_str = float(np.clip(0.85 * gen.pain, 0.2, 0.99))
                    dont_wants.append(DriveSignal("DONT_WANT", "ACUTE_PAIN_MEMORY", round(p_str, 3), target_id=iid,
                                                  reason=f"Память острой боли bp={inst.blueprint_id}"))

        if self.energy < 0.10:
            dont_wants.append(DriveSignal("DONT_WANT", "CRITICAL_EXHAUSTION", 0.98, reason="Критическое истощение"))
            wants.append(DriveSignal("WANT", "SEEK_ENERGY_OR_SLEEP", 0.99, reason="Срочный отдых/еда"))
        elif self.energy < 0.30:
            h_pull = float(np.clip((1.0 - self.energy) * gen.homeostasis, 0.2, 0.98))
            wants.append(DriveSignal("WANT", "SEEK_ENERGY_OR_SLEEP", round(h_pull, 3), reason="Голод/усталость"))

        for aid, dist, _ in aggressors:
            fear_lvl = float(np.clip((0.85 * gen.integrity - flock_courage) * (3.5 / max(0.5, dist)), 0.15, 0.99))
            dont_wants.append(DriveSignal("DONT_WANT", "AVOID_THREAT_AGENT", round(fear_lvl, 3), target_id=aid,
                                          reason=f"Агрессор #{aid} в {dist:.1f}м"))

        nf = getattr(self, 'neural_field', None)
        if nf is not None:
            for hz in getattr(nf, 'last_resonances', ()):
                if hz.get('outcome') == 'HAZARD' and hz.get('strength', 0.0) >= 0.50:
                    s_hz = float(np.clip(hz['strength'] * 0.75 * gen.integrity, 0.35, 0.99))
                    for tid in (hz['a'], hz['b']):
                        dont_wants.append(DriveSignal('DONT_WANT', 'AVOID_RESONANCE_HAZARD', round(s_hz, 3),
                                                      target_id=tid, reason=f"Резонанс опасности {hz['label_a']}+{hz['label_b']}"))
        eval_mem = self.predictor.evaluate_focus()
        if not eval_mem["is_safe"]:
            hz = eval_mem["primary_hazard"]
            if hz["expected_val"] < -50.0 and hz["source_id"] in self.core.instances:
                self.record_pain(self.core.instances[hz["source_id"]].blueprint_id, tick)
            raw_fear = min(0.98, (abs(hz["expected_val"]) / 60.0) * gen.integrity)
            dont_wants.append(DriveSignal("DONT_WANT", "AVOID_PAST_PAIN", round(max(0.12, raw_fear - flock_courage * 0.5), 3),
                                          target_id=hz["source_id"], reason=f"Опасность от #{hz['source_id']}"))

        for iid, inst in self.core.instances.items():
            if iid != self_id and inst.space_id == me.space_id and inst.vis_state == 2:
                d_occ = float(np.linalg.norm(inst.coords - me.coords))
                if d_occ < 4.0:
                    ambush = float(np.clip(((0.48 + 0.25 * self.loneliness) * gen.integrity) - flock_courage, 0.08, 0.98))
                    dont_wants.append(DriveSignal("DONT_WANT", "SUSPECT_BLIND_ZONE", round(ambush, 3), target_id=iid,
                                                  reason=f"Слепая зона у #{iid} ({d_occ:.1f}м)"))

        if forecast and allies:
            ally_ids = {a[0] for a in allies}
            for ev in forecast.get("upcoming_events", list()):
                if ev["type"] == "FUTURE_IMPACT":
                    victim = ev["a"] if ev["a"] in ally_ids else (ev["b"] if ev["b"] in ally_ids else None)
                    if victim is not None:
                        other = ev["b"] if ev["a"] == victim else ev["a"]
                        s_pull = float(np.clip(0.88 * gen.social, 0.3, 0.99))
                        wants.append(DriveSignal("WANT", "HELP_ALLY", round(s_pull, 3), target_id=victim,
                                                 reason=f"Союзнику #{victim} грозит удар от #{other} через {ev['in_ms']}мс!"))

        for aid, _, prof in allies:
            a_inst = self.core.instances[aid]
            str_kg = prof.strength_kg if prof is not None else 45.0
            for oid, obj in self.core.instances.items():
                if not obj.is_agent and obj.space_id == me.space_id and obj.mass > str_kg * 0.85:
                    if float(np.linalg.norm(a_inst.coords - obj.coords)) < 1.3:
                        l_pull = float(np.clip(0.80 * gen.social, 0.3, 0.98))
                        wants.append(DriveSignal("WANT", "HELP_ALLY_LIFT", round(l_pull, 3), target_id=oid,
                                                 reason=f"Помочь союзнику #{aid} с грузом #{oid} ({obj.mass:.0f}кг)"))

        if allies:
            nearest_id, nearest_d, _ = min(allies, key=lambda x: x[1])
            if nearest_d > 3.2:
                f_pull = float(np.clip((0.45 + 0.45 * self.loneliness) * gen.social, 0.2, 0.98))
                wants.append(DriveSignal("WANT", "FLOCK_TOGETHER", round(f_pull, 3),
                                         target_id=nearest_id, reason=f"Подойти к своему #{nearest_id} ({nearest_d:.1f}м)"))
        elif self.loneliness > 0.45:
            wants.append(DriveSignal("WANT", "SEEK_COMPANIONS", round(float(np.clip(self.loneliness * gen.social, 0.2, 0.95)), 3),
                                     reason="Одиночество — поиск своих"))

        if self.energy >= 0.25:
            satiety = 0.12 if self.energy > 0.70 else 0.0
            cur_id = self.loop.curiosity_target()
            if cur_id is not None and cur_id != self_id and cur_id in self.core.instances:
                bp = self.core.blueprints.get(self.core.instances[cur_id].blueprint_id)
                novelty = 1.0 - min(1.0, (bp.evidence / 100.0) if bp else 0.0)
                pull = round(float(np.clip((0.35 + 0.50 * novelty + satiety) * gen.curiosity + 0.2 * flock_courage, 0.15, 0.98)), 3)
                obj_fear = max([dw.strength for dw in dont_wants if dw.target_id == cur_id] or list((0.0,)))
                caut = (obj_fear > 0.30 and abs(pull - obj_fear) < 0.28)
                if pull >= obj_fear - 0.15:
                    wants.append(DriveSignal("WANT", "EXPLORE_CAUTIOUSLY" if caut else "EXPLORE_NEW", pull,
                                             target_id=cur_id, cautious=caut, reason=f"Изучить #{cur_id}"))

        wants.sort(key=lambda x: x.strength, reverse=True)
        dont_wants.sort(key=lambda x: x.strength, reverse=True)
        tw = wants[0] if wants else None
        tdw = dont_wants[0] if dont_wants else None
        net = round((tw.strength if tw else 0.0) - (tdw.strength if tdw else 0.0), 3)
        mode = "direct" if net > 0.12 else ("cautious" if net >= -0.12 else "sandbox")
        dom = tdw if net < -0.10 else tw
        return {"dominant": dom, "net_drive": net, "exploration_mode": mode, "wants": wants, "dont_wants": dont_wants,
                "genome": gen,
                "state": {"energy": round(self.energy, 2), "loneliness": round(self.loneliness, 2),
                          "flock_courage": round(flock_courage, 2), "allies_nearby": len(allies)}}

    def reconcile_drive(self, space_id: int, chosen_drive: str,
                        info_gain: float = 0.0, social_gain: float = 0.0,
                        damage_taken: float = 0.0) -> dict:
        gen = self.get_genome(space_id)
        is_anomaly = (gen.mastery_level >= 0.92 and damage_taken >= 20.0)
        if is_anomaly:
            gen.mastery_level = 0.25
            gen.reps = 3

        if gen.mastery_level >= 0.92 and not is_anomaly:
            return {"status": "CRYSTALLIZED_ROUTINE", "mastery": gen.mastery_level, "saved": False}

        total_activity = info_gain + social_gain + damage_taken
        if total_activity < 1e-4:
            gen.curiosity = round(float(np.clip(gen.curiosity + 0.03, 0.35, 2.0)), 3)
            return {"status": "IDLE_BOREDOM_NUDGE", "mastery": gen.mastery_level, "saved": False}

        lr = 0.18 if is_anomaly else 0.08
        if damage_taken > 0.0:
            severity = min(2.0, damage_taken / 25.0)
            gen.integrity = round(float(np.clip(gen.integrity + lr * 1.4 * severity, 0.4, 2.2)), 3)
            gen.pain = round(float(np.clip(gen.pain + lr * severity, 0.5, 2.2)), 3)
            if "EXPLORE" in chosen_drive:
                gen.curiosity = round(float(np.clip(gen.curiosity - lr * 1.1 * severity, 0.35, 2.0)), 3)
        else:
            if info_gain > 0.0:
                gen.curiosity = round(float(np.clip(gen.curiosity + lr * min(1.5, info_gain), 0.35, 2.0)), 3)
                gen.integrity = round(float(np.clip(gen.integrity - lr * 0.35, 0.45, 2.2)), 3)
            if social_gain > 0.0:
                gen.social = round(float(np.clip(gen.social + lr * min(1.5, social_gain), 0.4, 2.2)), 3)

        gen.reps += 1
        calm_factor = 1.0 if damage_taken == 0.0 else 0.55
        gen.mastery_level = round((1.0 - float(np.exp(-gen.reps / 8.0))) * calm_factor, 3)
        self._save_genome(gen)
        return {
            "status": "ANOMALY_WAKEUP" if is_anomaly else "PLASTIC_UPDATE",
            "mastery": gen.mastery_level, "saved": True,
            "weights": {"integrity": gen.integrity, "curiosity": gen.curiosity, "social": gen.social},
        }

    def check_command_veto(self, self_id: int, target_id: Optional[int] = None,
                           target_pos: Optional[List[float]] = None, urgency: float = 0.5,
                           critical_override: bool = False) -> dict:
        if not critical_override and target_id in self.core.instances and self_id in self.core.instances:
            _t, _me = self.core.instances[target_id], self.core.instances[self_id]
            _bp = self.core.blueprints.get(_t.blueprint_id)
            _t_v = _t.props[6] if (hasattr(_t, 'props') and not np.isnan(_t.props[6])) else -9.0
            _b_v = _bp.props[6] if (_bp is not None and hasattr(_bp, 'props') and not np.isnan(_bp.props[6])) else -9.0
            _th = max(float(_t_v), float(_b_v)) if max(_t_v, _b_v) > -5.0 else np.nan
            if not np.isnan(_th) and float(_th) > 0.70 and float(np.linalg.norm(_t.coords - _me.coords)) < 2.5:
                return {
                    'veto': True, 'mode': 'THERMAL_VETO', 'net_drive': -1.0, 'fear_margin_mult': 2.0,
                    'status': 'VETO', 'decision': 'VETO', 'approved': False,
                    'reason': f'THERMAL_DANGER ({float(_th):.2f})',
                }
        nf = getattr(self, 'neural_field', None)
        if not critical_override and nf is not None and target_id is not None:
            for hz in getattr(nf, 'last_resonances', ()):
                if hz.get('outcome') == 'HAZARD' and target_id in (hz['a'], hz['b']) and hz.get('strength', 0.0) >= 0.55:
                    return {'veto': True, 'mode': 'RESONANCE_PAIR_VETO', 'net_drive': -1.0, 'fear_margin_mult': 2.0,
                            'status': 'VETO', 'decision': 'VETO', 'approved': False,
                            'reason': f"PAIR_HAZARD ({hz['label_a']} + {hz['label_b']}: {hz['strength']:.2f})"}
        if self.energy < 0.10 and not critical_override:
            return {"veto": True, "mode": "EXHAUSTED_REST_ONLY", "net_drive": -0.9, "fear_margin_mult": 1.0, "reason": "Истощение"}
        st = self.evaluate_drives(tick=int(self.core.tick_counter), self_id=self_id)
        fears = [dw for dw in st["dont_wants"] if target_id is not None and dw.target_id == target_id]
        if not fears:
            return {"veto": False, "mode": "direct", "net_drive": round(urgency, 3), "fear_margin_mult": 1.0, "reason": "Чисто"}
        worst = max(fears, key=lambda x: x.strength)
        eff_f = worst.strength * (0.5 if critical_override else 1.0)
        net = round(urgency - eff_f, 3)
        if net < -0.12:
            return {"veto": True, "mode": "reroute_affordance", "net_drive": net, "fear_margin_mult": 1.5,
                    "reason": f"ВЕТО НА ЛОБОВОЙ ВХОД ({worst.reason}) -> ищу обход через Affordance!"}
        if net <= 0.12 or critical_override:
            return {"veto": False, "mode": "cautious", "net_drive": net, "fear_margin_mult": 2.0,
                    "reason": f"ОСТОРОЖНО ({worst.reason}, override={critical_override}) -> fear_margin x2!"}
        return {"veto": False, "mode": "direct", "net_drive": net, "fear_margin_mult": 1.2, "reason": "Смело вперёд"}
