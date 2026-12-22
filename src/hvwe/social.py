import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(slots=True)
class SocialProfile:
    valence: float = 0.0
    arousal: float = 0.1
    trust: float = 0.2
    strength_kg: float = 25.0
    max_speed: float = 2.8
    reach_y: float = 0.70
    mobility_factor: float = 1.0
    kind_tag: str = "существо"
    goal_dir: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    role: str = "нейтральный"

    @property
    def threat_damage(self) -> float:
        if self.valence > -0.35:
            return 0.0
        raw = (self.strength_kg * 1.1 + self.max_speed * 3.0) * abs(self.valence)
        return float(np.clip(raw, 2.0, 90.0))


class SocialEngine:
    """
    Универсальный детектор взаимодействий и коллективной динамики (без доменных костылей):
    - MOVING_TOGETHER, CONTACT_CLASH, CARRYING, OBJECT_TRANSFER,
      TRAJECTORY_ATTRACTOR, COLLECTIVE_SHIFT.
    """
    def __init__(self, core):
        self.core = core
        self.profiles: Dict[int, SocialProfile] = {}
        self.social_log: List[dict] = []
        self.episode_relations: Dict[tuple, int] = {}
        self.current_holder: Dict[int, Tuple[int, int]] = {}
        self.transfer_events: List[dict] = []
        self.transfer_graph: Dict[Tuple[int, int], int] = {}
        self.clash_events: List[dict] = []
        self._clash_cooldown: Dict[Tuple[int, int], int] = {}

        self.attractor_zones: List[dict] = []
        self._prev_passive_vy: Dict[int, float] = {}
        self._prev_agent_dir: Dict[int, np.ndarray] = {}
        self._recent_reversals: Dict[int, int] = {}
        self.collective_shifts: List[dict] = []
        self._last_shift_tick: int = -999

    @property
    def possession_events(self) -> List[dict]:
        return self.transfer_events

    @property
    def pass_graph(self) -> Dict[Tuple[int, int], int]:
        return self.transfer_graph

    def profile(self, iid: int) -> SocialProfile:
        prof = self.profiles.get(iid)
        if prof is None:
            prof = self._infer_from_body(iid)
            self.profiles[iid] = prof
        return prof

    def _infer_from_body(self, iid: int) -> SocialProfile:
        inst = self.core.instances.get(iid)
        if inst is None:
            return SocialProfile()
        h = float(inst.half_extents[1] * 2.0)
        m = float(inst.mass)
        strength = float(np.clip(m * 0.38, 1.0, 65.0))
        reach = float(np.clip(h * 1.15, 0.20, 2.30))
        speed = 3.8 if (h < 0.9 and m > 12.0) else 2.6
        return SocialProfile(strength_kg=strength, max_speed=speed, reach_y=reach)

    def set_bio_traits(self, iid: int, kind_tag: str, mobility: float = 1.0,
                       strength_scale: float = 1.0, speed_override: Optional[float] = None):
        inst = self.core.instances.get(iid)
        if inst is not None:
            inst.is_agent = True
        p = self.profile(iid)
        p.kind_tag = kind_tag
        p.mobility_factor = float(np.clip(mobility, 0.1, 2.0))
        p.strength_kg = round(p.strength_kg * strength_scale * p.mobility_factor, 1)
        p.max_speed = round(speed_override if speed_override is not None else p.max_speed * p.mobility_factor, 2)

    def ingest_signal(self, tick: int, iid: int, arousal_boost: float, valence_hint: float, tag: str = ""):
        inst = self.core.instances.get(iid)
        if inst is None:
            return
        inst.is_agent = True
        p = self.profile(iid)
        p.arousal = float(np.clip(max(p.arousal, arousal_boost), 0.0, 1.0))
        p.valence = float(np.clip(0.65 * p.valence + 0.35 * valence_hint, -1.0, 1.0))
        self._update_role(p)
        self.social_log.append({"tick": tick, "agent_id": iid, "tag": tag, "dmg": round(p.threat_damage, 1)})
        if len(self.social_log) > 500:
            self.social_log = self.social_log[-500:]

    def _update_role(self, p: SocialProfile):
        if p.valence <= -0.35:
            p.role = "опасный агрессор" if p.threat_damage >= 18.0 else "слабый противник"
        elif p.valence >= 0.35:
            p.role = "сильный союзник" if p.strength_kg >= 18.0 else "союзник"
        else:
            p.role = "нейтральный"

    def best_helper_for_load(self, actor_id: int, actor_lift_kg: float, required_kg: float) -> Tuple[Optional[int], List[Tuple[int, str]]]:
        skipped = []
        best_id, best_str = None, -1.0
        for iid, inst in self.core.instances.items():
            if iid == actor_id or not inst.is_agent:
                continue
            p = self.profile(iid)
            if p.valence < 0.35:
                continue
            if actor_lift_kg + p.strength_kg < required_kg:
                skipped.append((iid, f"союзник ({p.kind_tag}), но силы мало ({p.strength_kg:.0f} кг)"))
                continue
            if p.strength_kg > best_str:
                best_str, best_id = p.strength_kg, iid
        return best_id, skipped

    @staticmethod
    def _rgb_distance(inst_a, inst_b) -> Optional[float]:
        pa, pb = getattr(inst_a, "props", None), getattr(inst_b, "props", None)
        if pa is None or pb is None or len(pa) < 3 or len(pb) < 3:
            return None
        if np.any(np.isnan(pa[:3])) or np.any(np.isnan(pb[:3])):
            return None
        return round(float(np.linalg.norm(pa[:3] - pb[:3])), 3)

    def _record_attractor_visit(self, coords: np.ndarray, obj_id: int, cur_tick: int,
                                radius_m: float = 0.85) -> Optional[dict]:
        for z in self.attractor_zones:
            c_arr = np.asarray(z["center"], dtype=np.float32)
            if float(np.linalg.norm(coords - c_arr)) <= radius_m:
                if (cur_tick - z["last_tick"]) < 2:
                    return None
                n = z["visits"]
                new_c = (c_arr * n + coords) / float(n + 1)
                z["center"] = new_c.round(3).tolist()
                z["visits"] = n + 1
                z["last_tick"] = cur_tick
                if obj_id not in z["obj_ids"]:
                    z["obj_ids"].append(obj_id)
                if z["visits"] >= 2:
                    return {
                        "type": "TRAJECTORY_ATTRACTOR", "zone_id": z["id"],
                        "center": z["center"], "visits": z["visits"],
                        "object": obj_id, "tick": cur_tick,
                    }
                return None

        if len(self.attractor_zones) < 32:
            self.attractor_zones.append({
                "id": len(self.attractor_zones) + 1,
                "center": coords.round(3).tolist(),
                "visits": 1,
                "last_tick": cur_tick,
                "obj_ids": [obj_id],
            })
        return None

    def detect_relations(self, space=None, dist_tau: float = 2.0, dv_tau: float = 0.65,
                         tick: Optional[int] = None) -> List[dict]:
        cur_tick = int(tick) if tick is not None else int(getattr(self.core, "tick_counter", 0))
        rels: List[dict] = []
        insts = [o for o in self.core.instances.values()
                 if o.vis_state != 3 and o.parent_id in (0, None) and not getattr(o, "is_lod_part", False)]
        movers = [o for o in insts if o.is_agent and o.id != 1]
        passives = [o for o in insts if not o.is_agent and o.id != 1]

        for i in range(len(movers)):
            for j in range(i + 1, len(movers)):
                a, b = movers[i], movers[j]
                if a.space_id != b.space_id:
                    continue
                va, vb = float(np.linalg.norm(a.velocity)), float(np.linalg.norm(b.velocity))
                d = float(np.linalg.norm(a.coords - b.coords))
                dv = float(np.linalg.norm(a.velocity - b.velocity))
                pair = (min(a.id, b.id), max(a.id, b.id))

                if va >= 0.30 and vb >= 0.30 and d <= dist_tau and dv <= dv_tau:
                    key = ("MOVING_TOGETHER", pair[0], pair[1])
                    self.episode_relations[key] = self.episode_relations.get(key, 0) + 1
                    rels.append({"type": "MOVING_TOGETHER", "a": pair[0], "b": pair[1],
                                 "dist": round(d, 2), "ticks": self.episode_relations[key]})
                elif d <= 0.90 and dv >= 1.50:
                    last_cl = self._clash_cooldown.get(pair, -999)
                    if (cur_tick - last_cl) >= 15:
                        self._clash_cooldown[pair] = cur_tick
                        ev_cl = {
                            "type": "CONTACT_CLASH", "a": pair[0], "b": pair[1],
                            "dist": round(d, 2), "rel_speed": round(dv, 2),
                            "color_dist": self._rgb_distance(a, b), "tick": cur_tick,
                        }
                        self.clash_events.append(ev_cl)
                        if len(self.clash_events) > 200:
                            self.clash_events = self.clash_events[-200:]
                        rels.append(ev_cl)

        # Коллективный разворот (COLLECTIVE_SHIFT): сохраняем направление уверенного движения,
        # поэтому даже при плавном переходе скорости через 0 (EMA) разворот > 90° фиксируется точно!
        for a in movers:
            v_xz = np.array([float(a.velocity[0]), float(a.velocity[2])], dtype=np.float32)
            sp = float(np.linalg.norm(v_xz))
            if sp >= 0.55:
                u = v_xz / sp
                prev_u = self._prev_agent_dir.get(a.id)
                if prev_u is not None and float(np.dot(u, prev_u)) < -0.25:
                    self._recent_reversals[a.id] = cur_tick
                self._prev_agent_dir[a.id] = u

        recent_rev_ids = [aid for aid, rt in list(self._recent_reversals.items()) if (cur_tick - rt) <= 10]
        if len(recent_rev_ids) >= 2 and (cur_tick - self._last_shift_tick) >= 15:
            self._last_shift_tick = cur_tick
            ev_sh = {
                "type": "COLLECTIVE_SHIFT",
                "agent_ids": sorted(recent_rev_ids),
                "count": len(recent_rev_ids),
                "tick": cur_tick,
            }
            self.collective_shifts.append(ev_sh)
            if len(self.collective_shifts) > 100:
                self.collective_shifts = self.collective_shifts[-100:]
            rels.append(ev_sh)

        for o in passives:
            vol_o = float(np.prod(np.maximum(0.02, o.half_extents)))
            best_holder, best_d = None, 1.45
            for a in movers:
                if a.space_id != o.space_id:
                    continue
                vol_a = float(np.prod(np.maximum(0.05, a.half_extents)))
                if (vol_o > vol_a * 0.45
                        or float(o.half_extents[1]) > float(a.half_extents[1]) * 0.65
                        or (float(o.mass) > float(a.mass) * 0.45 and float(o.mass) > 5.0)):
                    continue
                d = float(np.linalg.norm(a.coords - o.coords))
                dv = float(np.linalg.norm(a.velocity - o.velocity))
                dv_xz = float(np.hypot(a.velocity[0] - o.velocity[0], a.velocity[2] - o.velocity[2]))
                spd_a = float(np.linalg.norm(a.velocity))
                if d <= best_d and (dv <= dv_tau or (dv_xz <= dv_tau * 1.4 and d <= 1.25)) and (spd_a > 0.15 or d <= 0.85):
                    best_d, best_holder = d, a

            if best_holder is not None:
                a = best_holder
                key = ("CARRYING", a.id, o.id)
                self.episode_relations[key] = self.episode_relations.get(key, 0) + 1
                rels.append({"type": "CARRYING", "agent": a.id, "object": o.id,
                             "dist": round(best_d, 2), "ticks": self.episode_relations[key]})

                prev = self.current_holder.get(o.id)
                if prev is not None and prev[0] != a.id:
                    prev_ag, prev_tick = prev
                    gap = cur_tick - prev_tick
                    if 0 <= gap <= 90:
                        prev_inst = self.core.instances.get(prev_ag)
                        cdist = self._rgb_distance(prev_inst, a) if prev_inst is not None else None
                        ev_tr = {
                            "type": "OBJECT_TRANSFER", "from_agent": prev_ag, "to_agent": a.id,
                            "object": o.id, "gap_ticks": gap, "color_dist": cdist, "tick": cur_tick,
                        }
                        self.transfer_events.append(ev_tr)
                        if len(self.transfer_events) > 200:
                            self.transfer_events = self.transfer_events[-200:]
                        self.transfer_graph[(prev_ag, a.id)] = self.transfer_graph.get((prev_ag, a.id), 0) + 1
                        rels.append(ev_tr)
                self.current_holder[o.id] = (a.id, cur_tick)
            else:
                vy_now = float(o.velocity[1])
                vy_prev = self._prev_passive_vy.get(o.id)
                if vy_prev is not None and vy_prev > 0.6 and vy_now <= 0.3 and float(o.coords[1]) > 1.2:
                    att_ev = self._record_attractor_visit(o.coords, o.id, cur_tick)
                    if att_ev is not None:
                        rels.append(att_ev)
                self._prev_passive_vy[o.id] = vy_now

        return rels

    def reset_episode(self):
        self.episode_relations.clear()
        self.social_log.clear()
        self.current_holder.clear()
        self.transfer_events.clear()
        self.transfer_graph.clear()
        self.clash_events.clear()
        self._clash_cooldown.clear()
        self.attractor_zones.clear()
        self._prev_passive_vy.clear()
        self._prev_agent_dir.clear()
        self._recent_reversals.clear()
        self.collective_shifts.clear()
        self._last_shift_tick = -999

    def get_confirmed_episode_relations(self, min_ticks: int = 4) -> List[dict]:
        res = []
        for (rtype, id1, id2), tks in self.episode_relations.items():
            if tks >= min_ticks:
                if rtype == "MOVING_TOGETHER":
                    res.append({"type": rtype, "a": id1, "b": id2, "ticks": tks})
                else:
                    res.append({"type": rtype, "agent": id1, "object": id2, "ticks": tks})
        return res
