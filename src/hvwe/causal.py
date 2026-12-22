import numpy as np
from typing import Dict, List, Set, Tuple


class CausalEngine:
    """
    Отдел физической причинности (100% чистая физика, без имён объектов):
    1. Определяет направление причины (A -> B) при горизонтальных контактах.
    2. Оценивает массу объекта B по передаче импульса от A (сглаженно через EMA).
    3. Определяет живых/самодвижущихся агентов (inst.is_agent = True) только по
       реальному смещению в пространстве + самопроизвольному разгону/повороту
       (отсекает дрожание монокулярной глубины Z у неподвижных предметов и отскок).
    """
    def __init__(self, core, contact_margin: float = 0.35, dv_threshold: float = 0.8):
        self.core = core
        self.contact_margin = contact_margin
        self.dv_threshold = dv_threshold
        self.prev_vel: Dict[int, np.ndarray] = {}
        self.events: List[dict] = []
        self._ag_score: Dict[int, float] = {}
        self._origin_pos: Dict[int, np.ndarray] = {}

    def _in_horiz_contact(self, a, b) -> bool:
        ac, bc = a.coords, b.coords
        ah, bh = a.half_extents, b.half_extents
        dy = abs(float(ac[1]) - float(bc[1]))
        if dy >= float(ah[1]) + float(bh[1]) + 0.05:
            return False
        m = self.contact_margin
        if abs(float(ac[0]) - float(bc[0])) > float(ah[0]) + float(bh[0]) + m:
            return False
        return abs(float(ac[2]) - float(bc[2])) <= float(ah[2]) + float(bh[2]) + m

    def _cause_rank(self, oid: int, prev_v: np.ndarray, curr_v: np.ndarray,
                    target_coords: np.ndarray, self_coords: np.ndarray) -> float:
        inst = self.core.instances[oid]
        prev_speed = float(np.linalg.norm(prev_v))
        curr_speed = float(np.linalg.norm(curr_v))
        speed_drop = prev_speed - curr_speed
        to_target = target_coords - self_coords
        dist = float(np.linalg.norm(to_target))
        approach = float(np.dot(curr_v + prev_v, to_target / dist)) if dist > 1e-4 else 0.0
        return (
            (50.0 if speed_drop > 0.1 else 0.0)
            + (20.0 if inst.is_agent and curr_speed > 0.1 else 0.0)
            + approach * 5.0
            + prev_speed
        )

    def step(self, tick: int) -> List[dict]:
        step_events = []
        curr_vel = {iid: inst.velocity.copy() for iid, inst in self.core.instances.items()}
        seen_pairs: Set[Tuple[int, int]] = set()
        involved_in_contact: Set[int] = set()

        for iid, inst in self.core.instances.items():
            if iid not in self._origin_pos:
                self._origin_pos[iid] = inst.coords.copy()

        # 1. Горизонтальные контакты (через cKDTree в O(N log N) без плотной сетки 4м)
        from .spatial_hash import query_pairs_radius

        valid_iids = []
        active_flags = []
        dv_thresh_sq = self.dv_threshold * self.dv_threshold
        for iid, inst in self.core.instances.items():
            if getattr(inst, "is_lod_part", False) or iid not in self.prev_vel:
                continue
            pv = self.prev_vel[iid]
            cv = curr_vel[iid]
            sp_sq = float(cv[0]) * float(cv[0]) + float(cv[1]) * float(cv[1]) + float(cv[2]) * float(cv[2])
            dv_sq = (float(cv[0]) - float(pv[0])) ** 2 + (float(cv[2]) - float(pv[2])) ** 2
            valid_iids.append(iid)
            active_flags.append(bool(inst.is_agent or sp_sq > 0.0225 or dv_sq >= dv_thresh_sq))

        if len(valid_iids) >= 2 and any(active_flags):
            coords_xz = np.array([[self.core.instances[i].coords[0], self.core.instances[i].coords[2]] for i in valid_iids], dtype=np.float32)
            hes_xz = np.array([[self.core.instances[i].half_extents[0], self.core.instances[i].half_extents[2]] for i in valid_iids], dtype=np.float32)
            max_r = float(np.max(np.linalg.norm(hes_xz, axis=1))) * 2.0 + float(self.contact_margin) + 0.05
            pairs = query_pairs_radius(coords_xz, max_r)
            if pairs.size > 0:
                act_arr = np.asarray(active_flags, dtype=np.bool_)
                keep = act_arr[pairs[:, 0]] | act_arr[pairs[:, 1]]
                for i_idx, j_idx in pairs[keep].tolist():
                    a_id, b_id = valid_iids[i_idx], valid_iids[j_idx]
                    a, b = self.core.instances[a_id], self.core.instances[b_id]
                    if not self._in_horiz_contact(a, b):
                        continue
                    da = curr_vel[a_id] - self.prev_vel[a_id]
                    db = curr_vel[b_id] - self.prev_vel[b_id]
                    dv_a = (float(da[0]) ** 2 + float(da[2]) ** 2) ** 0.5
                    dv_b = (float(db[0]) ** 2 + float(db[2]) ** 2) ** 0.5
                    if max(dv_a, dv_b) < self.dv_threshold:
                        continue

                    pair = (min(a_id, b_id), max(a_id, b_id))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    involved_in_contact.update((a_id, b_id))

                    rank_a = self._cause_rank(a_id, self.prev_vel[a_id], curr_vel[a_id], b.coords, a.coords)
                    rank_b = self._cause_rank(b_id, self.prev_vel[b_id], curr_vel[b_id], a.coords, b.coords)
                    if rank_a >= rank_b:
                        cause_id, effect_id, dv_cause, dv_effect = a_id, b_id, dv_a, dv_b
                    else:
                        cause_id, effect_id, dv_cause, dv_effect = b_id, a_id, dv_b, dv_a

                    cause_inst = self.core.instances[cause_id]
                    effect_inst = self.core.instances[effect_id]
                    est_mass = None
                    if dv_cause > 0.2 and dv_effect > 0.2 and not cause_inst.is_agent and not effect_inst.is_agent:
                        ratio = float(np.clip(dv_cause / dv_effect, 0.2, 5.0))
                        est_mass = float(np.clip(cause_inst.mass * ratio, 0.05, 500.0))
                        effect_inst.mass = round(0.85 * float(effect_inst.mass) + 0.15 * est_mass, 2)

                    ev = {"tick": tick, "type": "contact_push", "cause_id": cause_id,
                          "effect_id": effect_id, "dv": round(dv_effect, 2), "est_mass": est_mass}
                    step_events.append(ev)
                    self.events.append(ev)

        # 2. Самодвижение БЕЗ контакта -> ЖИВЫЕ АГЕНТЫ (с фильтром шума монокулярной глубины Z!)
        for iid, inst in self.core.instances.items():
            if iid not in self.prev_vel or iid in involved_in_contact or getattr(inst, "is_lod_part", False):
                continue
            pv, cv = self.prev_vel[iid], curr_vel[iid]
            dv_y = abs(float(cv[1] - pv[1]))
            if dv_y > 1.5 or abs(float(cv[1])) > 1.2:
                self._ag_score[iid] = max(0.0, self._ag_score.get(iid, 0.0) - 0.8)
                continue

            pv_x, pv_z = float(pv[0]), float(pv[2]) * 0.35
            cv_x, cv_z = float(cv[0]), float(cv[2]) * 0.35
            sp_prev = (pv_x * pv_x + pv_z * pv_z) ** 0.5
            sp_curr = (cv_x * cv_x + cv_z * cv_z) ** 0.5
            dv_w = ((cv_x - pv_x) ** 2 + (cv_z - pv_z) ** 2) ** 0.5
            orig = self._origin_pos[iid]
            disp_w = ((float(inst.coords[0] - orig[0])) ** 2 + (0.35 * float(inst.coords[2] - orig[2])) ** 2) ** 0.5
            active_accel = (sp_curr > sp_prev + 0.28 and sp_curr > 0.50)
            active_turn = False
            if sp_prev > 0.45 and sp_curr > 0.45 and dv_w >= 0.40:
                cos_ang = (pv_x * cv_x + pv_z * cv_z) / (sp_prev * sp_curr)
                active_turn = (cos_ang < 0.88)
            sustained_ground = (sp_curr >= 0.70 and sp_curr >= sp_prev - 0.06 and abs(float(cv[1])) < 0.35 and disp_w >= 0.35)

            score = self._ag_score.get(iid, 0.0)
            if active_accel or active_turn:
                score += 1.0
            elif sustained_ground:
                score += 0.45
            else:
                score = max(0.0, score - 0.25)
            self._ag_score[iid] = score

            # Помечаем живым только если объект реально сдвинулся с места (отсекает неподвижные скамейки/стулья!)
            if score >= 2.0 and disp_w >= 0.25 and not inst.is_agent:
                inst.is_agent = True
                ev = {"tick": tick, "type": "agency_detected", "agent_id": iid, "dv": round(dv_w, 2)}
                step_events.append(ev)
                self.events.append(ev)

        if len(self.events) > 500:
            self.events = self.events[-500:]
        self.prev_vel = curr_vel
        return step_events

    def reset_scene(self):
        self.prev_vel.clear()
        self.events.clear()
        self._ag_score.clear()
        self._origin_pos.clear()
