import numpy as np
from typing import Optional, Set, Dict, List, Tuple

VIS_VISIBLE = 1
VIS_OCCLUDED = 2
VIS_LOST = 3
VIS_RESTING_BLIND = 4


class SpatialEngine:
    def __init__(self, core, floor_y: Optional[float] = 0.0,
                 reid_essence_tau: float = 0.78, reid_dist_tau: float = 0.85,
                 reid_agent_dist_tau: float = 5.0,
                 min_stable_ticks: int = 5, room_bounds: Optional[Dict[str, Tuple[float, float]]] = None):
        self.core = core
        self.floor_y = floor_y
        self.reid_essence_tau = reid_essence_tau
        self.reid_dist_tau = reid_dist_tau
        self.reid_agent_dist_tau = reid_agent_dist_tau
        self.min_stable_ticks = min_stable_ticks
        self.supported_by: Dict[int, int] = {}

        self.seen_ticks: Dict[int, int] = {}
        self.first_tick: Dict[int, int] = {}
        self.spawn_coords: Dict[int, np.ndarray] = {}
        self.max_travel: Dict[int, float] = {}
        self.announced_born: Set[int] = set()
        self.is_resting: Set[int] = set()
        self.placed_announced: Set[int] = set()
        self.agent_near_hidden: Set[int] = set()
        self._contact_streak: Dict[Tuple[int, int], int] = {}
        self._contact_logged: Set[Tuple[int, int]] = set()
        self.carrier_of: Dict[int, int] = {}          # от какого 3D-тела отделился объект
        self._recent_presence: List[Tuple[int, int, np.ndarray, float]] = []  # (tick, iid, coords, radius)
        self.room_bounds = room_bounds     # {"x": (-3, 3), "z": (0.2, 8)}

    def _is_self_observer(self, iid: int) -> bool:
        inst = self.core.instances.get(iid)
        if inst is not None:
            br = getattr(inst, "bound_ref", None)
            if isinstance(br, (tuple, list)) and len(br) >= 1:
                return br[0] == 99
        ext = self.core.ext_refs
        sig = (id(ext), len(ext))
        if getattr(self, "_self_ext_sig", None) != sig:
            self._self_ids = {ref_iid for (src, _), ref_iid in ext.items() if src == 99}
            self._self_ext_sig = sig
        return iid in self._self_ids

    def _overlap_xz(self, a, b) -> bool:
        return (
            abs(float(a.coords[0] - b.coords[0])) <= float(a.half_extents[0] + b.half_extents[0])
            and abs(float(a.coords[2] - b.coords[2])) <= float(a.half_extents[2] + b.half_extents[2])
        )

    def find_support(self, iid: int, eps: float = 0.08, candidates=None) -> Optional[int]:
        inst = self.core.instances.get(iid)
        if inst is None:
            return None
        cache = getattr(self, "_support_cache", None)
        if cache is None:
            cache = {}
            self._support_cache = cache
        ic = inst.coords
        bottom_y = float(ic[1] - inst.half_extents[1])
        cached = cache.get(iid)
        if cached is not None:
            c_sup, cx, cy, cz, c_top = cached
            if (float(ic[0]) - cx) ** 2 + (float(ic[1]) - cy) ** 2 + (float(ic[2]) - cz) ** 2 < 1e-4:
                if c_sup == 0 and self.floor_y is not None and abs(c_top - float(self.floor_y)) <= 1e-4 and abs(bottom_y - float(self.floor_y)) <= eps:
                    return 0
                sup_inst = self.core.instances.get(c_sup)
                if sup_inst is not None and sup_inst.space_id == inst.space_id:
                    cur_top = float(sup_inst.coords[1] + sup_inst.half_extents[1])
                    if abs(cur_top - c_top) <= eps and abs(bottom_y - cur_top) <= eps:
                        return c_sup
        if self.floor_y is not None and bottom_y <= self.floor_y + eps and -0.45 <= float(inst.velocity[1]) <= 0.05:
            cache[iid] = (0, float(ic[0]), float(ic[1]), float(ic[2]), float(self.floor_y))
            return 0
        ic0, ic1, ic2 = float(ic[0]), float(ic[1]), float(ic[2])
        iv1 = float(inst.velocity[1])
        if not (-0.45 <= iv1 <= 0.05):
            return None
        sp_id = inst.space_id
        _iter = self.core.instances.items() if candidates is None else candidates
        for other_id, other in _iter:
            if other_id == iid or other.space_id != sp_id or getattr(other, 'is_lod_part', False):
                continue
            oc = other.coords
            oh = other.half_extents
            if abs(ic0 - float(oc[0])) > float(oh[0]) or abs(ic2 - float(oc[2])) > float(oh[2]):
                continue
            top_other = float(oc[1]) + float(oh[1])
            if abs(bottom_y - top_other) <= eps:
                cache[iid] = (other_id, ic0, ic1, ic2, top_other)
                return other_id
        return None

    @staticmethod
    def _com_over(inst, other) -> bool:
        """Опора по проекции ЦЕНТРА МАСС (а не по перекрытию габаритов): центр объекта над гранью опоры."""
        return (abs(float(inst.coords[0] - other.coords[0])) <= float(other.half_extents[0])
                and abs(float(inst.coords[2] - other.coords[2])) <= float(other.half_extents[2]))

    def apply_physics_step(self, gravity: np.ndarray, dt: float = 0.05,
                           static_ids: Set[int] = frozenset()) -> Dict[int, bool]:
        is_supported: Dict[int, bool] = {}
        self.supported_by.clear()
        insts = self.core.instances
        use_grid = len(insts) > 32
        grid, large_by_sp = {}, {}
        if use_grid:
            for _oid, _o in insts.items():
                if getattr(_o, 'is_lod_part', False):
                    continue
                _oh = _o.half_extents
                if float(_oh[0]) > 2.0 or float(_oh[2]) > 2.0:
                    large_by_sp.setdefault(_o.space_id, []).append((_oid, _o))
                else:
                    _oc = _o.coords
                    _cell = (_o.space_id, int(float(_oc[0]) // 4.0), int(float(_oc[2]) // 4.0))
                    grid.setdefault(_cell, []).append((_oid, _o))

        def _nearby(inst_obj):
            if not use_grid:
                return insts.items()
            _c = inst_obj.coords
            _sp = inst_obj.space_id
            _cx, _cz = int(float(_c[0]) // 4.0), int(float(_c[2]) // 4.0)
            out = list(large_by_sp.get(_sp, ()))
            for _dx in (-1, 0, 1):
                for _dz in (-1, 0, 1):
                    _bucket = grid.get((_sp, _cx + _dx, _cz + _dz))
                    if _bucket:
                        out.extend(_bucket)
            return out

        for iid, inst in insts.items():
            if iid in static_ids:
                is_supported[iid] = True
                continue
            if getattr(inst, 'is_lod_part', False):
                is_supported[iid] = True
                continue
            sup = self.find_support(iid, candidates=_nearby(inst) if use_grid else None)
            if sup is not None:
                if sup == 0:
                    inst.coords[1] = self.floor_y + inst.half_extents[1]
                else:
                    other = self.core.instances[sup]
                    inst.coords[1] = other.coords[1] + other.half_extents[1] + inst.half_extents[1]
                if inst.velocity[1] < 0:
                    inst.velocity[1] = 0.0
                if inst.vis_state == VIS_OCCLUDED:
                    inst.coords += inst.velocity * dt
                self.supported_by[iid] = sup
                is_supported[iid] = True
            else:
                inst.velocity += gravity * dt
                inst.coords += inst.velocity * dt
                if self.floor_y is not None and (inst.coords[1] - inst.half_extents[1]) <= self.floor_y:
                    inst.coords[1] = self.floor_y + inst.half_extents[1]
                    e_val = 0.0
                    if hasattr(self, "law_db") and self.law_db is not None:
                         r_law = self.law_db.value("restitution", bp_id=inst.blueprint_id)
                         if r_law is not None: e_val = float(r_law[0])
                    if abs(float(inst.velocity[1])) > 0.45 and e_val > 0.05:
                        inst.velocity[1] = -inst.velocity[1] * e_val
                        inst.velocity[0] *= 0.92
                        inst.velocity[2] *= 0.92
                        is_supported[iid] = False
                    else:
                        inst.velocity[1] = 0.0
                        inst.velocity[0] *= 0.80
                        inst.velocity[2] *= 0.80
                        self.supported_by[iid] = 0
                        is_supported[iid] = True
                else:
                    is_supported[iid] = False
                    if float(inst.velocity[1]) < -0.45:
                        bot_i = float(inst.coords[1] - inst.half_extents[1])
                        for oid, other in _nearby(inst):
                            if oid != iid and other.space_id == inst.space_id and self._com_over(inst, other):
                                top_o = float(other.coords[1] + other.half_extents[1])
                                if abs(bot_i - top_o) <= 0.15:
                                    inst.coords[1] = top_o + inst.half_extents[1]
                                    e_t = 0.0
                                    if hasattr(self, "law_db") and self.law_db is not None:
                                        rt = self.law_db.value("restitution", bp_id=inst.blueprint_id)
                                        if rt is not None: e_t = float(rt[0])
                                    inst.velocity[1] = (-inst.velocity[1] * e_t) if e_t > 0.05 else 0.0
                                    break

            # Отскок от вертикальных стен комнаты (если заданы границы room_bounds)
            if self.room_bounds:
                e_w = 0.5
                if hasattr(self, "law_db") and self.law_db is not None:
                    rl = self.law_db.value("restitution", bp_id=inst.blueprint_id)
                    if rl is not None: e_w = float(rl[0])
                for ax_i, ax_k in ((0, "x"), (2, "z")):
                    if ax_k in self.room_bounds:
                        lo, hi = self.room_bounds[ax_k]
                        r_ext = float(inst.half_extents[ax_i])
                        if inst.coords[ax_i] - r_ext < lo:
                            inst.coords[ax_i] = lo + r_ext
                            if inst.velocity[ax_i] < 0: inst.velocity[ax_i] = -inst.velocity[ax_i] * e_w
                        elif inst.coords[ax_i] + r_ext > hi:
                            inst.coords[ax_i] = hi - r_ext
                            if inst.velocity[ax_i] > 0: inst.velocity[ax_i] = -inst.velocity[ax_i] * e_w
        return is_supported

    def _is_blocked_by_closer_object(self, hidden_inst, visible_ids: Set[int]) -> Optional[int]:
        hz = float(hidden_inst.coords[2])
        if hz <= 0.1:
            return None
        hx, hy = float(hidden_inst.coords[0]), float(hidden_inst.coords[1])
        for vid in visible_ids:
            occ = self.core.instances.get(vid)
            if occ is None or vid == hidden_inst.id:
                continue
            oz = float(occ.coords[2])
            if oz >= hz - 0.1 or oz <= 0.1:
                continue
            scale = oz / hz
            ray_x, ray_y = hx * scale, hy * scale
            margin = 0.25
            if (abs(ray_x - float(occ.coords[0])) <= float(occ.half_extents[0]) + margin and
                    abs(ray_y - float(occ.coords[1])) <= float(occ.half_extents[1]) + margin):
                return vid
        return None

    def update_visibility(self, visible_iids: Set[int]) -> List[Tuple[int, int]]:
        newly_occluded = []
        for iid, inst in self.core.instances.items():
            if inst.is_agent and iid in self.is_resting:
                self.is_resting.discard(iid)
            if iid in visible_iids:
                inst.vis_state = VIS_VISIBLE
            else:
                occluder = self._is_blocked_by_closer_object(inst, visible_iids)
                if occluder is not None:
                    if inst.vis_state != VIS_OCCLUDED:
                        newly_occluded.append((iid, occluder))
                    inst.vis_state = VIS_OCCLUDED
                elif iid in self.is_resting:
                    inst.vis_state = VIS_RESTING_BLIND
                else:
                    if inst.vis_state != VIS_OCCLUDED:
                        inst.vis_state = VIS_LOST
        return newly_occluded

    @staticmethod
    def _anisotropic_dist(a: np.ndarray, b: np.ndarray) -> float:
        dx, dy = float(a[0] - b[0]), float(a[1] - b[1])
        dz = float(a[2] - b[2]) * 0.35
        return float(np.sqrt(dx * dx + dy * dy + dz * dz))

    def resolve_sensory_object(self, coords_3d: np.ndarray, essence: np.ndarray,
                               is_agent: Optional[bool] = False,
                               used_iids: Optional[Set[int]] = None,
                               current_tick: int = 0) -> Optional[int]:
        exclude = used_iids if used_iids is not None else set()
        en = float(np.linalg.norm(essence))
        best_iid, best_score = None, -1.0

        for iid, inst in self.core.instances.items():
            if iid in exclude or inst.state_code == 0:
                continue
            if is_agent is not None and inst.is_agent != is_agent:
                continue
            if inst.vis_state == VIS_LOST and (inst.is_agent or (current_tick - inst.last_tick) > 45):
                continue

            in_norm = float(np.linalg.norm(inst.essence))
            sim = float(np.dot(essence, inst.essence) / (en * in_norm)) if (en > 0 and in_norm > 0) else 0.0

            dist = self._anisotropic_dist(coords_3d, inst.coords)
            obj_radius = float(np.linalg.norm(inst.half_extents))
            gap_ticks = max(0, current_tick - inst.last_tick) if current_tick > 0 else 0
            drift_allowance = min(0.60, gap_ticks * 0.02)

            # Для агентов окно шире (камера смещается, человек идёт)
            base_tol = self.reid_agent_dist_tau if inst.is_agent else self.reid_dist_tau
            allowed_dist = max(base_tol, obj_radius * 1.8) + drift_allowance

            if dist > allowed_dist:
                continue

            eff_tau = (self.reid_essence_tau - 0.05) if (not inst.is_agent and dist < 0.35) else self.reid_essence_tau
            if sim < eff_tau:
                continue

            score = sim - 0.25 * (dist / allowed_dist)
            if score > best_score:
                best_score = score
                best_iid = iid
        return best_iid

    def match_reappeared(self, coords_3d: np.ndarray, essence: np.ndarray) -> Optional[int]:
        return self.resolve_sensory_object(coords_3d, essence, is_agent=None, used_iids=set())

    def step_world_permanence(self, visible_iids: Set[int], tick: int) -> List[dict]:
        events: List[dict] = []
        visible_agents = [
            self.core.instances[i] for i in visible_iids
            if i in self.core.instances and self.core.instances[i].is_agent
        ]
        active_pairs_this_tick: Set[Tuple[int, int]] = set()

        for iid, inst in list(self.core.instances.items()):
            if self._is_self_observer(iid):
                continue
            if iid not in self.first_tick:
                self.first_tick[iid] = tick
                self.seen_ticks[iid] = 0
                self.spawn_coords[iid] = inst.coords.copy()
                self.max_travel[iid] = 0.0

            if iid in visible_iids:
                inst.vis_state = VIS_VISIBLE
                self.seen_ticks[iid] = self.seen_ticks.get(iid, 0) + 1
                self.agent_near_hidden.discard(iid)

                travel = self._anisotropic_dist(inst.coords, self.spawn_coords[iid])
                if travel > self.max_travel[iid]:
                    self.max_travel[iid] = travel

                req_ticks = 3 if inst.is_agent else self.min_stable_ticks
                if self.seen_ticks[iid] < req_ticks:
                    continue

                if iid not in self.announced_born:
                    self.announced_born.add(iid)
                    if self.first_tick[iid] <= 8 and not inst.is_agent:
                        self.is_resting.add(iid)
                        self.placed_announced.add(iid)
                        events.append({"type": "INITIAL_RESTING", "iid": iid})
                    else:
                        # Собираем ВСЕ объекты рядом за последние 35 тиков (включая уже отходящую руку) + их скорость в тот момент
                        candidates = {}
                        cand_Moving = {}
                        if not inst.is_agent:
                            for item in self._recent_presence:
                                ptick, pid, pcoords, prad = item[0], item[1], item[2], item[3]
                                pspd = item[4] if len(item) > 4 else 0.0
                                if pid != iid and (tick - ptick) <= 35:
                                    d_c = self._anisotropic_dist(self.spawn_coords[iid], pcoords)
                                    if d_c <= prad + 0.85:
                                        if pid not in candidates or d_c < candidates[pid]:
                                            candidates[pid] = d_c
                                        if pspd > 0.25:
                                            cand_Moving[pid] = True
                        events.append({"type": "ENTERED_VIEW", "iid": iid})
                        if candidates:
                            self.carrier_of[iid] = min(candidates, key=candidates.get)
                            self._pending_cands = getattr(self, "_pending_cands", {})
                            self._pending_cands[iid] = [
                                (cid, bool(cand_Moving.get(cid, False) and cid not in self.is_resting))
                                for cid in candidates
                            ]

                if not inst.is_agent:
                    for ag in visible_agents:
                        pair = (ag.id, iid)
                        gap_xy = np.abs(inst.coords[:2] - ag.coords[:2]) - (inst.half_extents[:2] + ag.half_extents[:2] + 0.02)
                        gap_z = abs(float(inst.coords[2] - ag.coords[2])) - float(inst.half_extents[2] + ag.half_extents[2] + 0.25)
                        if np.all(gap_xy <= 0.0) and gap_z <= 0.0:
                            active_pairs_this_tick.add(pair)
                            self._contact_streak[pair] = self._contact_streak.get(pair, 0) + 1
                            self.max_travel[iid] = max(self.max_travel[iid], 0.30)
                            if self._contact_streak[pair] >= 2 and pair not in self._contact_logged:
                                self._contact_logged.add(pair)
                                events.append({"type": "AGENT_CONTACT", "agent_id": ag.id, "target_id": iid})

                speed_xy = float(np.linalg.norm(inst.velocity[:2]))
                body_size = max(0.12, float(np.linalg.norm(inst.half_extents[:2])))
                if (not inst.is_agent and iid not in self.placed_announced
                        and (self.max_travel[iid] >= 0.35 * body_size or iid in self.carrier_of) and speed_xy < 0.25):
                    self.is_resting.add(iid)
                    self.placed_announced.add(iid)
                    neighbors = [oid for oid in self.is_resting
                                 if oid != iid and oid in self.core.instances
                                 and self.core.instances[oid].vis_state != VIS_LOST]
                    pc = getattr(self, "_pending_cands", {}).pop(iid, None)
                    if pc:
                        events.append({"type": "EMERGED_CANDIDATES", "iid": iid, "candidates": pc})
                    events.append({"type": "PLACED", "iid": iid, "neighbors": neighbors})
            else:
                if iid not in self.announced_born:
                    if (tick - inst.last_tick) > 12:
                        inst.vis_state = VIS_LOST
                    continue
                if inst.is_agent:
                    if (tick - inst.last_tick) > 15:
                        inst.vis_state = VIS_LOST
                    continue

                occluder = self._is_blocked_by_closer_object(inst, visible_iids)
                if occluder is not None:
                    inst.vis_state = VIS_OCCLUDED
                elif iid in self.is_resting:
                    inst.vis_state = VIS_RESTING_BLIND
                else:
                    if self.max_travel.get(iid, 0.0) >= 0.15 and (visible_agents or (tick - inst.last_tick) <= 3):
                        self.is_resting.add(iid)
                        self.placed_announced.add(iid)
                        inst.vis_state = VIS_RESTING_BLIND
                        neighbors = [oid for oid in self.is_resting
                                     if oid != iid and oid in self.core.instances
                                     and self.core.instances[oid].vis_state != VIS_LOST]
                        events.append({"type": "PLACED", "iid": iid, "neighbors": neighbors})
                    elif (tick - inst.last_tick) > 30:
                        inst.vis_state = VIS_LOST

                if iid in self.is_resting:
                    self._ag_visit_tick = getattr(self, "_ag_visit_tick", {})
                    for ag in visible_agents:
                        reach = float(np.linalg.norm(inst.half_extents[:2] + ag.half_extents[:2])) + 0.15
                        if self._anisotropic_dist(ag.coords, inst.coords) <= reach:
                            self._ag_visit_tick[iid] = tick
                    last_ag_t = self._ag_visit_tick.get(iid, -999)
                    if (last_ag_t >= inst.last_tick and not visible_agents
                            and (tick - inst.last_tick) > 18 and (tick - last_ag_t) <= 45):
                        self.is_resting.discard(iid)
                        self._ag_visit_tick.pop(iid, None)
                        inst.vis_state = VIS_LOST
                        events.append({"type": "TAKEN_BY_AGENT", "iid": iid})

        for pair in list(self._contact_streak.keys()):
            if pair not in active_pairs_this_tick:
                del self._contact_streak[pair]
        for vid in visible_iids:
            if vid in self.core.instances:
                vo = self.core.instances[vid]
                self._recent_presence.append((tick, vid, vo.coords.copy(), float(np.linalg.norm(vo.half_extents)), float(np.linalg.norm(vo.velocity))))
        if len(self._recent_presence) > 240:
            self._recent_presence = self._recent_presence[-240:]
        return events

    def gc_lost_instances(self, current_tick: int, ttl_ticks: int = 150,
                          protected_ids: Optional[Set[int]] = None) -> List[int]:
        """
        Выгружает давно ушедшие (VIS_LOST) тела из ОЗУ, сохраняя накопленный опыт массы в их Blueprint.
        Покоящиеся в комнате тела (VIS_RESTING_BLIND / VIS_OCCLUDED) и SELF защищены и НЕ удаляются.
        """
        keep = protected_ids or set()
        removed: List[int] = list()
        for iid, inst in list(self.core.instances.items()):
            if iid in keep or iid in self.is_resting or self._is_self_observer(iid):
                continue
            if inst.vis_state != VIS_LOST or (current_tick - inst.last_tick) < ttl_ticks:
                continue
            if inst.children_ids:
                continue

            # 1. Консолидируем уточнённую массу тела в вечный чертёж Blueprint перед выгрузкой
            bp = self.core.blueprints.get(inst.blueprint_id)
            if bp is not None and inst.mass > 1e-4:
                bp.mass_default = round(0.80 * float(bp.mass_default) + 0.20 * float(inst.mass), 3)

            # 2. Чистим ссылки в ядре и биографических словарях
            self.core.transform_on_destroy(iid, fragments_count=0, is_replay=True)
            for d in (self.seen_ticks, self.first_tick, self.spawn_coords, self.max_travel, self.carrier_of):
                d.pop(iid, None)
            self.announced_born.discard(iid)
            self.placed_announced.discard(iid)
            self.agent_near_hidden.discard(iid)
            removed.append(iid)
        return removed
