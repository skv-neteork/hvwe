import time
import numpy as np
from typing import Dict, List, Optional
from .core import HierarchicalVectorWorldEngine, Blueprint
from .space import SpatialEngine

import logging as _logging
_log = _logging.getLogger(__name__)

class MentalCanvas:
    """
    Мысленный 3D-холст, подключённый к живой памяти мозга (core + laws + bridge):
    - Не требует ручного ввода массы/трения/хрупкости — сам берёт их из выученного опыта (status=2) или книг (status=1)!
    - Моделирует гравитацию, трение скольжения, импульс столкновений, опрокидывание рычага (центр масс за краем) и раскол.
    """
    def __init__(self, brain_core, law_db, bridge=None, floor_y: float = 0.0, dt: float = 0.02):
        self.brain_core = brain_core
        self.laws = law_db
        self.bridge = bridge
        self.floor_y = floor_y
        self.dt = dt
        self.reset()

    def reset(self):
        old_core = getattr(self, "core", None)
        if old_core is not None and getattr(old_core, "db", None) is not None:
            try:
                old_core.db.close()
            except Exception:
                _log.debug("Не удалось закрыть БД старого холста", exc_info=True)
                pass
        self.core = HierarchicalVectorWorldEngine()
        self.space = SpatialEngine(self.core, floor_y=self.floor_y)
        self.space.law_db = self.laws
        self.name_to_id: Dict[str, int] = {}
        self.id_to_name: Dict[int, str] = {}
        self.static_ids: set = set()
        self._local_bp_seq = 5000

    def _match_known_blueprint(self, concept_name: str) -> Optional[int]:
        if self.bridge is not None:
            vec = self.bridge.resolve_concept_vector(concept_name)
            best_bp, best_sim = None, 0.72
            for bp_id, bp in self.brain_core.blueprints.items():
                if len(bp.essence_anchor) == len(vec):
                    an = bp.essence_anchor / (np.linalg.norm(bp.essence_anchor) + 1e-6)
                    sim = float(np.dot(vec, an))
                    if sim > best_sim:
                        best_sim, best_bp = sim, bp_id
            if best_bp is not None:
                return best_bp
        return None

    def _prop(self, bp_id: int, name: str, default: float) -> float:
        law = self.laws.laws.get((name, ("bp", int(bp_id))))
        return float(law.value[0]) if law is not None else default

    def spawn_scene(self, objects: List[dict]) -> Dict[str, int]:
        self.reset()
        for idx, spec in enumerate(objects, start=1):
            name = str(spec["name"])
            concept = str(spec.get("concept", name))
            bp_id = spec.get("blueprint_id") or self._match_known_blueprint(concept)

            if bp_id is not None and bp_id in self.brain_core.blueprints:
                src_bp = self.brain_core.blueprints[bp_id]
                self.core.blueprints[bp_id] = src_bp
                anc = src_bp.essence_anchor.copy()
                learned_mass = self._prop(bp_id, "mass", float(src_bp.mass_default))
            else:
                bp_id = self._local_bp_seq; self._local_bp_seq += 1
                vdim = next((len(b.essence_anchor) for b in self.brain_core.blueprints.values()), 64)
                anc = np.zeros(vdim, dtype=np.float32); anc[bp_id % vdim] = 1.0
                eye4 = np.eye(4, max(4, vdim), dtype=np.float32)
                learned_mass = self._prop(bp_id, "mass", 1.0)
                self.core.blueprints[bp_id] = Blueprint(
                    id=bp_id, space_id=1, essence_anchor=anc, mass_default=learned_mass,
                    evidence=100.0, state_matrix=eye4, transition_rules={0:{1}, 1:{0,1}}, excl_groups={}
                )

            mass = float(spec.get("mass", learned_mass))
            sz = np.asarray(spec.get("size", (0.2, 0.2, 0.2)), dtype=np.float32)
            he = sz * 0.5
            pos = np.asarray(spec.get("pos", (0.0, float(he[1]), 0.0)), dtype=np.float32)

            sup_name = spec.get("on_top_of")
            if sup_name and sup_name in self.name_to_id:
                sup_o = self.core.instances[self.name_to_id[sup_name]]
                pos[1] = float(sup_o.coords[1] + sup_o.half_extents[1] + he[1])

            res = self.core.commit(list(({
                "pulse_id": idx, "timestamp": 0, "source_type_id": 77, "external_ref": idx,
                "confidence": 1.0, "space_id": 1, "blueprint_id": bp_id,
                "essence_vector": anc.tolist(), "local_coords": pos.tolist(),
                "half_extents": he.tolist(), "mass": mass, "state_code": 1,
            },)))
            iid = next(iter(res["created"]))["instance_id"]
            self.name_to_id[name] = iid
            self.id_to_name[iid] = name
            if spec.get("static", False):
                self.static_ids.add(iid)
        return dict(self.name_to_id)
    def act_and_simulate(self, actions: List[dict], duration_sec: float = 1.0) -> dict:
        t0 = time.perf_counter()
        dream = self.core.fork()
        d_space = SpatialEngine(dream, floor_y=self.floor_y)
        d_space.law_db = self.laws
        events: List[dict] = list()

        for act in actions:
            kind = act.get("do")
            iid = self.name_to_id.get(str(act.get("target")))
            if iid is None or iid not in dream.instances:
                continue
            inst = dream.instances[iid]
            if kind == "push":
                inst.velocity = np.asarray(act["vel"], dtype=np.float32)
            elif kind == "move_to":
                inst.coords = np.asarray(act["pos"], dtype=np.float32)
            elif kind == "remove":
                dream.transform_on_destroy(iid, fragments_count=0, is_replay=True)
                events.append({"t": 0.0, "event": "REMOVED", "target": self.id_to_name[iid]})

        init_sup = {i: d_space.find_support(i) for i in dream.instances}
        had_sup = {i: (s not in (None, 0)) for i, s in init_sup.items()}
        fell_set, broken_set, tipped_set, hit_pairs = set(), set(), set(), set()
        g = np.array(list((0.0, -9.8, 0.0)), dtype=np.float32)
        steps = max(1, int(duration_sec / self.dt))

        for s in range(1, steps + 1):
            t_cur = round(s * self.dt, 3)
            for sid in self.static_ids:
                if sid in dream.instances:
                    dream.instances[sid].velocity[:] = 0.0

            # 1. Физика рычага / опрокидывания (Tipping Torque): если на свисающей доске лежит груз и общий центр масс вышел за край стола!
            sup_links = {i: d_space.find_support(i) for i in dream.instances}
            for plank_id, table_id in sup_links.items():
                if table_id in (None, 0) or plank_id in self.static_ids or plank_id in tipped_set:
                    continue
                plank = dream.instances[plank_id]
                table = dream.instances[table_id]
                riders = [dream.instances[r_id] for r_id, s_id in sup_links.items() if s_id == plank_id]
                if riders:
                    tot_m = plank.mass + sum(r.mass for r in riders)
                    com_xz = (plank.coords[::2] * plank.mass + sum(r.coords[::2] * r.mass for r in riders)) / max(0.01, tot_m)
                    overhang = np.abs(com_xz - table.coords[::2]) - table.half_extents[::2]
                    if np.any(overhang > 0.0):
                        tipped_set.add(plank_id)
                        tip_dir = np.sign(com_xz - table.coords[::2])
                        plank.velocity[0] += float(tip_dir[0]) * 0.4
                        plank.velocity[1] -= 1.5
                        plank.coords[1] -= 0.12
                        for r in riders:
                            r.velocity[0] += float(tip_dir[0]) * 0.15
                            r.velocity[1] -= 2.2
                            r.coords[1] -= 0.14
                        events.append({"t": t_cur, "event": "LEVER_TIPPED_OVER", "object": self.id_to_name[plank_id]})

            prev_vy = {i: float(o.velocity[1]) for i, o in dream.instances.items()}
            prev_sup = {i: d_space.find_support(i) for i in dream.instances}
            sup_map = d_space.apply_physics_step(g, dt=self.dt)

            for iid, inst in list(dream.instances.items()):
                if iid in self.static_ids:
                    continue
                mu = self._prop(inst.blueprint_id, "friction", 0.25)
                brk = self._prop(inst.blueprint_id, "break_speed", 999.0)

                if sup_map.get(iid, False):
                    v_h = float(np.hypot(inst.velocity[0], inst.velocity[2]))
                    if v_h > 0.0:
                        a_fr = mu * 9.81
                        dt_move = min(self.dt, v_h / a_fr)
                        v_next = max(0.0, v_h - a_fr * dt_move)
                        v_avg = 0.5 * (v_h + v_next)
                        inst.coords[0] += (inst.velocity[0] / v_h) * v_avg * dt_move
                        inst.coords[2] += (inst.velocity[2] / v_h) * v_avg * dt_move
                        scale_v = v_next / v_h
                        inst.velocity[0] *= scale_v
                        inst.velocity[2] *= scale_v

                now_sup = d_space.find_support(iid)
                if had_sup.get(iid) and now_sup is None and iid not in fell_set:
                    fell_set.add(iid)
                    events.append({"t": t_cur, "event": "FELL_FROM_SUPPORT", "object": self.id_to_name[iid]})

                # Вертикальный удар сверху о другой объект при падении (до того как опора погасила скорость!)
                v_hit = abs(prev_vy.get(iid, 0.0))
                if now_sup not in (None, 0) and prev_sup.get(iid) != now_sup and v_hit > 0.5:
                    pk = (min(iid, now_sup), max(iid, now_sup))
                    if pk not in hit_pairs:
                        hit_pairs.add(pk)
                        events.append({"t": t_cur, "event": "IMPACT", "a": self.id_to_name[iid],
                                       "b": self.id_to_name[now_sup], "speed": round(v_hit, 2)})

                # Удар об пол или твёрдую опору: проверяем выученную скорость разрушения break_speed из LawDB!
                if now_sup is not None and prev_sup.get(iid) != now_sup and iid not in broken_set and v_hit >= brk:
                    broken_set.add(iid)
                    inst.state_code = 0
                    events.append({"t": t_cur, "event": "SHATTERED", "object": self.id_to_name[iid],
                                   "hit_speed": round(abs(prev_vy[iid]), 2), "break_limit": round(brk, 2)})

            # 2. Столкновения тел по импульсу + упругость из LawDB
            ids = list(dream.instances.keys())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    ia, ib = ids[i], ids[j]
                    if ia in self.static_ids and ib in self.static_ids: continue
                    if init_sup.get(ia) == ib or init_sup.get(ib) == ia: continue
                    a, b = dream.instances[ia], dream.instances[ib]
                    if np.all(np.abs(a.coords - b.coords) - (a.half_extents + b.half_extents) <= 0.0):
                        rel_v = float(np.linalg.norm(a.velocity - b.velocity))
                        pk = (min(ia, ib), max(ia, ib))
                        if rel_v > 0.25 and pk not in hit_pairs:
                            hit_pairs.add(pk)
                            e_ab = 0.5 * (self._prop(a.blueprint_id, "restitution", 0.4) + self._prop(b.blueprint_id, "restitution", 0.4))
                            events.append({"t": t_cur, "event": "IMPACT", "a": self.id_to_name[ia], "b": self.id_to_name[ib], "speed": round(rel_v, 2)})
                            if ia not in self.static_ids and ib not in self.static_ids:
                                ma, mb = max(0.05, a.mass), max(0.05, b.mass)
                                va_n = (ma * a.velocity + mb * b.velocity + mb * e_ab * (b.velocity - a.velocity)) / (ma + mb)
                                vb_n = (ma * a.velocity + mb * b.velocity + ma * e_ab * (a.velocity - b.velocity)) / (ma + mb)
                                a.velocity, b.velocity = va_n, vb_n
                            for x_id, x_o in ((ia, a), (ib, b)):
                                brk_x = self._prop(x_o.blueprint_id, "break_speed", 999.0)
                                if rel_v >= brk_x and x_id not in broken_set:
                                    broken_set.add(x_id); x_o.state_code = 0
                                    events.append({"t": t_cur, "event": "SHATTERED", "object": self.id_to_name[x_id], "hit_speed": round(rel_v, 2)})

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "events": events,
            "final_state": {self.id_to_name[i]: {"coords": o.coords.round(3).tolist(), "intact": (o.state_code != 0)}
                            for i, o in dream.instances.items()},
        }
