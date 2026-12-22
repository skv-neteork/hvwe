"""Experimental and legacy convenience wrappers moved off RightHemisphere public facade."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..core import HierarchicalVectorWorldEngine
from ..loop import InferenceLoop
from ..controller import CognitiveController
from ..mental_canvas import MentalCanvas
from ..contracts import SensoryPulse, PolarUncertainty
from ..dynamometer import VirtualDynamometer
from ..spatial_fit import check_aperture_passage, pack_objects_in_container
from ..voxel_assembly import VoxelAssemblySolver
from ..kinematics import MechanismSolver
from ..hippocampus_map import TopologicalHippocampus
from ..mental_workspace import MentalWorkspace
from ..callosum import CallosumBus, P0_AUTONOMOUS, P1_INTERRUPT, P2_MANDATORY, P3_DESIRABLE
from ..property_memory import PropertyMemory

class ExperimentalFacadeMixin:
    def reset_working_scene(self, new_space_id: Optional[int] = None) -> dict:
        """Мгновенно очищает 3D-декорации старой сцены из ОЗУ Подкорки, сохраняя выученные Blueprints и законы."""
        removed = 0
        for iid in list(self.core.instances.keys()):
            if iid != self.self_id:
                del self.core.instances[iid]
                removed += 1
        self.core.ext_refs = {k: v for k, v in self.core.ext_refs.items() if v == self.self_id}
        self._ema_vels.clear()
        self._prev_visible_refs.clear()
        self.peak_speeds.clear()
        self.episode_roster.clear()
        self.observed_labels.clear()
        self.lod_levels.clear()
        self.important_iids.clear()
        self.neural_field.alive[:] = False
        self.neural_field.last_resonances.clear()
        if hasattr(self, "_static_ticks"):
            self._static_ticks.clear()
        self.loop.tracks.clear()
        self.dynamometer.reset_scene()
        self.ctrl.causal.reset_scene()
        self.ctrl.social.reset_episode()
        if new_space_id is not None:
            self.current_space_id = int(new_space_id)
        else:
            self.current_space_id += 1
        self.hippocampus.record_dwell(self.current_space_id, ticks=1)
        me = self.core.instances[self.self_id]
        me.space_id = self.current_space_id
        me.children_ids.clear()
        if hasattr(self.core, "spaces"):
            for sp_obj in self.core.spaces.values():
                for attr in ("instance_ids", "instances", "members", "children"):
                    if hasattr(sp_obj, attr) and isinstance(getattr(sp_obj, attr), (set, dict, list)):
                        getattr(sp_obj, attr).clear()
            if self.current_space_id in self.core.spaces and hasattr(self.core.spaces[self.current_space_id], "instance_ids"):
                self.core.spaces[self.current_space_id].instance_ids.add(self.self_id)
        for idx_attr in ("spatial_grid", "grid", "_grid", "space_members"):
            if hasattr(self.core, idx_attr) and isinstance(getattr(self.core, idx_attr), dict):
                getattr(self.core, idx_attr).clear()
        return {"cleared_objects": removed, "new_space_id": self.current_space_id}

    def mark_important(self, iid: Optional[int] = None, bp_id: Optional[int] = None):
        """Помечает предмет/прототип как важный для жизни робота (прогружается в LOD 2 внутри рабочего радиуса)."""
        if iid is not None:
            self.important_iids.add(int(iid))
        if bp_id is not None:
            self.neural_field.important_bps.add(int(bp_id))

    def attach_cortex(self, llm=None, **kw):
        """Подключить кору (Callosum v2). llm=None -> только доска и рефлексы; StubLLM/OpenAICompatLLM -> L2 асинхронно."""
        from ..callosum_v2 import Callosum
        kw.setdefault("hippocampus", self.hippocampus)
        kw.setdefault("canvas", self.canvas)
        kw.setdefault("physics_map", self.physics_map)
        self.cortex = Callosum(llm=llm, **kw)
        return self.cortex

    def enrich_object(self, ref: int, props: Dict[str, Any], cls: Optional[str] = None, lod: str = "L1") -> Dict[str, Any]:
        """Лениво добавить/обновить свойства объекта по ref (нулевой оверхед на незнакомых объектах)."""
        r = int(ref)
        if props:
            slot = self.object_properties.setdefault(r, {})
            slot.update(props)
            eff_cls = cls
            if eff_cls is None:
                iid = self.core.ext_refs.get((4, r))
                if iid is not None and iid in self.observed_labels:
                    eff_cls = self.observed_labels[iid]
                elif self.scene_monitor is not None and r in self.scene_monitor.baseline:
                    eff_cls = str(self.scene_monitor.baseline[r].get("label", "unknown"))
                else:
                    eff_cls = "unknown"
            if self.property_memory is not None:
                for k, v in props.items():
                    self.property_memory.teach_instance(str(r), eff_cls, str(k), v, lod=lod)
            if self.scene_monitor is not None and hasattr(self.scene_monitor, "enrich_object"):
                self.scene_monitor.enrich_object(r, props, cls=eff_cls, lod=lod, _sync_memory=False)
        return dict(self.object_properties.get(r, {}))

    def get_object_properties(self, ref: int) -> Dict[str, Any]:
        """Вернуть словарь свойств объекта (пустой {}, если объект ещё не обогащался)."""
        r = int(ref)
        if self.scene_monitor is not None and hasattr(self.scene_monitor, "get_object_properties"):
            mon_props = self.scene_monitor.get_object_properties(r)
            if mon_props:
                return mon_props
        return dict(self.object_properties.get(r, {}))

    def get_imagination_tool_schema() -> dict:
        """Готовая OpenAI/Qwen Tool-схема, чтобы любая LLM сама посылала задания на мысленный эксперимент."""
        return {
            "type": "function",
            "function": {
                "name": "run_mental_experiment",
                "description": "Simulates physical outcome (3D Newton-Coulomb mechanics, friction, tipping, shattering) in Right Hemisphere before acting in reality.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "actions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "do": {"type": "string", "enum": ["push", "move_to", "remove"]},
                                    "target": {"type": "string", "description": "Object ID like '#2' or name"},
                                    "vel": {"type": "array", "items": {"type": "number"}, "description": "[vx, vy, vz] m/s for push"},
                                    "pos": {"type": "array", "items": {"type": "number"}, "description": "[x, y, z] m for move_to"}
                                },
                                "required": ["do", "target"]
                            }
                        },
                        "duration_sec": {"type": "number", "default": 0.8}
                    },
                    "required": ["actions"]
                }
            }
        }

    def simulate_door_or_hinge(self, hinge_pos: tuple, length: float, height: float = 2.0, thick: float = 0.06,
                               start_deg: float = 0.0, target_deg: float = 90.0) -> dict:
        obs = [{'name': f'#{i}', 'pos': o.coords, 'half_extents': o.half_extents}
               for i, o in self.core.instances.items() if i != self.self_id and getattr(o, 'vis_state', 0) != 3]
        return MechanismSolver.simulate_hinge(hinge_pos, length, height, thick, start_deg, target_deg, obs)

    def check_spill_risk(self, vel_prev: tuple, vel_curr: tuple, dt: Optional[float] = None, fill_ratio: float = 0.85) -> dict:
        return MechanismSolver.check_fluid_spill(np.asarray(vel_prev, np.float32), np.asarray(vel_curr, np.float32), dt or self.dt, fill_ratio)

    def plan_safe_detour(self, goal_xz: tuple, start_xz: Optional[tuple] = None, safety_margin: float = 0.45) -> dict:
        me = self.core.instances[self.self_id]
        s_xz = start_xz if start_xz is not None else (float(me.coords[0]), float(me.coords[2]))
        obs = [{'name': f'#{i}', 'pos': o.coords, 'half_extents': o.half_extents}
               for i, o in self.core.instances.items() if i != self.self_id and getattr(o, 'vis_state', 0) != 3 and not getattr(o, 'is_lod_part', False)]
        return self.hippocampus.plan_local_detour(s_xz, goal_xz, obs, safety_margin=safety_margin)

    def solve_complex_assembly(self, host_voxels: np.ndarray, piece_voxels: np.ndarray,
                               start_pos: tuple, goal_pos: tuple, prefer_gpu: bool = True) -> dict:
        return VoxelAssemblySolver.solve_insertion(host_voxels, piece_voxels, start_pos, goal_pos, prefer_gpu=prefer_gpu)

    def imagine_route(self, route_nodes: List[dict], cargo_size: Optional[tuple] = None,
                      cargo_parts: Optional[List[dict]] = None, cargo_mass_kg: float = 0.0,
                      voxel_step_m: float = 0.16, notify_cortex: bool = True) -> dict:
        """Единая мысленная прокрутка маршрута или 3D-проноса объекта (использует VoxelAssemblySolver + spatial_fit + PlacePhysics)."""
        res = self.workspace.imagine_route_walk(
            route_nodes=route_nodes, cargo_size=cargo_size, cargo_parts=cargo_parts,
            cargo_mass_kg=cargo_mass_kg, voxel_step_m=voxel_step_m,
        )
        if notify_cortex and not res["feasible"] and self.cortex is not None:
            self.cortex.bb.alert("mental_route_bottlenecks", bottlenecks=res["bottlenecks"])
            self.cortex.surprise_report("mental_workspace", "clear_route", res["bottlenecks"])
        return res

    def solve_passage(self, obj_size_or_iid, gap_wh: tuple, allow_tilt: bool = True) -> dict:
        parts = None
        if isinstance(obj_size_or_iid, int) and obj_size_or_iid in self.core.instances:
            inst = self.core.instances[obj_size_or_iid]
            sz = tuple(float(v) for v in (inst.half_extents * 2.0))
            bp = self.core.blueprints.get(inst.blueprint_id)
            parts = bp.part_schema if bp is not None else None
        else:
            sz = tuple(float(v) for v in obj_size_or_iid)
        return check_aperture_passage(sz, gap_wh, allow_tilt=allow_tilt, part_schema=parts)

    def solve_container_packing(self, container_whd: tuple, items: List[dict]) -> dict:
        return pack_objects_in_container(container_whd, items)

    def solve_safe_push(self, target_name: str, goal_x: float, duration_sec: float = 0.9,
                        name_map: Optional[Dict[int, str]] = None) -> dict:
        lo, hi = 0.05, 4.50
        best = {'found': False, 'vx': 0.0, 'predicted_x': None, 'error_m': 999.0}
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            sim = self.imagine_current([{'do': 'push', 'target': target_name, 'vel': [mid, 0.0, 0.0]}],
                                       duration_sec=duration_sec, name_map=name_map)
            bad = any(e['event'] in ('FELL_FROM_SUPPORT', 'SHATTERED') for e in sim['events'])
            f_blk = sim.get('final_state', sim.get('objects', {}))
            vp = f_blk.get(target_name, {})
            x_end = float(vp.get('coords', vp.get('pos', [0.0]))[0] if isinstance(vp, dict) else vp[0])
            if bad or x_end > goal_x: hi = mid
            else: lo = mid
            if not bad and abs(x_end - goal_x) < best['error_m']:
                best = {'found': True, 'vx': round(mid, 3), 'predicted_x': round(x_end, 3), 'error_m': round(abs(x_end - goal_x), 4)}
        return best

    def step_hyper_reflex(self, target_iid: int, dt: float = 0.002, roi_shift_xz: Optional[tuple] = None) -> dict:
        """Экстренный 500-1000 Гц контур ('замедление времени'): ведёт 3D-вектор угрозы без нейросетей, корректируя по ROI-потоку."""
        inst = self.core.instances.get(target_iid)
        if inst is None:
            return {'mode': 'TARGET_LOST'}
        step_dt = float(dt)
        # 1. Если пришёл сверхбыстрый сдвиг из окна ROI Optical Flow (0.2 мс), уточняем скорость на лету!
        if roi_shift_xz is not None:
            dx, dz = float(roi_shift_xz[0]), float(roi_shift_xz[1])
            inst.velocity[0] = 0.6 * inst.velocity[0] + 0.4 * (dx / max(1e-5, step_dt))
            inst.velocity[2] = 0.6 * inst.velocity[2] + 0.4 * (dz / max(1e-5, step_dt))
        # 2. Интегрируем 3D-вектор угрозы на микрошаге dt (например 0.002 с = 500 Гц)
        inst.coords = (inst.coords + inst.velocity * step_dt).astype(np.float32)
        me = self.core.instances[self.self_id]
        rel = inst.coords - me.coords
        dist = float(np.hypot(rel[0], rel[2]))
        closing = -float(rel[0] * inst.velocity[0] + rel[2] * inst.velocity[2]) / max(1e-4, dist)
        ttc = dist / closing if closing > 0.1 else 99.0
        # 3. Мгновенный спинной вектор уклонения перпендикулярно курсу снаряда!
        dodge_vec = [0.0, 0.0]
        if ttc < 0.25:
            v_norm = float(np.hypot(inst.velocity[0], inst.velocity[2])) + 1e-5
            nx, nz = -float(inst.velocity[2]) / v_norm, float(inst.velocity[0]) / v_norm
            side = 1.0 if (rel[0] * nx + rel[2] * nz) <= 0 else -1.0
            dodge_vec = [round(nx * side * 3.5, 3), round(nz * side * 3.5, 3)]
            me.velocity[0] = dodge_vec[0]
            me.velocity[2] = dodge_vec[1]
            me.coords[0] += me.velocity[0] * step_dt
            me.coords[2] += me.velocity[2] * step_dt
        self.tick += 1
        return {'mode': 'SYMPATHETIC_HYPER_REFLEX', 'ttc_ms': round(ttc * 1000.0, 1), 'turn_profile_90deg': bool(ttc < 0.12), 'dodge_vel_xz': dodge_vec, 'target_xz': [round(float(inst.coords[0]), 3), round(float(inst.coords[2]), 3)]}

    def predict_blind_step(self, dt: Optional[float] = None, pixel_diff_score: float = 0.0) -> dict:
        last_mode = (self.last_decision or {}).get('mode', '')
        has_threat = len((self.last_forecast or {}).get('upcoming_events', [])) > 0
        if last_mode == 'SPINAL_REFLEX' or has_threat:
            self._adrenaline_ticks = 12
        if getattr(self, '_adrenaline_ticks', 0) > 0:
            self._adrenaline_ticks -= 1
            self._blind_streak = 0
            return {'mode': 'WAKE_EYES_REQUIRED', 'reason': 'ADRENALINE_FULL_FPS', 'adrenaline_left': self._adrenaline_ticks}
        if pixel_diff_score > 0.14 or getattr(self, '_blind_streak', 0) >= 2:
            self._blind_streak = 0
            return {'mode': 'WAKE_EYES_REQUIRED', 'reason': 'SURPRISE_OR_KEYFRAME'}
        self._blind_streak = getattr(self, '_blind_streak', 0) + 1
        step_dt = float(dt or self.dt)
        for iid, inst in self.core.instances.items():
            if iid != self.self_id and float(np.linalg.norm(np.clip(inst.velocity, -500.0, 500.0))) >= 0.05:
                inst.coords = (inst.coords + inst.velocity * step_dt).astype(np.float32)
        self.tick += 1
        return {'mode': 'VECTOR_EXTRAPOLATED', 'blind_streak': self._blind_streak}

    def imagine_current(self, actions: List[dict], duration_sec: float = 0.8,
                        static_iids: Optional[set] = None, name_map: Optional[Dict[int, str]] = None) -> dict:
        """
        Клонирует ТЕКУЩУЮ живую 3D-сцену Подкорки (вместе со всеми выученными законами трения/хрупкости)
        и прокручивает присланный от LLM мысленный эксперимент за ~1.5 мс без влияния на реальный мир.
        """
        static_set = set(static_iids or set())
        nmap = dict(name_map or {})
        scene_objs = []
        # Сначала добавляем неподвижные опоры (столы/полки), затем подвижные тела на них
        ordered = sorted(
            [inst for iid, inst in self.core.instances.items()
             if iid != self.self_id and not getattr(inst, "is_lod_part", False) and getattr(inst, "vis_state", 0) != 3],
            key=lambda o: (0 if (o.id in static_set or o.mass >= 40.0) else 1, float(o.coords[1]))
        )
        for inst in ordered:
            tag = nmap.get(inst.id, f"#{inst.id}")
            is_st = (inst.id in static_set) or (inst.mass >= 40.0 and float(np.linalg.norm(inst.velocity)) < 0.05)
            scene_objs.append({
                "name": tag,
                "blueprint_id": inst.blueprint_id,
                "pos": inst.coords.tolist(),
                "size": (inst.half_extents * 2.0).tolist(),
                "mass": float(inst.mass),
                "static": bool(is_st),
            })
        return self.imagine(scene_objs, actions, duration_sec=duration_sec)

    def imagine(self, objects: List[dict], actions: List[dict], duration_sec: float = 1.0) -> dict:
        self.canvas.spawn_scene(objects)
        return self.canvas.act_and_simulate(actions, duration_sec=duration_sec)

    def filter_command(self, target_id: int, urgency: float = 0.5, critical_override: bool = False, action_name: str = 'INTERACT') -> dict:
        res = self.ctrl.limbic.check_command_veto(
            self.self_id, target_id=target_id, urgency=urgency, critical_override=critical_override
        )
        inst = self.core.instances.get(target_id)
        if inst is not None:
            lbl = self.observed_labels.get(target_id, f'bp_{inst.blueprint_id}')
            f9 = tuple(self.core.extract_feature_9d(inst).tolist())
            self.neural_field.record_action_outcome(
                lbl, action_name, succeeded=(not res.get('veto', False)),
                fail_reason=str(res.get('reason', '')) if res.get('veto') else '',
                bp_id=inst.blueprint_id, feat_9d=f9,
            )
        return res

    def set_goal(self, goal_pos: Optional[List[float]] = None, target_id: Optional[int] = None,
                 risk_budget: float = 0.0, label: str = "STRATEGIC_GOAL", note: str = "") -> dict:
        """Принимает стратегическую цель и волевой бюджет риска (0.0..1.0) от Коры (LLM)."""
        return self.ctrl.set_strategic_goal(
            goal_pos=goal_pos, target_id=target_id, risk_budget=risk_budget,
            label=label, tick=self.tick, note=note,
        )

    def load_route_corridor(self, goal_space_id: int, radius_hops: int = 1) -> list:
        """Подгружает в ОЗУ только коридор маршрута от текущей локации до цели."""
        path = self.hippocampus.load_route_corridor(self.current_space_id, int(goal_space_id), radius_hops=radius_hops)
        ctx_bps = self.hippocampus.get_active_context_blueprints()
        if ctx_bps and hasattr(self.core, "sync_context_blueprints"):
            self.core.sync_context_blueprints(ctx_bps, max_hot_bps=96)
        return path

    def clear_goal(self):
        self.ctrl.clear_strategic_goal()

