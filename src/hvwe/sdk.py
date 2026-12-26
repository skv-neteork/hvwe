import hashlib
import numpy as np
from typing import Any, Dict, List, Optional, Union
from .core import HierarchicalVectorWorldEngine
from .loop import InferenceLoop
from .controller import CognitiveController
from .mental_canvas import MentalCanvas
from .contracts import SensoryPulse, PolarUncertainty
from .dynamometer import VirtualDynamometer
from .spatial_fit import check_aperture_passage, pack_objects_in_container
from .voxel_assembly import VoxelAssemblySolver
from .kinematics import MechanismSolver
from .hippocampus_map import TopologicalHippocampus
from .experimental.neural_field import NeuralField
from .experimental.cortical_memory import CorticalPairMemory
from .mental_workspace import MentalWorkspace
from .callosum import CallosumBus, P0_AUTONOMOUS, P1_INTERRUPT, P2_MANDATORY, P3_DESIRABLE
from .property_memory import PropertyMemory
from .world_history import WorldDBConfig, WorldHistory
from .geometry_mode import GeometryMode
from .deep_sleep import DeepSleepConsolidator, EpisodeData
from .bayesian_sleep import BayesianSleepCalibrator, ContextCalibration, load_calibrations
from .room_topology import segment_rooms_from_structure

import logging as _logging
_log = _logging.getLogger(__name__)

class RightHemisphere:
    """
    Чистое ядро Правого полушария HVWE v7.7.0a4 (зависимости: только numpy + sqlite3).
    Принимает стандартизированные SensoryPulse от любых подключаемых адаптеров (зрение, слух, текст).
    """
    def __init__(self, memory_path: str = ":memory:", vector_dim: int = 512,
                 dt: float = 0.05, horizon_steps: int = 5, lightweight: bool = False,
                 geometry_mode: Union[str, GeometryMode] = "spatial_3d"):
        self.dt = dt
        self.vector_dim = vector_dim
        self.lightweight = bool(lightweight)
        self.geometry_mode = (
            geometry_mode
            if isinstance(geometry_mode, GeometryMode)
            else GeometryMode(str(geometry_mode).strip().lower())
        )
        self.db_config = WorldDBConfig()
        self.property_memory = PropertyMemory(
            db_path=memory_path,
            auto_commit=self.db_config.auto_commit_properties,
        )
        self._shared_conn = self.property_memory.conn
        self.world_history = WorldHistory(self._shared_conn, config=self.db_config)
        self.deep_sleep = DeepSleepConsolidator(
            self._shared_conn,
            property_memory=self.property_memory,
            world_history=self.world_history,
        )
        self.bayesian_sleep = BayesianSleepCalibrator(sleep_config=self.deep_sleep.config)
        self.last_room_topology: Optional[dict] = None
        self.core = HierarchicalVectorWorldEngine(db_path=memory_path, conn=self._shared_conn)
        self.loop = InferenceLoop(self.core, dt=dt, db_path=memory_path, conn=self._shared_conn)
        self.ctrl = CognitiveController(
            self.core, self.loop, bridge=None,
            horizon_steps=horizon_steps, dt=dt, db_path=memory_path, conn=self._shared_conn
        )
        self.canvas = MentalCanvas(self.core, self.loop.laws, bridge=None, dt=0.02)
        self.tick = int(self.core.tick_counter)
        self.last_forecast: Optional[dict] = None
        self.last_decision: Optional[dict] = None
        self.last_covariances: Dict[int, np.ndarray] = {}
        self.callosum = CallosumBus()
        self.dynamometer = VirtualDynamometer(self.core, self.loop.laws)
        self.current_space_id: int = 1
        self._max_space_id: int = 1
        self.hippocampus = TopologicalHippocampus(db_path=memory_path, conn=self._shared_conn)
        from .physics_map import PlacePhysics
        self.physics_map = PlacePhysics(self.hippocampus.db)   # разреженно: записи только там, где физика отличается от умолчания
        self.observed_labels: Dict[int, str] = {}
        self._prev_visible_refs: set = set()
        self._cut_pending = None
        self.peak_speeds: Dict[int, float] = {}
        self._ema_vels: Dict[tuple, np.ndarray] = {}
        self.episode_roster: Dict[int, dict] = {}
        self.neural_field = NeuralField()
        self.cortical_memory = CorticalPairMemory(db_path=memory_path, in_dim=vector_dim, conn=self._shared_conn)
        self.neural_field.attach_cortical(self.cortical_memory)
        self.workspace = MentalWorkspace(self)
        self.ctrl.limbic.neural_field = self.neural_field
        self.lod_levels: Dict[int, int] = {}
        self.important_iids: set = set()
        self.work_radius_m: float = 3.0
        self.cortex = None            # Callosum v2 (подключаемая кора), см. attach_cortex()
        self.scene_monitor = None
        self.object_properties: Dict[int, Dict[str, Any]] = {}     # Mode-1 (знакомое место) 2-of-3 PersistenceGate + LLM-дельта
        self._surprise_streak: Dict[int, int] = {}
        self._bg_nf_cache = {"focus_iids": [], "resonances": [], "hazards": [], "attached": [], "ms": 0.0}
        self._bg_nf_last_tick = -999

        existing_self = self.core.ext_refs.get((99, 9999))
        if existing_self is not None and existing_self in self.core.instances:
            self.self_id = existing_self
            self.current_space_id = int(self.core.instances[self.self_id].space_id)
            self._max_space_id = max(1, self.current_space_id)
        else:
            s_vec = np.zeros(vector_dim, dtype=np.float32)
            s_vec[0] = 1.0
            res = self.core.commit(list(({
                "pulse_id": 1, "timestamp": 0, "source_type_id": 99, "external_ref": 9999,
                "confidence": 1.0, "space_id": 1, "essence_vector": s_vec.tolist(),
                "local_coords": list((0.0, 0.0, 0.2)), "state_code": 1,
            },)))
            self.self_id = next(iter(res["created"]))["instance_id"]
        self.core.instances[self.self_id].is_agent = True
        self._restore_persisted_world_state()

    def _concept_vec(self, name: str) -> np.ndarray:
        v = np.zeros(self.vector_dim, dtype=np.float32)
        digest = hashlib.blake2b(name.strip().lower().encode("utf-8"), digest_size=8, person=b"hvwe_concept_v1").digest()
        h = int.from_bytes(digest, "little", signed=False)
        v[1 + (h % max(1, self.vector_dim - 1))] = 1.0
        return v





























    def _step_auto_lod(self):
        """
        Стриминг деталей мира в ОЗУ конкретного робота:
          - Уровень 1 (Габарит-препятствие «не столкнуться / не споткнуться»): все фоновые предметы комнаты и улицы
            (стены, шкафы, стоящие машины сбоку), даже если они близко -> хранятся как 1 коробка, дочерние узлы ВЫГРУЖЕНЫ из ОЗУ!
          - Уровень 2 (Детальный — part_schema в ОЗУ): раскрывается ТОЛЬКО внутри рабочего радиуса self.work_radius_m
            И ТОЛЬКО для реально нужных объектов: текущая цель, помеченные важные вещи быта, сюрприз/резонанс опасности,
            незнакомый новый объект (пока изучается < 8 тактов) или объект на курсе столкновения.
        """
        me = self.core.instances.get(self.self_id)
        if me is None:
            return
        goal_tid = (self.ctrl.active_goal or {}).get("target_id") if hasattr(self.ctrl, "active_goal") else None
        surprises = getattr(self, "_last_surprises", {}) or {}
        res_iids = set()
        for r in getattr(self.neural_field, "last_resonances", ()):
            if r.get("outcome") == "HAZARD":
                res_iids.add(r["a"]); res_iids.add(r["b"])

        me_v = me.velocity
        me_sp = float(np.hypot(me_v[0], me_v[2]))
        self.lod_levels = {}

        for iid, inst in list(self.core.instances.items()):
            if iid == self.self_id or getattr(inst, "is_lod_part", False) or getattr(inst, "vis_state", 0) == 3:
                continue

            bp = self.core.blueprints.get(inst.blueprint_id)
            while bp is not None and not bp.part_schema and getattr(bp, "parent_bp_id", None):
                bp = self.core.blueprints.get(bp.parent_bp_id)
            if bp is not None and bp.part_schema:
                self.core.blueprints[inst.blueprint_id].part_schema = list(bp.part_schema)

            rel = inst.coords - me.coords
            d = max(1e-3, float(np.linalg.norm(rel)))
            in_work_radius = d <= max(self.work_radius_m, 1.8)
            beyond_hysteresis = d > max(self.work_radius_m * 1.35, 2.8)

            # Находится ли объект прямо в узком коридоре по курсу движения робота (чтобы не споткнуться / открыть проход)
            in_walk_corridor = False
            if me_sp > 0.35 and d < 3.5:
                fwd = float(rel[0] * me_v[0] + rel[2] * me_v[2]) / me_sp
                lat = abs(float(rel[0] * (-me_v[2]) + rel[2] * me_v[0]) / me_sp)
                r_xz = float(np.hypot(inst.half_extents[0], inst.half_extents[2]))
                in_walk_corridor = (0.0 < fwd < 3.0) and (lat <= r_xz + 0.45)

            static_t = getattr(self, "_static_ticks", {}).get(iid, 0)
            is_novel = (bp is None or bp.evidence < 30.0) and static_t < 8
            is_important = (
                (goal_tid is not None and iid == int(goal_tid))
                or (iid in self.important_iids)
                or (inst.blueprint_id in self.neural_field.important_bps)
                or (iid in res_iids)
                or (float(surprises.get(iid, 0.0)) > 4.5 and static_t < 3)
                or is_novel
                or in_walk_corridor
            )

            want_detail = in_work_radius and is_important
            self.lod_levels[iid] = 2 if want_detail else 1

            if bp is None or not bp.part_schema:
                continue

            if want_detail and not inst.lod_expanded:
                self.core.expand_lod(iid)
            elif inst.lod_expanded and (beyond_hysteresis or not is_important):
                self.core.collapse_lod(iid)
            elif inst.lod_expanded:
                for idx, cid in enumerate(sorted(inst.children_ids)):
                    if cid in self.core.instances and idx < len(bp.part_schema):
                        raw_off = np.asarray(bp.part_schema[idx].get("offset", (0.0, 0.0, 0.0)), dtype=np.float32)
                        rot_off = self.core.rotate_offset_by_velocity(raw_off, inst.velocity)
                        self.core.instances[cid].coords = (inst.coords + rot_off).astype(np.float32)
                        self.core.instances[cid].velocity = inst.velocity.copy()

    def step(self, *args, **kwargs):
        if not hasattr(self, '_static_ticks'):
            self._static_ticks = {}
        for _iid, _inst in self.core.instances.items():
            if float(np.linalg.norm(np.clip(_inst.velocity, -500.0, 500.0))) < 0.05:
                self._static_ticks[_iid] = self._static_ticks.get(_iid, 0) + 1
            else:
                self._static_ticks[_iid] = 0
        self.ctrl.foresight._static_ticks = self._static_ticks
        out = self._raw_step(*args, **kwargs)
        # Естественное трение опоры для тела наблюдателя SELF (чтобы импульсы уклонения не разгоняли SELF до бесконечности!)
        _me_inst = self.core.instances.get(self.self_id)
        if _me_inst is not None:
            _me_inst.velocity = (np.clip(_me_inst.velocity, -15.0, 15.0) * 0.70).astype(np.float32)
            _me_inst.coords = np.clip(_me_inst.coords, -1e4, 1e4).astype(np.float32)
        # Мгновенно схлопываем LOD у объектов, ушедших из прямого поля зрения (vis_state != VIS_VISIBLE=1)
        for _iid, _inst in list(self.core.instances.items()):
            if getattr(_inst, 'lod_expanded', False) and getattr(_inst, 'vis_state', 1) != 1:
                self.core.collapse_lod(_iid)
        if self.tick % 16 == 0:
            for _dead_id in [k for k, v in list(self.core.instances.items())
                             if k != self.self_id and (getattr(v, 'vis_state', 0) == 3
                             or (getattr(v, 'is_lod_part', False) and getattr(v, 'parent_id', None) not in self.core.instances))]:
                if _dead_id not in self.core.instances:
                    continue
                if getattr(self.core.instances[_dead_id], 'lod_expanded', False):
                    self.core.collapse_lod(_dead_id)
                _bref = getattr(self.core.instances[_dead_id], 'bound_ref', None)
                if _bref in self.core.ext_refs and self.core.ext_refs[_bref] == _dead_id:
                    del self.core.ext_refs[_bref]
                self.core.instances.pop(_dead_id, None)
        self._step_auto_lod()
        if self.scene_monitor is not None:
            _step_pulses = args[0] if args else kwargs.get("pulses", ())
            out["scene_delta"] = self.scene_monitor.observe_step(self, out, _step_pulses or (), self.tick)
        if self.cortex is not None:
            out["cortex"] = self.cortex.reflex(self._cortex_tick, out)   # L1 рефлекс: синхронно, LLM не вызывается
        return out


    def attach_familiar_monitor(self, baseline_objects=None, lightweight: Optional[bool] = None, **kw):
        """Подключить Mode-1 монитор знакомой сцены (2-из-3 PersistenceGate + компактная LLM-дельта)."""
        from .anomaly_gate import FamiliarSceneMonitor
        if lightweight is not None:
            self.lightweight = bool(lightweight)
        kw.setdefault("property_memory", self.property_memory)
        mon = FamiliarSceneMonitor(**kw)
        if baseline_objects is not None:
            mon.load_baseline(baseline_objects)
        for ref, props in self.object_properties.items():
            if props:
                mon.enrich_object(ref, props)
        self.scene_monitor = mon
        return mon


    def get_effective_properties(self, ref: Any, cls: Optional[str] = None, max_lod: str = "L2") -> Dict[str, Any]:
        """Возвращает эффективные свойства объекта (Blueprint + Instance override) с ортогональным фильтром LOD."""
        eff_cls = cls
        if eff_cls is None:
            try:
                r = int(ref)
                iid = self.core.ext_refs.get((4, r))
                if iid is not None and iid in self.observed_labels:
                    eff_cls = self.observed_labels[iid]
                elif self.scene_monitor is not None and r in self.scene_monitor.baseline:
                    eff_cls = str(self.scene_monitor.baseline[r].get("label", "unknown"))
            except (TypeError, ValueError):
                pass
        return self.property_memory.get_effective_properties(str(ref), eff_cls or "unknown", max_lod=max_lod)


    def _cortex_tick(self, out: dict) -> dict:
        """Каждый тик: обновить общую доску (L1), при сильном/упорном сюрпризе послать INSPECT (L2, без блокировки), забрать готовые ответы."""
        cc, bb = self.cortex, self.cortex.bb
        sig = {int(k): float(v) for k, v in (out.get("surprises") or {}).items()}
        for iid, v in sig.items():
            inst = self.core.instances.get(iid)
            if inst is None:
                continue
            name = self.observed_labels.get(iid, f"obj{iid}")
            bb.set_object(name, iid=iid, pos=[float(x) for x in inst.coords], vel=[float(x) for x in inst.velocity])
            self._surprise_streak[iid] = self._surprise_streak.get(iid, 0) + 1 if v > 3.0 else 0
        sent = []
        for iid, v in sig.items():
            inst = self.core.instances.get(iid)
            if inst is None or v <= 3.0:
                continue
            name = self.observed_labels.get(iid, f"obj{iid}")
            card = {"expected": "по модели мира", "observed": {"surprise_sigma": round(v, 2), "pos": [round(float(x), 3) for x in inst.coords],
                    "vel": [round(float(x), 3) for x in inst.velocity]}, "tried": []}
            fut = cc.inspect(name, card, salience=min(1.0, v / 10.0), uncertainty=0.5, surprise_streak=self._surprise_streak.get(iid, 0))
            if fut is not None:
                sent.append(name)
        applied = cc.poll()
        return {"inspect_sent": sent, "applied": [getattr(a, "id", None) or (a.get("route") if isinstance(a, dict) else None) for a in applied],
                "pending": len(cc.pending), "L1_calls": cc.stats["L1_calls"]}

    def reset_working_scene(self, new_space_id: Optional[int] = None) -> dict:
        """Clear transient working-scene RAM and switch the active space.

        Learned blueprints, laws, PropertyMemory, and persisted labels stay in SQLite.
        `eyes_runner.py` and `_do_scene_cut` both call this; the returned dict is the
        SCENE_CUT payload (`old_space_id`, `new_space_id`, ...).
        """
        old_space_id = int(self.current_space_id)
        try:
            self._persist_instance_labels()
        except Exception:
            _log.debug("Не удалось сохранить подписи перед reset_working_scene", exc_info=True)
        try:
            self.property_memory.flush()
        except Exception:
            _log.debug("Не удалось flush PropertyMemory перед reset_working_scene", exc_info=True)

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
        self._surprise_streak.clear()
        self._cut_pending = None
        if hasattr(self, "_static_ticks"):
            self._static_ticks.clear()

        nf = getattr(self, "neural_field", None)
        if nf is not None:
            if hasattr(nf, "alive"):
                nf.alive[:] = False
            if hasattr(nf, "last_resonances"):
                nf.last_resonances.clear()

        if getattr(self, "loop", None) is not None and hasattr(self.loop, "tracks"):
            self.loop.tracks.clear()
        if getattr(self, "dynamometer", None) is not None and hasattr(self.dynamometer, "reset_scene"):
            self.dynamometer.reset_scene()
        ctrl = getattr(self, "ctrl", None)
        if ctrl is not None:
            if hasattr(getattr(ctrl, "causal", None), "reset_scene"):
                ctrl.causal.reset_scene()
            if hasattr(getattr(ctrl, "social", None), "reset_episode"):
                ctrl.social.reset_episode()

        if new_space_id is not None:
            self.current_space_id = int(new_space_id)
        else:
            self.current_space_id = int(self.current_space_id) + 1
        self._max_space_id = max(int(getattr(self, "_max_space_id", 1)), int(self.current_space_id))

        if getattr(self, "hippocampus", None) is not None:
            self.hippocampus.record_dwell(self.current_space_id, ticks=1)

        me = self.core.instances.get(self.self_id)
        if me is not None:
            me.space_id = self.current_space_id
            if hasattr(me, "children_ids"):
                me.children_ids.clear()

        if hasattr(self.core, "spaces"):
            for sp_obj in self.core.spaces.values():
                for attr in ("instance_ids", "instances", "members", "children"):
                    bag = getattr(sp_obj, attr, None)
                    if isinstance(bag, (set, dict, list)):
                        bag.clear()
            space = self.core.spaces.get(self.current_space_id)
            if space is not None and hasattr(space, "instance_ids"):
                space.instance_ids.add(self.self_id)
        for idx_attr in ("spatial_grid", "grid", "_grid", "space_members"):
            bag = getattr(self.core, idx_attr, None)
            if isinstance(bag, dict):
                bag.clear()

        self.workspace = MentalWorkspace(self)
        return {
            "cleared_objects": int(removed),
            "old_space_id": int(old_space_id),
            "new_space_id": int(self.current_space_id),
        }

    def _do_scene_cut(self, prev_ess, prev_bps, pulses) -> bool:
        _new_ess = [p.essence_vector for p in (pulses or []) if not isinstance(p, dict) and getattr(p, 'essence_vector', None) is not None]
        _cid, _rec = self.hippocampus.register_or_recognize_place(self.current_space_id, prev_ess, prev_bps, _new_ess, self._max_space_id + 1)
        if not _rec: self._max_space_id = max(self._max_space_id, _cid)
        cut_info = self.reset_working_scene(new_space_id=_cid)
        cut_info['recognized_known_room'] = _rec
        self.callosum.emit(P2_MANDATORY, "SCENE_CUT", cut_info, self.tick)
        return True

    def _detect_scene_cut_step(self, pulses: Optional[List[Union[SensoryPulse, dict]]]) -> bool:
        _pl = list(pulses or [])
        _key = lambda i, p: ((p.get("source_type_id", 4) if isinstance(p, dict) else p.source_type_id),
                             (p.get("external_ref", i) if isinstance(p, dict) else p.external_ref))
        _pred = lambda p: 0 if isinstance(p, dict) else int(getattr(p, "predicted", 0))
        curr_refs = {_key(i, p) for i, p in enumerate(_pl, 1) if _pred(p) == 0}
        explained = {_key(i, p) for i, p in enumerate(_pl, 1) if _pred(p) == 2}
        scene_cut_detected = False
        _pend = getattr(self, "_cut_pending", None)
        if _pend is not None:
            back = len(_pend["refs"] & (curr_refs | explained)) / float(len(_pend["refs"]))
            if back > 0.25:
                self._cut_pending = None
                self.false_cuts_cancelled = getattr(self, "false_cuts_cancelled", 0) + 1
            else:
                _pend["wait"] -= 1
                if _pend["wait"] <= 0:
                    self._cut_pending = None
                    scene_cut_detected = self._do_scene_cut(_pend["ess"], _pend["bps"], pulses)
        elif len(self._prev_visible_refs) >= 2 and len(curr_refs) >= 1:
            overlap = len(self._prev_visible_refs & (curr_refs | explained)) / float(len(self._prev_visible_refs))
            if overlap <= 0.25 and (curr_refs - self._prev_visible_refs):
                _prev_ess = [o.essence for i, o in self.core.instances.items() if i != self.self_id and not getattr(o, 'is_lod_part', False)]
                _prev_bps = [o.blueprint_id for i, o in self.core.instances.items() if i != self.self_id and not getattr(o, 'is_lod_part', False)]
                wait = int(getattr(self, "scene_cut_confirm_ticks", 0))
                if wait <= 0:
                    scene_cut_detected = self._do_scene_cut(_prev_ess, _prev_bps, pulses)
                else:
                    self._cut_pending = {"refs": set(self._prev_visible_refs), "wait": wait, "ess": _prev_ess, "bps": _prev_bps}
        if curr_refs and getattr(self, "_cut_pending", None) is None:
            self._prev_visible_refs = curr_refs | explained
        return scene_cut_detected

    def _build_step_observations(
        self, pulses: Optional[List[Union[SensoryPulse, dict]]], me: Any, ego_yaw_rad: float
    ) -> List[dict]:
        obs = []
        self.last_covariances.clear()
        for idx, item in enumerate(pulses or list(), start=1):
            if isinstance(item, dict):
                sp = SensoryPulse(
                    source_type_id=int(item.get("source_type_id", 4)),
                    external_ref=int(item.get("external_ref", idx)),
                    timestamp=float(item.get("timestamp", self.tick)),
                    coords=np.asarray(item["local_coords"], dtype=np.float32),
                    velocity=np.asarray(item["observed_velocity"], dtype=np.float32) if "observed_velocity" in item else None,
                    essence_vector=np.asarray(item["essence_vector"], dtype=np.float32) if "essence_vector" in item else None,
                    confidence=float(item.get("confidence", 0.90)),
                    frame_id=str(item.get("frame_id", "ego")),
                    modality=str(item.get("modality", "vision")),
                    space_id=int(item.get("space_id", 1)),
                    name=item.get("name"),
                )
            else:
                sp = item

            if self.geometry_mode == GeometryMode.SEMANTIC_2D:
                w_coords = np.asarray(sp.coords, dtype=np.float32).reshape(3)
                cov_xyz = np.eye(3, dtype=np.float32) * 0.01
            else:
                w_coords, cov_xyz = sp.to_world_coords_and_cov(ego_pos=me.coords, ego_yaw_rad=ego_yaw_rad)
            eff_sigma = float(np.sqrt(np.trace(cov_xyz) / 3.0))
            if sp.essence_vector is not None and len(sp.essence_vector) == self.vector_dim:
                ess = np.asarray(sp.essence_vector, dtype=np.float32)
            else:
                if sp.essence_vector is not None and len(sp.essence_vector) >= 3 and sp.props is None:
                    _p8 = np.full(8, np.nan, dtype=np.float32)
                    _p8[:3] = np.clip(np.asarray(sp.essence_vector[:3], dtype=np.float32), 0.0, 1.0)
                    sp.props = _p8
                ess = self._concept_vec(sp.name or f"obj_{sp.external_ref}")

            p_dict = {
                "pulse_id": sp.pulse_id or (self.tick * 100 + idx),
                "timestamp": int(self.tick),
                "source_type_id": sp.source_type_id,
                "external_ref": sp.external_ref,
                "confidence": sp.confidence,
                "space_id": self.current_space_id,
                "essence_vector": ess.tolist(),
                "local_coords": w_coords.tolist(),
                "state_code": sp.state_code,
            }
            if sp.velocity is not None:
                v_raw = np.asarray(sp.velocity, dtype=np.float32)
                v_key = (sp.source_type_id, sp.external_ref)
                v_prev = self._ema_vels.get(v_key)
                is_vert_bounce = (
                    v_prev is not None and (
                        (float(v_prev[1]) < -0.8 and float(v_raw[1]) > 0.2)
                        or (float(v_prev[1]) > 0.8 and float(v_raw[1]) < -0.2)
                    )
                )
                jump_xz = float(np.hypot(v_raw[0] - v_prev[0], v_raw[2] - v_prev[2])) if v_prev is not None else 0.0
                if v_prev is not None and (jump_xz > 9.0 or (not is_vert_bounce and float(np.linalg.norm(v_raw - v_prev)) > 9.0)):
                    v_clean = 0.85 * v_prev + 0.15 * (v_raw * (9.0 / float(np.linalg.norm(v_raw) + 1e-6)))
                elif v_prev is not None:
                    v_clean = 0.60 * v_prev + 0.40 * v_raw
                    if is_vert_bounce:
                        v_clean[1] = float(v_raw[1])
                else:
                    v_clean = v_raw.copy()
                self._ema_vels[v_key] = v_clean
                p_dict["observed_velocity"] = v_clean.tolist()
            if sp.half_extents is not None:
                p_dict["half_extents"] = np.asarray(sp.half_extents, dtype=np.float32).tolist()
            if sp.mass is not None:
                p_dict["mass"] = float(sp.mass)
            if sp.blueprint_id is not None:
                p_dict["blueprint_id"] = int(sp.blueprint_id)

            iid = self.core.ext_refs.get((sp.source_type_id, sp.external_ref))
            obs.append({"iid": iid, "pulse": p_dict, "sigma": eff_sigma, "collision": False, "cov_xyz": cov_xyz, "props": sp.props, "is_agent": sp.is_agent, "raw_name": sp.name})
        return obs

    def _process_loop_outcomes(self, obs: List[dict], loop_res: dict, me: Any):
        visible_iids = set()
        instant_l1: Dict[int, str] = {}
        forked_bps = []
        surprises_raw = loop_res["surprises"]
        s_items = surprises_raw.items() if isinstance(surprises_raw, dict) else []
        for s_iid, s_val in s_items:
            s_err = float(s_val) * float(self.loop.sigma)
            if s_err > 0.0:
                nbp = self.core.observe_prediction_error_and_fork(int(s_iid), s_err)
                if nbp is not None:
                    forked_bps.append({"iid": int(s_iid), "new_bp_id": nbp, "error_m": round(s_err, 2)})
                    self.callosum.emit(P2_MANDATORY, "PROTOTYPE_FORKED_3SIGMA", forked_bps[-1], self.tick)

        for o in obs:
            key = (o["pulse"]["source_type_id"], o["pulse"]["external_ref"])
            iid = self.core.ext_refs.get(key)
            if iid is not None and iid in self.core.instances:
                visible_iids.add(iid)
                self.last_covariances[iid] = o["cov_xyz"]
                inst = self.core.instances[iid]
                if o.get("props") is not None:
                    inst.props = o["props"]
                if o.get("is_agent") is not None:
                    inst.is_agent = bool(o["is_agent"])
                if o.get("raw_name"):
                    self.observed_labels[iid] = str(o["raw_name"])
                bp = self.core.blueprints.get(inst.blueprint_id)
                if bp is not None:
                    hm = self.core.match_habit_state(iid)
                    if hm["matched"] and hm["action"]:
                        instant_l1[iid] = hm["action"]
                        prio = P1_INTERRUPT if hm["urgent"] else P0_AUTONOMOUS
                        self.callosum.emit(prio, "STATE_HABIT_TRIGGERED", {"iid": iid, "state": hm["state_code"], "action": hm["action"]}, self.tick)
                    elif hm["unhandled"]:
                        self.callosum.emit(P2_MANDATORY, "UNHANDLED_OBJECT_STATE", {"iid": iid, "bp_id": bp.id, "feature_9d": hm["feature_9d"]}, self.tick)
                    else:
                        l1_e = bp.l1_actions.get(inst.state_code)
                        if l1_e is not None:
                            instant_l1[iid] = l1_e["action"]
                            if l1_e.get("status") == 2:
                                self.callosum.emit(P0_AUTONOMOUS, "L1_FAST_ACTION", {"iid": iid, "action": l1_e["action"]}, self.tick)
                        elif bp.evidence < 30.0:
                            self.callosum.request_async_identify(iid, bp.id, self.tick, inst.coords.round(2).tolist())

        self._persist_instance_labels()

        for _iid, _o in self.core.instances.items():
            if _iid in visible_iids and _iid != self.self_id and _o.parent_id in (0, None) and not getattr(_o, 'is_lod_part', False):
                spd_now = float(np.linalg.norm(_o.velocity))
                pk = max(self.peak_speeds.get(_iid, 0.0), spd_now)
                self.peak_speeds[_iid] = pk
                prev_r = self.episode_roster.get(_iid)
                p_copy = _o.props.copy() if not np.isnan(_o.props[0]) else (prev_r["props"] if prev_r else _o.props.copy())
                self.episode_roster[_iid] = {
                    "iid": _iid, "bp_id": _o.blueprint_id, "state_code": _o.state_code,
                    "coords": _o.coords.copy(), "cur_v": spd_now, "max_v": pk,
                    "props": p_copy, "last_seen_tick": self.tick,
                }

        me_p = me.coords
        stage2_iids, stage1_iids = set(), set()
        surp_map = loop_res.get("surprises") or {}
        st_ticks = getattr(self, "_static_ticks", {})
        for iid in visible_iids:
            inst = self.core.instances.get(iid)
            if inst is None or iid == self.self_id:
                continue
            p_arr = inst.props
            has_chem_or_frag = False
            if p_arr is not None and len(p_arr) >= 7:
                f_vals = [0.0 if (x is None or np.isnan(x)) else float(x) for x in p_arr[4:7]]
                has_chem_or_frag = max(f_vals) >= 0.45
            is_still_bg = (not inst.is_agent) and (st_ticks.get(iid, 0) >= 4) and (not has_chem_or_frag)
            if is_still_bg:
                stage1_iids.add(iid)
                continue
            d_me = float(np.linalg.norm(inst.coords - me_p))
            v_sp = float(np.linalg.norm(inst.velocity))
            if inst.is_agent or float(surp_map.get(iid, 0.0)) > 2.5 or d_me < 8.0 or v_sp > 0.8 or has_chem_or_frag:
                stage2_iids.add(iid)
            else:
                stage1_iids.add(iid)

        return visible_iids, instant_l1, forked_bps, stage2_iids, st_ticks

    def _run_heavy_step_pipeline(self, visible_iids: set, stage2_iids: set, loop_res: dict, st_ticks: dict):
        surp_map = loop_res.get("surprises") or {}
        heavy_iids = stage2_iids if len(visible_iids) > 16 else visible_iids
        dyn_events = self.dynamometer.observe_tick(heavy_iids, self.dt) if heavy_iids else []
        causal_events = self.ctrl.causal.step(self.tick) if (len(visible_iids) <= 64 or stage2_iids) else []
        social_rels = self.ctrl.social.detect_relations(space=self.ctrl.space, tick=self.tick) if (len(visible_iids) <= 64) else []
        for sr in social_rels:
            if sr.get("type") in ("TRAJECTORY_ATTRACTOR", "COLLECTIVE_SHIFT"):
                self.callosum.emit(P2_MANDATORY, sr["type"], sr, self.tick)
        world_ev = self.ctrl.space.step_world_permanence(heavy_iids, tick=self.tick) if heavy_iids else []
        if heavy_iids:
            ac = {i: self.core.instances[i].coords.copy() for i in heavy_iids}
            av = {i: self.core.instances[i].velocity.copy() for i in heavy_iids}
            self.ctrl.foresight.reconcile_and_learn(self.tick, ac, av)

        nf_interval = max(1, int(round(1.0 / max(self.dt, 1e-3))))
        if len(visible_iids) <= 32 or (self.tick - self._bg_nf_last_tick) >= nf_interval or stage2_iids:
            nf_res = self.neural_field.step_from_core(self.core, self.observed_labels, self.self_id, dt=self.dt)
            if nf_res.get("hazards") or len(visible_iids) <= 32:
                self._bg_nf_cache = nf_res
                self._bg_nf_last_tick = self.tick
        else:
            nf_res = self._bg_nf_cache
        self._last_surprises = loop_res.get('surprises', {})
        for _ch_id, _p_id in nf_res['attached']:
            if _ch_id in self.core.instances and _p_id in self.core.instances:
                setattr(self.core.instances[_ch_id], 'carried_by', _p_id)
        for _hz in nf_res['hazards']:
            self.callosum.emit(P1_INTERRUPT, 'RESONANCE_HAZARD', _hz, self.tick)

        _cort_items = []
        for _ciid in list(stage2_iids)[:12]:
            _cinst = self.core.instances.get(_ciid)
            if _cinst is None:
                continue
            _clbl = self.observed_labels.get(_ciid, f"bp_{_cinst.blueprint_id}")
            _csp = float(np.linalg.norm(_cinst.velocity))
            self.cortical_memory.update_behavioral_vec(
                _clbl, mass=float(_cinst.mass), speed=_csp,
                is_agent=bool(_cinst.is_agent), static_ticks=st_ticks.get(_ciid, 0),
                props=_cinst.props,
            )
            _v64 = self.cortical_memory.build_hybrid_64(_clbl, _cinst.essence)
            _cort_items.append({
                "iid": _ciid, "bp_id": _cinst.blueprint_id, "label": _clbl,
                "v64": _v64, "coords": _cinst.coords,
                "is_agent": bool(_cinst.is_agent),
                "surprise": float(surp_map.get(_ciid, 0.0)),
                "innate": 1.0 if any(_ciid in (h.get("a"), h.get("b")) for h in nf_res.get("hazards", ())) else 0.0,
                "hazard_flag": bool(_cinst.props is not None and len(_cinst.props) >= 7 and max(0.0 if np.isnan(x) else float(x) for x in _cinst.props[4:7]) >= 0.45),
            })
        cortical_routing = self.cortical_memory.route_focus(_cort_items) if _cort_items else {"threat_physics": [], "social_utility": [], "novelty_sleep": []}
        act_ids = [i for i in self.core.instances if i != self.self_id and self.core.instances[i].vis_state != 3]
        self.last_decision = self.ctrl.step_hierarchy(tick=self.tick, self_id=self.self_id, active_ids=act_ids)
        self.last_forecast = self.ctrl.last_forecast
        mode = self.last_decision.get("mode", "")
        if self.last_decision.get("goal_blocked"):
            _gtid = (self.last_decision.get("goal") or {}).get("target_id")
            _glbl = self.observed_labels.get(_gtid, str((self.last_decision.get("goal") or {}).get("label", "goal")))
            self.neural_field.record_action_outcome(_glbl, str(mode or "APPROACH"), succeeded=False, fail_reason="GOAL_BLOCKED_BY_HAZARD")
            self.callosum.emit(P2_MANDATORY, "GOAL_BLOCKED_BY_HAZARD", {
                "goal": self.last_decision.get("goal", {}).get("label"),
                "threat_level": self.last_decision.get("threat_level"),
                "risk_budget": self.last_decision.get("risk_budget"),
                "blocked_by": mode,
            }, self.tick)
        if mode in ("SPINAL_REFLEX", "PREVENTIVE_DODGE"):
            self.callosum.emit(P1_INTERRUPT, mode, {"action": self.last_decision.get("action")}, self.tick)
        elif mode in ("DRIVE_HELP_ALLY", "DRIVE_SEEK_ENERGY_OR_SLEEP"):
            self.callosum.emit(P2_MANDATORY, mode, {"reason": str(self.last_decision.get("dominant_drive"))}, self.tick)
        elif mode.startswith("DRIVE_"):
            self.callosum.emit(P3_DESIRABLE, mode, {"reason": str(self.last_decision.get("dominant_drive"))}, self.tick)
        return act_ids, dyn_events, causal_events, social_rels, world_ev, nf_res, cortical_routing

    def _raw_step(self, pulses: Optional[List[Union[SensoryPulse, dict]]] = None,
             dt: Optional[float] = None, ego_yaw_rad: float = 0.0) -> dict:
        """
        Принимает список SensoryPulse от любых адаптеров (vision / audio / text).
        Переводит сферическую и декартову ошибку в Sigma_xyz (ego -> world) и обновляет 3D-мир.
        """
        if dt is not None:
            self.dt = dt
            self.loop.dt = dt
        self.tick += 1
        self.core.tick_counter = self.tick
        me = self.core.instances[self.self_id]
        me.coords[1] = 0.0
        me.velocity[1] = 0.0

        scene_cut_detected = self._detect_scene_cut_step(pulses)
        obs = self._build_step_observations(pulses, me, ego_yaw_rad)
        self.property_memory.flush()
        loop_res = self.loop.step(obs)
        visible_iids, instant_l1, forked_bps, stage2_iids, st_ticks = self._process_loop_outcomes(obs, loop_res, me)

        if self.lightweight:
            self._last_surprises = loop_res.get("surprises", {})
            act_ids = [i for i in self.core.instances if i != self.self_id and self.core.instances[i].vis_state != 3]
            dyn_events, causal_events, social_rels, world_ev = [], [], [], []
            nf_res = {"focus_iids": [], "resonances": [], "hazards": [], "attached": [], "ms": 0.0}
            cortical_routing = {"threat_physics": [], "social_utility": [], "novelty_sleep": []}
            self.last_decision = {"mode": "LIGHTWEIGHT", "action": "OBSERVE", "threat_level": 0.0}
            self.last_forecast = None
        elif self.geometry_mode == GeometryMode.SEMANTIC_2D:
            self._last_surprises = loop_res.get("surprises", {})
            act_ids = [i for i in self.core.instances if i != self.self_id and self.core.instances[i].vis_state != 3]
            dyn_events, causal_events, social_rels, world_ev = [], [], [], []
            nf_res = self.neural_field.step_from_core(self.core, self.observed_labels, self.self_id, dt=self.dt)
            _cort_items = []
            for _ciid in list(visible_iids)[:12]:
                _cinst = self.core.instances.get(_ciid)
                if _cinst is None:
                    continue
                _clbl = self.observed_labels.get(_ciid, f"bp_{_cinst.blueprint_id}")
                self.cortical_memory.update_behavioral_vec(
                    _clbl, mass=float(_cinst.mass), speed=0.0,
                    is_agent=bool(_cinst.is_agent), static_ticks=st_ticks.get(_ciid, 0),
                    props=_cinst.props,
                )
                _cort_items.append({
                    "iid": _ciid, "bp_id": _cinst.blueprint_id, "label": _clbl,
                    "v64": self.cortical_memory.build_hybrid_64(_clbl, _cinst.essence),
                    "coords": _cinst.coords, "is_agent": bool(_cinst.is_agent),
                    "surprise": float(self._last_surprises.get(_ciid, 0.0)), "innate": 0.0, "hazard_flag": False,
                })
            cortical_routing = self.cortical_memory.route_focus(_cort_items) if _cort_items else {"threat_physics": [], "social_utility": [], "novelty_sleep": []}
            self.last_decision = {"mode": "SEMANTIC_2D", "action": "OBSERVE", "threat_level": 0.0}
            self.last_forecast = None
        else:
            act_ids, dyn_events, causal_events, social_rels, world_ev, nf_res, cortical_routing = (
                self._run_heavy_step_pipeline(visible_iids, stage2_iids, loop_res, st_ticks)
            )

        if scene_cut_detected or forked_bps or world_ev or (obs and self.tick == 1):
            snap_objs = {}
            for _oid in visible_iids:
                _inst = self.core.instances.get(_oid)
                if _inst is not None and _oid != self.self_id:
                    snap_objs[str(_oid)] = {
                        "label": self.observed_labels.get(_oid, f"bp_{_inst.blueprint_id}"),
                        "xyz": [round(float(x), 4) for x in _inst.coords],
                    }
            if snap_objs:
                self.world_history.record_commit(
                    scene_id=f"space_{self.current_space_id}",
                    delta={"updated": snap_objs} if self.tick > 1 and not scene_cut_detected else {"snapshot": snap_objs},
                    summary=f"tick={self.tick} cut={scene_cut_detected} events={len(world_ev)}",
                )
        self.property_memory.flush()
        return {
            "tick": self.tick,
            "decision": self.last_decision,
            "instant_l1": instant_l1,
            "world_events": world_ev,
            "surprises": loop_res["surprises"],
            "active_objects": len(act_ids),
            "scene_cut": scene_cut_detected,
            "dynamometer": dyn_events,
            "causal_events": causal_events,
            "forked_prototypes": forked_bps,
            "social_relations": social_rels,
            "neural_field": nf_res,
            "lod_levels": dict(self.lod_levels),
            "cortical_routing": cortical_routing,
        }








    def _get_workspace(self) -> MentalWorkspace:
        if getattr(self, "workspace", None) is None:
            self.workspace = MentalWorkspace(self)
        return self.workspace

    def load_scene_graph_to_workspace(
        self,
        scene_graph_or_objects,
        space_id: Optional[int] = None,
        scale_m: Union[float, str, None] = None,
    ) -> dict:
        """Загружает реальный 3D scene_graph.json в MentalWorkspace с автопробросом PropertyMemory и physics_map."""
        if self.geometry_mode == GeometryMode.SEMANTIC_2D:
            raise RuntimeError("MentalWorkspace.load_scene_graph is disabled in semantic_2d mode")
        ws = self._get_workspace()
        sid = int(space_id) if space_id is not None else int(self.current_space_id)
        meta = ws.load_scene_graph(
            scene_graph_or_objects,
            property_memory=self.property_memory,
            physics_map=self.physics_map,
            space_id=sid,
            scale_m=scale_m,
        )
        self.current_space_id = int(sid)
        self._persist_loaded_scene(meta, space_id=sid)
        self._bind_scene_labels_to_instances()
        return self._record_scene_load_commit(meta, space_id=sid)

    def imagine_walk_in_scene(
        self,
        start_xyz,
        goal_xyz,
        scene_graph=None,
        agent_radius_m: float = 0.25,
        agent_height_m: Optional[float] = None,
        space_id: Optional[int] = None,
        scale_m: Union[float, str, None] = 1.0,
        grid_step_m: Optional[float] = None,
        allow_push_movable: bool = True,
        slope_deg: float = 0.0,
        cargo_mass_kg: float = 0.0,
        notify_cortex: bool = False,
    ) -> dict:
        """Мысленный проход от start_xyz до goal_xyz по реальной 3D-сцене (работает и в lightweight=True без torch)."""
        if self.geometry_mode == GeometryMode.SEMANTIC_2D:
            raise RuntimeError("MentalWorkspace.imagine_route is disabled in semantic_2d mode")
        ws = self._get_workspace()
        sid = int(space_id) if space_id is not None else int(self.current_space_id)
        if scene_graph is not None:
            self.load_scene_graph_to_workspace(scene_graph, space_id=sid, scale_m=scale_m)
        elif not ws._scene_objects:
            self._restore_persisted_scene(space_id=sid)
        res = ws.imagine_route_walk(
            start_xyz=start_xyz,
            goal_xyz=goal_xyz,
            agent_radius_m=agent_radius_m,
            agent_height_m=agent_height_m,
            grid_step_m=grid_step_m,
            allow_push_movable=allow_push_movable,
            space_id=sid,
            slope_deg=slope_deg,
            cargo_mass_kg=cargo_mass_kg,
        )
        if notify_cortex and not res["feasible"] and self.cortex is not None:
            self.cortex.bb.alert("mental_route_bottlenecks", bottlenecks=res["bottlenecks"])
            self.cortex.surprise_report("mental_workspace", "clear_route", res["bottlenecks"])
        return res

    def imagine_carry_in_scene(
        self,
        obj_size,
        start_xyz,
        goal_xyz,
        scene_graph=None,
        space_id: Optional[int] = None,
        scale_m: Union[float, str, None] = 1.0,
        allow_tilt: bool = True,
        allow_push_movable: bool = True,
        grid_step_m: Optional[float] = None,
        slope_deg: float = 0.0,
        cargo_mass_kg: float = 0.0,
        notify_cortex: bool = False,
    ) -> dict:
        """Мысленный перенос 3D-объекта [dx, dy, dz] от start_xyz до goal_xyz по реальной 3D-сцене (без torch)."""
        if self.geometry_mode == GeometryMode.SEMANTIC_2D:
            raise RuntimeError("MentalWorkspace.imagine_carry is disabled in semantic_2d mode")
        ws = self._get_workspace()
        sid = int(space_id) if space_id is not None else int(self.current_space_id)
        if scene_graph is not None:
            self.load_scene_graph_to_workspace(scene_graph, space_id=sid, scale_m=scale_m)
        elif not ws._scene_objects:
            self._restore_persisted_scene(space_id=sid)
        res = ws.imagine_carry_3d(
            obj_size=obj_size,
            start_xyz=start_xyz,
            goal_xyz=goal_xyz,
            allow_tilt=allow_tilt,
            allow_push_movable=allow_push_movable,
            grid_step_m=grid_step_m,
            space_id=sid,
            slope_deg=slope_deg,
            cargo_mass_kg=cargo_mass_kg,
        )
        if notify_cortex and not res["can_pass"] and self.cortex is not None:
            self.cortex.bb.alert("mental_route_bottlenecks", bottlenecks=res["bottlenecks"])
            self.cortex.surprise_report("mental_workspace", "clear_route", res["bottlenecks"])
        return res








    def sleep_consolidate(self, cloud_ask_fn=None, strategist=None, episodes=None) -> dict:
        replay_stats = self.ctrl.foresight.hippocampal_replay(law_db=self.loop.laws, dt=self.dt)
        pruned = self.ctrl.predictor.prune_noise(current_tick=self.tick) + self.neural_field.prune_synaptic_noise()
        purged = self.ctrl.space.gc_lost_instances(current_tick=self.tick, ttl_ticks=50)
        ctx_bps = self.hippocampus.get_active_context_blueprints()
        self.core.sync_context_blueprints(ctx_bps, max_hot_bps=96)
        self.neural_field.evict_cold_features(set(self.core.blueprints.keys()))
        llm_sleep = self.neural_field.consolidate_with_cloud_llm(cloud_ask_fn, core=self.core)
        for _pol in (llm_sleep or {}).get("safety_policies", ()):
            if isinstance(_pol, str) and _pol.strip():
                self.cortical_memory.add_policy(_pol)
        cortical_batch_reviewed = 0
        if strategist is not None and hasattr(strategist, "review_sleep_batch"):
            _batch = self.cortical_memory.get_sleep_batch(max_items=5, min_streak=3)
            if _batch:
                _verdicts = strategist.review_sleep_batch(_batch) or []
                for _v in _verdicts:
                    _i = int(_v.get("idx", -1))
                    if 0 <= _i < len(_batch):
                        _c = _batch[_i]
                        _out = float(_v.get("outcome", 0.0))
                        if abs(_out) >= 0.2:
                            self.cortical_memory.record_experience(
                                _c["pair_key"][0], _c["va"],
                                _c["pair_key"][1], _c["vb"],
                                outcome=_out,
                            )
                        if _v.get("policy"):
                            self.cortical_memory.add_policy(_v["policy"])
                        cortical_batch_reviewed += 1
                self.cortical_memory._novel_queue = [
                    c for c in self.cortical_memory._novel_queue if c not in _batch
                ]
        cortical_replayed = self.cortical_memory.sleep_homeostasis()
        self.property_memory.flush()
        self.core.save_now()
        self.property_memory.flush()
        self.world_history.prune(
            delta_ttl_sec=self.db_config.delta_ttl_sec,
            max_commits_per_scene=self.db_config.max_commits_per_scene,
        )
        self.property_memory.prune_stale(ttl_sec=self.db_config.unconfirmed_ttl_sec)
        deep_sleep_res = None
        bayesian_sleep_res = None
        room_topology_res = None
        if episodes is not None:
            if isinstance(episodes, EpisodeData):
                ep_list = [episodes]
                deep_sleep_res = self.deep_sleep.consolidate_episode(episodes).to_dict()
            else:
                ep_list = list(episodes)
                deep_sleep_res = self.deep_sleep.consolidate_episodes(ep_list).to_dict()
            if len(ep_list) >= 2:
                bayesian_sleep_res = self.bayesian_sleep.calibrate_and_gate(
                    ep_list, self.world_history.conn
                ).to_dict()
            if ep_list:
                sid = int(ep_list[-1].space_id)
                room_topology_res = self.get_rooms(space_id=sid)
                self.last_room_topology = room_topology_res
        return {"replay": replay_stats, "pruned_noise_rules": pruned, "purged_ram_objects": len(purged),
                "active_rules": len(self.ctrl.predictor.rules), "ram_objects": len(self.core.instances),
                "cloud_sleep_refinement": llm_sleep, "cortical_replayed": cortical_replayed,
                "cortical_batch_reviewed": cortical_batch_reviewed, "deep_sleep": deep_sleep_res,
                "bayesian_sleep": bayesian_sleep_res, "room_topology": room_topology_res}

    def get_sensor_calibration(
        self,
        space_id: Optional[int] = None,
        geometry_mode: Optional[str] = None,
    ) -> ContextCalibration:
        """Return the active hierarchical (delta_xyz, sigma_m) calibration from SQLite."""
        sid = int(self.current_space_id if space_id is None else space_id)
        mode = str(geometry_mode if geometry_mode is not None else self.geometry_mode.value)
        cals = load_calibrations(self.world_history.conn)
        return self.bayesian_sleep.lookup_calibration(cals, mode, sid)

    def get_rooms(self, space_id: Optional[int] = None) -> dict:
        """Return persistent topological rooms, portals, shared walls, and stairways from SQLite."""
        sid = int(self.current_space_id if space_id is None else space_id)
        rooms = self.deep_sleep.get_rooms(sid)
        edges = self.deep_sleep.get_room_edges(sid)
        portals = [e for e in edges if e["edge_kind"] == "portal"]
        shared_walls = [e for e in edges if e["edge_kind"] == "shared_wall"]
        stairways = [e for e in edges if e["edge_kind"] == "stairway"]
        return {
            "space_id": sid,
            "n_rooms": len(rooms),
            "rooms": [r.to_dict() for r in rooms],
            "portals": portals,
            "shared_walls": shared_walls,
            "stairways": stairways,
        }

    def rename_room(self, room_id: str, name: str) -> bool:
        """Assign a persistent human/semantic name to a room (preserved across future sleeps)."""
        return self.deep_sleep.rename_room(room_id, name)

    def query_room(self, name_or_id: str, space_id: Optional[int] = None) -> dict:
        """Return a compact LLM-ready summary of one room (landmarks + adjacent portals/walls/stairs)."""
        sid = None if space_id is None else int(space_id)
        rm = self.deep_sleep.resolve_room(name_or_id, space_id=sid)
        if rm is None:
            return {"found": False, "query": str(name_or_id)}
        lms = self.deep_sleep.get_landmarks(space_id=rm.space_id, room_id=rm.room_id)
        edges = [
            e for e in self.deep_sleep.get_room_edges(rm.space_id)
            if e["room_a"] == rm.room_id or e["room_b"] == rm.room_id
        ]
        return {
            "found": True,
            "room": rm.to_dict(),
            "landmarks": [
                {
                    "landmark_id": lm.landmark_id,
                    "label": lm.label,
                    "xyz": [round(float(x), 3) for x in lm.xyz],
                    "permanence": lm.permanence,
                    "status": lm.status,
                }
                for lm in lms
            ],
            "edges": edges,
        }

    def what_changed_in_room(
        self,
        name_or_id: str,
        space_id: Optional[int] = None,
        limit_episodes: int = 5,
    ) -> dict:
        """Return a compact JSON delta of recent MOVED/NEW/MISSING anomalies in one room."""
        sid = None if space_id is None else int(space_id)
        rm = self.deep_sleep.resolve_room(name_or_id, space_id=sid)
        if rm is None:
            return {"found": False, "query": str(name_or_id), "changes": []}
        changes = self.deep_sleep.get_room_changes(
            room_id=rm.room_id, space_id=rm.space_id, limit_episodes=limit_episodes
        )
        return {
            "found": True,
            "room_id": rm.room_id,
            "name": rm.name,
            "floor_level": int(rm.floor_level),
            "n_changes": len(changes),
            "changes": changes,
        }

    def segment_rooms(
        self,
        wall_xz,
        floor_xz,
        voxel_size_m: float = 0.2,
        camera_trajectory=None,
        objects=None,
    ) -> dict:
        """Run pure-NumPy 2D geometric room, portal, and shared-wall segmentation."""
        res = segment_rooms_from_structure(
            wall_xz=wall_xz,
            floor_xz=floor_xz,
            voxel_size_m=voxel_size_m,
            camera_trajectory=camera_trajectory,
            objects=objects,
        ).to_dict()
        self.last_room_topology = res
        return res



    # ------------------------------------------------------------------
    # Шаг 2: Многокомнатные маршруты (HippocampusMap + PlacePhysics + PropertyMemory)
    # ------------------------------------------------------------------

    def register_room_from_scene_graph(
        self,
        room_name: str,
        objects,
        connected_to=None,
        physics_deviations=None,
        base_properties=None,
        space_id: Optional[int] = None,
        region: str = "default",
        zone: str = "local",
    ) -> int:
        """Регистрирует комнату в hippocampus_map (DINOv2 + объекты), physics_map и property_memory."""
        self.property_memory.flush()
        sid = self.hippocampus.register_place_from_scene_graph(
            name=room_name,
            objects=objects,
            edges=connected_to,
            space_id=space_id,
            region=region,
            zone=zone,
        )
        self._max_space_id = max(self._max_space_id, sid)

        if physics_deviations and self.physics_map is not None:
            for dev in physics_deviations:
                if "pos" in dev and len(dev["pos"]) >= 3:
                    x, z = float(dev["pos"][0]), float(dev["pos"][2])
                else:
                    x, z = float(dev.get("x", 0.0)), float(dev.get("z", 0.0))
                risk = float(dev.get("risk", 0.0))
                sal = float(dev.get("salience", 0.0))
                if risk > 0.0 or sal > 0.0:
                    self.physics_map.mark(sid, x, z, risk=risk, salience=sal)
                if "prop" in dev and "mean" in dev:
                    k = self.physics_map.key(sid, x, z)
                    self.physics_map.update(
                        k,
                        str(dev["prop"]),
                        float(dev["mean"]),
                        float(dev.get("std", 0.02)),
                        n=float(dev.get("n", 1.0)),
                    )
            self.physics_map.save()

        if self.property_memory is not None:
            for obj in (objects or ()):
                if isinstance(obj, dict) and isinstance(obj.get("properties"), dict):
                    oid = str(obj.get("obj_id", obj.get("id", obj.get("ref", ""))))
                    cls = str(obj.get("cls", obj.get("class", obj.get("label", "unknown"))))
                    for k, v in obj["properties"].items():
                        self.property_memory.teach_instance(oid, cls, str(k), v, lod="L2")
            for bp in (base_properties or ()):
                if not isinstance(bp, dict):
                    continue
                scope = str(bp.get("scope", "instance")).lower()
                cls = str(bp.get("cls", bp.get("label", "unknown")))
                key = str(bp["key"])
                val = bp["value"]
                lod = bp.get("lod", "L2")
                if scope == "blueprint":
                    self.property_memory.teach_blueprint(cls, key, val, lod=lod)
                else:
                    oid = str(bp.get("obj_id", bp.get("id", "")))
                    self.property_memory.teach_instance(oid, cls, key, val, lod=lod)
        self.property_memory.flush()
        if objects:
            self.world_history.record_commit(
                scene_id=f'space_{int(sid)}',
                delta={'snapshot': {str(o.get('id', i)): {'label': str(o.get('label', 'unknown')), 'xyz': list(o.get('xyz', o.get('pos', [0.0, 0.0, 0.0])))} for i, o in enumerate(objects)}},
                summary=f'register_room {room_name} (n={len(objects)})',
            )
        return sid

    def recognize_current_room(self, objects_or_vec, min_sim: float = 0.55) -> Optional[dict]:
        """Узнаёт текущую комнату по DINOv2-отпечаткам (или fallback) и переключает активный узел."""
        self.property_memory.flush()
        hit = self.hippocampus.recognize_place_visual(objects_or_vec, min_sim=min_sim)
        if hit is None:
            return None
        sid, name, sim = hit
        self.current_space_id = int(sid)
        self._max_space_id = max(self._max_space_id, self.current_space_id)
        if self.self_id in self.core.instances:
            self.core.instances[self.self_id].space_id = self.current_space_id
        self.hippocampus.load_chunk_around(self.current_space_id, radius_hops=1)
        return {"space_id": int(sid), "room_name": str(name), "similarity": float(sim)}

    def plan_and_prefetch_route(
        self,
        from_room,
        to_room,
        lookahead_hops: int = 2,
        goal_keys=None,
        max_lod="L2",
    ) -> dict:
        """
        Строит кратчайший маршрут, подгружает коридор в hippocampus_map (выгружая далёкие комнаты),
        подгружает физические отклонения через physics_map.preload и упреждающе подгружает L2-свойства
        объектов в ближайших lookahead_hops узлах впереди по маршруту через property_memory.prefetch_for_route.
        """
        self.property_memory.flush()
        s_id = self.hippocampus.resolve_space_id(from_room)
        g_id = self.hippocampus.resolve_space_id(to_room)
        if s_id is None or g_id is None:
            return {
                "found": False,
                "route": [],
                "route_names": [],
                "active_spaces": sorted(self.hippocampus.active_chunk_spaces),
                "lookahead_spaces": [],
                "lookahead_names": [],
                "physics_preloaded": {},
                "prefetched_objects": {},
            }

        route = self.hippocampus.find_room_route(s_id, g_id)
        if not route:
            return {
                "found": False,
                "route": [],
                "route_names": [],
                "active_spaces": sorted(self.hippocampus.active_chunk_spaces),
                "lookahead_spaces": [],
                "lookahead_names": [],
                "physics_preloaded": {},
                "prefetched_objects": {},
            }

        self.current_space_id = int(s_id)
        self.hippocampus.load_route_corridor(s_id, g_id, radius_hops=0)
        self.hippocampus.unload_distant_spaces(set(route))

        physics = self.physics_map.preload(route) if self.physics_map is not None else {}

        hops = max(0, int(lookahead_hops))
        lookahead_nodes = route[1 : 1 + hops] if len(route) > 1 else [route[0]]

        objs_to_prefetch = []
        for nid in lookahead_nodes:
            objs_to_prefetch.extend(self.hippocampus.get_room_objects(nid))

        prefetched = {}
        if self.property_memory is not None:
            self.property_memory.evict_prefetched([oid for oid, _ in objs_to_prefetch])
            if objs_to_prefetch:
                prefetched = self.property_memory.prefetch_for_route(
                    objs_to_prefetch, goal_keys=goal_keys, max_lod=max_lod
                )

        return {
            "found": True,
            "route": list(route),
            "route_names": [self.hippocampus.get_space_name(s) for s in route],
            "active_spaces": sorted(self.hippocampus.active_chunk_spaces),
            "lookahead_spaces": list(lookahead_nodes),
            "lookahead_names": [self.hippocampus.get_space_name(s) for s in lookahead_nodes],
            "physics_preloaded": physics,
            "prefetched_objects": prefetched,
        }

    def advance_route_step(
        self,
        current_room,
        route,
        lookahead_hops: int = 1,
        goal_keys=None,
        max_lod="L2",
    ) -> dict:
        """
        Шаг вдоль маршрута: сдвигает скользящее окно упреждения на следующие lookahead_hops узлов
        и освобождает пройденные далёкие узлы из ОЗУ и кеша упреждения.
        """
        self.property_memory.flush()
        cur_id = self.hippocampus.resolve_space_id(current_room)
        route_ids = [self.hippocampus.resolve_space_id(r) for r in route]
        route_ids = [r for r in route_ids if r is not None]
        if cur_id is None or cur_id not in route_ids:
            return {
                "ok": False,
                "current_space_id": cur_id,
                "current_room": str(current_room),
                "active_spaces": sorted(self.hippocampus.active_chunk_spaces),
                "unloaded_spaces": [],
                "lookahead_spaces": [],
                "lookahead_names": [],
                "physics_preloaded": {},
                "prefetched_objects": {},
                "reached_goal": False,
            }

        idx = route_ids.index(cur_id)
        self.current_space_id = int(cur_id)
        if self.self_id in self.core.instances:
            self.core.instances[self.self_id].space_id = self.current_space_id

        hops = max(0, int(lookahead_hops))
        lookahead_nodes = route_ids[idx + 1 : idx + 1 + hops]
        passed_nodes = route_ids[:idx]
        keep_spaces = {cur_id} | set(lookahead_nodes)

        self.hippocampus._hydrate(keep_spaces)
        physics = self.physics_map.preload([cur_id] + lookahead_nodes) if self.physics_map is not None else {}

        objs_to_prefetch = []
        for nid in lookahead_nodes:
            objs_to_prefetch.extend(self.hippocampus.get_room_objects(nid))
        cur_obj_ids = [oid for oid, _ in self.hippocampus.get_room_objects(cur_id)]

        prefetched = {}
        if self.property_memory is not None:
            keep_ids = set(cur_obj_ids) | {oid for oid, _ in objs_to_prefetch}
            self.property_memory.evict_prefetched(keep_ids)
            if objs_to_prefetch:
                prefetched = self.property_memory.prefetch_for_route(
                    objs_to_prefetch, goal_keys=goal_keys, max_lod=max_lod
                )

        return {
            "ok": True,
            "current_space_id": int(cur_id),
            "current_room": self.hippocampus.get_space_name(cur_id),
            "active_spaces": sorted(self.hippocampus.active_chunk_spaces),
            "unloaded_spaces": list(passed_nodes),
            "lookahead_spaces": list(lookahead_nodes),
            "lookahead_names": [self.hippocampus.get_space_name(s) for s in lookahead_nodes],
            "physics_preloaded": physics,
            "prefetched_objects": prefetched,
            "reached_goal": (idx == len(route_ids) - 1),
        }



    def _persist_loaded_scene(self, meta: dict, space_id: int = 1) -> None:
        ws = self._get_workspace()
        payload = ws.export_scene_payload()
        self.world_history.save_scene_workspace(
            space_id=int(space_id),
            payload=payload,
            scale_m=float(meta.get("scale_m", ws._scene_scale_m)),
            scale_source=str(meta.get("scale_source", getattr(ws, "_scene_scale_source", "default"))),
        )

    def _restore_persisted_scene(self, space_id: Optional[int] = None) -> bool:
        sid = int(space_id) if space_id is not None else int(self.current_space_id)
        payload = self.world_history.load_scene_workspace(sid)
        if payload is None:
            payload = self.world_history.load_scene_workspace(None)
        if not payload or not payload.get("objects"):
            return False
        ws = self._get_workspace()
        ws.restore_scene_payload(
            payload,
            property_memory=self.property_memory,
            physics_map=self.physics_map,
        )
        if payload.get("space_id") is not None:
            self.current_space_id = int(payload["space_id"])
        return True

    def _persist_instance_labels(self) -> None:
        if not self.observed_labels:
            return
        blueprints = {}
        for iid in self.observed_labels:
            inst = self.core.instances.get(int(iid))
            if inst is not None:
                blueprints[int(iid)] = int(inst.blueprint_id)
        self.world_history.save_instance_labels(self.observed_labels, blueprints=blueprints)

    def _bind_scene_labels_to_instances(self) -> None:
        ws = getattr(self, "workspace", None)
        scene_objs = list(getattr(ws, "_scene_objects", []) or [])
        if not scene_objs:
            return
        for iid, inst in self.core.instances.items():
            if iid == self.self_id or iid in self.observed_labels:
                continue
            nearest = None
            best = float("inf")
            for obj in scene_objs:
                dist = float(np.linalg.norm(np.asarray(inst.coords, dtype=np.float64) - np.asarray(obj["pos"], dtype=np.float64)))
                if dist < best:
                    best = dist
                    nearest = obj
            if nearest is not None and best <= max(0.75, 0.35 * float(np.max(nearest["size"]))):
                self.observed_labels[int(iid)] = str(nearest["label"])
        self._persist_instance_labels()

    def resolve_instance_label(self, instance_id: int) -> str:
        iid = int(instance_id)
        label = self.observed_labels.get(iid)
        if label:
            return str(label)
        inst = self.core.instances.get(iid)
        ws = getattr(self, "workspace", None)
        scene_objs = list(getattr(ws, "_scene_objects", []) or [])
        if inst is not None and scene_objs:
            nearest = None
            best = float("inf")
            for obj in scene_objs:
                dist = float(np.linalg.norm(np.asarray(inst.coords, dtype=np.float64) - np.asarray(obj["pos"], dtype=np.float64)))
                if dist < best:
                    best = dist
                    nearest = obj
            if nearest is not None and best <= max(0.75, 0.35 * float(np.max(nearest["size"]))):
                return str(nearest["label"])
        if inst is not None:
            return f"bp_{inst.blueprint_id}"
        return f"obj{iid}"

    def _restore_persisted_world_state(self) -> None:
        try:
            stored = self.world_history.load_instance_labels()
        except Exception:
            stored = {}
        for iid, label in stored.items():
            if iid in self.core.instances:
                self.observed_labels[int(iid)] = str(label)
        self._restore_persisted_scene(space_id=self.current_space_id)
        self._bind_scene_labels_to_instances()

    def _record_scene_load_commit(self, meta: dict, space_id: int = 1) -> dict:
        objs = {}
        for o in getattr(self.workspace, "_scene_objects", []):
            objs[str(o.get("id"))] = {
                "label": str(o.get("label", "unknown")),
                "xyz": [round(float(x), 4) for x in o.get("pos", [0.0, 0.0, 0.0])],
                "size": [round(float(x), 4) for x in o.get("size", [0.0, 0.0, 0.0])],
            }
        if objs:
            self.world_history.record_commit(
                scene_id=f"space_{int(space_id)}",
                delta={
                    "snapshot": objs,
                    "scale_m": meta.get("scale_m"),
                    "scale_source": meta.get("scale_source"),
                    "space_id": int(space_id),
                },
                summary=f"load_scene_graph loaded={len(objs)}",
            )
        return meta

    def diff(self, t1, t2, scene_id: Optional[str] = None) -> dict:
        """Компактная дельта изменений 3D-мира между двумя коммитами или метками времени."""
        return self.world_history.diff(t1, t2, scene_id=scene_id)

    def checkout_at(self, commit_id_or_ts, scene_id: Optional[str] = None) -> dict:
        """Восстановление неизменяемого среза 3D-карты на прошлый момент без мутации текущего состояния."""
        return self.world_history.checkout_at(commit_id_or_ts, scene_id=scene_id)

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self._persist_instance_labels()
        except Exception:
            _log.debug("Не удалось сохранить подписи объектов", exc_info=True)
        self.property_memory.flush()
        if getattr(self, "cortical_memory", None) is not None:
            try:
                self.cortical_memory.flush()
            except Exception:
                pass
        try:
            self.core.save_now()
        except Exception:
            _log.warning("save_now при закрытии не удался", exc_info=True)
            pass
        for db_owner in (self.core, self.canvas.core, self.loop.laws, self.ctrl.predictor, self.ctrl.foresight, self.ctrl.limbic, self.hippocampus):
            if hasattr(db_owner, "db") and db_owner.db is not None:
                try:
                    db_owner.db.close()
                except Exception:
                    _log.debug("Не удалось закрыть БД", exc_info=True)
                    pass
        if getattr(self, "cortical_memory", None) is not None:
            try:
                self.cortical_memory.close()
            except Exception:
                pass
        if getattr(self, "property_memory", None) is not None:
            try:
                self.property_memory.close()
            except Exception:
                pass
