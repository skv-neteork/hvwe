import math
import time
import json as _json
import sqlite3
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from .space import SpatialEngine

def json_diag_note(pred_c, true_c, err_vec, diag) -> str:
    return _json.dumps({
        "predicted": np.asarray(pred_c).round(3).tolist(),
        "actual": np.asarray(true_c).round(3).tolist(),
        "err_vec": np.asarray(err_vec).round(3).tolist(),
        "diag_kind": diag["kind"],
        "est_vec": np.asarray(diag["vec"]).round(3).tolist(),
    })

@dataclass(slots=True)
class SkillPattern:
    id: int
    anchor_essence: np.ndarray
    init_vel_dir: np.ndarray
    residual_curve: np.ndarray
    reps: int = 1
    avg_error: float = 1.0
    mastery: float = 0.05
    init_speed: float = 0.0                    # скорость, при которой учился (0 = неизвестно); поправка не переносится на движение другой скорости
    owners: set = field(default_factory=set)   # iid, на которых паттерн учился (локальное обучение)
    skill: float = 0.0                         # a8: EMA log(ошибка с поправкой / ошибка без неё); поправка применяется, только если < 0

class ForesightEngine:
    def __init__(self, core, loop, space: Optional[SpatialEngine] = None,
                 horizon_steps: int = 5, dt: float = 0.05, db_path: str = ":memory:"):
        self.core = core
        self.loop = loop
        self.space = space if space is not None else SpatialEngine(core, floor_y=0.0)
        self.horizon = horizon_steps
        self.dt = dt

        self.patterns: List[SkillPattern] = list()
        self.next_pat_id = 1
        self.echo_ring = deque(maxlen=60)
        self.episodic_memory: List[dict] = list()
        self._last_clip_tick: Dict[int, int] = {}
        self._pending_forecasts: deque = deque(maxlen=horizon_steps + 2)

        self.dual_agent = None
        self.predictor = None
        self.causal_hypotheses: Dict[tuple, dict] = {}
        self.debunked_lessons: List[dict] = list()
        self.oracle_trust: float = 1.0
        self.diagnostic_log: deque = deque(maxlen=500)
        # Локальное обучение: поправка-паттерн не «утекает» на чужие объекты, пока не освоена (mastery >= transfer_mastery).
        # Раньше любой объект с похожей сущностью (CLIP ~0.9 у всех person) и направлением скорости подхватывал чужую
        # поправку: после сюрприза у бегуна ошибка росла у всех людей/машин.
        self.local_learning: bool = True
        self.transfer_mastery: float = 0.6
        self.learning_frozen: bool = False          # сторож ошибки может заморозить обучение
        self.frozen_iids: Dict[int, float] = {}     # iid -> не учиться (снимает сторож)
        self.static_iids: set = set()               # подтверждённые якоря (статика): прогноз = стоит, обучение не идёт
        self.first_seen: Dict[int, int] = {}        # iid -> тик первого прогноза (врождённое: чужой опыт не переносится с первого взгляда)

        self.db = sqlite3.connect(db_path, timeout=30.0)
        self.db.execute('PRAGMA journal_mode=WAL;')
        self.db.execute('PRAGMA synchronous=NORMAL;')
        self._init_db()

    @staticmethod
    def _aero_mobility(inst) -> float:
        """Отношение площади сечения тела к его массе (A / m) — физическая парусность/подвижность."""
        he = inst.half_extents
        area = float(4.0 * max(0.02, he[1]) * max(0.02, 0.5 * (he[0] + he[2])))
        mass = max(0.01, float(inst.mass))
        return area / mass

    def _scale_env_vec(self, hyp: dict, inst) -> np.ndarray:
        """Масштабирует силу среды ('space') по массе и площади объекта: F_wind -> a = F/m."""
        vec = hyp["vec"]
        if hyp["scope"][0] != "space":
            return vec
        ref_mob = float(hyp.get("ref_mobility", 0.0))
        if ref_mob <= 1e-6:
            return vec
        ratio = float(np.clip(self._aero_mobility(inst) / ref_mob, 0.0, 12.0))
        # Трение покоя: если тяжёлый объект лежит на опоре и ускорение ветра ничтожно (< 0.15), он не сдвинется
        if float(np.linalg.norm(vec)) * ratio < 0.08 and float(np.linalg.norm(inst.velocity)) < 0.05:
            return np.zeros(3, dtype=np.float32)
        return (vec * ratio).astype(np.float32)

    def _init_db(self):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS episodic_clips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tick INTEGER, iid INTEGER, pred_error REAL,
                mastery REAL, reason TEXT, trajectory_blob BLOB
            );
            CREATE TABLE IF NOT EXISTS lessons_learned (
                scope_kind TEXT, scope_id INTEGER, cause_name TEXT, kind TEXT,
                vec_blob BLOB, fails INTEGER, last_tick INTEGER,
                PRIMARY KEY (scope_kind, scope_id, cause_name, kind)
            );
            CREATE TABLE IF NOT EXISTS skill_patterns (
                id INTEGER PRIMARY KEY, dim INTEGER, horizon INTEGER,
                essence_blob BLOB, vel_dir_blob BLOB, curve_blob BLOB,
                reps INTEGER, avg_error REAL, mastery REAL
            );
        """)
        self.db.commit()
        self._load_patterns()
        self._load_lessons()
    def _save_pattern(self, p: SkillPattern):
        self.db.execute(
            "INSERT OR REPLACE INTO skill_patterns VALUES (?,?,?,?,?,?,?,?,?)",
            (p.id, len(p.anchor_essence), p.residual_curve.shape[0],
             p.anchor_essence.astype(np.float32).tobytes(),
             p.init_vel_dir.astype(np.float32).tobytes(),
             p.residual_curve.astype(np.float32).tobytes(),
             int(p.reps), float(p.avg_error), float(p.mastery))
        )
        self.db.commit()

    def _load_patterns(self):
        for row in self.db.execute("SELECT * FROM skill_patterns ORDER BY id").fetchall():
            pid, dim, hor, eb, vb, cb, reps, aerr, mast = row
            if hor != self.horizon:
                continue
            self.patterns.append(SkillPattern(
                id=pid,
                anchor_essence=np.frombuffer(eb, dtype=np.float32).copy(),
                init_vel_dir=np.frombuffer(vb, dtype=np.float32).copy(),
                residual_curve=np.frombuffer(cb, dtype=np.float32).reshape(hor, 3).copy(),
                reps=int(reps), avg_error=float(aerr), mastery=float(mast)
            ))
            self.next_pat_id = max(self.next_pat_id, pid + 1)

    def snapshot_learning(self) -> dict:
        import copy
        return {"patterns": copy.deepcopy(self.patterns), "next_pat_id": self.next_pat_id}

    def restore_learning(self, snap: dict) -> None:
        import copy
        self.patterns = copy.deepcopy(snap["patterns"])
        self.next_pat_id = snap["next_pat_id"]
        self._last_clip_tick.clear()

    def _find_pattern(self, essence: np.ndarray, vel: np.ndarray, iid: Optional[int] = None) -> Optional[SkillPattern]:
        en = float(np.linalg.norm(essence))
        vn = float(float(np.linalg.norm(np.clip(vel, -500.0, 500.0))))
        if en < 1e-6 or vn < 0.2:
            return None
        e_u, v_u = essence / en, vel / vn
        best_p, best_s = None, 0.80
        for p in self.patterns:
            if (self.local_learning and iid is not None and p.owners and iid not in p.owners
                    and p.mastery < self.transfer_mastery):
                continue
            score = 0.65 * float(np.dot(e_u, p.anchor_essence)) + 0.35 * float(np.dot(v_u, p.init_vel_dir))
            if p.init_speed > 0.05:
                score *= 0.5 + 0.5 * min(vn, p.init_speed) / max(vn, p.init_speed)      # другая скорость — другое движение
            if score > best_s:
                best_s, best_p = score, p
        return best_p

    @staticmethod
    def _find_supports_vec(
        pos: np.ndarray,
        he: np.ndarray,
        space_id: np.ndarray,
        floor_lvl: float,
        eps: float = 0.08,
        query_idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Векторизованный поиск опоры: -1 = нет опоры, 0 = пол, >0 = индекс опоры в массиве."""
        from .spatial_hash import query_pairs_radius, query_ball_2d

        n = pos.shape[0]
        sup = np.full(n, -1, dtype=np.int32)
        if n == 0:
            return sup
        bots = pos[:, 1] - he[:, 1]
        on_floor = bots <= (floor_lvl + eps)
        sup[on_floor] = 0

        if query_idx is None:
            cand_idx = np.flatnonzero(~on_floor)
        else:
            cand_idx = query_idx[~on_floor[query_idx]]
        if cand_idx.size == 0 or n < 2:
            return sup

        xz = pos[:, (0, 2)]
        max_r = float(np.max(he[:, 0] + he[:, 2])) + 0.05
        if max_r <= 0.0:
            return sup
        tops = pos[:, 1] + he[:, 1]
        nbrs_list = query_ball_2d(xz, cand_idx, max_r)
        for ci, nbrs in zip(cand_idx.tolist(), nbrs_list):
            if len(nbrs) <= 1:
                continue
            bot_i = float(bots[ci])
            xi, zi, si = float(pos[ci, 0]), float(pos[ci, 2]), int(space_id[ci])
            for j in nbrs:
                if j == ci or int(space_id[j]) != si:
                    continue
                if abs(xi - float(pos[j, 0])) <= float(he[j, 0]) and abs(zi - float(pos[j, 2])) <= float(he[j, 2]):
                    if abs(bot_i - float(tops[j])) <= eps:
                        sup[ci] = j + 1  # +1 чтобы отличать индекс 0 от пола (0)
                        break
        return sup

    def _rollout_flat(
        self,
        pos0: np.ndarray,
        vel0: np.ndarray,
        he: np.ndarray,
        space_id: np.ndarray,
        bp_id: np.ndarray,
        state_code: np.ndarray,
        vis_state: np.ndarray,
        is_lod: np.ndarray,
        restitution: np.ndarray,
        iids: List[int],
        iid_to_idx: Dict[int, int],
        frozen_mask: np.ndarray,
        truly_static_mask: np.ndarray,
        elevated_idx: np.ndarray,
        g: np.ndarray,
        floor_lvl: float,
        room_bounds: Optional[dict],
        active_pats: Dict[int, SkillPattern],
        apply_extras: bool,
        detect_events: bool,
    ) -> Tuple[np.ndarray, List[dict]]:
        """Плоский NumPy + cKDTree прогон горизонта без core.fork() и O(N^2) аллокаций."""
        from .spatial_hash import query_pairs_radius, query_ball_2d

        n = pos0.shape[0]
        H = self.horizon
        dt = float(self.dt)
        pos = pos0.copy()
        vel = vel0.copy()
        traj_arr = np.empty((H, n, 3), dtype=np.float32)
        upcoming_events: List[dict] = []
        fall_logged = set()

        dyn_mask = ~truly_static_mask
        sim_mask = ~(frozen_mask | truly_static_mask)
        sim_idx = np.flatnonzero(sim_mask)
        dyn_idx = np.flatnonzero(dyn_mask)
        valid_col_mask = (state_code != 0) & (vis_state != 3) & (~is_lod)
        valid_col_idx = np.flatnonzero(valid_col_mask)

        # Предрасчёт индексов для causal_hypotheses и active_pats
        hyp_entries = []
        if apply_extras and self.causal_hypotheses:
            for idx in dyn_idx.tolist():
                iid = iids[idx]
                hyp = self.causal_hypotheses.get(("space", int(space_id[idx]))) or self.causal_hypotheses.get(("bp", int(bp_id[idx])))
                if hyp is not None:
                    inst = self.core.instances[iid]
                    eff_vec = self._scale_env_vec(hyp, inst)
                    hyp_entries.append((idx, hyp["kind"], eff_vec))
        pat_entries = []
        if apply_extras and active_pats:
            hyp_idx_set = {e[0] for e in hyp_entries}
            for iid, pat in active_pats.items():
                idx = iid_to_idx.get(iid)
                if idx is not None and idx not in hyp_idx_set and dyn_mask[idx]:
                    pat_entries.append((idx, pat.residual_curve))

        # Кэш статичных координат для truly_static
        if not np.all(dyn_mask):
            traj_arr[:, truly_static_mask, :] = pos0[truly_static_mask][None, :, :]

        has_elevated = elevated_idx.size > 0
        max_col_r = float(np.max(np.linalg.norm(he[valid_col_idx], axis=1))) * 2.0 + 1e-3 if valid_col_idx.size >= 2 else 0.0

        for step_k in range(H):
            in_ms = int((step_k + 1) * dt * 1000)

            # 1. Физика шага (векторизованно только для sim_idx)
            if sim_idx.size > 0:
                sup_code = self._find_supports_vec(pos, he, space_id, floor_lvl, eps=0.08, query_idx=sim_idx)
                is_sup = sup_code[sim_idx] >= 0
                sup_i = sim_idx[is_sup]
                free_i = sim_idx[~is_sup]

                if sup_i.size > 0:
                    # Поддержанные объекты: горизонтальное движение (если не висят в vis_state == 2)
                    vis_ok = vis_state[sup_i] != 2
                    mv = sup_i[vis_ok]
                    if mv.size > 0:
                        pos[mv, 0] += vel[mv, 0] * dt
                        pos[mv, 2] += vel[mv, 2] * dt
                    if detect_events:
                        bounced = sup_i[np.abs(vel[sup_i, 1]) > 0.5]
                        for bi in bounced.tolist():
                            upcoming_events.append({"in_ms": in_ms, "type": "BOUNCE", "iid": iids[bi]})

                if free_i.size > 0:
                    vel[free_i] += g * dt
                    pos[free_i] += vel[free_i] * dt
                    # Посадка на пол
                    bot_f = pos[free_i, 1] - he[free_i, 1]
                    hit_floor = bot_f <= floor_lvl
                    if np.any(hit_floor):
                        hf = free_i[hit_floor]
                        pos[hf, 1] = floor_lvl + he[hf, 1]
                        e_f = restitution[hf]
                        bounce_m = (vel[hf, 1] < -0.5) & (e_f > 0.05)
                        vel[hf, 1] = np.where(bounce_m, -vel[hf, 1] * e_f, 0.0)
                        real_fall = ((pos0[hf, 1] - he[hf, 1]) > (floor_lvl + 0.35)) | (vel0[hf, 1] < -0.5)
                        damp = np.where(real_fall, 0.80, 1.0).astype(np.float32)
                        vel[hf, 0] *= damp
                        vel[hf, 2] *= damp
                        if detect_events:
                            for bi in hf[bounce_m].tolist():
                                upcoming_events.append({"in_ms": in_ms, "type": "BOUNCE", "iid": iids[bi]})

                # Отскок от стен комнаты (room_bounds)
                if room_bounds:
                    for ax_i, ax_k in ((0, "x"), (2, "z")):
                        if ax_k in room_bounds:
                            lo, hi = room_bounds[ax_k]
                            r_ext = he[sim_idx, ax_i]
                            hit_lo = (pos[sim_idx, ax_i] - r_ext) < lo
                            if np.any(hit_lo):
                                hl = sim_idx[hit_lo]
                                pos[hl, ax_i] = lo + he[hl, ax_i]
                                vel[hl, ax_i] = np.abs(vel[hl, ax_i]) * np.maximum(restitution[hl], 0.5)
                            hit_hi = (pos[sim_idx, ax_i] + r_ext) > hi
                            if np.any(hit_hi):
                                hh = sim_idx[hit_hi]
                                pos[hh, ax_i] = hi - he[hh, ax_i]
                                vel[hh, ax_i] = -np.abs(vel[hh, ax_i]) * np.maximum(restitution[hh], 0.5)

            # 2. Детекция FUTURE_FALL для изначально приподнятых объектов
            if detect_events and has_elevated:
                rem_elev = np.array([ei for ei in elevated_idx.tolist() if ei not in fall_logged], dtype=np.int32)
                if rem_elev.size > 0:
                    sup_el = self._find_supports_vec(pos, he, space_id, floor_lvl, eps=0.08, query_idx=rem_elev)
                    for ei in rem_elev.tolist():
                        if sup_el[ei] < 0:
                            fall_logged.add(ei)
                            upcoming_events.append({
                                "in_ms": in_ms, "type": "FUTURE_FALL", "iid": iids[ei],
                                "edge_coords": pos[ei].round(2).tolist(),
                            })

            # 3. Причинные гипотезы и остаточные кривые навыков
            for idx, kind, eff_vec in hyp_entries:
                if kind == "UNIFORM_DRIFT":
                    pos[idx] += eff_vec * dt
                elif kind == "CONSTANT_ACCEL":
                    vel[idx] += eff_vec * dt
                    pos[idx] += eff_vec * (dt * dt)
            for idx, curve in pat_entries:
                pos[idx] += curve[step_k]

            if dyn_idx.size > 0:
                traj_arr[step_k, dyn_idx, :] = pos[dyn_idx]

            # 4. Детекция FUTURE_IMPACT через cKDTree (O(N log N), без тензора (N, N, 3)!)
            if detect_events and dyn_idx.size > 0 and valid_col_idx.size >= 2 and max_col_r > 0.0:
                pairs = query_pairs_radius(pos[valid_col_idx], max_col_r)
                if pairs.size > 0:
                    ia = valid_col_idx[pairs[:, 0]]
                    ib = valid_col_idx[pairs[:, 1]]
                    # Хотя бы один объект в паре должен быть динамическим
                    either_dyn = dyn_mask[ia] | dyn_mask[ib]
                    if np.any(either_dyn):
                        ia = ia[either_dyn]
                        ib = ib[either_dyn]
                        overlap = np.all(np.abs(pos[ia] - pos[ib]) <= (he[ia] + he[ib]), axis=1)
                        if np.any(overlap):
                            for idx_a, idx_b in zip(ia[overlap].tolist(), ib[overlap].tolist()):
                                upcoming_events.append({
                                    "in_ms": in_ms, "type": "FUTURE_IMPACT",
                                    "a": iids[idx_a], "b": iids[idx_b],
                                })

        return traj_arr, upcoming_events

    def predict_horizon(self, tick: int) -> dict:
        if len(self.patterns) > 128:
            self.patterns.sort(key=lambda p: getattr(p, "mastery", 0.5) * getattr(p, "reps", 1), reverse=True)
            del self.patterns[128:]
        t0 = time.perf_counter()

        insts = self.core.instances
        iids = list(insts.keys())
        n = len(iids)
        if n == 0:
            forecast = {
                "born_tick": tick, "target_tick": tick + self.horizon,
                "trajectories": {}, "base_trajectories": {},
                "start_snap": {}, "active_pats": {}, "shadow": {},
                "upcoming_events": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
            self._pending_forecasts.append(forecast)
            return forecast

        iid_to_idx = {iid: idx for idx, iid in enumerate(iids)}
        pos0 = np.empty((n, 3), dtype=np.float32)
        vel0 = np.empty((n, 3), dtype=np.float32)
        he = np.empty((n, 3), dtype=np.float32)
        space_id = np.empty(n, dtype=np.int32)
        bp_id = np.empty(n, dtype=np.int32)
        state_code = np.empty(n, dtype=np.int32)
        vis_state = np.empty(n, dtype=np.int32)
        is_lod = np.empty(n, dtype=np.bool_)

        for idx, iid in enumerate(iids):
            o = insts[iid]
            pos0[idx] = o.coords
            vel0[idx] = o.velocity
            he[idx] = o.half_extents
            space_id[idx] = o.space_id
            bp_id[idx] = o.blueprint_id
            state_code[idx] = o.state_code
            vis_state[idx] = getattr(o, "vis_state", 0)
            is_lod[idx] = bool(getattr(o, "is_lod_part", False))

        # Кэш restitution по уникальным blueprint_id
        restitution = np.zeros(n, dtype=np.float32)
        if self.loop is not None and getattr(self.loop, "laws", None) is not None:
            for u_bp in np.unique(bp_id).tolist():
                rt = self.loop.laws.value("restitution", bp_id=int(u_bp))
                if rt is not None:
                    restitution[bp_id == u_bp] = float(rt[0])

        g = self.loop.laws.value("gravity")
        if g is None:
            g = np.array([0.0, -9.8, 0.0], dtype=np.float32)
        else:
            g = np.asarray(g, dtype=np.float32)

        floor_lvl = float(self.space.floor_y) if self.space.floor_y is not None else 0.0
        room_bounds = getattr(self.space, "room_bounds", None)

        # Поиск приподнятых объектов на опорах (для детекции FUTURE_FALL)
        bots0 = pos0[:, 1] - he[:, 1]
        elev_cand = np.flatnonzero(bots0 > (floor_lvl + 0.12))
        if elev_cand.size > 0:
            sup0 = self._find_supports_vec(pos0, he, space_id, floor_lvl, eps=0.08, query_idx=elev_cand)
            elevated_idx = elev_cand[sup0[elev_cand] > 0]
        else:
            elevated_idx = np.empty(0, dtype=np.int32)
        elevated_mask = np.zeros(n, dtype=np.bool_)
        if elevated_idx.size > 0:
            elevated_mask[elevated_idx] = True

        # Поиск паттернов навыков (только для движущихся объектов, speed >= 0.2)
        v_clip = np.clip(vel0, -500.0, 500.0)
        speeds = np.linalg.norm(v_clip, axis=1)
        active_pats: Dict[int, SkillPattern] = {}
        shadow: Dict[int, tuple] = {}
        start_snap: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        has_patterns = bool(self.patterns)
        mov_pat_idx = np.flatnonzero(speeds >= 0.2) if has_patterns else np.empty(0, dtype=np.int32)
        for idx, iid in enumerate(iids):
            start_snap[iid] = (insts[iid].essence, vel0[idx])
        if mov_pat_idx.size > 0:
            P = len(self.patterns)
            anc_mat = np.stack([p.anchor_essence for p in self.patterns], axis=0)  # (P, D)
            dir_mat = np.stack([p.init_vel_dir for p in self.patterns], axis=0)    # (P, 3)
            spd_arr = np.array([p.init_speed for p in self.patterns], dtype=np.float32)  # (P,)
            ess_m = np.stack([insts[iids[i]].essence for i in mov_pat_idx.tolist()], axis=0)
            ess_n = np.linalg.norm(ess_m, axis=1, keepdims=True)
            valid_e = (ess_n[:, 0] >= 1e-6)
            if np.any(valid_e):
                v_idx = mov_pat_idx[valid_e]
                e_u = ess_m[valid_e] / ess_n[valid_e]
                v_n = speeds[v_idx]
                v_u = v_clip[v_idx] / v_n[:, None]
                scores = 0.65 * (e_u @ anc_mat.T) + 0.35 * (v_u @ dir_mat.T)  # (M, P)
                has_spd = spd_arr > 0.05
                if np.any(has_spd):
                    s_min = np.minimum(v_n[:, None], spd_arr[None, has_spd])
                    s_max = np.maximum(v_n[:, None], spd_arr[None, has_spd])
                    scores[:, has_spd] *= (0.5 + 0.5 * s_min / s_max)
                best_j = np.argmax(scores, axis=1)
                best_s = scores[np.arange(v_idx.size), best_j]
                for row_k, idx in enumerate(v_idx.tolist()):
                    if float(best_s[row_k]) <= 0.80:
                        continue
                    iid = iids[idx]
                    pat = self.patterns[int(best_j[row_k])]
                    if (self.local_learning and pat.owners and iid not in pat.owners and pat.mastery < self.transfer_mastery):
                        pat = self._find_pattern(insts[iid].essence, vel0[idx], iid)
                    if pat is not None and iid not in pat.owners and tick - self.first_seen.setdefault(iid, tick) < self.horizon:
                        pat = None
                    if pat is not None:
                        shadow[iid] = (pat, pat.residual_curve.sum(axis=0).copy())
                        if pat.skill < 0.0:
                            active_pats[iid] = pat

        for _sid in self.static_iids:
            active_pats.pop(_sid, None)

        # Векторизованное разделение на активные, замороженные и статичные объекты
        st_ticks = getattr(self, "_static_ticks", {})
        st_arr = np.array([st_ticks.get(iid, 0) for iid in iids], dtype=np.int32)
        static_iid_mask = np.array([iid in self.static_iids for iid in iids], dtype=np.bool_)
        active_pat_mask = np.array([iid in active_pats for iid in iids], dtype=np.bool_)

        skip_slow = (speeds < 0.05) & (st_arr >= 8)
        active_sim_mask = (~skip_slow) | active_pat_mask
        frozen_mask = (~active_sim_mask) | static_iid_mask

        hyp_mask = np.zeros(n, dtype=np.bool_)
        if self.causal_hypotheses:
            for idx in range(n):
                if ("space", int(space_id[idx])) in self.causal_hypotheses or ("bp", int(bp_id[idx])) in self.causal_hypotheses:
                    hyp_mask[idx] = True

        vel_sq = np.sum(vel0 * vel0, axis=1)
        truly_static_mask = (~active_pat_mask) & (~elevated_mask) & (~hyp_mask) & (vel_sq < 0.0025) & ((st_arr >= 8) | static_iid_mask)

        # Основной прогон
        traj_arr, upcoming_events = self._rollout_flat(
            pos0, vel0, he, space_id, bp_id, state_code, vis_state, is_lod, restitution,
            iids, iid_to_idx, frozen_mask, truly_static_mask, elevated_idx,
            g, floor_lvl, room_bounds, active_pats, apply_extras=True, detect_events=True,
        )
        trajectories = {iid: traj_arr[:, idx, :] for idx, iid in enumerate(iids)}

        # Базовый прогон (без гипотез и паттернов) только если они активны
        if self.causal_hypotheses or active_pats:
            base_arr, _ = self._rollout_flat(
                pos0, vel0, he, space_id, bp_id, state_code, vis_state, is_lod, restitution,
                iids, iid_to_idx, frozen_mask, truly_static_mask, elevated_idx,
                g, floor_lvl, room_bounds, {}, apply_extras=False, detect_events=False,
            )
            base_trajectories = {iid: base_arr[:, idx, :] for idx, iid in enumerate(iids)}
        else:
            base_trajectories = trajectories

        # Детекция FUTURE_HAZARD (только если есть активные правила предиктора)
        if self.predictor is not None and self.predictor.rules:
            saved_coords = {iid: insts[iid].coords for iid in iids}
            hazard_logged = set()
            try:
                for step_k in range(self.horizon):
                    in_ms = int((step_k + 1) * self.dt * 1000)
                    for idx, iid in enumerate(iids):
                        insts[iid].coords = traj_arr[step_k, idx]
                    ev_dream = self.predictor.evaluate_focus(dist_tau=1.2)
                    if not ev_dream["is_safe"]:
                        hz = ev_dream["primary_hazard"]
                        pair_k = (hz["source_id"], hz["target_id"])
                        if pair_k not in hazard_logged:
                            hazard_logged.add(pair_k)
                            upcoming_events.append({"in_ms": in_ms, "type": "FUTURE_HAZARD", "hazard": hz})
            finally:
                for iid, c_orig in saved_coords.items():
                    insts[iid].coords = c_orig

        forecast = {
            "born_tick": tick, "target_tick": tick + self.horizon,
            "trajectories": trajectories, "base_trajectories": base_trajectories,
            "start_snap": start_snap, "active_pats": active_pats, "shadow": shadow,
            "upcoming_events": upcoming_events,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        self._pending_forecasts.append(forecast)
        return forecast

    def reconcile_and_learn(self, tick: int, actual_coords: Dict[int, np.ndarray],
                            actual_vels: Optional[Dict[int, np.ndarray]] = None,
                            noise_tol: float = 0.06) -> dict:
        self.echo_ring.append((tick, {k: v.copy() for k, v in actual_coords.items()}))
        report = {"checked": False, "errors": {}, "saved_episodes": 0, "routine_skips": 0, "gains": {}}

        due_fc = None
        while self._pending_forecasts and self._pending_forecasts[0]["target_tick"] <= tick:
            cand = self._pending_forecasts.popleft()
            if cand["target_tick"] == tick:
                due_fc = cand
                break
        if due_fc is None:
            return report
        report["checked"] = True

        for iid, true_c in actual_coords.items():
            if iid not in due_fc["trajectories"] or iid not in self.core.instances:
                continue
            inst = self.core.instances[iid]
            pred_c = due_fc["trajectories"][iid][-1]
            err_vec = true_c - pred_c
            err_m = float(np.linalg.norm(err_vec))
            report["errors"][iid] = round(err_m, 4)

            # Если прогноз разошёлся далеко (> 0.6м), доверяем реальным сенсорам целиком (не тянем мир в галлюцинацию!)
            gain = 0.12 if err_m <= noise_tol else (1.0 if err_m > 0.6 else float(np.clip(err_m / (err_m + 0.15), 0.25, 0.95)))
            if iid in self.static_iids:
                gain = 1.0                  # a10: неподвижный по карте — его положение задаёт карта, не сглаживаем к старому прогнозу
            inst.coords = (1.0 - gain) * pred_c + gain * true_c
            if actual_vels and iid in actual_vels:
                inst.velocity = (1.0 - gain) * inst.velocity + gain * actual_vels[iid]
            report["gains"][iid] = round(gain, 2)

            ess0, vel0 = due_fc["start_snap"][iid]
            if float(np.linalg.norm(vel0)) < 0.2:
                continue
            if self.learning_frozen or iid in self.frozen_iids or iid in self.static_iids:
                continue

            sh = due_fc.get("shadow", {}).get(iid)
            pat = sh[0] if sh is not None else self._find_pattern(ess0, vel0, iid)
            l_vec = err_vec
            if sh is not None:              # a8: учёба и оценка — по «тени» (база мира + поправка), применялась ли она или нет
                base_c = due_fc.get("base_trajectories", due_fc["trajectories"])[iid][-1]
                if iid not in due_fc["active_pats"]:
                    base_c = pred_c
                e_base = float(np.linalg.norm(true_c - base_c))
                l_vec = true_c - (base_c + sh[1])
                e_pat = float(np.linalg.norm(l_vec))
                pat.skill = 0.9 * pat.skill + 0.1 * float(np.clip(math.log((e_pat + noise_tol) / (e_base + noise_tol)), -1.5, 1.5))
            # Ограничиваем поправку на шаг и гасим накопление (защита от экспоненциального разгона на живом видео)
            step_delta = np.clip((l_vec / float(self.horizon)).astype(np.float32), -0.35, 0.35)
            if pat is None:
                e_u = ess0 / (np.linalg.norm(ess0) + 1e-6)
                v_u = vel0 / (np.linalg.norm(vel0) + 1e-6)
                pat = SkillPattern(id=self.next_pat_id, anchor_essence=e_u, init_vel_dir=v_u,
                                   residual_curve=np.clip(np.tile(step_delta * 0.5, (self.horizon, 1)), -0.6, 0.6),
                                   reps=1, avg_error=err_m, mastery=0.05, owners={iid}, init_speed=float(np.linalg.norm(vel0)))
                self.next_pat_id += 1
                self.patterns.append(pat)
            else:
                pat.owners.add(iid)
                pat.reps += 1
                lr = 0.25 if err_m > noise_tol * 2.5 else 0.15
                pat.residual_curve = np.clip(pat.residual_curve * 0.92 + step_delta * lr, -0.6, 0.6)
                pat.avg_error = 0.70 * pat.avg_error + 0.30 * err_m
                rep_f = 1.0 - float(np.exp(-pat.reps / 9.0))
                acc_f = float(np.exp(-max(0.0, err_m - noise_tol * 0.5) * 3.5))
                pat.mastery = round(rep_f * acc_f, 3)

            bp_id, sp_id = inst.blueprint_id, inst.space_id
            h_key = ("space", sp_id) if ("space", sp_id) in self.causal_hypotheses else (("bp", bp_id) if ("bp", bp_id) in self.causal_hypotheses else None)
            hyp = self.causal_hypotheses.get(h_key) if h_key else None

            if hyp is not None and hyp["status"] == 1:
                hyp["trials"] += 1
                if hyp["baseline_err"] is None:
                    hyp["baseline_err"] = max(err_m, 0.2)
                prev_e = hyp["baseline_err"]
                if err_m <= max(noise_tol * 1.5, prev_e * 0.30):
                    hyp["status"] = 2
                    if hyp.get("from_oracle"):
                        self.oracle_trust = min(1.0, round(self.oracle_trust + 0.08, 3))
                    self.diagnostic_log.append(f"✅ CONFIRMED ({h_key}, '{hyp['cause']}'): {prev_e:.3f}m -> {err_m:.3f}m (trust={self.oracle_trust:.2f})")
                else:
                    if hyp.get("from_oracle"):
                        self.oracle_trust = round(self.oracle_trust * 0.40, 3)
                    self._record_debunked_lesson(h_key[0], h_key[1], hyp["cause"], hyp["kind"], hyp["vec"], tick)
                    self.diagnostic_log.append(f"❌ DEBUNKED ({h_key}, '{hyp['cause']}'): saved to lessons! (trust={self.oracle_trust:.2f})")
                    del self.causal_hypotheses[h_key]
                    hyp, h_key = None, None

            if err_m > noise_tol * 2.0 and (hyp is None or (hyp["status"] == 2 and err_m > noise_tol * 3.0)):
                if hyp is not None and hyp["status"] == 2 and h_key is not None:
                    self.diagnostic_log.append(f"⚠️ MODEL BROKEN ({h_key}, '{hyp['cause']}'): err {err_m:.3f}m -> re-diagnosing!")
                    del self.causal_hypotheses[h_key]
                echo_map = dict(self.echo_ring)
                e_curve = list()
                base_tr = due_fc.get("base_trajectories", due_fc["trajectories"])[iid]
                for k_idx in range(self.horizon):
                    tk_step = due_fc["born_tick"] + k_idx + 1
                    if tk_step in echo_map and iid in echo_map[tk_step]:
                        e_curve.append(echo_map[tk_step][iid] - base_tr[k_idx])
                if len(e_curve) == self.horizon:
                    diag = self._classify_error_curve(np.stack(e_curve, axis=0))
                else:
                    diag = {"kind": "UNIFORM_DRIFT", "vec": ((true_c - base_tr[-1]) / (self.horizon * self.dt)).astype(np.float32)}
                self.diagnostic_log.append(f"🔍 DIAGNOSIS (tick={tick}, #{iid}): err={err_m:.3f}m | type={diag['kind']}")
                if self.dual_agent is not None:
                    self.dual_agent.bookmark_mystery(
                        tick=tick, iid=iid, ext_ref=0, coords=true_c,
                        vel=actual_vels[iid] if (actual_vels and iid in actual_vels) else inst.velocity,
                        surprise=err_m, kind="predictor_error",
                        note=json_diag_note(pred_c, true_c, err_vec, diag),
                    )

            self._save_pattern(pat)
            is_anomaly = (err_m > noise_tol * 2.0)
            cooled_down = (tick - self._last_clip_tick.get(iid, -999)) >= 45
            if (is_anomaly or (pat.mastery < 0.85 and pat.reps <= 3)) and cooled_down:
                self._last_clip_tick[iid] = tick
                reason = "ANOMALY_WAKEUP" if is_anomaly else f"LEARNING_REP_{pat.reps}"
                clip_arr = np.asarray(list((true_c,)), dtype=np.float32)
                act_v_clip = actual_vels[iid].copy() if (actual_vels and iid in actual_vels) else inst.velocity.copy()
                self.episodic_memory.append({
                    "tick": tick, "iid": iid, "bp_id": inst.blueprint_id,
                    "vel_before": vel0.copy(), "actual_vel": act_v_clip,
                    "err": round(err_m, 3), "mastery": pat.mastery, "reason": reason,
                })
                self.db.execute("INSERT INTO episodic_clips (tick, iid, pred_error, mastery, reason, trajectory_blob) VALUES (?,?,?,?,?,?)",
                                (tick, iid, err_m, pat.mastery, reason, clip_arr.tobytes()))
                report["saved_episodes"] += 1
            else:
                report["routine_skips"] += 1

        if report["saved_episodes"] > 0:
            self.db.commit()
        return report

    def _classify_error_curve(self, err_steps: np.ndarray) -> dict:
        norms = np.linalg.norm(err_steps, axis=1)
        final_e = float(norms[-1])
        if final_e < 1e-4:
            return {"kind": "NONE", "vec": np.zeros(3, dtype=np.float32)}
        diffs = np.diff(err_steps, axis=0)
        dots = [float(np.dot(diffs[i], diffs[i + 1])) for i in range(len(diffs) - 1)]
        if any(d < -1e-4 for d in dots):
            return {"kind": "OSCILLATION", "vec": err_steps[-1].copy()}
        step_jumps = np.linalg.norm(diffs, axis=1)
        if float(np.max(step_jumps)) > 0.65 * final_e and float(norms[1]) < 0.15 * final_e:
            return {"kind": "STEP_IMPULSE", "step": int(np.argmax(step_jumps)) + 1, "vec": err_steps[-1].copy()}
        if (float(norms[1]) / final_e) < 0.27:
            euler_sum = 0.5 * self.horizon * (self.horizon + 1) * (self.dt * self.dt)
            return {"kind": "CONSTANT_ACCEL", "vec": (err_steps[-1] / max(1e-6, euler_sum)).astype(np.float32)}
        return {"kind": "UNIFORM_DRIFT", "vec": (err_steps[-1] / (self.horizon * self.dt)).astype(np.float32)}

    def _load_lessons(self):
        self.debunked_lessons = list()
        for sk, sid, cname, knd, vblob, fails, ltick in self.db.execute("SELECT * FROM lessons_learned").fetchall():
            self.debunked_lessons.append({"scope": (sk, int(sid)), "cause": cname, "kind": knd,
                                          "vec": np.frombuffer(vblob, dtype=np.float32).copy(), "fails": int(fails), "tick": int(ltick)})

    def _record_debunked_lesson(self, sk: str, sid: int, cause: str, kind: str, vec: np.ndarray, tick: int):
        v = np.asarray(vec, dtype=np.float32)
        fails = 1
        for item in self.debunked_lessons:
            if item["scope"] == (sk, sid) and item["cause"] == cause and item["kind"] == kind:
                item["fails"] += 1; item["vec"] = v.copy(); item["tick"] = tick; fails = item["fails"]
                break
        else:
            self.debunked_lessons.append({"scope": (sk, sid), "cause": cause, "kind": kind, "vec": v.copy(), "fails": 1, "tick": tick})
        self.db.execute("INSERT OR REPLACE INTO lessons_learned VALUES (?,?,?,?,?,?,?)", (sk, int(sid), cause, kind, v.tobytes(), fails, int(tick)))
        self.db.commit()

    def is_debunked_before(self, scope: tuple, cause_name: str, kind: str, vec: np.ndarray) -> Optional[dict]:
        v = np.asarray(vec, dtype=np.float32)
        vn = float(np.linalg.norm(v))
        for item in self.debunked_lessons:
            if item["scope"] != scope:
                continue
            if item["cause"] == cause_name and item["kind"] == kind:
                return item
            inorm = float(np.linalg.norm(item["vec"]))
            if item["kind"] == kind and vn > 1e-4 and inorm > 1e-4:
                if float(np.dot(v, item["vec"]) / (vn * inorm)) > 0.92 and 0.65 <= (vn / inorm) <= 1.50:
                    return item
        return None

    def propose_causal_model(self, bp_id: int, cause_name: str, kind: str, vec: np.ndarray,
                             scope_kind: str = "bp", space_id: int = 1, from_oracle: bool = True,
                             fallback_diag: Optional[dict] = None, ref_iid: Optional[int] = None) -> dict:
        scope = ("space", int(space_id)) if scope_kind == "space" else ("bp", int(bp_id))
        existing = self.causal_hypotheses.get(scope)
        if existing and existing["status"] == 2:
            return {"accepted": False, "reason": "ALREADY_SOLVED", "model": existing}

        if from_oracle and self.oracle_trust < 0.35:
            self.diagnostic_log.append(f"🛡️ ORACLE DISTRUSTED (trust={self.oracle_trust:.2f}): rejected '{cause_name}'!")
            if fallback_diag is not None:
                return self.propose_causal_model(bp_id=bp_id, cause_name=f"self_kinematic_{fallback_diag['kind'].lower()}",
                                                 kind=fallback_diag["kind"], vec=fallback_diag["vec"],
                                                 scope_kind=scope_kind, space_id=space_id, from_oracle=False, ref_iid=ref_iid)
            return {"accepted": False, "reason": "ORACLE_DISTRUSTED"}

        past_fail = self.is_debunked_before(scope, cause_name, kind, vec)
        if past_fail is not None:
            self.diagnostic_log.append(f"🚫 BLOCKED BY LESSON ({scope}): '{cause_name}' failed {past_fail['fails']}x before!")
            return {"accepted": False, "reason": "BLOCKED_BY_LESSON", "past_fail": past_fail}

        ref_mob = 0.0
        if ref_iid is not None and ref_iid in self.core.instances:
            ref_mob = self._aero_mobility(self.core.instances[ref_iid])
        else:
            for o in self.core.instances.values():
                if o.blueprint_id == bp_id:
                    ref_mob = self._aero_mobility(o)
                    break

        h = {"scope": scope, "bp_id": bp_id, "cause": cause_name, "kind": kind,
             "vec": np.asarray(vec, dtype=np.float32).copy(), "ref_mobility": ref_mob,
             "status": 1, "baseline_err": None, "trials": 0, "from_oracle": from_oracle}
        self.causal_hypotheses[scope] = h
        return {"accepted": True, "reason": "QUARANTINED", "model": h}

    def hippocampal_replay(self, law_db=None, dt: float = 0.05) -> dict:
        """
        Ночной Replay-сон: прокручивает отобранные за день 3D-аномалии из episodic_memory,
        подбирает оптимальный физический коэффициент затухания/трения методом сеточного спуска
        для минимизации ошибки прогноза, доучивает SkillPatterns и очищает буфер сна.
        """
        if not self.episodic_memory:
            return {"replayed_clips": 0, "calibrated_laws": 0, "avg_error_reduction_pct": 0.0}

        calibrated = 0
        reductions = []
        grid_mu = np.linspace(0.01, 0.90, 19, dtype=np.float32)

        for clip in self.episodic_memory:
            v0 = np.asarray(clip.get("vel_before", clip.get("vel", (0.0, 0.0, 0.0))), dtype=np.float32)
            v1 = np.asarray(clip.get("actual_vel", v0), dtype=np.float32)
            bp_id = int(clip.get("bp_id", 0))
            sp0 = float(np.hypot(v0[0], v0[2]))
            sp1 = float(np.hypot(v1[0], v1[2]))

            if sp0 > 0.4 and sp1 < sp0 and dt > 1e-4:
                base_err = abs(sp0 - sp1)
                # Ищем коэффициент трения mu, при котором |max(0, sp0 - mu*9.81*dt) - sp1| минимален
                preds = np.maximum(0.0, sp0 - grid_mu * 9.81 * dt)
                errs = np.abs(preds - sp1)
                best_idx = int(np.argmin(errs))
                best_mu = float(grid_mu[best_idx])
                best_err = float(errs[best_idx])
                if base_err > 1e-4 and best_err < base_err:
                    reductions.append((base_err - best_err) / base_err * 100.0)
                    if law_db is not None and bp_id > 0:
                        law_db.register_law_hypothesis(
                            "friction", np.array([best_mu], dtype=np.float32),
                            scope=("bp", bp_id), from_book=False
                        )
                        law_db.update_law_evidence("friction", ("bp", bp_id), matched=True, sensor_weight=0.95)
                        calibrated += 1

            # Повышаем мастерство релевантного паттерна после ночной проработки ошибки
            bp_obj = self.core.blueprints.get(bp_id) if bp_id > 0 else None
            bp_anc = None
            if bp_obj is not None:
                n_a = float(np.linalg.norm(bp_obj.essence_anchor))
                if n_a > 1e-6:
                    bp_anc = bp_obj.essence_anchor / n_a
            pats = self.patterns.values() if isinstance(self.patterns, dict) else self.patterns
            for pat in pats:
                if bp_anc is not None and len(pat.anchor_essence) == len(bp_anc):
                    if float(np.dot(pat.anchor_essence, bp_anc)) >= 0.78:
                        pat.mastery = min(0.98, pat.mastery + 0.04)

        n_clips = len(self.episodic_memory)
        self.episodic_memory.clear()
        avg_red = round(float(np.mean(reductions)), 1) if reductions else 0.0
        return {"replayed_clips": n_clips, "calibrated_laws": calibrated, "avg_error_reduction_pct": avg_red}
