import time
import numpy as np
from typing import Dict, List, Optional, Set
from .space import SpatialEngine
from .social import SocialEngine, SocialProfile


class ImaginationEngine:
    def __init__(self, core, social: Optional[SocialEngine] = None,
                 floor_y: float = 0.0, gravity: Optional[np.ndarray] = None):
        self.core = core
        self.social = social
        self.floor_y = floor_y
        self.gravity = gravity if gravity is not None else np.array([0.0, -9.8, 0.0], dtype=np.float32)
        self.fragile_bps: Dict[int, float] = {}
        self.ground_attack_reach_y: float = 0.70
        self.max_jump_top: float = 1.30

    def set_fragile(self, blueprint_id: int, break_speed: float = 2.0):
        self.fragile_bps[blueprint_id] = break_speed

    def _clone_social(self, dream_core) -> SocialEngine:
        dream_soc = SocialEngine(dream_core)
        if self.social is not None:
            for iid, p in self.social.profiles.items():
                dream_soc.profiles[iid] = SocialProfile(
                    valence=p.valence, arousal=p.arousal, trust=p.trust,
                    strength_kg=p.strength_kg, max_speed=p.max_speed, reach_y=p.reach_y,
                    mobility_factor=p.mobility_factor, kind_tag=p.kind_tag,
                    goal_dir=p.goal_dir.copy(), role=p.role)
        return dream_soc

    def _segment_blocked_by_box(self, p1: np.ndarray, p2: np.ndarray, box_inst, margin: float = 0.25) -> bool:
        a = np.array([p1[0], p1[2]], dtype=np.float32)
        b = np.array([p2[0], p2[2]], dtype=np.float32)
        c = np.array([box_inst.coords[0], box_inst.coords[2]], dtype=np.float32)
        ab = b - a
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 < 1e-6: return False
        t = float(np.clip(np.dot(c - a, ab) / ab_len2, 0.0, 1.0))
        closest = a + t * ab
        rad = max(float(box_inst.half_extents[0]), float(box_inst.half_extents[2])) + margin
        return float(np.linalg.norm(c - closest)) <= rad

    def simulate_option(self, actor_id: int, threat_id: int, option: Dict,
                        goal_pos: List[float], steps: int = 35, dt: float = 0.05) -> dict:
        t0 = time.perf_counter()
        dream_core = self.core.fork()
        dream_space = SpatialEngine(dream_core, floor_y=self.floor_y)
        dream_soc = self._clone_social(dream_core)

        mode, tool_id, second_id, act_vel = option.get("mode"), option.get("tool_id"), option.get("second_tool_id"), option.get("action_vel")
        hero = dream_core.instances[actor_id]
        threat = dream_core.instances.get(threat_id)

        if act_vel is not None: hero.velocity = np.asarray(act_vel, dtype=np.float32)

        events, broken_ids, bitten_by = [], [], []
        stunned_until = 0
        combo_stage = 1

        if mode == "barricade" and tool_id in dream_core.instances and threat is not None:
            tool = dream_core.instances[tool_id]
            mid = 0.55 * hero.coords + 0.45 * threat.coords
            tool.coords[0], tool.coords[2] = mid[0], mid[2]
        elif mode in ("repel_throw", "throw_then_climb") and tool_id in dream_core.instances and threat is not None:
            tool = dream_core.instances[tool_id]
            to_threat = threat.coords - hero.coords
            d = max(1e-3, float(np.linalg.norm(to_threat)))
            tool.coords = hero.coords.copy() + np.array([0.0, 0.4, 0.0], np.float32)
            tool.velocity = (to_threat / d) * 7.0

        for step in range(1, steps + 1):
            hero = dream_core.instances[actor_id]
            threat = dream_core.instances.get(threat_id)

            active_climb_id = None
            if mode == "climb": active_climb_id = tool_id
            elif mode == "throw_then_climb": active_climb_id = second_id

            if mode == "step_climb_combo" and tool_id in dream_core.instances and second_id in dream_core.instances:
                box = dream_core.instances[tool_id]
                high_furn = dream_core.instances[second_id]
                dock_xz = np.array([high_furn.coords[0] - float(high_furn.half_extents[0] + box.half_extents[0] - 0.05), high_furn.coords[2]], np.float32)
                
                if combo_stage == 1:
                    box_xz = np.array([box.coords[0], box.coords[2]], np.float32)
                    d_box = float(np.linalg.norm(dock_xz - box_xz))
                    if d_box > 0.15:
                        move_dir = (dock_xz - box_xz) / d_box
                        box.velocity[0], box.velocity[2] = move_dir * 3.5
                        hero.coords[0] = box.coords[0] - move_dir[0] * 0.35
                        hero.coords[2] = box.coords[2] - move_dir[1] * 0.35
                    else:
                        box.velocity[:] = 0.0
                        hero.coords[0], hero.coords[2] = box.coords[0], box.coords[2]
                        hero.velocity[1] = 4.5
                        combo_stage = 2
                elif combo_stage == 2:
                    box_top = float(box.coords[1] + box.half_extents[1])
                    if (hero.coords[1] - hero.half_extents[1]) >= box_top - 0.08:
                        active_climb_id = second_id

            if active_climb_id is not None and active_climb_id in dream_core.instances:
                furn = dream_core.instances[active_climb_id]
                furn_top = float(furn.coords[1] + furn.half_extents[1])
                hero_bottom = float(hero.coords[1] - hero.half_extents[1])
                can_reach = (furn_top - hero_bottom) <= self.max_jump_top + 0.05
                target_xz = np.array([furn.coords[0], furn.coords[2]], np.float32)
                hero_xz = np.array([hero.coords[0], hero.coords[2]], np.float32)
                d_xz = float(np.linalg.norm(target_xz - hero_xz))

                if d_xz > 0.35 and hero_bottom < furn_top - 0.05:
                    hero.velocity[0], hero.velocity[2] = ((target_xz - hero_xz) / d_xz) * 3.4
                elif can_reach and hero_bottom < furn_top - 0.05:
                    hero.velocity[0], hero.velocity[2] = ((target_xz - hero_xz) / max(0.1, d_xz)) * 1.5
                    hero.velocity[1] = 5.5
                elif hero_bottom >= furn_top - 0.08:
                    hero.velocity[0] = hero.velocity[2] = 0.0

            elif mode == "shield" and tool_id in dream_core.instances and threat is not None:
                shield = dream_core.instances[tool_id]
                to_threat = threat.coords - hero.coords
                d_xz = max(1e-3, float(np.hypot(to_threat[0], to_threat[2])))
                shield.coords[0] = hero.coords[0] + (to_threat[0] / d_xz) * 0.45
                shield.coords[2] = hero.coords[2] + (to_threat[2] / d_xz) * 0.45
                shield.coords[1] = hero.coords[1] + 0.1
                shield.velocity[:] = 0.0

            for iid, inst in list(dream_core.instances.items()):
                if mode == "shield" and iid == tool_id: continue
                inst.coords[0] += inst.velocity[0] * dt
                inst.coords[2] += inst.velocity[2] * dt

            if mode in ("repel_throw", "throw_then_climb") and tool_id in dream_core.instances and threat is not None:
                proj = dream_core.instances[tool_id]
                if float(np.linalg.norm(proj.coords - threat.coords)) < 0.75:
                    stunned_until = step + 18
                    threat.velocity[:] = -threat.velocity * 0.3
                    if proj.blueprint_id in self.fragile_bps and tool_id not in broken_ids:
                        dream_core.transform_on_destroy(tool_id, fragments_count=3, is_replay=True)
                        broken_ids.append(tool_id)

            pre_vy = {iid: float(inst.velocity[1]) for iid, inst in dream_core.instances.items()}
            sup_map = dream_space.apply_physics_step(self.gravity, dt=dt, static_ids={tool_id} if mode == "shield" else frozenset())
            for iid, supported in list(sup_map.items()):
                if iid not in dream_core.instances: continue
                inst = dream_core.instances[iid]
                if supported and inst.blueprint_id in self.fragile_bps and abs(pre_vy.get(iid, 0.0)) >= self.fragile_bps[inst.blueprint_id]:
                    if iid not in broken_ids:
                        dream_core.transform_on_destroy(iid, fragments_count=3, is_replay=True)
                        broken_ids.append(iid)

            if threat is not None and threat_id in dream_core.instances:
                prof = dream_soc.profile(threat_id)
                if step <= stunned_until:
                    threat.velocity[0] *= 0.7
                    threat.velocity[2] *= 0.7
                elif prof.valence <= -0.35:
                    dx = float(hero.coords[0] - threat.coords[0])
                    dz = float(hero.coords[2] - threat.coords[2])
                    hero_height_above_dog = float((hero.coords[1] - hero.half_extents[1]) - (threat.coords[1] - threat.half_extents[1]))
                    dist_xz = float(np.hypot(dx, dz))
                    blocked = False
                    if tool_id in dream_core.instances and mode in ("shield", "barricade"):
                        blocked = self._segment_blocked_by_box(threat.coords, hero.coords, dream_core.instances[tool_id])
                    
                    if dist_xz < 4.0 and dist_xz > 1e-3:
                        speed = 1.0 if (blocked and dist_xz < 1.3) else prof.max_speed
                        threat.velocity[0] = (dx / dist_xz) * speed
                        threat.velocity[2] = (dz / dist_xz) * speed
                    
                    if dist_xz < 0.8 and hero_height_above_dog <= prof.reach_y and not blocked:
                        if threat_id not in bitten_by:
                            bitten_by.append(threat_id)
                            events.append({"step": step, "type": "attacked", "by_id": threat_id})

        dist_to_goal = round(float(np.linalg.norm(hero.coords - np.asarray(goal_pos, dtype=np.float32))), 2)
        hero_elevation = float(hero.coords[1] - hero.half_extents[1])
        t_reach = dream_soc.profile(threat_id).reach_y if threat is not None else self.ground_attack_reach_y
        is_safe_high = (hero_elevation > t_reach and not bitten_by)
        score = -dist_to_goal * (0.8 if is_safe_high else 2.5)
        if is_safe_high: score += 18.0
        dmg = dream_soc.profile(threat_id).threat_damage if threat is not None else 50.0
        score -= len(bitten_by) * dmg
        score -= len(broken_ids) * 20.0

        return {"label": option["label"], "wave": option.get("wave", 1), "mode": mode, "tool_id": tool_id,
                "second_tool_id": second_id, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "score": round(score, 2), "hero_height_m": round(hero_elevation, 2),
                "dist_to_goal": dist_to_goal, "bitten": bool(bitten_by), "broken_ids": broken_ids}

    def plan_with_budget(self, afford_engine, actor_id: int, threat_id: int, goal_pos: List[float],
                         satisfice_score: float = -5.0, max_think_ms: float = 500.0) -> dict:
        t_start = time.perf_counter()
        fragile_set = set(self.fragile_bps.keys())
        tested, waves_used = [], 0
        
        wave_generators = [
            (1, lambda: afford_engine.generate_wave_1(actor_id, threat_id, goal_pos, fragile_set)),
            (2, lambda: afford_engine.generate_wave_2(actor_id, threat_id, goal_pos)),
            (3, lambda: afford_engine.generate_wave_3_combos(actor_id, threat_id, goal_pos)),
        ]
        
        for wave_num, gen_fn in wave_generators:
            if (time.perf_counter() - t_start) * 1000.0 >= max_think_ms: break
            waves_used = wave_num
            candidates = gen_fn()
            
            for opt in candidates:
                if (time.perf_counter() - t_start) * 1000.0 >= max_think_ms: break
                res = self.simulate_option(actor_id, threat_id, opt, goal_pos=goal_pos)
                tested.append(res)
                
            good_enough = [r for r in tested if not r["bitten"] and r["score"] >= satisfice_score]
            if good_enough:
                best = max(good_enough, key=lambda x: x["score"])
                return {"status": "OPTIMAL_FOUND", "waves_used": waves_used, "variants_tested": len(tested),
                        "total_think_ms": round((time.perf_counter() - t_start) * 1000.0, 2), "best": best, "all_tested": tested}

        if not tested:
            return {"status": "NO_OPTIONS", "waves_used": waves_used, "variants_tested": 0,
                    "total_think_ms": round((time.perf_counter() - t_start) * 1000.0, 2), "best": None, "all_tested": []}
        best = max(tested, key=lambda x: x["score"])
        return {"status": "FALLBACK_LEAST_BAD", "waves_used": waves_used, "variants_tested": len(tested),
                "total_think_ms": round((time.perf_counter() - t_start) * 1000.0, 2), "best": best, "all_tested": tested}
