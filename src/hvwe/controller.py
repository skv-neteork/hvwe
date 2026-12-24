import time
from collections import deque
from typing import List, Optional
import numpy as np
from .space import SpatialEngine
from .causal import CausalEngine
from .social import SocialEngine
from .affordance import AffordanceEngine
from .imagination import ImaginationEngine
from .predictor import ExperiencePredictor
from .foresight import ForesightEngine
from .limbic import LimbicEngine


class CognitiveController:
    def __init__(self, core, loop, bridge, llm_oracle=None, horizon_steps: int = 5, dt: float = 0.05, db_path: str = ":memory:", conn=None):
        self.core = core
        self.loop = loop
        self.bridge = bridge

        self.space = SpatialEngine(core, floor_y=0.0)
        self.space.law_db = loop.laws
        self.causal = CausalEngine(core)
        self.social = SocialEngine(core)
        self.predictor = ExperiencePredictor(core, db_path=db_path, conn=conn)
        self.afford = AffordanceEngine(core)
        self.imagination = ImaginationEngine(core, social=self.social, floor_y=0.0)
        self.tasks = None
        self.dual_agent = None
        self.mystery_queue = deque(maxlen=500)
        self.foresight = ForesightEngine(core, loop, space=self.space, horizon_steps=horizon_steps, dt=dt, db_path=db_path)
        self.last_forecast = None
        self.foresight.dual_agent = self.dual_agent
        self.foresight.predictor = self.predictor
        if self.dual_agent is not None:
            self.dual_agent.foresight = self.foresight
        self.limbic = LimbicEngine(core, self.space, loop, self.predictor, self.social, self.foresight, db_path=db_path)

        # Канал стратегической цели от LLM: цель + волевой бюджет риска (risk_budget in 0.0..1.0)
        self.active_goal: Optional[dict] = None

    def set_strategic_goal(self, goal_pos: Optional[List[float]] = None, target_id: Optional[int] = None,
                           risk_budget: float = 0.0, label: str = "STRATEGIC_GOAL",
                           tick: int = 0, note: str = "") -> dict:
        self.active_goal = {
            "label": str(label),
            "goal_pos": [float(x) for x in goal_pos[:3]] if goal_pos is not None else None,
            "target_id": int(target_id) if target_id is not None else None,
            "risk_budget": float(np.clip(float(risk_budget), 0.0, 1.0)),
            "set_tick": int(tick),
            "note": str(note),
        }
        return dict(self.active_goal)

    def clear_strategic_goal(self):
        self.active_goal = None

    def _emit_mystery(self, *args, **kwargs):
        if self.dual_agent is not None and hasattr(self.dual_agent, "bookmark_mystery"):
            return self.dual_agent.bookmark_mystery(*args, **kwargs)
        self.mystery_queue.append({"args": args, "kwargs": kwargs})

    def _spinal_reflex(self, iid: int, self_id: int):
        inst = self.core.instances.get(iid)
        me = self.core.instances.get(self_id)
        if inst is None or me is None:
            return None
        rel = inst.coords - me.coords
        x, z = float(rel[0]), float(rel[2])
        vz = float(inst.velocity[2])
        if abs(x) < 0.85 and 0.0 < z < 4.0 and vz < -3.0:
            tti = z / abs(vz)
            return f"УКЛОНЕНИЕ! Объект #{iid} через {tti:.2f} с (Z={z:.2f}м, Vz={vz:.1f}м/с)"
        return None

    def _estimate_impact_threat(self, other_id: int, self_id: int) -> float:
        other = self.core.instances.get(other_id)
        me = self.core.instances.get(self_id)
        if other is None or me is None:
            return 0.5
        rel_v = float(np.linalg.norm(other.velocity - me.velocity))
        ke_proxy = float(other.mass) * (rel_v ** 2)
        return round(float(np.clip(0.20 + np.log1p(ke_proxy) / 10.0, 0.15, 1.0)), 3)

    def step_hierarchy(self, tick: int, self_id: int,
                       active_ids: Optional[List[int]] = None,
                       exit_pos: Optional[List[float]] = None,
                       task_target_id: Optional[int] = None) -> dict:
        t0 = time.perf_counter()
        me = self.core.instances[self_id]
        goal = self.active_goal
        risk_budget = float(goal["risk_budget"]) if goal is not None else 0.0
        eff_goal_pos = exit_pos or (goal["goal_pos"] if (goal and goal.get("goal_pos")) else None)

        # === ЭТАЖ 0: Спинномозговой реактивный рефлекс (< 0.3 мс, ближняя зона Z < 4м) ===
        for iid, inst in self.core.instances.items():
            if iid == self_id or inst.space_id != me.space_id:
                continue
            reflex = self._spinal_reflex(iid, self_id)
            if reflex:
                threat_lvl = self._estimate_impact_threat(iid, self_id)
                if goal is not None and risk_budget >= max(0.95, threat_lvl):
                    return {
                        "floor": "0 -> GOAL", "mode": "GOAL_OVERRIDE_THROUGH_RISK",
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "goal": goal, "threat_level": threat_lvl, "risk_budget": risk_budget,
                        "overridden_mode": "SPINAL_REFLEX",
                        "action": f"ВОЛЕВОЙ ПРОХОД К ЦЕЛИ «{goal['label']}» сквозь риск ({threat_lvl:.2f} <= {risk_budget:.2f})",
                    }
                self._emit_mystery(
                    tick, iid, iid, inst.coords, inst.velocity,
                    surprise=25.0, kind="anomaly",
                    note="Экстренное уклонение спинного мозга"
                )
                out = {
                    "floor": 0, "mode": "SPINAL_REFLEX",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "action": reflex,
                }
                if goal is not None:
                    out.update({"goal_blocked": True, "goal": goal, "threat_level": threat_lvl, "risk_budget": risk_budget})
                return out

        # === ЭТАЖ 0.5: Предиктивное уклонение Foresight (+250 мс вперёд) ===
        forecast = self.foresight.predict_horizon(tick)
        self.last_forecast = forecast
        for ev in forecast["upcoming_events"]:
            if ev["type"] == "FUTURE_IMPACT":
                a_id, b_id = ev["a"], ev["b"]
                if self_id in (a_id, b_id):
                    other = b_id if a_id == self_id else a_id
                    threat_lvl = self._estimate_impact_threat(other, self_id)
                    if goal is not None and risk_budget > 0.0 and threat_lvl <= risk_budget:
                        return {
                            "floor": "0.5 -> GOAL", "mode": "GOAL_OVERRIDE_THROUGH_RISK",
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "goal": goal, "threat_level": threat_lvl, "risk_budget": risk_budget,
                            "overridden_mode": "PREVENTIVE_DODGE", "incoming_id": other, "incoming_ms": ev["in_ms"],
                            "action": f"ВОЛЕВОЙ ПРОХОД К ЦЕЛИ «{goal['label']}» с минимизацией контакта с #{other} (риск {threat_lvl:.2f} <= {risk_budget:.2f})",
                        }
                    out = {
                        "floor": 0.5, "mode": "PREVENTIVE_DODGE",
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "incoming_ms": ev["in_ms"],
                        "incoming_id": other,
                        "action": f"ПРЕДИКТИВНОЕ УКЛОНЕНИЕ: через {ev['in_ms']} мс столкновение с #{other}",
                    }
                    if goal is not None:
                        out.update({"goal_blocked": True, "goal": goal, "threat_level": threat_lvl, "risk_budget": risk_budget})
                    return out

        # === ЭТАЖ 2: Оценка сцены через накопленный Опыт ===
        eval_res = self.predictor.evaluate_focus(active_ids=active_ids)

        if not eval_res["is_safe"]:
            hz = eval_res["primary_hazard"]
            src = self.core.instances[hz["source_id"]]
            threat_lvl = round(float(np.clip(abs(float(hz.get("expected_val", -20.0))) / 80.0, 0.1, 1.0)), 3)

            if goal is not None and risk_budget > 0.0 and threat_lvl <= risk_budget:
                plan = None
                if src.is_agent:
                    plan = self.imagination.plan_with_budget(
                        self.afford, actor_id=self_id, threat_id=hz["source_id"],
                        goal_pos=eff_goal_pos or list((5.0, 0.2, 2.0)), max_think_ms=300.0
                    )["best"]
                return {
                    "floor": "2 -> GOAL", "mode": "GOAL_OVERRIDE_THROUGH_RISK",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "goal": goal, "hazard": hz, "plan": plan,
                    "threat_level": threat_lvl, "risk_budget": risk_budget,
                    "action": f"ВОЛЕВОЙ ПРОХОД К ЦЕЛИ «{goal['label']}» несмотря на риск {threat_lvl:.2f} (лимит {risk_budget:.2f})",
                }

            if src.is_agent:
                plan = self.imagination.plan_with_budget(
                    self.afford, actor_id=self_id, threat_id=hz["source_id"],
                    goal_pos=eff_goal_pos or list((5.0, 0.2, 2.0)), max_think_ms=500.0
                )
                out = {
                    "floor": "2 -> 3", "mode": "ACTIVE_THREAT_EVASION",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "hazard": hz, "plan": plan["best"],
                }
                if goal is not None:
                    out.update({"goal_blocked": True, "goal": goal, "threat_level": threat_lvl, "risk_budget": risk_budget})
                return out

            out = {
                "floor": "2 -> 3", "mode": "PREVENTIVE_HAZARD_REMOVAL",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "hazard": hz,
                "action": f"Срочно убрать #{hz['source_id']} от #{hz['target_id']} (ущерб {hz['expected_val']})",
            }
            if goal is not None:
                out.update({"goal_blocked": True, "goal": goal, "threat_level": threat_lvl, "risk_budget": risk_budget})
            return out

        # === ЭТАЖ 3: Бытовые и стратегические цели ===
        eff_target_id = task_target_id if task_target_id is not None else (goal["target_id"] if goal else None)
        if eff_target_id is not None and self.tasks is not None:
            t_plan = self.tasks.plan_reach_and_act(self_id, eff_target_id, new_state=1)
            return {
                "floor": 3, "mode": "EVERYDAY_TOOL_TASK",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "plan": t_plan,
            }

        if goal is not None and (goal.get("goal_pos") is not None or goal.get("target_id") is not None):
            return {
                "floor": 3, "mode": "STRATEGIC_GOAL_PURSUIT",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "goal": goal,
                "action": f"Движение к цели «{goal['label']}» (risk_budget={risk_budget:.2f})",
            }

        if eval_res["utilities"]:
            return {
                "floor": 2, "mode": "SAFE_UTILITY_OBSERVED",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "utilities": eval_res["utilities"],
            }

        # === ЭТАЖ 4: Внутренние потребности, Любопытство, Социализация и Осмысление ===
        if self.dual_agent is not None: self.dual_agent.tick_calm()
        drives = self.limbic.evaluate_drives(tick=tick, self_id=self_id, forecast=forecast)
        dom = drives["dominant"]
        mode_name = f"DRIVE_{dom.drive}" if dom is not None else "CALM_REFLECTION"
        return {
            "floor": 4, "mode": mode_name,
            "dominant_drive": dom,
            "drives": drives,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
