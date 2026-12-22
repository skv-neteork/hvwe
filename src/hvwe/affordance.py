import numpy as np
from typing import List, Dict, Set


class AffordanceEngine:
    """
    Ступенчатый генератор гипотез по физике и 3D-габаритам (без имён объектов!):
    - Волна 1: быстрые одношаговые действия под рукой.
    - Волна 2: веер обходных траекторий (12 углов) + предметы подальше.
    - Волна 3: двухшаговые комбинации (ступенька «низкий ящик -> высокий шкаф», «бросок + рывок / укрытие»).
    """
    def __init__(self, core, max_lift_mass: float = 12.0, max_push_mass: float = 45.0,
                 max_throw_mass: float = 4.0, max_jump_top: float = 1.30):
        self.core = core
        self.max_lift_mass = max_lift_mass
        self.max_push_mass = max_push_mass
        self.max_throw_mass = max_throw_mass
        self.max_jump_top = max_jump_top  # с пола человек запрыгивает максимум на 1.30 м

    def _exit_vel(self, actor_coords: np.ndarray, exit_goal: List[float], speed: float = 2.6) -> List[float]:
        to_exit = np.asarray(exit_goal, dtype=np.float32) - actor_coords
        to_exit[1] = 0.0
        d = float(np.linalg.norm(to_exit))
        return ((to_exit / d) * speed).tolist() if d > 1e-3 else [0.0, 0.0, 0.0]

    def generate_wave_1(self, actor_id: int, threat_id: int, exit_goal: List[float],
                        fragile_bps: Set[int] = frozenset(), near_dist: float = 2.2) -> List[Dict]:
        """Волна 1: очевидные быстрые решения в радиусе вытянутой руки."""
        actor = self.core.instances.get(actor_id)
        if actor is None:
            return []

        run_v = self._exit_vel(actor.coords, exit_goal, 2.6)
        opts = [{"label": "Бежать напрямик к выходу", "mode": "run", "action_vel": run_v, "tool_id": None, "wave": 1}]

        for iid, obj in self.core.instances.items():
            if iid in (actor_id, threat_id) or obj.is_agent:
                continue
            if float(np.linalg.norm(obj.coords - actor.coords)) > near_dist:
                continue

            hx, hy, hz = float(obj.half_extents[0]), float(obj.half_extents[1]), float(obj.half_extents[2])
            top_y = float(obj.coords[1] + hy)
            width, height, mass = max(hx, hz) * 2.0, hy * 2.0, float(obj.mass)
            is_fragile = obj.blueprint_id in fragile_bps

            if 0.45 <= top_y <= self.max_jump_top and hx >= 0.25 and hz >= 0.25 and mass >= 3.0:
                opts.append({"label": f"Запрыгнуть на объект #{iid} (высота {top_y:.2f}м)", "mode": "climb", "tool_id": iid, "wave": 1})

            if mass <= self.max_lift_mass and width >= 0.40 and height >= 0.40 and not is_fragile:
                opts.append({"label": f"Закрыться объектом #{iid} как щитом", "mode": "shield", "tool_id": iid,
                             "action_vel": [run_v[0] * 0.85, 0.0, run_v[2] * 0.85], "wave": 1})

            if 8.0 <= mass <= self.max_push_mass and width >= 0.70:
                opts.append({"label": f"Перегородить путь объектом #{iid}", "mode": "barricade", "tool_id": iid,
                             "action_vel": [run_v[0] * 0.9, 0.0, run_v[2] * 0.9], "wave": 1})

        return opts

    def generate_wave_2(self, actor_id: int, threat_id: int, exit_goal: List[float]) -> List[Dict]:
        """Волна 2: веер манёвров уклонения под 12 углами + броски лёгких предметов + дальние укрытия."""
        actor = self.core.instances.get(actor_id)
        if actor is None:
            return []

        opts = []
        # 12 направлений рывка по кругу (поиск обходной дуги)
        for deg in range(0, 360, 30):
            rad = np.deg2rad(deg)
            vx, vz = float(np.cos(rad) * 2.8), float(np.sin(rad) * 2.8)
            opts.append({"label": f"Обходной манёвр под углом {deg}°", "mode": "run",
                         "action_vel": [vx, 0.0, vz], "tool_id": None, "wave": 2})

        run_v = self._exit_vel(actor.coords, exit_goal, 2.6)
        for iid, obj in self.core.instances.items():
            if iid in (actor_id, threat_id) or obj.is_agent:
                continue
            dist = float(np.linalg.norm(obj.coords - actor.coords))
            top_y = float(obj.coords[1] + obj.half_extents[1])

            # Бросок любого лёгкого предмета (включая хрупкую вазу, если прижало!)
            if float(obj.mass) <= self.max_throw_mass and dist <= 3.0:
                opts.append({"label": f"Бросить/отпугнуть объектом #{iid} и бежать", "mode": "repel_throw",
                             "tool_id": iid, "action_vel": run_v, "wave": 2})

            # Дальние укрытия (от 2.2 до 5.0 м)
            if 2.2 < dist <= 5.0 and 0.65 <= top_y <= self.max_jump_top:
                opts.append({"label": f"Добежать до дальнего укрытия #{iid}", "mode": "climb", "tool_id": iid, "wave": 2})

        return opts

    def generate_wave_3_combos(self, actor_id: int, threat_id: int, exit_goal: List[float]) -> List[Dict]:
        """
        Волна 3 (Глубокий поиск / Инсайт): двухшаговые комбинации двух предметов!
        1) «Подставить подвижный предмет A как ступеньку к слишком высокому предмету B и залезть на B».
        2) «Отвлечь/оглушить броском предмета A -> залезть на дальнее укрытие B».
        """
        actor = self.core.instances.get(actor_id)
        if actor is None:
            return []

        opts = []
        items = [
            (iid, obj) for iid, obj in self.core.instances.items()
            if iid not in (actor_id, threat_id) and not obj.is_agent
        ]

        for a_id, a in items:
            a_top = float(a.coords[1] + a.half_extents[1])
            a_height = float(a.half_extents[1] * 2.0)

            for b_id, b in items:
                if a_id == b_id:
                    continue
                b_top = float(b.coords[1] + b.half_extents[1])

                # Комбинация 1 (Задача Кёлера): B слишком высокий (> max_jump_top),
                # но если придвинуть подвижный ящик A, суммарный прыжок с A достаёт до B!
                if (b_top > self.max_jump_top
                        and float(a.mass) <= self.max_push_mass
                        and 0.30 <= a_height <= self.max_jump_top
                        and (b_top - a_height) <= self.max_jump_top
                        and float(b.half_extents[0]) >= 0.30):
                    opts.append({
                        "label": f"КОМБО: Придвинуть #{a_id} как ступеньку к высокому #{b_id} и залезть наверх!",
                        "mode": "step_climb_combo",
                        "tool_id": a_id,
                        "second_tool_id": b_id,
                        "wave": 3,
                    })

                # Комбинация 2: Бросить лёгкий предмет A для задержки собаки -> забраться на предмет B
                if float(a.mass) <= self.max_throw_mass and 0.65 <= b_top <= self.max_jump_top:
                    opts.append({
                        "label": f"КОМБО: Отпугнуть броском #{a_id} -> запрыгнуть на #{b_id}",
                        "mode": "throw_then_climb",
                        "tool_id": a_id,
                        "second_tool_id": b_id,
                        "wave": 3,
                    })

        return opts
