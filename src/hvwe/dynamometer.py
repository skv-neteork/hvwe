import numpy as np
from typing import Dict, List, Tuple
from .spatial_hash import query_pairs_radius


class VirtualDynamometer:
    """
    Зеркальная физика Подкорки: извлекает массу, трение и упругость
    напрямую из наблюдаемых на видео чужих контактов, скольжения и отскоков.
    """
    G = 9.81

    def __init__(self, core, law_db):
        self.core = core
        self.laws = law_db
        self._prev_vel: Dict[int, np.ndarray] = {}

    def reset_scene(self):
        self._prev_vel.clear()

    def observe_tick(self, visible_iids: set, dt: float) -> List[dict]:
        if dt <= 1e-5:
            return []
        discoveries: List[dict] = []
        vis = [self.core.instances[i] for i in visible_iids if i in self.core.instances and i != 1]

        # 1. Оценка трения (по торможению на опоре) и упругости (по отскоку по оси Y)
        for inst in vis:
            vp = self._prev_vel.get(inst.id)
            vc = inst.velocity
            if vp is not None:
                bp = self.core.blueprints.get(inst.blueprint_id)
                if (not inst.is_agent) and vp[1] < -1.0 and vc[1] > 0.3:
                    rest = float(np.clip(abs(vc[1]) / abs(vp[1]), 0.05, 0.95))
                    if bp is not None:
                        bp.props[5] = rest if np.isnan(bp.props[5]) else (0.7 * bp.props[5] + 0.3 * rest)
                        bp.props[4] = 0.15 if np.isnan(bp.props[4]) else min(float(bp.props[4]), 0.25)
                    discoveries.append({"kind": "BOUNCE_RESTITUTION", "iid": inst.id, "e": round(rest, 2)})

                if not inst.is_agent:
                    sp_prev = (float(vp[0]) ** 2 + float(vp[2]) ** 2) ** 0.5
                    sp_curr = (float(vc[0]) ** 2 + float(vc[2]) ** 2) ** 0.5
                    if sp_prev > 0.8 and 0.1 < sp_curr < sp_prev:
                        decel = (sp_prev - sp_curr) / dt
                        if 0.1 < decel < 15.0:
                            mu = float(np.clip(decel / self.G, 0.01, 1.2))
                            self.laws.register_law_hypothesis(
                                "friction", np.array([mu], dtype=np.float32),
                                scope=("bp", inst.blueprint_id), from_book=False
                            )
                            discoveries.append({"kind": "SLIDE_FRICTION", "bp_id": inst.blueprint_id, "mu": round(mu, 3)})

        # 2. Закон сохранения импульса на парных контактах через cKDTree (O(N log N) вместо O(N^2))
        passive_mov = [
            o for o in vis
            if (not o.is_agent) and (o.id in self._prev_vel)
            and ((float(o.velocity[0])**2 + float(o.velocity[1])**2 + float(o.velocity[2])**2) > 0.04)
        ]
        if len(passive_mov) >= 2:
            coords = np.array([o.coords for o in passive_mov], dtype=np.float32)
            hes = np.array([o.half_extents for o in passive_mov], dtype=np.float32)
            max_r = float(np.max(np.linalg.norm(hes, axis=1))) * 2.0 + 0.36
            for i, j in query_pairs_radius(coords, max_r).tolist():
                a, b = passive_mov[i], passive_mov[j]
                dx = float(a.coords[0]) - float(b.coords[0])
                dy = float(a.coords[1]) - float(b.coords[1])
                dz = float(a.coords[2]) - float(b.coords[2])
                rx = float(a.half_extents[0]) + float(b.half_extents[0])
                ry = float(a.half_extents[1]) + float(b.half_extents[1])
                rz = float(a.half_extents[2]) + float(b.half_extents[2])
                reach = (rx*rx + ry*ry + rz*rz) ** 0.5 + 0.35
                if dx*dx + dy*dy + dz*dz > reach * reach:
                    continue
                dva_vec = a.velocity - self._prev_vel[a.id]
                dvb_vec = b.velocity - self._prev_vel[b.id]
                dva_h = (float(dva_vec[0]) ** 2 + float(dva_vec[2]) ** 2) ** 0.5
                dvb_h = (float(dvb_vec[0]) ** 2 + float(dvb_vec[2]) ** 2) ** 0.5
                dot_h = float(dva_vec[0] * dvb_vec[0] + dva_vec[2] * dvb_vec[2])
                if dva_h > 0.6 and dvb_h > 0.6 and dot_h < -0.2 * dva_h * dvb_h:
                    ratio = float(np.clip(dva_h / dvb_h, 0.2, 5.0))
                    new_mb = float(np.clip(a.mass * ratio, 0.05, 500.0))
                    b.mass = 0.85 * b.mass + 0.15 * new_mb
                    bp_b = self.core.blueprints.get(b.blueprint_id)
                    if bp_b is not None:
                        bp_b.mass_default = b.mass
                    discoveries.append({"kind": "IMPULSE_MASS", "a": a.id, "b": b.id, "est_mass_b": round(b.mass, 2)})

        for inst in vis:
            self._prev_vel[inst.id] = inst.velocity.copy()
        return discoveries
