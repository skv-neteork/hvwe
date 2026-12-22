import numpy as np
from typing import Dict, List, Optional, Tuple

class MechanismSolver:
    @staticmethod
    def simulate_hinge(hinge_pos: Tuple[float, float, float], leaf_length: float, leaf_height: float,
                       leaf_thick: float, start_deg: float, target_deg: float,
                       obstacles: List[dict], steps: int = 18) -> dict:
        hx, hy, hz = float(hinge_pos[0]), float(hinge_pos[1]), float(hinge_pos[2])
        angles = np.linspace(float(start_deg), float(target_deg), max(2, steps))
        last_free = float(start_deg)
        for ang in angles[1:]:
            rad = float(np.deg2rad(ang))
            dir_x, dir_z = float(np.cos(rad)), float(np.sin(rad))
            # Проверяем 5 контрольных точек вдоль полотна двери/крышки от петли до края
            for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
                px = hx + dir_x * (leaf_length * frac)
                pz = hz + dir_z * (leaf_length * frac)
                r_pad = 0.5 * leaf_thick
                for ob in obstacles:
                    oc = np.asarray(ob['pos'], dtype=np.float32)
                    ohe = np.asarray(ob['half_extents'], dtype=np.float32)
                    if (abs(px - float(oc[0])) <= float(ohe[0]) + r_pad and
                        abs(hy - float(oc[1])) <= float(ohe[1]) + 0.5 * leaf_height and
                        abs(pz - float(oc[2])) <= float(ohe[2]) + r_pad):
                        return {
                            'full_open': False, 'max_angle_deg': round(last_free, 1),
                            'blocked_by': ob.get('name', 'obstacle'),
                            'clearance_angle_ratio': round(abs(last_free - start_deg) / max(1e-3, abs(target_deg - start_deg)), 3),
                        }
            last_free = float(ang)
        return {'full_open': True, 'max_angle_deg': round(float(target_deg), 1), 'blocked_by': None, 'clearance_angle_ratio': 1.0}

    @staticmethod
    def project_slider(origin: np.ndarray, axis: np.ndarray, pos: np.ndarray, vel: np.ndarray,
                       max_travel: float) -> Tuple[np.ndarray, np.ndarray, bool]:
        ax = np.asarray(axis, dtype=np.float32)
        ax_n = ax / (float(np.linalg.norm(ax)) + 1e-6)
        rel = float(np.dot(pos - origin, ax_n))
        clamped = float(np.clip(rel, 0.0, max_travel))
        hit_stop = (rel < -1e-4 or rel > max_travel + 1e-4)
        new_pos = (origin + ax_n * clamped).astype(np.float32)
        v_proj = float(np.dot(vel, ax_n))
        if (clamped <= 0.0 and v_proj < 0.0) or (clamped >= max_travel and v_proj > 0.0):
            v_proj = 0.0
        new_vel = (ax_n * v_proj).astype(np.float32)
        return new_pos, new_vel, hit_stop

    @staticmethod
    def apply_tether(pos_a: np.ndarray, vel_a: np.ndarray, mass_a: float,
                     pos_b: np.ndarray, vel_b: np.ndarray, mass_b: float, max_len: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        diff = pos_b - pos_a
        dist = float(np.linalg.norm(diff))
        if dist <= max_len + 1e-5 or dist < 1e-6:
            return pos_b, vel_a, vel_b, False
        n = (diff / dist).astype(np.float32)
        new_pos_b = (pos_a + n * float(max_len)).astype(np.float32)
        rel_v = float(np.dot(vel_b - vel_a, n))
        if rel_v > 0.0:
            tot_m = max(1e-3, float(mass_a + mass_b))
            imp = rel_v * (float(mass_a * mass_b) / tot_m)
            vel_a = (vel_a + n * (imp / max(1e-3, float(mass_a)))).astype(np.float32)
            vel_b = (vel_b - n * (imp / max(1e-3, float(mass_b)))).astype(np.float32)
        return new_pos_b, vel_a, vel_b, True

    @staticmethod
    def check_fluid_spill(vel_prev: np.ndarray, vel_curr: np.ndarray, dt: float,
                          fill_ratio: float = 0.85, g: float = 9.81) -> dict:
        if dt <= 1e-5:
            return {'spilled': False, 'tilt_deg': 0.0}
        dv_h = float(np.hypot(vel_curr[0] - vel_prev[0], vel_curr[2] - vel_prev[2]))
        accel_h = dv_h / dt
        # Угол наклона зеркала свободной поверхности жидкости: tan(theta) = a_horiz / g
        surface_deg = float(np.rad2deg(np.arctan2(accel_h, g)))
        # Чем полнее сосуд (fill_ratio -> 1.0), тем меньший угол наклона вызывает перелив через край!
        critical_deg = max(3.0, 45.0 * (1.0 - float(np.clip(fill_ratio, 0.0, 0.98))))
        return {
            'spilled': bool(surface_deg > critical_deg),
            'surface_tilt_deg': round(surface_deg, 1),
            'critical_deg': round(critical_deg, 1),
        }
