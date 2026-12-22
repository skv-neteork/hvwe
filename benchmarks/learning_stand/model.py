"""Лёгкая модель мира стенда: кинематика скольжения по клеткам x, борта (упругость), край стола по центру масс, баллистика
падения. Общий «движок прогноза» для всех рук; различается только то, КАК рука получает параметры.
Параметры: mu[клетка] (10 клеток по 0.2 м), e (упругость), c (смещение центра масс по x)."""
import math
import numpy as np

G, TABLE_Z, HALF, FLOOR_Z = 9.81, 0.4, 0.05, 0.05
NC, YW = 10, 0.45
DEFAULT = dict(mu=[0.30] * NC, e=0.2, c=0.0)   # «откалиброванный по паспорту» симулятор: однородный куб, трение 0.3


def cell(x):
    return min(NC - 1, max(0, int((x + 1.0) / 0.2)))


def rollout(x, y, vx, vy, mu, e, c, T=3.0, dt=1 / 180, fps=30):
    """Возвращает (traj[(n,3)] геометрического центра, упал_ли)."""
    n_fr, spf = int(round(T * fps)) + 1, max(1, int(round(1.0 / (fps * dt))))
    out = np.empty((n_fr, 3))
    z, fell, tf, t, fvx, fvy, zf = TABLE_Z + HALF, False, 0.0, 0.0, 0.0, 0.0, TABLE_Z + HALF
    for k in range(n_fr):
        out[k, 0], out[k, 1], out[k, 2] = x, y, z
        for _ in range(spf):
            t += dt
            if not fell:
                sp = math.hypot(vx, vy)
                if sp > 0.0:
                    dv = mu[cell(x)] * G * dt
                    if dv >= sp:
                        vx = vy = 0.0
                    else:
                        f = (sp - dv) / sp
                        vx *= f
                        vy *= f
                x += vx * dt
                y += vy * dt
                if y > YW and vy > 0 or y < -YW and vy < 0:
                    y = YW if y > 0 else -YW
                    vy = -e * vy
                if x + c > 1.0 or x + c < -1.0:
                    fell, tf, fvx, fvy = True, t, vx, vy
            else:
                x += fvx * dt
                y += fvy * dt
                z = max(FLOOR_Z, zf - 0.5 * G * (t - tf) ** 2)
    return out, fell


def estimate_state(obs_pos, obs_vel, fps=30):
    """Общее «восприятие»: начальное состояние по первым 4 кадрам (линейная аппроксимация скорости к t=0)."""
    t = np.arange(4) / fps
    v = [np.polyfit(t, obs_vel[:4, a], 1)[1] for a in (0, 1)]
    if math.hypot(*v) < 0.12:
        v = [0.0, 0.0]
    return float(obs_pos[0, 0]), float(obs_pos[0, 1]), float(v[0]), float(v[1])


class GridBelief:
    """Апостериор параметра на сетке: априор + данные + подсказки (гипотезы LLM как слабые гауссовы псевдонаблюдения)."""

    def __init__(self, grid, prior_lp):
        self.g, self.base = np.asarray(grid, float), np.asarray(prior_lp, float)
        self.data, self.hints = np.zeros_like(self.g), {}

    def gauss(self, m, s):
        return -0.5 * ((self.g - m) / s) ** 2

    def update_gauss(self, m, s):
        self.data += self.gauss(m, s)

    def update_fell(self, e_edge, fell, side=1, width=0.002, eps=0.03):
        """Порог: упал <=> side*c > e_edge (сглажено; side=±1 — у какого края). Правдоподобие «упал/не упал»."""
        pf = 1 / (1 + np.exp(-(side * self.g - e_edge) / width))
        pf = eps + (1 - 2 * eps) * pf
        self.data += np.log(pf if fell else 1 - pf)

    def post(self, hints=True):
        lp = self.base + self.data + (sum(self.hints.values()) if hints and self.hints else 0.0)
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def mean(self):
        return float(self.post() @ self.g)

    def std(self):
        p = self.post()
        return float(math.sqrt(max(0.0, p @ (self.g - p @ self.g) ** 2)))

    def median(self, hints=True):
        return float(self.g[min(len(self.g) - 1, int(np.searchsorted(np.cumsum(self.post(hints)), 0.5)))])


def rollout_adaptive(x, y, vx, vy, mu, e, c, prio=None, T=3.0, dt=1 / 60, fps=30, fine_at=0.6, refine=4):
    """Как rollout, но шаг дробится в refine раз там, где приоритет места (риск/важность) >= fine_at: «мельче проверки у опасного».
    Возвращает (traj, упал_ли, число шагов)."""
    n_fr = int(round(T * fps)) + 1
    out = np.empty((n_fr, 3))
    z, fell, tf, t, fvx, fvy, zf, steps = TABLE_Z + HALF, False, 0.0, 0.0, 0.0, 0.0, TABLE_Z + HALF, 0
    for k in range(n_fr):
        out[k, 0], out[k, 1], out[k, 2] = x, y, z
        rem = 1.0 / fps
        while rem > 1e-9:
            h = dt / refine if (prio is not None and not fell and prio(x) >= fine_at) else dt
            h = min(h, rem)
            rem -= h
            t += h
            steps += 1
            if not fell:
                sp = math.hypot(vx, vy)
                if sp > 0.0:
                    dv = mu[cell(x)] * G * h
                    if dv >= sp:
                        vx = vy = 0.0
                    else:
                        f = (sp - dv) / sp
                        vx *= f
                        vy *= f
                x += vx * h
                y += vy * h
                if y > YW and vy > 0 or y < -YW and vy < 0:
                    y = YW if y > 0 else -YW
                    vy = -e * vy
                if x + c > 1.0 or x + c < -1.0:
                    fell, tf, fvx, fvy = True, t, vx, vy
            else:
                x += fvx * h
                y += fvy * h
                z = max(FLOOR_Z, zf - 0.5 * G * (t - tf) ** 2)
    return out, fell, steps
