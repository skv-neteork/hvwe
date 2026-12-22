"""Скрытая «реальность» стенда: PyBullet. Подкорка получает ТОЛЬКО зашумлённые наблюдения (позиция, скорость, 30 Гц).
Скрытое: трение (масло слева x<0: 0.04, справа 0.30), смещение центра масс куба +c по x, упругость куба о бортики.
Стол 2.0x1.0 м, верх на z=0.4; куб 0.1 м, масса 1. Борта по y=±0.5 (высота 0.1), края x=±1 открыты (падение)."""
import numpy as np
import pybullet as p

TABLE_Z, HALF, FLOOR_Z = 0.4, 0.05, 0.05
HIDDEN = dict(mu_left=0.04, mu_right=0.30, com=0.03, e=0.6)
FPS, T_END, SIM_HZ = 30, 3.0, 240
POS_SIG, VEL_SIG = 0.002, 0.03


class Reality:
    def __init__(self, hidden=None):
        self.h = dict(HIDDEN, **(hidden or {}))
        self.cid = p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(1.0 / SIM_HZ, physicsClientId=self.cid)
        self._static()

    def _box(self, half, pos, mu, rest):
        s = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.cid)
        b = p.createMultiBody(0, s, basePosition=pos, physicsClientId=self.cid)
        p.changeDynamics(b, -1, lateralFriction=mu, restitution=rest, physicsClientId=self.cid)

    def _static(self):
        if self.h.get("cell_mu"):              # стол из 10 плит по 0.2 м, у каждой своё трение (теги поверхностей)
            for k, mu in enumerate(self.h["cell_mu"]):
                self._box([0.1, 0.5, 0.2], [-0.9 + 0.2 * k, 0, 0.2], mu, 0.0)
        else:
            self._box([0.5, 0.5, 0.2], [-0.5, 0, 0.2], self.h["mu_left"], 0.0)
            self._box([0.5, 0.5, 0.2], [0.5, 0, 0.2], self.h["mu_right"], 0.0)
        for s in (-1, 1):
            self._box([1.0, 0.01, 0.05], [0, s * 0.51, TABLE_Z + 0.05], 0.0, 1.0)
        fl = p.createCollisionShape(p.GEOM_BOX, halfExtents=[5, 5, 0.1], physicsClientId=self.cid)
        b = p.createMultiBody(0, fl, basePosition=[0, 0, -0.1], physicsClientId=self.cid)
        p.changeDynamics(b, -1, lateralFriction=0.5, restitution=0.0, physicsClientId=self.cid)

    def run(self, x, y, vx, vy, rng):
        """Куб (геометрический центр в x,y) получает скорость (vx,vy); 3 с наблюдений. Возвращает истину и шумные наблюдения."""
        c = self.h["com"]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[HALF] * 3, collisionFramePosition=[-c, 0, 0], physicsClientId=self.cid)
        # база тела = центр масс; геометрия смещена на -c, значит геометрический центр в x => база в x+c
        body = p.createMultiBody(1.0, col, basePosition=[x + c, y, TABLE_Z + HALF + 0.0005], physicsClientId=self.cid)
        p.changeDynamics(body, -1, lateralFriction=1.0, restitution=self.h["e"], linearDamping=0, angularDamping=0, physicsClientId=self.cid)
        p.resetBaseVelocity(body, [vx, vy, 0], physicsClientId=self.cid)
        n_frames, per = int(T_END * FPS) + 1, SIM_HZ // FPS
        tr = np.zeros((n_frames, 3))
        vel = np.zeros((n_frames, 3))
        for k in range(n_frames):
            pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=self.cid)
            v, _ = p.getBaseVelocity(body, physicsClientId=self.cid)
            # геометрический центр = база - R*[c,0,0]; при малых наклонах — сдвиг по x
            R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
            tr[k] = np.array(pos) - R @ np.array([c, 0, 0])
            vel[k] = v
            for _ in range(per):
                p.stepSimulation(physicsClientId=self.cid)
        p.removeBody(body, physicsClientId=self.cid)
        obs_pos = tr + rng.normal(0, POS_SIG, tr.shape)
        obs_vel = vel + rng.normal(0, VEL_SIG, vel.shape)
        return tr, obs_pos, obs_vel

    def episode(self, kind, x, y, vx, vy, rng, i=-1, e=None, side=1):
        tr, op, ov = self.run(x, y, vx, vy, rng)
        return dict(i=i, kind=kind, e=e, side=side, x0=x, y0=y, vx0=vx, vy0=vy, truth=tr, obs_pos=op, obs_vel=ov,
                    fell=bool(tr[-1, 2] < TABLE_Z - 0.05))

    def close(self):
        p.disconnect(self.cid)


def make_episodes(seed: int, n: int, hidden=None, both_sides=False, keep_real=False):
    """Эпизоды: ~60% толчков, ~40% «поставить у края». Одни и те же для всех рук. both_sides: края и +x, и -x."""
    rng = np.random.default_rng(seed)
    real = Reality(hidden)
    eps = []
    for i in range(n):
        side = 1
        if rng.random() < 0.4:
            kind, e = "place", float(rng.uniform(0.0, 0.07))
            if both_sides:
                side = 1 if rng.random() < 0.5 else -1
            x, y, vx, vy = side * (1.0 - e), float(rng.uniform(-0.3, 0.3)), 0.0, 0.0
        else:
            kind, e = "push", None
            x, y = float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.3, 0.3))
            th, sp = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0.4, 1.2))
            vx, vy = sp * np.cos(th), sp * np.sin(th)
        eps.append(real.episode(kind, x, y, vx, vy, rng, i=i, e=e, side=side))
    if keep_real:
        return eps, real
    real.close()
    return eps
