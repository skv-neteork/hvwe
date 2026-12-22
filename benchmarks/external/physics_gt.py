"""Эталон из PyBullet (pip install pybullet). Не использует код HVWE."""
from __future__ import annotations

from scenarios import G, MU, Scenario

try:
    import pybullet as p
except ImportError:  # pragma: no cover
    p = None

DT = 1.0 / 480.0


def available() -> bool:
    return p is not None


def _world():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -G, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    return cid


def _box(cid, half, pos, mass, mu=MU, restitution=0.0):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=cid)
    body = p.createMultiBody(mass, col, basePosition=pos, physicsClientId=cid)
    p.changeDynamics(body, -1, lateralFriction=mu, restitution=restitution, linearDamping=0, angularDamping=0, physicsClientId=cid)
    return body


def _floor(cid):
    # PyBullet перемножает трение контактных пар: у пола 1.0, у тела MU -> эффективный коэффициент MU
    col = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=cid)
    fl = p.createMultiBody(0, col, physicsClientId=cid)
    p.changeDynamics(fl, -1, lateralFriction=1.0, restitution=0.0, physicsClientId=cid)
    return fl


def truth_slide(s: Scenario) -> float:
    cid = _world()
    try:
        _floor(cid)
        b = _box(cid, [0.05] * 3, [0, 0, 0.05], 1.0)
        p.resetBaseVelocity(b, [s.params["v"], 0, 0], physicsClientId=cid)
        for _ in range(int(6 / DT)):
            p.stepSimulation(physicsClientId=cid)
            if abs(p.getBaseVelocity(b, physicsClientId=cid)[0][0]) < 1e-3:
                break
        return p.getBasePositionAndOrientation(b, physicsClientId=cid)[0][0] * 100.0  # см
    finally:
        p.disconnect(cid)


def truth_tip(s: Scenario) -> bool:
    cid = _world()
    try:
        _box(cid, [0.5, 0.5, 0.4], [0, 0, 0.4], 0.0)   # статичный стол (масса 0)
        b = _box(cid, [0.1] * 3, [s.params["d"], 0, 0.9], 1.0)
        _floor(cid)
        for _ in range(int(2.0 / DT)):
            p.stepSimulation(physicsClientId=cid)
        return p.getBasePositionAndOrientation(b, physicsClientId=cid)[0][2] < 0.7
    finally:
        p.disconnect(cid)


def truth_collision(s: Scenario) -> float:
    cid = _world()
    try:
        _floor(cid)
        # PyBullet перемножает restitution пары: A=0.4, B=1.0 -> 0.4 (как в формулировке задачи)
        a = _box(cid, [0.05] * 3, [-0.5, 0, 0.05], 1.0, restitution=0.4)
        b = _box(cid, [0.05] * 3, [0, 0, 0.05], s.params["m"], restitution=1.0)
        p.resetBaseVelocity(a, [s.params["v"], 0, 0], physicsClientId=cid)
        for _ in range(int(0.8 / DT)):
            p.stepSimulation(physicsClientId=cid)
        return p.getBasePositionAndOrientation(b, physicsClientId=cid)[0][0] * 100.0
    finally:
        p.disconnect(cid)


TRUTH = {"slide": truth_slide, "tip": truth_tip, "collision": truth_collision}


def fill_truth(scenarios):
    for s in scenarios:
        s.truth = TRUTH[s.kind](s)
    return scenarios
