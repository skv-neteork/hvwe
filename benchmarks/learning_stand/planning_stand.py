"""Планирование через воображение. Задача: толчком доставить куб в цель через стол с масляным пятном и открытыми краями.
Руки: A — без воображения (первый план «по паспорту»), B — воображение на модели по умолчанию, C — воображение на выученной модели
(разреженная карта физики мест + риск из карты + адаптивный шаг). До 4 реальных попыток; после неудачи все правят скорость по итогу.
Запуск: python planning_stand.py [--seeds 20] [--tasks 15]"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from stand2 import make_world, hidden_of, H2, facts2, make_episodes, estimate_state
from model import rollout, rollout_adaptive, cell, G, DEFAULT, NC
from hvwe.physics_map import PlacePhysics
from hvwe.planning import plan_by_imagination
from hvwe.callosum_v2 import Callosum

TOL, ATT = 0.06, 4


def learned_model(seed, n_learn, real_hidden):
    """Опыт (n_learn эпизодов) -> HVWE-убеждения -> РАЗРЕЖЕННАЯ карта физики места; риск/важность выводятся автоматически."""
    eps, real = make_episodes(seed, n_learn, real_hidden, both_sides=True, keep_real=True)
    H = H2()
    pm = PlacePhysics()
    for ep in eps:
        H.learn(ep, None, facts2(ep))
        if ep["fell"] and ep["kind"] == "push":
            P = ep["obs_pos"]
            on = np.where(P[:, 2] > 0.43)[0]
            pm.register_fall(1, float(np.clip(P[on[-1], 0], -0.99, 0.99)) if len(on) else 0.0)
    for k, b in enumerate(H.mu):
        pm.update(pm.key(1, k * 0.2 - 0.9), "mu", b.mean(), b.std())
    pm.update(pm.key(1, 0.0), "e", H.e.mean(), H.e.std())
    pm.auto_mark(1)
    mu = [pm.lookup(pm.key(1, k * 0.2 - 0.9), "mu") for k in range(NC)]
    return real, pm, (mu, pm.lookup(pm.key(1, 0.0), "e"), H.c.median())


def make_task(rng, world):
    """70% задач стартуют на масляной половине (экспериментатор знает мир; планировщик — нет)."""
    side = -1 if world["oil"] == "L" else 1
    while True:
        x0, y0 = float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.25, 0.25))
        if rng.random() < 0.7:
            x0 = side * abs(x0)
        d, a = float(rng.uniform(0.5, 1.0)), float(rng.uniform(0, 2 * math.pi))
        tx, ty = x0 + d * math.cos(a), y0 + d * math.sin(a)
        if abs(tx) <= 0.85 and abs(ty) <= 0.3:
            return dict(x0=x0, y0=y0, tx=tx, ty=ty, d=d, ang=a)


def propose(task):
    return dict(angle=task["ang"], speed=math.sqrt(2 * 0.30 * G * task["d"]))     # «по паспорту»: трение 0.3


def make_imagine(task, params, prio=None, stats=None):
    mu, e, c = params

    def imagine(plan):
        vx, vy = plan["speed"] * math.cos(plan["angle"]), plan["speed"] * math.sin(plan["angle"])
        if prio is not None:
            tr, fell, steps = rollout_adaptive(task["x0"], task["y0"], vx, vy, mu, e, c, prio)
        else:
            tr, fell = rollout(task["x0"], task["y0"], vx, vy, mu, e, c, dt=1 / 60)
            steps = 180
        if stats is not None:
            stats["steps"] = stats.get("steps", 0) + steps
        fin, w = tr[-1, :2], []
        dist = float(np.hypot(fin[0] - task["tx"], fin[1] - task["ty"]))
        if fell:
            k = int(np.argmax(tr[:, 2] < 0.449))
            w.append(dict(step=k, kind="fall", anchor=cell(float(tr[k, 0])), detail="упадёт с края"))
        if np.abs(tr[:, 1]).max() >= 0.449:
            w.append(dict(step=int(np.argmax(np.abs(tr[:, 1]) >= 0.449)), kind="wall", anchor=None, detail="удар о борт"))
        slip = sorted({cell(float(x)) for x in tr[::3, 0] if mu[cell(float(x))] < 0.18})
        if slip:
            w.append(dict(step=0, kind="slippery", anchor=slip, detail="скользкие клетки на пути"))
        pred = float(np.hypot(fin[0] - task["x0"], fin[1] - task["y0"]))
        if dist > TOL:
            w.append(dict(step=len(tr) - 1, kind="miss", anchor=None, detail=dict(dist=dist, pred_travel=pred, need=task["d"])))
        return dict(ok=(not fell and dist <= TOL and not any(x["kind"] == "wall" for x in w)), warnings=w, dist=dist, fell=fell)
    return imagine


def revise(plan, res):
    """«LLM» правит скорость по предупреждениям: недолёт/перелёт — пропорция по закону v^2 ~ путь; падение — тише."""
    s = plan["speed"]
    for w in res["warnings"]:
        if w["kind"] == "miss" and w["detail"]["pred_travel"] > 1e-3:
            s *= float(np.clip(math.sqrt(w["detail"]["need"] / w["detail"]["pred_travel"]), 0.5, 1.6))
        elif w["kind"] == "miss":
            s *= 1.5
    if res["fell"]:
        s *= 0.75
    return dict(angle=plan["angle"], speed=s)


def run_task(real, rng, task, mode, params, prio, cc, stats):
    """План строится один раз (в A — по паспорту; в B/C — воображением); реальные промахи правят множитель скорости gain у всех рук."""
    out = dict(attempts=0, success=False, falls=0, collisions=0, first=False, iters=0)
    plan = propose(task)
    if mode != "A":
        plan, hist = plan_by_imagination(lambda: propose(task), make_imagine(task, params, prio if mode == "C" else None, stats), revise, 4, cc)
        out["iters"] = len(hist)
    gain = 1.0
    for att in range(ATT):
        sp = plan["speed"] * gain
        ep = real.episode("push", task["x0"], task["y0"], sp * math.cos(plan["angle"]), sp * math.sin(plan["angle"]), rng)
        out["attempts"] += 1
        tr = ep["truth"]
        d_fin = float(np.hypot(tr[-1, 0] - task["tx"], tr[-1, 1] - task["ty"]))
        out["falls"] += int(ep["fell"])
        out["collisions"] += int(np.abs(tr[:, 1]).max() >= 0.44)
        ok = (not ep["fell"]) and d_fin <= 0.10
        if att == 0:
            out["first"] = ok
        if ok:
            out["success"] = True
            break
        P = ep["obs_pos"]
        trav = float(np.hypot(P[-1, 0] - task["x0"], P[-1, 1] - task["y0"]))
        gain *= 0.7 if ep["fell"] else float(np.clip(math.sqrt(task["d"] / max(trav, 0.03)), 0.4, 2.5))
    return out


def run_seed(seed, n_tasks, out):
    rng = np.random.default_rng(10_000 + seed)
    world = make_world(rng)
    real, pm, learned = learned_model(seed, 40, hidden_of(world))
    prio = lambda x: pm.priority(1, x, 0.0)
    fine_steps = {}
    for mode, params in (("A", None), ("B", (list(DEFAULT["mu"]), DEFAULT["e"], DEFAULT["c"])), ("C", learned)):
        r2 = np.random.default_rng(900 + seed)
        tasks_rng = np.random.default_rng(300 + seed)
        cc = Callosum() if mode != "A" else None
        stats = {}
        t0 = time.perf_counter()
        for i in range(n_tasks):
            task = make_task(tasks_rng, world)
            res = run_task(real, r2, task, mode, params, prio, cc, stats)
            out.write(json.dumps(dict(seed=seed, mode=mode, task=i, **res, steps=stats.get("steps", 0), stored_cells=pm.n_cells, base_cells=pm.n_base_cells,
                                      marked=len(pm.focus), world=world)) + "\n")
    real.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--tasks", type=int, default=15)
    a = ap.parse_args()
    t0 = time.time()
    with open(HERE / "results_plan.jsonl", "w") as f:
        for s in range(a.seeds):
            run_seed(s, a.tasks, f)
        print("done", round(time.time() - t0, 1), "s")
