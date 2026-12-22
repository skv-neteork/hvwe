"""Планирование v2: обучение с одного промаха + учёт неопределённости + «слабое» место LLM (бильярд от борта).
Задачи: direct — толкнуть куб в цель; bank — толкнуть куб ОТ БОРТА (отскок, упругость) в цель, на пути масляное пятно.
Руки: L — LLM-only (здравый смысл: зеркальный угол, трение 0.3 везде, упругость 1, центр масс по центру; модели мира нет; после промаха только
масштаб скорости); C_a3 — выученная карта, без обучения в ходе задач (как в a3); C_os — + обучение с одного промаха и повторное воображение;
C_osu — + выборки неопределённости, робастный план, пробный толчок; B_osu — холодный старт (модель по умолчанию, широкий априор) + то же.
Запуск: python planning_stand2.py [--seeds 20] [--tasks 15]"""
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
from stand2 import make_world, hidden_of, H2, facts2, make_episodes
from model import rollout, G, cell, NC
from hvwe.physics_map import PlacePhysics
from hvwe.planning import plan_by_imagination
from hvwe.oneshot import ProvisionalWorld

TOL, ATT, YB = 0.07, 4, 0.45
ARMS = {"L": None, "C_a3": dict(init="learned", oneshot=False, unc=False), "C_os": dict(init="learned", oneshot=True, unc=False),
        "C_osu": dict(init="learned", oneshot=True, unc=True), "B_osu": dict(init="cold", oneshot=True, unc=True)}


def learned_world(seed, hidden):
    eps, real = make_episodes(seed, 40, hidden, both_sides=True, keep_real=True)
    H, pm = H2(), PlacePhysics()
    for ep in eps:
        H.learn(ep, None, facts2(ep))
    for k, b in enumerate(H.mu):
        pm.update(pm.key(1, k * 0.2 - 0.9), "mu", b.mean(), b.std())
    pm.update(pm.key(1, 0.0), "e", H.e.mean(), H.e.std())
    w = ProvisionalWorld(c0=H.c.median())
    for k in range(NC):
        w.mu[k], w.mu_std[k] = pm.lookup(pm.key(1, k * 0.2 - 0.9), "mu"), max(0.02, H.mu[k].std())   # разреженная карта + неопределённость
        w.seen[k] = 1 if H.mu[k].std() < 0.1 else 0
    w.e, w.e_std = pm.lookup(pm.key(1, 0.0), "e"), max(0.03, H.e.std())
    return real, w, pm.n_base_cells


def make_task(rng, world, kind):
    side = -1 if world["oil"] == "L" else 1
    while True:
        x0 = float(rng.uniform(-0.7, 0.7))
        if rng.random() < 0.7:
            x0 = side * abs(x0)
        if kind == "direct":
            y0, d, a = float(rng.uniform(-0.25, 0.25)), float(rng.uniform(0.5, 1.0)), float(rng.uniform(0, 2 * math.pi))
            tx, ty = x0 + d * math.cos(a), y0 + d * math.sin(a)
            if abs(tx) <= 0.85 and abs(ty) <= 0.3:
                return dict(kind=kind, x0=x0, y0=y0, tx=tx, ty=ty, d=d, ang=a, ws=0)
        else:
            ws = 1 if rng.random() < 0.5 else -1                      # стенка y = ws*0.45
            y0 = float(rng.uniform(-0.2, 0.05)) * ws
            tx, ty = x0 + float(rng.choice([-1, 1])) * float(rng.uniform(0.3, 0.7)), float(rng.uniform(-0.2, 0.05)) * ws
            if abs(tx) > 0.85:
                continue
            my = 2 * ws * YB - ty                                     # зеркальная цель
            d = math.hypot(tx - x0, my - y0)
            return dict(kind=kind, x0=x0, y0=y0, tx=tx, ty=ty, d=d, ang=math.atan2(my - y0, tx - x0), ws=ws)


def propose(task):
    """Здравый смысл LLM: зеркальный угол, трение 0.3 везде, упругость 1 -> скорость по полному пути."""
    return dict(angle=task["ang"], speed=math.sqrt(2 * 0.30 * G * task["d"]))


def evaluate(plan, task, world, K, rng, stats):
    v = plan["speed"]
    ds, fins, fells, ymax = [], [], [], 0.0
    for mu, e in world.sample(rng, K):
        tr, fell = rollout(task["x0"], task["y0"], v * math.cos(plan["angle"]), v * math.sin(plan["angle"]), mu, e, world.c, dt=1 / 60)
        stats["rollouts"] += 1
        fin = tr[-1, :2]
        ds.append(math.hypot(fin[0] - task["tx"], fin[1] - task["ty"]))
        fins.append(fin)
        fells.append(fell)
        if len(ds) == 1:
            w, tr0, mu0 = [], tr, mu
    ds, fins = np.array(ds), np.array(fins)
    ok_s = [(not f) and d <= TOL for f, d in zip(fells, ds)]
    warnings = []
    if fells[0]:
        k = int(np.argmax(tr0[:, 2] < 0.449))
        warnings.append(dict(step=k, kind="fall", anchor=cell(float(tr0[k, 0])), detail="упадёт с края"))
    if task["kind"] == "direct" and np.abs(tr0[:, 1]).max() >= 0.449:
        warnings.append(dict(step=0, kind="wall", anchor=None, detail="удар о борт"))
    slip = sorted({cell(float(x)) for x in tr0[::3, 0] if mu0[cell(float(x))] < 0.18})
    if slip:
        warnings.append(dict(step=0, kind="slippery", anchor=slip, detail="скользкие клетки"))
    if ds[0] > TOL:
        warnings.append(dict(step=90, kind="miss", anchor=None, detail=dict(dist=float(ds[0]))))
    margin = 1.0 - float(np.abs(fins[:, 0]).max())
    return dict(ok=float(np.mean(ok_s)) >= (0.8 if K > 1 else 0.5), p_ok=float(np.mean(ok_s)), dist=float(ds.mean()), fell=bool(fells[0]),
                sigma=float(fins.std(axis=0).sum()) if K > 1 else 0.0, margin=margin, warnings=warnings, traj=tr0)


def search_best(plan, task, world, K, rng, stats):
    """Перебор скоростей (и малых поворотов для бильярда) в воображении; выбирается робастнейший, затем мягче толчок."""
    best, bs = plan, -1e9
    for m in np.geomspace(0.3, 1.6, 14):
        for da in ((-0.07, 0.0, 0.07) if task["kind"] == "bank" else (0.0,)):
            p = dict(angle=plan["angle"] + da, speed=plan["speed"] * float(m))
            r = evaluate(p, task, world, K, rng, stats)
            sc = r["p_ok"] - 0.5 * r["dist"] - 0.02 * float(m) - (0.2 if r["margin"] < 0.08 else 0.0)
            if sc > bs:
                best, bs = p, sc
    return best


def angle_fix(plan, sp, task, world, P, rng, stats):
    """Боковая невязка конца пути (в «зеркальной» системе для бильярда) -> малый поворот угла; модель трения этого не лечит."""
    pred = evaluate(dict(angle=plan["angle"], speed=sp), task, world, 1, rng, stats)["traj"][-1, :2]
    obs = P[-1, :2]
    m = lambda p_: np.array([p_[0], 2 * task["ws"] * YB - p_[1]]) if task["ws"] else np.array(p_)
    pm_, om_ = m(pred), m(obs)
    s0 = np.array([task["x0"], task["y0"]])
    u = (pm_ - s0) / max(np.linalg.norm(pm_ - s0), 1e-3)
    e = om_ - pm_
    return float(np.clip(-(u[0] * e[1] - u[1] * e[0]) / max(task["d"], 0.3), -0.35, 0.35))


def imagine_session(plan0, task, world, K, rng, stats):
    plan, hist = plan_by_imagination(lambda: plan0, lambda p: {k: v for k, v in evaluate(p, task, world, K, rng, stats).items()},
                                     lambda p, r: search_best(p, task, world, K, rng, stats), n_iter=3)
    stats["sessions"] += 1
    return plan, hist[-1]["res"]


def probe(plan, task, world, real, rng, out):
    """Дешёвый пробный толчок вдоль плана: безопасная скорость по худшему случаю (μ=0.03) до края, измерения идут в модель."""
    dx = math.cos(plan["angle"])
    free = min(1.0, ((0.95 - task["x0"]) / dx if dx > 1e-3 else (-0.95 - task["x0"]) / dx if dx < -1e-3 else 1.0))
    v = max(0.45, min(0.8, math.sqrt(2 * 0.03 * G * 0.8 * max(free, 0.1))))
    ep = real.episode("push", task["x0"], task["y0"], v * math.cos(plan["angle"]), v * math.sin(plan["angle"]), rng)
    f = facts2(ep)
    world.update_regular(f["mu_m"], f["bounces"])
    out["probes"] += 1
    out["falls"] += int(ep["fell"])


def run_task(real, rng, task, arm, cfg, world, stats):
    out = dict(attempts=0, success=False, falls=0, first=False, by2=False, probes=0, re_imag=0, collisions=0, kind=task["kind"])
    plan0 = propose(task)
    if cfg is None:                                                # L: LLM-only
        plan, gain, res = plan0, 1.0, None
    else:
        K = 8 if cfg["unc"] else 1
        plan, res = imagine_session(plan0, task, world, K, rng, stats)
        gain = 1.0
        if cfg["unc"] and out["probes"] < 1 and res["p_ok"] < 0.6 and res["sigma"] > 0.12:
            probe(plan, task, world, real, rng, out)               # информация дороже риска -> разведка
            plan, res = imagine_session(plan0, task, world, K, rng, stats)
    for att in range(ATT):
        sp = plan["speed"] * gain
        ep = real.episode("push", task["x0"], task["y0"], sp * math.cos(plan["angle"]), sp * math.sin(plan["angle"]), rng)
        out["attempts"] += 1
        tr = ep["truth"]
        d_fin = float(np.hypot(tr[-1, 0] - task["tx"], tr[-1, 1] - task["ty"]))
        out["falls"] += int(ep["fell"])
        out["collisions"] += int(np.abs(tr[:, 1]).max() >= 0.44)
        ok = (not ep["fell"]) and d_fin <= 0.10
        out["first"] = ok if att == 0 else out["first"]
        if ok and att <= 1:
            out["by2"] = True
        if ok:
            out["success"] = True
            break
        P = ep["obs_pos"]
        if cfg is None or not cfg["oneshot"]:
            trav = float(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum())
            gain *= 0.7 if ep["fell"] else float(np.clip(math.sqrt(task["d"] / max(trav, 0.03)), 0.4, 2.5))
        else:
            pred = res["traj"] if res is not None else None
            diag = world.diagnose(evaluate(dict(angle=plan["angle"], speed=sp), task, world, 1, rng, stats)["traj"], P)
            f = facts2(ep)
            world.observe(f["mu_m"], f["bounces"], diag)           # предварительная поправка сразу + SPRT позже
            plan = dict(plan, angle=plan["angle"] + angle_fix(plan, sp, task, world, P, rng, stats))    # боковой промах -> поворот (до воображения)
            plan, res = imagine_session(plan, task, world, K if cfg["unc"] else 1, rng, stats)   # повторное воображение с исправленной моделью
            out["re_imag"] += 1
    if cfg is not None and cfg["oneshot"] and out["success"]:
        pass
    return out


def run_seed(seed, n_tasks, out):
    rng = np.random.default_rng(10_000 + seed)
    world_t = make_world(rng)
    real, learned, nbase = learned_world(seed, hidden_of(world_t))
    for arm, cfg in ARMS.items():
        for kind in ("direct", "bank"):
            world = None
            if cfg is not None:
                world = ProvisionalWorld() if cfg["init"] == "cold" else ProvisionalWorld(c0=learned.c)
                if cfg["init"] == "learned":
                    world.mu, world.mu_std, world.seen, world.e, world.e_std = learned.mu.copy(), learned.mu_std.copy(), learned.seen.copy(), learned.e, learned.e_std
            r2, tr = np.random.default_rng(900 + seed), np.random.default_rng(300 + seed + (7 if kind == "bank" else 0))
            stats = dict(rollouts=0, sessions=0)
            for i in range(n_tasks):
                res = run_task(real, r2, make_task(tr, world_t, kind), arm, cfg, world, stats)
                out.write(json.dumps(dict(seed=seed, arm=arm, task=i, **res, rollouts=stats["rollouts"], sessions=stats["sessions"],
                                          one_shot=(world.stats["one_shot"] if world else 0), rolled_back=(world.stats["rolled_back"] if world else 0),
                                          confirmed=(world.stats["confirmed"] if world else 0), base_cells=nbase)) + "\n")
    real.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--tasks", type=int, default=15)
    ap.add_argument("--out", default=str(HERE / "results_plan2.jsonl"))
    a = ap.parse_args()
    t0 = time.time()
    with open(a.out, "w") as f:
        for s in range(a.seeds):
            run_seed(s, a.tasks, f)
            f.flush()
            print("seed", s, round(time.time() - t0), "s", flush=True)
