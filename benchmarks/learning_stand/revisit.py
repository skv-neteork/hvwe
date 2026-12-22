"""Проверка слоя физики места: HVWE учится 50 эпизодов, разреженно записывает отклонения в PlacePhysics (привязка к месту/клетке карты),
затем «возвращается»: свежий HVWE против HVWE с вспомненной физикой места на 10 новых толчках. Считает число записанных клеток."""
import json
import sys
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stand2 import *  # noqa
from hvwe.physics_map import PlacePhysics


def export(arm, pm, space=1):
    for k in (0, 9):                                        # края стола — опасные места: мельче клетка, приоритет выше
        pm.mark(space, k * 0.2 - 0.9, 0.0, risk=1.0)
    for k, b in enumerate(arm.mu):
        pm.update(pm.key(space, k * 0.2 - 0.9), "mu", b.mean(), b.std(), n=1.0)
    pm.update(pm.key(space, 0.0), "e", arm.e.mean(), arm.e.std())


def recall_into(arm, pm, space=1):
    n = 0
    for k, b in enumerate(arm.mu):
        c = pm.cells.get(pm.key(space, k * 0.2 - 0.9), {}).get("mu")
        if c:
            b.update_gauss(c["mean"], max(c["std"], 0.03) * 1.5)      # вспомненное — слегка осторожный априор
            n += 1
    c = pm.cells.get(pm.key(space, 0.0), {}).get("e")
    if c:
        arm.e.update_gauss(c["mean"], max(c["std"], 0.05) * 1.5)
    return n


out, stored, rows = open(HERE / "results_revisit.jsonl", "w"), [], []
for seed in range(20):
    rng = np.random.default_rng(10_000 + seed)
    world = make_world(rng)
    eps, real = make_episodes(seed, 50, hidden_of(world), both_sides=True, keep_real=True)
    a = H2()
    for ep in eps:
        a.learn(ep, None, facts2(ep))
    pm = PlacePhysics()
    export(a, pm)
    stored.append((pm.n_cells, sum(1 for k, d in pm.cells.items() if "mu" in d), true_cells := 5))
    r2 = np.random.default_rng(777 + seed)
    fresh, rec = H2(), H2()
    n_rec = recall_into(rec, pm)
    errs = {"fresh": [], "recall": []}
    for i in range(10):
        x, y = float(r2.uniform(-0.8, 0.8)), float(r2.uniform(-0.3, 0.3))
        th, sp = float(r2.uniform(0, 6.28)), float(r2.uniform(0.4, 1.2))
        ep = real.episode("push", x, y, sp * np.cos(th), sp * np.sin(th), r2, i=i)
        st = estimate_state(ep["obs_pos"], ep["obs_vel"])
        f = facts2(ep)
        for name, arm in (("fresh", fresh), ("recall", rec)):
            (tr, _), _l = arm.predict(st)
            errs[name].append(float(np.linalg.norm(tr - ep["truth"], axis=1)[30]))
            arm.learn(ep, st, f)
    real.close()
    rows.append(dict(seed=seed, n_cells=pm.n_cells, mu_cells=stored[-1][1], fresh=errs["fresh"], recall=errs["recall"], oil=world["oil"], n_recalled=n_rec))
    out.write(json.dumps(rows[-1]) + "\n")
fr = np.mean([np.mean(r["fresh"]) for r in rows]); rc = np.mean([np.mean(r["recall"]) for r in rows])
fr3 = np.mean([np.mean(r["fresh"][:3]) for r in rows]); rc3 = np.mean([np.mean(r["recall"][:3]) for r in rows])
txt = (f"Слой физики места (разреженный): записано клеток в среднем {np.mean([r['n_cells'] for r in rows]):.1f} (мин {min(r['n_cells'] for r in rows)}, макс {max(r['n_cells'] for r in rows)}) "
       f"из 10 грубых клеток x 2 свойства = 20 возможных; истинных масляных клеток 5. Клетки по трению: {np.mean([r['mu_cells'] for r in rows]):.1f}.\n"
       f"Возвращение на место (10 новых толчков, ошибка на 1 с, м): без памяти {fr:.3f}, с вспомненной физикой места {rc:.3f}; на первых 3 толчках {fr3:.3f} против {rc3:.3f}.")
open(HERE / "results_revisit.md", "w").write(txt + "\n")
print(txt)
