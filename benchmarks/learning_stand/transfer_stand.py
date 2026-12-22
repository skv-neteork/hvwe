"""Перенос / абстракция. Стол A: учимся 50 эпизодов; поправки клеток обобщаются в правила «тег поверхности -> трение» и
«сторона груза -> смещение центра масс» (SPRT). Стол B: другая раскладка клеток и другой предмет (груз с другой стороны); признаки видны как теги.
Руки на B: scratch (с нуля), place_only (память по месту: B — новое место, записей нет), pos_copy (наивное копирование карты A по координатам),
transfer (правила + SPRT). Условия: consistent (смысл тегов тот же) и shifted (тег glossy на B на деле сухой — правило ложно).
Запуск: python transfer_stand.py [--seeds 20]"""
import argparse
from dataclasses import replace
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from stand2 import H2, facts2, make_episodes, estimate_state, HORIZ
from model import rollout, NC
from hvwe.abstraction import induce_surface_rules, RuleBook
from hvwe.bayes_laws import HypothesisEvidence
from hvwe.physics_map import PlacePhysics

MU_TAG = {"plain": 0.30, "wet": 0.04, "glossy": 0.12, "rough": 0.50}
COM = 0.03


def make_tags(rng, avoid=None):
    while True:
        t = ["wet"] * int(rng.integers(2, 4)) + ["glossy"] * 2 + ["rough"] * 2
        t += ["plain"] * (NC - len(t))
        rng.shuffle(t)
        if avoid is None or sum(a == b != "plain" for a, b in zip(t, avoid)) <= 1:
            return list(t)


def mu_of(tags, shifted=False):
    return [(0.30 if (shifted and t == "glossy") else MU_TAG[t]) for t in tags]


class ComRule:
    def __init__(self, k):
        self.k, self.ev, self.status = k, HypothesisEvidence(), "pending"

    def verify(self, heavy, edge_obs):
        e, fell, side = edge_obs
        ok = (side * heavy * self.k > e) == fell
        res = self.ev.observe_support() if ok else self.ev.observe_opportunity_miss()
        if res == "CONFIRMED":
            self.status = "confirmed"
        elif res == "DEBUNKED":
            self.status = "rejected"


def learn_on_A(seed, rng):
    tagsA = make_tags(rng)
    eps = make_episodes(seed, 50, dict(cell_mu=mu_of(tagsA), com=COM, e=0.6), both_sides=True)
    H, book, com, pm = H2(), None, None, PlacePhysics()
    for i, ep in enumerate(eps):
        f = facts2(ep)
        if i == 30:
            cells = [(tagsA[k], H.mu[k].mean(), H.mu[k].std()) for k in range(NC)]
            book = RuleBook(induce_surface_rules(cells))
            com = ComRule(abs(H.c.median())) if abs(H.c.median()) > 0.01 else None
        if book is not None:                              # проверка правил на новых эпизодах (SPRT)
            for tag in book.rules:
                book.verify(tag, [m for k, m in f["mu_m"] if tagsA[k] == tag])
            if com is not None and f["edge_obs"]:
                com.verify(1 if H.c.median() > 0 else -1, f["edge_obs"])
        H.learn(ep, None, f)
    for k in range(NC):
        pm.update(pm.key(1, k * 0.2 - 0.9), "mu", H.mu[k].mean(), H.mu[k].std())
    return tagsA, H, book, com, pm


def run_seed(seed, cond, n_ep, out):
    rng = np.random.default_rng(20_000 + seed)
    tagsA, HA, book, com, pm = learn_on_A(seed, rng)
    tagsB = make_tags(rng, avoid=tagsA)
    heavyA, heavyB = 1 if HA.c.median() > 0 else -1, -1 if HA.c.median() > 0 else 1
    muB = mu_of(tagsB, shifted=(cond == "shifted"))
    epsB = make_episodes(1000 + seed, n_ep, dict(cell_mu=muB, com=COM * heavyB, e=0.6), both_sides=True)
    arms = {k: H2() for k in ("scratch", "place_only", "pos_copy", "transfer")}
    nrule = 0
    # place_only: B — новое место (space 2): записей нет -> ничего не добавляется
    assert not pm.recall(2)
    for k in range(NC):                                   # pos_copy: слепо переносим карту A по координатам
        v = pm.cells.get(pm.key(1, k * 0.2 - 0.9), {}).get("mu")
        if v:
            arms["pos_copy"].mu[k].hints["pos"] = arms["pos_copy"].mu[k].gauss(v["mean"], 0.1)
    rule_status = {}
    if book is not None:                                  # transfer: правило по тегу видимого признака клетки B
        for k in range(NC):
            pr = book.predict(tagsB[k])
            if pr is not None and book.rules[tagsB[k]].status != "rejected":
                arms["transfer"].mu[k].hints["rule"] = arms["transfer"].mu[k].gauss(pr[0], pr[1]); nrule += 1
    if com is not None and com.status != "rejected":
        arms["transfer"].c.hints["com"] = arms["transfer"].c.gauss(heavyB * com.k, 0.012)
    book_B = RuleBook(replace(r, ev=HypothesisEvidence(), status="pending") for r in book.rules.values()) if book else None   # на B проверяем заново
    com_B = ComRule(com.k) if com else None
    mu_err0 = {n: float(np.mean([abs(a.mu[k].mean() - muB[k]) for k in range(NC)])) for n, a in arms.items()}
    for ep in epsB:
        st, f = estimate_state(ep["obs_pos"], ep["obs_vel"]), facts2(ep)
        for n, a in arms.items():
            (traj, pfell), lat = a.predict(st)
            err = np.linalg.norm(traj - ep["truth"], axis=1)
            out.write(json.dumps(dict(cond=cond, seed=seed, arm=n, ep=ep["i"], kind=ep["kind"], fell=ep["fell"], pred_fell=bool(pfell),
                                      mu_err0=mu_err0[n], n_rules=nrule, rules={t: [round(r.value, 3), r.status] for t, r in (book.rules.items() if book else [])},
                                      **{k: float(err[i]) for k, i in HORIZ.items()})) + "\n")
            a.learn(ep, st, f)
        if book_B is not None:                            # SPRT на B: ложное правило снимается
            for tag, r in book_B.rules.items():
                st_ = book_B.verify(tag, [m for k, m in f["mu_m"] if tagsB[k] == tag])
                if st_ == "rejected":
                    for k in range(NC):
                        if tagsB[k] == tag:
                            arms["transfer"].mu[k].hints.pop("rule", None)
        if com_B is not None and f["edge_obs"] and com_B.status == "pending":
            com_B.verify(heavyB, f["edge_obs"])
            if com_B.status == "rejected":
                arms["transfer"].c.hints.pop("com", None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    with open(HERE / "results_transfer.jsonl", "w") as f:
        for cond in ("consistent", "shifted"):
            for s in range(a.seeds):
                run_seed(s, cond, a.episodes, f)
        print("done", round(time.time() - t0, 1), "s")
