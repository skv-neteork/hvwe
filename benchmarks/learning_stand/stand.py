"""Стенд самообучения: 4 руки на одних и тех же эпизодах PyBullet. Запуск: python stand.py [--seeds 5] [--episodes 50]"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from model import *  # noqa
from reality import make_episodes, HIDDEN, TABLE_Z as RTZ
from hvwe.callosum_v2 import Callosum, StubLLM, make_llm, Blackboard

MUG, EG, CG = np.linspace(0.01, 1.0, 100), np.linspace(0.05, 0.95, 91), np.linspace(0.0, 0.08, 41)
HORIZ = {"e250": 8, "e1": 30, "e3": 90}


def gprior(g, m, s):
    return -0.5 * ((g - m) / s) ** 2


def new_beliefs():
    cp = np.full(len(CG), math.log(0.4 / (len(CG) - 1)))
    cp[0] = math.log(0.6)                                     # априор: «куб однородный» (c=0) с вероятностью 0.6
    return [GridBelief(MUG, gprior(MUG, 0.3, 0.25)) for _ in range(NC)], GridBelief(EG, gprior(EG, 0.2, 0.3)), GridBelief(CG, cp)


def facts(ep):
    """Наблюдаемые факты эпизода (только из шумных данных): измерения трения по клеткам, отскоки, расстояние до края."""
    P, V = ep["obs_pos"], ep["obs_vel"]
    on = P[:, 2] > 0.43
    n = int(np.argmin(on)) if not on.all() else len(P)           # кадров до падения
    sp = np.hypot(V[:, 0], V[:, 1])
    mu_m, bounces = [], []
    for k in range(0, n - 2, 2):
        if min(sp[k], sp[k + 2]) > 0.15 and abs(P[k, 1]) < 0.43:
            cosv = (V[k, :2] @ V[k + 2, :2]) / (sp[k] * sp[k + 2])
            if cosv > 0.9:
                mu_m.append((cell((P[k, 0] + P[k + 2, 0]) / 2), (sp[k] - sp[k + 2]) / (2 / 30) / G))
    for k in range(n - 1):
        if V[k, 1] * V[k + 1, 1] < 0 and abs(V[k, 1]) > 0.3 and abs(P[k, 1]) > 0.38:
            bounces.append(float(-V[k + 1, 1] / V[k, 1]))
    fell = bool(P[-1, 2] < RTZ - 0.05)
    f = dict(mu_m=mu_m, bounces=bounces, fell=fell, cells=sorted({cell(x) for x in P[:n:3, 0]}) if sp[:n].max() > 0.15 else [])
    f["edge_obs"] = None
    if ep["kind"] == "place":
        f["edge_obs"] = (float(1.0 - P[:3, 0].mean()), fell)
    elif not fell and sp[:n].max() > 0.15:
        em = float(1.0 - P[:n, 0].max())
        if em < 0.1:
            f["edge_obs"] = (em, False)
    return f


class Arm:
    name = "?"
    latency_kind = "sim"

    def params(self):
        return DEFAULT["mu"], DEFAULT["e"], DEFAULT["c"]

    def predict(self, st):
        mu, e, c = self.params()
        t0 = time.perf_counter()
        out = rollout(*st, mu, e, c)
        return out, (time.perf_counter() - t0) * 1e3

    def learn(self, ep, st, pred, fct):
        pass

    def extra(self):
        return {}


class NoLearn(Arm):
    name = "1_default_sim"


class Hvwe(Arm):
    name = "2_hvwe_alone"
    latency_kind = "reflex"

    def __init__(self):
        self.mu, self.e, self.c = new_beliefs()

    def params(self):
        return [b.mean() for b in self.mu], self.e.mean(), self.c.median()

    def predict(self, st):
        mu, e, c = self.params()
        out = rollout(*st, mu, e, c)
        t0 = time.perf_counter()                                  # L1-рефлекс: грубый прогноз на 1 с (dt=50 мс)
        rollout(*st, mu, e, c, T=1.0, dt=0.05, fps=20)
        return out, (time.perf_counter() - t0) * 1e3

    def update_beliefs(self, fct):
        for k, m in fct["mu_m"]:
            self.mu[k].update_gauss(m, 0.078)
        for b in fct["bounces"]:
            self.e.update_gauss(b, 0.12)
        if fct["edge_obs"]:
            self.c.update_fell(*fct["edge_obs"])

    def learn(self, ep, st, pred, fct):
        self.update_beliefs(fct)


class HvweLLM(Hvwe):
    name = "3_hvwe_plus_llm"

    def __init__(self, seed, p_wrong=0.3):
        super().__init__()
        self.llm = make_llm(seed=seed, p_wrong=p_wrong)
        self.cc = Callosum(llm=self.llm, timeout_s=5.0, on_hypothesis=self._hint, on_reject=self._unhint)
        self.streak, self.hyp_refs, self.lat_llm, self.n_surprise = 0, {}, [], 0
        self.cc.bb.set_object("box", kind="cube")

    def _hint(self, h, sigma):
        if h.topic == "friction":
            bs = [self.mu[k] for k in (h.scope or []) if 0 <= k < NC]
        elif h.topic == "com":
            bs = [self.c]
        else:
            bs = [self.e]
        for b in bs:
            b.hints[h.id] = b.gauss(h.value, sigma)
        self.hyp_refs[h.id] = bs

    def _unhint(self, h):
        for b in self.hyp_refs.get(h.id, []):
            b.hints.pop(h.id, None)

    def learn(self, ep, st, pred, fct):
        (traj, pfell), _ = pred
        obs = ep["obs_pos"]
        sig = 0.01 + 0.02 * np.arange(len(obs)) / 30
        z = float(np.mean(np.linalg.norm(traj - obs, axis=1) / sig))     # нормированная ошибка прогноза
        pending_topics = {h.topic for h in self.cc.bb.hypotheses.values() if h.status == "pending"}
        self._verify(fct, st, pfell)
        self.update_beliefs(fct)
        self.streak = self.streak + 1 if z > 3.0 else 0
        for kk, b in enumerate(self.mu):
            self.cc.bb.set_belief(f"box/mu/{kk}", b.mean(), b.std())
        if z <= 3.0:
            return
        self.n_surprise += 1
        card, unc = {}, 0.0
        if fct["edge_obs"] and "com" not in pending_topics and fct["edge_obs"][1] != pfell and ep["kind"] == "place":
            card.update(fell_unexpectedly=fct["edge_obs"][1], edge_dist=fct["edge_obs"][0])
            unc = max(unc, self.c.std() / 0.02)
        if fct["mu_m"] and "friction" not in pending_topics:
            mus = [self.mu[k].mean() for k, _ in fct["mu_m"]]
            obs_mu = float(np.mean([m for _, m in fct["mu_m"]]))
            ratio = float(np.mean(mus)) / max(obs_mu, 0.01)                 # во сколько раз дальше/ближе проскользил
            if abs(ratio - 1) > 0.3:
                card.update(slide_ratio=ratio, mu_pred=float(np.mean(mus)), cells=fct["cells"])
                unc = max(unc, float(np.mean([self.mu[k].std() for k, _ in fct["mu_m"]])) / 0.1)
        if fct["bounces"] and "restitution" not in pending_topics:
            card.update(bounce_ratio=float(np.mean(fct["bounces"])), e_pred=self.e.mean())
            unc = max(unc, self.e.std() / 0.1)
        if not card:
            return
        t0 = time.perf_counter()
        card.update(kind=ep["kind"], z=round(z, 2), tried=[])
        self.cc.inspect("box", card, salience=min(1.0, z / 6), uncertainty=min(1.0, unc), surprise_streak=self.streak, force=True)
        self.cc.poll(wait=True)
        self.lat_llm.append((time.perf_counter() - t0) * 1e3)

    def _verify(self, fct, st, pfell):
        """SPRT по гипотезам LLM: поддержало ли данное наблюдение гипотезу (только если оно её проверяет)."""
        for h in list(self.cc.bb.hypotheses.values()):
            if h.status != "pending":
                continue
            if h.topic == "friction":
                cells = (h.test or {}).get("cells") or []
                ms = [m for k, m in fct["mu_m"] if k in cells]
                if len(ms) >= 4:
                    se = 0.078 / math.sqrt(len(ms))
                    self.cc.verify(h.id, abs(float(np.mean(ms)) - h.value) < 0.3 * h.value + 0.03 + 2.5 * se)
            elif h.topic == "com" and fct["edge_obs"]:
                e, fell = fct["edge_obs"]
                no_hint = e < self.c.median(hints=False)
                if (e < h.value) != no_hint:                                  # гипотеза меняет прогноз -> это её проверка
                    self.cc.verify(h.id, (e < h.value) == fell)
            elif h.topic == "restitution" and fct["bounces"]:
                self.cc.verify(h.id, abs(float(np.mean(fct["bounces"])) - h.value) < 0.25)

    def extra(self):
        hs = list(self.cc.bb.hypotheses.values())
        def good(h):
            if h.topic == "friction":
                tc = (h.test or {}).get("cells") or [0]
                tru = np.mean([HIDDEN["mu_left"] if (k < 5) else HIDDEN["mu_right"] for k in tc])
                return abs(h.value - tru) < 0.3 * tru + 0.03
            return abs(h.value - (HIDDEN["com"] if h.topic == "com" else 0.5)) < (0.012 if h.topic == "com" else 0.25)
        return dict(llm_calls=self.llm.calls, hyps=len(hs), confirmed=sum(h.status == "confirmed" for h in hs),
                    rejected=sum(h.status == "rejected" for h in hs), pending=sum(h.status == "pending" for h in hs),
                    wrong_issued=sum(not good(h) for h in hs), wrong_rejected=sum((not good(h)) and h.status == "rejected" for h in hs),
                    good_rejected=sum(good(h) and h.status == "rejected" for h in hs),
                    trust={k: round(self.cc.bb.trust.score(k), 2) for k in self.cc.bb.trust.ab},
                    llm_ms=float(np.mean(self.lat_llm)) if self.lat_llm else 0.0, stub=isinstance(self.llm, StubLLM))


class SysId(Arm):
    """Сильнейший конкурент: симулятор + идентификация параметров по наблюдениям (подбор по траекториям после каждого эпизода)."""
    name = "4_sim_sysid"
    MUC = np.geomspace(0.02, 0.8, 16)

    def __init__(self):
        self.mu, self.e, self.c, self.hist, self.cons, self.fit_ms = [0.3] * NC, 0.2, 0.0, [], [], []

    def params(self):
        return self.mu, self.e, self.c

    def _loss(self, h, mu, e):
        tr, _ = rollout(*h["st"], mu, e, self.c, dt=1 / 90)
        idx = np.arange(0, min(h["n"], 91), 3)
        return float(((tr[idx, :2] - h["obs"][idx, :2]) ** 2).sum())

    def learn(self, ep, st, pred, fct):
        t0 = time.perf_counter()
        n = int(np.argmin(ep["obs_pos"][:, 2] > 0.43)) if not (ep["obs_pos"][:, 2] > 0.43).all() else 91
        h = dict(st=st, obs=ep["obs_pos"], n=max(n, 2), cells=set(fct["cells"]), bounce=bool(fct["bounces"]), moving=bool(fct["cells"]))
        self.hist.append(h)
        if fct["edge_obs"]:
            self.cons.append(fct["edge_obs"])
        if self.cons:
            err = [sum(((c > e_) != f_) for e_, f_ in self.cons) for c in CG]
            best = [CG[i] for i, v in enumerate(err) if v == min(err)]
            self.c = float(np.median(best)) if min(err) == 0 or len(best) < len(CG) else 0.0
        for _ in range(2):
            for k in sorted(h["cells"]):
                rel = [x for x in self.hist if k in x["cells"]]
                best_v, best_l = self.mu[k], 1e18
                for v in self.MUC:
                    m2 = list(self.mu)
                    m2[k] = float(v)
                    l = sum(self._loss(x, m2, self.e) for x in rel)
                    if l < best_l:
                        best_v, best_l = float(v), l
                self.mu[k] = best_v
            if h["bounce"] or any(x["bounce"] for x in self.hist):
                rel = [x for x in self.hist if x["bounce"]]
                self.e = float(min(np.linspace(0.1, 0.9, 9), key=lambda v: sum(self._loss(x, self.mu, v) for x in rel)))
        self.fit_ms.append((time.perf_counter() - t0) * 1e3)

    def extra(self):
        return dict(fit_ms=float(np.mean(self.fit_ms)) if self.fit_ms else 0.0)


def run_seed(seed, n_ep, out):
    eps = make_episodes(seed, n_ep)
    arms = [NoLearn(), Hvwe(), HvweLLM(seed), SysId()]
    for ep in eps:
        st = estimate_state(ep["obs_pos"], ep["obs_vel"])
        fct = facts(ep)
        for a in arms:
            (traj, pfell), lat = a.predict(st)
            err = np.linalg.norm(traj - ep["truth"], axis=1)
            rec = dict(seed=seed, arm=a.name, ep=ep["i"], kind=ep["kind"], fell=ep["fell"], pred_fell=bool(pfell), lat_ms=lat,
                       latency_kind=a.latency_kind, **{k: float(err[i]) for k, i in HORIZ.items()})
            tl = time.perf_counter()
            a.learn(ep, st, ((traj, pfell), lat), fct)
            rec["learn_ms"] = (time.perf_counter() - tl) * 1e3
            if ep["i"] == n_ep - 1:
                rec["extra"] = a.extra()
            out.write(json.dumps(rec, default=lambda o: o.item()) + "\n")
    return arms


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default=str(HERE / "results.jsonl"))
    a = ap.parse_args()
    t0 = time.time()
    with open(a.out, "w") as f:
        for s in range(a.seeds):
            run_seed(s, a.episodes, f)
            f.flush()
            print("seed", s, "done", round(time.time() - t0, 1), "s", flush=True)
