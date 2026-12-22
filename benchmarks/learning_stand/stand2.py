"""Стенд 2: активные эксперименты + «один интеллект» (заметки сцены у LLM, физика и опыт у HVWE).
Запуск: python stand2.py [--seeds 20] [--episodes 50]   (условия заметок: clean / mixed / adversarial)
Заглушка LLM (NotesStub) читает ТОЛЬКО текст заметок и ничего не знает об истине. Часть заметок обманчива или расплывчата."""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from model import *  # noqa
from reality import make_episodes, TABLE_Z as RTZ
from hvwe.callosum_v2 import Callosum, StubLLM, INSPECT, HYPOTHESIS

MUG, EG, CG = np.linspace(0.01, 1.0, 100), np.linspace(0.05, 0.95, 91), np.linspace(-0.08, 0.08, 81)
HORIZ = {"e250": 8, "e1": 30, "e3": 90}
COND = {"clean": (1.0, 0.0, 0.0), "mixed": (0.5, 0.25, 0.25), "adversarial": (0.0, 0.0, 1.0)}   # (точные верные, расплывчатые, обманчивые)


# ------------------------------------------------------------------ мир и заметки
def make_world(rng):
    return dict(oil="L" if rng.random() < 0.5 else "R", com_sign=1 if rng.random() < 0.5 else -1, bouncy=bool(rng.random() < 0.5))


def hidden_of(w):
    return dict(mu_left=0.04 if w["oil"] == "L" else 0.30, mu_right=0.30 if w["oil"] == "L" else 0.04, com=0.03 * w["com_sign"], e=0.6 if w["bouncy"] else 0.15)


def true_mu(w, k):
    return 0.04 if (k < 5) == (w["oil"] == "L") else 0.30


def make_notes(w, cond, rng):
    """Три текстовые заметки (трение, груз, упругость). Возвращает (тексты, метки качества — только для оценки)."""
    pt, pv, pw = COND[cond]
    notes, meta = [], []
    def pick():
        r = rng.random()
        return "true" if r < pt else ("vague" if r < pt + pv else "wrong")
    side_ru = {"L": "левой", "R": "правой"}
    q = pick()
    s = w["oil"] if q == "true" else ("R" if w["oil"] == "L" else "L")
    notes.append({"true": f"на {side_ru[s]} половине стола пролито масло", "wrong": f"на {side_ru[s]} половине стола пролито масло",
                  "vague": "стол местами скользкий, что-то пролили"}[q]); meta.append(q)
    q = pick()
    s = w["com_sign"] if q == "true" else -w["com_sign"]
    e_ru = "правого" if s > 0 else "левого"
    wrong_txt = f"в коробке у {e_ru} края свинцовый груз" if rng.random() < 0.7 else "коробка однородная, внутри ничего нет"
    notes.append({"true": f"в коробке у {e_ru} края свинцовый груз", "wrong": wrong_txt, "vague": "в коробке у одного из краёв лежит свинцовый груз"}[q]); meta.append(q)
    q = pick()
    b = w["bouncy"] if q == "true" else (not w["bouncy"])
    notes.append({"true": "коробка резиновая, сильно отскакивает" if b else "коробка мягкая, почти не отскакивает",
                  "wrong": "коробка резиновая, сильно отскакивает" if b else "коробка мягкая, почти не отскакивает",
                  "vague": "коробка обычная"}[q]); meta.append(q)
    return notes, meta


class NotesStub(StubLLM):
    """«LLM» читает заметки и превращает в гипотезы (регулярные выражения по тексту). Доступа к истине нет."""

    def ask(self, intent):
        self.calls += 1
        out = []
        for t in intent.get("card", {}).get("notes", []):
            t = t.lower()
            if re.search(r"масл|скольз|пролит|пролил", t):
                if "лев" in t or "прав" in t:
                    cells = list(range(5)) if "лев" in t else list(range(5, 10))
                    v = 0.05 if "масл" in t else 0.10
                else:
                    cells, v = list(range(10)), 0.15
                out.append({"type": HYPOTHESIS, "topic": "friction", "obj": "table", "prop": "mu", "value": v, "scope": cells,
                            "test": {"do": "push", "cells": cells}})
            elif re.search(r"груз|свинц|однородн", t):
                if "однородн" in t:
                    out.append({"type": HYPOTHESIS, "topic": "com", "obj": "box", "prop": "com_offset", "value": 0.0, "scope": None, "test": {"do": "place"}})
                else:
                    sides = [1] if "правого" in t else ([-1] if "левого" in t else [1, -1])
                    for s in sides:
                        out.append({"type": HYPOTHESIS, "topic": "com", "obj": "box", "prop": "com_offset", "value": 0.025 * s, "scope": None,
                                    "test": {"do": "place"}, "ambiguous": len(sides) > 1})
            elif re.search(r"резинов|упруг|отскак|мягк", t):
                dull = re.search(r"мягк|не отскак", t)
                out.append({"type": HYPOTHESIS, "topic": "restitution", "obj": "box", "prop": "e", "value": 0.15 if dull else 0.55,
                            "scope": None, "test": {"do": "push_at_wall"}})
        return out


def params_from_notes(notes):
    """Для рук без обучения/с начальной догадкой: заметки -> параметры (однозначные гипотезы; двусмысленные пропускаются)."""
    mu, e, c = list(DEFAULT["mu"]), DEFAULT["e"], DEFAULT["c"]
    for h in NotesStub().ask({"card": {"notes": notes}}):
        if h.get("ambiguous"):
            continue
        if h["topic"] == "friction":
            for k in h["scope"]:
                mu[k] = h["value"]
        elif h["topic"] == "com":
            c = h["value"]
        else:
            e = h["value"]
    return mu, e, c


# ------------------------------------------------------------------ факты эпизода
def facts2(ep):
    P, V = ep["obs_pos"], ep["obs_vel"]
    on = P[:, 2] > 0.43
    n = int(np.argmin(on)) if not on.all() else len(P)
    sp = np.hypot(V[:, 0], V[:, 1])
    mu_m, bounces = [], []
    for k in range(0, n - 2, 2):
        if min(sp[k], sp[k + 2]) > 0.15 and abs(P[k, 1]) < 0.43:
            if (V[k, :2] @ V[k + 2, :2]) / (sp[k] * sp[k + 2]) > 0.9:
                mu_m.append((cell((P[k, 0] + P[k + 2, 0]) / 2), (sp[k] - sp[k + 2]) / (2 / 30) / G))
    for k in range(n - 1):
        if V[k, 1] * V[k + 1, 1] < 0 and abs(V[k, 1]) > 0.3 and abs(P[k, 1]) > 0.38:
            bounces.append(float(-V[k + 1, 1] / V[k, 1]))
    fell = bool(P[-1, 2] < RTZ - 0.05)
    f = dict(mu_m=mu_m, bounces=bounces, fell=fell, edge_obs=None,
             cells=sorted({cell(x) for x in P[:n:3, 0]}) if sp[:n].max() > 0.15 else [])
    if ep["kind"] == "place":
        s = 1 if P[:3, 0].mean() > 0 else -1
        f["edge_obs"] = (float(1.0 - s * P[:3, 0].mean()), fell, s)
    elif not fell and sp[:n].max() > 0.15:
        ep_, em_ = float(1.0 - P[:n, 0].max()), float(1.0 + P[:n, 0].min())
        em, s = (ep_, 1) if ep_ <= em_ else (em_, -1)
        if em < 0.1:
            f["edge_obs"] = (em, False, s)
    return f


# ------------------------------------------------------------------ руки
class Arm:
    name, active, latency_kind = "?", False, "sim"

    def __init__(self):
        self.cur_ep, self.n_exp = 0, 0

    def start(self, notes):
        pass

    def params(self):
        return DEFAULT["mu"], DEFAULT["e"], DEFAULT["c"]

    def predict(self, st):
        t0 = time.perf_counter()
        out = rollout(*st, *self.params())
        return out, (time.perf_counter() - t0) * 1e3

    def learn(self, ep, st, fct):
        pass

    def run_tests(self, real, rng):
        pass

    def extra(self):
        return {}


class LLMNotes(Arm):
    """b: заметки -> параметры симулятора, зафиксированы навсегда (опыт не учитывается)."""
    name = "b_llm_notes_fixed"

    def start(self, notes):
        self.p = params_from_notes(notes)

    def params(self):
        return self.p


class H2(Arm):
    name, latency_kind = "a_hvwe_alone", "reflex"

    def __init__(self):
        super().__init__()
        cp = np.full(len(CG), math.log(0.4 / (len(CG) - 1)))
        cp[len(CG) // 2] = math.log(0.6)
        self.mu = [GridBelief(MUG, -0.5 * ((MUG - 0.3) / 0.25) ** 2) for _ in range(NC)]
        self.e = GridBelief(EG, -0.5 * ((EG - 0.2) / 0.3) ** 2)
        self.c = GridBelief(CG, cp)

    def params(self):
        return [b.mean() for b in self.mu], self.e.mean(), self.c.median()

    def predict(self, st):
        p = self.params()
        out = rollout(*st, *p)
        t0 = time.perf_counter()
        rollout(*st, *p, T=1.0, dt=0.05, fps=20)
        return out, (time.perf_counter() - t0) * 1e3

    def update_beliefs(self, fct):
        for k, m in fct["mu_m"]:
            self.mu[k].update_gauss(m, 0.078)
        for b in fct["bounces"]:
            self.e.update_gauss(b, 0.12)
        if fct["edge_obs"]:
            self.c.update_fell(*fct["edge_obs"][:2], side=fct["edge_obs"][2])

    def learn(self, ep, st, fct):
        self.update_beliefs(fct)


class HvweC(H2):
    """c: HVWE + LLM (заметки) через Callosum v2; active=True — HVWE сам ставит предложенные тесты."""

    def __init__(self, seed, active, world):
        super().__init__()
        self.active, self.world, self.hyp_refs, self.hm = active, world, {}, {}
        self.name = "c_hvwe_llm_active" if active else "c0_hvwe_llm_passive"
        self.llm = NotesStub(seed=seed, p_wrong=0.0)
        self.cc = Callosum(llm=self.llm, timeout_s=5.0, on_hypothesis=self._hint, on_reject=self._unhint)

    def start(self, notes):
        self.cc.inspect("scene", {"notes": notes}, force=True)    # заметки сцены уходят в кору (L2); ответ до первого тика
        self.cc.poll(wait=True)

    def _hint(self, h, sigma):
        if h.topic == "friction":
            bs = [self.mu[k] for k in (h.scope or []) if 0 <= k < NC]
        else:
            bs = [self.c if h.topic == "com" else self.e]
        for b in bs:
            b.hints[h.id] = b.gauss(h.value, sigma)
        self.hyp_refs[h.id] = bs
        self.hm[h.id] = dict(issue=self.cur_ep, resolve=None, exp0=self.n_exp, exp1=None, n_tests=0)

    def _unhint(self, h):
        for b in self.hyp_refs.get(h.id, []):
            b.hints.pop(h.id, None)

    def _ver(self, h, ok):
        st = h.status
        self.cc.verify(h.id, bool(ok))
        if h.status != st:
            self.hm[h.id].update(resolve=self.cur_ep, exp1=self.n_exp)

    def _verify(self, fct):
        for h in list(self.cc.bb.hypotheses.values()):
            if h.status != "pending":
                continue
            if h.topic == "friction":
                cells = (h.test or {}).get("cells") or []
                ms = [m for k, m in fct["mu_m"] if k in cells]
                if len(ms) >= 4:
                    se = 0.078 / math.sqrt(len(ms))
                    self._ver(h, abs(float(np.mean(ms)) - h.value) < 0.3 * h.value + 0.03 + 2.5 * se)
            elif h.topic == "com" and fct["edge_obs"]:
                e, fell, s = fct["edge_obs"]
                hint_pred, plain = s * h.value > e, s * self.c.median(hints=False) > e
                if hint_pred != plain:
                    self._ver(h, hint_pred == fell)
            elif h.topic == "restitution" and fct["bounces"]:
                self._ver(h, abs(float(np.mean(fct["bounces"])) - h.value) < 0.25)

    def learn(self, ep, st, fct):
        self._verify(fct)
        self.update_beliefs(fct)

    # --- активные эксперименты: HVWE сам выбирает толчок/постановку, максимально различающую гипотезу и «пустую» модель
    def _plan(self, h):
        if h.topic == "friction":
            cells = [k for k in ((h.test or {}).get("cells") or []) if 0 <= k < NC]
            k = max(cells, key=lambda j: self.mu[j].std())
            d = 1.0 if k < 5 else -1.0
            return dict(kind="push", x=(k * 0.2 - 0.9) - 0.08 * d, y=0.0, vx=1.0 * d, vy=0.0)
        if h.topic == "com":
            s = 1 if h.value >= 0 else -1
            c0 = self.c.median(hints=False)
            lo, hi = max(0.0, s * c0), max(0.0, s * h.value)
            if abs(hi - lo) < 0.006:
                s, lo, hi = 1, max(0.0, c0), max(0.0, h.value)
                if abs(hi - lo) < 0.006:
                    return None
            return dict(kind="place", e=(lo + hi) / 2, side=s)
        return dict(kind="push", x=0.5, y=0.28, vx=0.0, vy=1.3)

    def run_tests(self, real, rng, budget=2):
        for h in [h for h in self.cc.bb.hypotheses.values() if h.status == "pending"][:6]:
            if budget <= 0 or not self.active:
                break
            if self.hm[h.id]["n_tests"] >= 4:
                continue
            p = self._plan(h)
            if p is None:
                continue
            self.hm[h.id]["n_tests"] += 1
            budget -= 1
            if p["kind"] == "place":
                ep = real.episode("place", p["side"] * (1.0 - p["e"]), float(rng.uniform(-0.3, 0.3)), 0.0, 0.0, rng, e=p["e"], side=p["side"])
            else:
                ep = real.episode("push", p["x"], p["y"], p["vx"], p["vy"], rng)
            self.n_exp += 1
            f = facts2(ep)
            self._verify(f)
            self.update_beliefs(f)

    def extra(self):
        w = self.world
        hs = list(self.cc.bb.hypotheses.values())
        def good(h):
            if h.topic == "friction":
                tc = (h.test or {}).get("cells") or [0]
                tr = np.mean([true_mu(w, k) for k in tc])
                return abs(h.value - tr) < 0.3 * tr + 0.03
            if h.topic == "com":
                return abs(h.value - 0.03 * w["com_sign"]) < 0.012
            return abs(h.value - (0.6 if w["bouncy"] else 0.15)) < 0.25
        res = [(h, self.hm[h.id]) for h in hs]
        rs = [(h, m) for h, m in res if m["resolve"] is not None]
        return dict(hyps=len(hs), good=sum(good(h) for h in hs), resolved=len(rs),
                    confirmed_good=sum(good(h) and h.status == "confirmed" for h in hs), confirmed_wrong=sum((not good(h)) and h.status == "confirmed" for h in hs),
                    rejected_wrong=sum((not good(h)) and h.status == "rejected" for h in hs), rejected_good=sum(good(h) and h.status == "rejected" for h in hs),
                    wrong=sum(not good(h) for h in hs), n_exp=self.n_exp,
                    ep_to_resolve=[m["resolve"] - m["issue"] for _, m in rs], exp_to_resolve=[m["exp1"] - m["exp0"] for _, m in rs],
                    trust={k: round(self.cc.bb.trust.score(k), 2) for k in self.cc.bb.trust.ab})


class SysId2(Arm):
    """d / d0: симулятор + подбор параметров по траекториям; d стартует с догадки из заметок, d0 — с паспорта."""
    MUC = np.geomspace(0.02, 0.8, 16)

    def __init__(self, use_notes):
        super().__init__()
        self.use_notes = use_notes
        self.name = "d_sysid_notes" if use_notes else "d0_sysid"
        self.mu, self.e, self.c, self.c0 = list(DEFAULT["mu"]), DEFAULT["e"], 0.0, 0.0
        self.hist, self.cons = [], []

    def start(self, notes):
        if self.use_notes:
            self.mu, self.e, self.c = params_from_notes(notes)
            self.c0 = self.c

    def params(self):
        return self.mu, self.e, self.c

    def _loss(self, h, mu, e):
        tr, _ = rollout(*h["st"], mu, e, self.c, dt=1 / 90)
        idx = np.arange(0, min(h["n"], 91), 3)
        return float(((tr[idx, :2] - h["obs"][idx, :2]) ** 2).sum())

    def learn(self, ep, st, fct):
        n = int(np.argmin(ep["obs_pos"][:, 2] > 0.43)) if not (ep["obs_pos"][:, 2] > 0.43).all() else 91
        h = dict(st=st, obs=ep["obs_pos"], n=max(n, 2), cells=set(fct["cells"]), bounce=bool(fct["bounces"]))
        self.hist.append(h)
        if fct["edge_obs"]:
            self.cons.append(fct["edge_obs"])
        if self.cons:
            err = np.array([sum(((s * c > e_) != f_) for e_, f_, s in self.cons) for c in CG])
            S = CG[err == err.min()]
            W = S[np.abs(S - self.c0) <= 0.04]
            self.c = float(np.median(W if len(W) else S))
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
            rel = [x for x in self.hist if x["bounce"]]
            if rel:
                self.e = float(min(np.linspace(0.1, 0.9, 9), key=lambda v: sum(self._loss(x, self.mu, v) for x in rel)))


def run_seed(seed, n_ep, cond, out):
    rng = np.random.default_rng(10_000 + seed)
    world = make_world(rng)
    notes, meta = make_notes(world, cond, rng)
    eps, real = make_episodes(seed, n_ep, hidden_of(world), both_sides=True, keep_real=True)
    arms = [H2(), LLMNotes(), HvweC(seed, True, world), HvweC(seed, False, world), SysId2(True), SysId2(False)]
    rngs = [np.random.default_rng(50_000 + seed * 10 + i) for i in range(len(arms))]
    for a in arms:
        a.start(notes)
    for ep in eps:
        st, f = estimate_state(ep["obs_pos"], ep["obs_vel"]), facts2(ep)
        for a, r in zip(arms, rngs):
            a.cur_ep = ep["i"]
            (traj, pfell), lat = a.predict(st)
            err = np.linalg.norm(traj - ep["truth"], axis=1)
            rec = dict(cond=cond, seed=seed, arm=a.name, ep=ep["i"], kind=ep["kind"], fell=ep["fell"], pred_fell=bool(pfell), lat_ms=lat,
                       notes_meta=meta, **{k: float(err[i]) for k, i in HORIZ.items()})
            a.learn(ep, st, f)
            if a.active:
                a.run_tests(real, r)
            if ep["i"] == n_ep - 1:
                rec["extra"] = a.extra()
            out.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    real.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default=str(HERE / "results2.jsonl"))
    a = ap.parse_args()
    t0 = time.time()
    with open(a.out, "w") as f:
        for cond in COND:
            for s in range(a.seeds):
                run_seed(s, a.episodes, cond, f)
            f.flush()
            print(cond, "done", round(time.time() - t0, 1), "s", flush=True)
