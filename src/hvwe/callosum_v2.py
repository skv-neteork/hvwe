"""callosum_v2 — мост подкорка (HVWE) <-> кора (LLM), обмен НАМЕРЕНИЯМИ, а не кадрами.

Общая доска (Blackboard): объекты с ID, убеждения о скрытых свойствах (среднее±σ), правила, гипотезы
(источник, доверие), цели, тревоги. Обе стороны читают/пишут её.
Уровни: L1 рефлекс (синхронно, внутри HVWE, LLM не вызывается никогда),
        L2 отложенный (асинхронный запрос к LLM с таймаутом; HVWE пока действует на рефлексах),
        L3 подробный проект объекта (CSG/SDF-чертёж, компилируется по требованию, shape_sdf).
Вверх:  INSPECT, SURPRISE_REPORT, VETO, SPRT_SYNC, PULSE.   Вниз: HYPOTHESIS, THOUGHT_EXPERIMENT, GOAL, NAVIGATE, BLUEPRINT.
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .bayes_laws import HypothesisEvidence

INSPECT, SURPRISE_REPORT, VETO, SPRT_SYNC, PULSE = "INSPECT", "SURPRISE_REPORT", "VETO", "SPRT_SYNC", "PULSE"
HYPOTHESIS, THOUGHT_EXPERIMENT, GOAL, NAVIGATE, BLUEPRINT = "HYPOTHESIS", "THOUGHT_EXPERIMENT", "GOAL", "NAVIGATE", "BLUEPRINT"
UP = (INSPECT, SURPRISE_REPORT, VETO, SPRT_SYNC, PULSE)
DOWN = (HYPOTHESIS, THOUGHT_EXPERIMENT, GOAL, NAVIGATE, BLUEPRINT)


@dataclass
class Hypothesis:
    id: str
    topic: str                 # тема для счёта доверия: 'friction' | 'com' | 'restitution' | ...
    obj: str
    prop: str
    value: float
    scope: Any = None          # к чему относится (клетки стола, регион)
    source: str = "llm"
    trust_at_issue: float = 0.5
    test: Optional[dict] = None  # предложенная проверка
    evidence: HypothesisEvidence = field(default_factory=HypothesisEvidence)
    status: str = "pending"    # pending | confirmed | rejected | timeout


class Trust:
    """Доверие к LLM по темам: Beta(1,1)-апостериор, среднее — оценка точности её гипотез."""

    def __init__(self):
        self.ab: Dict[str, List[float]] = {}

    def update(self, topic: str, ok: bool):
        a = self.ab.setdefault(topic, [1.0, 1.0])
        a[0 if ok else 1] += 1.0

    def score(self, topic: str) -> float:
        a = self.ab.get(topic, [1.0, 1.0])
        return a[0] / (a[0] + a[1])


class Blackboard:
    def __init__(self):
        self.lock = threading.RLock()
        self.objects: Dict[str, dict] = {}
        self.beliefs: Dict[str, dict] = {}      # ключ 'obj/prop[/scope]' -> {'mean','std','n'}
        self.rules: List[dict] = []
        self.hypotheses: Dict[str, Hypothesis] = {}
        self.goals: List[dict] = []
        self.alerts: List[dict] = []
        self.blueprints: Dict[str, bytes] = {}  # L3, сжатые zlib
        self.experiments: List[dict] = []
        self.trust = Trust()
        self.log: List[dict] = []               # журнал намерений (направление, тип, t)

    def set_object(self, oid: str, **kw):
        with self.lock:
            self.objects.setdefault(oid, {"id": oid}).update(kw)

    def set_belief(self, key: str, mean: float, std: float, n: int = 0):
        with self.lock:
            self.beliefs[key] = {"mean": float(mean), "std": float(std), "n": int(n)}

    def alert(self, kind: str, **kw):
        with self.lock:
            self.alerts.append({"kind": kind, "t": time.time(), **kw})

    def summary(self, max_items: int = 8) -> dict:
        """Компактная картина мира для пульса (самые неопределённые убеждения, активные гипотезы, цели, тревоги)."""
        with self.lock:
            bel = sorted(self.beliefs.items(), key=lambda kv: -kv[1]["std"])[:max_items]
            return {"objects": {k: {a: v[a] for a in ("pos", "vel") if a in v} for k, v in list(self.objects.items())[:max_items]},
                    "uncertain": {k: [round(v["mean"], 3), round(v["std"], 3)] for k, v in bel},
                    "hypotheses": {h.id: [h.topic, h.status, round(h.evidence.posterior_mean, 2)] for h in list(self.hypotheses.values())[-max_items:]},
                    "goals": self.goals[-3:], "alerts": [a["kind"] for a in self.alerts[-3:]],
                    "trust": {k: round(self.trust.score(k), 2) for k in self.trust.ab}}


# ---------------------------------------------------------------- LLM-клиенты (подключаемые)
class StubLLM:
    """Детерминированная эвристика (не настоящая LLM). Отвечает по карточке INSPECT; с вероятностью p_wrong
    даёт заведомо неверную подсказку (чтобы SPRT было что отвергать)."""

    def __init__(self, seed: int = 0, p_wrong: float = 0.3, latency_s: float = 0.0, default_mu: float = 0.30):
        self.rng, self.p_wrong, self.latency_s, self.default_mu = random.Random(seed), p_wrong, latency_s, default_mu
        self.calls = 0

    def ask(self, intent: dict) -> List[dict]:
        self.calls += 1
        if self.latency_s:
            time.sleep(self.latency_s)
        if intent.get("type") != INSPECT:
            return []
        c, wrong, obj = intent.get("card", {}), self.rng.random() < self.p_wrong, intent.get("obj", "?")
        out = []
        if c.get("fell_unexpectedly") is not None:       # край стола / центр масс
            e = float(c["edge_dist"])
            guess = (e + 0.01) if c["fell_unexpectedly"] else max(0.0, e - 0.01)
            if wrong:
                guess = 0.0 if c["fell_unexpectedly"] else 0.07
            out.append({"type": HYPOTHESIS, "topic": "com", "obj": obj, "prop": "com_offset", "value": round(guess, 4),
                        "scope": None, "test": {"do": "place", "edge_dist": round(e, 3)}})
        if c.get("slide_ratio") is not None and abs(c["slide_ratio"] - 1) > 0.3:   # трение
            mu = c["mu_pred"] / max(c["slide_ratio"], 0.05)
            if wrong:
                mu = self.default_mu * (3.0 if c["slide_ratio"] > 1 else 0.2)
            cells = sorted(set(c.get("cells", [])))
            ext = sorted(set(cells) | {k - 1 for k in cells} | {k + 1 for k in cells})  # «пятно шире, чем след»
            out.append({"type": HYPOTHESIS, "topic": "friction", "obj": obj, "prop": "mu", "value": round(min(1.0, max(0.01, mu)), 3),
                        "scope": ext, "test": {"do": "push", "cells": cells}})
        if c.get("bounce_ratio") is not None and abs(c["bounce_ratio"] - c["e_pred"]) > 0.15:   # упругость
            e = c["bounce_ratio"] if not wrong else 0.95 - c["bounce_ratio"] * 0.5
            out.append({"type": HYPOTHESIS, "topic": "restitution", "obj": obj, "prop": "e", "value": round(min(0.95, max(0.05, e)), 3),
                        "scope": None, "test": {"do": "push_at_wall"}})
        return out


class OpenAICompatLLM:
    """OpenAI-совместимый чат (HVWE_BENCH_BASE_URL / _MODEL / _API_KEY), ответ — JSON-список намерений."""
    SYS = ("Ты кора для подкорки-модели мира. Получаешь JSON-намерение INSPECT с карточкой (что ждали, что увидели). "
           'Ответь ТОЛЬКО JSON-списком гипотез: [{"type":"HYPOTHESIS","topic":"friction|com|restitution","obj":..,'
           '"prop":..,"value":число,"scope":null|[клетки],"test":{...}}]')

    def __init__(self):
        self.base = os.environ.get("HVWE_BENCH_BASE_URL", "").rstrip("/")
        self.model = os.environ.get("HVWE_BENCH_MODEL", "")
        self.key = os.environ.get("HVWE_BENCH_API_KEY", "")

    @staticmethod
    def available() -> bool:
        return bool(os.environ.get("HVWE_BENCH_BASE_URL") and os.environ.get("HVWE_BENCH_MODEL"))

    def ask(self, intent: dict) -> List[dict]:
        body = json.dumps({"model": self.model, "temperature": 0.0, "max_tokens": 600, "messages": [
            {"role": "system", "content": self.SYS}, {"role": "user", "content": json.dumps(intent, ensure_ascii=False)}]}).encode()
        req = urllib.request.Request(self.base + "/chat/completions", data=body, method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key or 'none'}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            txt = json.loads(r.read())["choices"][0]["message"]["content"]
        a, b = txt.find("["), txt.rfind("]")
        data = json.loads(txt[a:b + 1]) if a >= 0 <= b else []
        return [d for d in data if isinstance(d, dict) and d.get("type") in DOWN]




class LocalHFCallosumLLM:
    """Адаптер Callosum v2 к любой локальной LLM (например, QwenColabBackend), переводящий INSPECT/SURPRISE_REPORT в строгие намерения DOWN."""
    SYS_V2 = (
        "Ты Кора (левое полушарие) для физической модели мира HVWE. Получаешь JSON-намерение INSPECT с карточкой объекта/сюрприза. "
        "Ответь ТОЛЬКО валидным JSON-массивом намерений вида:\n"
        '[{"type":"HYPOTHESIS","topic":"friction|restitution|com|props","obj":"имя","prop":"mu|e|flammable|thermal|liquid|volatile|fragile","value":0.0..1.0}]'
    )

    def __init__(self, backend_fn):
        self.backend_fn = backend_fn
        self.calls = 0

    def ask(self, intent: dict) -> List[dict]:
        self.calls += 1
        raw = self.backend_fn(self.SYS_V2, json.dumps(intent, ensure_ascii=False))
        a, b = raw.find("["), raw.rfind("]")
        if a < 0 or b < a:
            # Если модель вернула одиночный JSON-объект вместо списка
            a1, b1 = raw.find("{"), raw.rfind("}")
            if a1 >= 0 and b1 > a1:
                raw = "[" + raw[a1:b1 + 1] + "]"
                a, b = 0, len(raw) - 1
            else:
                return []
        try:
            data = json.loads(raw[a:b + 1])
        except Exception:
            return []
        return [d for d in data if isinstance(d, dict) and d.get("type") in DOWN and "prop" in d and "value" in d]


def make_llm(seed: int = 0, **kw):
    return OpenAICompatLLM() if OpenAICompatLLM.available() else StubLLM(seed=seed, **kw)


# ---------------------------------------------------------------- сам мост
class Callosum:
    HYP_SIGMA = {"friction": 0.06, "com": 0.012, "restitution": 0.15}   # базовая «слабость» априора гипотезы

    def __init__(self, llm=None, bb: Optional[Blackboard] = None, timeout_s: float = 2.0, hippocampus=None,
                 canvas=None, physics_map=None, experiment_runner: Optional[Callable[[dict], dict]] = None,
                 on_hypothesis: Optional[Callable[[Hypothesis, float], None]] = None,
                 on_reject: Optional[Callable[[Hypothesis], None]] = None,
                 inspect_threshold: float = 0.25, persistent_streak: int = 2, pulse_period_s: Optional[float] = None):
        self.llm, self.bb, self.timeout_s = llm, bb or Blackboard(), timeout_s
        self.hip, self.canvas, self.runner = hippocampus, canvas, experiment_runner
        self.physics = physics_map           # разреженный слой физики мест (physics_map.PlacePhysics)
        self.on_hypothesis, self.on_reject = on_hypothesis, on_reject
        self.inspect_threshold, self.persistent_streak, self.pulse_period_s = inspect_threshold, persistent_streak, pulse_period_s
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.pending: List[tuple] = []     # (future, intent, t_sent)
        self.stats = {"L1_calls": 0, "L1_ms": 0.0, "L2_sent": 0, "L2_done": 0, "L2_timeout": 0, "L3_blueprints": 0, "pulses": 0}
        self._last_pulse = 0.0
        self._hid = 0

    # ---- L1: рефлекс, синхронный, LLM не трогает
    def reflex(self, fn: Callable, *a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        self.stats["L1_calls"] += 1
        self.stats["L1_ms"] += (time.perf_counter() - t0) * 1e3
        return out

    # ---- триггер INSPECT: заметность*неопределённость или упорный сюрприз
    def should_inspect(self, salience: float, uncertainty: float, surprise_streak: int = 0) -> bool:
        return salience * uncertainty >= self.inspect_threshold or surprise_streak >= self.persistent_streak

    def _log(self, direction: str, msg: dict):
        with self.bb.lock:
            self.bb.log.append({"dir": direction, "type": msg.get("type"), "t": time.time()})

    # ---- L2: отправка вверх (не блокирует)
    def send_up(self, intent: dict) -> Optional[Future]:
        assert intent.get("type") in UP, intent.get("type")
        self._log("up", intent)
        if self.llm is None:
            return None
        self.stats["L2_sent"] += 1
        fut = self._pool.submit(self.llm.ask, intent)
        self.pending.append((fut, intent, time.time()))
        return fut

    def inspect(self, obj: str, card: dict, salience: float = 0.0, uncertainty: float = 0.0, surprise_streak: int = 0,
                force: bool = False) -> Optional[Future]:
        if not (force or self.should_inspect(salience, uncertainty, surprise_streak)):
            return None
        self.bb.alert("inspect", obj=obj)
        return self.send_up({"type": INSPECT, "obj": obj, "card": card})

    def surprise_report(self, obj: str, expected, observed, tried=None):
        return self.send_up({"type": SURPRISE_REPORT, "obj": obj, "expected": expected, "observed": observed, "tried": tried or []})

    def sprt_sync(self) -> Optional[Future]:
        st = {h.id: h.status for h in self.bb.hypotheses.values()}
        return self.send_up({"type": SPRT_SYNC, "status": st})

    def poll(self, wait: bool = False) -> List[dict]:
        """Забрать готовые ответы (L2) и применить их вниз. Просроченные помечаются timeout; HVWE не блокируется."""
        applied, still = [], []
        for fut, intent, t0 in self.pending:
            if fut.done() or wait:
                try:
                    msgs = fut.result(timeout=max(0.0, self.timeout_s - (time.time() - t0)) if wait else 0)
                except (FutTimeout, Exception):  # таймаут или ошибка клиента — рефлексы продолжают работать
                    self.stats["L2_timeout"] += 1
                    self.bb.alert("llm_timeout", intent=intent.get("type"))
                    continue
                self.stats["L2_done"] += 1
                for m in msgs or []:
                    r = self.apply_down(m)
                    if r is not None:
                        applied.append(r)
            elif time.time() - t0 > self.timeout_s:
                self.stats["L2_timeout"] += 1
                self.bb.alert("llm_timeout", intent=intent.get("type"))
            else:
                still.append((fut, intent, t0))
        self.pending = still
        return applied

    # ---- вниз
    def apply_down(self, msg: dict):
        t = msg.get("type")
        if t not in DOWN:
            return None
        self._log("down", msg)
        if t == HYPOTHESIS:
            return self._hypothesis(msg)
        if t == THOUGHT_EXPERIMENT:
            return self._experiment(msg)
        if t in (GOAL, NAVIGATE):
            return self._navigate(msg)
        if t == BLUEPRINT:
            return self._blueprint(msg)

    def _hypothesis(self, m: dict) -> Hypothesis:
        self._hid += 1
        topic = str(m.get("topic", "misc"))
        tr = self.bb.trust.score(topic)
        h = Hypothesis(id=f"h{self._hid}", topic=topic, obj=str(m.get("obj", "?")), prop=str(m["prop"]), value=float(m["value"]),
                       scope=m.get("scope"), source="llm", trust_at_issue=tr, test=m.get("test"))
        with self.bb.lock:
            self.bb.hypotheses[h.id] = h
        sigma = self.HYP_SIGMA.get(topic, 0.1) / max(0.3, (2 * tr)) ** 0.5   # чем выше доверие к теме, тем сильнее априор
        if self.on_hypothesis:
            self.on_hypothesis(h, sigma)
        return h

    def verify(self, hid: str, supported: bool, weight: float = 1.0) -> str:
        """Исход проверки гипотезы опытом. Обновляет SPRT, при решении — доверие к теме и обратная связь."""
        h = self.bb.hypotheses.get(hid)
        if h is None or h.status != "pending":
            return h.status if h else "unknown"
        res = h.evidence.observe_support(weight) if supported else h.evidence.observe_opportunity_miss(weight)
        if res == "CONFIRMED":
            h.status = "confirmed"
        elif res == "DEBUNKED":
            h.status = "rejected"
        if h.status != "pending":
            self.bb.trust.update(h.topic, h.status == "confirmed")
            if h.status == "rejected" and self.on_reject:
                self.on_reject(h)
            self.send_up({"type": VETO if h.status == "rejected" else SPRT_SYNC, "hyp": h.id, "status": h.status, "topic": h.topic})
        return h.status

    def _experiment(self, m: dict) -> dict:
        runner = self.runner
        if runner is None and self.canvas is not None:
            def runner(sc):
                self.canvas.reset()
                self.canvas.spawn_scene(sc.get("objects", []))
                return self.canvas.act_and_simulate(sc.get("actions", []), float(sc.get("duration", 1.0)))
        res = runner(m.get("scenario", {})) if runner else {"error": "no runner"}
        rec = {"q": m.get("q", ""), "result": res}
        self.bb.experiments.append(rec)
        if self.llm is not None:
            self.send_up({"type": SURPRISE_REPORT, "obj": m.get("obj", "?"), "expected": m.get("q", ""), "observed": res, "tried": []})
        return rec

    def _navigate(self, m: dict) -> dict:
        """Маршрут по hippocampus_map: список мест и чанков, которые нужно подгрузить по пути."""
        self.bb.goals.append({k: v for k, v in m.items() if k != "type"})
        hip = self.hip
        if hip is None or "from" not in m or "to" not in m:
            return {"route": [], "preload": [], "physics": {}}
        route = hip.find_room_route(int(m["from"]), int(m["to"]))
        preload: List[int] = []
        if route:
            radius = int(m.get("radius", 1))
            keep = set(route)
            for s in route:                       # коридор вдоль пути + соседи радиусом radius
                keep |= set(hip.load_chunk_around(s, radius_hops=radius))
            hip.load_chunk_around(route[0], radius_hops=radius, extra_corridor=route)
            preload = sorted(keep)
        phys = self.physics.preload(route) if (self.physics is not None and route) else {}
        return {"route": route, "preload": preload, "physics": phys}   # поправки физики мест маршрута (только отклонения)

    def _blueprint(self, m: dict) -> dict:
        from .shape_sdf import compile_recipe
        bp = compile_recipe(m["recipe"], *(m.get("bounds") or [(-1, -1, -1), (1, 1, 1)]))
        blob = bp.compress()
        self.bb.blueprints[str(m.get("obj", "?"))] = blob
        self.stats["L3_blueprints"] += 1
        return {"obj": m.get("obj"), "bytes": len(blob), "volume": bp.volume()}

    def blueprint(self, obj: str):
        """Достать чертёж из холодного хранения (распаковка по требованию)."""
        from .shape_sdf import Blueprint
        blob = self.bb.blueprints.get(obj)
        return Blueprint.decompress(blob) if blob else None

    # ---- пульс
    def maybe_pulse(self, now: Optional[float] = None) -> Optional[Future]:
        if not self.pulse_period_s:
            return None
        now = time.time() if now is None else now
        if now - self._last_pulse < self.pulse_period_s:
            return None
        self._last_pulse = now
        self.stats["pulses"] += 1
        return self.send_up({"type": PULSE, "world": self.bb.summary()})

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
