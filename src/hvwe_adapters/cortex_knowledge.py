import json
import re
from typing import Any, Callable, Dict, List, Optional
import numpy as np
from .habit_compiler import HabitCompiler
from .scene_reporter import describe_rgb, clean_concept_label

import logging as _logging
_log = _logging.getLogger(__name__)


SYSTEM_PROMPT_IDENTIFY_RU = """Ты — Кора (справочная память) агента HVWE.
Глаза назвали новый класс объекта и измерили его размер и цвет.
Верни его НЕВИДИМЫЕ физические свойства (они пройдут проверку опытом через SPRT).

Шкалы:
- mass_kg: типичная масса в кг (> 0.01)
- hardness: 0.0 (очень мягкий) .. 1.0 (камень/металл)
- fragility: 0.0 (не бьётся) .. 1.0 (стекло/хрупкое)
- restitution: коэффициент упругого отскока от пола!
  0.0..0.1 для людей, мебели, тяжёлых и мягких тел (они НЕ отскакивают!);
  0.6..0.9 только для резиновых/надувных мячей и пружин.
- thermal: -1.0 (лёд) .. 0.0 (комнатный) .. +1.0 (открытый огонь/жар)
- flammable: 0.0..1.0 горючесть (бензин/спирт/газ 0.95, бумага/дерево 0.6, вода/камень 0.0)
- volatile: 0.0..1.0 летучесть/пары (бензин/спирт/ацетон 0.85, обычные тела 0.0)
- liquid: 0.0..1.0 жидкость (вода/спирт/масло 1.0, твёрдое 0.0)
- conductor: 0.0..1.0 электропроводность (металл/вода 0.9, пластик/дерево 0.0)
- electric: 0.0..1.0 источник тока/напряжения (розетка/оголённый провод 0.9, остальное 0.0)
- static_prob: 0.0..1.0 вероятность, что объект этого класса САМ не двигается (дом/холм/дерево/разметка 0.99, скамейка 0.95, мусорный бак 0.9, припаркованная-но-способная-ехать машина 0.5, человек/животное 0.02)
- typical_speed_mps: типичная скорость движения м/с (дом 0, человек 1.4, бегун 4, машина 8)
- danger: 0.0..1.0 опасность при столкновении
- is_agent: true, если объект движется САМ (человек, животное, машина с мотором), false для пассивных (мяч, скамейка, зонт)

Верни ТОЛЬКО короткий валидный JSON без пояснений:
{"mass_kg":1.0,"hardness":0.5,"fragility":0.1,"restitution":0.05,"thermal":0.0,"static_prob":0.5,"typical_speed_mps":1.0,"danger":0.3,"is_agent":false,"default_action":"OBSERVE"}"""


SYSTEM_PROMPT_REFLECT_RU = """Ты — Кора (стратегическое мышление) агента HVWE.
Правое полушарие прислало тебе 3D-факты сцены и твою прошлую память (memory: прошлые выводы, вердикты SPRT, активная цель).
Продолжай рассуждение шаг за шагом, опираясь на новые факты и результаты проверок SPRT.

Ты можешь:
1) Назначить группам агентов valence (+0.8, -0.8 или 0.0) в agent_relations (до 6 главных агентов).
2) Задать стратегическую цель и волевой порог риска risk_budget (0.0..1.0) в goal_update (или null, если менять не нужно).
3) Выдвинуть 1-2 УНИВЕРСАЛЬНЫЕ проверяемые гипотезы для SPRT в rules_a_to_b вида «событие A -> условие или событие B»:
   Доступные события: BOUNCE, SLIDE_DECEL, CONTACT_PUSH, OBJECT_TRANSFER, TRAJECTORY_ATTRACTOR, COLLECTIVE_SHIFT, CONTACT_CLASH, GOAL_BLOCKED.
   - Условное правило (then_event=""): проверяет поля события A (например, when_event="OBJECT_TRANSFER", then_filter={"color_dist":{"<":0.35}} или when_event="BOUNCE", when_filter={"bp_id":1006}, then_filter={"e":{">=":0.3}}).
   - Временное правило (then_event задано): после when_event в течение window_ticks произойдёт then_event.
4) Записать 1-2 коротких вывода о закономерностях сцены в scene_rules.

Верни ТОЛЬКО компактный валидный JSON (без markdown-текста вокруг):
{"agent_relations":[{"agent_id":2,"group":"г1","valence":0.8}],"goal_update":null,"pair_rules":[],"rules_a_to_b":[{"name":"r1","when_event":"OBJECT_TRANSFER","when_filter":{},"then_event":"","then_filter":{"color_dist":{"<":0.35}},"window_ticks":20,"expect":true}],"scene_rules":["Краткий вывод."]}"""


def _repair_truncated_json(text: str) -> Optional[dict]:
    """Пытается аккуратно закрыть обрезанный по токен-лимиту JSON-объект."""
    s = text.strip()
    if not s.startswith("{"):
        return None
    # Пробуем обрезать хвост до последней завершённой запятой/скобки и дозакрыть стек
    for cut in (len(s), s.rfind("},"), s.rfind("],"), s.rfind('",'), s.rfind(",")):
        if cut <= 0:
            continue
        sub = s[:cut].rstrip().rstrip(",")
        if cut == s.rfind("},"):
            sub = s[:cut + 1]
        elif cut == s.rfind("],"):
            sub = s[:cut + 1]
        elif cut == s.rfind('",'):
            sub = s[:cut + 1]
        stack = []
        in_str, esc = False, False
        for ch in sub:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch in ("}", "]") and stack and stack[-1] == ch:
                stack.pop()
        if in_str:
            continue
        cand = sub + "".join(reversed(stack))
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except Exception:
            _log.debug("Починенный JSON всё равно не разбирается", exc_info=True)
            pass
    return None


def extract_json_block(raw_text: str) -> Optional[dict]:
    if not raw_text:
        return None
    text = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        if start == -1:
            return None
        end = text.rfind("}")
        text = text[start:end + 1] if end > start else text[start:]
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except Exception:
        _log.debug("JSON не разбирается, пробую починить усечённый вывод", exc_info=True)
        return _repair_truncated_json(text)


def match_event_filter(ev: dict, flt: Optional[dict]) -> bool:
    """
    Универсальная проверка условий на полях любого события (без зашитых доменов).
    Поддерживает: {"field": exact_val} и {"field": {"<": x, "<=": x, ">": x, ">=": x, "==": x, "!=": x}}.
    """
    if not flt or not isinstance(flt, dict):
        return True
    for key, cond in flt.items():
        if key not in ev or ev[key] is None:
            return False
        val = ev[key]
        if isinstance(cond, dict):
            for op, thr in cond.items():
                try:
                    fv, ft = float(val), float(thr)
                except (TypeError, ValueError):
                    if op == "==" and val != thr:
                        return False
                    if op == "!=" and val == thr:
                        return False
                    continue
                if op == "<" and not (fv < ft):
                    return False
                elif op == "<=" and not (fv <= ft):
                    return False
                elif op == ">" and not (fv > ft):
                    return False
                elif op == ">=" and not (fv >= ft):
                    return False
                elif op == "==" and not (abs(fv - ft) <= 1e-6):
                    return False
                elif op == "!=" and not (abs(fv - ft) > 1e-6):
                    return False
        else:
            if isinstance(val, (int, float)) and isinstance(cond, (int, float)):
                if abs(float(val) - float(cond)) > 1e-6:
                    return False
            elif str(val) != str(cond):
                return False
    return True


def collect_step_events(brain, step_out: dict) -> List[dict]:
    """Собирает все события одного тика Правого полушария в единый нейтральный поток."""
    events: List[dict] = []
    tick = int(step_out.get("tick", brain.tick))

    for d in step_out.get("dynamometer", []):
        kind = d.get("kind")
        if kind == "BOUNCE_RESTITUTION":
            iid = d.get("iid")
            inst = brain.core.instances.get(iid)
            events.append({
                "event": "BOUNCE", "tick": tick, "iid": iid,
                "bp_id": int(inst.blueprint_id) if inst is not None else 0,
                "e": float(d.get("e", 0.0)), "survived": True,
            })
        elif kind == "SLIDE_DECEL" or kind == "SLIDE_FRICTION":
            events.append({"event": "SLIDE_DECEL", "tick": tick, "bp_id": int(d.get("bp_id", 0)), "mu": float(d.get("mu", 0.0))})

    for ce in step_out.get("causal_events", []):
        ct = ce.get("type")
        if ct == "contact_push":
            events.append({
                "event": "CONTACT_PUSH", "tick": tick,
                "cause_id": ce.get("cause_id"), "effect_id": ce.get("effect_id"),
                "dv": float(ce.get("dv", 0.0)),
            })
        elif ct == "agency_detected":
            events.append({"event": "AGENCY_DETECTED", "tick": tick, "agent_id": ce.get("agent_id"), "dv": float(ce.get("dv", 0.0))})

    for sr in step_out.get("social_relations", []):
        st = sr.get("type")
        if st in ("OBJECT_TRANSFER", "TRAJECTORY_ATTRACTOR", "COLLECTIVE_SHIFT", "CONTACT_CLASH", "CARRYING", "MOVING_TOGETHER"):
            ev = dict(sr)
            ev["event"] = st
            ev["tick"] = int(sr.get("tick", tick))
            events.append(ev)

    for fp in step_out.get("forked_prototypes", []):
        events.append({"event": "PROTOTYPE_FORK", "tick": tick, "iid": fp.get("iid"), "error_m": fp.get("error_m")})

    dec = step_out.get("decision") or {}
    if dec.get("goal_blocked"):
        events.append({
            "event": "GOAL_BLOCKED", "tick": tick,
            "threat_level": dec.get("threat_level", 0.0),
            "risk_budget": dec.get("risk_budget", 0.0),
            "blocked_by": dec.get("mode", ""),
        })

    return events


class QwenColabBackend:
    """Локальный бэкенд Коры для GPU (Colab T4 / локальный ПК): Qwen2.5-7B или 3B в 4-bit."""
    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct", load_in_4bit: bool = True, max_new_tokens: int = 768):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if load_in_4bit and torch.cuda.is_available():
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                     bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        else:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None)
        self.model.eval()

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        import torch
        max_in = 2560
        sys_ids = self.tokenizer.encode(system_prompt, add_special_tokens=False)
        usr_budget = max(256, max_in - len(sys_ids) - 64)
        usr_ids = self.tokenizer.encode(user_prompt, add_special_tokens=False)
        if len(usr_ids) > usr_budget:
            user_prompt = self.tokenizer.decode(usr_ids[:usr_budget], skip_special_tokens=True)
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        try:
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, temperature=None, top_p=None)
            text = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            del out_ids
        finally:
            del inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return text


class HeuristicCortexBackend:
    """Нейтральная офлайн-заглушка Коры для CPU-тестов без GPU (использует универсальный формат rules_a_to_b)."""
    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        req = extract_json_block(user_prompt) or {}
        if "size_m" in req and "label" in req and "active_agents" not in req:
            lbl = str(req.get("label", "")).lower()
            sz = req.get("size_m") or [0.4, 0.4, 0.4]
            vol = max(0.001, float(sz[0]) * float(sz[1]) * float(sz[2]))
            from hvwe.staticness import innate_spec
            _mob = innate_spec(lbl)
            if "человек" in lbl or "person" in lbl:
                spec = {"mass_kg": 70.0, "hardness": 0.4, "fragility": 0.1, "restitution": 0.05, "thermal": 0.2, "default_action": "TRACK_AGENT"}
            elif "мяч" in lbl or "ball" in lbl:
                spec = {"mass_kg": 0.6, "hardness": 0.4, "fragility": 0.1, "restitution": 0.75, "thermal": 0.0, "default_action": "TRACK_DYNAMIC"}
            elif "кружк" in lbl or "cup" in lbl or "glass" in lbl:
                spec = {"mass_kg": 0.35, "hardness": 0.9, "fragility": 0.85, "restitution": 0.05, "thermal": 0.1, "default_action": "HANDLE_GENTLY"}
            else:
                spec = {"mass_kg": round(float(np.clip(vol * 120.0, 0.2, 150.0)), 2),
                        "hardness": 0.6, "fragility": 0.2, "restitution": 0.1, "thermal": 0.0, "default_action": "OBSERVE"}
            if _mob is not None:
                spec.update({"static_prob": _mob["static_prob"], "typical_speed_mps": _mob["typical_speed_mps"], "danger": _mob["danger"], "is_agent": _mob["is_agent"]})
            else:
                spec.update({"static_prob": 0.5, "typical_speed_mps": 1.0, "danger": 0.3, "is_agent": False})
            return json.dumps(spec, ensure_ascii=False)

        agents, objects = req.get("active_agents", []), req.get("passive_objects", [])
        transfers, attractors = req.get("object_transfers", []), req.get("attractor_zones", [])
        agent_relations, centroids = [], []
        for ag in agents[:6]:
            rgb = ag.get("rgb")
            if rgb is None:
                agent_relations.append({"agent_id": ag["id"], "group": "нейтральные", "valence": 0.0})
                continue
            v = np.asarray(rgb, dtype=np.float32)
            assigned = next((idx for idx, c in enumerate(centroids) if float(np.linalg.norm(v - c)) < 0.35), None)
            if assigned is None and len(centroids) < 2:
                assigned = len(centroids); centroids.append(v)
            elif assigned is None:
                assigned = int(np.argmin([float(np.linalg.norm(v - c)) for c in centroids]))
            agent_relations.append({"agent_id": ag["id"], "group": f"группа_{assigned + 1}",
                                    "valence": 0.8 if assigned == 0 else -0.8})

        rules_ab = []
        if transfers:
            rules_ab.append({
                "name": "transfer_color_match", "when_event": "OBJECT_TRANSFER", "when_filter": {},
                "then_event": "", "then_filter": {"color_dist": {"<": 0.35}}, "window_ticks": 1, "expect": True,
            })
        if attractors:
            rules_ab.append({
                "name": "attractor_to_shift", "when_event": "TRAJECTORY_ATTRACTOR", "when_filter": {},
                "then_event": "COLLECTIVE_SHIFT", "then_filter": {}, "window_ticks": 25, "expect": True,
            })
        for obj in objects:
            if obj.get("restitution") is not None and float(obj["restitution"]) >= 0.35:
                rules_ab.append({
                    "name": f"bp_{obj['bp_id']}_elastic", "when_event": "BOUNCE",
                    "when_filter": {"bp_id": int(obj["bp_id"])}, "then_event": "",
                    "then_filter": {"e": {">=": 0.3}}, "window_ticks": 1, "expect": True,
                })
                break

        rules = []
        if len(centroids) >= 2: rules.append("Активные агенты делятся на 2 визуально различимые группы.")
        if transfers: rules.append("Пассивный объект регулярно переходит между агентами.")
        if attractors: rules.append("Траектории объекта сходятся в устойчивой 3D-зоне притяжения.")
        if not rules: rules.append("Сцена спокойная, устойчивые закономерности пока формируются.")
        return json.dumps({
            "agent_relations": agent_relations, "goal_update": None,
            "pair_rules": [], "rules_a_to_b": rules_ab, "scene_rules": rules,
        }, ensure_ascii=False)


class CortexAgentLoop:
    """
    Универсальный цикл двустороннего обучения «Кора (LLM) <-> Правое полушарие (HVWE)» v7.7.0a4:
    1) Кэширование карточек классов по названию (не переспрашивает LLM заново про «человек»).
    2) Единый конструктор проверяемых правил «событие A -> условие/событие B» без зашитых шаблонов.
    3) Нить памяти Коры между циклами осмысления (прошлые выводы + вердикты SPRT + статус цели).
    4) Поддержка стратегических целей и волевого risk_budget (0.0..1.0).
    """
    def __init__(self, brain, bridge, llm_backend: Optional[Callable[[str, str], str]] = None):
        self.brain = brain
        self.bridge = bridge
        self.llm = llm_backend if llm_backend is not None else HeuristicCortexBackend()
        self.rule_specs: Dict[tuple, dict] = {}           # (name, scope) -> universal A->B spec
        self._pending_watches: List[dict] = []            # active temporal watches waiting for then_event
        self.identified_bps: set = set()
        self.identified_labels: Dict[str, dict] = {}      # normalized label -> cached LLM spec
        self.discovered_rules: List[str] = []
        self.verification_log: List[dict] = []
        self.group_assignments: Dict[int, dict] = {}
        self.identify_log: List[dict] = []
        self._seen_event_sigs: set = set()
        self._load_persisted_knowledge()

    def _load_persisted_knowledge(self):
        """Восстанавливает прошлые выводы Коры и кэш карточек классов из SQLite при старте новой сессии."""
        try:
            db = self.brain.loop.laws.db
            db.execute("CREATE TABLE IF NOT EXISTS l2_knowledge (l2_key TEXT PRIMARY KEY, payload_json TEXT)")
            row = db.execute("SELECT payload_json FROM l2_knowledge WHERE l2_key = ?", ("cortex_scene_rules",)).fetchone()
            if row and row[0]:
                data = json.loads(row[0])
                for r in data.get("rules", []):
                    if isinstance(r, str) and r not in self.discovered_rules:
                        self.discovered_rules.append(r)
            row_id = db.execute("SELECT payload_json FROM l2_knowledge WHERE l2_key = ?", ("cortex_label_cache",)).fetchone()
            if row_id and row_id[0]:
                cached = json.loads(row_id[0])
                if isinstance(cached, dict):
                    self.identified_labels.update(cached)
        except Exception:
            _log.warning("Не удалось загрузить кэш Коры из БД", exc_info=True)
            pass

    def register_rule_a_to_b(self, name: str, when_event: str, when_filter: Optional[dict] = None,
                             then_event: str = "", then_filter: Optional[dict] = None,
                             window_ticks: int = 20, expect: bool = True,
                             scope: Optional[tuple] = None, from_book: bool = True) -> dict:
        """Регистрирует ЛЮБОЕ универсальное правило «событие A -> условие или событие B» в карантин SPRT."""
        wf = dict(when_filter or {})
        tf = dict(then_filter or {})
        if scope is None:
            bp_in = wf.get("bp_id")
            scope = ("bp", int(bp_in)) if isinstance(bp_in, (int, float)) and int(bp_in) > 0 else ("global", 0)
        law = self.brain.loop.laws.register_law_hypothesis(
            name=str(name), value=np.array([1.0 if expect else 0.0], dtype=np.float32),
            scope=scope, from_book=from_book,
        )
        spec = {
            "name": str(name),
            "scope": scope,
            "when_event": str(when_event).strip().upper(),
            "when_filter": wf,
            "then_event": str(then_event or "").strip().upper(),
            "then_filter": tf,
            "window_ticks": max(1, int(window_ticks)),
            "expect": bool(expect),
        }
        self.rule_specs[(spec["name"], scope)] = spec
        return {"name": spec["name"], "scope": scope, "status": law.status}

    def _compile_spec_to_bp(self, bp_id: int, inst, spec: dict, raw_label: str, cached: bool = False) -> dict:
        bp = self.brain.core.blueprints[bp_id]
        mass_kg = max(0.02, float(spec.get("mass_kg", spec.get("mass", bp.mass_default))))
        base_props = {k: float(spec[k]) for k in ("hardness", "fragility", "restitution", "thermal") if k in spec and spec[k] is not None}
        l1_basics = {"mass": mass_kg, "props": base_props}
        for _k, _src in (("static_prob", "static_prob"), ("typical_speed", "typical_speed_mps"), ("danger", "danger")):
            if spec.get(_src) is not None:
                try:
                    l1_basics[_k] = float(spec[_src])
                except (TypeError, ValueError):
                    pass
        if spec.get("default_action"):
            l1_basics["default_action"] = str(spec["default_action"])
        l2_struct = {k: spec[k] for k in ("parts", "states") if spec.get(k)}

        HabitCompiler.compile_patch(self.brain, bp_id, l1_basics=l1_basics, l2_structure=l2_struct or None, from_book=True)
        inst.mass = mass_kg
        if spec.get("is_agent") is not None:                      # живой / неживой: используем социальный слой, без новых полей
            inst.is_agent = bool(spec["is_agent"])
            if inst.is_agent and l1_basics.get("typical_speed") is not None:
                try:
                    self.brain.ctrl.social.profile(inst.id).max_speed = max(0.2, float(l1_basics["typical_speed"]))
                except Exception:
                    pass
        bp.evidence = max(float(bp.evidence), 35.0)
        nf = getattr(self.brain, "neural_field", None)
        if nf is not None:
            nf.set_concept_features(bp_id, spec)
            if raw_label:
                nf.set_concept_features(raw_label, spec)

        # Проверяем физические свойства через единый конструктор правил (без спец-костылей!)
        if base_props.get("restitution", 0.0) >= 0.40:
            self.register_rule_a_to_b(
                name=f"bp_{bp_id}_elastic", when_event="BOUNCE", when_filter={"bp_id": bp_id},
                then_event="", then_filter={"e": {">=": 0.25}}, expect=True, scope=("bp", bp_id), from_book=True,
            )
        if base_props.get("fragility", 0.0) >= 0.65:
            self.register_rule_a_to_b(
                name=f"bp_{bp_id}_fragile", when_event="BOUNCE", when_filter={"bp_id": bp_id},
                then_event="", then_filter={"survived": False}, expect=True, scope=("bp", bp_id), from_book=True,
            )
        return {"tick": self.brain.tick, "bp_id": bp_id, "label": raw_label, "mass_kg": mass_kg, "props": base_props, "cached": cached}

    def handle_identify_requests(self, max_per_call: int = 3) -> List[dict]:
        msgs = self.brain.callosum.pop_by_kind("IDENTIFY_NEW_OBJECT", current_tick=self.brain.tick)
        handled: List[dict] = []
        llm_calls = 0
        for msg in msgs:
            iid, bp_id = int(msg.payload.get("iid", -1)), int(msg.payload.get("blueprint_id", -1))
            inst, bp = self.brain.core.instances.get(iid), self.brain.core.blueprints.get(bp_id)
            if inst is None or bp is None:
                self.brain.callosum.mark_identified(iid)
                continue
            if bp_id in self.identified_bps or bp.evidence >= 30.0 or not np.isnan(bp.props[3]):
                self.identified_bps.add(bp_id)
                self.brain.callosum.mark_identified(iid)
                continue

            raw_label = clean_concept_label(getattr(self.brain, 'observed_labels', {}).get(iid) or self.bridge.get_name(iid))
            if raw_label.startswith('объект'): raw_label = ''
            # Если Кора уже давала карточку для этого класса (например «человек») — переиспользуем мгновенно без вызова LLM!
            if raw_label and raw_label in self.identified_labels:
                self.identified_bps.add(bp_id)
                self.brain.callosum.mark_identified(iid)
                rec = self._compile_spec_to_bp(bp_id, inst, self.identified_labels[raw_label], raw_label, cached=True)
                handled.append(rec)
                continue

            if llm_calls >= max_per_call:
                self.brain.callosum.emit(msg.priority, msg.kind, msg.payload, self.brain.tick, ttl_ticks=msg.ttl_ticks)
                continue

            req_payload = {
                "blueprint_id": bp_id, "label": raw_label,
                "size_m": (inst.half_extents * 2.0).round(2).tolist(),
                "color": describe_rgb(inst.props[:3]),
            }
            raw_reply = self.llm(
                SYSTEM_PROMPT_IDENTIFY_RU,
                "Дай невидимые физические свойства класса:\n" + json.dumps(req_payload, ensure_ascii=False, separators=(",", ":")),
            )
            llm_calls += 1
            spec = extract_json_block(raw_reply)
            self.identified_bps.add(bp_id)
            self.brain.callosum.mark_identified(iid)
            if spec is None:
                continue

            if raw_label:
                self.identified_labels[raw_label] = spec
                try:
                    db = self.brain.loop.laws.db
                    db.execute("CREATE TABLE IF NOT EXISTS l2_knowledge (l2_key TEXT PRIMARY KEY, payload_json TEXT)")
                    db.execute("INSERT OR REPLACE INTO l2_knowledge VALUES (?, ?)",
                               ("cortex_label_cache", json.dumps(self.identified_labels, ensure_ascii=False)))
                    db.commit()
                except Exception:
                    _log.warning("Не удалось сохранить кэш меток Коры", exc_info=True)
                    pass
            rec = self._compile_spec_to_bp(bp_id, inst, spec, raw_label, cached=False)
            handled.append(rec)
            self.identify_log.append(rec)
        return handled

    def _build_memory_thread(self) -> dict:
        """Компактная нить памяти Коры: прошлые выводы + свежие вердикты SPRT + текущая цель."""
        return {
            "past_rules": self.discovered_rules[-4:],
            "sprt_verdicts": [
                {"law": v["law"], "verdict": v["verdict"], "reason": v["reason"]}
                for v in self.verification_log[-5:]
            ],
            "active_goal": self.brain.ctrl.active_goal,
            "oracle_trust": self.brain.ctrl.foresight.oracle_trust,
        }

    def reflect_episode(self, extra_instruction: str = "") -> dict:
        identified = self.handle_identify_requests(max_per_call=3)
        brief = self.bridge.build_scene_json_brief(self.brain)
        brief["memory"] = self._build_memory_thread()
        brief["callosum_alerts"] = [
            {"priority": m.priority, "kind": m.kind}
            for m in self.brain.callosum.poll_for_llm(current_tick=self.brain.tick)[:4]
        ]
        user_prompt = "3D-сводка сцены и память:\n" + json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
        if extra_instruction:
            user_prompt += "\nЗапрос: " + extra_instruction

        raw_reply = self.llm(SYSTEM_PROMPT_REFLECT_RU, user_prompt)
        parsed = extract_json_block(raw_reply)
        expected_keys = ("agent_relations", "rules_a_to_b", "hypotheses", "scene_rules", "goal_update", "pair_rules")
        if parsed is None or not any(k in parsed for k in expected_keys):
            return {
                "ok": False, "error": "INVALID_JSON_FROM_LLM",
                "identified": identified, "raw_reply": raw_reply[:350],
            }

        applied_groups = 0
        for g in (parsed.get("agent_relations") or []):
            if not isinstance(g, dict):
                continue
            try:
                aid = int(g.get("agent_id", -1))
                val = float(np.clip(float(g.get("valence", 0.0)), -1.0, 1.0))
            except (TypeError, ValueError):
                continue
            if aid in self.brain.core.instances:
                grp = str(g.get("group", "группа"))
                self.brain.ctrl.social.ingest_signal(tick=self.brain.tick, iid=aid, arousal_boost=0.25, valence_hint=val, tag=grp)
                self.group_assignments[aid] = {"group": grp, "valence": val}
                applied_groups += 1

        goal_upd = parsed.get("goal_update")
        if isinstance(goal_upd, dict) and goal_upd:
            if goal_upd.get("clear"):
                self.brain.clear_goal()
            else:
                self.brain.set_goal(
                    goal_pos=goal_upd.get("goal_pos"),
                    target_id=goal_upd.get("target_id"),
                    risk_budget=float(goal_upd.get("risk_budget", 0.0)),
                    label=str(goal_upd.get("label", "LLM_GOAL")),
                    note=str(goal_upd.get("note", "")),
                )

        pair_rules_added = 0
        for pr in (parsed.get("pair_rules") or []):
            if not isinstance(pr, dict):
                continue
            sa, sb = pr.get("source_a"), pr.get("target_b")
            if sa is not None and sb is not None:
                va, _ = self.bridge.lexicon._resolve_arg_to_vec_and_id(sa)
                vb, _ = self.bridge.lexicon._resolve_arg_to_vec_and_id(sb)
                if va is not None and vb is not None:
                    self.brain.ctrl.predictor.learn_from_book(va, vb, float(pr.get("outcome_val", 0.0)), tick=int(self.brain.tick))
                    pair_rules_added += 1

        queued_rules = 0
        raw_rules = parsed.get("rules_a_to_b") or parsed.get("hypotheses") or []
        for h in raw_rules:
            if not isinstance(h, dict):
                continue
            h_name = str(h.get("name", "")).strip()
            when_ev = str(h.get("when_event", "")).strip().upper()
            if not h_name or not when_ev:
                continue
            self.register_rule_a_to_b(
                name=h_name,
                when_event=when_ev,
                when_filter=h.get("when_filter") if isinstance(h.get("when_filter"), dict) else {},
                then_event=str(h.get("then_event", "") or ""),
                then_filter=h.get("then_filter") if isinstance(h.get("then_filter"), dict) else {},
                window_ticks=int(h.get("window_ticks", 20) or 20),
                expect=bool(h.get("expect", h.get("expected", True))),
                from_book=True,
            )
            queued_rules += 1

        new_rules = []
        for rule_txt in (parsed.get("scene_rules") or []):
            r_clean = str(rule_txt).strip()
            if r_clean and r_clean not in self.discovered_rules:
                self.discovered_rules.append(r_clean)
                new_rules.append(r_clean)

        if new_rules or applied_groups:
            self.brain.loop.laws.db.execute("CREATE TABLE IF NOT EXISTS l2_knowledge (l2_key TEXT PRIMARY KEY, payload_json TEXT)")
            self.brain.loop.laws.db.execute(
                "INSERT OR REPLACE INTO l2_knowledge VALUES (?, ?)",
                ("cortex_scene_rules", json.dumps({"rules": self.discovered_rules, "groups": self.group_assignments}, ensure_ascii=False)),
            )
            self.brain.loop.laws.db.commit()

        return {
            "ok": True,
            "identified_classes": identified,
            "applied_groups": applied_groups,
            "pair_rules_added": pair_rules_added,
            "queued_hypotheses": queued_rules,
            "new_rules": new_rules,
            "parsed": parsed,
        }

    def _apply_verdict(self, lname: str, lscope: tuple, matched: bool, reason: str,
                       sensor_weight: float = 0.90) -> dict:
        verdict = self.brain.loop.laws.update_law_evidence(lname, lscope, matched=matched, sensor_weight=sensor_weight)
        if verdict == "DEBUNKED":
            self.brain.ctrl.foresight.oracle_trust = round(self.brain.ctrl.foresight.oracle_trust * 0.70, 3)
        rec = {
            "tick": self.brain.tick, "law": lname, "scope": lscope,
            "verdict": verdict, "reason": reason,
            "oracle_trust": self.brain.ctrl.foresight.oracle_trust,
        }
        self.verification_log.append(rec)
        return rec

    def verify_hypotheses_tick(self, step_out: dict) -> List[dict]:
        """Универсальный экзаменатор SPRT для ЛЮБЫХ правил вида «событие A -> условие/событие B»."""
        updates: List[dict] = []
        laws = self.brain.loop.laws
        cur_tick = int(step_out.get("tick", self.brain.tick))
        events = collect_step_events(self.brain, step_out)

        # 1. Проверяем активные временные окна ожидания (when_event уже случилось -> ждём then_event)
        still_pending = []
        for w in self._pending_watches:
            key = (w["name"], w["scope"])
            if key not in laws.laws:
                continue
            spec = self.rule_specs.get(key)
            if spec is None:
                continue
            hit = any(
                ev["event"] == spec["then_event"] and match_event_filter(ev, spec["then_filter"])
                for ev in events
            )
            if hit:
                updates.append(self._apply_verdict(
                    spec["name"], spec["scope"],
                    matched=(True == spec["expect"]),
                    reason=f"{spec['when_event']}->{spec['then_event']}_HIT",
                    sensor_weight=0.88,
                ))
            elif cur_tick >= w["expires_tick"]:
                updates.append(self._apply_verdict(
                    spec["name"], spec["scope"],
                    matched=(False == spec["expect"]),
                    reason=f"{spec['when_event']}->{spec['then_event']}_TIMEOUT",
                    sensor_weight=0.82,
                ))
            else:
                still_pending.append(w)
        self._pending_watches = still_pending

        # 2. Обрабатываем новые события текущего тика для всех активных правил
        for ev in events:
            sig = (cur_tick, ev["event"], ev.get("iid"), ev.get("bp_id"), ev.get("from_agent"), ev.get("to_agent"), ev.get("zone_id"))
            if sig in self._seen_event_sigs:
                continue
            self._seen_event_sigs.add(sig)
            if len(self._seen_event_sigs) > 2000:
                self._seen_event_sigs.clear()

            for key, spec in list(self.rule_specs.items()):
                if key not in laws.laws:
                    continue
                if ev["event"] != spec["when_event"]:
                    continue
                if not match_event_filter(ev, spec["when_filter"]):
                    continue

                if spec["then_event"]:
                    # Временное правило: запускаем окно ожидания (не плодим дубли для одного правила)
                    if not any(w["name"] == spec["name"] and w["scope"] == spec["scope"] for w in self._pending_watches):
                        self._pending_watches.append({
                            "name": spec["name"], "scope": spec["scope"],
                            "born_tick": cur_tick, "expires_tick": cur_tick + spec["window_ticks"],
                        })
                else:
                    # Условное правило на полях самого события A
                    cond_ok = match_event_filter(ev, spec["then_filter"])
                    updates.append(self._apply_verdict(
                        spec["name"], spec["scope"],
                        matched=(cond_ok == spec["expect"]),
                        reason=f"{spec['when_event']}_COND_{'OK' if cond_ok else 'FAIL'}",
                        sensor_weight=0.88,
                    ))

        return updates
