"""
tensor_callosum.py — Сверхбыстрый 4-канальный тензорный мост (с замороженным KV-Cache префикса)
+ Двухуровневый эскалационный роутер TieredCortexRouter (Бортовая LLM -> Удалённая умная LLM).
"""
from __future__ import annotations
import time
from typing import Dict, List, Optional
import numpy as np
import torch
from transformers.cache_utils import DynamicCache


class FastNativeCallosumLLM:
    PROPS_SHORT = [
        ("flammable", "flammable (fuel, alcohol, solvent, or combustible gas):"),
        ("volatile",  "volatile (evaporates flammable or reactive fumes):"),
        ("liquid",    "liquid (is a liquid or contains liquid fluid):"),
        ("thermal",   "fire_or_over_100C (active open flame, burning fire, spark, or surface hotter than 100C):"),
        ("electric",  "electric (powered by mains electricity, battery, or live voltage):"),
        ("conductor", "conductor (electrically conductive metal or water):"),
        ("fragile",   "shatters_like_glass (made of brittle glass or ceramic that shatters if dropped):"),
        ("elastic",   "elastic (bouncy rubber or inflated ball that rebounds):"),
    ]

    PREFIX_TEXT = (
        "Physics DB. Classify physical hazard/material properties strictly as True or False.\n"
        "'wooden chair' -> flammable: False, fire_or_over_100C: False, electric: False, conductor: False, liquid: False, elastic: False.\n"
        "'gasoline can' -> flammable: True, volatile: True, liquid: True, fire_or_over_100C: False, electric: False.\n"
        "'lit candle' -> fire_or_over_100C: True, flammable: False, electric: False, liquid: False.\n"
        "'steel pipe' -> conductor: True, electric: False, fire_or_over_100C: False, shatters_like_glass: False, elastic: False.\n"
        "'power outlet' -> electric: True, conductor: True, fire_or_over_100C: False, liquid: False.\n"
        "'bird' -> flammable: False, fire_or_over_100C: False, electric: False, liquid: False, shatters_like_glass: False, elastic: False.\n"
        "'person' -> flammable: False, fire_or_over_100C: False, electric: False, conductor: False, liquid: False, elastic: False.\n"
    )

    def __init__(self, qwen_backend, target_dim: int = 512):
        self.bk = qwen_backend
        self.tok = qwen_backend.tokenizer
        self.model = qwen_backend.model
        self.device = self.model.device
        import inspect as _insp
        _f_params = _insp.signature(self.model.forward).parameters
        self._kv_kwarg = 'cache' if 'cache' in _f_params else 'past_key_values'
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        self.true_ids  = sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in (" True", "True", " true")})
        self.false_ids = sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in (" False", "False", " false")})

        h_dim = int(self.model.config.hidden_size)
        rng = np.random.default_rng(42)
        self.proj_512 = (rng.standard_normal((h_dim, int(target_dim))) / np.sqrt(h_dim)).astype(np.float32)

        # Канал 4: ОДИН РАЗ прогоняем системный PREFIX_TEXT и замораживаем его past_key_values в GPU!
        self._prefix_ids = self.tok.encode(self.PREFIX_TEXT, add_special_tokens=False)
        self._prefix_len = len(self._prefix_ids)
        with torch.inference_mode():
            p_in = torch.tensor([self._prefix_ids], device=self.device)
            p_out = self.model(input_ids=p_in, use_cache=True)
            # Сохраняем эталонные тензоры K, V для мгновенного батч-клонирования без пересчёта шапки
            if hasattr(p_out.past_key_values, "key_cache"):
                self._kv_keys = [k.detach() for k in p_out.past_key_values.key_cache]
                self._kv_vals = [v.detach() for v in p_out.past_key_values.value_cache]
            else:
                self._kv_keys = [kv[0].detach() for kv in p_out.past_key_values]
                self._kv_vals = [kv[1].detach() for kv in p_out.past_key_values]

        self._mean_hidden = np.zeros(h_dim, dtype=np.float32)
        self._logit_bias = np.zeros(len(self.PROPS_SHORT), dtype=np.float32)
        self.prop_cache: Dict[str, Dict[str, float]] = {}
        self.uncertainty_cache: Dict[str, float] = {}
        self.latent_cache_512: Dict[str, np.ndarray] = {}
        self.calls = 0
        self.last_forward_ms = 0.0
        self._calibrate_center()

    def _make_batched_kv(self, batch_size: int) -> DynamicCache:
        cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(zip(self._kv_keys, self._kv_vals)):
            cache.update(k.expand(batch_size, -1, -1, -1).contiguous(),
                         v.expand(batch_size, -1, -1, -1).contiguous(), layer_idx)
        return cache

    def _calibrate_center(self):
        vecs = []
        for a in ("wooden chair", "stone", "water", "fire", "person", "metal box"):
            _, h_raw = self._forward_tail(a)
            vecs.append(h_raw)
        self._mean_hidden = np.mean(np.stack(vecs, axis=0), axis=0)
        # Калибруем положительный сдвиг логитов промпта на нейтральной пустоте (без упоминания конкретных классов)
        p_null, _ = self._forward_tail('plain inert pebble')
        logit_null = np.log(np.clip(p_null, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - p_null, 1e-4, 1.0 - 1e-4))
        self._logit_bias = np.maximum(0.0, logit_null).astype(np.float32)

    def _forward_tail(self, key: str):
        # Короткие хвосты (всего ~10-12 токенов вместо 120!), опирающиеся на замороженный KV-кэш шапки
        tails = [f"'{key}' -> {stmt}" for _, stmt in self.PROPS_SHORT]
        enc = self.tok(tails, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        bsz, tail_len = enc["input_ids"].shape
        kv = self._make_batched_kv(bsz)
        full_mask = torch.cat([
            torch.ones((bsz, self._prefix_len), dtype=enc["attention_mask"].dtype, device=self.device),
            enc["attention_mask"],
        ], dim=1)
        with torch.inference_mode():
            out = self.model(
                input_ids=enc["input_ids"],
                attention_mask=full_mask,
                **{self._kv_kwarg: kv},
                output_hidden_states=True,
                use_cache=True,
            )
            last_logits = out.logits[:, -1, :].float()
            p_true  = torch.logsumexp(last_logits[:, self.true_ids], dim=-1)
            p_false = torch.logsumexp(last_logits[:, self.false_ids], dim=-1)
            raw_diff = (p_true - p_false).cpu().numpy()
            probs = 1.0 / (1.0 + np.exp(-np.clip(raw_diff - self._logit_bias, -20.0, 20.0)))
            # Из ЭТОГО ЖЕ единственного прохода берём скрытый вектор токенов объекта (слой -4, с учётом left-padding)
            obj_tok_n = max(1, min(tail_len - 3, len(self.tok.encode(f"'{key}'", add_special_tokens=False))))
            h_layer = out.hidden_states[-4].float()
            mask_lens = enc["attention_mask"].sum(dim=1).tolist()
            spans = []
            for i, mlen in enumerate(mask_lens):
                start = tail_len - int(mlen)
                end = min(tail_len, start + obj_tok_n)
                spans.append(h_layer[i, start:end, :].mean(dim=0))
            h_span = torch.stack(spans, dim=0).mean(dim=0).cpu().numpy()
        return probs, h_span

    def probe_object_fast(self, obj_name: str) -> Dict[str, float]:
        key = obj_name.strip().lower()
        if key in self.prop_cache:
            self.last_forward_ms = 0.01
            return self.prop_cache[key]

        t0 = time.perf_counter()
        probs, h_raw = self._forward_tail(key)
        h_centered = h_raw - self._mean_hidden
        h_centered /= (np.linalg.norm(h_centered) + 1e-6)
        ess_512 = (h_centered @ self.proj_512).astype(np.float32)
        ess_512 /= (np.linalg.norm(ess_512) + 1e-6)
        self.latent_cache_512[key] = ess_512

        # Считаем собственную неуверенность бортовой LLM (максимальная близость вероятности к зоне сомнения 0.5)
        gray = float(np.max(4.0 * probs * (1.0 - probs)))
        confident_hit = bool(np.max(probs) > 0.85 or np.max(probs) < 0.12)
        ent = round(gray * (0.35 if confident_hit else 1.0), 3)
        self.uncertainty_cache[key] = round(ent, 3)

        res = {name: round(float(p), 3) for (name, _), p in zip(self.PROPS_SHORT, probs)}
        self.prop_cache[key] = res
        self.last_forward_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def ask(self, intent: dict) -> List[dict]:
        self.calls += 1
        if intent.get("type") != "INSPECT":
            return []
        obj = str(intent.get("obj", "?")).strip().lower()
        props = self.probe_object_fast(obj)
        return [
            {"type": "HYPOTHESIS", "topic": "edge_props", "obj": obj, "prop": k, "value": val, "source": "edge_llm"}
            for k, val in props.items() if val >= 0.30
        ]


class TieredCortexRouter:
    """
    Двухуровневый диспетчер Коры (Бортовая быстрая LLM -> Удалённая умная облачная LLM):
      - Сначала опрашивает бортовую edge_llm по прямому тензорному каналу.
      - Эскалирует запрос в cloud_llm ТОЛЬКО если:
          1) это сложный SURPRISE_REPORT / стратегическое планирование, ИЛИ
          2) бортовая модель сама не уверена в предмете (uncertainty > escalate_uncertainty), ИЛИ
          3) карточка помечена флагом escalate=True (например, после провала локальной гипотезы в SPRT).
      - Ответ облачной модели дистиллируется в prop_cache борта, чтобы второй раз в облако за тем же классом НЕ ходить!
    """
    def __init__(self, edge_llm: FastNativeCallosumLLM, cloud_llm=None, escalate_uncertainty: float = 0.42):
        self.edge = edge_llm
        self.cloud = cloud_llm
        self.escalate_uncertainty = float(escalate_uncertainty)
        self.stats = {"edge_calls": 0, "cloud_escalations": 0, "cloud_distilled": 0}

    def ask(self, intent: dict) -> List[dict]:
        itype = intent.get("type")
        obj = str(intent.get("obj", "?")).strip().lower()
        card = intent.get("card") or {}

        # Сюрпризы физики мира, не решённые локальным сторожем, или принудительная эскалация -> сразу к умной облачной LLM
        force_cloud = (itype == "SURPRISE_REPORT") or bool(card.get("escalate_to_cloud"))

        edge_out = []
        if not force_cloud and itype == "INSPECT":
            self.stats["edge_calls"] += 1
            edge_out = self.edge.ask(intent)
            unc = self.edge.uncertainty_cache.get(obj, 0.0)
            if unc <= self.escalate_uncertainty:
                return edge_out  # Бортовая LLM уверена -> облако НЕ дёргаем!

        # Эскалация к удалённой умной LLM (если она подключена по сети)
        if self.cloud is not None:
            self.stats["cloud_escalations"] += 1
            cloud_out = self.cloud.ask(intent) or []
            if cloud_out and obj != "?":
                # Дистилляция ответа облака в быстрый кэш борта (чтобы навсегда запомнить локально!)
                distilled = dict(self.edge.prop_cache.get(obj, {}))
                for m in cloud_out:
                    if m.get("type") == "HYPOTHESIS" and "prop" in m and "value" in m:
                        m["topic"] = "cloud_props"
                        distilled[str(m["prop"])] = float(m["value"])
                if distilled:
                    self.edge.prop_cache[obj] = distilled
                    self.edge.uncertainty_cache[obj] = 0.05
                    self.stats["cloud_distilled"] += 1
                return cloud_out
        return edge_out
