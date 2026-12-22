"""
cloud_strategist.py — Клиент удалённого облачного Стратега на официальном SDK google-genai.
Поддерживает ключи Vertex AI Express ('AQ.') и Google AI Studio ('AIza').
"""
from __future__ import annotations
import json
from typing import List
from google import genai
from google.genai import types
from .cortex_knowledge import extract_json_block

class CloudStrategistAPI:
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite"):
        self.api_key = api_key.strip()
        self.model = model
        self.calls = 0
        is_vertex_express = False
        self.client = genai.Client(vertexai=is_vertex_express, api_key=self.api_key)

    def __call__(self, sys_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.1,
            ),
        )
        return resp.text or ""

    def ask(self, intent: dict) -> List[dict]:
        obj = str(intent.get("obj", "?")).strip().lower()
        sys_p = (
            "You are the Cloud Strategist for a physical robot. "
            "Classify physical hazard/material properties (0.0..1.0) for the given object: "
            "flammable, volatile, liquid, thermal, electric, conductor, fragile, elastic. "
            'Return strictly JSON: {"props":{"flammable":0.0}}'
        )
        raw = self(sys_p, f"Object: {obj} | Intent: {json.dumps(intent, ensure_ascii=False)}")
        parsed = extract_json_block(raw) or {}
        props = parsed.get("props") if isinstance(parsed.get("props"), dict) else {}
        return [
            {"type": "HYPOTHESIS", "topic": "cloud_props", "obj": obj, "prop": k, "value": float(v), "source": "cloud_llm"}
            for k, v in props.items() if isinstance(v, (int, float)) and float(v) >= 0.30
        ]

    def review_sleep_batch(self, cards: List[dict]) -> List[dict]:
        """Одним батч-запросом оценивает 3-5 карточек новизны: +1 (реагировать), -1 (тормозить), 0 (наблюдать)."""
        if not cards:
            return []
        payload = [
            {
                "idx": i,
                "pair": list(c["pair_key"]),
                "streak": int(c.get("streak", 1)),
                "max_surprise": round(float(c.get("max_surprise", 0.0)), 2),
                "hazard_flag": bool(c.get("hazard_flag", False)),
            }
            for i, c in enumerate(cards)
        ]
        sys_p = (
            "You are the Night Strategist for a physical robot. "
            "For each novel object pair, decide verdict: "
            "+1 (hazard/important, react proactively), -1 (benign background, inhibit), 0 (uncertain, keep observing). "
            'Return strictly JSON: {"verdicts":[{"idx":0,"outcome":-1,"policy":""}]}'
        )
        raw = self(sys_p, json.dumps({"cards": payload}, ensure_ascii=False))
        parsed = extract_json_block(raw) or {}
        out = []
        for item in parsed.get("verdicts", []):
            if isinstance(item, dict) and "idx" in item and "outcome" in item:
                out.append({
                    "idx": int(item["idx"]),
                    "outcome": float(max(-1.0, min(1.0, float(item["outcome"])))),
                    "policy": str(item.get("policy", "")).strip(),
                })
        return out
