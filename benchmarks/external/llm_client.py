"""OpenAI-совместимый клиент на stdlib. Настройка через окружение:
HVWE_BENCH_BASE_URL (напр. https://api.openai.com/v1 или http://localhost:8000/v1 для vLLM),
HVWE_BENCH_MODEL, HVWE_BENCH_API_KEY. Без ключа/URL работает режим stub (результаты помечаются stub=true)."""
from __future__ import annotations

import json
import os
import random
import urllib.request

SYSTEM = ("Ты решаешь задачи по физике. Думай кратко. В последней строке ответа напиши строго 'ANSWER: <число>' "
          "(в единицах из вопроса, без единиц измерения) либо 'ANSWER: да' / 'ANSWER: нет'.")


class LLM:
    def __init__(self):
        self.base_url = os.environ.get("HVWE_BENCH_BASE_URL", "").rstrip("/")
        self.model = os.environ.get("HVWE_BENCH_MODEL", "")
        self.key = os.environ.get("HVWE_BENCH_API_KEY", "")
        self.stub = not (self.base_url and self.model)
        self._rng = random.Random(0)

    def ask(self, prompt: str, answer_type: str) -> str:
        if self.stub:
            # Заглушка: случайный ответ, ТОЛЬКО для проверки конвейера. Не является базовой линией.
            return "ANSWER: " + (self._rng.choice(["да", "нет"]) if answer_type == "bool" else str(round(self._rng.uniform(0, 100), 1)))
        body = json.dumps({"model": self.model, "temperature": 0.0, "max_tokens": 1024,
                           "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key or 'none'}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
