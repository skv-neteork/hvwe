"""Честный внешний бенчмарк: одна и та же LLM с подсказкой HVWE и без неё.

Руки (arms):
  llm_only       - вопрос без подсказки
  llm_plus_hvwe  - тот же вопрос + результат симуляции HVWE
  hvwe_direct    - ответ самого HVWE без LLM (точность движка против PyBullet)
Эталон - PyBullet. Никаких зашитых baseline-значений.

Запуск:  python benchmarks/external/run_benchmark.py --n 10 --out results.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hvwe_arm  # noqa: E402
import physics_gt  # noqa: E402
from llm_client import LLM  # noqa: E402
from scenarios import generate  # noqa: E402


def parse_answer(text: str, answer_type: str):
    m = re.findall(r"ANSWER:\s*(.+)", text or "", flags=re.IGNORECASE)
    if not m:
        return None
    raw = m[-1].strip().lower()
    if answer_type == "bool":
        if raw.startswith(("да", "yes", "true")):
            return True
        if raw.startswith(("нет", "no", "false")):
            return False
        return None
    num = re.search(r"-?\d+(?:[.,]\d+)?", raw)
    return float(num.group(0).replace(",", ".")) if num else None


def is_correct(s, pred) -> bool:
    if pred is None:
        return False
    if s.answer_type == "bool":
        return bool(pred) == bool(s.truth)
    return abs(float(pred) - float(s.truth)) <= max(s.abs_tol, s.rel_tol * abs(float(s.truth)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="сценариев каждого типа")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="*", default=None)
    ap.add_argument("--out", default="external_results.jsonl")
    ap.add_argument("--no-llm", action="store_true", help="только эталон и hvwe_direct")
    a = ap.parse_args()

    if not physics_gt.available():
        sys.exit("Нужен pybullet: pip install pybullet (на Linux может потребоваться g++; в Colab ставится из коробки)")
    llm = None if a.no_llm else LLM()
    if llm is not None and llm.stub:
        print("ВНИМАНИЕ: LLM не настроена (HVWE_BENCH_*), включён stub: ответы случайные, цифры НЕ являются результатом.", file=sys.stderr)

    scen = physics_gt.fill_truth(generate(a.n, a.seed, a.kinds))
    tally, n_by_kind = {}, {}
    with open(a.out, "w", encoding="utf-8") as fh:
        for s in scen:
            sim = hvwe_arm.simulate(s)
            row = {"id": s.id, "kind": s.kind, "truth": s.truth, "unit": s.unit, "params": s.params,
                   "stub": bool(llm and llm.stub), "arms": {}}
            direct = hvwe_arm.direct_answer(s, sim)
            row["arms"]["hvwe_direct"] = {"pred": direct, "correct": is_correct(s, direct)}
            if llm is not None:
                for arm, prompt in (("llm_only", s.prompt), ("llm_plus_hvwe", s.prompt + "\n\n" + hvwe_arm.hint_text(sim))):
                    try:
                        text = llm.ask(prompt, s.answer_type)
                        pred = parse_answer(text, s.answer_type)
                        row["arms"][arm] = {"pred": pred, "correct": is_correct(s, pred), "raw": text[-300:]}
                    except Exception as exc:  # сеть/API: фиксируем и идём дальше
                        row["arms"][arm] = {"pred": None, "correct": False, "error": f"{type(exc).__name__}: {exc}"}
            for arm, v in row["arms"].items():
                tally[(s.kind, arm)] = tally.get((s.kind, arm), 0) + int(v["correct"])
            n_by_kind[s.kind] = n_by_kind.get(s.kind, 0) + 1
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"{'kind':<10} {'arm':<15} correct/total")
    for (kind, arm), c in sorted(tally.items()):
        print(f"{kind:<10} {arm:<15} {c}/{n_by_kind[kind]}")
    print("JSONL:", a.out)


if __name__ == "__main__":
    main()
