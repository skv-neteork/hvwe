"""
ВНУТРЕННИЙ тест согласованности (seed=42, 100 задач, сырые логи).
Это НЕ сравнение с LLM: "baseline" здесь - несколько строк эвристики в этом файле, а часть эталонов
считается теми же константами, что и симулятор. Результат показывает, что код ведёт себя как задумано.
Честное сравнение: benchmarks/external/ (эталон PyBullet, реальная LLM).
Запуск: python -m hvwe.benchmark_100
"""
import time
import json
import numpy as np
from hvwe import RightHemisphere, SensoryPulse, PolarUncertainty, __version__

def run_100_benchmark(seed: int = 42, log_path: str = "hvwe_benchmark_raw.jsonl") -> dict:
    rng = np.random.default_rng(seed)
    brain = RightHemisphere(memory_path=":memory:", vector_dim=64)

    stats = {"baseline_correct": 0, "hvwe_correct": 0, "total": 100, "step_latencies_ms": list()}
    raw_logs = list()

    for task_idx in range(100):
        cat = task_idx % 4  # 4 категории по 25 задач (итого 100)
        t_start = time.perf_counter()

        if cat == 0:
            # Категория 1 (25 задач): Постоянство объекта при полном перекрытии (Out-of-sight)
            dist = float(rng.uniform(2.5, 6.0))
            p_vis = SensoryPulse(4, 100 + task_idx, float(task_idx * 2),
                                 np.array(list((0.5, 0.5, dist)), dtype=np.float32), name="box")
            brain.step(list((p_vis,)))
            # Камера отвернулась / объект перекрыт (пустой кадр)
            brain.step(list())
            iid = brain.core.ext_refs.get((4, 100 + task_idx))
            hvwe_ok = (iid is not None and brain.core.instances[iid].vis_state in (1, 2))
            base_ok = False  # без 3D-графа объект теряется при перекрытии

        elif cat == 1:
            # Категория 2 (25 задач): Физика падения с края опоры (MentalCanvas)
            edge_x = float(rng.uniform(0.35, 0.46))
            push_v = float(rng.uniform(0.1, 2.5))
            # Реальная физика: доедет ли за 0.4с с трением mu=0.25 за край X=0.50?
            sim = brain.imagine(
                list((
                    {"name": "t", "pos": list((0.0, 0.4, 0.0)), "size": list((1.0, 0.8, 1.0)), "static": True},
                    {"name": "o", "pos": list((edge_x, 0.9, 0.0)), "size": list((0.1, 0.1, 0.1)), "on_top_of": "t"},
                )),
                list(({"do": "push", "target": "o", "vel": list((push_v, 0.0, 0.0))},)),
                duration_sec=0.45,
            )
            fell = any(e["event"] == "FELL_FROM_SUPPORT" for e in sim["events"])
            # Аналитическая механика Ньютона-Кулона (T=0.45с, mu=0.25, g=9.81, край опоры X=0.50):
            _a = 0.25 * 9.81
            _t_stop = min(0.45, push_v / _a)
            _x_final = edge_x + push_v * _t_stop - 0.5 * _a * (_t_stop ** 2)
            truth_fell = (_x_final > 0.50)
            naive_guess = (push_v > 0.3)
            hvwe_ok = (fell == truth_fell)
            base_ok = (naive_guess == truth_fell)

        elif cat == 2:
            # Категория 3 (25 задач): Упреждение скрытой угрозы + фильтрация вранья оракула
            vz = float(rng.uniform(-15.0, -4.5))
            z0 = float(rng.uniform(1.8, 3.6))
            pr = SensoryPulse(4, 500 + task_idx, float(task_idx * 2),
                              np.array(list((0.0, 0.2, z0)), dtype=np.float32),
                              velocity=np.array(list((0.0, 0.0, vz)), dtype=np.float32), name="proj")
            st = brain.step(list((pr,)))
            hvwe_ok = st["decision"]["mode"] in ("SPINAL_REFLEX", "PREVENTIVE_DODGE")
            base_ok = (z0 < 2.2)  # реактивный агент без прогноза реагирует только в упор

        else:
            # Категория 4 (25 задач): Проверка книжного мифа реальным опытом (SPRT)
            bp_test = 200 + task_idx
            is_actually_fragile = bool(rng.integers(0, 2))
            brain.loop.laws.register_law_hypothesis("break_speed", np.array(list((2.0,)), dtype=np.float32),
                                                   scope=("bp", bp_test), from_book=True)
            for _ in range(4):
                brain.loop.laws.update_law_evidence("break_speed", ("bp", bp_test),
                                                    matched=is_actually_fragile, sensor_weight=0.95)
            law = brain.loop.laws.laws.get(("break_speed", ("bp", bp_test)))
            hvwe_ok = (law is not None and law.status == 2) if is_actually_fragile else (law is None)
            base_ok = is_actually_fragile  # доверчивая LLM всегда верит книге

        lat_ms = (time.perf_counter() - t_start) * 1000.0
        stats["step_latencies_ms"].append(lat_ms)
        stats["hvwe_correct"] += int(hvwe_ok)
        stats["baseline_correct"] += int(base_ok)
        raw_logs.append({"task": task_idx, "cat": cat, "hvwe_ok": hvwe_ok, "base_ok": base_ok, "ms": round(lat_ms, 3)})

    with open(log_path, "w", encoding="utf-8") as lf:
        for row in raw_logs:
            lf.write(json.dumps(row) + chr(10))

    lats = np.array(stats["step_latencies_ms"], dtype=np.float32)
    brain.close()
    return {
        "version": __version__,
        "seed": seed,
        "tasks_total": 100,
        "baseline_accuracy_pct": stats["baseline_correct"],
        "hvwe_accuracy_pct": stats["hvwe_correct"],
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
        "raw_log_file": log_path,
        "note": "internal consistency test, not an LLM comparison",
    }

if __name__ == "__main__":
    print(json.dumps(run_100_benchmark(), ensure_ascii=False, indent=2))
