"""
test_hvwe_clean.py — Автоматические тесты и бенчмарк для HVWE clean_v2:
  1. Familiarity / novelty: падает при повторении пары (0/1/3/6), остаётся высокой для новой.
  2. Отсутствие кросс-тока между разными парами и отсутствие пустых поведенческих слотов.
  3. sleep_homeostasis сохраняет > 16 пар (проверка на 40 парах) + батч-коммиты без per-call commit().
  4. route_focus находит реально ближайших по 3D-координатам соседей (независимо от порядка в массиве).
  5. Единый слой NeuralField + CorticalPairMemory.
  6. Скорость RightHemisphere.step() и predict_horizon на N = 50, 100, 300, 1000 объектах.
"""
from __future__ import annotations
import os
import sys
import tempfile
import time
import numpy as np

# Автоподключение src если запускается напрямую
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from hvwe.sdk import RightHemisphere
from hvwe.contracts import SensoryPulse
from hvwe.cortical_memory import CorticalPairMemory


def _u64(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def test_novelty_drops_on_repeats_and_stays_high_for_unseen():
    rng = np.random.default_rng(101)
    cm = CorticalPairMemory(db_path=":memory:", dim=64, in_dim=512)
    v_cup = _u64(rng.normal(size=64))
    v_table = _u64(rng.normal(size=64))
    v_lamp = _u64(rng.normal(size=64))
    v_chair = _u64(rng.normal(size=64))

    novs = {0: cm.evaluate(v_cup, v_table)["novelty"]}
    for rep in range(1, 7):
        cm.record_experience("cup", v_cup, "table", v_table, outcome=0.0)
        if rep in (1, 3, 6):
            novs[rep] = cm.evaluate(v_cup, v_table)["novelty"]

    nov_unseen = cm.evaluate(v_lamp, v_chair)["novelty"]
    ev_after6 = cm.evaluate(v_cup, v_table)
    cm.close()

    assert novs[0] == 1.0, f"Expected initial novelty 1.0, got {novs[0]}"
    assert novs[1] < novs[0], f"Expected novelty drop after 1 rep: {novs}"
    assert novs[3] < novs[1], f"Expected novelty drop after 3 reps: {novs}"
    assert novs[6] < 0.20, f"Expected novelty < 0.20 after 6 reps, got {novs[6]}"
    assert ev_after6["action"] == "ROUTINE", f"Expected ROUTINE for familiar neutral pair, got {ev_after6}"
    assert nov_unseen > 0.85, f"Expected unseen pair novelty > 0.85, got {nov_unseen}"
    return {"novelty_curve": novs, "unseen_novelty": nov_unseen, "action_after_6": ev_after6["action"]}


def test_no_empty_behavioral_slots_and_low_crosstalk():
    rng = np.random.default_rng(202)
    cm = CorticalPairMemory(db_path=":memory:", dim=64, in_dim=512)

    # Проверяем плотность 64D гибридного вектора: 0 всегда-нулевых слотов
    e_a = rng.normal(size=512).astype(np.float32)
    e_b = rng.normal(size=512).astype(np.float32)
    for _ in range(5):
        cm.update_behavioral_vec("heavy_box", mass=40.0, speed=0.1, is_agent=False, static_ticks=15)
        cm.update_behavioral_vec("fast_dog", mass=12.0, speed=4.0, is_agent=True, static_ticks=0)
    va = cm.build_hybrid_64("heavy_box", e_a)
    vb = cm.build_hybrid_64("fast_dog", e_b)
    nonzero_a = int(np.sum(np.abs(va) > 1e-6))
    nonzero_b = int(np.sum(np.abs(vb) > 1e-6))
    assert nonzero_a == 64 and nonzero_b == 64, f"Expected all 64 slots active, got {nonzero_a}, {nonzero_b}"

    # Проверяем отсутствие кросс-тока между разными парами
    v1, v2 = _u64(rng.normal(size=64)), _u64(rng.normal(size=64))
    v3, v4 = _u64(rng.normal(size=64)), _u64(rng.normal(size=64))
    for _ in range(3):
        cm.record_experience("brick", v1, "road", v2, outcome=+1.0)
        cm.record_experience("leaf", v3, "water", v4, outcome=-1.0)
    ev12 = cm.evaluate(v1, v2, dist=0.2)
    ev34 = cm.evaluate(v3, v4, dist=0.2)
    ev14 = cm.evaluate(v1, v4, dist=0.2)
    cm.close()

    assert ev12["action"] == "PROACTIVE_REACTION", f"Pair 1-2 failed: {ev12}"
    assert ev34["action"] == "INHIBITED", f"Pair 3-4 failed: {ev34}"
    assert abs(ev14["cortical"]) < 0.25, f"Cross-talk too high on unrelated pair 1-4: {ev14}"
    return {"nonzero_slots": (nonzero_a, nonzero_b), "ev12": ev12["cortical"], "ev34": ev34["cortical"], "crosstalk_14": ev14["cortical"]}


def test_sleep_homeostasis_keeps_more_than_16_pairs_and_batch_commits():
    rng = np.random.default_rng(303)
    with tempfile.TemporaryDirectory() as td:
        db_file = os.path.join(td, "sleep40.db")
        cm = CorticalPairMemory(db_path=db_file, dim=64, in_dim=512)
        pairs = []
        n_pairs = 40
        for k in range(n_pairs):
            va = _u64(rng.normal(size=64))
            vb = _u64(rng.normal(size=64))
            out_val = +1.0 if (k % 2 == 0) else -1.0
            for _ in range(3):
                cm.record_experience(f"objA_{k}", va, f"objB_{k}", vb, outcome=out_val)
            pairs.append((va, vb, out_val))

        # До flush() флаг _dirty должен быть True (доказательство отсутствия per-call commit())
        assert cm._dirty is True, "Expected dirty flag before flush/sleep"
        replayed = cm.sleep_homeostasis()
        assert cm._dirty is False, "Expected clean flag after sleep_homeostasis flush"
        assert replayed == n_pairs, f"Expected all {n_pairs} pairs replayed (not truncated to 16!), got {replayed}"
        cm.close()

        # Холодный перезапуск с диска
        cm2 = CorticalPairMemory(db_path=db_file, dim=64, in_dim=512)
        sign_ok = 0
        fam_ok = 0
        for va, vb, out_val in pairs:
            ev = cm2.evaluate(va, vb, dist=0.2)
            if (out_val > 0 and ev["cortical"] > 0.1) or (out_val < 0 and ev["cortical"] < -0.1):
                sign_ok += 1
            if ev["novelty"] < 0.55:
                fam_ok += 1
        cm2.close()

    assert sign_ok >= int(0.85 * n_pairs), f"Too many pairs lost sign after sleep: {sign_ok}/{n_pairs}"
    assert fam_ok >= int(0.85 * n_pairs), f"Too many pairs lost familiarity after sleep: {fam_ok}/{n_pairs}"
    return {"replayed": replayed, "sign_ok": f"{sign_ok}/{n_pairs}", "fam_ok": f"{fam_ok}/{n_pairs}"}


def test_route_focus_uses_3d_coordinates_not_array_index():
    rng = np.random.default_rng(404)
    cm = CorticalPairMemory(db_path=":memory:", dim=64, in_dim=512)
    v_first = _u64(rng.normal(size=64))
    v_last = _u64(rng.normal(size=64))
    cm.record_experience("target_a", v_first, "target_b", v_last, outcome=+1.0)

    # Ставим пару target_a (индекс 0) и target_b (индекс 19) в 0.4м друг от друга,
    # а между ними 18 далеких объектов на 50..100м (старый код range(i+1, i+6) их бы ПРОПУСТИЛ!)
    items = [{"label": "target_a", "v64": v_first, "coords": np.array([0.0, 0.0, 0.0], np.float32)}]
    for k in range(18):
        items.append({
            "label": f"far_{k}",
            "v64": _u64(rng.normal(size=64)),
            "coords": np.array([50.0 + k * 5.0, 0.0, 50.0], np.float32),
        })
    items.append({"label": "target_b", "v64": v_last, "coords": np.array([0.4, 0.0, 0.0], np.float32)})

    routes = cm.route_focus(items)
    cm.close()
    found_pairs = [r.get("pair") for r in routes["threat_physics"] if "pair" in r]
    assert ("target_a", "target_b") in found_pairs or ("target_b", "target_a") in found_pairs, (
        f"route_focus missed 3D neighbor at index 0 and 19! Got: {found_pairs}"
    )
    return {"found_pairs": found_pairs}


def test_unified_neural_field_and_cortical_layer():
    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=0.1)
    assert brain.neural_field.cortical is brain.cortical_memory
    res = brain.neural_field.sleep_consolidate_unified()
    assert "pruned_field" in res and "cortical_replayed" in res
    brain.close()
    return res


def benchmark_step_speed(sizes=(50, 100, 300, 1000), steps=6):
    results = {}
    for N in sizes:
        rng = np.random.default_rng(42)
        brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=0.1, horizon_steps=5)
        vecs = rng.normal(size=(N, 512)).astype(np.float32)
        vecs /= (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
        coords = rng.uniform([-15.0, 0.2, -15.0], [15.0, 2.5, 15.0], size=(N, 3)).astype(np.float32)
        vels = rng.uniform([-1.5, -0.2, -1.5], [1.5, 0.2, 1.5], size=(N, 3)).astype(np.float32)
        vels[N // 2:] *= 0.01
        he = np.array([0.2, 0.2, 0.2], dtype=np.float32)

        step_ms, pred_ms = [], []
        for s in range(steps):
            c_now = coords + vels * (s * 0.1)
            pulses = [
                SensoryPulse(
                    source_type_id=1, external_ref=i + 1, timestamp=s * 0.1,
                    coords=c_now[i], velocity=vels[i], essence_vector=vecs[i],
                    confidence=0.95, half_extents=he, name=f"obj_{i % 25}",
                )
                for i in range(N)
            ]
            t0 = time.perf_counter()
            brain.step(pulses)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fc_ms = float((brain.last_forecast or {}).get("elapsed_ms", 0.0))
            if s >= 1:
                step_ms.append(dt_ms)
                pred_ms.append(fc_ms)
        brain.close()
        results[N] = {
            "step_ms": round(float(np.median(step_ms)), 2),
            "predict_horizon_ms": round(float(np.median(pred_ms)), 2),
        }
    return results


def run_all():
    tests = [
        ("novelty_drops_on_repeats", test_novelty_drops_on_repeats_and_stays_high_for_unseen),
        ("no_empty_slots_and_low_crosstalk", test_no_empty_behavioral_slots_and_low_crosstalk),
        ("sleep_homeostasis_gt16_and_batch", test_sleep_homeostasis_keeps_more_than_16_pairs_and_batch_commits),
        ("route_focus_3d_neighbors", test_route_focus_uses_3d_coordinates_not_array_index),
        ("unified_neural_field_cortical", test_unified_neural_field_and_cortical_layer),
    ]
    print("=== HVWE clean_v2 Unit Tests ===")
    for name, fn in tests:
        info = fn()
        print(f"  [PASS] {name}: {info}")

    print("\n=== HVWE clean_v2 Speed Benchmark ===")
    bench = benchmark_step_speed()
    print(f"  {'N':>5} | {'step() median (ms)':>18} | {'predict_horizon (ms)':>20}")
    print("  " + "-" * 50)
    for N, m in bench.items():
        print(f"  {N:>5} | {m['step_ms']:>18.2f} | {m['predict_horizon_ms']:>20.2f}")
    return bench


if __name__ == "__main__":
    run_all()
