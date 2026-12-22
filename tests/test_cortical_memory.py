import numpy as np
from hvwe import RightHemisphere


def _u64(v):
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def test_cortical_memory_persistence_generalization_and_innate_guard(tmp_path):
    db_file = str(tmp_path / "cortical_test.db")
    rng = np.random.default_rng(7)
    v_road = _u64(rng.normal(size=64))
    v_brick = _u64(rng.normal(size=64))
    v_stone = _u64(v_brick + 0.45 * _u64(rng.normal(size=64)))
    v_leaf = _u64(rng.normal(size=64))
    v_alc = _u64(rng.normal(size=64))
    v_flame = _u64(rng.normal(size=64))

    brain = RightHemisphere(memory_path=db_file, vector_dim=512, dt=0.1)
    brain.cortical_memory.record_experience("red clay brick", v_brick, "asphalt road", v_road, outcome=+1.0)
    brain.cortical_memory.record_experience("dry leaf", v_leaf, "asphalt road", v_road, outcome=-1.0)
    brain.cortical_memory.record_experience("alcohol", v_alc, "flame", v_flame, outcome=-1.0)
    brain.cortical_memory.add_policy("Keep volatile liquids 1.5m away from open flame.")
    sl = brain.sleep_consolidate()
    assert sl["cortical_replayed"] >= 3
    brain.close()

    # Холодный перезапуск с диска (0 LLM)
    brain2 = RightHemisphere(memory_path=db_file, vector_dim=512, dt=0.1)
    r_instinct = brain2.cortical_memory.evaluate(v_alc, v_flame, innate_signal=1.1, dist=0.4)
    r_stone = brain2.cortical_memory.evaluate(v_stone, v_road, dist=0.2)
    r_leaf = brain2.cortical_memory.evaluate(v_leaf, v_road, dist=0.2)
    policies = brain2.cortical_memory.get_policies()
    brain2.close()

    assert r_instinct["action"] == "FAST_VETO"
    assert r_stone["action"] == "PROACTIVE_REACTION"
    assert r_leaf["action"] == "INHIBITED"
    assert any("1.5m" in p for p in policies)


def test_three_channel_router_bp_dedup_and_hybrid_64(tmp_path):
    db_file = str(tmp_path / "cortical_router.db")
    rng = np.random.default_rng(11)
    brain = RightHemisphere(memory_path=db_file, vector_dim=512, dt=0.1)
    cm = brain.cortical_memory

    # 1. Сюрприз сбрасывает INHIBITED (нет «вечного бана»)
    v_a = _u64(rng.normal(size=64))
    v_b = _u64(rng.normal(size=64))
    cm.record_experience("leaf", v_a, "road", v_b, outcome=-1.0)
    assert cm.evaluate(v_a, v_b, dist=0.2)["action"] == "INHIBITED"
    assert cm.evaluate(v_a, v_b, dist=0.2, surprise=4.0)["action"] == "SURPRISE_OVERRIDE"

    # 2. Косинусная склейка безымянных bp_* в очереди сна
    v_u1 = _u64(rng.normal(size=64))
    v_u2 = _u64(v_u1 + 0.05 * _u64(rng.normal(size=64)))
    v_bg = _u64(rng.normal(size=64))
    for k in range(3):
        items = [
            {"label": f"bp_{40+k}", "v64": v_u1 if k == 0 else v_u2, "coords": np.array([0.0, 0.0, 1.0], np.float32)},
            {"label": "bp_99", "v64": v_bg, "coords": np.array([0.3, 0.0, 1.0], np.float32)},
        ]
        routes = cm.route_focus(items)
    assert len(cm._novel_queue) == 1
    assert cm._novel_queue[0]["streak"] == 3
    assert len(routes["novelty_sleep"]) == 1

    # 3. Гибридный 64D-вектор: физический опыт перевешивает стартовый ярлык
    e_ball = rng.normal(size=512).astype(np.float32)
    v_init = cm.build_hybrid_64("heavy_ball", e_ball)
    for _ in range(5):
        cm.update_behavioral_vec("heavy_ball", mass=80.0, speed=0.0, is_agent=False, static_ticks=20)
    v_after = cm.build_hybrid_64("heavy_ball", e_ball)
    assert float(np.dot(v_init, v_after)) < 0.5
    brain.close()


def test_sleep_batch_strategist_updates_cortical_weights(tmp_path):
    db_file = str(tmp_path / "cortical_sleep_batch.db")
    rng = np.random.default_rng(23)
    brain = RightHemisphere(memory_path=db_file, vector_dim=512, dt=0.1)
    cm = brain.cortical_memory

    v_a = _u64(rng.normal(size=64))
    v_b = _u64(rng.normal(size=64))
    for _ in range(3):
        cm.route_focus([
            {"label": "wet_cable", "v64": v_a, "coords": np.array([0.0, 0.0, 1.0], np.float32)},
            {"label": "puddle", "v64": v_b, "coords": np.array([0.2, 0.0, 1.0], np.float32)},
        ])
    assert len(cm.get_sleep_batch()) == 1

    class DummyStrategist:
        def review_sleep_batch(self, cards):
            return [{"idx": 0, "outcome": +1.0, "policy": "Avoid wet cables near puddles."}]

    sl = brain.sleep_consolidate(strategist=DummyStrategist())
    assert sl["cortical_batch_reviewed"] == 1
    assert cm.evaluate(v_a, v_b, dist=0.2)["action"] == "PROACTIVE_REACTION"
    assert any("wet cables" in p for p in cm.get_policies())
    brain.close()
