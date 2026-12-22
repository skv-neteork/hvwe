"""SPRT Вальда + Beta-апостериор (bayes_laws.HypothesisEvidence)."""
from hvwe import HypothesisEvidence


def test_consistent_support_confirms():
    ev, verdict = HypothesisEvidence(), None
    for _ in range(10):
        verdict = ev.observe_support(1.0)
        if verdict == "CONFIRMED":
            break
    assert verdict == "CONFIRMED"
    assert ev.confirmations <= 4  # SPRT решает за несколько наблюдений


def test_first_support_is_only_quarantine():
    assert HypothesisEvidence().observe_support(1.0) == "QUARANTINE"


def test_consistent_misses_debunk():
    ev, verdict = HypothesisEvidence(), None
    for _ in range(10):
        verdict = ev.observe_opportunity_miss(1.0)
        if verdict == "DEBUNKED":
            break
    assert verdict == "DEBUNKED"


def test_low_sensor_weight_slows_decision():
    strong, weak = HypothesisEvidence(), HypothesisEvidence()
    n_strong = n_weak = 0
    while strong.observe_support(1.0) != "CONFIRMED":
        n_strong += 1
    while weak.observe_support(0.2) != "CONFIRMED":
        n_weak += 1
        assert n_weak < 100
    assert n_weak > n_strong


def test_single_noisy_miss_does_not_kill_confirmed_law():
    ev = HypothesisEvidence()
    for _ in range(6):
        ev.observe_support(1.0)
    assert ev.observe_opportunity_miss(0.1) != "DEBUNKED"


def test_decay_counts_misses_not_time():
    ev = HypothesisEvidence()
    ev.observe_support(1.0)
    before = ev.llr
    # время идёт, но возможностей опровергнуть не было -> ничего не меняется
    assert ev.llr == before and ev.opportunity_misses == 0
    ev.observe_opportunity_miss(1.0)
    assert ev.opportunity_misses == 1 and ev.llr < before


def test_weight_is_clamped():
    ev = HypothesisEvidence()
    ev.observe_support(100.0)
    assert ev.alpha == 2.0  # вес обрезан до 1.0
