import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "learning_stand"))
from model import rollout, GridBelief, cell, estimate_state  # noqa: E402


def test_rollout_slide_distance_and_edge_fall():
    mu = [0.3] * 10
    tr, fell = rollout(0.0, 0.0, 0.8, 0.0, mu, 0.2, 0.0)
    assert not fell and abs(tr[-1, 0] - 0.8 ** 2 / (2 * 0.3 * 9.81)) < 0.01
    _, f_uniform = rollout(0.98, 0, 0, 0, mu, 0.2, 0.0)
    _, f_offset = rollout(0.98, 0, 0, 0, mu, 0.2, 0.03)          # центр масс у края -> падает
    assert not f_uniform and f_offset


def test_grid_belief_learns_threshold_and_hint_removal():
    g = np.linspace(0, 0.08, 41)
    b = GridBelief(g, np.zeros_like(g))
    b.update_fell(0.02, True)       # упал при e=0.02 -> c > 0.02
    b.update_fell(0.04, False)      # не упал при e=0.04 -> c < 0.04
    assert 0.02 < b.median() < 0.04
    b.hints["h"] = b.gauss(0.07, 0.005)
    assert b.mean() > 0.04 or b.median() > b.median(hints=False)
    b.hints.pop("h")
    assert 0.02 < b.mean() < 0.04


def test_estimate_state_rest_and_cell():
    P, V = np.zeros((90, 3)), np.zeros((90, 3))
    assert estimate_state(P, V)[2:] == (0.0, 0.0) and cell(-1.0) == 0 and cell(0.99) == 9
