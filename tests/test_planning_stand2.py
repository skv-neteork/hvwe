import pytest
pytest.importorskip("pybullet")

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "learning_stand"))
import planning_stand2 as P
from hvwe.oneshot import ProvisionalWorld


def test_bank_task_geometry():
    rng = np.random.default_rng(0)
    for _ in range(30):
        t = P.make_task(rng, {"oil": "L"}, "bank")
        assert abs(t["tx"]) <= 0.85 and abs(t["ws"]) == 1
        my = 2 * t["ws"] * P.YB - t["ty"]
        assert abs(math.atan2(my - t["y0"], t["tx"] - t["x0"]) - t["ang"]) < 1e-9     # план целится в зеркальную цель


def test_angle_fix_reduces_lateral_miss():
    rng = np.random.default_rng(1)
    w = ProvisionalWorld(mu0=0.3, mu_std0=0.0, e0=0.6, e_std0=0.0)
    t = dict(kind="direct", x0=0.0, y0=0.0, tx=0.6, ty=0.0, d=0.6, ang=0.0, ws=0)
    stats = dict(rollouts=0, sessions=0)
    plan = dict(angle=0.0, speed=1.2)
    pred = P.evaluate(plan, t, w, 1, rng, stats)["traj"][-1, :2]
    obs = np.array([[pred[0], pred[1] + 0.1]])
    d = P.angle_fix(plan, 1.2, t, w, obs, rng, stats)
    assert d < 0                                  # цель ниже наблюдённого конца -> повернуть вниз


def test_reimagination_counted():
    seed = 3
    rng = np.random.default_rng(10_000 + seed)
    wt = P.make_world(rng)
    real, learned, _ = P.learned_world(seed, P.hidden_of(wt))
    cfg = P.ARMS["B_osu"]
    w = ProvisionalWorld()
    st = dict(rollouts=0, sessions=0)
    out = P.run_task(real, np.random.default_rng(5), P.make_task(np.random.default_rng(7), wt, "bank"), "B_osu", cfg, w, st)
    real.close()
    assert st["sessions"] >= 1 and st["rollouts"] > 0
    assert out["re_imag"] >= out["attempts"] - 1 if not out["success"] else out["re_imag"] == out["attempts"] - 1
