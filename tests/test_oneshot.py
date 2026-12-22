import numpy as np
from hvwe.oneshot import ProvisionalWorld, com_from_tip


def _traj(x0, v, mu, n=91, fps=30):
    x, vv, out = x0, v, []
    for _ in range(n):
        out.append([x, 0.0, 0.45])
        for _ in range(8):
            vv = max(0.0, vv - mu * 9.81 / 240)
            x += vv / 240
    return np.array(out)


def test_diagnose_finds_divergence_and_attributes_cells():
    w = ProvisionalWorld()
    pred, obs = _traj(0.0, 0.8, 0.30), _traj(0.0, 0.8, 0.05)         # реально скользко — уехал дальше
    d = w.diagnose(pred, obs)
    assert d is not None and d["frame"] > 0 and d["cell"] >= 5 and w.diagnose(pred, pred) is None


def test_one_shot_provisional_then_sprt_confirm_and_rollback():
    w = ProvisionalWorld()
    d = {"cells_after": [6, 7]}
    new = w.observe([(6, 0.05)] * 5 + [(7, 0.05)] * 4, [], d)["provisional"]
    assert sorted(new) == [6, 7] and abs(w.mu[6] - 0.05) < 1e-9 and w.mu_std[6] < 0.1      # записано сразу, до подтверждения
    assert 6 in w.prov and w.mu_std[6] > 0.078 / np.sqrt(5) - 1e-9                           # уверенность умеренная
    for _ in range(3):
        w.observe([(6, 0.05)] * 6, [], None)
    assert 6 not in w.prov and w.stats["confirmed"] >= 1                                     # SPRT подтвердил
    w2 = ProvisionalWorld()
    w2.observe([(6, 0.04)] * 4, [], d)
    for _ in range(3):
        w2.observe([(6, 0.30)] * 6, [], None)                                                # реальность не подтвердила
    assert w2.stats["rolled_back"] == 1 and w2.mu[6] > 0.2                                    # откат + данные


def test_uncertainty_unverified_cells_and_samples():
    w = ProvisionalWorld()
    w.update_regular([(2, 0.3)] * 20, [])
    assert 2 not in w.unverified() and 9 in w.unverified()
    s = w.sample(np.random.default_rng(0), 6)
    assert len(s) == 6 and s[0][0] == list(w.mu) and np.std([m[9] for m, _ in s]) > np.std([m[2] for m, _ in s])


def test_com_from_tip():
    P = np.zeros((90, 3)); P[:, 2] = 0.45; P[:, 0] = np.linspace(0.9, 0.97, 90)
    P[40:, 2] = 0.40                                         # наклон начался на кадре 40
    c = com_from_tip(P, +1)
    assert c is not None and abs(c - (1 - P[39, 0])) < 1e-9
