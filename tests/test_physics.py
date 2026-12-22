"""Санити-проверки мысленного холста (mental_canvas): трение, опрокидывание, столкновения."""
import pytest
from hvwe import RightHemisphere

G, MU = 9.81, 0.25


@pytest.fixture()
def brain():
    b = RightHemisphere(vector_dim=64)
    yield b
    b.close()


def cube(name, x, y=0.05, size=0.1, **kw):
    d = {"name": name, "pos": [x, y, 0.0], "size": [size] * 3}
    d.update(kw)
    return d


@pytest.mark.parametrize("v", [0.5, 1.0, 1.5])
def test_sliding_stops_at_coulomb_distance(brain, v):
    """Путь до остановки должен совпасть с v^2 / (2 mu g)."""
    res = brain.imagine([cube("b", 0.0)], [{"do": "push", "target": "b", "vel": [v, 0, 0]}], 2.0)
    x = res["final_state"]["b"]["coords"][0]
    assert x == pytest.approx(v * v / (2 * MU * G), rel=0.03, abs=0.005)


def test_resting_object_does_not_move(brain):
    res = brain.imagine([cube("b", 0.3)], [], 1.0)
    assert res["final_state"]["b"]["coords"][0] == pytest.approx(0.3, abs=1e-3)
    assert res["events"] == []


def test_block_pushed_off_table_falls(brain):
    table = {"name": "t", "pos": [0, 0.4, 0], "size": [1.0, 0.8, 1.0], "static": True}
    blk = {"name": "o", "pos": [0.4, 0.9, 0], "size": [0.1] * 3, "on_top_of": "t"}
    res = brain.imagine([table, blk], [{"do": "push", "target": "o", "vel": [2.0, 0, 0]}], 0.6)
    assert any(e["event"] == "FELL_FROM_SUPPORT" for e in res["events"])
    assert res["final_state"]["o"]["coords"][1] < 0.3


def test_block_with_small_push_stays_on_table(brain):
    table = {"name": "t", "pos": [0, 0.4, 0], "size": [1.0, 0.8, 1.0], "static": True}
    blk = {"name": "o", "pos": [0.0, 0.9, 0], "size": [0.1] * 3, "on_top_of": "t"}
    res = brain.imagine([table, blk], [{"do": "push", "target": "o", "vel": [0.3, 0, 0]}], 0.6)
    assert not any(e["event"] == "FELL_FROM_SUPPORT" for e in res["events"])


def test_lever_tips_when_center_of_mass_past_edge(brain):
    table = {"name": "t", "pos": [0, 0.4, 0], "size": [1.0, 0.8, 1.0], "static": True}
    plank = {"name": "p", "pos": [0.3, 0.85, 0], "size": [1.2, 0.1, 0.4], "on_top_of": "t"}
    weight = {"name": "w", "pos": [0.8, 1.0, 0], "size": [0.2] * 3, "mass": 5, "on_top_of": "p"}
    res = brain.imagine([table, plank, weight], [], 1.0)
    assert any(e["event"] == "LEVER_TIPPED_OVER" for e in res["events"])


def test_balanced_plank_does_not_tip(brain):
    table = {"name": "t", "pos": [0, 0.4, 0], "size": [1.0, 0.8, 1.0], "static": True}
    plank = {"name": "p", "pos": [0.1, 0.85, 0], "size": [1.0, 0.1, 0.4], "on_top_of": "t"}
    res = brain.imagine([table, plank], [], 1.0)
    assert not any(e["event"] == "LEVER_TIPPED_OVER" for e in res["events"])


def test_head_on_collision_is_symmetric(brain):
    objs = [cube("a", -0.3, mass=1.0), cube("c", 0.3, mass=1.0)]
    acts = [{"do": "push", "target": "a", "vel": [2, 0, 0]}, {"do": "push", "target": "c", "vel": [-2, 0, 0]}]
    res = brain.imagine(objs, acts, 0.6)
    assert any(e["event"] == "IMPACT" for e in res["events"])
    xa = res["final_state"]["a"]["coords"][0]
    xc = res["final_state"]["c"]["coords"][0]
    assert xa == pytest.approx(-xc, abs=1e-3)


def test_collision_mirror_invariance(brain):
    """Зеркальная сцена (x -> -x) даёт зеркальный результат."""
    right = brain.imagine([cube("a", -0.3, mass=1), cube("c", 0.0, mass=2)],
                          [{"do": "push", "target": "a", "vel": [2, 0, 0]}], 0.8)
    left = brain.imagine([cube("a", 0.3, mass=1), cube("c", 0.0, mass=2)],
                         [{"do": "push", "target": "a", "vel": [-2, 0, 0]}], 0.8)
    for n in ("a", "c"):
        assert right["final_state"][n]["coords"][0] == pytest.approx(-left["final_state"][n]["coords"][0], abs=1e-3)


def test_heavy_target_moves_less_than_light_target(brain):
    def run(m):
        r = brain.imagine([cube("a", -0.3, mass=1), cube("c", 0.0, mass=m)],
                          [{"do": "push", "target": "a", "vel": [2, 0, 0]}], 0.8)
        return r["final_state"]["c"]["coords"][0]
    assert run(10.0) < run(1.0)
