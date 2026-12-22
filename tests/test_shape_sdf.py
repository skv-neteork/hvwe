import numpy as np
import pytest
from hvwe.shape_sdf import compile_recipe, eval_window, Blueprint, evaluate

BOX = {"prim": "box", "center": [0, 0, 0], "half": [0.5, 0.5, 0.5]}
HOLE = {"prim": "cylinder", "center": [0, 0, 0], "r": 0.2, "h": 0.7}


def test_primitives_signs():
    for r, inside, outside in [(BOX, [0, 0, 0], [0.9, 0, 0]),
                               ({"prim": "sphere", "center": [0, 0, 0], "r": 0.5}, [0, 0, 0], [0.8, 0, 0]),
                               ({"prim": "capsule", "a": [-.5, 0, 0], "b": [.5, 0, 0], "r": 0.2}, [0.4, 0, 0], [0, 0.5, 0]),
                               ({"prim": "wedge", "center": [0, 0, 0], "size": [1, 1, 1]}, [-.4, 0, .2], [.4, 0, .4])]:
        assert evaluate(r, np.array(inside, dtype=np.float32)) < 0 < evaluate(r, np.array(outside, dtype=np.float32))


def test_csg_subtract_union_and_volume():
    sub = {"op": "subtract", "args": [BOX, HOLE]}
    p = np.array([0, 0, 0], dtype=np.float32)
    assert evaluate(sub, p) > 0 and evaluate(BOX, p) < 0
    bp = compile_recipe(sub, n=64)
    assert bp.volume() == pytest.approx(1 - np.pi * 0.04, abs=0.06)
    un = {"op": "union", "args": [BOX, {"prim": "sphere", "center": [0.8, 0, 0], "r": 0.2}]}
    assert evaluate(un, np.array([0.8, 0, 0], dtype=np.float32)) < 0
    sm = {"op": "smooth_union", "k": 0.2, "args": [BOX, {"prim": "sphere", "center": [0.7, 0, 0], "r": 0.2}]}
    assert evaluate(sm, np.array([0.6, 0.45, 0], dtype=np.float32)) <= evaluate(un, np.array([0.6, 0.45, 0], dtype=np.float32)) + 1e-6


def test_grid_normals_window_and_zlib():
    bp = compile_recipe({"prim": "sphere", "center": [0, 0, 0], "r": 0.6})
    assert bp.sdf.shape == (32, 32, 32)
    n = bp.normals()
    i = bp.sdf.shape[0] - 1 - 5                       # точка на оси +x снаружи
    assert n[i, 16, 16][0] > 0.9                      # нормаль смотрит наружу
    blob = bp.compress()
    assert len(blob) < bp.sdf.nbytes
    bp2 = Blueprint.decompress(blob)
    assert np.allclose(bp.sdf, bp2.sdf, atol=2e-3) and bp2.lo == bp.lo
    w = eval_window({"prim": "sphere", "center": [0, 0, 0], "r": 0.6}, [0.6, 0, 0], 0.1, 16)
    assert w.sdf.shape == (16, 16, 16) and abs(w.sdf[8, 8, 8]) < 0.02    # мелкое окно у самой поверхности


def test_bad_recipe():
    with pytest.raises(ValueError):
        evaluate({"prim": "teapot"}, np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        evaluate({"op": "union", "args": [BOX]}, np.zeros(3, dtype=np.float32))
