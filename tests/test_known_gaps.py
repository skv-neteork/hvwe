"""Расхождения с независимым движком, найденные внешним бенчмарком (исправлено в 7.7.0a2: опора по проекции центра масс)."""
import pytest
from hvwe import RightHemisphere


def test_block_with_com_past_table_edge_falls():  # раньше xfail: опора считалась по перекрытию AABB
    b = RightHemisphere(vector_dim=64)
    res = b.imagine([{"name": "t", "pos": [0, 0.4, 0], "size": [1, 0.8, 1], "static": True},
                     {"name": "o", "pos": [0.55, 0.9, 0], "size": [0.2] * 3, "mass": 1.0}], [], 2.0)
    assert res["final_state"]["o"]["coords"][1] < 0.7


def test_block_with_com_over_table_stays():
    b = RightHemisphere(vector_dim=64)
    res = b.imagine([{"name": "t", "pos": [0, 0.4, 0], "size": [1, 0.8, 1], "static": True},
                     {"name": "o", "pos": [0.45, 0.9, 0], "size": [0.2] * 3, "mass": 1.0}], [], 2.0)
    assert res["final_state"]["o"]["coords"][1] > 0.85
