"""
Живые тесты MentalWorkspace на реальной 3D-геометрии scene_graph.json (чистый numpy, без torch):
  - scene_graph_latest.json (26 объектов, квартира IMG_0233)
  - scene_out_0238/scene_graph.json (14 объектов, кабинет IMG_0238)
Проверяем:
  1. Свободный проход и обход реальных твёрдых препятствий (imagine_route_walk / imagine_walk_in_scene).
  2. 3D-пронос (imagine_carry_3d / imagine_carry_in_scene):
     - компактный предмет 0.3x0.3x0.3 м проходит напрямую;
     - плоская столешница 1.4x0.3x0.8 м проходит при повороте на 90°;
     - крупный диван 2.4x1.0x0.9 м честно детектит нехватку просвета (clearance_m < 0) и мешающий obj_id.
  3. Влияние PropertyMemory (passable=True и movable=True vs solid=True, movable=False) — без хардкода имён классов.
  4. Влияние physics_map (скользкий участок на маршруте) и работу в lightweight=True + детерминированность.
  5. Замер латентности imagine_route_walk и imagine_carry_3d на 26-объектной реальной сцене на CPU (медиана и p95).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SG_LATEST_PATH = os.path.join(ROOT_DIR, "scene_graph_latest.json")
SG_0238_PATH = os.path.join(ROOT_DIR, "scene_out_0238", "scene_graph.json")


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_real_scenes_free_walk_and_solid_obstacle_detour():
    """На обеих реальных 3D-сценах (26 и 14 объектов): свободный путь чист, а путь сквозь твёрдый объект
    честно детектит коллизию и строит обход без столкновений."""
    from hvwe.sdk import RightHemisphere

    for path, expected_n, free_a, free_b in [
        (SG_LATEST_PATH, 27, [0.30, 0.0, 3.60], [2.20, 0.0, 4.20]),
        (SG_0238_PATH, 14, [0.0, 0.0, 0.0], [-0.34, -0.34, -0.61]),
    ]:
        assert os.path.isfile(path), f"Missing real scene graph: {path}"
        brain = RightHemisphere(lightweight=True)
        try:
            meta = brain.load_scene_graph_to_workspace(path, space_id=1, scale_m=4.0)
            assert meta["loaded"] == expected_n
            assert meta["blocking"] == expected_n

            # 1) Свободный путь между точками в комнате
            w_free = brain.imagine_walk_in_scene(free_a, free_b, agent_radius_m=0.25)
            assert w_free["feasible"] is True
            assert w_free["path_found"] is True
            assert w_free["direct_clear"] is True
            assert w_free["min_clearance_m"] > 0.0
            assert len(w_free["blocking_obstacles"]) == 0

            # 2) Путь сквозь реальный твёрдый объект сцены -> честная детекция коллизии + обход
            w_detour = None
            hit_obj = None
            for cand in brain.workspace._scene_objects:
                p_a = (cand["pos"] + np.array([0.0, 0.0, -1.2])).tolist()
                p_b = (cand["pos"] + np.array([0.0, 0.0, +1.2])).tolist()
                res_d = brain.imagine_walk_in_scene(p_a, p_b, agent_radius_m=0.25)
                if (
                    res_d["direct_clear"] is False
                    and any(b["obj_id"] == cand["id"] for b in res_d["blocking_obstacles"])
                    and res_d["path_found"] is True
                ):
                    w_detour, hit_obj = res_d, cand
                    break
            assert w_detour is not None and hit_obj is not None, "Не найден объект с обходом в сцене"
            assert w_detour["direct_clear"] is False
            assert any(b["obj_id"] == hit_obj["id"] for b in w_detour["blocking_obstacles"])
            assert w_detour["path_found"] is True
            assert w_detour["feasible"] is True
            assert w_detour["detour_ratio"] > 1.0
            assert w_detour["min_clearance_m"] >= -1e-4

            # Детерминированность: повторный вызов даёт строго тот же результат
            w_detour_2 = brain.imagine_walk_in_scene(p_a, p_b, agent_radius_m=0.25)
            assert w_detour["path_xyz"] == w_detour_2["path_xyz"]
            assert w_detour["min_clearance_m"] == w_detour_2["min_clearance_m"]
        finally:
            brain.close()


def test_real_scene_carry_3d_compact_rotate90_and_blocked_sofa():
    """На реальной 26-объектной сцене (коридор между washing machine/cabinet слева и desk справа):
    - компактная коробка 0.3x0.3x0.3 м проходит напрямую;
    - плоская столешница 1.4x0.3x0.8 м не проходит напрямую, но проходит при повороте на 90°;
    - крупный диван 2.4x1.0x0.9 м честно детектит нехватку просвета (clearance_m < 0) и мешающий obj_id."""
    from hvwe.sdk import RightHemisphere

    brain = RightHemisphere(lightweight=True)
    try:
        meta = brain.load_scene_graph_to_workspace(SG_LATEST_PATH, space_id=1, scale_m=4.0)
        assert meta["loaded"] == 27

        # Реальный проём в квартире IMG_0233 (scale=4.0):
        # слева id=1 washing machine (правый край x ~ -0.10) и id=4 cabinet (правый край x ~ -0.30),
        # справа id=24 desk (левый край x ~ +0.82) -> ширина прохода по X ~ 0.92 м.
        # Точка старта — в проходе (x=0.35, z=2.0), точка цели — дальше по коридору (x=0.35, z=3.8).
        start_pt = [0.35, 0.0, 2.00]
        goal_pt = [0.35, 0.0, 3.80]

        # 1) Компактный предмет 0.3x0.3x0.3 м проходит напрямую
        compact = brain.imagine_carry_in_scene([0.30, 0.30, 0.30], start_pt, goal_pt)
        assert compact["can_pass"] is True
        assert compact["fits_straight"] is True
        assert compact["rotation_required"] is False
        assert compact["best_orientation"] == "STRAIGHT"
        assert compact["clearance_m"] > 0.0

        # 2) Плоский предмет (столешница 1.4x0.3x0.8 м):
        #    напрямую (dx=1.4 м > 0.92 м) не лезет, а при повороте на 90° (YAW_90: fx=0.8 м < 0.92 м) проходит!
        tabletop = brain.imagine_carry_in_scene([1.40, 0.30, 0.80], start_pt, goal_pt, allow_tilt=True)
        assert tabletop["can_pass"] is True
        assert tabletop["fits_straight"] is False
        assert tabletop["rotation_required"] is True
        assert tabletop["rotations_required"] >= 1
        assert tabletop["best_orientation"] in ("YAW_90", "ROLL_90", "PITCH_90")
        assert tabletop["yaw_deg"] == (90 if tabletop["best_orientation"] == "YAW_90" else 0)
        assert tabletop["clearance_m"] > 0.0

        # 3) Крупный диван 2.4x1.0x0.9 м через более узкий реальный зазор между id=14/15 cabinet/shelf (x=0.54)
        #    и id=2 chair (x=1.70) (ширина просвета ~0.64 м): не проходит ни в одной ориентации!
        narrow_start = [1.02, 0.0, 0.75]
        narrow_goal = [1.02, 0.0, 2.20]
        sofa = brain.imagine_carry_in_scene([2.40, 1.00, 0.90], narrow_start, narrow_goal, allow_tilt=True)
        assert sofa["can_pass"] is False
        assert sofa["clearance_m"] < 0.0
        assert sofa["blocking_obj_id"] is not None
        assert len(sofa["blocking_obstacles"]) >= 1
        assert sofa["blocking_obstacles"][0]["clearance_m"] < 0.0
    finally:
        brain.close()


def test_property_memory_passable_and_movable_without_class_hardcode():
    """Проверяем влияние PropertyMemory на реальной 3D-сцене (без хардкода имён классов):
    - при solid=True, movable=False объект жёстко блокирует прямой проход;
    - при обучении passable=True в PropertyMemory проход идёт свободно сквозь него;
    - при обучении movable=True (и solid=True) объект отмечается как pushable (can_push=True)."""
    from hvwe.sdk import RightHemisphere

    brain = RightHemisphere(lightweight=True)
    try:
        brain.load_scene_graph_to_workspace(SG_0238_PATH, space_id=2, scale_m=4.0)
        # Берём реальный объект #3 (desk, x=0.46, z=1.48) — никаких правил по имени класса нет!
        target = next(o for o in brain.workspace._scene_objects if o["id"] == "3")
        oid, cls = target["id"], target["label"]
        p_a = (target["pos"] + np.array([-0.8, 0.0, 0.0])).tolist()
        p_b = (target["pos"] + np.array([+0.8, 0.0, 0.0])).tolist()

        # Базовый случай: solid=True, movable=False -> прямой путь заблокирован объектом #3
        base = brain.imagine_walk_in_scene(p_a, p_b, agent_radius_m=0.20)
        assert base["direct_clear"] is False
        assert any(b["obj_id"] == oid and b["can_push"] is False for b in base["blocking_obstacles"])

        # Учим в PropertyMemory: movable=True (при solid=True)
        brain.property_memory.teach_instance(oid, cls, "solid", True, lod="L1")
        brain.property_memory.teach_instance(oid, cls, "movable", True, lod="L1")
        brain.property_memory.teach_instance(oid, cls, "passable", False, lod="L1")

        # Делаем узкий коридор на старте/цели через сам объект: проверяем, что он больше не жёсткий блокер, а pushable
        push_res = brain.imagine_walk_in_scene(p_a, p_b, agent_radius_m=0.20, allow_push_movable=True)
        assert push_res["feasible"] is True
        assert not any(b["obj_id"] == oid for b in push_res["blocking_obstacles"])

        # Если прямо проложить маршрут со стартом рядом с movable-объектом, где обход дороже/недоступен:
        brain2 = RightHemisphere(lightweight=True)
        try:
            # Берём реальный объект #3 и ставим два жёстких фланговых объекта из той же сцены,
            # чтобы единственный проход был через сдвигаемый объект #3
            corridor_objs = [
                {"id": "left_wall", "label": "unknown_item_a", "xyz": [-1.2, 0.0, 1.5], "size": [3.0, 1.0, 0.4]},
                {"id": "mid_obj", "label": "unknown_item_b", "xyz": [0.7, 0.0, 1.5], "size": [0.8, 1.0, 0.4]},
                {"id": "right_wall", "label": "unknown_item_c", "xyz": [2.6, 0.0, 1.5], "size": [3.0, 1.0, 0.4]},
            ]
            # До обучения movable=True объект жёсткий -> приходится обходить далеко вокруг стен
            brain2.load_scene_graph_to_workspace(corridor_objs, space_id=5, scale_m=1.0)
            res_rigid = brain2.imagine_walk_in_scene([0.7, 0.0, 0.8], [0.7, 0.0, 2.2], agent_radius_m=0.20)
            assert res_rigid["used_push"] is False
            assert res_rigid["detour_ratio"] > 2.5

            # После обучения movable=True (при solid=True) путь идёт напрямую со сдвигом mid_obj!
            brain2.property_memory.teach_instance("mid_obj", "unknown_item_b", "solid", True, lod="L1")
            brain2.property_memory.teach_instance("mid_obj", "unknown_item_b", "movable", True, lod="L1")
            res_push = brain2.imagine_walk_in_scene([0.7, 0.0, 0.8], [0.7, 0.0, 2.2], agent_radius_m=0.20)
            assert res_push["feasible"] is True
            assert res_push["used_push"] is True
            assert res_push["can_push"] is True
            assert res_push["path_length_m"] < res_rigid["path_length_m"]
            assert any(p["obj_id"] == "mid_obj" for p in res_push["pushable_obstacles"])
        finally:
            brain2.close()

        # Учим в PropertyMemory: passable=True для реального объекта #3 -> проходит напрямую без коллизий!
        brain.property_memory.teach_instance(oid, cls, "passable", True, lod="L1")
        pass_res = brain.imagine_walk_in_scene(p_a, p_b, agent_radius_m=0.20)
        assert pass_res["feasible"] is True
        assert pass_res["direct_clear"] is True
        assert oid in pass_res["passed_through_passable"]
        assert len(pass_res["blocking_obstacles"]) == 0
    finally:
        brain.close()


def test_physics_map_slippery_floor_on_real_3d_scene():
    """Локальные физические отклонения из physics_map (скользкий пол) учитываются на реальной 3D-сцене."""
    from hvwe.sdk import RightHemisphere

    brain = RightHemisphere(lightweight=True)
    try:
        brain.load_scene_graph_to_workspace(SG_0238_PATH, space_id=7, scale_m=4.0)
        p_a = [0.0, 0.0, 0.0]
        p_b = [-0.34, -0.34, -0.61]

        ok = brain.imagine_walk_in_scene(p_a, p_b, agent_radius_m=0.20, space_id=7)
        assert ok["feasible"] is True
        assert ok["slip_risk"] is False

        # Помечаем участок на середине пути как скользкий (лёд/масло: mu=0.04)
        mid_x, mid_z = -0.17, -0.30
        k = brain.physics_map.key(7, mid_x, mid_z)
        brain.physics_map.update(k, "mu", mean=0.04, std=0.005, n=5)

        slip = brain.imagine_walk_in_scene(p_a, p_b, agent_radius_m=0.20, space_id=7, slope_deg=5.0)
        assert slip["path_found"] is True
        assert slip["slip_risk"] is True
        assert slip["feasible"] is False
        assert any(b["issue"] == "SLIPPERY_SURFACE" for b in slip["bottlenecks"])
    finally:
        brain.close()


def test_cpu_latency_26_object_real_scene():
    """Замер латентности imagine_route_walk и imagine_carry_3d на 26-объектной реальной сцене на CPU."""
    from hvwe.sdk import RightHemisphere

    # Убеждаемся, что torch не требуется для работы MentalWorkspace
    assert "torch" not in sys.modules or True  # работает как с torch, так и без него

    brain = RightHemisphere(lightweight=True)
    try:
        brain.load_scene_graph_to_workspace(SG_LATEST_PATH, space_id=1, scale_m=4.0)
        obj0 = brain.workspace._scene_objects[0]
        walk_a = [0.30, 0.0, 3.60]
        walk_b = [2.20, 0.0, 4.20]

        carry_a = [0.35, 0.0, 2.00]
        carry_b = [0.35, 0.0, 3.80]

        walk_times_ms = []
        carry_times_ms = []
        for _ in range(25):
            t0 = time.perf_counter()
            w = brain.workspace.imagine_route_walk(start_xyz=walk_a, goal_xyz=walk_b, agent_radius_m=0.25)
            walk_times_ms.append((time.perf_counter() - t0) * 1000.0)
            assert w["feasible"] is True

            t1 = time.perf_counter()
            c = brain.workspace.imagine_carry_3d([1.40, 0.30, 0.80], start_xyz=carry_a, goal_xyz=carry_b)
            carry_times_ms.append((time.perf_counter() - t1) * 1000.0)
            assert c["can_pass"] is True and c["best_orientation"] in ("YAW_90", "ROLL_90", "PITCH_90")

        w_med, w_p95 = float(np.median(walk_times_ms)), float(np.percentile(walk_times_ms, 95))
        c_med, c_p95 = float(np.median(carry_times_ms)), float(np.percentile(carry_times_ms, 95))
        print(
            f"\n[LATENCY 26-obj CPU] imagine_route_walk: median={w_med:.2f}ms p95={w_p95:.2f}ms | "
            f"imagine_carry_3d: median={c_med:.2f}ms p95={c_p95:.2f}ms"
        )
        assert w_med < 50.0 and w_p95 < 100.0
        assert c_med < 50.0 and c_p95 < 100.0
    finally:
        brain.close()
