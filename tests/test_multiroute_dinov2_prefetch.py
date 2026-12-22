"""Тесты Шага 2: DINOv2-узнавание комнат, многокомнатные маршруты, PlacePhysics и скользящее L2-упреждение."""
import json
import os
import time
from pathlib import Path
import numpy as np
import pytest

from hvwe import RightHemisphere
from hvwe.hippocampus_map import TopologicalHippocampus, compute_room_visual_fingerprint


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / (n + 1e-12)).astype(np.float32)


def _make_room_objects(rng: np.random.Generator, room_proto: np.ndarray, specs, spread: float = 0.03):
    objs = []
    for oid, cls, conf in specs:
        emb = _unit(room_proto + rng.normal(0.0, spread, size=room_proto.shape).astype(np.float32))
        objs.append({
            "id": oid,
            "label": cls,
            "conf": conf,
            "visual_emb": emb.tolist(),
        })
    return objs


def test_compute_room_visual_fingerprint_edge_cases():
    assert compute_room_visual_fingerprint([]) is None
    assert compute_room_visual_fingerprint([{"id": "1", "label": "chair"}]) is None
    assert compute_room_visual_fingerprint([{"id": "1", "visual_emb": [0.0, 0.0, 0.0]}]) is None
    assert compute_room_visual_fingerprint([{"id": "1", "visual_emb": [float("nan"), 1.0]}]) is None

    v1 = np.zeros(384, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(384, dtype=np.float32)
    v2[1] = 1.0
    fp = compute_room_visual_fingerprint([
        {"id": "a", "visual_emb": v1, "conf": 0.9},
        {"id": "b", "visual_emb": v2, "conf": 0.1},
        {"id": "bad_dim", "visual_emb": [1.0, 2.0, 3.0], "conf": 1.0},
    ])
    assert fp is not None
    assert fp.shape == (384,)
    assert abs(float(np.linalg.norm(fp)) - 1.0) < 1e-5
    # Более уверенный объект (conf=0.9) тянет средний вектор ближе к v1
    assert float(np.dot(fp, v1)) > float(np.dot(fp, v2))


def test_multiroute_4rooms_dinov2_recognition_noise_and_foreign_rejection(tmp_path):
    rng = np.random.default_rng(42)
    # 4 ортогональных/далёких прототипа комнат в 384D (имитация DINOv2-small)
    protos = {}
    names = ["hallway", "kitchen", "living_room", "balcony"]
    for i, name in enumerate(names):
        v = np.zeros(384, dtype=np.float32)
        v[i * 96 : (i + 1) * 96] = rng.normal(0.0, 1.0, size=96).astype(np.float32)
        protos[name] = _unit(v)

    brain = RightHemisphere(memory_path=str(tmp_path / "rooms.db"), lightweight=True)
    try:
        room_objs = {
            "hallway": _make_room_objects(rng, protos["hallway"], [("h_rack", "cabinet", 0.9), ("h_mirror", "mirror", 0.8), ("h_bench", "chair", 0.85)]),
            "kitchen": _make_room_objects(rng, protos["kitchen"], [("k_fridge", "refrigerator", 0.95), ("k_table", "desk", 0.88), ("k_chair", "chair", 0.82), ("k_bin", "trash can", 0.75)]),
            "living_room": _make_room_objects(rng, protos["living_room"], [("l_sofa", "bed", 0.92), ("l_tv", "tv", 0.9), ("l_lamp", "lamp", 0.8)]),
            "balcony": _make_room_objects(rng, protos["balcony"], [("b_box", "box", 0.85), ("b_chair", "chair", 0.78), ("b_shelf", "shelf", 0.8)]),
        }

        brain.register_room_from_scene_graph("hallway", room_objs["hallway"])
        brain.register_room_from_scene_graph("kitchen", room_objs["kitchen"], connected_to=["hallway"])
        brain.register_room_from_scene_graph("living_room", room_objs["living_room"], connected_to=["kitchen"])
        brain.register_room_from_scene_graph("balcony", room_objs["balcony"], connected_to=["living_room"])

        # 1. Точное узнавание каждой комнаты
        for name in names:
            rec = brain.recognize_current_room(room_objs[name], min_sim=0.55)
            assert rec is not None
            assert rec["room_name"] == name
            assert rec["similarity"] > 0.99

        # 2. Зашумлённый запрос в kitchen: убран стул, добавлен новый объект, добавлен шум к DINOv2
        noisy_kitchen = []
        for o in room_objs["kitchen"]:
            if o["id"] == "k_chair":
                continue
            noisy_emb = _unit(np.asarray(o["visual_emb"], dtype=np.float32) + rng.normal(0.0, 0.02, size=384).astype(np.float32))
            noisy_kitchen.append({**o, "visual_emb": noisy_emb.tolist()})
        noisy_kitchen.append({
            "id": "k_new_bag",
            "label": "bag",
            "conf": 0.6,
            "visual_emb": _unit(rng.normal(0.0, 1.0, size=384).astype(np.float32)).tolist(),
        })
        rec_noisy = brain.recognize_current_room(noisy_kitchen, min_sim=0.55)
        assert rec_noisy is not None
        assert rec_noisy["room_name"] == "kitchen"
        assert rec_noisy["similarity"] > 0.75

        # 3. Чужая комната (случайный вектор, не совпадающий ни с одной комнатой) -> None
        foreign_objs = _make_room_objects(
            np.random.default_rng(999),
            _unit(np.random.default_rng(999).normal(0.0, 1.0, size=384).astype(np.float32)),
            [("f_1", "chair", 0.9), ("f_2", "desk", 0.9)],
            spread=0.05,
        )
        assert brain.recognize_current_room(foreign_objs, min_sim=0.55) is None
    finally:
        brain.close()


def test_sliding_window_route_prefetch_and_eviction(tmp_path):
    rng = np.random.default_rng(7)
    brain = RightHemisphere(memory_path=str(tmp_path / "prefetch.db"), lightweight=True)
    try:
        def proto(seed_idx):
            v = np.zeros(384, dtype=np.float32)
            v[seed_idx * 64 : (seed_idx + 1) * 64] = 1.0
            return _unit(v)

        # Общее свойство класса (Blueprint L2)
        brain.property_memory.teach_blueprint("chair", "wobbly", False, lod="L2")
        brain.property_memory.teach_blueprint("box", "locked", False, lod="L2")

        sid_hall = brain.register_room_from_scene_graph(
            "hallway",
            _make_room_objects(rng, proto(0), [("h_bench", "chair", 0.9)]),
        )
        sid_attic = brain.register_room_from_scene_graph(
            "attic",
            _make_room_objects(rng, proto(4), [("a_trunk", "box", 0.9)]),
            connected_to=["hallway"],
            base_properties=[{"obj_id": "a_trunk", "cls": "box", "key": "locked", "value": True, "lod": "L2"}],
        )
        sid_kitchen = brain.register_room_from_scene_graph(
            "kitchen",
            _make_room_objects(rng, proto(1), [("k_chair", "chair", 0.9), ("k_bin", "box", 0.85)]),
            connected_to=["hallway"],
            physics_deviations=[{"x": 1.0, "z": 0.5, "prop": "mu", "mean": 0.08, "std": 0.02, "n": 10, "risk": 0.8}],
            base_properties=[
                {"obj_id": "k_chair", "cls": "chair", "key": "wobbly", "value": True, "lod": "L2"},
                {"obj_id": "k_bin", "cls": "box", "key": "locked", "value": True, "lod": "L2"},
            ],
        )
        sid_living = brain.register_room_from_scene_graph(
            "living_room",
            _make_room_objects(rng, proto(2), [("l_chair", "chair", 0.9)]),
            connected_to=["kitchen"],
        )
        sid_balcony = brain.register_room_from_scene_graph(
            "balcony",
            _make_room_objects(rng, proto(3), [("b_box", "box", 0.9)]),
            connected_to=["living_room"],
            physics_deviations=[{"x": 0.4, "z": 0.4, "prop": "mu", "mean": 0.10, "std": 0.02, "n": 8, "risk": 0.7}],
            base_properties=[{"obj_id": "b_box", "cls": "box", "key": "wet", "value": True, "lod": "L2"}],
        )

        # Планируем маршрут hallway -> balcony с lookahead_hops=1
        plan = brain.plan_and_prefetch_route("hallway", "balcony", lookahead_hops=1)
        assert plan["found"] is True
        assert plan["route_names"] == ["hallway", "kitchen", "living_room", "balcony"]
        assert plan["lookahead_names"] == ["kitchen"]

        # Далёкая комната вне маршрута (attic) выгружена из ОЗУ и её объекты НЕ подгружены
        assert sid_attic not in brain.hippocampus.active_chunk_spaces
        assert sid_attic not in brain.hippocampus.visual_fingerprints
        assert sid_attic not in brain.hippocampus.room_objects
        assert brain.property_memory.get_prefetched("a_trunk") is None

        # Объекты следующего узла (kitchen) в кеше L2 с Instance override!
        k_chair_props = brain.property_memory.get_prefetched("k_chair")
        k_bin_props = brain.property_memory.get_prefetched("k_bin")
        assert k_chair_props is not None and k_chair_props["wobbly"]["value"] is True
        assert k_chair_props["wobbly"]["scope"] == "instance_override"
        assert k_bin_props is not None and k_bin_props["locked"]["value"] is True

        # Балкон (3 хопа вперёд) ещё НЕ в кеше упреждения
        assert brain.property_memory.get_prefetched("b_box") is None
        # Физика маршрута подгружена для kitchen и balcony
        assert sid_kitchen in plan["physics_preloaded"]
        assert sid_balcony in plan["physics_preloaded"]

        # Шаг 1: зашли в kitchen -> hallway выгружается, living_room упреждающе подгружается
        step1 = brain.advance_route_step("kitchen", plan["route"], lookahead_hops=1)
        assert step1["ok"] is True
        assert step1["reached_goal"] is False
        assert sid_hall in step1["unloaded_spaces"]
        assert sid_hall not in brain.hippocampus.visual_fingerprints
        assert step1["lookahead_names"] == ["living_room"]
        l_chair_props = brain.property_memory.get_prefetched("l_chair")
        assert l_chair_props is not None and l_chair_props["wobbly"]["value"] is False
        assert l_chair_props["wobbly"]["scope"] == "blueprint"

        # Шаг 2: зашли в living_room -> balcony подгружается
        step2 = brain.advance_route_step("living_room", plan["route"], lookahead_hops=1)
        assert step2["lookahead_names"] == ["balcony"]
        b_box_props = brain.property_memory.get_prefetched("b_box")
        assert b_box_props is not None and b_box_props["wet"]["value"] is True

        # Шаг 3: дошли до цели balcony
        step3 = brain.advance_route_step("balcony", plan["route"], lookahead_hops=1)
        assert step3["reached_goal"] is True
        assert step3["lookahead_spaces"] == []
    finally:
        brain.close()


def test_real_scene_graphs_apartment_and_office_route(tmp_path):
    base = Path(__file__).resolve().parents[1]
    sg_apt_path = base / "scene_graph_latest.json"
    sg_off_path = base / "scene_out_0238" / "scene_graph.json"
    if not (sg_apt_path.exists() and sg_off_path.exists()):
        pytest.skip("Real scene_graph files not found")

    apt_objs = json.loads(sg_apt_path.read_text(encoding="utf-8"))["objects"]
    off_objs = json.loads(sg_off_path.read_text(encoding="utf-8"))["objects"]
    corridor_objs = [
        {"id": "corr_door_1", "label": "door", "conf": 0.9},
        {"id": "corr_lamp_1", "label": "lamp", "conf": 0.85},
    ]

    # (a) Fallback по составу классов (на сырых файлах без visual_emb)
    brain_fb = RightHemisphere(memory_path=str(tmp_path / "real_fb.db"), lightweight=True)
    try:
        brain_fb.register_room_from_scene_graph("apartment_0233", apt_objs)
        brain_fb.register_room_from_scene_graph("corridor", corridor_objs, connected_to=["apartment_0233"])
        brain_fb.register_room_from_scene_graph("office_0238", off_objs, connected_to=["corridor"])

        rec_apt = brain_fb.recognize_current_room(apt_objs[:-2], min_sim=0.55)
        rec_off = brain_fb.recognize_current_room(off_objs[:-2], min_sim=0.55)
        assert rec_apt is not None and rec_apt["room_name"] == "apartment_0233"
        assert rec_off is not None and rec_off["room_name"] == "office_0238"

        plan = brain_fb.plan_and_prefetch_route("apartment_0233", "office_0238", lookahead_hops=2)
        assert plan["route_names"] == ["apartment_0233", "corridor", "office_0238"]
        assert len(plan["prefetched_objects"]) == len(corridor_objs) + len(off_objs)
    finally:
        brain_fb.close()

    # (b) Реальные объекты с 384D DINOv2-отпечатками
    rng = np.random.default_rng(2026)
    def attach_384(objs, block_idx):
        proto = np.zeros(384, dtype=np.float32)
        proto[block_idx * 128 : (block_idx + 1) * 128] = rng.normal(0.0, 1.0, size=128).astype(np.float32)
        proto = _unit(proto)
        out = []
        for o in objs:
            emb = _unit(proto + rng.normal(0.0, 0.03, size=384).astype(np.float32))
            out.append({**o, "visual_emb": emb.tolist()})
        return out

    apt_v = attach_384(apt_objs, 0)
    cor_v = attach_384(corridor_objs, 1)
    off_v = attach_384(off_objs, 2)

    brain_v = RightHemisphere(memory_path=str(tmp_path / "real_v.db"), lightweight=True)
    try:
        brain_v.register_room_from_scene_graph("apartment_0233", apt_v)
        brain_v.register_room_from_scene_graph("corridor", cor_v, connected_to=["apartment_0233"])
        brain_v.register_room_from_scene_graph("office_0238", off_v, connected_to=["corridor"])

        rec_apt = brain_v.recognize_current_room(apt_v[2:], min_sim=0.55)
        rec_off = brain_v.recognize_current_room(off_v[2:], min_sim=0.55)
        assert rec_apt is not None and rec_apt["room_name"] == "apartment_0233" and rec_apt["similarity"] > 0.85
        assert rec_off is not None and rec_off["room_name"] == "office_0238" and rec_off["similarity"] > 0.85
    finally:
        brain_v.close()


def test_sqlite_persistence_across_restart_after_unload(tmp_path):
    db_path = str(tmp_path / "persist_rooms.db")
    rng = np.random.default_rng(123)

    def make_proto(idx):
        v = np.zeros(384, dtype=np.float32)
        v[idx * 96 : (idx + 1) * 96] = 1.0
        return _unit(v)

    objs_a = _make_room_objects(rng, make_proto(0), [("a_1", "chair", 0.9)])
    objs_b = _make_room_objects(rng, make_proto(1), [("b_1", "desk", 0.9)])
    objs_c = _make_room_objects(rng, make_proto(2), [("c_1", "box", 0.9)])
    objs_d = _make_room_objects(rng, make_proto(3), [("d_1", "cabinet", 0.9)])

    b1 = RightHemisphere(memory_path=db_path, lightweight=True)
    b1.property_memory.teach_blueprint("box", "fragile", False, lod="L2")
    b1.register_room_from_scene_graph("room_A", objs_a)
    b1.register_room_from_scene_graph("room_B", objs_b, connected_to=["room_A"],
                                      physics_deviations=[{"x": 0.5, "z": 0.5, "prop": "mu", "mean": 0.06, "std": 0.02, "n": 9}])
    b1.register_room_from_scene_graph("room_C", objs_c, connected_to=["room_B"],
                                      base_properties=[{"obj_id": "c_1", "cls": "box", "key": "fragile", "value": True, "lod": "L2"}])
    # room_D подключена к room_A, но НЕ лежит на маршруте room_A -> room_C (будет выгружена из ОЗУ до close!)
    sid_d = b1.register_room_from_scene_graph("room_D", objs_d, connected_to=["room_A"])

    plan = b1.plan_and_prefetch_route("room_A", "room_C", lookahead_hops=2)
    assert sid_d not in b1.hippocampus.visual_fingerprints
    b1.close()

    # Переоткрываем в чистом экземпляре
    b2 = RightHemisphere(memory_path=db_path, lightweight=True)
    try:
        # Даже выгруженная ранее room_D должна узнаваться по 384D из SQLite!
        rec_d = b2.recognize_current_room(objs_d, min_sim=0.55)
        assert rec_d is not None and rec_d["room_name"] == "room_D" and rec_d["similarity"] > 0.99

        rec_a = b2.recognize_current_room(objs_a, min_sim=0.55)
        assert rec_a is not None and rec_a["room_name"] == "room_A"

        plan2 = b2.plan_and_prefetch_route("room_A", "room_C", lookahead_hops=2)
        assert plan2["found"] is True
        assert plan2["route_names"] == ["room_A", "room_B", "room_C"]
        sid_b = b2.hippocampus.resolve_space_id("room_B")
        assert sid_b in plan2["physics_preloaded"]
        c1_props = b2.property_memory.get_prefetched("c_1")
        assert c1_props is not None and c1_props["fragile"]["value"] is True
        assert c1_props["fragile"]["scope"] == "instance_override"
    finally:
        b2.close()


def test_latency_benchmark_recognize_and_prefetch(tmp_path):
    rng = np.random.default_rng(77)
    brain = RightHemisphere(memory_path=str(tmp_path / "bench.db"), lightweight=True)
    try:
        n_rooms = 12
        room_objs = []
        for i in range(n_rooms):
            p = np.zeros(384, dtype=np.float32)
            p[(i * 32) % 384 : ((i * 32) % 384) + 32] = rng.normal(0.0, 1.0, size=32).astype(np.float32)
            p = _unit(p)
            objs = _make_room_objects(rng, p, [(f"r{i}_o{j}", "chair" if j % 2 == 0 else "box", 0.85) for j in range(10)])
            room_objs.append(objs)
            edges = [f"room_{i-1}"] if i > 0 else None
            brain.register_room_from_scene_graph(f"room_{i}", objs, connected_to=edges)

        # Прогрев
        brain.recognize_current_room(room_objs[5])
        brain.plan_and_prefetch_route("room_0", f"room_{n_rooms - 1}", lookahead_hops=2)

        t_rec = []
        for i in range(100):
            q = room_objs[i % n_rooms]
            t0 = time.perf_counter()
            res = brain.recognize_current_room(q, min_sim=0.55)
            t_rec.append((time.perf_counter() - t0) * 1000.0)
            assert res is not None and res["room_name"] == f"room_{i % n_rooms}"

        t_plan = []
        for _ in range(100):
            t0 = time.perf_counter()
            pl = brain.plan_and_prefetch_route("room_0", f"room_{n_rooms - 1}", lookahead_hops=2)
            t_plan.append((time.perf_counter() - t0) * 1000.0)
            assert pl["found"] is True

        rec_med = float(np.median(t_rec))
        rec_p95 = float(np.percentile(t_rec, 95))
        plan_med = float(np.median(t_plan))
        plan_p95 = float(np.percentile(t_plan, 95))
        print(f"\nBENCHMARK(12 rooms, 384D): recognize_current_room median={rec_med:.3f}ms p95={rec_p95:.3f}ms | plan_and_prefetch_route median={plan_med:.3f}ms p95={plan_p95:.3f}ms")
        assert rec_med < 25.0
        assert plan_med < 25.0
    finally:
        brain.close()
