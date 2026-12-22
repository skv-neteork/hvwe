"""
Встроенные самопроверки HVWE v7.7.0a4 на чистом CPU (без GPU и нейросетей).
Запуск: python -m hvwe.self_test
"""
import time
import json
import numpy as np
from hvwe import RightHemisphere, SensoryPulse, PolarUncertainty, HypothesisEvidence, __version__
from hvwe_adapters.audio_adapter import AudioAdapter
from hvwe_adapters.mcp_server import HVWEMCPServer

def run_self_tests() -> dict:
    t0 = time.perf_counter()

    # 1. Сферический Якобиан для слуха: дуга ошибки широкая по азимуту/дальности и узкая по высоте
    audio = AudioAdapter(vector_dim=64, azim_sigma_deg=10.0, elev_sigma_deg=2.0, range_sigma_m=1.5)
    pulses = audio.poll(list(({"id": 7, "azimuth_deg": 0.0, "elevation_deg": 0.0, "range_m": 5.0, "label": "bark"},)), timestamp=1.0)
    _, cov = pulses[0].to_world_coords_and_cov()
    # При азимуте 0 (вдоль оси Z) дуга ошибки идёт по X (r * sigma_az ~ 0.87м -> var ~ 0.76), а по Y мала!
    assert cov[0, 0] > cov[1, 1] * 10.0 and cov[2, 2] > 1.5, f"Неверная форма сферической ковариации: {np.diag(cov)}"

    # 2. Байесовский SPRT + opportunity_misses (редкий закон не умирает от времени; шумный миф развенчивается)
    rare_law = HypothesisEvidence()
    assert rare_law.observe_support(0.95) == "QUARANTINE"
    assert rare_law.observe_support(0.95) == "CONFIRMED"
    assert rare_law.opportunity_misses == 0

    noisy_myth = HypothesisEvidence()
    # Слабый слепой глюк (weight=0.1) не убивает гипотезу сразу
    st_weak = noisy_myth.observe_opportunity_miss(weight=0.10)
    assert st_weak != "DEBUNKED"
    # Серия уверенных опровержений развенчивает миф
    for _ in range(4):
        st_final = noisy_myth.observe_opportunity_miss(weight=0.95)
    assert st_final == "DEBUNKED"

    # 3. Сквозной такт RightHemisphere (слух + предвидение + мысленный холст + MCP JSON-RPC)
    brain = RightHemisphere(memory_path=":memory:", vector_dim=64)
    res_aud = brain.step(pulses)
    assert res_aud["active_objects"] == 1

    # Снаряд по прямой -> спинной рефлекс
    threat = SensoryPulse(
        source_type_id=4, external_ref=55, timestamp=2.0,
        coords=np.array(list((0.0, 0.2, 2.8)), dtype=np.float32),
        velocity=np.array(list((0.0, 0.0, -14.0)), dtype=np.float32),
        uncertainty=PolarUncertainty(mode="cartesian", sigma=(0.05, 0.05, 0.12)),
        name="ball",
    )
    res_rx = brain.step(list((threat,)))
    assert res_rx["decision"]["mode"] in ("SPINAL_REFLEX", "PREVENTIVE_DODGE")

    # 4. Проверка JSON-RPC MCP-сервера
    srv = HVWEMCPServer(memory_path=":memory:", vector_dim=64)
    init_r = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_r["result"]["serverInfo"]["version"] == __version__
    sim_r = srv.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {
            "name": "hvwe_imagine_3d",
            "arguments": {
                "objects": list((
                    {"name": "table", "pos": list((0.0, 0.4, 0.0)), "size": list((1.0, 0.8, 1.0)), "static": True},
                    {"name": "cup", "pos": list((0.42, 0.9, 0.0)), "size": list((0.1, 0.1, 0.1)), "on_top_of": "table"},
                )),
                "actions": list(({"do": "push", "target": "cup", "vel": list((2.0, 0.0, 0.0))},)),
                "duration_sec": 0.5,
            },
        },
    })
    payload = json.loads(sim_r["result"]["content"][0]["text"])
    assert any(e["event"] == "FELL_FROM_SUPPORT" for e in payload["events"])


    # 5. Проверка v5.3: props, L1/L2 дистилляция + SPRT, LOD раскрытие/схлопывание и CallosumBus
    target_iid = [i for i in brain.core.instances if i != brain.self_id][0]
    bp = brain.core.blueprints[brain.core.instances[target_iid].blueprint_id]
    brain.loop.laws.distill_l1_l2(bp, state_code=1, quick_action="STOP_RED", deep_payload={"info": "traffic_light_spec"}, from_book=True)
    assert bp.l1_actions[1]["status"] == 1
    assert brain.loop.laws.verify_l1_action(bp, 1, succeeded=True) == "QUARANTINE"
    assert brain.loop.laws.verify_l1_action(bp, 1, succeeded=True) == "CONFIRMED"
    assert bp.l1_actions[1]["status"] == 2
    assert brain.loop.laws.fetch_l2(bp)["info"] == "traffic_light_spec"

    bp.part_schema = [{"role": "head", "offset": (0.0, 0.7, 0.0)}, {"role": "hand", "offset": (0.4, 0.2, 0.0)}]
    parts = brain.core.expand_lod(target_iid)
    assert len(parts) == 2 and brain.core.instances[target_iid].lod_expanded is True
    assert brain.core.collapse_lod(target_iid) == 2 and brain.core.instances[target_iid].lod_expanded is False

    msgs = brain.callosum.poll_for_llm(current_tick=brain.tick)
    assert any(m.priority == 1 for m in msgs), "Ожидалось P1_INTERRUPT сообщение от рефлекса!"


    # 6. Проверка v6.1: чистый HabitCompiler, векторные якоря состояний (без L2-текстов) и пробой UNHANDLED_OBJECT_STATE
    from hvwe_adapters.habit_compiler import HabitCompiler
    sig_p = SensoryPulse(4, 777, 3.0, np.array([0.0, 0.2, 1.4], dtype=np.float32),
                         props=np.array([0.1, 0.9, 0.1, 0.9, 0.2, 0.1, 0.0, 1.0], dtype=np.float32))
    brain.step([sig_p])
    stove_iid = brain.core.ext_refs[(4, 777)]
    stove_bp = brain.core.instances[stove_iid].blueprint_id

    # Компилируем быстрые привычки по цветовым векторам + проверяем тепловое VETO
    HabitCompiler.compile_patch(
        brain, stove_bp,
        base_props={"hardness": 0.9, "thermal": 0.92},
        states=[
            {"state_code": 10, "when": {"r": 0.95, "g": 0.10, "b": 0.10}, "action": "BRAKE_STOP", "urgent": True},
            {"state_code": 12, "when": {"r": 0.10, "g": 0.95, "b": 0.10}, "action": "PROCEED", "urgent": False},
        ],
    )
    veto_res = brain.filter_command(target_id=stove_iid, urgency=0.4)
    assert veto_res.get("veto") is True, f"Ожидалось тепловое VETO: {veto_res}"

    # Кадр A: красный вектор (0.92, 0.12, 0.10) -> мгновенно срабатывает state 10 BRAKE_STOP (P1_INTERRUPT)
    r1 = brain.step([SensoryPulse(4, 777, 3.1, np.array([0.0, 0.2, 3.5], np.float32),
                                  props=np.array([0.92, 0.12, 0.10, 0.9, 0.2, 0.1, 0.0, 1.0], np.float32))])
    assert r1["instant_l1"].get(stove_iid) == "BRAKE_STOP"

    # Кадр B: объект погас / незнакомый синий вектор (0.05, 0.05, 0.85) -> выпадает из радиусов якорей -> P2 UNHANDLED_OBJECT_STATE!
    brain.callosum.poll_for_llm(brain.tick)
    r2 = brain.step([SensoryPulse(4, 777, 3.2, np.array([0.0, 0.2, 3.5], np.float32),
                                  props=np.array([0.05, 0.05, 0.85, 0.9, 0.2, 0.1, 0.0, 1.0], np.float32))])
    assert stove_iid not in r2["instant_l1"]
    p2_msgs = brain.callosum.poll_for_llm(brain.tick)
    assert any(m.kind == "UNHANDLED_OBJECT_STATE" and m.priority == 2 for m in p2_msgs)


    # Проверка автоматического пробуждения Уровня 2 (LOD) вблизи (< 2.5 м) и схлопывания вдали (> 4.0 м)
    cur_iid = brain.core.ext_refs[(4, 777)]
    cur_bp = brain.core.instances[cur_iid].blueprint_id
    HabitCompiler.compile_patch(brain, cur_bp, l2_structure={"parts": [
        {"role": "top", "offset": [0, 0.05, 0]}, {"role": "bot", "offset": [0, -0.05, 0]}
    ]})
    for _k, _z in enumerate((2.0, 1.4, 1.1, 1.0), start=1):
        brain.step([SensoryPulse(4, 777, 3.3 + 0.05 * _k, np.array([0.0, 0.1, _z], np.float32), frame_id="ego")])
    cur_iid = brain.core.ext_refs[(4, 777)]
    assert brain.core.instances[cur_iid].lod_expanded is True and len(brain.core.instances[cur_iid].children_ids) == 2, (
        f"LOD failed: dist={np.linalg.norm(brain.core.instances[cur_iid].coords - brain.core.instances[brain.self_id].coords)}, "
        f"bp_parts={len(brain.core.blueprints[brain.core.instances[cur_iid].blueprint_id].part_schema)}"
    )
    for _k, _z in enumerate((3.2, 4.4, 4.9, 5.2), start=1):
        brain.step([SensoryPulse(4, 777, 3.6 + 0.05 * _k, np.array([0.0, 0.1, _z], np.float32), frame_id="ego")])
    cur_iid = brain.core.ext_refs[(4, 777)]
    assert brain.core.instances[cur_iid].lod_expanded is False and len(brain.core.instances[cur_iid].children_ids) == 0

    # Проверка 3-сигма отщепления нового прототипа (8 спокойных наблюдений -> 1 резкая физическая аномалия!)
    for _ in range(9):
        assert brain.core.observe_prediction_error_and_fork(stove_iid, 0.05) is None
    forked_id = brain.core.observe_prediction_error_and_fork(stove_iid, 2.50)
    assert forked_id is not None and brain.core.blueprints[forked_id].parent_bp_id == stove_bp

    # Проверка Replay-сна (гиппокампальная калибровка трения)
    brain.ctrl.foresight.episodic_memory.append({"bp_id": forked_id, "vel_before": (4.0, 0.0, 0.0), "actual_vel": (3.8, 0.0, 0.0)})
    slp = brain.sleep_consolidate()
    assert slp["replay"]["replayed_clips"] >= 1 and slp["replay"]["calibrated_laws"] >= 1

    # Проверка детектора монтажной склейки SCENE_CUT
    brain.step([SensoryPulse(4, 801, 4.0, np.array([1.0, 0.0, 3.0], np.float32)),
                SensoryPulse(4, 802, 4.0, np.array([2.0, 0.0, 3.0], np.float32)),
                SensoryPulse(4, 803, 4.0, np.array([3.0, 0.0, 3.0], np.float32))])
    cut_step = brain.step([SensoryPulse(4, 999, 5.0, np.array([-1.0, 0.0, 5.0], np.float32))])
    assert cut_step["scene_cut"] is True and brain.current_space_id >= 2


    # Проверка 3D-поворота частей по вектору курса: при движении строго вдоль +X оффсет (0, 0, 1) обязан повернуться в (+1, 0, 0)!
    rot_v = brain.core.rotate_offset_by_velocity(np.array([0.0, 0.0, 1.0], np.float32), np.array([3.0, 0.0, 0.0], np.float32))
    assert abs(float(rot_v[0]) - 1.0) < 1e-4 and abs(float(rot_v[2])) < 1e-4


    # Проверка v6.4: мысленный эксперимент LLM поверх живой текущей 3D-сцены (imagine_current)
    b_im = RightHemisphere(memory_path=":memory:", vector_dim=16)
    b_im.step([
        SensoryPulse(4, 1, 0.1, np.array([0.0, 0.4, 2.0], np.float32), half_extents=np.array([0.5, 0.4, 0.5], np.float32), mass=50.0),
        SensoryPulse(4, 2, 0.1, np.array([0.42, 0.85, 2.0], np.float32), half_extents=np.array([0.05, 0.05, 0.05], np.float32), mass=0.4),
    ])
    t_iid, cup_iid = b_im.core.ext_refs[(4, 1)], b_im.core.ext_refs[(4, 2)]
    b_im.loop.laws.register_law_hypothesis("break_speed", np.array([2.0], np.float32), scope=("bp", b_im.core.instances[cup_iid].blueprint_id), from_book=False)
    res_bad = b_im.imagine_current([{"do": "push", "target": f"#{cup_iid}", "vel": [2.0, 0.0, 0.0]}], duration_sec=0.85)
    assert any(e["event"] == "SHATTERED" for e in res_bad["events"]), f"Ожидался раскол кружки в воображении: {res_bad}"
    # Убеждаемся, что в РЕАЛЬНОЙ сцене кружка осталась целой на месте X=0.42!
    assert abs(float(b_im.core.instances[cup_iid].coords[0]) - 0.42) < 1e-3
    assert RightHemisphere.get_imagination_tool_schema()["function"]["name"] == "run_mental_experiment"
    b_im.close()

    mat_res = brain.solve_container_packing((1.05, 0.75, 1.25), [
        {'name': 'cabinet', 'size': [0.95, 0.68, 1.15], 'inner_cavity': [0.88, 0.60, 1.05]},
        {'name': 'stand',   'size': [0.55, 0.50, 0.60]},
    ])
    assert mat_res['fits_all'] is True and mat_res.get('used_nesting') is True
    _hg = np.zeros((11, 12, 11), dtype=np.uint8)
    _hg[:, 7, :] = 1; _hg[3:8, 7, 5] = 0
    _hg[:, 1, :] = 1; _hg[5, 1, 3:8] = 0
    _pc = np.ones((5, 2, 1), dtype=np.uint8)
    _as = brain.solve_complex_assembly(_hg, _pc, start_pos=(3, 9, 5), goal_pos=(5, 1, 3))
    assert _as['assemblable'] is True and _as['rotations_required'] >= 1
    _soft = brain.solve_container_packing((0.30, 0.50, 0.60), [{'name': 'bag', 'size': [0.40, 0.45, 0.55], 'hardness': 0.10}])
    _hard = brain.solve_container_packing((0.30, 0.50, 0.60), [{'name': 'box', 'size': [0.40, 0.45, 0.55], 'hardness': 0.95}])
    assert _soft['fits_all'] is True and _hard['fits_all'] is False
    _b7 = RightHemisphere(memory_path=':memory:', vector_dim=16)
    _b7.step([SensoryPulse(4, 50, 0.1, np.array([0.55, 0.5, 0.55], np.float32), half_extents=np.array([0.2, 0.5, 0.2], np.float32))])
    _hng = _b7.simulate_door_or_hinge((0.0, 0.5, 0.0), length=0.90, start_deg=0.0, target_deg=90.0)
    assert _hng['full_open'] is False and 15.0 < _hng['max_angle_deg'] < 60.0
    assert _b7.plan_safe_detour((1.2, 1.2), (0.0, 0.0))['direct_clear'] is False
    assert _b7.check_spill_risk((0.0,0.0,0.0), (1.5,0.0,0.0), dt=0.05, fill_ratio=0.90)['spilled'] is True
    _ea = np.zeros(16, np.float32); _ea[0] = 1.0
    _eb = np.zeros(16, np.float32); _eb[5] = 1.0
    _b7.reset_working_scene(new_space_id=1)
    _b7.step([SensoryPulse(4, 1, 0.2, np.array([1,0,2], np.float32), essence_vector=_ea), SensoryPulse(4, 2, 0.2, np.array([2,0,2], np.float32), essence_vector=_ea)])
    _b7.step([SensoryPulse(4, 9, 0.3, np.array([-1,0,3], np.float32), essence_vector=_eb), SensoryPulse(4, 8, 0.3, np.array([-2,0,3], np.float32), essence_vector=_eb)])
    _sid_b = _b7.current_space_id
    _b7.step([SensoryPulse(4, 11, 0.4, np.array([1,0,2], np.float32), essence_vector=_ea)])
    assert _b7.current_space_id == 1 and _b7.hippocampus.find_room_route(_sid_b, 1) == [_sid_b, 1]
    _b7.close()
    _b71 = RightHemisphere(memory_path=':memory:', vector_dim=16, dt=0.05)
    _e71 = np.zeros(16, np.float32); _e71[0] = 1.0
    _b71.step([SensoryPulse(4, 1, 0.05, np.array([0.0, 0.3, 5.0], np.float32), velocity=np.array([0.5, 0.0, 0.0], np.float32), essence_vector=_e71)])
    assert _b71.predict_blind_step(dt=0.05, pixel_diff_score=0.02)['mode'] == 'VECTOR_EXTRAPOLATED'
    _b71.step([SensoryPulse(4, 9, 0.15, np.array([0.0, 0.3, 0.8], np.float32), velocity=np.array([0.0, 0.0, -5.0], np.float32), essence_vector=_e71)])
    _wk = _b71.predict_blind_step(dt=0.05, pixel_diff_score=0.01)
    assert _wk['mode'] == 'WAKE_EYES_REQUIRED' and _wk.get('reason') == 'ADRENALINE_FULL_FPS'
    _b71.close()
    # Проверка v7.2-sympathetic: 1000 Гц контур + разворот корпуса в профиль на 160 км/ч
    _bs = RightHemisphere(memory_path=':memory:', vector_dim=16, dt=0.05)
    _es = np.zeros(16, np.float32); _es[0] = 1.0
    _bs.step([SensoryPulse(4, 100, 0.05, np.array([0.0, 0.3, 3.0], np.float32), velocity=np.array([0.0, 0.0, -44.44], np.float32), essence_vector=_es)])
    _tid = _bs.core.ext_refs[(4, 100)]
    _hr = _bs.step_hyper_reflex(_tid, dt=0.001, roi_shift_xz=(0.0, -0.04444))
    assert _hr['mode'] == 'SYMPATHETIC_HYPER_REFLEX' and _hr['turn_profile_90deg'] is True
    _bs.close()
    brain.close()
    srv.brain.close()
    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"status": "PASS", "version": __version__, "elapsed_ms": elapsed}

if __name__ == "__main__":
    print(json.dumps(run_self_tests(), ensure_ascii=False))
