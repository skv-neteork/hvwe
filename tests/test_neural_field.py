import numpy as np
from hvwe import RightHemisphere, SensoryPulse
from hvwe.experimental.neural_field import OUT_HAZARD

def _pulse(ref, name, pos, vel=(0.0, 0.0, 0.0), he=(0.25, 0.4, 0.25), is_agent=False):
    return SensoryPulse(
        source_type_id=4, external_ref=ref, timestamp=0.0,
        coords=np.array(pos, dtype=np.float32),
        velocity=np.array(vel, dtype=np.float32),
        confidence=0.95, half_extents=np.array(he, dtype=np.float32),
        name=name, is_agent=is_agent,
    )

def test_spirit_near_fire_generalizes_and_vetoes():
    brain = RightHemisphere()
    brain.neural_field.set_concept_features("ethanol_bottle", {"liquid": 0.9, "volatile": 0.8, "flammable": 0.9})
    brain.neural_field.set_concept_features("candle_flame", {"thermal": 0.95})

    assert brain.step([_pulse(10, "ethanol_bottle", [0.5, 0.2, 1.0]), _pulse(20, "candle_flame", [5.0, 0.2, 1.0])])["neural_field"]["hazards"] == []
    out_near = brain.step([_pulse(10, "ethanol_bottle", [1.0, 0.2, 1.0]), _pulse(20, "candle_flame", [1.35, 0.2, 1.0])])
    assert len(out_near["neural_field"]["hazards"]) == 1
    veto = brain.filter_command(target_id=brain.core.ext_refs[(4, 10)], urgency=0.6)
    assert veto["veto"] is True and veto["mode"] == "RESONANCE_PAIR_VETO"
    brain.close()

def test_top_down_quarantine_sprt_and_bottom_up_forgetting():
    brain = RightHemisphere()
    nf = brain.neural_field
    bad = nf.teach_rule_top_down("elastic", "agent", outcome=OUT_HAZARD, weight=1.2)
    for _ in range(6):
        v = nf.verify_top_down_rule(bad, happened=False)
        if v == "DEBUNKED":
            break
    assert v == "DEBUNKED" and nf.W_quarantine[3, 11, OUT_HAZARD] == 0.0

    nf.set_concept_features("rx", {"col_18": 0.95})
    nf.set_concept_features("cy", {"col_19": 0.95})
    nf.set_concept_features("rx_analog", {"col_18": 0.90})
    brain.step([_pulse(1, "rx", [0.0, 0.2, 1.0]), _pulse(2, "cy", [0.25, 0.2, 1.0])])
    ix, iy = brain.core.ext_refs[(4, 1)], brain.core.ext_refs[(4, 2)]

    # Случайный шум забывается во сне
    nf.learn_hebbian_bottom_up(ix, iy, outcome=OUT_HAZARD, strength=0.35, k_consolidate=3)
    brain.sleep_consolidate(); brain.sleep_consolidate()
    assert nf.W_episodic[18, 19, OUT_HAZARD] == 0.0

    # Сильный реальный опыт закрепляется и переносится на аналог
    brain.step([_pulse(1, 'rx', [0.0, 0.2, 1.0]), _pulse(2, 'cy', [0.25, 0.2, 1.0])])
    ix, iy = brain.core.ext_refs[(4, 1)], brain.core.ext_refs[(4, 2)]
    nf.learn_hebbian_bottom_up(ix, iy, outcome=OUT_HAZARD, strength=1.15)
    brain.sleep_consolidate()
    brain.reset_working_scene()
    out = brain.step([_pulse(3, "rx_analog", [2.0, 0.2, 2.0]), _pulse(4, "cy", [2.25, 0.2, 2.0])])
    assert len(out["neural_field"]["hazards"]) == 1
    brain.close()

def test_ram_streaming_lod1_for_background_vs_lod2_for_important_in_radius():
    """На улице рядом (1.2 м) стоят фоновая машина и нужный рабочий стол:
    машина остаётся на Уровне 1 (только габарит, 0 деталей в ОЗУ), а важный предмет в радиусе прогружен до Уровня 2 (с деталями).
    При отходе от важного предмета за радиус -> детали выгружаются из ОЗУ!"""
    brain = RightHemisphere()
    parts = [
        {"name": "p1", "offset": [0.1, 0.0, 0.0], "half_extents": [0.1, 0.1, 0.1], "mass_ratio": 0.5},
        {"name": "p2", "offset": [-0.1, 0.0, 0.0], "half_extents": [0.1, 0.1, 0.1], "mass_ratio": 0.5},
    ]
    brain.step([
        _pulse(100, "parked_car", [1.5, 0.7, 0.0], he=(1.0, 0.7, 2.0)),
        _pulse(200, "my_workbench", [0.0, 0.4, 1.2], he=(0.5, 0.4, 0.4)),
    ])
    car_iid = brain.core.ext_refs[(4, 100)]
    bench_iid = brain.core.ext_refs[(4, 200)]
    for iid in (car_iid, bench_iid):
        bp = brain.core.blueprints[brain.core.instances[iid].blueprint_id]
        bp.evidence = 90.0
        bp.part_schema = list(parts)

    # Помечаем только верстак как важный предмет нашей комнаты
    brain.mark_important(iid=bench_iid)
    for _ in range(10):
        out = brain.step([
            _pulse(100, "parked_car", [1.5, 0.7, 0.0], he=(1.0, 0.7, 2.0)),
            _pulse(200, "my_workbench", [0.0, 0.4, 1.2], he=(0.5, 0.4, 0.4)),
        ])

    # Фоновая машина рядом (1.5 м), но она НЕ важна -> Уровень 1 (не врезаться), 0 дочерних частей в ОЗУ!
    assert out["lod_levels"][car_iid] == 1
    assert brain.core.instances[car_iid].lod_expanded is False
    # Важный верстак в радиусе (1.2 м) -> Уровень 2, детали прогружены в ОЗУ!
    assert out["lod_levels"][bench_iid] == 2
    assert brain.core.instances[bench_iid].lod_expanded is True

    # Робот ушёл от верстака на 6 метров -> детали верстака автоматически выгружены из ОЗУ (переведён на Уровень 1)
    for _ in range(3):
        out_far = brain.step([
            _pulse(100, "parked_car", [1.5, 0.7, 0.0], he=(1.0, 0.7, 2.0)),
            _pulse(200, "my_workbench", [0.0, 0.4, 6.0], he=(0.5, 0.4, 0.4)),
        ])
    assert out_far["lod_levels"][bench_iid] == 1
    assert brain.core.instances[bench_iid].lod_expanded is False
    brain.close()
