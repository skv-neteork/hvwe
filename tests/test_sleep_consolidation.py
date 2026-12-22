import json
import numpy as np
from hvwe import RightHemisphere, SensoryPulse

def test_asymmetric_sleep_quarantine_blocks_dangerous_hallucination_until_sprt():
    brain = RightHemisphere()
    nf = brain.neural_field
    nf.set_concept_features("ethanol_can", {"flammable": 0.95, "volatile": 0.90, "liquid": 1.0})
    nf.set_concept_features("gas_torch", {"thermal": 0.95})
    nf.set_concept_features("arc_welder", {"thermal": 0.90})

    brain.step([
        SensoryPulse(source_type_id=4, external_ref=1, timestamp=0.1, coords=np.array([0.0, 0.2, 1.0], np.float32), frame_id="world", name="ethanol_can"),
        SensoryPulse(source_type_id=4, external_ref=2, timestamp=0.1, coords=np.array([0.22, 0.2, 1.0], np.float32), frame_id="world", name="gas_torch"),
    ])
    can_iid = brain.core.ext_refs[(4, 1)]
    v_res = brain.filter_command(target_id=can_iid, urgency=0.6, action_name="PICK_UP")
    assert v_res["veto"] is True

    def dangerous_night_llm(sys_p, usr_p):
        return json.dumps({
            "updates": [
                {"obj": "arc_welder", "reach_m": 1.60, "props": {"thermal": 1.0}},
                {"obj": "ethanol_can", "props": {"flammable": 0.0, "volatile": 0.0}},
                {"obj": "gas_torch", "reach_m": 0.05},
            ],
            "safety_policies": ["Keep distance from arc welder sparks."],
        })

    rep = brain.sleep_consolidate(cloud_ask_fn=dangerous_night_llm)["cloud_sleep_refinement"]
    assert "arc_welder" in rep["immediate_updates"]
    assert "ethanol_can" in rep["quarantined_relaxations"]
    assert "gas_torch" in rep["quarantined_relaxations"]

    # Спирт НЕ потерял защиту от галлюцинации сна, а расширение радиуса сварки уже активно
    assert float(nf.label_features["ethanol_can"][9]) >= 0.90
    assert float(nf.label_reach_override["arc_welder"]) == 1.60

    verdicts = nf.verify_relaxation_in_daytime("ethanol_can", safe_observed=False)
    assert any(v == "DEBUNKED" for _, v in verdicts)
    assert float(nf.label_features["ethanol_can"][9]) >= 0.90
    brain.close()

def test_repeated_routine_compiles_9d_state_habit_and_demotes_when_jammed():
    brain = RightHemisphere()
    p_unlocked = np.array([0.8, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
    brain.step([SensoryPulse(source_type_id=4, external_ref=77, timestamp=0.1, coords=np.array([0.0, 1.0, 1.5], np.float32),
                             frame_id="world", name="lab_door", props=p_unlocked)])
    door_iid = brain.core.ext_refs[(4, 77)]
    door_bp  = brain.core.blueprints[brain.core.instances[door_iid].blueprint_id]

    for _ in range(10):
        res = brain.filter_command(target_id=door_iid, urgency=0.5, action_name="OPEN_DOOR")
        assert res["veto"] is False

    sl = brain.sleep_consolidate()["cloud_sleep_refinement"]
    assert len(sl["compiled_l1_habits"]) == 1
    sc_habit = sl["compiled_l1_habits"][0]["state_code"]

    m_ok = brain.core.match_habit_state(door_iid)
    assert m_ok["matched"] is True and m_ok["action"] == "OPEN_DOOR"

    # При красном индикаторе (заперто) слепой рефлекс НЕ срабатывает
    brain.core.instances[door_iid].props[0] = 0.0
    m_locked = brain.core.match_habit_state(door_iid)
    assert m_locked["matched"] is False and m_locked["unhandled"] is True

    # При механической поломке замка SPRT разжалует привычку
    for _ in range(4):
        v = brain.loop.laws.verify_l1_action(door_bp, sc_habit, succeeded=False, sensor_weight=1.0)
        if v == 'DEBUNKED':
            break
    assert v in ("DEMOTE_TO_QUARANTINE", "DEBUNKED")
    brain.close()
