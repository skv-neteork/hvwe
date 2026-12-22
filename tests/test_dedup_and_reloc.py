"""Unit & integration tests for cross-class 3D deduplication and two-visit Sim(3) relocalization."""
from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
for p in (_ROOT, _SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from hvwe.anomaly_gate import (
    FamiliarSceneMonitor,
    aabb_iou_3d,
    deduplicate_objects_3d,
    is_same_3d_object,
)
from hvwe.sdk import RightHemisphere, SensoryPulse
from run_two_visit_reloc import (
    compare_two_visits_hvwe,
    estimate_sim3_ransac,
    umeyama_sim3,
)


def test_cross_class_3d_dedup_helpers():
    # Identical 3D boxes with different labels -> IoU = 1.0, merged into higher obs_count label
    assert abs(aabb_iou_3d([0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]) - 1.0) < 1e-6
    assert aabb_iou_3d([0, 0, 0], [0.2, 0.2, 0.2], [2, 0, 0], [0.2, 0.2, 0.2]) == 0.0

    raw = [
        {"id": 1, "label": "cabinet", "xyz": [0.13, -0.03, 0.85], "size": [0.08, 0.12, 0.09], "obs_count": 24, "conf": 0.55},
        {"id": 2, "label": "shelf", "xyz": [0.132, -0.029, 0.854], "size": [0.08, 0.115, 0.18], "obs_count": 17, "conf": 0.52},
        {"id": 3, "label": "chair", "xyz": [-0.30, -0.20, 0.56], "size": [0.13, 0.17, 0.17], "obs_count": 16, "conf": 0.91},
    ]
    dedup = deduplicate_objects_3d(raw, dist_thresh=0.075, iou_thresh=0.25)
    assert len(dedup) == 2
    labels = {o["label"]: o for o in dedup}
    assert "cabinet" in labels and "chair" in labels
    assert "shelf" in labels["cabinet"]["alt_labels"]
    assert labels["cabinet"]["obs_count"] == 41


def test_cross_class_3d_dedup_in_familiar_scene_monitor():
    baseline = [
        {"id": 1, "label": "table", "xyz": [0.0, 0.0, 1.5], "size": [0.8, 0.7, 0.6], "obs_count": 10},
        {"id": 2, "label": "cabinet", "xyz": [1.5, 0.2, 2.0], "size": [0.6, 1.2, 0.5], "obs_count": 10},
    ]
    brain = RightHemisphere(dt=0.5)
    mon = FamiliarSceneMonitor.from_scene_extent(scene_extent=4.0, confirm_k=2, window_m=3, cooldown_ticks=12)
    mon.load_baseline(baseline)

    # Ticks 1..2: detector emits a "shelf" at the exact 3D location of baseline "cabinet" (ref 1001)
    # -> MUST be suppressed by cross-class 3D dedup (0 NEW_OBJECT alerts)
    for tick in (1, 2):
        pulses = [
            SensoryPulse(4, 1, tick * 0.5, np.array([0.0, 0.0, 1.5], np.float32), half_extents=np.array([0.4, 0.35, 0.3], np.float32), name="table"),
            SensoryPulse(4, 2, tick * 0.5, np.array([1.5, 0.2, 2.0], np.float32), half_extents=np.array([0.3, 0.6, 0.25], np.float32), name="cabinet"),
            SensoryPulse(4, 1001, tick * 0.5, np.array([1.52, 0.19, 2.01], np.float32), half_extents=np.array([0.3, 0.6, 0.25], np.float32), name="shelf"),
        ]
        res = brain.step(pulses)
        out = mon.observe_step(brain, res, pulses, tick=tick)
        assert not out["llm_triggered"], f"False alert on renamed static object: {out['llm_delta']}"
    assert mon.dedup_merges >= 2
    assert "shelf" in mon.baseline[2]["alt_labels"]

    # Ticks 3..4: truly NEW object ("microwave") appears far away at [-1.2, 0.1, 1.0] -> MUST trigger NEW_OBJECT
    triggered = []
    for tick in (3, 4):
        pulses = [
            SensoryPulse(4, 1002, tick * 0.5, np.array([-1.2, 0.1, 1.0], np.float32), half_extents=np.array([0.2, 0.15, 0.15], np.float32), name="microwave"),
        ]
        res = brain.step(pulses)
        out = mon.observe_step(brain, res, pulses, tick=tick)
        if out["llm_triggered"]:
            triggered.append(out["llm_delta"])
    assert len(triggered) == 1
    assert triggered[0]["deltas"][0]["kind"] == "NEW_OBJECT"
    assert triggered[0]["deltas"][0]["label"] == "microwave"

    # Ticks 5..6: detector flips label of that SAME discovered microwave to "tv" (new ref 1003, 5 cm away)
    # -> MUST be merged into discovered microwave, NOT emit a second NEW_OBJECT!
    for tick in (5, 6):
        pulses = [
            SensoryPulse(4, 1003, tick * 0.5, np.array([-1.18, 0.08, 1.02], np.float32), half_extents=np.array([0.2, 0.15, 0.15], np.float32), name="tv"),
        ]
        res = brain.step(pulses)
        out = mon.observe_step(brain, res, pulses, tick=tick)
        assert not out["llm_triggered"], f"False NEW_OBJECT on microwave->tv flip: {out['llm_delta']}"
    assert "tv" in mon.discovered[1002]["alt_labels"]


def _rot_matrix_3d(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)
    return Ry @ Rx @ Rz


def test_two_visit_sim3_relocalization_with_moved_new_missing_and_renamed():
    rng = np.random.default_rng(123)

    # Visit 1: 7-object room (extent ~ 4.0 m)
    v1_objs = [
        {"id": 1, "label": "bed", "xyz": [-1.5, 0.3, 2.2], "size": [1.4, 0.6, 1.9], "obs_count": 20, "conf": 0.9},
        {"id": 2, "label": "desk", "xyz": [1.3, 0.4, 1.8], "size": [1.1, 0.75, 0.6], "obs_count": 18, "conf": 0.85},
        {"id": 3, "label": "cabinet", "xyz": [1.6, 0.9, -0.6], "size": [0.5, 1.4, 0.8], "obs_count": 16, "conf": 0.8},
        {"id": 4, "label": "sofa", "xyz": [-1.4, 0.4, -1.1], "size": [1.6, 0.8, 0.9], "obs_count": 15, "conf": 0.88},
        {"id": 5, "label": "trash can", "xyz": [0.2, 0.2, -1.6], "size": [0.3, 0.45, 0.3], "obs_count": 10, "conf": 0.75},
        {"id": 6, "label": "chair", "xyz": [-0.3, 0.4, 0.8], "size": [0.55, 0.85, 0.55], "obs_count": 14, "conf": 0.92},
        {"id": 7, "label": "lamp", "xyz": [1.5, 1.1, 0.7], "size": [0.3, 0.6, 0.3], "obs_count": 9, "conf": 0.78},
    ]

    # True world-space changes in Visit 2:
    # - chair moved by [+0.95, 0.0, -0.45] (~1.05 m)
    # - cabinet renamed by detector to "shelf" at the SAME 3D spot (must be suppressed!)
    # - new "backpack" added at [-0.1, 0.25, -0.2]
    # - "lamp" removed (missing!)
    chair_shift = np.array([0.95, 0.0, -0.45], dtype=np.float64)
    v2_world_objs = [
        {"id": 1, "label": "bed", "xyz": (np.array([-1.5, 0.3, 2.2]) + rng.normal(0, 0.015, 3)).tolist(), "size": [1.4, 0.6, 1.9], "obs_count": 19, "conf": 0.9},
        {"id": 2, "label": "desk", "xyz": (np.array([1.3, 0.4, 1.8]) + rng.normal(0, 0.015, 3)).tolist(), "size": [1.1, 0.75, 0.6], "obs_count": 17, "conf": 0.84},
        {"id": 3, "label": "shelf", "xyz": (np.array([1.6, 0.9, -0.6]) + rng.normal(0, 0.015, 3)).tolist(), "size": [0.5, 1.4, 0.8], "obs_count": 15, "conf": 0.79},
        {"id": 4, "label": "sofa", "xyz": (np.array([-1.4, 0.4, -1.1]) + rng.normal(0, 0.015, 3)).tolist(), "size": [1.6, 0.8, 0.9], "obs_count": 14, "conf": 0.87},
        {"id": 5, "label": "trash can", "xyz": (np.array([0.2, 0.2, -1.6]) + rng.normal(0, 0.015, 3)).tolist(), "size": [0.3, 0.45, 0.3], "obs_count": 11, "conf": 0.76},
        {"id": 6, "label": "chair", "xyz": (np.array([-0.3, 0.4, 0.8]) + chair_shift).tolist(), "size": [0.55, 0.85, 0.55], "obs_count": 13, "conf": 0.91},
        {"id": 7, "label": "backpack", "xyz": [-0.1, 0.25, -0.2], "size": [0.35, 0.45, 0.25], "obs_count": 8, "conf": 0.82},
    ]

    # Put Visit 2 into an arbitrary unaligned Sim(3) frame:
    # We want visit2 -> visit1 transform to have scale=1.45, R=Rot(120°, 8°, -5°), t=[2.3, -0.7, -1.8]
    # So p_v2 = (R.T @ (p_world - t)) / scale
    true_scale = 1.45
    true_R = _rot_matrix_3d(yaw_deg=120.0, pitch_deg=8.0, roll_deg=-5.0)
    true_t = np.array([2.3, -0.7, -1.8], dtype=np.float64)

    def _to_v2_frame(p_w: Sequence[float]) -> list[float]:
        p = np.asarray(p_w, dtype=np.float64)
        return ((true_R.T @ (p - true_t)) / true_scale).tolist()

    v2_raw_objs = []
    for o in v2_world_objs:
        co = dict(o)
        co["xyz"] = _to_v2_frame(o["xyz"])
        co["size"] = (np.asarray(o["size"], dtype=np.float64) / true_scale).tolist()
        v2_raw_objs.append(co)

    # Synthesize 4 frames of aligned observations in v2 raw frame to test per-frame replay too
    v2_obs = []
    for fi in range(4):
        for o in v2_raw_objs:
            v2_obs.append({
                "frame_idx": fi,
                "label": o["label"],
                "conf": o["conf"],
                "center": o["xyz"],
                "size": o["size"],
            })

    sg1 = {
        "stats": {"scene_extent": 4.0},
        "camera_centers_xyz": [[0.0, 1.2, 0.0], [0.2, 1.2, 0.3]],
        "objects": v1_objs,
    }
    sg2 = {
        "stats": {"scene_extent": 4.0 / true_scale},
        "camera_centers_xyz": [_to_v2_frame([0.1, 1.2, -0.1]), _to_v2_frame([0.3, 1.2, 0.2])],
        "objects": v2_raw_objs,
        "observations": v2_obs,
    }

    with tempfile.TemporaryDirectory() as tmpd:
        out_png = os.path.join(tmpd, "two_visit_comparison.png")
        rep = compare_two_visits_hvwe(sg1=sg1, sg2=sg2, out_png_path=out_png)
        assert os.path.isfile(out_png) and os.path.getsize(out_png) > 5000

    al = rep["alignment"]
    assert abs(al["scale"] - true_scale) < 0.03, f"Scale mismatch: {al['scale']} vs {true_scale}"
    R_est = np.asarray(al["R"], dtype=np.float64)
    rot_err_deg = math.degrees(math.acos(np.clip((np.trace(R_est.T @ true_R) - 1.0) / 2.0, -1.0, 1.0)))
    assert rot_err_deg < 2.0, f"Rotation error too high: {rot_err_deg:.2f} deg"
    assert al["inlier_count"] == 5, f"Expected 5 static inliers (incl. renamed cabinet->shelf), got {al['inlier_count']}"
    assert al["inlier_rmse"] < 0.05

    deltas = rep["llm_delta"]["deltas"]
    by_kind = {}
    for d in deltas:
        by_kind.setdefault(d["kind"], []).append(d)

    # 1. Exactly 1 DISPLACED_OBJECT: chair, with accurate shift ~1.05 m
    assert len(by_kind.get("DISPLACED_OBJECT", [])) == 1
    moved = by_kind["DISPLACED_OBJECT"][0]
    assert moved["label"] == "chair"
    assert abs(moved["shift_m"] - float(np.linalg.norm(chair_shift))) < 0.06

    # 2. Exactly 1 NEW_OBJECT: backpack (renamed cabinet->shelf MUST be suppressed!)
    assert len(by_kind.get("NEW_OBJECT", [])) == 1
    assert by_kind["NEW_OBJECT"][0]["label"] == "backpack"

    # 3. Exactly 1 MISSING_OBJECT: lamp
    assert len(by_kind.get("MISSING_OBJECT", [])) == 1
    assert by_kind["MISSING_OBJECT"][0]["label"] == "lamp"

    # 4. Cross-class dedup merged cabinet -> shelf
    assert rep["cross_class_dedup_merges"] >= 1
    assert rep["per_frame_replay"] is not None
    assert rep["per_frame_replay"]["frames_replayed"] == 4


def test_live_0238_cross_class_dedup_eliminates_false_tv():
    sg_0238 = os.path.join(_ROOT, "scene_out_0238", "scene_graph.json")
    if not os.path.isfile(sg_0238):
        return
    from run_hvwe_live_video_test import run_live_video_test

    with tempfile.TemporaryDirectory() as tmpd:
        rep = run_live_video_test(
            scene_graph_path=sg_0238,
            out_json_path=os.path.join(tmpd, "live.json"),
            out_png_path=os.path.join(tmpd, "live.png"),
        )
    events = [d for ev in rep["llm_summary"]["events"] for d in ev["delta"]["deltas"]]
    kinds_labels = [(d["kind"], d["label"]) for d in events]
    assert ("NEW_OBJECT", "tv") not in kinds_labels, f"False NEW_OBJECT:tv still present: {kinds_labels}"
    assert ("NEW_OBJECT", "shelf") not in kinds_labels, f"False NEW_OBJECT:shelf still present: {kinds_labels}"
    assert ("NEW_OBJECT", "person") in kinds_labels
    displaced = [d for d in events if d["kind"] == "DISPLACED_OBJECT"]
    assert len(displaced) == 1 and displaced[0]["label"] == "chair"


def _unit_vec(seed: int, dim: int = 32) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim)
    v = v / np.linalg.norm(v)
    return [round(float(x), 4) for x in v]


def _make_pose_c2w(pos: Sequence[float], R: np.ndarray | None = None) -> list[list[float]]:
    M = np.eye(4, dtype=np.float64)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = np.asarray(pos, dtype=np.float64)
    return M.tolist()


def _transform_pose_to_v2(M_w: np.ndarray, scale: float, R_w2v2: np.ndarray, t_w2v2: np.ndarray) -> list[list[float]]:
    M2 = np.eye(4, dtype=np.float64)
    M2[:3, :3] = R_w2v2 @ M_w[:3, :3]
    M2[:3, 3] = scale * (R_w2v2 @ M_w[:3, 3]) + t_w2v2
    return M2.tolist()


def test_frustum_check_distinguishes_out_of_view_from_missing():
    from run_two_visit_reloc import compare_two_visits_hvwe

    static_v1 = [
        {"id": 1, "label": "bed", "xyz": [-2.0, 0.0, 2.5], "size": [1.8, 0.6, 2.0], "conf": 0.9, "obs_count": 10},
        {"id": 2, "label": "desk", "xyz": [2.2, 0.0, 2.2], "size": [1.2, 0.75, 0.7], "conf": 0.9, "obs_count": 10},
        {"id": 3, "label": "shelf", "xyz": [-2.2, 0.5, 0.4], "size": [0.5, 1.8, 0.9], "conf": 0.9, "obs_count": 10},
        {"id": 4, "label": "cabinet", "xyz": [2.0, 0.3, 0.2], "size": [0.6, 1.1, 0.8], "conf": 0.9, "obs_count": 10},
    ]
    # Object 5 is directly in front of visit2 cameras (+Z); Object 6 is behind visit2 cameras (-Z)
    obj_in_view = {"id": 5, "label": "lamp", "xyz": [0.0, 0.2, 1.8], "size": [0.3, 0.5, 0.3], "conf": 0.85, "obs_count": 6}
    obj_behind = {"id": 6, "label": "plant", "xyz": [0.0, 0.2, -3.5], "size": [0.4, 0.6, 0.4], "conf": 0.85, "obs_count": 6}

    sg1 = {
        "stats": {"scene_extent": 6.0},
        "camera_centers_xyz": [[0.0, 0.0, -1.0], [0.2, 0.0, -0.8]],
        "objects": static_v1 + [obj_in_view, obj_behind],
    }

    # Visit 2 has a Sim(3) transform (rotation + scale + translation) and 3 camera poses looking along +Z in world frame
    R_w2v2 = _rot_matrix_3d(yaw_deg=75.0)
    s_w2v2 = 1.25
    t_w2v2 = np.array([1.0, -0.2, 2.0])

    def _p2(p):
        return (s_w2v2 * (R_w2v2 @ np.asarray(p, dtype=np.float64)) + t_w2v2).tolist()

    v2_objs = []
    for idx, o in enumerate(static_v1, start=1):
        v2_objs.append({
            "id": idx,
            "label": o["label"],
            "xyz": _p2(o["xyz"]),
            "size": [v * s_w2v2 for v in o["size"]],
            "conf": o["conf"],
            "obs_count": o["obs_count"],
        })

    cams_w = [
        _make_pose_c2w([0.0, 0.0, -1.2]),
        _make_pose_c2w([0.1, 0.0, -1.0]),
        _make_pose_c2w([-0.1, 0.0, -0.9]),
    ]
    poses_v2 = [_transform_pose_to_v2(np.asarray(M), s_w2v2, R_w2v2, t_w2v2) for M in cams_w]
    sg2 = {
        "stats": {"scene_extent": 6.0 * s_w2v2},
        "camera_centers_xyz": [M[:3] and [M[0][3], M[1][3], M[2][3]] for M in poses_v2],
        "camera_poses_c2w": poses_v2,
        "camera_intrinsics": {"fov_deg": 68.0, "image_size": [640, 480]},
        "objects": v2_objs,
    }

    rep = compare_two_visits_hvwe(sg1=sg1, sg2=sg2)
    assert rep["frustum_check_used"] is True
    missing = [d for d in rep["llm_delta"]["deltas"] if d["kind"] == "MISSING_OBJECT"]
    oov = rep["out_of_view_objects"]
    assert [m["label"] for m in missing] == ["lamp"]
    assert [o["label"] for o in oov] == ["plant"]
    assert rep["delta_counts"]["MISSING_OBJECT"] == 1
    assert rep["delta_counts"]["OUT_OF_VIEW"] == 1


def test_visual_reid_breaks_occlusion_swap_same_label():
    from run_two_visit_reloc import compare_two_visits_hvwe

    e_static = [_unit_vec(10 + i) for i in range(4)]
    # Make e_chair and e_radiator strictly orthogonal (cos_sim = 0.0)
    e_chair = np.zeros(32, dtype=np.float64)
    e_chair[:16] = 1.0 / np.sqrt(16.0)
    e_radiator = np.zeros(32, dtype=np.float64)
    e_radiator[16:] = 1.0 / np.sqrt(16.0)
    e_chair_v2 = e_chair.copy()
    e_chair_v2[0] += 0.05
    e_chair_v2 /= np.linalg.norm(e_chair_v2)

    static_v1 = [
        {"id": 1, "label": "bed", "xyz": [-2.0, 0.0, 2.5], "size": [1.8, 0.6, 2.0], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[0], "emb_model": "dinov2-small"},
        {"id": 2, "label": "desk", "xyz": [2.2, 0.0, 2.2], "size": [1.2, 0.75, 0.7], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[1], "emb_model": "dinov2-small"},
        {"id": 3, "label": "shelf", "xyz": [-2.2, 0.5, 0.4], "size": [0.5, 1.8, 0.9], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[2], "emb_model": "dinov2-small"},
        {"id": 4, "label": "cabinet", "xyz": [2.0, 0.3, 0.2], "size": [0.6, 1.1, 0.8], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[3], "emb_model": "dinov2-small"},
    ]
    chair_old_pos = [-0.5, 0.0, 1.2]
    chair_new_pos = [1.1, 0.0, 1.2]
    chair_v1 = {
        "id": 5, "label": "chair", "xyz": chair_old_pos, "size": [0.55, 0.85, 0.55],
        "conf": 0.88, "obs_count": 8, "visual_emb": e_chair.tolist(), "emb_model": "dinov2-small",
    }

    # In visit2: chair moved right, and an uncovered object (different visual_emb, STILL mislabeled 'chair') sits at old spot
    uncovered_v2 = {
        "id": 5, "label": "chair", "xyz": [-0.47, 0.0, 1.22], "size": [0.50, 0.70, 0.30],
        "conf": 0.80, "obs_count": 6, "visual_emb": e_radiator.tolist(), "emb_model": "dinov2-small",
    }
    moved_chair_v2 = {
        "id": 6, "label": "chair", "xyz": chair_new_pos, "size": [0.55, 0.85, 0.55],
        "conf": 0.90, "obs_count": 8, "visual_emb": e_chair_v2.tolist(), "emb_model": "dinov2-small",
    }

    sg1 = {"stats": {"scene_extent": 6.0}, "camera_centers_xyz": [[0.0, 0.0, -1.0]], "objects": static_v1 + [chair_v1]}
    sg2 = {"stats": {"scene_extent": 6.0}, "camera_centers_xyz": [[0.0, 0.0, -1.0]], "objects": static_v1 + [uncovered_v2, moved_chair_v2]}

    rep = compare_two_visits_hvwe(sg1=sg1, sg2=sg2)
    assert len(rep["occlusion_swaps"]) == 1
    deltas = rep["llm_delta"]["deltas"]
    displaced = [d for d in deltas if d["kind"] == "DISPLACED_OBJECT"]
    new_objs = [d for d in deltas if d["kind"] == "NEW_OBJECT"]
    assert len(displaced) == 1
    assert displaced[0]["label"] == "chair"
    assert abs(displaced[0]["shift_m"] - 1.6) < 0.08
    assert displaced[0]["reid_sim"] > 0.95
    assert len(new_objs) == 1
    assert abs(new_objs[0]["xyz"][0] - (-0.47)) < 0.1


def test_visual_reid_merges_missing_and_new_across_label_change():
    from run_two_visit_reloc import compare_two_visits_hvwe

    e_static = [_unit_vec(20 + i) for i in range(4)]
    e_obj1 = np.asarray(_unit_vec(99), dtype=np.float64)
    e_obj2 = e_obj1 + 0.15 * np.asarray(_unit_vec(100), dtype=np.float64)
    e_obj2 /= np.linalg.norm(e_obj2)

    static_v1 = [
        {"id": 1, "label": "bed", "xyz": [-2.0, 0.0, 2.5], "size": [1.8, 0.6, 2.0], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[0], "emb_model": "dinov2-small"},
        {"id": 2, "label": "desk", "xyz": [2.2, 0.0, 2.2], "size": [1.2, 0.75, 0.7], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[1], "emb_model": "dinov2-small"},
        {"id": 3, "label": "shelf", "xyz": [-2.2, 0.5, 0.4], "size": [0.5, 1.8, 0.9], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[2], "emb_model": "dinov2-small"},
        {"id": 4, "label": "cabinet", "xyz": [2.0, 0.3, 0.2], "size": [0.6, 1.1, 0.8], "conf": 0.9, "obs_count": 10, "visual_emb": e_static[3], "emb_model": "dinov2-small"},
    ]
    item_v1 = {
        "id": 5, "label": "sink", "xyz": [-0.8, 0.0, 1.0], "size": [0.55, 0.80, 0.55],
        "conf": 0.75, "obs_count": 5, "visual_emb": e_obj1.tolist(), "emb_model": "dinov2-small",
    }
    item_v2 = {
        "id": 5, "label": "chair", "xyz": [0.8, 0.0, 1.0], "size": [0.58, 0.82, 0.52],
        "conf": 0.88, "obs_count": 7, "visual_emb": e_obj2.tolist(), "emb_model": "dinov2-small",
    }

    sg1 = {"stats": {"scene_extent": 6.0}, "camera_centers_xyz": [[0.0, 0.0, -1.0]], "objects": static_v1 + [item_v1]}
    sg2 = {"stats": {"scene_extent": 6.0}, "camera_centers_xyz": [[0.0, 0.0, -1.0]], "objects": static_v1 + [item_v2]}

    rep = compare_two_visits_hvwe(sg1=sg1, sg2=sg2)
    deltas = rep["llm_delta"]["deltas"]
    assert rep["delta_counts"]["MISSING_OBJECT"] == 0
    assert rep["delta_counts"]["NEW_OBJECT"] == 0
    assert rep["delta_counts"]["DISPLACED_OBJECT"] == 1
    ev = deltas[0]
    assert ev["kind"] == "DISPLACED_OBJECT"
    assert ev["alt_label"] == "chair"
    assert ev["reid_sim"] >= 0.9


def test_lazy_object_properties_enrich_and_delta():
    brain = RightHemisphere(dt=0.5)
    baseline = [
        {"id": 1, "label": "chair", "xyz": [0.0, 0.0, 1.0], "size": [0.5, 0.8, 0.5]},
        {"id": 2, "label": "desk", "xyz": [2.0, 0.0, 1.0], "size": [1.2, 0.75, 0.7]},
    ]
    mon = brain.attach_familiar_monitor(
        baseline_objects=baseline,
        displacement_thresh_m=0.25,
        confirm_k=2,
        window_m=3,
        cooldown_ticks=10,
    )
    # Default: zero overhead, empty properties
    assert brain.get_object_properties(1) == {}
    assert mon.get_object_properties(2) == {}

    # Enrich only object 1 lazily
    brain.enrich_object(1, {"upholstery": "leather", "wobbly_leg": True, "stiffness": 0.4})
    assert brain.get_object_properties(1)["upholstery"] == "leather"
    assert brain.get_object_properties(2) == {}

    # Displace object 1 + introduce an un-enriched NEW_OBJECT (ref=99) over 2 ticks
    confirmed_deltas = []
    for tick in range(1, 3):
        pulses = [
            SensoryPulse(
                source_type_id=4, external_ref=1,
                coords=np.array([0.8, 0.0, 1.0], dtype=np.float32),
                half_extents=np.array([0.25, 0.4, 0.25], dtype=np.float32),
                name="chair", confidence=0.9, timestamp=tick * 0.5,
            ),
            SensoryPulse(
                source_type_id=4, external_ref=99,
                coords=np.array([-1.5, 0.0, 1.5], dtype=np.float32),
                half_extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
                name="bag", confidence=0.9, timestamp=tick * 0.5,
            ),
        ]
        out = brain.step(pulses)
        delta = (out.get("scene_delta") or {}).get("llm_delta")
        if delta:
            confirmed_deltas.extend(delta["deltas"])

    by_kind = {d["kind"]: d for d in confirmed_deltas}
    assert "DISPLACED_OBJECT" in by_kind
    assert by_kind["DISPLACED_OBJECT"]["properties"] == {
        "upholstery": "leather",
        "wobbly_leg": True,
        "stiffness": 0.4,
    }
    assert "NEW_OBJECT" in by_kind
    assert "properties" not in by_kind["NEW_OBJECT"]


def test_orient_camera_poses_and_visual_emb_cpu_fallback(tmp_path):
    from PIL import Image
    import run_3d_scene_graph as sg

    # 1. orient_camera_poses preserves det=+1 and maps +Z forward cleanly
    cams = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.5]], dtype=np.float32)
    rots = np.stack([np.eye(3, dtype=np.float32), _rot_matrix_3d(30.0).astype(np.float32)], axis=0)
    poses = sg.orient_camera_poses(cams, rots)
    assert poses.shape == (2, 4, 4)
    for i in range(2):
        assert abs(float(np.linalg.det(poses[i, :3, :3])) - 1.0) < 1e-4
        assert np.allclose(poses[i, :3, 3], cams[i], atol=1e-5)

    # 2. extract_object_visual_embeddings produces L2-normalized vectors via CPU fallback when offline/no-torch
    img_path = tmp_path / "frame0.jpg"
    arr = np.zeros((120, 160, 3), dtype=np.uint8)
    arr[10:60, 10:70] = [220, 40, 40]    # red patch
    arr[60:110, 80:150] = [30, 60, 220]  # blue patch
    Image.fromarray(arr).save(img_path)

    objs = [
        {"id": 1, "label": "chair", "xyz": [0.0, 0.0, 1.0], "size": [0.5, 0.8, 0.5],
         "best_crop": {"frame_idx": 0, "xyxy": [10.0, 10.0, 70.0, 60.0], "conf": 0.9}},
        {"id": 2, "label": "chair", "xyz": [1.0, 0.0, 1.0], "size": [0.5, 0.8, 0.5],
         "best_crop": {"frame_idx": 0, "xyxy": [80.0, 60.0, 150.0, 110.0], "conf": 0.9}},
    ]
    model_name, _ = sg.extract_object_visual_embeddings(objs, [str(img_path)], (120, 160), sg.CONFIG)
    assert model_name in ("dinov2-small", "hsv_grad_hist_v1")
    assert len(objs[0]["visual_emb"]) > 32
    assert objs[0]["emb_model"] == model_name
    v0 = np.asarray(objs[0]["visual_emb"], dtype=np.float32)
    v1 = np.asarray(objs[1]["visual_emb"], dtype=np.float32)
    assert abs(float(np.linalg.norm(v0)) - 1.0) < 0.02
    # Red patch vs blue patch must be clearly distinct
    assert float(np.dot(v0, v1)) < 0.7
