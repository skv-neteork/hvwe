"""HVWE v0.3.0 Unified 3D Eyes — pure-CPU unit & integration tests.

Covers:
  (a) Empty corridor with noisy false 2D/3D detections (IMG_0233 analog):
      -> 0 confirmed people/balls, readable 3D corridor structure (floor, walls,
         carved traversable free space) synced into RightHemisphere workspace.
  (b) Multi-object walkthrough with moving camera (IMG_0256 analog — 6 parked cars,
      moving person, box interior):
      -> stable 3D tracks, tracker ID switches absorbed without duplicates,
         no single-frame jumps on glitches, no single-frame vanishing on occlusions/blur,
         out-of-view static persistence.
  (c) Universal building blocks & API backward compatibility:
      -> `metric_plausibility`, `classify_camera_motion`, `StructuralMap`, `hvwe.eyes.run_video`.
"""
from __future__ import annotations

import inspect
import math
from typing import List, Tuple

import numpy as np

import hvwe
from hvwe.camera_geom import classify_camera_motion, height_from_depth, rc2w_from_up, up_from_pitch_roll
from hvwe.canonical_priors import metric_plausibility
from hvwe.eyes import (
    DEFAULT_DEPTH_ID,
    DEFAULT_ZMAX_M,
    Detection3D,
    FramePacket,
    UNIVERSAL_VOCAB,
    UnifiedEyes,
    UnifiedEyesConfig,
    build_universal_vocab,
    clamp_focal_length_px,
    extract_depth_and_focal,
    is_metric_depth_model,
    resolve_depth_model_id,
    resolve_focal_length_px,
    run_video,
    should_use_known_scale,
)
from hvwe.ground import is_object_on_floor
from hvwe.sdk import RightHemisphere
from hvwe.world_map import StructuralMap


def _rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _world_to_cam_pts(pts_w: np.ndarray, R: np.ndarray, T: np.ndarray, cam_h: float) -> np.ndarray:
    xz_c = (pts_w[:, [0, 2]] - T[None, :]) @ R
    y_c = pts_w[:, 1] - cam_h
    return np.stack([xz_c[:, 0], y_c, xz_c[:, 1]], axis=1)


def _corridor_surface_points(
    R: np.ndarray,
    T: np.ndarray,
    cam_h: float,
    rng: np.random.Generator,
    half_width: float = 1.1,
    length: float = 14.0,
    ceiling_h: float = 2.6,
) -> Tuple[np.ndarray, List[str]]:
    """Sample visible floor, left/right walls, ceiling, and end-wall points in camera frame."""
    pts_w: List[np.ndarray] = []
    labels: List[str] = []

    z_start = max(0.5, float(T[1]) + 0.8)
    z_end = min(length, float(T[1]) + 8.5)
    zs = np.linspace(z_start, z_end, 14)

    # Floor (y = 0)
    for z in zs:
        for x in np.linspace(-half_width + 0.15, half_width - 0.15, 5):
            pts_w.append(np.array([x, 0.0, z]))
            labels.append("floor")
    # Left and right corridor walls (x = +/- half_width, y in [0.4, 2.1])
    for z in zs:
        for y in (0.5, 1.1, 1.7):
            pts_w.append(np.array([-half_width, y, z]))
            labels.append("wall")
            pts_w.append(np.array([half_width, y, z]))
            labels.append("wall")
    # Ceiling (y = ceiling_h)
    for z in zs[::2]:
        for x in (-0.5, 0.0, 0.5):
            pts_w.append(np.array([x, ceiling_h, z]))
            labels.append("ceiling")
    # End wall when visible
    if length - float(T[1]) <= 9.0:
        for x in np.linspace(-half_width, half_width, 6):
            for y in (0.6, 1.3, 2.0):
                pts_w.append(np.array([x, y, length]))
                labels.append("wall")

    arr_w = np.asarray(pts_w, dtype=np.float64)
    arr_c = _world_to_cam_pts(arr_w, R, T, cam_h)
    vis = (arr_c[:, 2] > 0.4) & (np.abs(arr_c[:, 0]) / np.maximum(arr_c[:, 2], 1e-3) < 0.72)
    arr_c = arr_c[vis] + rng.normal(0.0, 0.025, size=(int(vis.sum()), 3))
    vis_labels = [lbl for lbl, ok in zip(labels, vis) if ok]
    return arr_c, vis_labels


def test_empty_corridor_rejects_noisy_hallucinations_and_builds_3d_structure():
    """Scenario (a): empty corridor + noisy false detections -> 0 objects + readable corridor geometry."""
    rng = np.random.default_rng(42)
    cfg = UnifiedEyesConfig(fps=5.0, voxel_size_m=0.25, confirm_frames=3, confirm_prob=0.65, min_det_conf=0.25)
    brain = RightHemisphere(memory_path=":memory:", vector_dim=64, dt=0.2, lightweight=True)
    try:
        eyes = UnifiedEyes(config=cfg, hemisphere=brain)
        cam_h = 1.45
        for i in range(25):
            t = i * 0.2
            R = _rot2(0.02 * math.sin(i * 0.3))
            T = np.array([0.05 * math.sin(i * 0.2), 0.35 * i], dtype=np.float64)
            surf_pts, surf_lbls = _corridor_surface_points(R, T, cam_h, rng)

            # Inject diverse false 2D/3D detections mimicking IMG_0233 hallucinations:
            false_dets: List[Detection3D] = [
                # 1) Low-confidence sports ball hallucination on floor/ceiling (old 0.05 threshold)
                Detection3D(
                    label="sports ball",
                    center_cam=np.array([0.2, -1.2, 3.5]),
                    half_extents=np.array([0.12, 0.12, 0.12]),
                    confidence=0.12,
                    track_hint=9000 + i,
                ),
                # 2) Implausible metric size: tiny wall stain mislabeled as person
                Detection3D(
                    label="person",
                    center_cam=np.array([-0.9, 0.1, 4.0]),
                    half_extents=np.array([0.08, 0.10, 0.08]),
                    confidence=0.65,
                    track_hint=8000,
                ),
                # 3) Implausible flat/degenerate wall patch mislabeled as person
                Detection3D(
                    label="person",
                    center_cam=np.array([0.95, 0.0, 4.5]),
                    half_extents=np.array([0.005, 0.85, 0.30]),
                    confidence=0.70,
                    track_hint=8001,
                ),
                # 4) Oversized ceiling glare mislabeled as sports ball (1.4 m diameter)
                Detection3D(
                    label="sports ball",
                    center_cam=np.array([0.0, 1.0, 5.0]),
                    half_extents=np.array([0.70, 0.70, 0.70]),
                    confidence=0.55,
                    track_hint=8002,
                ),
            ]
            # 5) Single-frame spatially inconsistent "person" glitch at random 3D spots
            if i % 2 == 0:
                false_dets.append(
                    Detection3D(
                        label="person",
                        center_cam=np.array([rng.uniform(-0.8, 0.8), -0.5, rng.uniform(2.0, 9.0)]),
                        half_extents=np.array([0.28, 0.82, 0.25]),
                        confidence=0.45,
                        track_hint=7000 + i,
                    )
                )
            # 6) Brief 2-frame flicker that never reaches confirm_frames=3
            if i in (10, 11):
                w_flick = np.array([0.85, 0.85, 6.0])
                c_flick = _world_to_cam_pts(w_flick[None, :], R, T, cam_h)[0]
                false_dets.append(
                    Detection3D(
                        label="person",
                        center_cam=c_flick,
                        half_extents=np.array([0.28, 0.85, 0.25]),
                        confidence=0.40,
                        track_hint=7777,
                    )
                )

            eyes.step(
                FramePacket(
                    timestamp=t,
                    detections=false_dets,
                    surface_points_cam=surf_pts,
                    surface_labels=surf_lbls,
                    camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
                )
            )

        # (1) Zero hallucinated dynamic objects confirmed!
        confirmed = eyes.confirmed_objects()
        assert confirmed == [], f"Expected 0 confirmed objects in empty corridor, got: {confirmed}"
        active_hemi = [iid for iid in brain.core.instances if iid != brain.self_id]
        assert active_hemi == [], f"RightHemisphere received unconfirmed ghosts: {active_hemi}"
        assert eyes.stats["rejected_low_conf"] >= 20
        assert eyes.stats["rejected_implausible"] >= 60
        assert eyes.stats["tentative_rejected"] >= 5

        # (2) Readable 3D corridor structure built even with 0 objects!
        struct = eyes.structure.summary()
        assert struct["confirmed_occupied"] >= 40
        assert struct["counts_by_surface"]["floor"] >= 15
        assert struct["counts_by_surface"]["wall"] >= 20
        assert struct["confirmed_free"] >= 20
        assert struct["free_area_m2"] >= 4.0
        sg = eyes.export_scene_graph()
        assert len(sg["confirmed_objects"]) == 0
        assert len(sg["structural_objects"]) >= 2
        assert all(o["label"] == "wall" and o["structural"] is True for o in sg["structural_objects"])

        # (3) Corridor geometry plugs directly into MentalWorkspace for walk/carry planning
        meta = eyes.sync_to_workspace(brain)
        assert meta is not None and meta["loaded"] >= 2
        walk = brain.imagine_walk_in_scene(start_xyz=[0.0, 0.0, 2.0], goal_xyz=[0.0, 0.0, 8.0])
        assert walk.get("feasible") or walk.get("can_pass")
    finally:
        brain.close()


def test_multi_object_walkthrough_stable_tracks_no_jumps_or_duplicates():
    """Scenario (b): 6 parked cars + moving person + box interior with camera walkthrough."""
    rng = np.random.default_rng(7)
    cfg = UnifiedEyesConfig(
        fps=5.0,
        voxel_size_m=0.25,
        confirm_frames=3,
        confirm_prob=0.65,
        min_det_conf=0.25,
        max_miss_in_view=8,
    )
    brain = RightHemisphere(memory_path=":memory:", vector_dim=64, dt=0.2, lightweight=True)
    try:
        eyes = UnifiedEyes(config=cfg, hemisphere=brain)
        cam_h = 1.55

        # 6 parked cars on parking lot + 1 desk inside the workshop box
        parked_cars = [
            (101, np.array([-3.2, 0.75, 4.5]), np.array([0.95, 0.75, 2.20])),
            (102, np.array([-3.2, 0.75, 9.8]), np.array([0.95, 0.75, 2.15])),
            (103, np.array([-3.2, 0.75, 15.0]), np.array([0.95, 0.75, 2.25])),
            (104, np.array([3.2, 0.75, 5.0]), np.array([0.95, 0.75, 2.15])),
            (105, np.array([3.2, 0.75, 10.2]), np.array([0.95, 0.75, 2.20])),
            (106, np.array([3.2, 0.75, 15.4]), np.array([0.95, 0.75, 2.20])),
        ]
        box_desk = (201, np.array([1.2, 0.42, 22.0]), np.array([0.70, 0.42, 0.35]))

        car3_seen_during_occlusion = False
        car4_positions_around_glitch: List[np.ndarray] = []

        for i in range(44):
            t = i * 0.2
            yaw = 0.08 * math.sin(i * 0.12)
            R = _rot2(yaw)
            T = np.array([0.15 * math.sin(i * 0.1), -2.5 + 0.48 * i], dtype=np.float64)

            # Blur frame at i == 14: world must coast without dropping confirmed objects
            if i == 14:
                out_b = eyes.step(FramePacket(timestamp=t, is_blur=True))
                assert out_b["is_blur"] is True
                assert out_b["confirmed_count"] >= 4
                continue

            # Walking person moving ahead of camera toward the workshop box
            person_w = np.array([-0.8 + 0.10 * t, 0.85, 3.5 + 2.2 * t], dtype=np.float64)
            dets: List[Detection3D] = []

            # Add visible parked cars
            for cid, pos_w, he in parked_cars:
                # Car #3 occluded on frames 22 and 23 (after confirmation)
                if cid == 103 and i in (22, 23):
                    continue
                c_pos = _world_to_cam_pts(pos_w[None, :], R, T, cam_h)[0]
                if not (0.8 < c_pos[2] < 22.0 and abs(c_pos[0]) / c_pos[2] < 0.70):
                    continue
                noisy_c = c_pos + rng.normal(0.0, [0.06, 0.04, 0.10])
                # Single-frame 5.5m depth+lateral glitch on Car #4 at frame 5 (into free space, away from Car #5)
                if cid == 104 and i == 5:
                    noisy_c = c_pos + np.array([4.0, 0.0, 3.5])
                # Tracker ID switches mid-walkthrough on Car #1 and Car #2
                hint = cid
                if cid == 101 and i >= 4:
                    hint = 9101
                elif cid == 102 and i >= 10:
                    hint = 9102
                dets.append(
                    Detection3D(
                        label="car",
                        center_cam=noisy_c,
                        half_extents=he,
                        confidence=0.85,
                        track_hint=hint,
                        uncertainty_m=0.20,
                    )
                )
                # Duplicate overlapping box in the same frame for Car #1 at frame 5
                if cid == 101 and i == 5:
                    dets.append(
                        Detection3D(
                            label="car",
                            center_cam=noisy_c + np.array([0.12, 0.0, -0.10]),
                            half_extents=he * 0.96,
                            confidence=0.55,
                            track_hint=8888,
                            uncertainty_m=0.25,
                        )
                    )

            # Walking person
            p_cam = _world_to_cam_pts(person_w[None, :], R, T, cam_h)[0]
            if 0.8 < p_cam[2] < 22.0 and abs(p_cam[0]) / p_cam[2] < 0.70:
                dets.append(
                    Detection3D(
                        label="person",
                        center_cam=p_cam + rng.normal(0.0, [0.05, 0.03, 0.08]),
                        half_extents=np.array([0.28, 0.85, 0.25]),
                        confidence=0.82,
                        track_hint=301 if i < 15 else 9301,
                        uncertainty_m=0.18,
                    )
                )

            # Desk inside workshop box (visible in second half)
            d_cam = _world_to_cam_pts(box_desk[1][None, :], R, T, cam_h)[0]
            if 0.8 < d_cam[2] < 18.0 and abs(d_cam[0]) / d_cam[2] < 0.70:
                dets.append(
                    Detection3D(
                        label="desk",
                        center_cam=d_cam + rng.normal(0.0, [0.04, 0.03, 0.07]),
                        half_extents=box_desk[2],
                        confidence=0.78,
                        track_hint=box_desk[0],
                        uncertainty_m=0.18,
                    )
                )

            # Structural ground + box walls
            surf_pts, surf_lbls = _corridor_surface_points(
                R, T, cam_h, rng, half_width=5.0, length=25.0, ceiling_h=3.5
            )
            eyes.step(
                FramePacket(
                    timestamp=t,
                    detections=dets,
                    surface_points_cam=surf_pts,
                    surface_labels=surf_lbls,
                    camera_pose_world=(R, np.array([T[0], T[1], cam_h])),
                )
            )

            # Verify Car #3 did not vanish during occlusion (frames 22-23)
            if i in (22, 23):
                cars_now = [o for o in eyes.confirmed_objects() if o["label"] == "car"]
                near_car3 = [
                    o for o in cars_now
                    if np.linalg.norm(np.array(o["xyz"]) - parked_cars[2][1]) < 1.0
                ]
                if near_car3 and near_car3[0]["predicted"] == 1:
                    car3_seen_during_occlusion = True

            # Record Car #4 world position before, during, and after the glitch frame (4, 5, 6)
            if i in (4, 5, 6):
                cars_now = [o for o in eyes.confirmed_objects() if o["label"] == "car"]
                c4 = min(cars_now, key=lambda o: np.linalg.norm(np.array(o["xyz"]) - parked_cars[3][1]))
                car4_positions_around_glitch.append(np.array(c4["xyz"], dtype=np.float64))

        confirmed = eyes.confirmed_objects()
        cars = [o for o in confirmed if o["label"] == "car"]
        people = [o for o in confirmed if o["label"] == "person"]
        desks = [o for o in confirmed if o["label"] == "desk"]

        # Exact object counts: 6 parked cars, 1 person, 1 desk — ZERO duplicates!
        assert len(cars) == 6, f"Expected 6 confirmed cars without duplicates, got {len(cars)}: {cars}"
        assert len(people) == 1, f"Expected 1 confirmed person, got {len(people)}"
        assert len(desks) == 1, f"Expected 1 confirmed desk, got {len(desks)}"

        # All 6 cars accurately localized in world frame (even those now behind camera!)
        for _cid, gt_pos, _he in parked_cars:
            best_err = min(float(np.linalg.norm(np.array(c["xyz"]) - gt_pos)) for c in cars)
            assert best_err < 0.50, f"Car at {gt_pos} localization error too high: {best_err:.3f}m"

        # Earlier cars passed by camera stay persisted in WorldMap out of view
        assert any(not c["in_view"] for c in cars), "Out-of-view static cars should persist in WorldMap"

        # No vanishing on 2-frame occlusion, no jump on 1-frame 6.5m glitch
        assert car3_seen_during_occlusion, "Confirmed car vanished during brief occlusion"
        assert len(car4_positions_around_glitch) == 3
        jump_dist = float(np.linalg.norm(car4_positions_around_glitch[1] - car4_positions_around_glitch[0]))
        assert jump_dist < 0.60, f"Car #4 jumped {jump_dist:.2f}m on single-frame glitch!"

        # Robustness stats
        assert eyes.stats["glitches_rejected"] >= 1
        assert eyes.stats["tracker_switches_absorbed"] >= 2
        assert eyes.stats["intra_frame_dedup"] >= 1

        # RightHemisphere received human-readable confirmed labels
        hemi_labels = {
            brain.resolve_instance_label(iid)
            for iid in brain.core.instances
            if iid != brain.self_id
        }
        assert {"car", "person", "desk"} <= hemi_labels
    finally:
        brain.close()


def test_metric_plausibility_and_camera_motion_and_structural_map():
    """Scenario (c): universal metric plausibility, moving-vs-fixed camera classifier, StructuralMap."""
    # 1) Universal metric plausibility (canonical_priors, zero per-class if-hacks)
    assert metric_plausibility("person", [0.55, 1.70, 0.45])["plausible"] is True
    assert metric_plausibility("car", [1.85, 1.50, 4.40])["plausible"] is True
    assert metric_plausibility("sports ball", [0.24, 0.24, 0.24])["plausible"] is True
    assert metric_plausibility("mystery_object", [0.40, 0.50, 0.35])["plausible"] is True
    # Implausible sizes & degenerate geometry rejected universally
    assert metric_plausibility("person", [0.15, 0.20, 0.15])["plausible"] is False
    assert metric_plausibility("sports ball", [1.30, 1.30, 1.30])["plausible"] is False
    assert metric_plausibility("person", [0.005, 1.70, 0.40])["plausible"] is False
    assert metric_plausibility("car", [0.10, 0.10, 0.12])["plausible"] is False

    # 2) Camera motion classification regression (v0.2.0 mistakenly marked moving cameras as fixed!)
    moving_samples = [(0.72, 0.08), (0.68, 0.09), (0.76, 0.07), (0.71, 0.085)]
    stationary_samples = [(0.92, 0.012), (0.94, 0.015), (0.90, 0.018), (0.95, 0.010)]
    assert classify_camera_motion(moving_samples)["fixed"] is False
    assert classify_camera_motion(stationary_samples)["fixed"] is True
    assert classify_camera_motion([(0.95, 0.01)])["fixed"] is False  # too few samples

    # 3) StructuralMap: single-frame spike rejected (min_hits=2), multi-frame wall + free space kept
    smap = StructuralMap(voxel_size_m=0.25, min_hits=2)
    wall = np.array([[2.0, 1.0, 3.0], [2.0, 1.25, 3.0], [2.0, 1.5, 3.0]], dtype=np.float64)
    spike = np.array([[-4.0, 1.0, 5.0]], dtype=np.float64)
    smap.integrate_points([0.0, 1.2, 0.0], np.vstack([wall, spike]), ["wall", "wall", "wall", "wall"])
    assert len(smap.confirmed_voxels("wall")) == 0  # 1 frame is not enough
    smap.integrate_points([0.0, 1.2, 0.2], wall, ["wall", "wall", "wall"])
    confirmed_walls = smap.confirmed_voxels("wall")
    assert len(confirmed_walls) == 3
    assert len(smap.free_voxels()) >= 5
    boxes = smap.export_structural_boxes(min_voxels=2)
    assert len(boxes) == 1 and boxes[0]["label"] == "wall"
    smap.rescale(2.0)
    assert float(np.mean(smap.confirmed_voxels("wall")[:, 0])) > 3.5


def test_unified_eyes_bg_flow_ego_motion_without_external_pose():
    """Verify UnifiedEyes drives camera ego-motion from bg_flow + VectorMap with no external pose."""
    rng = np.random.default_rng(123)
    # Static background landmarks in world XZ (corridor/street walls)
    bg_world = np.vstack([
        np.stack([np.full(60, -2.5), np.linspace(2.0, 22.0, 60)], axis=1),
        np.stack([np.full(60, 2.5), np.linspace(2.0, 22.0, 60)], axis=1),
    ])
    bg_ids = np.arange(len(bg_world), dtype=np.int64)
    car_world = np.array([1.8, 0.75, 10.0], dtype=np.float64)

    eyes = UnifiedEyes(UnifiedEyesConfig(fps=5.0, confirm_frames=3, voxel_size_m=0.25))
    prev_cam = None
    for i in range(18):
        t = i * 0.2
        cam_c = np.array([0.0, 0.35 * i], dtype=np.float64)
        cur = bg_world - cam_c[None, :]
        vis = (cur[:, 1] > 1.0) & (cur[:, 1] < 16.0) & (np.abs(cur[:, 0]) / np.maximum(cur[:, 1], 1e-3) < 0.75)
        cur_v = cur[vis] * (1.0 + rng.normal(0.0, 0.015, size=(int(vis.sum()), 1)))
        ids_v = bg_ids[vis]

        bg_flow = None
        if prev_cam is not None:
            # Match shared IDs with previous frame
            p_map = prev_cam
            shared = [k for k, pid in enumerate(ids_v) if int(pid) in p_map]
            if len(shared) >= 8:
                xa = np.array([p_map[int(ids_v[k])] for k in shared], dtype=np.float64)
                xb = cur_v[shared]
                bg_flow = (xa, xb, xb[:, 1].copy(), ids_v[shared])
        prev_cam = {int(pid): pt.copy() for pid, pt in zip(ids_v, cur_v)}

        c_rel = car_world - np.array([cam_c[0], 1.5, cam_c[1]])
        dets = []
        if 1.0 < c_rel[2] < 14.0:
            dets.append(
                Detection3D(
                    label="car",
                    center_cam=c_rel + rng.normal(0.0, 0.05, size=3),
                    half_extents=np.array([0.95, 0.75, 2.2]),
                    confidence=0.85,
                    track_hint=1,
                )
            )
        surf_pts, surf_lbls = _corridor_surface_points(
            np.eye(2), cam_c, 1.5, rng, half_width=2.5, length=20.0
        )
        eyes.step(
            FramePacket(
                timestamp=t,
                detections=dets,
                surface_points_cam=surf_pts,
                surface_labels=surf_lbls,
                bg_flow=bg_flow,
            )
        )

    # Camera traveled ~5.95 m forward solely from VectorMap registration
    assert eyes.cam_T[1] > 4.0, f"Expected forward ego-motion > 4m, got {eyes.cam_T}"
    confirmed = eyes.confirmed_objects()
    assert len(confirmed) == 1 and confirmed[0]["label"] == "car"
    assert eyes.structure.summary()["confirmed_occupied"] >= 20


def test_public_eyes_api_backward_compatibility():
    """Verify hvwe.eyes.run_video signature & exports remain backward compatible with v0.2.0."""
    assert hvwe.run_video is run_video
    sig = inspect.signature(run_video)
    expected_params = (
        "video_path", "start", "duration", "outdoor", "classes",
        "out_classes", "in_classes", "extra_classes", "max_roll",
        "fps", "out_dir", "db_path",
    )
    for name in expected_params:
        assert name in sig.parameters, f"Backward-compatibility break: missing parameter {name}"


def test_universal_vocabulary_and_geometric_floor_contact():
    """Fix 1: one universal vocabulary regardless of outdoor/nature flags + geometric floor check."""
    v_indoor = build_universal_vocab(outdoor=False, is_nature=False)
    v_outdoor = build_universal_vocab(outdoor=True, is_nature=False)
    v_nature = build_universal_vocab(outdoor=True, is_nature=True)

    assert v_indoor == v_outdoor == v_nature == list(UNIVERSAL_VOCAB)
    for cls in ("person", "car", "truck", "bus", "chair", "table", "cabinet", "bottle", "cat", "dog", "bird"):
        assert cls in v_nature, f"Universal vocab must contain {cls!r} even when outdoor/nature=True"

    # Overrides & extra classes preserved
    v_extra = build_universal_vocab(extra_classes="stroller, car")
    assert "stroller" in v_extra and v_extra.count("car") == 1
    v_ovr = build_universal_vocab(classes="person, car", extra_classes="cat")
    assert v_ovr == ["person", "car", "cat"]

    # Geometric floor contact replaces hardcoded class-name exclusions
    assert is_object_on_floor(floor_dist=3.0, depth_dist=2.8, bottom_height_above_floor=0.05) is True
    # Elevated bottle on 0.9 m kitchen counter: bottom height > 0.35 m and ray_floor inflated
    assert is_object_on_floor(floor_dist=4.2, depth_dist=1.6, bottom_height_above_floor=0.90) is False
    # Elevated object with ray_floor/depth mismatch even without floor height
    assert is_object_on_floor(floor_dist=5.0, depth_dist=1.8, bottom_height_above_floor=None) is False
    # Prior explicitly measured as height above floor (e.g. hoop)
    assert is_object_on_floor(floor_dist=3.0, depth_dist=3.0, size_kind="h_above_floor") is False


def test_camera_height_stability_and_vo_pose_jump_gating():
    """Fix 2a/2b: robust near-field camera height + VO pose-jump gating prevents map teleportation."""
    # 1) height_from_depth resists far-field outdoor depth blowup (e.g., 4+ m bias on distant pixels)
    rc2w = rc2w_from_up(up_from_pitch_roll(15.0, 0.0))
    f, cx, cy = 1000.0, 640.0, 360.0
    # Near-field true floor points (z in [2, 6] m, true camera height = 1.55 m)
    rng = np.random.default_rng(11)
    n_near, n_far = 80, 120
    z_near = rng.uniform(2.0, 6.0, size=n_near)
    # Solve for pixel v on floor at height 1.55 m: -(rc2w[1] . [(u-cx)/f, (v-cy)/f, 1]) * z = 1.55
    u_near = rng.uniform(200.0, 1080.0, size=n_near)
    # rc2w[1] = [0, -cos(p), -sin(p)] -> -(rc2w[1] . r) = (cos(p)*(v-cy)/f + sin(p)) * z = h
    cos_p, sin_p = math.cos(math.radians(15.0)), math.sin(math.radians(15.0))
    v_near = cy + f * (1.55 / z_near - sin_p) / cos_p
    # Far-field biased outdoor mono depth (z in [15, 35] m with 2.8x height blowup -> ~4.3 m)
    u_far = rng.uniform(200.0, 1080.0, size=n_far)
    z_far = rng.uniform(15.0, 35.0, size=n_far)
    v_far = cy + f * (4.30 / z_far - sin_p) / cos_p
    h_est = height_from_depth(
        np.concatenate([u_near, u_far]),
        np.concatenate([v_near, v_far]),
        np.concatenate([z_near, z_far]),
        f, cx, cy, rc2w,
        bounds=(0.40, 3.00),
    )
    assert h_est is not None and 1.35 <= h_est <= 1.75, f"Expected near-field H_CAM ~1.55m, got {h_est}"

    # 2) VO pose-jump gating prevents a single bad VO step from teleporting camera & splitting StructuralMap
    bg_world = np.vstack([
        np.stack([np.full(50, -2.5), np.linspace(2.0, 18.0, 50)], axis=1),
        np.stack([np.full(50, 2.5), np.linspace(2.0, 18.0, 50)], axis=1),
    ])
    bg_ids = np.arange(len(bg_world), dtype=np.int64)
    eyes = UnifiedEyes(UnifiedEyesConfig(fps=5.0, voxel_size_m=0.25, max_cam_speed_mps=5.0))
    prev_cam = None
    for i in range(12):
        t = i * 0.2
        cam_c = np.array([0.0, 0.30 * i], dtype=np.float64)
        cur = bg_world - cam_c[None, :]
        vis = (cur[:, 1] > 1.0) & (cur[:, 1] < 14.0) & (np.abs(cur[:, 0]) / np.maximum(cur[:, 1], 1e-3) < 0.75)
        cur_v = cur[vis]
        ids_v = bg_ids[vis]
        bg_flow = None
        if prev_cam is not None:
            shared = [k for k, pid in enumerate(ids_v) if int(pid) in prev_cam]
            if len(shared) >= 8:
                xa = np.array([prev_cam[int(ids_v[k])] for k in shared], dtype=np.float64)
                xb = cur_v[shared]
                bg_flow = (xa, xb, xb[:, 1].copy(), ids_v[shared])
        prev_cam = {int(pid): pt.copy() for pid, pt in zip(ids_v, cur_v)}
        surf_pts, surf_lbls = _corridor_surface_points(np.eye(2), cam_c, 1.5, rng, half_width=2.5, length=18.0)

        # Inject a catastrophic dark->bright VO teleport (12 m jump) on frame 7 via stabilizer monkeypatch
        if i == 7:
            orig_proc = eyes.stabilizer.process
            def _bad_vo_step(pulses, ts, bg=None):
                eyes.stabilizer.T = eyes.cam_T + np.array([12.0, 10.0], dtype=np.float64)
                return []
            eyes.stabilizer.process = _bad_vo_step
            try:
                eyes.step(FramePacket(timestamp=t, surface_points_cam=surf_pts, surface_labels=surf_lbls, bg_flow=bg_flow))
            finally:
                eyes.stabilizer.process = orig_proc
        else:
            eyes.step(FramePacket(timestamp=t, surface_points_cam=surf_pts, surface_labels=surf_lbls, bg_flow=bg_flow))

    assert eyes.stats["pose_jumps_rejected"] >= 1
    assert abs(float(eyes.cam_T[0])) < 2.0, f"Camera X teleported despite VO jump gate: {eyes.cam_T}"
    wall_vox = eyes.structure.confirmed_voxels("wall")
    assert len(wall_vox) >= 10
    assert float(np.max(np.abs(wall_vox[:, 0]))) < 5.0, "StructuralMap split/teleported on rejected VO jump!"


def test_static_objects_do_not_get_false_velocity_under_camera_jitter():
    """Fix 2c: static objects under +-0.35m camera jitter stay near 0 m/s; moving person keeps speed."""
    rng = np.random.default_rng(99)
    cfg = UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.65, min_det_conf=0.25)
    eyes = UnifiedEyes(config=cfg)
    cam_h = 1.50
    chair_w = np.array([1.2, 0.45, 5.0], dtype=np.float64)
    bottle_w = np.array([-0.8, 0.95, 4.2], dtype=np.float64)

    for i in range(18):
        t = i * 0.2
        # Simulate jittery handheld camera trajectory entering a room
        jitter_cam = np.array([0.32 * math.sin(i * 1.9), 0.25 * math.cos(i * 2.1)], dtype=np.float64)
        R = _rot2(0.05 * math.sin(i * 1.3))
        T_true = np.array([0.0, 0.20 * i], dtype=np.float64)
        T_noisy = T_true + jitter_cam

        # Static chair and bottle observed with additional world-jitter induced by camera pose noise
        chair_c = _world_to_cam_pts(chair_w[None, :], R, T_true, cam_h)[0]
        bottle_c = _world_to_cam_pts(bottle_w[None, :], R, T_true, cam_h)[0]
        # Moving person walking steadily at 1.6 m/s in +Z
        person_w = np.array([0.2, 0.85, 3.0 + 1.6 * t], dtype=np.float64)
        person_c = _world_to_cam_pts(person_w[None, :], R, T_true, cam_h)[0]

        dets = [
            Detection3D(label="chair", center_cam=chair_c, half_extents=np.array([0.28, 0.45, 0.28]), confidence=0.80, track_hint=117, uncertainty_m=0.20),
            Detection3D(label="bottle", center_cam=bottle_c, half_extents=np.array([0.05, 0.13, 0.05]), confidence=0.75, track_hint=135, uncertainty_m=0.20),
            Detection3D(label="person", center_cam=person_c, half_extents=np.array([0.28, 0.85, 0.25]), confidence=0.85, track_hint=201, uncertainty_m=0.20),
        ]
        eyes.step(FramePacket(timestamp=t, detections=dets, camera_pose_world=(R, np.array([T_noisy[0], T_noisy[1], cam_h]))))

    confirmed = {o["label"]: o for o in eyes.confirmed_objects()}
    assert {"chair", "bottle", "person"} <= set(confirmed.keys())
    for static_lbl in ("chair", "bottle"):
        v = confirmed[static_lbl]["velocity"]
        speed = math.hypot(v[0], v[2])
        assert speed < 0.35, f"Static {static_lbl} got false velocity {speed:.2f} m/s under camera jitter!"
        assert confirmed[static_lbl]["static"] is True
    pv = confirmed["person"]["velocity"]
    assert math.hypot(pv[0], pv[2]) > 0.8, f"Truly moving person lost velocity: {pv}"


def test_implausible_size_and_3d_overlap_track_deduplication():
    """Fix 3: 0.60m static person rejected universally (seated person kept) + overlapping tracks merged."""
    # 1) Canonical prior physical bounds
    assert metric_plausibility("person", [0.43, 0.60, 0.43])["plausible"] is False  # reflection/torso crop
    assert metric_plausibility("person", [0.50, 1.05, 0.50])["plausible"] is True   # seated adult / child
    assert metric_plausibility("person", [0.55, 1.72, 0.45])["plausible"] is True   # standing adult
    assert metric_plausibility("cat", [0.22, 0.30, 0.45])["plausible"] is True

    # 2) UnifiedEyes rejects 0.60m person and deduplicates overlapping 3D static tracks
    eyes = UnifiedEyes(UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.65, min_det_conf=0.25))
    R = np.eye(2)
    T = np.array([0.0, 0.0, 1.50])

    # First confirm a real cabinet at [0.0, 0.60, 4.0] (size 1.0 x 1.2 x 0.8)
    for i in range(5):
        t = i * 0.2
        dets = [
            Detection3D(
                label="cabinet",
                center_cam=np.array([0.0, -0.90, 4.0]),
                half_extents=np.array([0.50, 0.60, 0.40]),
                confidence=0.88,
                track_hint=1,
            ),
            # 0.60 m tall "person" (e.g. mirror upper-body reflection) right next to cabinet
            Detection3D(
                label="person",
                center_cam=np.array([0.25, -0.90, 3.85]),
                half_extents=np.array([0.215, 0.30, 0.215]),
                confidence=0.85,
                track_hint=60,
            ),
        ]
        eyes.step(FramePacket(timestamp=t, detections=dets, camera_pose_world=(R, T)))

    confirmed = eyes.confirmed_objects()
    assert len(confirmed) == 1 and confirmed[0]["label"] == "cabinet"
    assert eyes.stats["rejected_implausible"] >= 5

    # Now inject a second plausible-size track (e.g. a label-flipped "table") overlapping the same 3D volume
    # on a later frame after creating it slightly offset so it forms a separate track, then drifts into overlap
    for i in range(5, 10):
        t = i * 0.2
        # Offset initially on frame 5, then overlapping cabinet on frames 6-9
        offset_x = 1.4 if i == 5 else 0.15
        dets = [
            Detection3D(
                label="cabinet",
                center_cam=np.array([0.0, -0.90, 4.0]),
                half_extents=np.array([0.50, 0.60, 0.40]),
                confidence=0.88,
                track_hint=1,
            ),
            Detection3D(
                label="table",
                center_cam=np.array([offset_x, -0.90, 4.0]),
                half_extents=np.array([0.45, 0.55, 0.38]),
                confidence=0.60,
                track_hint=2,
            ),
        ]
        eyes.step(FramePacket(timestamp=t, detections=dets, camera_pose_world=(R, T)))

    confirmed_after = eyes.confirmed_objects()
    assert len(confirmed_after) == 1 and confirmed_after[0]["label"] == "cabinet"
    assert eyes.stats["intra_frame_dedup"] >= 1

    # Also verify cross-track 3D deduplication when two existing tracks overlap in 3D volume
    for i in range(10, 14):
        t = i * 0.2
        dets = [
            Detection3D(
                label="cabinet",
                center_cam=np.array([0.0, -0.90, 4.0]),
                half_extents=np.array([0.50, 0.60, 0.40]),
                confidence=0.88,
                track_hint=1,
            ),
            Detection3D(
                label="table",
                center_cam=np.array([2.4, -0.90, 4.0]),
                half_extents=np.array([0.45, 0.55, 0.38]),
                confidence=0.70,
                track_hint=3,
            ),
        ]
        eyes.step(FramePacket(timestamp=t, detections=dets, camera_pose_world=(R, T)))
    assert len(eyes.confirmed_objects()) == 2
    # Simulate track drift into the cabinet's 3D volume and step once
    table_tr = next(tr for tr in eyes.tracks.values() if tr.label == "table")
    table_tr.kf.x[:3] = np.array([0.12, 0.60, 4.0], dtype=np.float64)
    eyes.step(FramePacket(timestamp=14 * 0.2, detections=[], camera_pose_world=(R, T)))
    assert eyes.stats["tracks_deduped"] >= 1
    assert len(eyes.confirmed_objects()) == 1 and eyes.confirmed_objects()[0]["label"] == "cabinet"


def test_confirmed_static_persistence_and_distinct_tracks_not_merged():
    """Iter 3 Fix 1: confirmed static tracks persist out of view & under occlusion; distinct ones are not merged."""
    cfg = UnifiedEyesConfig(
        fps=5.0,
        voxel_size_m=0.25,
        confirm_frames=3,
        confirm_prob=0.65,
        min_det_conf=0.25,
        max_miss_in_view=6,
        ghost_sigma_max=3.0,
    )
    eyes = UnifiedEyes(config=cfg)
    cam_h = 1.50
    R0 = np.eye(2)
    T0 = np.array([0.0, 0.0, cam_h])

    # Two distinct parked cars separated by ~2.8 m whose slightly inflated AABBs moderately overlap (IoU ~0.25)
    car_a = np.array([-1.4, 0.75, 5.5], dtype=np.float64)
    car_b = np.array([1.4, 0.75, 5.8], dtype=np.float64)
    he_inflated = np.array([1.95, 0.85, 2.35], dtype=np.float64)  # 3.9 x 1.7 x 4.7 m (plausible car, overlapping X)

    for i in range(5):
        t = i * 0.2
        dets = [
            Detection3D(
                label="car",
                center_cam=car_a - np.array([0.0, cam_h, 0.0]),
                half_extents=he_inflated,
                confidence=0.85,
                track_hint=10,
                uncertainty_m=0.20,
            ),
            Detection3D(
                label="car",
                center_cam=car_b - np.array([0.0, cam_h, 0.0]),
                half_extents=he_inflated,
                confidence=0.82,
                track_hint=20,
                uncertainty_m=0.20,
            ),
        ]
        eyes.step(FramePacket(timestamp=t, detections=dets, camera_pose_world=(R0, T0)))

    confirmed = eyes.confirmed_objects()
    assert len(confirmed) == 2, f"Distinct confirmed static cars must NOT be merged, got: {confirmed}"
    assert all(o["static"] is True for o in confirmed)
    assert eyes.stats["tracks_deduped"] == 0

    # Phase 2: In-view occlusion / detector dropout for 15 frames (> max_miss_in_view=6) with NO free-space contradiction
    for i in range(5, 20):
        t = i * 0.2
        eyes.step(FramePacket(timestamp=t, detections=[], camera_pose_world=(R0, T0)))
    assert len(eyes.confirmed_objects()) == 2, "Confirmed static cars must not retire on misses without free-space contradiction"
    assert eyes.stats["confirmed_retired"] == 0

    # Phase 3: Camera turns away and drives 30 m into another area (40 frames = 8 s out of view)
    R_away = _rot2(math.pi)
    for i in range(20, 60):
        t = i * 0.2
        T_away = np.array([0.0, -0.75 * (i - 19), cam_h], dtype=np.float64)
        eyes.step(FramePacket(timestamp=t, detections=[], camera_pose_world=(R_away, T_away)))
    after_leave = eyes.confirmed_objects()
    assert len(after_leave) == 2, f"Confirmed static cars disappeared after camera left area: {after_leave}"
    assert all(o["in_view"] is False for o in after_leave)
    assert eyes.stats["confirmed_retired"] == 0

    # Phase 4: Camera returns and actively observes free space right through car_a's position for >= max_miss_in_view frames
    cam_pos = np.array([0.0, cam_h, 0.0], dtype=np.float64)
    ray_dir = car_a - cam_pos
    behind_center = cam_pos + 1.8 * ray_dir
    behind_car_a = np.array(
        [behind_center + np.array([dx, dy, 0.0]) for dx in (-0.25, 0.0, 0.25) for dy in (-0.25, 0.0, 0.25)],
        dtype=np.float64,
    )
    surf_cam = behind_car_a - cam_pos[None, :]
    for i in range(60, 72):
        t = i * 0.2
        eyes.step(
            FramePacket(
                timestamp=t,
                detections=[],
                surface_points_cam=surf_cam,
                surface_labels=["wall"] * len(surf_cam),
                camera_pose_world=(R0, T0),
            )
        )
    remaining = eyes.confirmed_objects()
    assert len(remaining) == 1, f"Actively contradicted static car should retire while uncontradicted car stays: {remaining}"
    assert eyes.stats["confirmed_retired"] == 1
    assert remaining[0]["xyz"][0] > 0.0  # car_b remains


def test_universal_depth_model_and_postprocess_helper():
    """Iter 4: single universal apple/DepthPro-hf default + metric post-processing & fallback."""
    # 1) Universal default depth model regardless of outdoor/indoor flag
    assert DEFAULT_DEPTH_ID == "apple/DepthPro-hf"
    assert DEFAULT_ZMAX_M == 60.0
    assert resolve_depth_model_id(None, outdoor=False) == "apple/DepthPro-hf"
    assert resolve_depth_model_id("", outdoor=True) == "apple/DepthPro-hf"
    assert resolve_depth_model_id("custom/my-depth-model", outdoor=False) == "custom/my-depth-model"

    # 2) DepthPro-style processor with post_process_depth_estimation + NaN/negative sanitization
    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)
        def detach(self):
            return self
        def float(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._arr
        def item(self):
            return float(self._arr.reshape(-1)[0])

    class _DepthProProc:
        def __init__(self):
            self.calls = []
        def post_process_depth_estimation(self, outputs, target_sizes=None):
            self.calls.append(target_sizes)
            h, w = target_sizes[0]
            dm = np.full((h, w), 4.25, dtype=np.float32)
            dm[0, 0] = np.nan
            dm[0, 1] = -2.0
            dm[0, 2] = np.inf
            return [{"predicted_depth": _FakeTensor(dm), "focal_length": _FakeTensor([1120.5])}]

    proc = _DepthProProc()
    d_map, f_px = extract_depth_and_focal(proc, object(), target_hw=(16, 24))
    assert proc.calls == [[(16, 24)]]
    assert d_map.shape == (16, 24) and d_map.dtype == np.float32
    assert float(d_map[0, 0]) == 0.0 and float(d_map[0, 1]) == 0.0 and float(d_map[0, 2]) == 0.0
    assert abs(float(d_map[5, 5]) - 4.25) < 1e-5
    assert f_px is not None and abs(f_px - 1120.5) < 1e-3

    # 3) Fallback processor without post_process_depth_estimation (raw predicted_depth + resize)
    class _RawOut:
        def __init__(self, arr):
            self.predicted_depth = arr

    raw_out = _RawOut(np.full((1, 8, 12), 7.5, dtype=np.float32))
    resize_called = []
    def _fake_resize(arr, wh):
        resize_called.append(wh)
        return np.full((wh[1], wh[0]), float(arr.mean()), dtype=np.float32)

    d_fb, f_fb = extract_depth_and_focal(object(), raw_out, target_hw=(16, 24), resize_fn=_fake_resize)
    assert resize_called == [(24, 16)]
    assert d_fb.shape == (16, 24) and abs(float(d_fb[0, 0]) - 7.5) < 1e-5
    assert f_fb is None

    # Pure-numpy resize fallback when resize_fn is None
    d_np, _ = extract_depth_and_focal(None, raw_out, target_hw=(16, 24))
    assert d_np.shape == (16, 24) and abs(float(d_np[0, 0]) - 7.5) < 1e-5

    # 4) Focal length clamping to sensible FOV bounds
    assert clamp_focal_length_px(1100.0, 1280, 720) == 1100.0
    f_wide = clamp_focal_length_px(50.0, 1280, 720)
    f_tele = clamp_focal_length_px(20000.0, 1280, 720)
    assert f_wide is not None and f_wide > 500.0
    assert f_tele is not None and f_tele < 3000.0
    assert clamp_focal_length_px(None, 1280, 720) is None
    assert clamp_focal_length_px(float("nan"), 1280, 720) is None
    assert clamp_focal_length_px(-10.0, 1280, 720) is None


def test_size_aware_tentative_confirmation_for_large_objects():
    """Iter 4: large rigid object confirms smoothly under viewpoint surface-center shift; small jitter rejected."""
    cfg = UnifiedEyesConfig(fps=5.0, confirm_frames=3, confirm_prob=0.65, min_det_conf=0.25, assoc_dist_m=1.20)
    eyes = UnifiedEyes(config=cfg)
    R = np.eye(2)
    T = np.array([0.0, 0.0, 1.50])

    # 4.5 m car whose visible-surface 3D center shifts ~1.4 m between consecutive viewpoints (rear -> side)
    car_centers = [
        np.array([2.0, -0.75, 7.0]),
        np.array([2.2, -0.75, 8.4]),
        np.array([2.3, -0.75, 9.7]),
        np.array([2.3, -0.75, 9.8]),
    ]
    # Small-scale noisy "person" jumping 1.5 m every frame should NOT confirm
    person_jumps = [
        np.array([-2.0, -0.65, 5.0]),
        np.array([-2.0, -0.65, 6.5]),
        np.array([-2.0, -0.65, 8.0]),
        np.array([-2.0, -0.65, 9.5]),
    ]
    for i in range(4):
        dets = [
            Detection3D(
                label="car",
                center_cam=car_centers[i],
                half_extents=np.array([0.95, 0.75, 2.25]),
                confidence=0.85,
                track_hint=501,
                uncertainty_m=0.25,
            ),
            Detection3D(
                label="person",
                center_cam=person_jumps[i],
                half_extents=np.array([0.28, 0.85, 0.25]),
                confidence=0.75,
                track_hint=601,
                uncertainty_m=0.20,
            ),
        ]
        eyes.step(FramePacket(timestamp=i * 0.2, detections=dets, camera_pose_world=(R, T)))

    confirmed = eyes.confirmed_objects()
    labels = [o["label"] for o in confirmed]
    assert labels == ["car"], f"Expected only the 4.5m car to confirm under 1.4m viewpoint shift, got: {confirmed}"
    assert not hasattr(eyes, "depth_scale_factor")
    assert "depth_scale_factor" not in eyes.summary()
    assert "depth_scale_factor" not in eyes.export_scene_graph()


def test_metric_depth_model_detection_and_known_scale_gating():
    """Iter 5: metric depth models disable legacy known_scale rescaling by default (no double-scaling)."""
    # Metric depth models
    for mid in (
        "apple/DepthPro-hf",
        "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        "Intel/zoedepth-nyu-kitti",
        "lpiccinelli/unidepth-v2-vitl14",
        "JUGGHM/Metric3D",
    ):
        assert is_metric_depth_model(mid) is True, f"Expected metric depth model: {mid}"
        assert should_use_known_scale(mid) is False, f"Metric model {mid} must disable known_scale by default"
        assert should_use_known_scale(mid, env_known_scale="") is False
        assert should_use_known_scale(mid, env_known_scale="1") is True
        assert should_use_known_scale(mid, env_known_scale="true") is True

    # Relative depth models & empty values
    for mid in (
        "depth-anything/Depth-Anything-V2-Small-hf",
        "depth-anything/Depth-Anything-V2-Large-hf",
        "Intel/dpt-large",
        "",
        None,
    ):
        assert is_metric_depth_model(mid) is False, f"Expected relative/non-metric depth model: {mid}"
        assert should_use_known_scale(mid) is True
        assert should_use_known_scale(mid, env_known_scale="0") is False


def test_focal_length_priority_depth_pro_beats_vp_and_fov_clamped():
    """Iter 5: DepthPro native focal length takes priority over fov default, fov clamped, noisy f_vp, and people."""
    W, H = 1920, 1080
    f_default = max(W, H) / (2.0 * math.tan(math.radians(70.0) / 2.0))  # ~1371.0 px

    # 1) DepthPro wins over default FOV
    f, src = resolve_focal_length_px(f_default, W, H, depth_focal_px=1520.0)
    assert src == "depth_pro" and abs(f - 1520.0) < 1e-6

    # 2) DepthPro wins even when up_from_vps returned out-of-bounds f_vp (IMG_0233 'fov clamped' regression!)
    f, src = resolve_focal_length_px(f_default, W, H, depth_focal_px=1520.0, vp_focal_px=12000.0)
    assert src == "depth_pro" and abs(f - 1520.0) < 1e-6

    # 3) DepthPro wins over noisy in-bounds f_vp and people vertical convergence
    f, src = resolve_focal_length_px(
        f_default, W, H, depth_focal_px=1520.0, vp_focal_px=1150.0, people_focal_px=1800.0
    )
    assert src == "depth_pro" and abs(f - 1520.0) < 1e-6

    # 4) Extreme DepthPro value is clamped safely while keeping 'depth_pro'
    f_clamped, src = resolve_focal_length_px(f_default, W, H, depth_focal_px=50.0, vp_focal_px=1150.0)
    assert src == "depth_pro" and f_clamped == clamp_focal_length_px(50.0, W, H)

    # 5) Clean fallbacks when depth_focal_px is None (non-DepthPro model)
    f, src = resolve_focal_length_px(f_default, W, H, depth_focal_px=None, vp_focal_px=1650.0)
    assert src == "vanishing points" and abs(f - 1650.0) < 1e-6

    f, src = resolve_focal_length_px(f_default, W, H, depth_focal_px=None, vp_focal_px=12000.0)
    assert src == "fov clamped" and abs(f - f_default) < 1e-6

    f, src = resolve_focal_length_px(f_default, W, H, depth_focal_px=None, vp_focal_px=None, people_focal_px=1250.0)
    assert src == "people (vertical convergence)" and abs(f - 1250.0) < 1e-6

    f, src = resolve_focal_length_px(f_default, W, H, depth_focal_px=None)
    assert src == "fov default" and abs(f - f_default) < 1e-6


def test_resolve_fixed_camera_mode_disables_homography_on_6dof():
    """6-DoF walkthroughs starting stationary must NOT activate the 2D-homography CamRot branch."""
    from hvwe.camera_geom import resolve_fixed_camera_mode

    # Standing-start 6-DoF walkthrough: 2D homography says fixed=True, but pose_6dof forces False
    assert resolve_fixed_camera_mode(True, camera_env="auto", pose_mode="pose_6dof") is False
    assert resolve_fixed_camera_mode(False, camera_env="auto", pose_mode="pose_6dof") is False

    # 3-DoF IMU or monocular (no 6-DoF): respects 2D homography classifier
    assert resolve_fixed_camera_mode(True, camera_env="auto", pose_mode="rotation_3dof") is True
    assert resolve_fixed_camera_mode(True, camera_env="auto", pose_mode=None) is True
    assert resolve_fixed_camera_mode(False, camera_env="auto", pose_mode=None) is False

    # Explicit env override still wins
    assert resolve_fixed_camera_mode(False, camera_env="fixed", pose_mode="pose_6dof") is True
    assert resolve_fixed_camera_mode(True, camera_env="moving", pose_mode=None) is False
