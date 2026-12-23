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
from hvwe.camera_geom import classify_camera_motion
from hvwe.canonical_priors import metric_plausibility
from hvwe.eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig, run_video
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
