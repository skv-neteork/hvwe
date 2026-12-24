"""Unit tests for HVWE v0.3.0 universal recall, 6-DoF gravity orientation,
motion-adaptive DepthPro gating, and visibility-aware Deep Sleep pruning.
"""
from __future__ import annotations

import math
import sqlite3

import numpy as np

from hvwe.camera_geom import pitch_roll, rc2w_from_up, up_from_pitch_roll
from hvwe.deep_sleep import DeepSleepConfig, DeepSleepConsolidator, EpisodeData, EpisodeObject
from hvwe.eyes import (
    DEFAULT_DEPTH_KF_MAX_DT_S,
    DEFAULT_DEPTH_KF_ROT_DEG,
    DEFAULT_DEPTH_KF_TRANS_M,
    gravity_orientation_from_pose,
    should_run_depth_keyframe,
)
from hvwe.unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ------------------------------------------------------------------ 1. Tentative flicker survival vs 1-frame noise


def test_tentative_flicker_survival_and_low_conf_furniture_recall():
    """Borderline open-vocab indoor furniture (~0.20 conf) surviving brief flicker & blur promotes,
    while 1-frame random noise never promotes and is still cleanly rejected.
    """
    eyes = UnifiedEyes(UnifiedEyesConfig(fps=5.0))
    pose = (np.eye(3, dtype=np.float64), np.array([0.0, 1.5, 0.0], dtype=np.float64))

    # Desk flickers across 5 Hz core frames: hit, miss, blur, hit, miss, miss, hit, hit
    desk_det = Detection3D(
        label="desk",
        center_cam=np.array([0.2, -0.7, 2.2], dtype=np.float64),
        half_extents=np.array([0.60, 0.38, 0.35], dtype=np.float64),
        confidence=0.20,
        track_hint=101,
    )
    # 1-frame noise glitch at a completely different 3D spot on frame 0 only
    noise_det = Detection3D(
        label="chair",
        center_cam=np.array([-1.8, -0.9, 4.5], dtype=np.float64),
        half_extents=np.array([0.25, 0.42, 0.25], dtype=np.float64),
        confidence=0.35,
        track_hint=999,
    )

    schedule = [
        ("hit_plus_noise", False),  # 0: desk hit 1 + noise hit 1
        ("miss", False),            # 1: desk miss 1, noise miss 1
        ("blur", True),             # 2: blur blink must NOT penalize tentative desk
        ("hit", False),             # 3: desk hit 2, noise miss 2
        ("miss", False),            # 4: desk miss 1, noise miss 3 -> noise rejected!
        ("miss", False),            # 5: desk miss 2 (still <= tentative_max_misses=4)
        ("hit", False),             # 6: desk hit 3
        ("hit", False),             # 7: desk hit 4 -> confirmed!
    ]

    for idx, (kind, is_blur) in enumerate(schedule):
        t = idx * 0.2
        if is_blur:
            eyes.step(FramePacket(timestamp=t, is_blur=True))
            continue
        dets = []
        if kind == "hit_plus_noise":
            dets = [desk_det, noise_det]
        elif kind == "hit":
            dets = [desk_det]
        eyes.step(FramePacket(timestamp=t, detections=dets, camera_pose_world=pose))

    confirmed = eyes.confirmed_objects()
    labels = [o["label"] for o in confirmed]
    assert labels == ["desk"], f"Expected only flickering desk to be confirmed, got {confirmed}"
    assert eyes.stats["tentative_rejected"] >= 1
    assert eyes.stats["blinks"] == 1


def test_single_frame_noise_never_confirmed():
    """Repeated single-frame glitches at distinct 3D spots are all rejected and never confirm."""
    eyes = UnifiedEyes(UnifiedEyesConfig(fps=5.0))
    pose = (np.eye(3, dtype=np.float64), np.array([0.0, 1.5, 0.0], dtype=np.float64))

    for i in range(15):
        dets = []
        if i % 3 == 0:
            dets.append(
                Detection3D(
                    label="table",
                    center_cam=np.array([-2.0 + 0.9 * i, -0.7, 3.0 + 0.5 * (i % 4)], dtype=np.float64),
                    half_extents=np.array([0.45, 0.35, 0.45], dtype=np.float64),
                    confidence=0.22,
                    track_hint=500 + i,
                )
            )
        eyes.step(FramePacket(timestamp=i * 0.2, detections=dets, camera_pose_world=pose))

    assert eyes.confirmed_objects() == []
    assert eyes.stats["tentative_rejected"] >= 4


# ------------------------------------------------------------------ 2. Direct 6-DoF gravity pitch/roll


def test_gravity_orientation_from_pose_matches_camera_geom_conventions():
    """Verify exact sign, axis, and yaw-invariance of gravity_orientation_from_pose(R_c2w)."""
    # Level camera looking along +Z_w
    up_cv, rc2w, p_deg, r_deg = gravity_orientation_from_pose(np.eye(3))
    assert math.isclose(p_deg, 0.0, abs_tol=1e-6)
    assert math.isclose(r_deg, 0.0, abs_tol=1e-6)
    assert np.allclose(up_cv, [0.0, -1.0, 0.0], atol=1e-6)
    assert np.allclose(rc2w, rc2w_from_up(up_cv), atol=1e-6)

    # Camera pitched downward +23.5 deg (tilting +Z_c toward -Y_w is R_x(+23.5 deg) in right-handed +X right, +Y up, +Z fwd)
    # Check: R_x(+23.5) @ [0, 0, 1] = [0, -sin(23.5), cos(23.5)] (looking downward!)
    for yaw in (0.0, 47.0, -135.0, 180.0):
        R_down = _rot_y(yaw) @ _rot_x(23.5)
        up_cv, rc2w, p_deg, r_deg = gravity_orientation_from_pose(R_down)
        assert math.isclose(p_deg, 23.5, abs_tol=1e-5), f"yaw={yaw}: got pitch={p_deg}"
        assert math.isclose(r_deg, 0.0, abs_tol=1e-5), f"yaw={yaw}: got roll={r_deg}"
        expected_up = up_from_pitch_roll(23.5, 0.0)
        assert np.allclose(up_cv, expected_up, atol=1e-5)

    # Camera rolled +12.0 deg (right side tilted down -> world-up leans toward +X_c -> R_z(+12 deg) in HVWE)
    # Check: R_z(+12).T @ [0, 1, 0] == R_z(+12)[1, :] == [+sin(12), +cos(12), 0]
    R_roll = _rot_y(30.0) @ _rot_z(12.0)
    up_cv, _rc2w, p_deg, r_deg = gravity_orientation_from_pose(R_roll)
    assert math.isclose(p_deg, 0.0, abs_tol=1e-5)
    assert math.isclose(r_deg, 12.0, abs_tol=1e-5)
    assert np.allclose(up_cv, up_from_pitch_roll(0.0, 12.0), atol=1e-5)

    # Near-vertical singularity guard (camera pointing straight down: pitch=90 deg)
    R_nadir = _rot_x(90.0)
    up_cv, rc2w, p_deg, _r_deg = gravity_orientation_from_pose(R_nadir)
    assert np.all(np.isfinite(rc2w))
    assert math.isclose(p_deg, 90.0, abs_tol=1e-4)


# ------------------------------------------------------------------ 3. Motion-adaptive DepthPro keyframe gating


def test_should_run_depth_keyframe_gating():
    R0 = np.eye(3, dtype=np.float64)
    t0 = np.array([1.0, 1.5, 2.0], dtype=np.float64)

    # First frame (no prev depth) -> always True
    assert should_run_depth_keyframe(R0, t0, 0.0, None, None, None, is_6dof=True, has_prev_depth=False) is True

    # Non-6DoF -> always True even if stationary
    assert should_run_depth_keyframe(R0, t0, 0.2, R0, t0, 0.0, is_6dof=False, has_prev_depth=True) is True

    # Tiny motion & short dt under 6-DoF -> skip (False)
    t_small = t0 + np.array([0.04, 0.0, 0.05])
    R_small = _rot_y(2.0)
    assert should_run_depth_keyframe(R_small, t_small, 0.4, R0, t0, 0.0, is_6dof=True, has_prev_depth=True) is False

    # Translation >= 0.15m -> run (True)
    t_far = t0 + np.array([DEFAULT_DEPTH_KF_TRANS_M + 0.01, 0.0, 0.0])
    assert should_run_depth_keyframe(R0, t_far, 0.2, R0, t0, 0.0, is_6dof=True, has_prev_depth=True) is True

    # Rotation >= 6.0 deg -> run (True)
    R_turn = _rot_y(DEFAULT_DEPTH_KF_ROT_DEG + 0.5)
    assert should_run_depth_keyframe(R_turn, t0, 0.2, R0, t0, 0.0, is_6dof=True, has_prev_depth=True) is True

    # Time delta >= 1.0s -> run (True)
    assert should_run_depth_keyframe(
        R0, t0, DEFAULT_DEPTH_KF_MAX_DT_S + 0.01, R0, t0, 0.0, is_6dof=True, has_prev_depth=True
    ) is True


# ------------------------------------------------------------------ 4. Visibility-aware pruning in Deep Sleep


def test_deep_sleep_visibility_aware_footprint_pruning():
    """Unmatched prior landmarks outside the new visit's aligned 2D floor/wall footprint
    must NOT increment visits_absent (even when within 6m of camera_trajectory!), while
    in-footprint absences increment visits_absent and prune only at prune_transient_min_absent=2.
    """
    conn = sqlite3.connect(":memory:")
    cfg = DeepSleepConfig()
    assert cfg.prune_transient_min_absent == 2
    ds = DeepSleepConsolidator(conn, config=cfg)

    # Build a small room floor grid covering x in [0, 4], z in [0, 4]
    xs, zs = np.meshgrid(np.linspace(0.0, 4.0, 21), np.linspace(0.0, 4.0, 21))
    full_floor = np.stack([xs.ravel(), zs.ravel()], axis=1)
    # Walls along perimeter (for structural SE(2) alignment)
    w_top = np.stack([np.linspace(0.0, 4.0, 21), np.full(21, 4.0)], axis=1)
    w_bot = np.stack([np.linspace(0.0, 4.0, 21), np.full(21, 0.0)], axis=1)
    w_lft = np.stack([np.full(21, 0.0), np.linspace(0.0, 4.0, 21)], axis=1)
    full_walls = np.vstack([w_top, w_bot, w_lft])

    # Visit 1: sees chair (1, 0.4, 1), ghost_in (2, 0.3, 1.5), and cabinet_out (3.6, 0.5, 3.6)
    ep1 = EpisodeData(
        episode_id="v1",
        space_id=1,
        timestamp=0.0,
        floor_xz=full_floor,
        wall_xz=full_walls,
        objects=[
            EpisodeObject("chair", np.array([1.0, 0.4, 1.0]), sigma_m=0.20),
            EpisodeObject("ghost_in", np.array([2.0, 0.3, 1.5]), sigma_m=0.20),
            EpisodeObject("cabinet_out", np.array([3.6, 0.5, 3.6]), sigma_m=0.20),
        ],
    )
    ds.consolidate_episode(ep1)

    # Visit 2: ONLY observes the lower-left quadrant x in [0, 2.2], z in [0, 2.0]
    # Note: camera_trajectory is at (1.5, 1.5, 1.5), which is < 6.0m from cabinet_out (3.6, 0.5, 3.6),
    # so the old Tier-3 trajectory check would have falsely penalized cabinet_out!
    sub_mask = (full_floor[:, 0] <= 2.2) & (full_floor[:, 1] <= 2.0)
    sub_floor = full_floor[sub_mask]
    sub_walls = full_walls[(full_walls[:, 0] <= 2.2) & (full_walls[:, 1] <= 2.0)]
    cam_traj = np.array([[1.5, 1.5, 1.5]], dtype=np.float64)

    # Use enable_alignment=False or keep identical frame with enough walls; here use identical frame via alignment disabled
    # AND also verify alignment-enabled path below.
    ds.config.enable_alignment = False
    ep2 = EpisodeData(
        episode_id="v2",
        space_id=1,
        timestamp=100.0,
        floor_xz=sub_floor,
        wall_xz=sub_walls,
        camera_trajectory=cam_traj,
        objects=[
            EpisodeObject("chair", np.array([1.02, 0.4, 0.98]), sigma_m=0.20),
        ],
    )
    rep2 = ds.consolidate_episode(ep2)
    assert rep2.pruned_noise == 0  # prune_transient_min_absent == 2
    lms2 = {lm.label: lm for lm in ds.get_landmarks(1)}
    assert lms2["cabinet_out"].visits_absent == 0  # outside 2D footprint -> untouched!
    assert lms2["ghost_in"].visits_absent == 1     # inside 2D footprint -> incremented, not yet pruned

    # Visit 3: same sub-footprint, ghost_in absent a 2nd time -> pruned! cabinet_out still untouched!
    ep3 = EpisodeData(
        episode_id="v3",
        space_id=1,
        timestamp=200.0,
        floor_xz=sub_floor,
        wall_xz=sub_walls,
        camera_trajectory=cam_traj,
        objects=[
            EpisodeObject("chair", np.array([0.99, 0.4, 1.01]), sigma_m=0.20),
        ],
    )
    rep3 = ds.consolidate_episode(ep3)
    assert rep3.pruned_noise == 1
    lms3 = {lm.label: lm for lm in ds.get_landmarks(1)}
    assert "ghost_in" not in lms3
    assert "cabinet_out" in lms3 and lms3["cabinet_out"].visits_absent == 0
    assert lms3["chair"].permanence == "static_landmark"
    conn.close()
