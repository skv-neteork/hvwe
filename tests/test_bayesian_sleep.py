"""Pure-CPU unit tests for Block 2 v1 Bayesian Sleep (ResidualPrior + Next-Visit Surprise)."""
from __future__ import annotations

import math
import sqlite3

import numpy as np

from hvwe.bayesian_sleep import (
    BayesianSleepCalibrator,
    BayesianSleepConfig,
    ContextCalibration,
    balanced_visit_surprise,
    context_chain,
    empirical_bayes_shrink,
    gaussian_pos_nll,
    load_best_surprise,
    load_calibrations,
    save_best_surprise,
    visibility_bce,
)
from hvwe.deep_sleep import DeepSleepConfig, EpisodeData, EpisodeObject


def _make_static_room_objects(bias_xyz=(0.0, 0.0, 0.0), noise_std=0.0, rng=None):
    base = [
        ("sofa", [0.0, -0.5, 2.0]),
        ("desk", [2.2, -0.6, 1.5]),
        ("cabinet", [-1.8, -0.4, 2.4]),
        ("tv", [0.4, -0.2, 3.6]),
        ("chair", [1.5, -0.7, 0.2]),
    ]
    b = np.asarray(bias_xyz, dtype=np.float64)
    out = []
    for lbl, pos in base:
        p = np.asarray(pos, dtype=np.float64) + b
        if noise_std > 0.0 and rng is not None:
            p = p + rng.normal(0.0, noise_std, size=3)
        out.append(EpisodeObject(label=lbl, xyz=p, sigma_m=0.12))
    return out


def test_systematic_bias_and_noise_calibration_accepted_in_memory():
    """Consistent post-alignment sensor bias + tight noise lowers Next-Visit Surprise and persists."""
    rng = np.random.default_rng(42)
    # Disable alignment so we isolate pure sensor bias in a fixed frame
    sleep_cfg = DeepSleepConfig(enable_alignment=False)
    cal = BayesianSleepCalibrator(
        config=BayesianSleepConfig(default_sigma_m=0.45, shrinkage_k=2.0, min_gain_nat=0.02),
        sleep_config=sleep_cfg,
    )
    # Visit 1: baseline; Visits 2..5: small consistent residual + tight noise (0.04m << default 0.45m)
    episodes = [
        EpisodeData(episode_id="v1", space_id=1, timestamp=100.0, objects=_make_static_room_objects(), geometry_mode="pose_6dof"),
    ]
    for i in range(2, 6):
        episodes.append(
            EpisodeData(
                episode_id=f"v{i}",
                space_id=1,
                timestamp=100.0 + i * 60.0,
                objects=_make_static_room_objects(bias_xyz=(0.08, -0.04, 0.06), noise_std=0.03, rng=rng),
                geometry_mode="pose_6dof",
            )
        )

    conn = sqlite3.connect(":memory:")
    res = cal.calibrate_and_gate(episodes, conn)
    assert res.accepted is True, res.reason
    assert res.candidate_mean_surprise < res.baseline_mean_surprise - 0.5
    stored = load_calibrations(conn)
    assert "mode:pose_6dof|space:1" in stored
    assert stored["mode:pose_6dof|space:1"].sigma_m < 0.25
    assert stored["mode:pose_6dof|space:1"].delta_xyz[0] > 0.02


def test_anti_cheat_nll_rejects_inflating_sigma_to_hide_moved_object():
    """Inflating sigma_m to hide a real MOVED displacement increases NLL (+3*log(sigma)) and is rejected."""
    # Direct mathematical check on NLL
    err_static = np.array([0.05, 0.02, 0.04])
    assert gaussian_pos_nll(err_static, 0.08) < gaussian_pos_nll(err_static, 1.50)

    sleep_cfg = DeepSleepConfig(enable_alignment=False)
    cal = BayesianSleepCalibrator(
        config=BayesianSleepConfig(default_sigma_m=0.20, min_gain_nat=0.01),
        sleep_config=sleep_cfg,
    )
    objs_v1 = _make_static_room_objects()
    objs_v2 = _make_static_room_objects()
    # Real MOVED chair by 0.90 m
    objs_v2[4] = EpisodeObject(label="chair", xyz=np.array([2.4, -0.7, 0.2]), sigma_m=0.12)
    episodes = [
        EpisodeData(episode_id="v1", space_id=1, timestamp=10.0, objects=objs_v1, geometry_mode="pose_6dof"),
        EpisodeData(episode_id="v2", space_id=1, timestamp=70.0, objects=objs_v2, geometry_mode="pose_6dof"),
    ]
    conn = sqlite3.connect(":memory:")
    cheat_candidate = {
        "mode:pose_6dof|space:1": ContextCalibration("mode:pose_6dof|space:1", delta_xyz=np.zeros(3), sigma_m=1.80, n_obs=5)
    }
    res = cal.calibrate_and_gate(episodes, conn, candidate_override=cheat_candidate)
    assert res.accepted is False
    assert res.candidate_mean_surprise > res.baseline_mean_surprise
    assert load_calibrations(conn) == {}


def test_bce_and_98_2_static_changed_imbalance_protection():
    """98 static + 2 changed (MOVED/MISSING) must NOT let rare changes drown in static background."""
    # BCE strictly penalizes hedging toward 0.5 on a 95%-visible object
    assert visibility_bce(True, 0.95) < visibility_bce(True, 0.50) * 0.2

    # 98 static objects with low surprise (0.1) + 2 changed objects with high surprise (5.0)
    static_98 = [0.10] * 98
    changed_2 = [5.00, 5.00]
    naive_mean = float(np.mean(static_98 + changed_2))  # ~0.198 (drowned!)
    balanced = balanced_visit_surprise(static_98, changed_2)  # 0.5*0.1 + 0.5*5.0 = 2.55
    assert naive_mean < 0.25
    assert balanced > 2.50

    # Fixing the 2 changed objects from 5.0 -> 1.0 gives a clear, loud drop in balanced surprise
    balanced_improved = balanced_visit_surprise(static_98, [1.00, 1.00])
    assert abs((balanced - balanced_improved) - 2.0) < 1e-9


def test_three_level_empirical_bayes_shrinkage():
    """Sparse space (n=1) stays shrunk toward parent mode; rich space (n=20) reveals local bias."""
    assert context_chain("pose_6dof", 7) == ("global", "mode:pose_6dof", "mode:pose_6dof|space:7")

    parent_mu = np.array([0.0, 0.0, 0.0])
    parent_var = 0.25 ** 2
    local_mu = np.array([0.30, 0.0, 0.0])
    local_var = 0.05 ** 2

    mu_sparse, var_sparse = empirical_bayes_shrink(local_mu, local_var, n_obs=1, parent_mean=parent_mu, parent_var=parent_var, shrinkage_k=5.0)
    mu_rich, var_rich = empirical_bayes_shrink(local_mu, local_var, n_obs=20, parent_mean=parent_mu, parent_var=parent_var, shrinkage_k=5.0)

    # Sparse room stays close to parent (1/6 of 0.30 = 0.05)
    assert abs(mu_sparse[0] - 0.05) < 1e-6
    assert math.sqrt(var_sparse) > 0.20
    # Rich room converges close to local truth (20/25 of 0.30 = 0.24)
    assert abs(mu_rich[0] - 0.24) < 1e-6
    assert math.sqrt(var_rich) < 0.13


def test_anti_creep_best_seen_guard_blocks_cumulative_degradation():
    """Per-visit guard checks against best_seen[v] + eps, preventing creeping degradation across sleeps."""
    sleep_cfg = DeepSleepConfig(enable_alignment=False)
    cal = BayesianSleepCalibrator(
        config=BayesianSleepConfig(default_sigma_m=0.25, max_visit_degradation_nat=0.15, min_gain_nat=0.01),
        sleep_config=sleep_cfg,
    )
    # Two visits: v2 (clean) and v3 (noisy). Suppose v2 already achieved best_seen = -3.50 earlier.
    episodes = [
        EpisodeData(episode_id="v1", space_id=1, timestamp=10.0, objects=_make_static_room_objects(), geometry_mode="pose_6dof"),
        EpisodeData(episode_id="v2", space_id=1, timestamp=70.0, objects=_make_static_room_objects(bias_xyz=(0.01, 0.0, 0.0)), geometry_mode="pose_6dof"),
        EpisodeData(episode_id="v3", space_id=1, timestamp=130.0, objects=_make_static_room_objects(bias_xyz=(0.25, 0.0, 0.0)), geometry_mode="pose_6dof"),
    ]
    conn = sqlite3.connect(":memory:")
    base_map, _, _ = cal._score_and_collect_replay(episodes, {})
    # Anchor v2's best_seen tightly at its current score - 0.10 (simulating a previous sleep that already degraded v2 by +0.10)
    save_best_surprise(conn, {"v2": base_map["v2"] - 0.10, "v3": base_map["v3"]})

    # Candidate that improves v3 by shifting delta_x=+0.22 (same sigma=0.25), degrading v2 by >0.06 (total >0.15 vs best_seen)
    cand = {
        "mode:pose_6dof|space:1": ContextCalibration("mode:pose_6dof|space:1", delta_xyz=np.array([0.22, 0.0, 0.0]), sigma_m=0.25, n_obs=10)
    }
    res = cal.calibrate_and_gate(episodes, conn, candidate_override=cand)
    assert res.accepted is False
    assert res.reason == "regressed_visit:v2"
    assert load_best_surprise(conn)["v2"] == base_map["v2"] - 0.10


def test_se2_alignment_runs_strictly_before_residual_measurement():
    """Global visit rotation+translation (yaw=20 deg, tx=1.5, tz=-0.8) is absorbed by SE(2)+dy, NOT ResidualPrior."""
    cal = BayesianSleepCalibrator(
        config=BayesianSleepConfig(default_sigma_m=0.25, shrinkage_k=1.0),
        sleep_config=DeepSleepConfig(enable_alignment=True),
    )
    objs_v1 = _make_static_room_objects()
    # Apply a pure rigid SE(2)+dy transform to visit 2 (camera frame drift, NOT object bias!)
    yaw = math.radians(20.0)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    t_xz = np.array([1.5, -0.8], dtype=np.float64)
    dy = 0.25
    objs_v2 = []
    for o in objs_v1:
        xz_rot = R @ np.array([o.xyz[0], o.xyz[2]]) + t_xz
        objs_v2.append(EpisodeObject(label=o.label, xyz=np.array([xz_rot[0], o.xyz[1] + dy, xz_rot[1]]), sigma_m=0.12))

    episodes = [
        EpisodeData(episode_id="v1", space_id=1, timestamp=10.0, objects=objs_v1, geometry_mode="pose_6dof"),
        EpisodeData(episode_id="v2", space_id=1, timestamp=70.0, objects=objs_v2, geometry_mode="pose_6dof"),
    ]
    _, residuals_by_ctx, _ = cal._score_and_collect_replay(episodes, {})
    space_res = residuals_by_ctx.get("mode:pose_6dof|space:1", [])
    assert len(space_res) >= 4
    mean_err = float(np.linalg.norm(np.mean(space_res, axis=0)))
    # Rigid SE(2)+dy shift (~1.7m) must be completely absorbed -> residual near zero!
    assert mean_err < 0.05


def test_unexplained_residual_emits_ticket_without_mutating_code():
    """Large persistent error that calibration cannot fix emits an UnexplainedResidualTicket in SQLite."""
    sleep_cfg = DeepSleepConfig(enable_alignment=False, moved_min_dist_m=0.35, max_match_dist_m=1.5)
    cal = BayesianSleepCalibrator(
        config=BayesianSleepConfig(
            default_sigma_m=0.20,
            unexplained_surprise_thresh=3.0,
            unexplained_mean_err_m=0.60,
            min_ticket_obs=3,
        ),
        sleep_config=sleep_cfg,
    )
    objs_v1 = _make_static_room_objects()
    # Every object jumps by +1.1 m in v2 (cannot be absorbed by max_delta_m=0.50 calibration)
    objs_v2 = _make_static_room_objects(bias_xyz=(1.1, 0.0, 0.0))
    episodes = [
        EpisodeData(episode_id="v1", space_id=2, timestamp=10.0, objects=objs_v1, geometry_mode="depth_none"),
        EpisodeData(episode_id="v2", space_id=2, timestamp=70.0, objects=objs_v2, geometry_mode="depth_none"),
    ]
    conn = sqlite3.connect(":memory:")
    res = cal.calibrate_and_gate(episodes, conn)
    assert len(res.tickets) == 1
    tk = res.tickets[0]
    assert tk.context_key == "mode:depth_none|space:2"
    assert tk.recommended_action == "inspect_core_mechanism_pr"
    assert tk.mean_error_m >= 0.60
    rows = conn.execute("SELECT context_key, action FROM deep_sleep_residual_tickets").fetchall()
    assert rows == [("mode:depth_none|space:2", "inspect_core_mechanism_pr")]


def test_right_hemisphere_sleep_consolidate_wires_bayesian_sleep_and_topology(tmp_path):
    """RightHemisphere.sleep_consolidate() automatically runs DeepSleep + BayesianSleep + room_topology."""
    from hvwe.sdk import RightHemisphere

    db_path = str(tmp_path / "hemi_b2.db")
    hemi = RightHemisphere(memory_path=db_path, lightweight=True)
    hemi.deep_sleep.config.enable_alignment = False

    # Simple 2-room wall/floor structure + 4 visits with small bias/tight noise
    vs = 0.2
    wall_pts, floor_pts = [], []
    for x in np.arange(0.0, 4.0 + 1e-6, vs):
        for z in np.arange(0.0, 4.0 + 1e-6, vs):
            if x <= 0.21 or x >= 3.79 or z <= 0.21 or z >= 3.79:
                wall_pts.append([x, z])
            else:
                floor_pts.append([x, z])
    wall_arr = np.asarray(wall_pts, dtype=np.float64)
    floor_arr = np.asarray(floor_pts, dtype=np.float64)

    rng = np.random.default_rng(7)
    eps = [
        EpisodeData(
            episode_id="v1", space_id=1, timestamp=10.0,
            objects=_make_static_room_objects(),
            wall_xz=wall_arr, floor_xz=floor_arr, geometry_mode="pose_6dof",
        )
    ]
    for i in range(2, 5):
        eps.append(
            EpisodeData(
                episode_id=f"v{i}", space_id=1, timestamp=10.0 + i * 30.0,
                objects=_make_static_room_objects(bias_xyz=(0.06, -0.02, 0.04), noise_std=0.02, rng=rng),
                wall_xz=wall_arr, floor_xz=floor_arr, geometry_mode="pose_6dof",
            )
        )

    out = hemi.sleep_consolidate(episodes=eps)
    assert out["deep_sleep"] is not None
    assert out["bayesian_sleep"] is not None
    assert out["room_topology"] is not None
    assert out["room_topology"]["n_rooms"] == 1
    assert hemi.last_room_topology["n_rooms"] == 1
    cal = hemi.get_sensor_calibration(space_id=1, geometry_mode="pose_6dof")
    assert cal.sigma_m > 0.0


def test_geometry_only_moved_landmark_rejects_far_outlier():
    """Geometry-only 1-to-1 MOVED_LANDMARK rejects >3.5m outliers without visual embeddings."""
    from hvwe.deep_sleep import DeepSleepConsolidator

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig(enable_alignment=False, moved_max_geom_dist_m=3.5))
    ep1 = EpisodeData(
        episode_id="e1", space_id=1, timestamp=1.0,
        objects=[EpisodeObject(label="chair", xyz=np.array([1.0, -0.8, 0.8]))],
        observed_bounds=([-5.0, -3.0, -5.0], [6.0, 3.0, 6.0]),
    )
    ep2 = EpisodeData(
        episode_id="e2", space_id=1, timestamp=2.0,
        objects=[EpisodeObject(label="chair", xyz=np.array([5.2, -0.8, 0.8]))],  # 4.2m outlier
        observed_bounds=([-5.0, -3.0, -5.0], [6.0, 3.0, 6.0]),
    )
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    moved = [a for a in rep.preserved_anomalies if a.get("kind") == "MOVED_LANDMARK"]
    assert moved == []


def test_right_hemisphere_uses_single_shared_sqlite_connection():
    """Hole #1 fix: RightHemisphere shares ONE sqlite3.Connection across all subsystems (incl. :memory:)."""
    from hvwe.sdk import RightHemisphere

    hemi = RightHemisphere(memory_path=":memory:", lightweight=True)
    conn = hemi._shared_conn
    assert hemi.property_memory.conn is conn
    assert hemi.world_history.conn is conn
    assert hemi.deep_sleep.conn is conn
    assert hemi.core.db is conn
    assert hemi.loop.laws.db is conn
    assert hemi.ctrl.predictor.db is conn
    assert hemi.hippocampus.db is conn
    assert hemi.cortical_memory._conn is conn
    hemi.close()


def test_cross_label_synonym_matching_desk_to_table():
    """Hole #5 fix: DeepSleep matches moved furniture across synonyms (desk <-> table)."""
    from hvwe.deep_sleep import DeepSleepConsolidator

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig(enable_alignment=False))
    ep1 = EpisodeData(
        episode_id="e1", space_id=1, timestamp=1.0,
        objects=[EpisodeObject(label="desk", xyz=np.array([1.0, -0.5, 2.0]), size=np.array([0.8, 0.7, 0.6]))],
        observed_bounds=([-3.0, -2.0, -3.0], [5.0, 2.0, 5.0]),
    )
    ep2 = EpisodeData(
        episode_id="e2", space_id=1, timestamp=2.0,
        objects=[EpisodeObject(label="table", xyz=np.array([2.2, -0.5, 2.0]), size=np.array([0.8, 0.7, 0.6]))],
        observed_bounds=([-3.0, -2.0, -3.0], [5.0, 2.0, 5.0]),
    )
    ds.consolidate_episode(ep1)
    rep = ds.consolidate_episode(ep2)
    moved = [a for a in rep.preserved_anomalies if a.get("kind") == "MOVED_LANDMARK"]
    assert len(moved) == 1
    assert abs(moved[0]["shift_m"] - 1.2) < 0.05


def test_unified_eyes_unlatches_static_on_sustained_kettle_move():
    """v18 kettle finding: 1-frame depth glitch stays static, but 3+ shifted frames unlatch is_static."""
    from hvwe.unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig

    eyes = UnifiedEyes(UnifiedEyesConfig(fps=5.0, confirm_frames=3))
    R = np.eye(3, dtype=np.float64)
    cam_t = np.array([0.0, 1.1, 0.0], dtype=np.float64)
    k_pos0 = np.array([0.2, -0.3, 1.5], dtype=np.float64)
    k_he = np.array([0.10, 0.14, 0.10], dtype=np.float64)

    # 8 stationary frames -> confirmed + latched is_static=True
    for i in range(8):
        eyes.step(FramePacket(
            timestamp=i * 0.2,
            detections=[Detection3D("kettle", k_pos0, k_he, confidence=0.85, track_hint=1, uncertainty_m=0.05)],
            camera_pose_world=(R, cam_t),
        ))
    tr = next(iter(eyes.tracks.values()))
    assert tr.confirmed is True
    assert tr.is_static is True

    # 1-frame glitch (+0.5m) then back -> must stay static
    eyes.step(FramePacket(
        timestamp=1.6,
        detections=[Detection3D("kettle", k_pos0 + np.array([0.5, 0.0, 0.0]), k_he, confidence=0.85, track_hint=1, uncertainty_m=0.05)],
        camera_pose_world=(R, cam_t),
    ))
    eyes.step(FramePacket(
        timestamp=1.8,
        detections=[Detection3D("kettle", k_pos0, k_he, confidence=0.85, track_hint=1, uncertainty_m=0.05)],
        camera_pose_world=(R, cam_t),
    ))
    assert tr.is_static is True

    # 4 consecutive frames moved +0.55m -> must unlatch is_static and track new position
    k_pos1 = k_pos0 + np.array([0.55, 0.0, 0.0])
    for j in range(4):
        eyes.step(FramePacket(
            timestamp=2.0 + j * 0.2,
            detections=[Detection3D("kettle", k_pos1, k_he, confidence=0.85, track_hint=1, uncertainty_m=0.05)],
            camera_pose_world=(R, cam_t),
        ))
    assert eyes.stats["static_unlatched"] >= 1
    assert tr.displaced_count >= 1
    assert tr.is_static is False
    assert float(np.linalg.norm(tr.kf.pos - (cam_t + k_pos1))) < 0.25


def test_deep_sleep_handles_5col_scene_graph_camera_trajectory():
    """v19 finding: camera_trajectory with 5 cols [t, x, y, z, yaw] transforms xyz+yaw without reshape error."""
    from hvwe.deep_sleep import DeepSleepConsolidator

    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig(enable_alignment=True))
    # UnifiedEyes canonical format: [t, x, y, z, yaw_rad]
    traj5 = np.array([[0.0, 1.0, 0.2, 2.0, 0.0], [0.2, 1.5, 0.2, 2.5, 0.1]], dtype=np.float64)
    ep = EpisodeData(
        episode_id="e5", space_id=1, timestamp=1.0,
        objects=[EpisodeObject(label="chair", xyz=np.array([1.0, -0.5, 2.0]))],
        camera_trajectory=traj5,
    )
    R = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)  # _rot2_yaw(+90 deg): [z, -x]
    aligned = ds._apply_se2_dy_episode(ep, R, np.array([0.5, -0.5]), 0.1)
    assert aligned.camera_trajectory.shape == (2, 5)
    assert np.allclose(aligned.camera_trajectory[:, 0], traj5[:, 0])
    assert np.allclose(aligned.camera_trajectory[0, 1:4], [2.5, 0.3, -1.5])
    assert abs(aligned.camera_trajectory[0, 4] - (np.pi / 2.0)) < 1e-6
    assert ds._is_position_observed(np.array([1.0, 0.2, 2.0]), ep) is True
