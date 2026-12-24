"""Fast deterministic CPU tests for HVWE v0.3 Part 2: pose_io, geometry_mode,
StructuralMap(ground_y), semantic_2d isolation, eyes wiring, and DeepSleepConsolidator.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from hvwe.anomaly_gate import FamiliarSceneMonitor
from hvwe.contracts import SensoryPulse
from hvwe.deep_sleep import (
    DeepSleepConfig,
    DeepSleepConsolidator,
    EpisodeData,
    EpisodeObject,
)
from hvwe.eyes import (
    CameraIntrinsics,
    Detection3D,
    FramePacket,
    GeometryMode,
    PoseTrack,
    UnifiedEyes,
    UnifiedEyesConfig,
    load_poses,
    parse_eyes_runner_args,
    resolve_focal_length_px,
    resolve_geometry_mode,
)
from hvwe.pose_io import PoseSample, convert_pose_to_hvwe
from hvwe.sdk import RightHemisphere
from hvwe.world_map import StructuralMap


# ------------------------------------------------------------------ 1. pose_io


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def test_camera_intrinsics_scaled():
    intr = CameraIntrinsics(fx=1200.0, fy=1200.0, cx=640.0, cy=360.0, width=1280, height=720, distortion=[0.1, -0.05])
    sc = intr.scaled(640, 360)
    assert math.isclose(sc.fx, 600.0)
    assert math.isclose(sc.fy, 600.0)
    assert math.isclose(sc.cx, 320.0)
    assert math.isclose(sc.cy, 180.0)
    assert (sc.width, sc.height) == (640, 360)
    assert sc.distortion == [0.1, -0.05]


def test_convert_pose_to_hvwe_conventions_and_det():
    # ENU world + OpenCV RDF camera facing North (+Y_enu):
    # cam right = East (+X_enu), cam down = -Up (-Z_enu), cam forward = North (+Y_enu)
    R_enu_cv = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    t_enu = np.array([2.0, 5.0, 1.5], dtype=np.float64)
    R_h, t_h = convert_pose_to_hvwe(R_enu_cv, t_enu, "enu", "opencv_rdf")
    assert np.allclose(R_h, np.eye(3), atol=1e-9)
    assert math.isclose(float(np.linalg.det(R_h)), 1.0, abs_tol=1e-9)
    # ENU (E=2, N=5, U=1.5) -> HVWE (X=2, Y=1.5, Z=5)
    assert np.allclose(t_h, [2.0, 1.5, 5.0], atol=1e-9)

    # ARKit Y-up world + ARKit RUB camera identity -> HVWE identity
    R_ar, t_ar = convert_pose_to_hvwe(np.eye(3), [1.0, 1.4, -3.0], "arkit_yup", "arkit_rub")
    assert np.allclose(R_ar, np.eye(3), atol=1e-9)
    assert math.isclose(float(np.linalg.det(R_ar)), 1.0, abs_tol=1e-9)
    assert np.allclose(t_ar, [1.0, 1.4, 3.0], atol=1e-9)

    # Invalid handedness mismatch (left-handed world with right-handed camera & det(R)=+1) raises
    with pytest.raises(ValueError, match="determinant"):
        convert_pose_to_hvwe(np.eye(3), [0.0, 0.0, 0.0], "hvwe_yup", "opencv_rdf")


def test_pose_track_slerp_linear_and_gap_handling():
    p0 = PoseSample(timestamp=0.0, R_c2w=_rot_y(0.0), t_c2w=np.array([0.0, 1.5, 0.0]))
    p1 = PoseSample(timestamp=0.2, R_c2w=_rot_y(90.0), t_c2w=np.array([2.0, 1.5, 4.0]))
    p2 = PoseSample(timestamp=0.4, R_c2w=_rot_y(90.0), t_c2w=np.array([2.0, 1.5, 4.0]), tracking_ok=False)
    p3 = PoseSample(timestamp=1.5, R_c2w=_rot_y(180.0), t_c2w=np.array([4.0, 1.5, 4.0]))
    track = PoseTrack([p3, p1, p0, p2], source_format="test")

    mid = track.pose_at(0.1, max_gap_s=0.25)
    assert mid is not None
    assert np.allclose(mid.t_c2w, [1.0, 1.5, 2.0], atol=1e-6)
    assert np.allclose(mid.R_c2w, _rot_y(45.0), atol=1e-6)
    assert math.isclose(float(np.linalg.det(mid.R_c2w)), 1.0, abs_tol=1e-9)

    # Bracket touches tracking_ok=False -> None
    assert track.pose_at(0.3, max_gap_s=0.25) is None
    # Gap > max_gap_s -> None
    assert track.pose_at(0.9, max_gap_s=0.25) is None
    assert math.isclose(track.duration_s, 1.5)
    assert track.summary()["n_poses"] == 4
    assert track.summary()["n_tracking_ok"] == 3


def test_load_poses_spectacular_rec_sync_and_auto_zero(tmp_path: Path):
    rec_dir = tmp_path / "spectacular_session"
    rec_dir.mkdir()
    calib = {
        "cameras": [
            {
                "focalLengthX": 960.0,
                "focalLengthY": 960.0,
                "principalPointX": 640.0,
                "principalPointY": 360.0,
                "imageWidth": 1280,
                "imageHeight": 720,
            }
        ]
    }
    (rec_dir / "calibration.json").write_text(json.dumps(calib), encoding="utf-8")

    # Quaternion for R_enu_cv (facing North in ENU with OpenCV RDF cam):
    # R = [[1,0,0],[0,0,1],[0,-1,0]] -> rotation -90 deg about X -> q_xyzw = (-sin(45), 0, 0, cos(45))
    q_north = {"x": -math.sqrt(0.5), "y": 0.0, "z": 0.0, "w": math.sqrt(0.5)}
    t_base = 12345.6  # iOS uptime > 1.0s triggers auto_zero_time
    lines = [
        {"frames": [{"time": t_base + 0.0}, {"time": t_base + 0.1}, {"time": t_base + 0.2}]},
        {"time": t_base + 0.0, "position": {"x": 0.0, "y": 0.0, "z": 0.0}, "orientation": q_north},
        {"time": t_base + 0.2, "pose": {"position": {"x": 1.0, "y": 2.0, "z": 0.0}, "orientation": q_north}},
    ]
    (rec_dir / "data.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")

    track = load_poses(rec_dir, initial_cam_height_m=1.4)
    assert track.source_format == "spectacular_rec"
    assert track.intrinsics is not None
    assert math.isclose(track.intrinsics.fx, 960.0)
    assert track.frame_timestamps is not None
    assert np.allclose(track.frame_timestamps, [0.0, 0.1, 0.2], atol=1e-6)
    assert math.isclose(track.poses[0].timestamp, 0.0, abs_tol=1e-6)

    # Frame 1 uses frame_timestamps[1] = 0.1s (midpoint), ignoring drifted fallback_t=99.0
    pf = track.pose_for_frame(1, fallback_t=99.0)
    assert pf is not None
    assert np.allclose(pf.t_c2w, [0.5, 1.4, 1.0], atol=1e-6)
    assert np.allclose(pf.R_c2w, np.eye(3), atol=1e-6)
    assert math.isclose(float(np.linalg.det(pf.R_c2w)), 1.0, abs_tol=1e-9)
    assert track.pose_mode == "pose_6dof"


def test_load_poses_spectacular_rec_raw_imu_and_frame_intrinsics(tmp_path: Path):
    """Exact real iPhone 16 Spectacular Rec raw IMU schema:
    calibration.json with imuToCamera + data.jsonl with 100 Hz gyro/accel + per-frame calibration.
    """
    rec_dir = tmp_path / "spectacular_iphone16_imu"
    rec_dir.mkdir()
    imu_to_cam = [
        [0, -1, 0, 0],
        [-1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1],
    ]
    calib = {
        "cameras": [
            {
                "principalPointX": 963.32,
                "imageHeight": 1440,
                "focalLengthY": 1445.91,
                "principalPointY": 717.30,
                "model": "pinhole",
                "imuToCamera": imu_to_cam,
                "focalLengthX": 1445.91,
                "imageWidth": 1920,
            }
        ]
    }
    (rec_dir / "calibration.json").write_text(json.dumps(calib), encoding="utf-8")

    # Phone held upright in portrait, pitched slightly down by 15 deg:
    # specific force in IMU frame points UP: [0, g*cos(15), g*sin(15)]
    # Rotate around world UP axis (+u_imu) at -90 deg/s for 1.0s (right turn -> +90 deg yaw in HVWE)
    t_base = 17742.40
    pitch_rad = math.radians(15.0)
    u_imu = np.array([0.0, math.cos(pitch_rad), math.sin(pitch_rad)], dtype=np.float64)
    g_vec = 9.81 * u_imu
    yaw_rate_rad_s = -math.radians(90.0)  # right-hand rule around +UP: -90 deg/s turns camera right (+X)
    omega_vec = yaw_rate_rad_s * u_imu

    lines = []
    # 101 samples at 100 Hz (0.00s .. 1.00s)
    for k in range(101):
        tk = t_base + k * 0.01
        # Inject a brief linear accel spike at k=50 to verify gravity gate ignores ||a|| outside 9.81+-2.0
        a_k = (g_vec + np.array([6.0, 0.0, 0.0])) if k == 50 else g_vec
        lines.append({"time": tk, "sensor": {"type": "accelerometer", "values": a_k.tolist()}})
        lines.append({"time": tk, "sensor": {"type": "gyroscope", "values": omega_vec.tolist()}})
        if k % 2 == 0:
            lines.append({"time": tk + 0.002, "sensor": {"type": "magnetometer", "values": [94.2, 55.5, 28.3]}})

    # Frame lines deliberately inserted out of order relative to sensors & each other to test sorting by "number"
    lines.append(
        {
            "time": t_base + 1.00,
            "number": 2,
            "frames": [
                {
                    "exposureTimeSeconds": 0.01,
                    "calibration": {
                        "focalLengthX": 1460.0,
                        "principalPointX": 963.0,
                        "focalLengthY": 1460.0,
                        "principalPointY": 717.0,
                    },
                    "colorFormat": "rgb",
                    "cameraInd": 0,
                }
            ],
        }
    )
    lines.append(
        {
            "time": t_base + 0.00,
            "number": 0,
            "frames": [
                {
                    "exposureTimeSeconds": 0.01,
                    "calibration": {
                        "focalLengthX": 1445.91,
                        "principalPointX": 963.32,
                        "focalLengthY": 1445.91,
                        "principalPointY": 717.30,
                    },
                    "colorFormat": "rgb",
                    "cameraInd": 0,
                }
            ],
        }
    )
    lines.append(
        {
            "time": t_base + 0.50,
            "number": 1,
            "frames": [
                {
                    "exposureTimeSeconds": 0.01,
                    "calibration": {
                        "focalLengthX": 1452.0,
                        "principalPointX": 963.1,
                        "focalLengthY": 1452.0,
                        "principalPointY": 717.1,
                    },
                    "colorFormat": "rgb",
                    "cameraInd": 0,
                }
            ],
        }
    )
    (rec_dir / "data.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")

    track = load_poses(rec_dir, initial_cam_height_m=1.45)
    assert track.pose_mode == "rotation_3dof"
    assert track.source_format == "spectacular_rec_imu"
    assert len(track.poses) == 101
    assert track.frame_timestamps is not None
    assert np.allclose(track.frame_timestamps, [0.0, 0.5, 1.0], atol=1e-6)
    assert math.isclose(track.duration_s, 1.0, abs_tol=1e-6)

    # Per-frame autofocus intrinsics + scaling + fallback
    i0 = track.intrinsics_for_frame(0)
    i1 = track.intrinsics_for_frame(1, target_w=960, target_h=720)
    i2 = track.intrinsics_for_frame(2)
    i_fb = track.intrinsics_for_frame(99)
    assert i0 is not None and math.isclose(i0.fx, 1445.91, abs_tol=1e-4)
    assert i1 is not None and math.isclose(i1.fx, 726.0, abs_tol=1e-4) and (i1.width, i1.height) == (960, 720)
    assert i2 is not None and math.isclose(i2.fx, 1460.0, abs_tol=1e-4)
    assert i_fb is not None and math.isclose(i_fb.fx, 1445.91, abs_tol=1e-4)

    # Check det(R) == +1, orthogonality, height, gravity pitch, and gyro yaw tracking
    for ps in track.poses:
        assert math.isclose(float(np.linalg.det(ps.R_c2w)), 1.0, abs_tol=1e-9)
        assert np.allclose(ps.R_c2w.T @ ps.R_c2w, np.eye(3), atol=1e-6)
        assert np.allclose(ps.t_c2w, [0.0, 1.45, 0.0], atol=1e-9)

    p0 = track.pose_for_frame(0, fallback_t=99.0)
    p1 = track.pose_for_frame(1, fallback_t=99.0)
    p2 = track.pose_for_frame(2, fallback_t=99.0)
    assert p0 is not None and p1 is not None and p2 is not None

    def _pitch_yaw_deg(R: np.ndarray):
        fwd = R @ np.array([0.0, 0.0, 1.0])
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[1])))))
        yaw = math.degrees(math.atan2(float(fwd[0]), float(fwd[2])))
        return pitch, yaw

    pitch0, yaw0 = _pitch_yaw_deg(p0.R_c2w)
    pitch1, yaw1 = _pitch_yaw_deg(p1.R_c2w)
    pitch2, yaw2 = _pitch_yaw_deg(p2.R_c2w)
    assert math.isclose(pitch0, -15.0, abs_tol=0.5)
    assert math.isclose(yaw0, 0.0, abs_tol=0.5)
    assert math.isclose(pitch1, -15.0, abs_tol=0.5)
    assert math.isclose(yaw1, 45.0, abs_tol=1.0)
    assert math.isclose(pitch2, -15.0, abs_tol=0.5)
    assert math.isclose(yaw2, 90.0, abs_tol=1.0)

    # UnifiedEyes consumes rotation-only (R_c2w, None) without zeroing translation
    ue = UnifiedEyes(config=UnifiedEyesConfig(confirm_frames=1))
    ue.cam_T = np.array([2.5, -1.0], dtype=np.float64)
    ue.step(FramePacket(timestamp=0.5, camera_pose_world=(p1.R_c2w, None)))
    assert ue.cam_R3 is not None and np.allclose(ue.cam_R3, p1.R_c2w, atol=1e-6)
    assert np.allclose(ue.cam_T, [2.5, -1.0], atol=1e-6)


def test_load_poses_json_csv_and_tum(tmp_path: Path):
    # Universal poses.json with all 4 rotation/translation formats
    R45 = _rot_y(45.0)
    T4 = np.eye(4)
    T4[:3, :3] = R45
    T4[:3, 3] = [3.0, 1.2, 4.0]
    pjson = {
        "world_convention": "hvwe_yup",
        "cam_convention": "hvwe_ruf",
        "intrinsics": {"fx": 800, "fy": 800, "cx": 400, "cy": 300, "width": 800, "height": 600},
        "poses": [
            {"timestamp": 0.0, "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "t_xyz": [0.0, 1.2, 0.0]},
            {"timestamp": 0.1, "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "xyz": [1.0, 1.2, 1.0]},
            {"timestamp": 0.2, "R_3x3": R45.tolist(), "t_xyz": [2.0, 1.2, 2.0]},
            {"timestamp": 0.3, "T_4x4": T4.tolist()},
        ],
    }
    jp = tmp_path / "poses.json"
    jp.write_text(json.dumps(pjson), encoding="utf-8")
    tr_j = load_poses(jp)
    assert len(tr_j.poses) == 4
    assert tr_j.intrinsics is not None and tr_j.intrinsics.width == 800
    assert np.allclose(tr_j.poses[3].t_c2w, [3.0, 1.2, 4.0])

    # CSV
    cp = tmp_path / "poses.csv"
    cp.write_text(
        "timestamp,tx,ty,tz,qx,qy,qz,qw,tracking_ok\n"
        "10.0,0.0,1.5,0.0,0,0,0,1,1\n"
        "10.1,1.0,1.5,0.5,0,0,0,1,true\n",
        encoding="utf-8",
    )
    tr_c = load_poses(cp)
    assert len(tr_c.poses) == 2
    assert math.isclose(tr_c.poses[0].timestamp, 0.0)
    assert np.allclose(tr_c.poses[1].t_c2w, [1.0, 1.5, 0.5])

    # TUM .txt
    tp = tmp_path / "traj.txt"
    s2 = math.sqrt(0.5)
    tp.write_text(
        "# timestamp tx ty tz qx qy qz qw\n"
        f"100.0 0.0 0.0 0.0 {-s2} 0.0 0.0 {s2}\n"
        f"100.1 2.0 3.0 0.0 {-s2} 0.0 0.0 {s2}\n",
        encoding="utf-8",
    )
    tr_t = load_poses(tp)
    assert len(tr_t.poses) == 2
    assert np.allclose(tr_t.poses[1].t_c2w, [2.0, 0.0, 3.0], atol=1e-6)
    assert math.isclose(float(np.linalg.det(tr_t.poses[1].R_c2w)), 1.0, abs_tol=1e-9)


# ------------------------------------------------------------------ 2. StructuralMap ground_y


def test_structural_map_ground_y_origin_invariance():
    # VIO origin at camera height (1.4m above floor -> floor at y = -1.4)
    smap = StructuralMap(voxel_size_m=0.20, min_hits=2, ground_y=-1.4)
    cam = np.array([0.0, 0.0, 0.0])
    pts = np.array(
        [
            [0.0, -1.40, 2.0],  # floor (y_rel = 0.0)
            [0.2, -1.35, 2.0],  # floor (y_rel = 0.05)
            [1.0, -0.40, 2.0],  # wall (y_rel = 1.0)
            [0.0, 1.10, 2.0],   # ceiling (y_rel = 2.5)
        ],
        dtype=np.float64,
    )
    for _ in range(3):
        smap.integrate_points(cam, pts, carve_free=True)

    assert len(smap.confirmed_voxels("floor")) >= 2
    assert len(smap.confirmed_voxels("wall")) >= 1
    assert len(smap.confirmed_voxels("ceiling")) >= 1

    # Free ray between cam (0, 0, 0) and wall (1.0, -0.4, 2.0) passes through y_rel ~ 1.2 -> walkable
    fp = smap.traversable_footprint()
    assert len(fp) > 0
    # Wall column (1.0, 2.0) must NOT be in walkable footprint
    wall_dists = np.linalg.norm(fp - np.array([1.0, 2.0]), axis=1)
    assert float(np.min(wall_dists)) >= 0.15


# ------------------------------------------------------------------ 3. GeometryMode & semantic_2d isolation


def test_geometry_mode_resolution_and_semantic_2d_isolation():
    assert resolve_geometry_mode("auto", has_poses=True, has_depth=True) == GeometryMode.SPATIAL_3D
    assert resolve_geometry_mode("auto", has_poses=False, has_depth=True, cam_motion_ok=True) == GeometryMode.SPATIAL_3D
    assert resolve_geometry_mode("auto", has_poses=False, has_depth=True, cam_motion_ok=False) == GeometryMode.SEMANTIC_2D
    assert resolve_geometry_mode("auto", has_poses=True, has_depth=False) == GeometryMode.SEMANTIC_2D
    assert resolve_geometry_mode("semantic_2d", has_poses=True, has_depth=True) == GeometryMode.SEMANTIC_2D
    assert resolve_geometry_mode("spatial_3d", has_poses=False, has_depth=False) == GeometryMode.SPATIAL_3D

    brain = RightHemisphere(memory_path=":memory:", geometry_mode="semantic_2d")
    # Put ego at non-zero position/yaw; semantic_2d must NOT apply 3D ego->world transform
    brain.core.instances[brain.self_id].coords = np.array([5.0, 0.0, 5.0], dtype=np.float32)
    pulse = SensoryPulse(
        source_type_id=4,
        external_ref=42,
        timestamp=1.0,
        coords=np.array([0.4, 0.6, 0.0], dtype=np.float32),
        frame_id="ego",
        name="coffee_mug",
    )
    out = brain._raw_step([pulse], ego_yaw_rad=1.2)
    assert out["decision"]["mode"] == "SEMANTIC_2D"
    assert brain.last_forecast is None
    assert out["dynamometer"] == []
    assert out["world_events"] == []
    assert "focus_iids" in out["neural_field"]
    assert "novelty_sleep" in out["cortical_routing"]
    # WorldHistory & PropertyMemory remain active
    assert brain.world_history.checkout_at(1e12, scene_id="space_1")["commits_replayed"] >= 1
    brain.property_memory.teach_instance("42", "coffee_mug", "fragile", 0.9)
    assert brain.property_memory.get_effective_properties("42", "coffee_mug")

    # 2D coords must never enter MentalWorkspace
    with pytest.raises(RuntimeError):
        brain.load_scene_graph_to_workspace([{"id": 1, "label": "mug", "xyz": [0.4, 0.6, 0.0]}])
    with pytest.raises(RuntimeError):
        brain.imagine_walk_in_scene([0, 0, 0], [1, 0, 1])
    with pytest.raises(RuntimeError):
        brain.imagine_carry_in_scene([0.2, 0.2, 0.2], [0, 0, 0], [1, 0, 1])

    # FamiliarSceneMonitor in semantic_2d skips 3D hazard & displacement, keeps NEW_OBJECT
    mon = FamiliarSceneMonitor(confirm_k=1, window_m=1, geometry_mode="semantic_2d")
    mon.load_baseline([{"id": 42, "label": "coffee_mug", "xyz": [0.1, 0.1, 0.0]}])
    pulses_2d = [
        SensoryPulse(
            source_type_id=4, external_ref=42, timestamp=2.0,
            coords=np.array([9.0, 9.0, 0.0], dtype=np.float32),
            velocity=np.array([-5.0, 0.0, -5.0], dtype=np.float32),
            name="coffee_mug",
        ),
        SensoryPulse(
            source_type_id=4, external_ref=99, timestamp=2.0,
            coords=np.array([0.5, 0.5, 0.0], dtype=np.float32),
            name="backpack",
        ),
    ]
    step2 = brain._raw_step(pulses_2d)
    res_mon = mon.observe_step(brain, step2, pulses_2d, tick=2)
    kinds = {e["kind"] for e in res_mon["newly_confirmed"]}
    assert "DYNAMIC_HAZARD" not in kinds
    assert "DISPLACED_OBJECT" not in kinds
    assert "NEW_OBJECT" in kinds


# ------------------------------------------------------------------ 4. eyes & eyes_runner wiring


def test_eyes_focal_priority_cli_and_external_pose_wiring():
    # Priority-0 external focal beats DepthPro, VP, and people
    f, src = resolve_focal_length_px(
        default_focal_px=700.0,
        width=1280,
        height=720,
        depth_focal_px=910.0,
        vp_focal_px=850.0,
        people_focal_px=880.0,
        external_focal_px=1024.5,
    )
    assert math.isclose(f, 1024.5) and src == "external"

    # Without external focal -> falls back to DepthPro
    f2, src2 = resolve_focal_length_px(
        default_focal_px=700.0, width=1280, height=720, depth_focal_px=910.0
    )
    assert math.isclose(f2, 910.0) and src2 == "depth_pro"

    # CLI args + env fallback
    p_cli, m_cli = parse_eyes_runner_args(
        argv=["--poses", "/tmp/rec", "--geometry-mode", "semantic_2d", "--ignored", "x"],
        env={},
    )
    assert (p_cli, m_cli) == ("/tmp/rec", "semantic_2d")
    p_env, m_env = parse_eyes_runner_args(
        argv=[],
        env={"HVWE_POSES_PATH": "/data/poses.json", "HVWE_GEOMETRY_MODE": "spatial_3d"},
    )
    assert (p_env, m_env) == ("/data/poses.json", "spatial_3d")
    assert parse_eyes_runner_args(argv=[], env={}) == (None, "auto")

    # UnifiedEyes consumes external 6-DoF pose cleanly and keeps monocular fallback
    ue = UnifiedEyes(config=UnifiedEyesConfig(confirm_frames=1))
    R_ext = _rot_y(30.0)
    t_ext = np.array([1.2, 1.5, 2.5], dtype=np.float64)
    track = PoseTrack([PoseSample(0.0, R_ext, t_ext)], frame_timestamps=[0.0])
    ps = track.pose_for_frame(0, fallback_t=0.0)
    assert ps is not None
    ue.step(FramePacket(timestamp=0.0, camera_pose_world=(ps.R_c2w, ps.t_c2w)))
    assert ue.cam_R3 is not None and np.allclose(ue.cam_R3, R_ext)
    assert ue.cam_T3 is not None and np.allclose(ue.cam_T3, t_ext)

    # Monocular fallback (camera_pose_world=None) clears cam_R3 cleanly
    ue.step(
        FramePacket(
            timestamp=0.2,
            detections=[
                Detection3D(
                    label="chair",
                    center_cam=np.array([0.0, 0.0, 2.0]),
                    half_extents=np.array([0.25, 0.4, 0.25]),
                    confidence=0.9,
                )
            ],
        )
    )
    assert ue.cam_R3 is None


# ------------------------------------------------------------------ 5. 30-min 3-visit Deep Sleep replay


def test_deep_sleep_three_visit_replay_and_sqlite_persistence(tmp_path: Path):
    rng = np.random.default_rng(2026)
    db_file = str(tmp_path / "garage_world.db")
    brain = RightHemisphere(memory_path=db_file)
    bounds = ([-1.0, -0.5, -1.0], [10.0, 3.0, 10.0])

    # True positions in garage (arbitrary labels: zero hardcoded class lists)
    true_pos = {
        "workbench": np.array([1.0, 0.4, 2.0]),
        "shelf": np.array([5.0, 1.0, 2.0]),
        "compressor": np.array([8.0, 0.5, 6.0]),   # confirmed in V1+V2, missing in V3
        "toolbox": np.array([2.5, 0.2, 4.0]),      # moved +2.0m in V2
        "cardboard_box": np.array([4.0, 0.2, 5.0]),  # transient ghost (only V1)
        "bicycle": np.array([6.5, 0.6, 3.5]),      # new in V2, confirmed in V3
    }

    def noisy(name: str, scale: float = 0.18) -> np.ndarray:
        return true_pos[name] + rng.normal(0.0, scale, size=3)

    # Visit 1 (t = 0s): workbench, shelf, compressor, toolbox, cardboard_box
    ep1 = EpisodeData(
        episode_id="visit_1",
        space_id=1,
        timestamp=0.0,
        observed_bounds=bounds,
        objects=[
            EpisodeObject("workbench", noisy("workbench", 0.15), sigma_m=0.25),
            EpisodeObject("shelf", noisy("shelf", 0.15), sigma_m=0.25),
            EpisodeObject("compressor", noisy("compressor", 0.15), sigma_m=0.25),
            EpisodeObject("toolbox", true_pos["toolbox"].copy(), sigma_m=0.20),
            EpisodeObject("cardboard_box", true_pos["cardboard_box"].copy(), sigma_m=0.25),
        ],
    )
    rep1 = brain.sleep_consolidate(episodes=ep1)["deep_sleep"]
    assert rep1["created_count"] == 5
    sigma_v1 = {lm.label: lm.sigma_m for lm in brain.deep_sleep.get_landmarks(1)}

    # Visit 2 (t = 900s / 15 min):
    # - workbench, shelf, compressor seen with noise -> fused & promoted to static_landmark
    # - toolbox moved by +2.0m -> MOVED_LANDMARK & classified movable
    # - cardboard_box absent inside observed_bounds -> transient & pruned
    # - bicycle appears -> NEW_LANDMARK
    toolbox_new = true_pos["toolbox"] + np.array([2.0, 0.0, 0.0])
    ep2 = EpisodeData(
        episode_id="visit_2",
        space_id=1,
        timestamp=900.0,
        observed_bounds=bounds,
        objects=[
            EpisodeObject("workbench", noisy("workbench", 0.15), sigma_m=0.25),
            EpisodeObject("shelf", noisy("shelf", 0.15), sigma_m=0.25),
            EpisodeObject("compressor", noisy("compressor", 0.15), sigma_m=0.25),
            EpisodeObject("toolbox", toolbox_new, sigma_m=0.20),
            EpisodeObject("bicycle", noisy("bicycle", 0.15), sigma_m=0.25),
        ],
    )
    rep2 = brain.sleep_consolidate(episodes=ep2)["deep_sleep"]
    assert rep2["merged_count"] == 3
    assert rep2["pruned_noise"] == 1
    assert rep2["world_commits_recorded"] == 1
    anom2_kinds = {a["kind"] for a in rep2["preserved_anomalies"]}
    assert "MOVED_LANDMARK" in anom2_kinds
    assert "NEW_LANDMARK" in anom2_kinds

    lms_v2 = {lm.label: lm for lm in brain.deep_sleep.get_landmarks(1)}
    assert "cardboard_box" not in lms_v2  # ghost pruned
    assert lms_v2["workbench"].permanence == "static_landmark"
    assert lms_v2["shelf"].permanence == "static_landmark"
    assert lms_v2["compressor"].permanence == "static_landmark"
    assert lms_v2["toolbox"].permanence == "movable"
    assert lms_v2["workbench"].sigma_m < sigma_v1["workbench"]

    # Visit 3 (t = 1800s / 30 min):
    # - workbench, shelf, bicycle, toolbox (at new spot) seen again
    # - compressor MISSING -> MISSING_LANDMARK anomaly preserved, NOT pruned (was confirmed static!)
    ep3 = EpisodeData(
        episode_id="visit_3",
        space_id=1,
        timestamp=1800.0,
        observed_bounds=bounds,
        objects=[
            EpisodeObject("workbench", noisy("workbench", 0.15), sigma_m=0.25),
            EpisodeObject("shelf", noisy("shelf", 0.15), sigma_m=0.25),
            EpisodeObject("toolbox", toolbox_new + rng.normal(0.0, 0.10, size=3), sigma_m=0.20),
            EpisodeObject("bicycle", noisy("bicycle", 0.15), sigma_m=0.25),
        ],
    )
    rep3 = brain.sleep_consolidate(episodes=ep3)["deep_sleep"]
    assert rep3["merged_count"] == 4
    assert rep3["pruned_noise"] == 0
    anom3_kinds = {a["kind"] for a in rep3["preserved_anomalies"]}
    assert "MISSING_LANDMARK" in anom3_kinds

    lms_v3 = {lm.label: lm for lm in brain.deep_sleep.get_landmarks(1)}
    assert len(lms_v3) == 5  # duplicate-free: workbench, shelf, compressor, toolbox, bicycle
    assert lms_v3["compressor"].status == "missing"  # preserved, NOT forgotten!
    assert lms_v3["bicycle"].permanence == "static_landmark"
    # Monotonic positional sigma tightening across all 3 visits
    assert lms_v3["workbench"].sigma_m < lms_v2["workbench"].sigma_m < sigma_v1["workbench"]
    assert lms_v3["shelf"].sigma_m < lms_v2["shelf"].sigma_m < sigma_v1["shelf"]

    # Close and reopen SQLite DB -> verify full persistence across restarts
    brain.close()
    conn2 = sqlite3.connect(db_file)
    try:
        ds2 = DeepSleepConsolidator(conn2)
        persisted = {lm.label: lm for lm in ds2.get_landmarks(1)}
        assert set(persisted.keys()) == {"workbench", "shelf", "compressor", "toolbox", "bicycle"}
        assert math.isclose(persisted["workbench"].sigma_m, lms_v3["workbench"].sigma_m, rel_tol=1e-6)
        assert persisted["toolbox"].permanence == "movable"
        assert persisted["compressor"].status == "missing"
    finally:
        conn2.close()


def test_deep_sleep_unobserved_zero_penalty_and_visual_moved():
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig())

    emb_a = np.array([1.0, 0.0, 0.0, 0.0])
    emb_b = np.array([0.0, 1.0, 0.0, 0.0])
    ep1 = EpisodeData(
        episode_id="e1",
        space_id=1,
        timestamp=0.0,
        objects=[
            EpisodeObject("lamp", np.array([0.0, 0.5, 0.0]), visual_emb=emb_a),
            EpisodeObject("far_statue", np.array([50.0, 1.0, 50.0])),
        ],
    )
    ds.consolidate_episode(ep1)

    # Visit 2: no coverage info -> far_statue unseen = unobserved (ZERO absence penalty!)
    # lamp moved with matching visual embedding (cos=1.0 >= 0.75) -> MOVED_LANDMARK
    ep2 = EpisodeData(
        episode_id="e2",
        space_id=1,
        timestamp=60.0,
        objects=[
            EpisodeObject("lamp", np.array([3.0, 0.5, 0.0]), visual_emb=emb_a),
            EpisodeObject("lamp", np.array([6.0, 0.5, 0.0]), visual_emb=emb_b),  # different lamp
        ],
    )
    rep2 = ds.consolidate_episode(ep2)
    assert any(a["kind"] == "MOVED_LANDMARK" and a["label"] == "lamp" for a in rep2.preserved_anomalies)
    lms = {lm.label: lm for lm in ds.get_landmarks(1) if lm.label == "far_statue"}
    assert lms["far_statue"].visits_absent == 0
    assert lms["far_statue"].presence_beta == 1.0
    conn.close()
