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
    AlignmentInfo,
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
    depth_focal_scale_factor,
    load_poses,
    parse_eyes_runner_args,
    resolve_focal_length_px,
    resolve_geometry_mode,
)
from hvwe.ground import fit_floor_6dof, ray_floor
from hvwe.pose_io import (
    PoseSample,
    _rotmat_to_quat_xyzw,
    convert_pose_to_hvwe,
    detect_upright_rotation_cw_deg,
    rotate_intrinsics,
    rotate_pose_track_upright,
)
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


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_upright_rotation_detection_and_guards():
    def _track_with_cam_up(u_c_target: np.ndarray) -> PoseTrack:
        # Construct R_c2w in SO(3) whose row 1 (world-up in camera frame) equals u_c_target
        u = np.asarray(u_c_target, dtype=np.float64)
        u = u / float(np.linalg.norm(u))
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        r0 = np.cross(u, ref)
        r0 /= float(np.linalg.norm(r0))
        r2 = np.cross(r0, u)
        r2 /= float(np.linalg.norm(r2))
        R_c2w = np.vstack([r0, u, r2])
        assert math.isclose(float(np.linalg.det(R_c2w)), 1.0, abs_tol=1e-9)
        return PoseTrack([PoseSample(0.0, R_c2w, np.zeros(3)), PoseSample(0.1, _rot_y(35.0) @ R_c2w, np.zeros(3))])

    # Normal upright (0° and mild roll 18°) -> 0
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([0.0, 1.0, 0.0])) == 0
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([math.sin(math.radians(18.0)), math.cos(math.radians(18.0)), 0.0])) == 0

    # Floor on right (+u), ceiling/world-up on left (-u) -> 90° CW
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([-0.966, 0.05, -0.25])) == 90

    # Ceiling/world-up on right (+u), floor on left (-u) -> 270° CW (90° CCW)
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([0.98, -0.05, -0.15])) == 270

    # Upside-down: ceiling at bottom (+v / -Y_c) -> 180°
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([0.05, -0.98, -0.15])) == 180

    # Straight-down / straight-up guard (hypot(ux, uy) < 0.35) -> 0
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([-0.20, 0.0, 0.98])) == 0
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([0.0, -0.15, -0.988])) == 0

    # Ambiguous 45° tilt (outside +-35° of 0/90/180/270) -> 0
    assert detect_upright_rotation_cw_deg(_track_with_cam_up([-math.sqrt(0.5), math.sqrt(0.5), 0.0])) == 0


def test_rotate_intrinsics_and_exact_3d_ray_invariance():
    # Asymmetric intrinsics on 1920x1440 (non-square, fx != fy, off-center cx/cy)
    intr = CameraIntrinsics(fx=1445.91, fy=1452.30, cx=963.32, cy=717.30, width=1920, height=1440)

    # Check exact swapped intrinsics for 90, 180, 270
    i90 = rotate_intrinsics(intr, 90)
    assert (i90.width, i90.height) == (1440, 1920)
    assert math.isclose(i90.fx, intr.fy) and math.isclose(i90.fy, intr.fx)
    assert math.isclose(i90.cx, (1440 - 1) - 717.30) and math.isclose(i90.cy, 963.32)

    i270 = rotate_intrinsics(intr, 270)
    assert (i270.width, i270.height) == (1440, 1920)
    assert math.isclose(i270.fx, intr.fy) and math.isclose(i270.fy, intr.fx)
    assert math.isclose(i270.cx, 717.30) and math.isclose(i270.cy, (1920 - 1) - 963.32)

    i180 = rotate_intrinsics(intr, 180)
    assert (i180.width, i180.height) == (1920, 1440)
    assert math.isclose(i180.fx, intr.fx) and math.isclose(i180.fy, intr.fy)
    assert math.isclose(i180.cx, (1920 - 1) - 963.32) and math.isclose(i180.cy, (1440 - 1) - 717.30)

    # Arbitrary 3D camera pose (yaw + pitch + roll=-90° -> ceiling on left -u, floor on right +u)
    R_raw = _rot_y(37.0) @ _rot_x(-14.0) @ _rot_z(-90.0)
    intr_f1 = CameraIntrinsics(fx=1460.0, fy=1465.0, cx=961.0, cy=719.0, width=1920, height=1440)
    track = PoseTrack(
        poses=[PoseSample(0.0, R_raw, np.array([1.2, 1.5, -0.8]))],
        intrinsics=intr,
        frame_timestamps=[0.0, 0.1],
        frame_intrinsics=[intr, intr_f1],
        source_format="test",
        pose_mode="pose_6dof",
    )

    # Raw pixels (u, v) and their exact cv2.rotate mappings
    pixels = [(0.0, 0.0), (1919.0, 0.0), (320.5, 1100.25), (1540.0, 412.75), (963.32, 717.30)]

    def _rot_pixel(u: float, v: float, W: int, H: int, deg: int):
        if deg == 0:
            return u, v
        if deg == 90:
            return (H - 1.0) - v, u
        if deg == 180:
            return (W - 1.0) - u, (H - 1.0) - v
        if deg == 270:
            return v, (W - 1.0) - u
        raise AssertionError(deg)

    def _world_ray(u: float, v: float, K: CameraIntrinsics, R_c2w: np.ndarray) -> np.ndarray:
        d_c = np.array([(u - K.cx) / K.fx, (K.cy - v) / K.fy, 1.0], dtype=np.float64)
        d_w = R_c2w @ d_c
        return d_w / float(np.linalg.norm(d_w))

    for deg in (0, 90, 180, 270):
        rtrack = rotate_pose_track_upright(track, deg)
        R_rot = rtrack.poses[0].R_c2w
        assert math.isclose(float(np.linalg.det(R_rot)), 1.0, abs_tol=1e-9)
        assert np.allclose(R_rot.T @ R_rot, np.eye(3), atol=1e-9)
        assert np.allclose(rtrack.poses[0].t_c2w, track.poses[0].t_c2w, atol=1e-9)

        K_rot = rtrack.intrinsics_for_frame(0)
        K_rot_f1 = rtrack.intrinsics_for_frame(1)
        assert K_rot is not None and K_rot_f1 is not None
        assert K_rot_f1.width == K_rot.width and K_rot_f1.height == K_rot.height

        for u, v in pixels:
            u2, v2 = _rot_pixel(u, v, intr.width, intr.height, deg)
            ray_orig = _world_ray(u, v, intr, R_raw)
            ray_rot = _world_ray(u2, v2, K_rot, R_rot)
            assert np.allclose(ray_rot, ray_orig, atol=1e-6)

    # Rotating a 90° sideways track upright makes detect_upright_rotation_cw_deg return 0
    assert detect_upright_rotation_cw_deg(track) == 90
    upright_track = rotate_pose_track_upright(track, 90)
    assert detect_upright_rotation_cw_deg(upright_track) == 0


def test_load_poses_spectacular_ai_vio_6dof_and_frame_metadata(tmp_path: Path):
    """Spectacular Rec directory with calibration.json + data.jsonl + vio_poses.jsonl:
    prefers 6-DoF VIO poses, preserves frame_timestamps & per-frame intrinsics,
    and handles both IMU-frame and camera-frame VIO JSONL schemas identically.
    """
    rec_dir = tmp_path / "spectacular_vio_session"
    rec_dir.mkdir()

    # Real iPhone 16 imuToCamera rotation + small non-zero lever arm
    R_i2c = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    t_i2c = np.array([0.02, -0.01, 0.005], dtype=np.float64)
    T_i2c = np.eye(4, dtype=np.float64)
    T_i2c[:3, :3] = R_i2c
    T_i2c[:3, 3] = t_i2c

    calib = {
        "cameras": [
            {
                "focalLengthX": 1445.91,
                "focalLengthY": 1445.91,
                "principalPointX": 963.32,
                "principalPointY": 717.30,
                "imageWidth": 1920,
                "imageHeight": 1440,
                "imuToCamera": T_i2c.tolist(),
            }
        ]
    }
    (rec_dir / "calibration.json").write_text(json.dumps(calib), encoding="utf-8")

    t_base = 5000.0
    # data.jsonl has raw IMU + out-of-order frame timestamps & per-frame autofocus calibration
    data_lines = [
        {"time": t_base + 0.0, "sensor": {"type": "gyroscope", "values": [0.0, 0.0, 0.0]}},
        {"time": t_base + 0.0, "sensor": {"type": "accelerometer", "values": [0.0, 9.81, 0.0]}},
        {
            "time": t_base + 0.2,
            "number": 1,
            "frames": [{"cameraInd": 0, "calibration": {"focalLengthX": 1455.0, "focalLengthY": 1455.0, "principalPointX": 963.0, "principalPointY": 717.0}}],
        },
        {
            "time": t_base + 0.0,
            "number": 0,
            "frames": [{"cameraInd": 0, "calibration": {"focalLengthX": 1445.91, "focalLengthY": 1445.91, "principalPointX": 963.32, "principalPointY": 717.30}}],
        },
        {
            "time": t_base + 0.4,
            "number": 2,
            "frames": [{"cameraInd": 0, "calibration": {"focalLengthX": 1462.0, "focalLengthY": 1462.0, "principalPointX": 962.5, "principalPointY": 717.5}}],
        },
    ]
    (rec_dir / "data.jsonl").write_text("\n".join(json.dumps(x) for x in data_lines), encoding="utf-8")

    # Ground-truth ENU IMU-to-world pose -> corresponding OpenCV RDF camera-to-world pose
    # IMU held upright in portrait facing North: R_i2w = I_3 in ENU? Let's use a general SO(3) rotation!
    R_i2w = _rot_z(25.0) @ _rot_x(10.0)
    t_i2w = np.array([1.0, 2.0, 1.5], dtype=np.float64)
    q_i2w = _rotmat_to_quat_xyzw(R_i2w)
    q_i2w_d = {"x": float(q_i2w[0]), "y": float(q_i2w[1]), "z": float(q_i2w[2]), "w": float(q_i2w[3])}
    p_i2w_d = {"x": float(t_i2w[0]), "y": float(t_i2w[1]), "z": float(t_i2w[2])}

    R_c2w_enu = R_i2w @ R_i2c.T
    t_c2w_enu = t_i2w - R_c2w_enu @ t_i2c
    q_c2w = _rotmat_to_quat_xyzw(R_c2w_enu)
    q_c2w_d = {"x": float(q_c2w[0]), "y": float(q_c2w[1]), "z": float(q_c2w[2]), "w": float(q_c2w[3])}
    p_c2w_d = {"x": float(t_c2w_enu[0]), "y": float(t_c2w_enu[1]), "z": float(t_c2w_enu[2])}
    T_c2w_4x4 = np.eye(4, dtype=np.float64)
    T_c2w_4x4[:3, :3] = R_c2w_enu
    T_c2w_4x4[:3, 3] = t_c2w_enu

    # All 5 VIO schemas representing the EXACT same physical camera pose at t = 0.0 .. 0.4
    vio_lines = [
        {"time": t_base + 0.0, "position": p_i2w_d, "orientation": q_i2w_d},  # flat IMU-frame
        {"time": t_base + 0.1, "pose": {"position": p_i2w_d, "orientation": q_i2w_d}, "frame": "imu"},  # nested IMU-frame
        {"time": t_base + 0.2, "frame": "camera", "position": p_c2w_d, "orientation": q_c2w_d},  # explicit camera-frame
        {"time": t_base + 0.3, "cameraPose": {"position": p_c2w_d, "orientation": q_c2w_d}},  # cameraPose dict
        {"time": t_base + 0.4, "cameraToWorld": T_c2w_4x4.tolist()},  # 4x4 cameraToWorld
    ]
    vio_path = rec_dir / "vio_poses.jsonl"
    vio_path.write_text("\n".join(json.dumps(x) for x in vio_lines), encoding="utf-8")

    # 1. Load directory -> auto-prefers vio_poses.jsonl over raw IMU in data.jsonl
    track_dir = load_poses(rec_dir)
    assert track_dir.pose_mode == "pose_6dof"
    assert track_dir.source_format == "spectacular_ai_vio"
    assert len(track_dir.poses) == 5
    assert track_dir.frame_timestamps is not None
    assert np.allclose(track_dir.frame_timestamps, [0.0, 0.2, 0.4], atol=1e-6)

    # Per-frame autofocus intrinsics preserved from data.jsonl + calibration.json
    fi0 = track_dir.intrinsics_for_frame(0)
    fi1 = track_dir.intrinsics_for_frame(1)
    fi2 = track_dir.intrinsics_for_frame(2)
    assert fi0 is not None and math.isclose(fi0.fx, 1445.91, abs_tol=1e-4)
    assert fi1 is not None and math.isclose(fi1.fx, 1455.0, abs_tol=1e-4)
    assert fi2 is not None and math.isclose(fi2.fx, 1462.0, abs_tol=1e-4)

    # Every schema (IMU-frame and camera-frame) yields the exact same HVWE camera pose
    R_ref, t_ref = convert_pose_to_hvwe(R_c2w_enu, t_c2w_enu, "enu", "opencv_rdf")
    for ps in track_dir.poses:
        assert math.isclose(float(np.linalg.det(ps.R_c2w)), 1.0, abs_tol=1e-9)
        assert np.allclose(ps.R_c2w, R_ref, atol=1e-6)
        assert np.allclose(ps.t_c2w, t_ref, atol=1e-6)

    # 2. Passing vio_poses.jsonl directly also discovers sibling calibration.json + data.jsonl
    track_file = load_poses(vio_path)
    assert track_file.pose_mode == "pose_6dof"
    assert track_file.source_format == "spectacular_ai_vio"
    assert track_file.frame_timestamps is not None
    assert np.allclose(track_file.frame_timestamps, [0.0, 0.2, 0.4], atol=1e-6)
    assert track_file.intrinsics_for_frame(1) is not None
    assert math.isclose(track_file.intrinsics_for_frame(1).fx, 1455.0, abs_tol=1e-4)
    assert np.allclose(track_file.poses[0].R_c2w, R_ref, atol=1e-6)
    assert np.allclose(track_file.poses[0].t_c2w, t_ref, atol=1e-6)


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
    # - cardboard_box absent inside observed_bounds (1st absence) -> survives until 2nd absence (prune_transient_min_absent=2)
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
    assert rep2["pruned_noise"] == 0
    assert rep2["world_commits_recorded"] == 1
    anom2_kinds = {a["kind"] for a in rep2["preserved_anomalies"]}
    assert "MOVED_LANDMARK" in anom2_kinds
    assert "NEW_LANDMARK" in anom2_kinds

    lms_v2 = {lm.label: lm for lm in brain.deep_sleep.get_landmarks(1)}
    assert "cardboard_box" in lms_v2 and lms_v2["cardboard_box"].visits_absent == 1
    assert lms_v2["workbench"].permanence == "static_landmark"
    assert lms_v2["shelf"].permanence == "static_landmark"
    assert lms_v2["compressor"].permanence == "static_landmark"
    assert lms_v2["toolbox"].permanence == "movable"
    assert lms_v2["workbench"].sigma_m < sigma_v1["workbench"]

    # Visit 3 (t = 1800s / 30 min):
    # - workbench, shelf, bicycle, toolbox (at new spot) seen again
    # - cardboard_box absent a 2nd time -> now pruned as transient ghost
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
    assert rep3["pruned_noise"] == 1
    anom3_kinds = {a["kind"] for a in rep3["preserved_anomalies"]}
    assert "MISSING_LANDMARK" in anom3_kinds

    lms_v3 = {lm.label: lm for lm in brain.deep_sleep.get_landmarks(1)}
    assert "cardboard_box" not in lms_v3  # ghost pruned after 2 observed absences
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


# ------------------------------------------------------------------ 6. SpatialCapture ARKit 6-DoF


def test_load_poses_spatialcapture_arkit_synthetic_and_upright_6dof(tmp_path: Path):
    parent = tmp_path / "sc_parent"
    take_dir = parent / "take_01"
    take_dir.mkdir(parents=True)

    manifest = {
        "app": "SpatialCapture",
        "frames": "frames.jsonl",
        "videoWidth": 1920,
        "videoHeight": 1440,
        "worldCoordinates": "ARKit right-handed, +Y up, meters; local session origin",
        "cameraCoordinates": "ARKit/OpenGL: +X right, +Y up, -Z forward; native landscape camera image",
    }
    (take_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Frame 0: phone held vertically (world-up = [-1, 0, 0] in ARKit camera), looking along ARKit -Z_w (+Z_hvwe)
    # R_arkit: +X_c -> -Y_w, +Y_c -> +X_w, +Z_c -> +Z_w (det == +1)
    T0 = [
        [0.0, 1.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 0.12],
        [0.0, 0.0, 1.0, -2.5],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # Frame 1: same vertical roll, yawed -90 deg about +Y_w in ARKit (camera looks toward +X_w)
    # R_y(-90) @ R_roll = [[0,0,-1],[0,1,0],[1,0,0]] @ [[0,1,0],[-1,0,0],[0,0,1]]
    #                   = [[0,0,-1],[-1,0,0],[0,1,0]] (det == +1)
    T1 = [
        [0.0, 0.0, -1.0, 2.0],
        [-1.0, 0.0, 0.0, 0.15],
        [0.0, 1.0, 0.0, -3.5],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # Frame 2: tracking lost ("notAvailable")
    T2 = [
        [0.0, 1.0, 0.0, 2.0],
        [-1.0, 0.0, 0.0, 0.15],
        [0.0, 0.0, 1.0, -3.5],
        [0.0, 0.0, 0.0, 1.0],
    ]

    K0 = [[1456.0, 0.0, 963.0], [0.0, 1456.0, 717.0], [0.0, 0.0, 1.0]]
    K1 = [[1450.0, 0.0, 962.0], [0.0, 1450.0, 718.0], [0.0, 0.0, 1.0]]

    rows = [
        {
            "index": 0,
            "timestamp": 0.0,
            "cameraToWorld": T0,
            "intrinsics": K0,
            "imageWidth": 1920,
            "imageHeight": 1440,
            "trackingState": "normal",
        },
        {
            "index": 1,
            "timestamp": 0.1,
            "cameraToWorld": T1,
            "intrinsics": K1,
            "imageWidth": 1920,
            "imageHeight": 1440,
            "trackingState": "normal",
        },
        {
            "index": 2,
            "timestamp": 0.2,
            "cameraToWorld": T2,
            "intrinsics": K1,
            "imageWidth": 1920,
            "imageHeight": 1440,
            "trackingState": "notAvailable",
        },
    ]
    (take_dir / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # Auto-detection works from session folder, frames.jsonl directly, and parent folder
    tr_dir = load_poses(take_dir)
    tr_file = load_poses(take_dir / "frames.jsonl")
    tr_parent = load_poses(parent)

    for tr in (tr_dir, tr_file, tr_parent):
        assert tr.source_format == "spatialcapture_arkit"
        assert tr.pose_mode == "pose_6dof"
        assert len(tr.poses) == 3
        assert tr.poses[0].tracking_ok is True
        assert tr.poses[1].tracking_ok is True
        assert tr.poses[2].tracking_ok is False
        for ps in tr.poses:
            assert math.isclose(float(np.linalg.det(ps.R_c2w)), 1.0, abs_tol=1e-9)
            assert np.allclose(ps.R_c2w.T @ ps.R_c2w, np.eye(3), atol=1e-6)

    # Known ARKit poses map to exact HVWE poses (Z flips in world & camera -> det stays +1)
    # Frame 0: t_hvwe = [1.0, 0.12, +2.5], R_hvwe = [[0,1,0],[-1,0,0],[0,0,1]]
    assert np.allclose(tr_dir.poses[0].t_c2w, [1.0, 0.12, 2.5], atol=1e-9)
    assert np.allclose(tr_dir.poses[0].R_c2w, [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-9)
    # Frame 1: t_hvwe = [2.0, 0.15, +3.5], camera +Z_hvwe (forward) points along +X_hvwe
    expected_R1 = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    assert np.allclose(tr_dir.poses[1].t_c2w, [2.0, 0.15, 3.5], atol=1e-9)
    assert np.allclose(tr_dir.poses[1].R_c2w, expected_R1, atol=1e-9)
    assert np.allclose(tr_dir.poses[1].R_c2w @ np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0], atol=1e-9)

    # Per-frame intrinsics
    i0 = tr_dir.intrinsics_for_frame(0)
    i1 = tr_dir.intrinsics_for_frame(1)
    assert i0 is not None and math.isclose(i0.fx, 1456.0) and (i0.width, i0.height) == (1920, 1440)
    assert i1 is not None and math.isclose(i1.fx, 1450.0)

    # Gravity upright auto-rotation detects +90 deg CW, keeps t_c2w, and preserves world rays
    rot_deg = detect_upright_rotation_cw_deg(tr_dir)
    assert rot_deg == 90
    tr_up = rotate_pose_track_upright(tr_dir, rot_deg)
    assert tr_up.pose_mode == "pose_6dof"
    assert tr_up.source_format == "spatialcapture_arkit"
    for p_orig, p_up in zip(tr_dir.poses, tr_up.poses):
        assert np.allclose(p_up.t_c2w, p_orig.t_c2w, atol=1e-12)
        assert math.isclose(float(np.linalg.det(p_up.R_c2w)), 1.0, abs_tol=1e-9)

    # Verify exact 3D world ray invariance under 90 deg CW pixel rotation: (u', v') = (H - 1 - v, u)
    intr_orig = tr_dir.intrinsics_for_frame(0)
    intr_up = tr_up.intrinsics_for_frame(0)
    assert intr_orig is not None and intr_up is not None
    assert (intr_up.width, intr_up.height) == (1440, 1920)
    for u, v in ((963.0, 717.0), (400.0, 300.0), (1500.0, 1100.0)):
        u_p = (intr_orig.height - 1) - v
        v_p = u
        d_orig = np.array(
            [(u - intr_orig.cx) / intr_orig.fx, (intr_orig.cy - v) / intr_orig.fy, 1.0],
            dtype=np.float64,
        )
        d_up = np.array(
            [(u_p - intr_up.cx) / intr_up.fx, (intr_up.cy - v_p) / intr_up.fy, 1.0],
            dtype=np.float64,
        )
        ray_w_orig = tr_dir.poses[0].R_c2w @ d_orig
        ray_w_up = tr_up.poses[0].R_c2w @ d_up
        assert np.allclose(ray_w_up, ray_w_orig, atol=1e-9)

    # Full 6-DoF poses in UnifiedEyes are never overridden by VO / default height
    ue = UnifiedEyes(config=UnifiedEyesConfig(confirm_frames=1, cam_height_m=1.60))
    for k in (0, 1):
        ps = tr_up.pose_for_frame(k, fallback_t=float(k) * 0.1)
        assert ps is not None
        ue.step(FramePacket(timestamp=ps.timestamp, camera_pose_world=(ps.R_c2w, ps.t_c2w), bg_flow=None))
        assert ue.cam_R3 is not None and np.allclose(ue.cam_R3, ps.R_c2w, atol=1e-9)
        assert ue.cam_T3 is not None and np.allclose(ue.cam_T3, ps.t_c2w, atol=1e-9)
        assert np.allclose(ue.cam_T, [ps.t_c2w[0], ps.t_c2w[2]], atol=1e-9)
        assert math.isclose(ue.cam_h, float(ps.t_c2w[1]), abs_tol=1e-9)


def test_load_poses_spatialcapture_real_visits_if_present():
    v1_dir = Path("/tmp/sc_pack/sc_visit1")
    v2_dir = Path("/tmp/sc_pack/sc_visit2")
    if not (v1_dir.is_dir() and v2_dir.is_dir()):
        pytest.skip("Real SpatialCapture folders /tmp/sc_pack/sc_visit{1,2} not present")

    expected = [
        (v1_dir, 202, 4.5441),
        (v2_dir, 355, 3.8581),
    ]
    for folder, exp_n, exp_path in expected:
        tr = load_poses(folder)
        assert tr.source_format == "spatialcapture_arkit"
        assert tr.pose_mode == "pose_6dof"
        assert len(tr.poses) == exp_n
        assert detect_upright_rotation_cw_deg(tr) == 90
        dets = [float(np.linalg.det(p.R_c2w)) for p in tr.poses]
        assert min(dets) > 1.0 - 1e-6 and max(dets) < 1.0 + 1e-6
        assert math.isclose(tr.summary()["path_length_m"], exp_path, abs_tol=1e-2)
        tr_up = rotate_pose_track_upright(tr, 90)
        assert math.isclose(tr_up.summary()["path_length_m"], exp_path, abs_tol=1e-2)


# ------------------------------------------------------------------ 7. SE(2)+dy Deep Sleep alignment & refusal


def test_deep_sleep_se2_dy_alignment_recovery_and_real_move():
    rng = np.random.default_rng(42)
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig())

    # Visit 1 in world frame A
    gt_v1 = {
        "desk": np.array([1.2, -0.5, 2.0]),
        "chair": np.array([2.8, -0.8, 3.6]),
        "shelf": np.array([-1.5, 0.2, 4.2]),
        "cabinet": np.array([4.0, -0.3, 0.8]),
        "bottle": np.array([1.3, -0.1, 2.1]),  # will genuinely move in visit 2
    }
    ep1 = EpisodeData(
        episode_id="room_v1",
        space_id=7,
        timestamp=0.0,
        observed_bounds=([-3.0, -2.0, -1.0], [6.0, 2.0, 6.0]),
        objects=[EpisodeObject(lbl, pos.copy(), sigma_m=0.22) for lbl, pos in gt_v1.items()],
    )
    rep1 = ds.consolidate_episode(ep1)
    assert rep1.alignment.status == "first_episode"
    assert rep1.created_count == 5

    # Construct Visit 2 in a different ARKit session frame B:
    # p_mem = R(yaw_true) @ p_ep + t_true, y_mem = y_ep + dy_true
    yaw_true_deg = 127.0
    rad = math.radians(yaw_true_deg)
    c, s = math.cos(rad), math.sin(rad)
    R_b2a = np.array([[c, s], [-s, c]], dtype=np.float64)
    t_b2a = np.array([3.4, -2.1], dtype=np.float64)
    dy_b2a = 0.65

    def to_session_b(p_mem: np.ndarray, noise_std: float = 0.05) -> np.ndarray:
        xz_b = R_b2a.T @ (p_mem[[0, 2]] - t_b2a)
        y_b = float(p_mem[1]) - dy_b2a
        return np.array([xz_b[0], y_b, xz_b[1]], dtype=np.float64) + rng.normal(0.0, noise_std, size=3)

    # Bottle genuinely moves +2.2m in memory frame
    bottle_moved_mem = gt_v1["bottle"] + np.array([2.2, 0.0, 0.0])
    v2_objs = [
        EpisodeObject("desk", to_session_b(gt_v1["desk"], 0.05), sigma_m=0.22),
        EpisodeObject("chair", to_session_b(gt_v1["chair"], 0.05), sigma_m=0.22),
        EpisodeObject("shelf", to_session_b(gt_v1["shelf"], 0.05), sigma_m=0.22),
        EpisodeObject("cabinet", to_session_b(gt_v1["cabinet"], 0.05), sigma_m=0.22),
        EpisodeObject("bottle", to_session_b(bottle_moved_mem, 0.04), sigma_m=0.20),
    ]
    cam_traj_mem = np.array([[0.0, 0.5, 0.0], [1.5, 0.5, 2.0], [3.0, 0.5, 2.5]], dtype=np.float64)
    cam_traj_b = np.array([to_session_b(p, 0.0) for p in cam_traj_mem], dtype=np.float64)
    ep2 = EpisodeData(
        episode_id="room_v2",
        space_id=7,
        timestamp=120.0,
        objects=v2_objs,
        camera_trajectory=cam_traj_b,
    )
    rep2 = ds.consolidate_episode(ep2)
    rep2_dict = rep2.to_dict()

    assert rep2.alignment.status == "aligned"
    assert rep2.alignment.inliers == 4
    assert rep2.alignment.residual_m < 0.20
    # Recovered yaw, tx, tz, dy match ground truth closely
    yaw_err = abs(((rep2.alignment.yaw_deg - yaw_true_deg + 180.0) % 360.0) - 180.0)
    assert yaw_err < 3.0
    assert abs(rep2.alignment.tx - t_b2a[0]) < 0.25
    assert abs(rep2.alignment.tz - t_b2a[1]) < 0.25
    assert abs(rep2.alignment.dy - dy_b2a) < 0.15

    # 4 stationary landmarks merged, bottle detected as genuine MOVED_LANDMARK
    assert rep2.merged_count == 4
    assert rep2.created_count == 0
    moved = [a for a in rep2.preserved_anomalies if a["kind"] == "MOVED_LANDMARK"]
    assert len(moved) == 1 and moved[0]["label"] == "bottle"
    assert abs(moved[0]["shift_m"] - 2.2) < 0.30
    # Backward-compatible to_dict includes alignment dict
    assert "alignment" in rep2_dict and rep2_dict["alignment"]["status"] == "aligned"
    conn.close()


def test_deep_sleep_safe_refusal_non_matching_rooms_no_false_moves():
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig())

    # Room A: 5 objects
    ep_a = EpisodeData(
        episode_id="room_a",
        space_id=9,
        timestamp=0.0,
        observed_bounds=([-3.0, -2.0, -3.0], [5.0, 2.0, 5.0]),
        objects=[
            EpisodeObject("chair", np.array([0.0, -0.6, 1.0])),
            EpisodeObject("chair", np.array([2.5, -0.6, 1.0])),
            EpisodeObject("tv", np.array([1.2, 0.5, 4.0])),
            EpisodeObject("bottle", np.array([0.5, -0.2, 2.0])),
            EpisodeObject("box", np.array([-1.0, -0.8, 0.5])),
        ],
    )
    ds.consolidate_episode(ep_a)

    # Room B: completely different geometry (same labels, incompatible distances/heights)
    ep_b = EpisodeData(
        episode_id="room_b",
        space_id=9,
        timestamp=60.0,
        observed_bounds=([-4.0, -2.0, -4.0], [6.0, 2.0, 6.0]),
        objects=[
            EpisodeObject("chair", np.array([0.0, -0.5, 0.0])),
            EpisodeObject("chair", np.array([5.8, -1.4, 0.0])),
            EpisodeObject("tv", np.array([-2.5, -1.2, 5.5])),
            EpisodeObject("bottle", np.array([3.5, 0.8, -2.0])),
        ],
    )
    rep_b = ds.consolidate_episode(ep_b)

    assert rep_b.alignment.status == "unaligned"
    assert rep_b.alignment.reason != ""
    assert rep_b.merged_count == 0
    assert rep_b.pruned_noise == 0
    assert rep_b.created_count == 4
    # Crucially: ZERO false MOVED_LANDMARK and ZERO false MISSING_LANDMARK
    assert not any(a["kind"] == "MOVED_LANDMARK" for a in rep_b.preserved_anomalies)
    assert not any(a["kind"] == "MISSING_LANDMARK" for a in rep_b.preserved_anomalies)
    # All 5 room A + 4 room B landmarks kept without corrupting room A
    assert len(ds.get_landmarks(9)) == 9
    conn.close()


# ------------------------------------------------------------------ 8. pose_6dof cam_h & world floor consistency


def test_pose_6dof_world_floor_and_cam_h_consistency():
    rng = np.random.default_rng(7)
    # Simulate SpatialCapture ARKit session:
    # ARKit world Y=0 is session start height, true floor is at y_world = -0.82m,
    # phone is held at y_world = +0.53m -> true cam_h above floor = 0.53 - (-0.82) = 1.35m.
    floor_y_true = -0.82
    t_c2w = np.array([1.2, 0.53, -0.4], dtype=np.float64)
    # Camera pitched down 22 deg (+X right, +Y up, +Z forward -> +rot_x tilts +Z down), rolled 5 deg, yawed 35 deg
    R_c2w = _rot_y(35.0) @ _rot_x(22.0) @ _rot_z(5.0)
    assert math.isclose(float(np.linalg.det(R_c2w)), 1.0, abs_tol=1e-9)

    # Generate floor points in world frame at y = floor_y_true (+ small depth noise & 10% outliers)
    xs_w = rng.uniform(-1.5, 3.5, size=180)
    zs_w = rng.uniform(0.5, 5.0, size=180)
    ys_w = np.full(180, floor_y_true) + rng.normal(0.0, 0.02, size=180)
    ys_w[:15] += rng.uniform(0.4, 1.2, size=15)  # furniture/outlier contamination
    pts_w = np.stack([xs_w, ys_w, zs_w], axis=1)
    pts_cam = (pts_w - t_c2w[None, :]) @ R_c2w  # world -> cam
    pts_cam = pts_cam[pts_cam[:, 2] > 0.4]

    fl = fit_floor_6dof(pts_cam, R_c2w, t_c2w)
    assert fl is not None
    assert math.isclose(fl["floor_y_world"], floor_y_true, abs_tol=0.04)
    assert math.isclose(fl["cam_h"], 1.35, abs_tol=0.04)
    assert 1.1 <= fl["cam_h"] <= 1.5

    # Verify ray_floor lifted point lands on y_world == floor_y_world in the 6-DoF world frame!
    K = (1450.0, 720.0, 960.0)
    X_cam = ray_floor(720.0, 1400.0, K, fl)
    assert X_cam is not None
    X_world = R_c2w @ X_cam + t_c2w
    assert math.isclose(float(X_world[1]), fl["floor_y_world"], abs_tol=1e-6)

    # Verify StructuralMap uses floor_y_world as ground_y (not ARKit Y=0)
    smap = StructuralMap(voxel_size_m=0.20, min_hits=2, ground_y=fl["floor_y_world"])
    for _ in range(3):
        smap.integrate_points(t_c2w, pts_w[:40], carve_free=True)
    assert len(smap.confirmed_voxels("floor")) > 0

    # Verify depth_focal_scale_factor for DepthPro focal mismatch (e.g. 1456 vs 1748 -> 0.833)
    s_v1 = depth_focal_scale_factor(1456.1, 1747.7)
    assert math.isclose(s_v1, 1456.1 / 1747.7, rel_tol=1e-6)
    assert math.isclose(1.85 * depth_focal_scale_factor(1449.1, 1842.5), 1.4549, abs_tol=1e-3)
    assert depth_focal_scale_factor(None, 1747.7) == 1.0
    assert depth_focal_scale_factor(1456.1, 100.0) == 1.0  # out-of-bounds guard


# ------------------------------------------------------------------ 9. Structural 2D export & SE(2)+dy alignment


def _make_rect_grid(
    x0: float, x1: float, z0: float, z1: float, vs: float = 0.2, doorway: tuple | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 2D (wall_xz, floor_xz) grid centers for a rectangular room with optional doorway gap."""
    xs = np.round(np.arange(x0, x1 + 1e-9, vs), 3)
    zs = np.round(np.arange(z0, z1 + 1e-9, vs), 3)
    walls = []
    floors = []
    for x in xs:
        for z in zs:
            on_border = (
                abs(x - x0) < 0.5 * vs
                or abs(x - x1) < 0.5 * vs
                or abs(z - z0) < 0.5 * vs
                or abs(z - z1) < 0.5 * vs
            )
            in_door = False
            if doorway is not None:
                dx0, dx1, dz0, dz1 = doorway
                in_door = (dx0 - 1e-6 <= x <= dx1 + 1e-6) and (dz0 - 1e-6 <= z <= dz1 + 1e-6)
            if on_border and not in_door:
                walls.append([x, z])
            else:
                floors.append([x, z])
    return np.asarray(walls, dtype=np.float64), np.asarray(floors, dtype=np.float64)


def test_structural_map_2d_layer_export_and_scene_graph():
    smap = StructuralMap(voxel_size_m=0.20, min_hits=2, ground_y=-1.25)
    cam = np.array([0.0, 0.0, 0.0])
    pts = np.array(
        [
            [0.0, -1.25, 1.6],  # floor
            [0.2, -1.24, 1.6],  # floor
            [0.8, -0.40, 2.0],  # wall
            [0.8, 0.20, 2.0],   # same wall column (should deduplicate in wall_xz)
            [1.0, -0.40, 2.0],  # wall
        ],
        dtype=np.float64,
    )
    for _ in range(3):
        smap.integrate_points(cam, pts, carve_free=True)

    layers = smap.export_2d_layers()
    assert math.isclose(layers["voxel_size_m"], 0.20)
    assert math.isclose(layers["floor_y_world"], -1.25, abs_tol=1e-4)
    assert len(layers["wall_xz"]) == 2
    assert len(layers["floor_xz"]) >= 2

    summ = smap.summary()
    assert summ["wall_xz"] == layers["wall_xz"]
    assert summ["floor_xz"] == layers["floor_xz"]
    assert math.isclose(summ["floor_y_world"], -1.25, abs_tol=1e-4)

    # Also verify UnifiedEyes.export_scene_graph()["structure"] carries these exact compact 2D fields
    ue = UnifiedEyes(config=UnifiedEyesConfig(confirm_frames=1))
    ue.structure = smap
    sg = ue.export_scene_graph(space_id=3)
    assert sg["structure"]["wall_xz"] == layers["wall_xz"]
    assert sg["structure"]["floor_xz"] == layers["floor_xz"]
    assert math.isclose(sg["structure"]["floor_y_world"], -1.25, abs_tol=1e-4)


def test_deep_sleep_structural_se2_recovery_with_doorway_and_partial_overlap(tmp_path: Path):
    rng = np.random.default_rng(11)
    vs = 0.20
    db_file = str(tmp_path / "struct_align.db")
    conn = sqlite3.connect(db_file)
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig())

    # Room (~3.4 x 3.4 m: x in [0, 3.4], z in [0, 3.4]) with an asymmetric doorway on z=0 (x in [0.4, 1.2])
    room_w, room_f = _make_rect_grid(0.0, 3.4, 0.0, 3.4, vs=vs, doorway=(0.4, 1.2, -0.05, 0.05))
    # Adjacent corridor entering the doorway (x in [0.2, 1.4], z in [-2.0, 0.0], open into doorway)
    corr_w, corr_f = _make_rect_grid(0.2, 1.4, -2.0, 0.0, vs=vs, doorway=(0.4, 1.2, -0.05, 0.05))
    v1_wall = np.vstack([room_w, corr_w])
    v1_floor = np.vstack([room_f, corr_f])

    floor_y_v1 = -1.25
    table_gt = np.array([2.4, floor_y_v1 + 0.75, 2.5], dtype=np.float64)

    ep1 = EpisodeData(
        episode_id="struct_v1",
        space_id=11,
        timestamp=0.0,
        objects=[EpisodeObject("table", table_gt.copy(), sigma_m=0.25)],
        wall_xz=v1_wall,
        floor_xz=v1_floor,
        voxel_size_m=vs,
        floor_y_world=floor_y_v1,
    )
    rep1 = ds.consolidate_episode(ep1)
    assert rep1.alignment.status == "first_episode"
    sigma_v1 = ds.get_landmarks(11)[0].sigma_m

    # Visit 2: sees ONLY the room (partial overlap — no corridor!), in a rotated/shifted frame:
    # p_mem = R(yaw_true) @ p_ep + t_true, y_mem = y_ep + dy_true
    yaw_true_deg = 127.0
    rad = math.radians(yaw_true_deg)
    c, s = math.cos(rad), math.sin(rad)
    R_b2a = np.array([[c, s], [-s, c]], dtype=np.float64)
    t_b2a = np.array([2.3, -1.7], dtype=np.float64)
    dy_b2a = -0.42
    floor_y_v2 = floor_y_v1 - dy_b2a

    def to_v2_xz(pts_mem: np.ndarray, jitter: float = 0.03) -> np.ndarray:
        pts_b = (pts_mem - t_b2a[None, :]) @ R_b2a
        if jitter > 0.0:
            pts_b = pts_b + rng.normal(0.0, jitter, size=pts_b.shape)
        return pts_b

    # Add realistic voxel noise + drop 10% of wall cells
    keep_mask = rng.random(len(room_w)) > 0.10
    v2_wall = to_v2_xz(room_w[keep_mask], jitter=0.04)
    v2_floor = to_v2_xz(room_f, jitter=0.02)
    table_v2_xz = to_v2_xz(table_gt[[0, 2]].reshape(1, 2), jitter=0.03)[0]
    table_v2 = np.array([table_v2_xz[0], table_gt[1] - dy_b2a + 0.02, table_v2_xz[1]], dtype=np.float64)

    ep2 = EpisodeData(
        episode_id="struct_v2",
        space_id=11,
        timestamp=120.0,
        objects=[EpisodeObject("table", table_v2, sigma_m=0.25)],
        wall_xz=v2_wall,
        floor_xz=v2_floor,
        voxel_size_m=vs,
        floor_y_world=floor_y_v2,
    )
    rep2 = ds.consolidate_episode(ep2)
    al = rep2.alignment

    assert al.status == "aligned"
    assert al.method == "structural_se2"
    yaw_err = abs(((al.yaw_deg - yaw_true_deg + 180.0) % 360.0) - 180.0)
    assert yaw_err <= 3.0, f"yaw_deg={al.yaw_deg}, expected={yaw_true_deg}"
    assert abs(al.tx - t_b2a[0]) < 0.25
    assert abs(al.tz - t_b2a[1]) < 0.25
    assert abs(al.dy - dy_b2a) < 0.05
    assert al.wall_overlap >= 0.70
    assert al.conflict_ratio <= 0.10

    # Single confirmed object merged cleanly, sigma tightened, zero false moves
    assert rep2.merged_count >= 1
    assert not any(a["kind"] == "MOVED_LANDMARK" for a in rep2.preserved_anomalies)
    lms = ds.get_landmarks(11)
    assert len(lms) == 1
    assert lms[0].sigma_m < sigma_v1

    # Verify external visualizer rotation formula matches _apply_se2_dy_episode identically
    yr = math.radians(al.yaw_deg)
    R_ext = np.array([[math.cos(yr), math.sin(yr)], [-math.sin(yr), math.cos(yr)]], dtype=np.float64)
    t_ext = np.array([al.tx, al.tz], dtype=np.float64)
    ep2_applied = DeepSleepConsolidator._apply_se2_dy_episode(ep2, R_ext, t_ext, al.dy)
    ext_table_xz = R_ext @ table_v2[[0, 2]] + t_ext
    assert np.allclose(ep2_applied.objects[0].xyz[[0, 2]], ext_table_xz, atol=1e-9)
    assert math.isclose(ep2_applied.objects[0].xyz[1], table_v2[1] + al.dy, abs_tol=1e-9)

    # Verify persistent 2D structure survives SQLite reopen
    conn.close()
    conn2 = sqlite3.connect(db_file)
    try:
        ds2 = DeepSleepConsolidator(conn2)
        st = ds2.get_space_structure(11)
        assert st is not None
        assert len(st["wall_xz"]) >= len(room_w)
        assert len(st["floor_xz"]) >= len(room_f)
        assert math.isclose(st["floor_y_world"], floor_y_v1, abs_tol=1e-4)
    finally:
        conn2.close()


def test_deep_sleep_structural_se2_safe_refusal_different_rooms():
    vs = 0.20
    conn = sqlite3.connect(":memory:")
    ds = DeepSleepConsolidator(conn, config=DeepSleepConfig())

    # Room A: narrow 1.8 x 6.0 m hallway with an internal partition wall
    hall_w, hall_f = _make_rect_grid(0.0, 1.8, 0.0, 6.0, vs=vs)
    cross_x = np.arange(0.2, 1.2 + 1e-9, vs)
    cross_w = np.stack([cross_x, np.full_like(cross_x, 3.0)], axis=1)
    hall_w = np.vstack([hall_w, cross_w])

    ep_a = EpisodeData(
        episode_id="hallway_a",
        space_id=21,
        timestamp=0.0,
        observed_bounds=([-1.0, -2.0, -1.0], [3.0, 2.0, 7.0]),
        objects=[
            EpisodeObject("chair", np.array([0.8, -0.6, 1.2]), sigma_m=0.25),
            EpisodeObject("lamp", np.array([1.2, 0.2, 4.8]), sigma_m=0.25),
        ],
        wall_xz=hall_w,
        floor_xz=hall_f,
        voxel_size_m=vs,
        floor_y_world=-1.2,
    )
    ds.consolidate_episode(ep_a)
    st_before = ds.get_space_structure(21)
    assert st_before is not None
    n_wall_before = len(st_before["wall_xz"])
    n_floor_before = len(st_before["floor_xz"])

    # Room B: wide 4.6 x 4.6 m L-shaped room (geometrically incompatible with narrow hallway)
    xs = np.round(np.arange(0.0, 4.6 + 1e-9, vs), 3)
    zs = np.round(np.arange(0.0, 4.6 + 1e-9, vs), 3)
    l_walls = []
    l_floors = []
    for x in xs:
        for z in zs:
            # Cut out top-right quadrant (x > 2.4 and z > 2.4) to form an L-shape
            if x > 2.4 + 1e-6 and z > 2.4 + 1e-6:
                continue
            on_outer = (
                abs(x - 0.0) < 0.5 * vs
                or abs(z - 0.0) < 0.5 * vs
                or (abs(x - 4.6) < 0.5 * vs and z <= 2.4 + 1e-6)
                or (abs(z - 4.6) < 0.5 * vs and x <= 2.4 + 1e-6)
                or (abs(x - 2.4) < 0.5 * vs and z >= 2.4 - 1e-6)
                or (abs(z - 2.4) < 0.5 * vs and x >= 2.4 - 1e-6)
            )
            if on_outer:
                l_walls.append([x, z])
            else:
                l_floors.append([x, z])

    ep_b = EpisodeData(
        episode_id="l_room_b",
        space_id=21,
        timestamp=60.0,
        observed_bounds=([-1.0, -2.0, -1.0], [6.0, 2.0, 6.0]),
        objects=[
            EpisodeObject("chair", np.array([3.6, -0.6, 1.0]), sigma_m=0.25),
            EpisodeObject("lamp", np.array([1.0, 0.2, 3.8]), sigma_m=0.25),
        ],
        wall_xz=np.asarray(l_walls, dtype=np.float64),
        floor_xz=np.asarray(l_floors, dtype=np.float64),
        voxel_size_m=vs,
        floor_y_world=-1.2,
    )
    rep_b = ds.consolidate_episode(ep_b)

    assert rep_b.alignment.status == "unaligned"
    assert rep_b.alignment.method == "structural_se2"
    assert rep_b.alignment.reason != ""
    assert rep_b.merged_count == 0
    assert rep_b.pruned_noise == 0
    assert not any(a["kind"] == "MOVED_LANDMARK" for a in rep_b.preserved_anomalies)
    assert not any(a["kind"] == "MISSING_LANDMARK" for a in rep_b.preserved_anomalies)

    # Memory structure must NOT be corrupted by rejected room B
    st_after = ds.get_space_structure(21)
    assert st_after is not None
    assert len(st_after["wall_xz"]) == n_wall_before
    assert len(st_after["floor_xz"]) == n_floor_before
    conn.close()
