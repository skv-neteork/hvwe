"""
run_3d_scene_graph.py — Universal monocular video -> 3D Scene Graph -> HVWE clean_v2 pipeline.
Works on ANY monocular video with zero scene-specific rules or hardcoding.

Components:
  - StreamVGGT (default, lch01/StreamVGGT, fp16 + PyTorch SDPA)         -> streaming 3D geometry & 6-DoF poses in one global frame
  - Bounded Anchor+Sliding KV-Cache (O(1) VRAM on Tesla T4 15 GB)       -> handles both short & long videos without OOM
  - Optional fallback: facebook/VGGT-1B (--backend vggt)                -> sliding windows + Sim(3) loop closure
  - Ultralytics YOLO-World (yolov8s-worldv2.pt, open-vocabulary)        -> 2D object detections
  - scipy.spatial.cKDTree + 3D AABB overlap                             -> multi-view 3D object fusion
  - HVWE clean_v2 (RightHemisphere + SensoryPulse)                      -> 3D vector world hemisphere step

Run on Google Colab (Tesla T4):
  %run /content/drive/MyDrive/hvwe_vsibench/clean_v2/run_3d_scene_graph.py --video "/content/drive/MyDrive/видео для обучения /IMG_0233.MOV"
Optional flags:
  --backend streamvggt|vggt   --max-frames 60   --max-kv-frames 36   --anchor-frames 4   --sample-dt 1.0
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None
try:
    from scipy.optimize import least_squares as scipy_least_squares
except ImportError:
    scipy_least_squares = None


# ---------------------------------------------------------------------------
# Single clean configuration (all tunable parameters in one place)
# ---------------------------------------------------------------------------
CONFIG: Dict[str, Any] = {
    "video_path": None,  # None -> auto-discover via --video, HVWE_VIDEO, or Drive video folders
    "drive_root": "/content/drive/MyDrive",
    "out_dir": "/content/drive/MyDrive/hvwe_vsibench/clean_v2/scene_out",
    "backend": "streamvggt",  # "streamvggt" (default, streaming O(1) KV-cache) or "vggt" (sliding windows)
    "streamvggt_dir": "/content/StreamVGGT",
    "streamvggt_repo": "lch01/StreamVGGT",
    "vggt_dir": "/content/vggt",
    "hvwe_zip_path": "/content/drive/MyDrive/hvwe_vsibench/clean_v2/hvwe_clean_v2.zip",
    "hvwe_local_dir": "/content/hvwe_clean_v2",
    # Frame sampling & StreamVGGT bounded KV-cache (T4 15 GB safe)
    "sample_dt_sec": 1.0,
    "max_frames": 60,
    "max_kv_frames": 36,
    "anchor_frames": 4,
    # Fallback sliding-window VGGT-1B (--backend vggt)
    "window_frames": 16,
    "overlap_frames": 6,
    "sim3_scale_bounds": (0.5, 2.0),
    "cam_align_weight": 8,
    "loop_closure_enabled": True,
    "loop_min_window_gap": 2,
    "loop_sim_threshold": 0.78,
    "loop_max_candidates": 4,
    "loop_visual_weight": 0.75,
    "loop_frames_per_window": 4,
    "loop_max_rmse_ratio": 0.08,
    "loop_scale_bounds": (0.4, 2.5),
    "loop_edge_weight": 2.0,
    # Universal confidence & outlier suppression (also filters mirror/glossy ghosts)
    "conf_quantile": 0.55,
    "outlier_percentiles": (2.0, 98.0),
    # Open-vocabulary 2D detector -> 3D lifting
    "yolo_model": "yolov8s-worldv2.pt",
    "yolo_conf": 0.25,
    "box_inner_ratio": 0.60,
    "min_box_points": 12,
    # 3D Scene Graph fusion (cKDTree + 3D AABB overlap)
    "merge_radius_ratio": 0.08,
    "box_overlap_expand_ratio": 0.25,
    "min_obs": 2,
    "single_obs_keep_conf": 0.65,
    # General open-vocabulary classes (indoor & outdoor)
    "classes": [
        "door", "window", "mirror", "chair", "table", "desk", "sofa", "bed",
        "cabinet", "shelf", "sink", "toilet", "bathtub", "shower",
        "refrigerator", "stove", "microwave", "washing machine",
        "tv", "monitor", "lamp", "plant", "box", "bag", "trash can",
        "person", "car", "bicycle", "stairs", "obstacle",
    ],
    # Visual Re-ID embeddings (runs after StreamVGGT & YOLO-World release GPU VRAM)
    "reid_enabled": True,
    "reid_model": "facebook/dinov2-small",
    "reid_crop_pad": 0.08,
    "default_fov_deg": 68.0,
    # HVWE clean_v2 bridge
    "hvwe_steps": 12,
}

VIDEO_EXTS = (".mov", ".mp4", ".mkv", ".avi", ".webm", ".m4v")


# ---------------------------------------------------------------------------
# Sim(3) Lie Group & Umeyama Alignment Core (pure NumPy/SciPy, locally testable)
# ---------------------------------------------------------------------------
def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map from so(3) rotation vector to SO(3) matrix."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    wx, wy, wz = w
    K = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)
    if theta < 1e-8:
        R = np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    else:
        Kn = K / theta
        R = np.eye(3, dtype=np.float64) + math.sin(theta) * Kn + (1.0 - math.cos(theta)) * (Kn @ Kn)
    return R


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map from SO(3) matrix to so(3) rotation vector (handles theta ~ 0 and theta ~ pi)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    cos_t = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = math.acos(cos_t)
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta < 1e-7:
        return 0.5 * vee
    if math.pi - theta < 1e-4:
        # Robust axis extraction near 180 degrees
        M = 0.5 * (R + np.eye(3, dtype=np.float64))
        idx = int(np.argmax(np.diag(M)))
        axis = M[:, idx].copy()
        nrm = float(np.linalg.norm(axis))
        if nrm < 1e-12:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            axis /= nrm
        if float(np.dot(axis, vee)) < 0.0:
            axis = -axis
        return theta * axis
    return (0.5 * theta / math.sin(theta)) * vee


def sim3_compose(
    a: Tuple[float, np.ndarray, np.ndarray],
    b: Tuple[float, np.ndarray, np.ndarray],
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Composes two Sim(3) transforms: (a o b)(p) = a(b(p))."""
    sa, Ra, ta = a
    sb, Rb, tb = b
    s = float(sa * sb)
    R = Ra @ Rb
    t = (float(sa) * (Ra @ tb)) + ta
    return s, R, t


def sim3_inverse(T: Tuple[float, np.ndarray, np.ndarray]) -> Tuple[float, np.ndarray, np.ndarray]:
    """Inverts a Sim(3) transform (s, R, t)."""
    s, R, t = T
    inv_s = 1.0 / max(float(s), 1e-12)
    inv_R = R.T
    inv_t = -inv_s * (inv_R @ t)
    return inv_s, inv_R, inv_t


def sim3_from_vec(vec: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Maps 7D vector (log_s, rx, ry, rz, tx, ty, tz) to Sim(3) (s, R, t)."""
    v = np.asarray(vec, dtype=np.float64).reshape(7)
    s = float(math.exp(np.clip(v[0], -4.0, 4.0)))
    R = so3_exp(v[1:4])
    t = v[4:7].copy()
    return s, R, t


def sim3_to_vec(T: Tuple[float, np.ndarray, np.ndarray]) -> np.ndarray:
    """Maps Sim(3) (s, R, t) to 7D vector (log_s, rx, ry, rz, tx, ty, tz)."""
    s, R, t = T
    out = np.zeros(7, dtype=np.float64)
    out[0] = math.log(max(float(s), 1e-12))
    out[1:4] = so3_log(R)
    out[4:7] = np.asarray(t, dtype=np.float64).reshape(3)
    return out


def umeyama_sim3_with_stats(
    src: np.ndarray,
    dst: np.ndarray,
    robust: bool = True,
    scale_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
    """
    Closed-form Umeyama (1991) Sim(3) alignment with strict SO(3) (det(R) = +1),
    optional scale clamping, and robust MAD inlier refinement.
    Returns (s, R, t, inlier_rmse, inlier_ratio).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) point arrays, got {src.shape} and {dst.shape}")
    n = src.shape[0]
    if n < 3:
        t = (dst.mean(axis=0) - src.mean(axis=0)) if n > 0 else np.zeros(3, dtype=np.float64)
        rmse = float(np.sqrt(np.mean(np.sum((src + t - dst) ** 2, axis=1)))) if n > 0 else 0.0
        return 1.0, np.eye(3, dtype=np.float64), t, rmse, 1.0

    def _fit(a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        mu_a = a.mean(axis=0)
        mu_b = b.mean(axis=0)
        ac = a - mu_a
        bc = b - mu_b
        var_a = float(np.mean(np.sum(ac * ac, axis=1)))
        if var_a < 1e-10:
            return 1.0, np.eye(3, dtype=np.float64), mu_b - mu_a
        cov = (bc.T @ ac) / float(a.shape[0])
        U, D, Vt = np.linalg.svd(cov)
        S = np.eye(3, dtype=np.float64)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
            S[2, 2] = -1.0
        R = U @ S @ Vt
        # Numerical safeguard to guarantee det(R) = +1
        if np.linalg.det(R) < 0.0:
            U[:, 2] *= -1.0
            R = U @ Vt
        scale = float(np.sum(D * np.diag(S)) / var_a)
        if not np.isfinite(scale) or scale <= 1e-4 or scale > 1e4:
            scale = 1.0
        if scale_bounds is not None:
            scale = float(np.clip(scale, scale_bounds[0], scale_bounds[1]))
        t_vec = mu_b - scale * (R @ mu_a)
        return scale, R, t_vec

    s, R, t = _fit(src, dst)
    inliers = np.ones(n, dtype=bool)
    if robust and n >= 16:
        pred = s * (src @ R.T) + t
        err = np.linalg.norm(pred - dst, axis=1)
        med = float(np.median(err))
        mad = float(np.median(np.abs(err - med))) + 1e-6
        cand_inliers = err <= (med + 2.5 * mad)
        if int(np.sum(cand_inliers)) >= max(6, n // 4):
            inliers = cand_inliers
            s, R, t = _fit(src[inliers], dst[inliers])

    pred_final = s * (src[inliers] @ R.T) + t
    inlier_rmse = float(np.sqrt(np.mean(np.sum((pred_final - dst[inliers]) ** 2, axis=1))))
    inlier_ratio = float(np.mean(inliers))
    return float(s), R.astype(np.float64), t.astype(np.float64), inlier_rmse, inlier_ratio


def umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    robust: bool = True,
    scale_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Backward-compatible Umeyama Sim(3) wrapper returning (s, R, t)."""
    s, R, t, _, _ = umeyama_sim3_with_stats(src, dst, robust=robust, scale_bounds=scale_bounds)
    return s, R, t


def apply_sim3(pts: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Applies Sim(3) transform (s, R, t) to an array of shape (..., 3)."""
    orig_shape = pts.shape
    flat = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    out = (float(s) * (flat @ R.T)) + t
    return out.reshape(orig_shape).astype(np.float32)


def make_sliding_windows(n_frames: int, window_frames: int, overlap_frames: int) -> List[List[int]]:
    """Builds overlapping frame index windows covering all [0, n_frames)."""
    if n_frames <= 0:
        return []
    w = max(2, int(window_frames))
    ov = max(1, min(int(overlap_frames), w - 1))
    if n_frames <= w:
        return [list(range(n_frames))]
    stride = w - ov
    windows: List[List[int]] = []
    start = 0
    while start < n_frames:
        end = min(n_frames, start + w)
        if end - start < w and windows:
            start = max(0, n_frames - w)
            end = n_frames
        windows.append(list(range(start, end)))
        if end >= n_frames:
            break
        start += stride
    return windows


def _window_extent(win: Dict[str, Any], conf_quantile: float = 0.55) -> float:
    """Estimates the characteristic 3D spatial extent of a window's confident points."""
    pts = np.asarray(win["pts_map"], dtype=np.float64)
    conf = np.asarray(win["conf_map"], dtype=np.float64)
    finite = np.all(np.isfinite(pts), axis=-1) & np.isfinite(conf)
    if not np.any(finite):
        cams = np.asarray(win["cam_centers"], dtype=np.float64)
        span = np.max(cams, axis=0) - np.min(cams, axis=0) if cams.shape[0] > 1 else np.ones(3)
        return max(float(np.linalg.norm(span)), 0.5)
    th = float(np.quantile(conf[finite], conf_quantile))
    p = pts[finite & (conf >= th)]
    if p.shape[0] < 16:
        p = pts[finite]
    lo = np.percentile(p, 5, axis=0)
    hi = np.percentile(p, 95, axis=0)
    return max(float(np.linalg.norm(hi - lo)), 0.5)


def _camera_anchor_points(
    cam_centers: np.ndarray,
    cam_rots: Optional[np.ndarray],
    baseline: float,
) -> np.ndarray:
    """
    Builds 3D anchor points from camera centers and (if available) camera extrinsic axes
    so Umeyama Sim(3) aligns both camera positions and camera orientations.
    """
    centers = np.asarray(cam_centers, dtype=np.float64)
    anchors = [centers]
    if cam_rots is not None and len(cam_rots) == len(centers):
        rots = np.asarray(cam_rots, dtype=np.float64)
        step = max(0.05, 0.15 * float(baseline))
        # Add forward (+Z) and up (-Y) camera axis tips in world coordinates
        anchors.append(centers + step * rots[:, :, 2])
        anchors.append(centers - step * rots[:, :, 1])
    return np.vstack(anchors)


def compute_window_pair_sim3(
    win_dst: Dict[str, Any],
    win_src: Dict[str, Any],
    conf_quantile: float = 0.55,
    max_corr_pts: int = 4000,
    scale_bounds: Optional[Tuple[float, float]] = (0.5, 2.0),
    cam_align_weight: int = 8,
    frame_pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
    """
    Computes Sim(3) transform T_{dst <- src} mapping win_src local coordinates into win_dst local coordinates
    using overlapping confident 3D points AND weighted overlapping camera extrinsics/centers.
    frame_pairs: optional list of (local_idx_dst, local_idx_src); if None, matched by shared global frame_indices.
    Returns (s, R, t, inlier_rmse, inlier_ratio).
    """
    if frame_pairs is None:
        dst_map = {g: li for li, g in enumerate(win_dst["frame_indices"])}
        frame_pairs = [
            (dst_map[g], li_src)
            for li_src, g in enumerate(win_src["frame_indices"])
            if g in dst_map
        ]

    if not frame_pairs:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 1e9, 0.0

    src_pts_map = np.asarray(win_src["pts_map"], dtype=np.float32)
    dst_pts_map = np.asarray(win_dst["pts_map"], dtype=np.float32)
    src_conf_map = np.asarray(win_src["conf_map"], dtype=np.float32)
    dst_conf_map = np.asarray(win_dst["conf_map"], dtype=np.float32)
    src_cams = np.asarray(win_src["cam_centers"], dtype=np.float64)
    dst_cams = np.asarray(win_dst["cam_centers"], dtype=np.float64)
    src_rots = win_src.get("cam_rots")
    dst_rots = win_dst.get("cam_rots")

    src_chunks: List[np.ndarray] = []
    dst_chunks: List[np.ndarray] = []
    src_cam_list: List[np.ndarray] = []
    dst_cam_list: List[np.ndarray] = []
    src_rot_list: List[np.ndarray] = []
    dst_rot_list: List[np.ndarray] = []

    for li_dst, li_src in frame_pairs:
        src_cam_list.append(src_cams[li_src])
        dst_cam_list.append(dst_cams[li_dst])
        if src_rots is not None and dst_rots is not None:
            src_rot_list.append(src_rots[li_src])
            dst_rot_list.append(dst_rots[li_dst])

        c_src = src_conf_map[li_src]
        c_dst = dst_conf_map[li_dst]
        fin_src = c_src[np.isfinite(c_src)]
        fin_dst = c_dst[np.isfinite(c_dst)]
        if fin_src.size == 0 or fin_dst.size == 0:
            continue
        th_src = float(np.quantile(fin_src, conf_quantile))
        th_dst = float(np.quantile(fin_dst, conf_quantile))
        valid = (
            (c_src >= th_src)
            & (c_dst >= th_dst)
            & np.all(np.isfinite(src_pts_map[li_src]), axis=-1)
            & np.all(np.isfinite(dst_pts_map[li_dst]), axis=-1)
        )
        p_src = src_pts_map[li_src][valid]
        p_dst = dst_pts_map[li_dst][valid]
        if p_src.shape[0] > 0:
            src_chunks.append(p_src)
            dst_chunks.append(p_dst)

    src_cam_arr = np.asarray(src_cam_list, dtype=np.float64)
    dst_cam_arr = np.asarray(dst_cam_list, dtype=np.float64)
    src_rot_arr = np.asarray(src_rot_list, dtype=np.float64) if len(src_rot_list) == len(src_cam_list) else None
    dst_rot_arr = np.asarray(dst_rot_list, dtype=np.float64) if len(dst_rot_list) == len(dst_cam_list) else None

    src_base = float(np.linalg.norm(np.ptp(src_cam_arr, axis=0))) if len(src_cam_arr) >= 2 else 1.0
    dst_base = float(np.linalg.norm(np.ptp(dst_cam_arr, axis=0))) if len(dst_cam_arr) >= 2 else 1.0
    src_anchors = _camera_anchor_points(src_cam_arr, src_rot_arr, max(src_base, 0.25))
    dst_anchors = _camera_anchor_points(dst_cam_arr, dst_rot_arr, max(dst_base, 0.25))

    if src_chunks:
        src_all = np.concatenate(src_chunks, axis=0).astype(np.float64)
        dst_all = np.concatenate(dst_chunks, axis=0).astype(np.float64)
        if src_all.shape[0] > max_corr_pts:
            step = max(1, src_all.shape[0] // max_corr_pts)
            src_all = src_all[::step]
            dst_all = dst_all[::step]
        if len(src_anchors) >= 2 and cam_align_weight > 0:
            reps = max(1, int(cam_align_weight))
            src_all = np.vstack([src_all] + [src_anchors] * reps)
            dst_all = np.vstack([dst_all] + [dst_anchors] * reps)
        return umeyama_sim3_with_stats(src_all, dst_all, robust=True, scale_bounds=scale_bounds)

    if len(src_anchors) >= 3:
        return umeyama_sim3_with_stats(src_anchors, dst_anchors, robust=False, scale_bounds=scale_bounds)
    if len(src_cam_arr) >= 1:
        t = dst_cam_arr[-1] - src_cam_arr[-1]
        return 1.0, np.eye(3, dtype=np.float64), t, 0.0, 1.0
    return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 1e9, 0.0


def optimize_sim3_pose_graph(
    n_windows: int,
    seq_edges: Sequence[Dict[str, Any]],
    loop_edges: Sequence[Dict[str, Any]],
    loop_edge_weight: float = 2.0,
) -> Tuple[List[Tuple[float, np.ndarray, np.ndarray]], Dict[str, float]]:
    """
    Global Sim(3) Pose-Graph Optimization.
    Fixes window 0 at identity I and optimizes 7D Sim(3) tangent vectors for windows 1..W-1
    over sequential edges (weight 1.0) and verified loop-closure edges (weight loop_edge_weight)
    with Huber/soft_l1 robust loss (scipy.optimize.least_squares, with NumPy Gauss-Newton fallback).

    Each edge dict has: {"i": int, "j": int, "s": float, "R": (3,3), "t": (3,), "weight": optional float}
    where T_{i <- j} maps window j's local frame into window i's local frame.
    """
    if n_windows <= 0:
        return [], {"cost_before": 0.0, "cost_after": 0.0, "n_seq_edges": 0, "n_loop_edges": 0}
    if n_windows == 1:
        return [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))], {
            "cost_before": 0.0, "cost_after": 0.0, "n_seq_edges": 0, "n_loop_edges": 0,
        }

    # Initialize global poses by chaining sequential edges from window 0
    seq_by_pair = {(e["i"], e["j"]): e for e in seq_edges}
    T_init: List[Tuple[float, np.ndarray, np.ndarray]] = [
        (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    ]
    for k in range(1, n_windows):
        e = seq_by_pair.get((k - 1, k))
        if e is not None:
            T_rel = (float(e["s"]), np.asarray(e["R"], dtype=np.float64), np.asarray(e["t"], dtype=np.float64))
            T_init.append(sim3_compose(T_init[k - 1], T_rel))
        else:
            T_init.append(T_init[k - 1])

    all_edges: List[Tuple[int, int, Tuple[float, np.ndarray, np.ndarray], float]] = []
    for e in seq_edges:
        w = float(e.get("weight", 1.0))
        T_rel = (float(e["s"]), np.asarray(e["R"], dtype=np.float64), np.asarray(e["t"], dtype=np.float64))
        all_edges.append((int(e["i"]), int(e["j"]), sim3_inverse(T_rel), math.sqrt(max(w, 1e-6))))
    for e in loop_edges:
        w = float(e.get("weight", loop_edge_weight))
        T_rel = (float(e["s"]), np.asarray(e["R"], dtype=np.float64), np.asarray(e["t"], dtype=np.float64))
        all_edges.append((int(e["i"]), int(e["j"]), sim3_inverse(T_rel), math.sqrt(max(w, 1e-6))))

    x0 = np.concatenate([sim3_to_vec(T_init[k]) for k in range(1, n_windows)], axis=0)

    def _unpack_poses(x: np.ndarray) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        poses = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
        for k in range(1, n_windows):
            poses.append(sim3_from_vec(x[(k - 1) * 7 : k * 7]))
        return poses

    def _residuals(x: np.ndarray) -> np.ndarray:
        poses = _unpack_poses(x)
        res = np.empty(len(all_edges) * 7, dtype=np.float64)
        for idx, (i, j, inv_E_ij, sqrt_w) in enumerate(all_edges):
            # Error transform: E_{i<-j}^{-1} o T_i^{-1} o T_j  (identity when T_j = T_i o E_{i<-j})
            T_err = sim3_compose(inv_E_ij, sim3_compose(sim3_inverse(poses[i]), poses[j]))
            res[idx * 7 : (idx + 1) * 7] = sqrt_w * sim3_to_vec(T_err)
        return res

    r0 = _residuals(x0)
    cost_before = float(0.5 * np.dot(r0, r0))

    if not loop_edges:
        return T_init, {
            "cost_before": round(cost_before, 6),
            "cost_after": round(cost_before, 6),
            "n_seq_edges": len(seq_edges),
            "n_loop_edges": 0,
        }

    if scipy_least_squares is not None:
        # Stage 1: convex soft_l1 reliably pulls even large loop drift closed
        sol1 = scipy_least_squares(
            _residuals,
            x0,
            method="trf",
            loss="soft_l1",
            f_scale=0.15,
            max_nfev=250,
            xtol=1e-8,
            ftol=1e-8,
        )
        # Stage 2: redescending Cauchy refinement isolates localized bad turn edges
        sol2 = scipy_least_squares(
            _residuals,
            sol1.x,
            method="trf",
            loss="cauchy",
            f_scale=0.015,
            max_nfev=250,
            xtol=1e-9,
            ftol=1e-9,
        )
        x_opt = sol2.x
    else:
        # Pure-NumPy 2-stage damped Gauss-Newton with edge-wise IRLS (soft_l1 -> cauchy)
        def _gn_irls(x_start: np.ndarray, mode: str, delta: float, max_iters: int) -> np.ndarray:
            x = x_start.copy()
            eps = 1e-6
            lam = 1e-3

            def _edge_loss(r_vec: np.ndarray) -> float:
                en = np.linalg.norm(r_vec.reshape(-1, 7), axis=1)
                u = (en / delta) ** 2
                if mode == "cauchy":
                    return float(np.sum(np.log1p(u)))
                return float(np.sum(2.0 * (np.sqrt(1.0 + u) - 1.0)))

            for _ in range(max_iters):
                r = _residuals(x)
                n_vars = x.size
                J = np.zeros((r.size, n_vars), dtype=np.float64)
                for c in range(n_vars):
                    xp = x.copy()
                    xp[c] += eps
                    J[:, c] = (_residuals(xp) - r) / eps
                en = np.linalg.norm(r.reshape(-1, 7), axis=1)
                u = (en / delta) ** 2
                w_edge = (1.0 / (1.0 + u)) if mode == "cauchy" else (1.0 / np.sqrt(1.0 + u))
                w_irls = np.repeat(w_edge, 7)
                Jw = J * w_irls[:, None]
                H = Jw.T @ J + lam * np.eye(n_vars, dtype=np.float64)
                g = Jw.T @ r
                try:
                    dx = -np.linalg.solve(H, g)
                except np.linalg.LinAlgError:
                    break
                x_cand = x + dx
                if _edge_loss(_residuals(x_cand)) < _edge_loss(r):
                    x = x_cand
                    lam = max(lam * 0.5, 1e-6)
                    if float(np.linalg.norm(dx)) < 1e-8:
                        break
                else:
                    lam = min(lam * 5.0, 1e4)
            return x

        x_s1 = _gn_irls(x0, mode="soft_l1", delta=0.15, max_iters=50)
        x_opt = _gn_irls(x_s1, mode="cauchy", delta=0.015, max_iters=60)

    r_opt = _residuals(x_opt)
    cost_after = float(0.5 * np.dot(r_opt, r_opt))
    poses_opt = _unpack_poses(x_opt)
    return poses_opt, {
        "cost_before": round(cost_before, 6),
        "cost_after": round(cost_after, 6),
        "n_seq_edges": len(seq_edges),
        "n_loop_edges": len(loop_edges),
    }


def merge_aligned_windows(
    windows: Sequence[Dict[str, Any]],
    global_transforms: Sequence[Tuple[float, np.ndarray, np.ndarray]],
    pose_out: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Applies globally optimized Sim(3) transforms T_global[k] to each window's 3D points & cameras,
    averaging overlapping camera centers and keeping highest-confidence per-pixel 3D estimates.
    """
    if not windows:
        raise ValueError("No windows provided for merging")
    n_total = max(max(w["frame_indices"]) for w in windows) + 1
    H, W_img = windows[0]["pts_map"].shape[1:3]

    global_pts = np.zeros((n_total, H, W_img, 3), dtype=np.float32)
    global_conf = np.zeros((n_total, H, W_img), dtype=np.float32)
    global_rgb = np.zeros((n_total, H, W_img, 3), dtype=np.float32)
    global_cams = np.zeros((n_total, 3), dtype=np.float32)
    global_rots = np.zeros((n_total, 3, 3), dtype=np.float64)
    rot_counts = np.zeros((n_total,), dtype=np.float64)
    cam_counts = np.zeros((n_total,), dtype=np.float32)
    filled = np.zeros((n_total,), dtype=bool)

    for win, (s, R, t) in zip(windows, global_transforms):
        f_idxs = list(win["frame_indices"])
        w_pts = np.asarray(win["pts_map"], dtype=np.float32)
        w_conf = np.asarray(win["conf_map"], dtype=np.float32)
        w_cams = np.asarray(win["cam_centers"], dtype=np.float32)
        w_rgb = np.asarray(win["rgb_map"], dtype=np.float32)

        aligned_pts = apply_sim3(w_pts, s, R, t)
        aligned_cams = apply_sim3(w_cams, s, R, t)
        w_rots = win.get("cam_rots")

        for local_i, g_i in enumerate(f_idxs):
            global_cams[g_i] += aligned_cams[local_i]
            cam_counts[g_i] += 1.0
            if w_rots is not None and local_i < len(w_rots):
                global_rots[g_i] += np.asarray(R, dtype=np.float64) @ np.asarray(w_rots[local_i], dtype=np.float64)
                rot_counts[g_i] += 1.0
            if not filled[g_i]:
                global_pts[g_i] = aligned_pts[local_i]
                global_conf[g_i] = w_conf[local_i]
                global_rgb[g_i] = w_rgb[local_i]
                filled[g_i] = True
            else:
                better = w_conf[local_i] > global_conf[g_i]
                global_pts[g_i][better] = aligned_pts[local_i][better]
                global_conf[g_i][better] = w_conf[local_i][better]

    global_cams /= np.maximum(cam_counts[:, None], 1.0)
    if pose_out is not None and np.any(rot_counts > 0):
        rots_out = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], n_total, axis=0)
        for gi in range(n_total):
            if rot_counts[gi] > 0:
                U, _, Vt = np.linalg.svd(global_rots[gi] / rot_counts[gi])
                Rm = U @ Vt
                if np.linalg.det(Rm) < 0:
                    U[:, -1] *= -1.0
                    Rm = U @ Vt
                rots_out[gi] = Rm.astype(np.float32)
        pose_out["cam_rots_c2w"] = rots_out
    return global_pts, global_conf, global_cams, global_rgb


def align_windows_sim3(
    windows: Sequence[Dict[str, Any]],
    conf_quantile: float = 0.55,
    max_corr_pts: int = 4000,
    scale_bounds: Optional[Tuple[float, float]] = (0.5, 2.0),
    cam_align_weight: int = 8,
    loop_edges: Optional[Sequence[Dict[str, Any]]] = None,
    loop_edge_weight: float = 2.0,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes sequential Sim(3) edges between consecutive overlapping windows, runs global
    Sim(3) pose-graph optimization (incorporating any verified loop_edges), and merges windows.
    """
    if not windows:
        raise ValueError("No windows provided for alignment")

    seq_edges: List[Dict[str, Any]] = []
    for k in range(1, len(windows)):
        s, R, t, rmse, inlier_ratio = compute_window_pair_sim3(
            windows[k - 1],
            windows[k],
            conf_quantile=conf_quantile,
            max_corr_pts=max_corr_pts,
            scale_bounds=scale_bounds,
            cam_align_weight=cam_align_weight,
        )
        seq_edges.append({
            "i": k - 1,
            "j": k,
            "s": s,
            "R": R,
            "t": t,
            "inlier_rmse": rmse,
            "inlier_ratio": inlier_ratio,
            "weight": 1.0,
        })
        if verbose:
            print(f"[Sim3] Edge w{k-1}->w{k}: scale={s:.3f}, inlier_rmse={rmse:.4f}, inliers={inlier_ratio*100:.0f}%")

    global_T, _ = optimize_sim3_pose_graph(
        len(windows),
        seq_edges=seq_edges,
        loop_edges=list(loop_edges or []),
        loop_edge_weight=loop_edge_weight,
    )
    return merge_aligned_windows(windows, global_T)


# ---------------------------------------------------------------------------
# Universal Loop-Closure Candidate Detection (CLIP + Object-Bag / HSV Fallback)
# ---------------------------------------------------------------------------
def _compute_spatial_hist_descriptor(img_path: str) -> np.ndarray:
    """Fallback visual descriptor: 2x2 spatial grid HSV/RGB color histograms (L2-normalized)."""
    import cv2

    img = cv2.imread(img_path)
    if img is None:
        return np.zeros(192, dtype=np.float32)
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    feats: List[np.ndarray] = []
    for r0, r1 in ((0, h // 2), (h // 2, h)):
        for c0, c1 in ((0, w // 2), (w // 2, w)):
            patch = hsv[r0:r1, c0:c1]
            for ch, rng in ((0, (0, 180)), (1, (0, 256)), (2, (0, 256))):
                hist, _ = np.histogram(patch[:, :, ch], bins=16, range=rng)
                feats.append(hist.astype(np.float32))
    vec = np.concatenate(feats, axis=0)
    nrm = float(np.linalg.norm(vec))
    return (vec / nrm) if nrm > 1e-8 else vec


def compute_window_visual_descriptors(
    frame_paths: Sequence[str],
    win_indices: Sequence[Sequence[int]],
    samples_per_window: int = 4,
) -> Tuple[np.ndarray, str]:
    """
    Computes one L2-normalized visual descriptor per window by averaging embeddings of
    representative frames using CLIP ViT-B/32 (with automatic spatial HSV histogram fallback).
    """
    n_win = len(win_indices)
    if n_win == 0:
        return np.zeros((0, 1), dtype=np.float32), "none"

    try:
        import clip
        import torch
        from PIL import Image

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device)
        model.eval()
        descs: List[np.ndarray] = []
        with torch.no_grad():
            for idxs in win_indices:
                k = min(samples_per_window, len(idxs))
                sel = [idxs[p] for p in np.linspace(0, len(idxs) - 1, k, dtype=int)]
                imgs = torch.stack([preprocess(Image.open(frame_paths[fi]).convert("RGB")) for fi in sel]).to(device)
                emb = model.encode_image(imgs).float()
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                mean_emb = emb.mean(dim=0)
                mean_emb = mean_emb / mean_emb.norm().clamp(min=1e-8)
                descs.append(mean_emb.cpu().numpy().astype(np.float32))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return np.vstack(descs), "CLIP-ViT-B/32"
    except Exception:
        descs = []
        for idxs in win_indices:
            k = min(samples_per_window, len(idxs))
            sel = [idxs[p] for p in np.linspace(0, len(idxs) - 1, k, dtype=int)]
            vecs = [_compute_spatial_hist_descriptor(frame_paths[fi]) for fi in sel]
            mean_v = np.mean(np.vstack(vecs), axis=0)
            nrm = float(np.linalg.norm(mean_v))
            descs.append((mean_v / nrm) if nrm > 1e-8 else mean_v)
        return np.vstack(descs).astype(np.float32), "HSV-SpatialHist"


def compute_window_object_bags(
    dets_per_frame: Sequence[Sequence[Dict[str, Any]]],
    win_indices: Sequence[Sequence[int]],
    classes: Sequence[str],
) -> np.ndarray:
    """Builds L2-normalized confidence-weighted object-class bag descriptors per window."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    bags = np.zeros((len(win_indices), max(1, len(classes))), dtype=np.float32)
    for wi, idxs in enumerate(win_indices):
        for fi in idxs:
            if fi >= len(dets_per_frame):
                continue
            for d in dets_per_frame[fi]:
                ci = cls_to_idx.get(d["label"])
                if ci is not None:
                    bags[wi, ci] += float(d.get("conf", 1.0))
        nrm = float(np.linalg.norm(bags[wi]))
        if nrm > 1e-8:
            bags[wi] /= nrm
    return bags


def detect_loop_candidates(
    visual_descs: np.ndarray,
    object_bags: Optional[np.ndarray] = None,
    min_window_gap: int = 2,
    sim_threshold: float = 0.78,
    max_candidates: int = 4,
    visual_weight: float = 0.75,
) -> List[Dict[str, Any]]:
    """
    Finds top non-adjacent window pairs (i, j) with j - i >= min_window_gap whose combined
    visual + object-bag cosine similarity meets sim_threshold.
    """
    n_win = visual_descs.shape[0]
    if n_win < min_window_gap + 1:
        return []

    v_sim = visual_descs @ visual_descs.T
    has_obj = object_bags is not None and object_bags.shape[0] == n_win
    o_norms = np.linalg.norm(object_bags, axis=1) if has_obj else np.zeros(n_win)
    o_sim = (object_bags @ object_bags.T) if has_obj else np.zeros((n_win, n_win), dtype=np.float32)

    vw = float(np.clip(visual_weight, 0.0, 1.0))
    candidates: List[Dict[str, Any]] = []
    for i in range(n_win):
        for j in range(i + min_window_gap, n_win):
            vs = float(v_sim[i, j])
            if has_obj and o_norms[i] > 1e-6 and o_norms[j] > 1e-6:
                os_ij = float(o_sim[i, j])
                comb = vw * vs + (1.0 - vw) * os_ij
            else:
                os_ij = 0.0
                comb = vs
            if comb >= sim_threshold:
                candidates.append({
                    "i": i,
                    "j": j,
                    "sim": round(comb, 4),
                    "visual_sim": round(vs, 4),
                    "object_sim": round(os_ij, 4),
                })

    candidates.sort(key=lambda c: -c["sim"])
    return candidates[: max(0, int(max_candidates))]


# ---------------------------------------------------------------------------
# Scene Point Filtering, 2D->3D Lifting & Upgraded 3D Object Fusion
# ---------------------------------------------------------------------------
def orient_world_frame(
    pts_map: np.ndarray,
    cams: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts OpenCV (+Y down) VGGT coordinates to +Y up with origin at first camera pose."""
    pts = pts_map.copy()
    c = cams.copy()
    pts[..., 1] *= -1.0
    c[:, 1] *= -1.0
    origin = c[0].copy()
    pts -= origin
    c -= origin
    return pts, c


def orient_camera_poses(
    cams_oriented: np.ndarray,
    cam_rots_c2w: Optional[np.ndarray],
) -> np.ndarray:
    """Build (N, 4, 4) right-handed +Y-up c2w matrices from oriented camera centers and OpenCV R_c2w.

    OpenCV camera frame (+X right, +Y down, +Z forward) in OpenCV world (+Y down) is mapped to
    +Y-up world with right-handed camera axes (+X right, +Y up, +Z forward) via R' = F @ R @ F,
    where F = diag(1, -1, 1), preserving det(R') = +1 and exact optical-axis forward direction.
    """
    n = len(cams_oriented)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n, axis=0)
    if n == 0:
        return poses
    F = np.diag([1.0, -1.0, 1.0])
    for i in range(n):
        if cam_rots_c2w is not None and i < len(cam_rots_c2w):
            R_old = np.asarray(cam_rots_c2w[i], dtype=np.float64)
            R_new = F @ R_old @ F
            # Re-orthonormalize for numerical cleanliness
            U, _, Vt = np.linalg.svd(R_new)
            Rm = U @ Vt
            if np.linalg.det(Rm) < 0:
                U[:, -1] *= -1.0
                Rm = U @ Vt
            poses[i, :3, :3] = Rm.astype(np.float32)
        poses[i, :3, 3] = np.asarray(cams_oriented[i], dtype=np.float32)
    return poses


def filter_confident_points(
    pts_map: np.ndarray,
    conf_map: np.ndarray,
    rgb_map: np.ndarray,
    conf_quantile: float = 0.55,
    outlier_percentiles: Tuple[float, float] = (2.0, 98.0),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Universal confidence + spatial percentile filter.
    Naturally suppresses mirror/reflection phantom depth and extreme far outliers.
    """
    finite = np.all(np.isfinite(pts_map), axis=-1) & np.isfinite(conf_map)
    if not np.any(finite):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), 1.0
    # Per-frame confidence quantile so later rooms with slightly lower causal confidence
    # are never wiped out by higher-confidence early frames.
    valid = np.zeros_like(finite, dtype=bool)
    for t in range(conf_map.shape[0]):
        ft = finite[t]
        if np.any(ft):
            th_t = float(np.quantile(conf_map[t][ft], conf_quantile))
            valid[t] = ft & (conf_map[t] >= th_t)
    pts = pts_map[valid]
    cols = np.clip(rgb_map[valid], 0.0, 1.0)
    if pts.shape[0] < 16:
        return pts, cols, 1.0

    lo, hi = outlier_percentiles
    bounds_lo = np.percentile(pts, lo, axis=0)
    bounds_hi = np.percentile(pts, hi, axis=0)
    in_box = np.all((pts >= bounds_lo) & (pts <= bounds_hi), axis=1)
    pts = pts[in_box]
    cols = cols[in_box]
    span = np.max(pts, axis=0) - np.min(pts, axis=0) if pts.shape[0] > 0 else np.ones(3)
    scene_extent = float(np.linalg.norm([span[0], span[2]]))
    return pts.astype(np.float32), cols.astype(np.float32), max(scene_extent, 0.5)


def lift_boxes_to_3d(
    detections_per_frame: Sequence[Sequence[Dict[str, Any]]],
    pts_map: np.ndarray,
    conf_map: np.ndarray,
    orig_hw: Tuple[int, int],
    conf_quantile: float = 0.55,
    box_inner_ratio: float = 0.60,
    min_box_points: int = 12,
) -> List[Dict[str, Any]]:
    """
    Lifts 2D bounding boxes into 3D observations using per-pixel VGGT world_points.
    Uses inner box_inner_ratio crop to avoid background bleed at box edges,
    median for robust 3D center, and 15..85 percentile span for robust 3D size.
    """
    n_frames, H, W = conf_map.shape
    orig_h, orig_w = orig_hw
    sx = float(W) / max(float(orig_w), 1.0)
    sy = float(H) / max(float(orig_h), 1.0)
    margin = 0.5 * (1.0 - float(np.clip(box_inner_ratio, 0.1, 1.0)))

    observations: List[Dict[str, Any]] = []
    for fi in range(min(n_frames, len(detections_per_frame))):
        dets = detections_per_frame[fi]
        if not dets:
            continue
        f_conf = conf_map[fi]
        f_pts = pts_map[fi]
        finite_conf = f_conf[np.isfinite(f_conf)]
        if finite_conf.size == 0:
            continue
        conf_th = float(np.quantile(finite_conf, conf_quantile))

        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            gx1, gx2 = x1 * sx, x2 * sx
            gy1, gy2 = y1 * sy, y2 * sy
            bw, bh = gx2 - gx1, gy2 - gy1
            if bw <= 1.0 or bh <= 1.0:
                continue
            ix1 = max(0, int(np.floor(gx1 + margin * bw)))
            ix2 = min(W, int(np.ceil(gx2 - margin * bw)))
            iy1 = max(0, int(np.floor(gy1 + margin * bh)))
            iy2 = min(H, int(np.ceil(gy2 - margin * bh)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            sub_pts = f_pts[iy1:iy2, ix1:ix2]
            sub_conf = f_conf[iy1:iy2, ix1:ix2]
            valid = (sub_conf >= conf_th) & np.all(np.isfinite(sub_pts), axis=-1)
            pts = sub_pts[valid]
            if pts.shape[0] < min_box_points:
                continue

            center = np.median(pts, axis=0)
            size = np.maximum(np.percentile(pts, 85, axis=0) - np.percentile(pts, 15, axis=0), 0.02)
            observations.append({
                "frame_idx": fi,
                "label": str(d["label"]),
                "xyz": center.astype(np.float32),
                "size": size.astype(np.float32),
                "conf": float(d["conf"]),
                "n_pts": int(pts.shape[0]),
                "xyxy": [float(x1), float(y1), float(x2), float(y2)],
            })
    return observations


def fuse_scene_graph(
    observations: Sequence[Dict[str, Any]],
    scene_extent: float,
    merge_radius_ratio: float = 0.08,
    min_obs: int = 2,
    n_frames: int = 1,
    single_obs_keep_conf: float = 0.65,
    box_overlap_expand_ratio: float = 0.25,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Merges multi-view observations of the same 3D object per class label if EITHER:
      1. Their 3D centers are within adaptive merge_radius (via scipy.spatial.cKDTree), OR
      2. Their 3D bounding boxes overlap (expanded by box_overlap_expand_ratio * merge_radius).
    Prevents elongated objects (bathtubs, sofas, desks) from splitting into duplicate markers.
    """
    merge_radius = float(np.clip(merge_radius_ratio * max(scene_extent, 0.5), 0.05, 2.5))
    expand = float(max(0.0, box_overlap_expand_ratio)) * merge_radius
    if not observations:
        return [], merge_radius

    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for obs in observations:
        by_label.setdefault(obs["label"], []).append(obs)

    merged: List[Dict[str, Any]] = []
    for label, group in by_label.items():
        coords = np.asarray([o["xyz"] for o in group], dtype=np.float64)
        sizes = np.asarray([o["size"] for o in group], dtype=np.float64)
        m = len(group)
        parent = list(range(m))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        if m >= 2:
            # 1. Center-distance pairs via cKDTree
            if cKDTree is not None:
                tree = cKDTree(coords)
                pairs = tree.query_pairs(r=merge_radius)
            else:
                dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
                ia, ib = np.where(np.triu(dmat <= merge_radius, k=1))
                pairs = zip(ia.tolist(), ib.tolist())
            for a, b in pairs:
                _union(a, b)

            # 2. Expanded 3D bounding-box overlap pairs
            half = 0.5 * sizes + expand
            bmin = coords - half
            bmax = coords + half
            for a in range(m - 1):
                if m > a + 1:
                    ov = np.all(bmin[a] <= bmax[a + 1 :], axis=1) & np.all(bmin[a + 1 :] <= bmax[a], axis=1)
                    for offset in np.nonzero(ov)[0]:
                        _union(a, a + 1 + int(offset))

        clusters: Dict[int, List[Dict[str, Any]]] = {}
        for idx, obs in enumerate(group):
            clusters.setdefault(_find(idx), []).append(obs)

        for items in clusters.values():
            obs_count = len(items)
            confs = np.asarray([it["conf"] for it in items], dtype=np.float64)
            max_conf = float(np.max(confs))
            if n_frames >= 12 and obs_count < min_obs and max_conf < single_obs_keep_conf:
                continue
            weights = confs / max(float(np.sum(confs)), 1e-6)
            xyz_arr = np.asarray([it["xyz"] for it in items], dtype=np.float64)
            size_arr = np.asarray([it["size"] for it in items], dtype=np.float64)
            xyz_fused = np.sum(xyz_arr * weights[:, None], axis=0)
            lo_c = np.percentile(xyz_arr - 0.5 * size_arr, 15, axis=0)
            hi_c = np.percentile(xyz_arr + 0.5 * size_arr, 85, axis=0)
            size_fused = np.maximum(np.median(size_arr, axis=0), hi_c - lo_c)
            obj_entry: Dict[str, Any] = {
                "label": label,
                "xyz": [round(float(v), 4) for v in xyz_fused],
                "size": [round(float(v), 4) for v in size_fused],
                "conf": round(float(np.mean(confs)), 3),
                "max_conf": round(max_conf, 3),
                "obs_count": obs_count,
            }
            best_item = None
            best_score = -1.0
            for it in items:
                box = it.get("xyxy")
                if box is None or len(box) != 4:
                    continue
                bw = max(1.0, float(box[2]) - float(box[0]))
                bh = max(1.0, float(box[3]) - float(box[1]))
                score = float(it["conf"]) * math.sqrt(bw * bh)
                if score > best_score:
                    best_score = score
                    best_item = it
            if best_item is not None:
                obj_entry["best_crop"] = {
                    "frame_idx": int(best_item["frame_idx"]),
                    "xyxy": [round(float(v), 1) for v in best_item["xyxy"]],
                    "conf": round(float(best_item["conf"]), 4),
                }
            merged.append(obj_entry)

    merged.sort(key=lambda o: (-o["obs_count"], -o["conf"], o["label"]))
    for idx, obj in enumerate(merged, start=1):
        obj["id"] = idx
    return merged, round(merge_radius, 4)


# ---------------------------------------------------------------------------
# Visual Re-ID Embeddings (DINOv2-small with lightweight HSV+gradient fallback)
# ---------------------------------------------------------------------------
def _compute_crop_hist_embedding(crop_rgb: np.ndarray) -> np.ndarray:
    """Fast deterministic 128-dim L2-normalized HSV + spatial gradient descriptor (CPU fallback)."""
    arr = np.asarray(crop_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        out = np.zeros(128, dtype=np.float32)
        out[0] = 1.0
        return out
    rgb = arr[..., :3]
    if float(rgb.max()) > 1.5:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    mr = nz & (cmax == r)
    mg = nz & (cmax == g) & ~mr
    mb = nz & ~mr & ~mg
    h[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6.0
    h[mg] = ((b[mg] - r[mg]) / delta[mg]) + 2.0
    h[mb] = ((r[mb] - g[mb]) / delta[mb]) + 4.0
    h = (h / 6.0) % 1.0
    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax

    # Global HSV histograms (32 + 16 + 16 = 64 dims)
    hh, _ = np.histogram(h, bins=32, range=(0.0, 1.0))
    sh, _ = np.histogram(s, bins=16, range=(0.0, 1.0))
    vh, _ = np.histogram(v, bins=16, range=(0.0, 1.0))
    # 2x2 spatial RGB mean/std (24 dims) + gradient orientation histogram (40 dims) = 128 dims
    H_c, W_c = v.shape
    hy, hx = max(1, H_c // 2), max(1, W_c // 2)
    spatial_feats: List[float] = []
    for sy0, sy1 in ((0, hy), (hy, H_c)):
        for sx0, sx1 in ((0, hx), (hx, W_c)):
            patch = rgb[sy0:max(sy0 + 1, sy1), sx0:max(sx0 + 1, sx1)]
            spatial_feats.extend(patch.mean(axis=(0, 1)).tolist())
            spatial_feats.extend(patch.std(axis=(0, 1)).tolist())
    gy = np.diff(v, axis=0, prepend=v[:1, :])
    gx = np.diff(v, axis=1, prepend=v[:, :1])
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)
    gh, _ = np.histogram(ang, bins=40, range=(0.0, 1.0), weights=mag)

    vec = np.concatenate([
        hh.astype(np.float32) / max(float(hh.sum()), 1.0),
        sh.astype(np.float32) / max(float(sh.sum()), 1.0),
        vh.astype(np.float32) / max(float(vh.sum()), 1.0),
        np.asarray(spatial_feats, dtype=np.float32),
        gh.astype(np.float32) / max(float(gh.sum()), 1e-6),
    ])
    norm = float(np.linalg.norm(vec))
    return (vec / max(norm, 1e-8)).astype(np.float32)


def extract_object_visual_embeddings(
    objects: List[Dict[str, Any]],
    frame_paths: Sequence[str],
    orig_hw: Tuple[int, int],
    cfg: Dict[str, Any],
) -> Tuple[str, float]:
    """Extract L2-normalized visual_emb for each 3D object from its best 2D crop.

    Runs after StreamVGGT and YOLO-World release GPU VRAM so T4 peak memory stays low.
    Prefers DINOv2-small (transformers -> torch.hub), with a deterministic CPU HSV+gradient fallback.
    """
    t0 = time.perf_counter()
    if not objects or not frame_paths:
        return "none", 0.0

    from PIL import Image

    pad_ratio = float(cfg.get("reid_crop_pad", 0.08))
    model_id = str(cfg.get("reid_model", "facebook/dinov2-small"))
    img_cache: Dict[int, Image.Image] = {}
    crops: List[Tuple[int, Image.Image]] = []

    for idx, obj in enumerate(objects):
        bc = obj.get("best_crop")
        if not bc:
            continue
        fi = int(bc["frame_idx"])
        if fi < 0 or fi >= len(frame_paths) or not os.path.isfile(frame_paths[fi]):
            continue
        if fi not in img_cache:
            img_cache[fi] = Image.open(frame_paths[fi]).convert("RGB")
        im = img_cache[fi]
        iw, ih = im.size
        x1, y1, x2, y2 = [float(v) for v in bc["xyxy"]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        px = pad_ratio * bw
        py = pad_ratio * bh
        cx1 = max(0, int(math.floor(x1 - px)))
        cy1 = max(0, int(math.floor(y1 - py)))
        cx2 = min(iw, int(math.ceil(x2 + px)))
        cy2 = min(ih, int(math.ceil(y2 + py)))
        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
            continue
        crops.append((idx, im.crop((cx1, cy1, cx2, cy2))))

    if not crops:
        return "none", round(time.perf_counter() - t0, 2)

    emb_model_name = "hsv_grad_hist_v1"
    vecs: Optional[np.ndarray] = None

    # Backend 1: HuggingFace transformers facebook/dinov2-small (already installed in Colab)
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        try:
            pil_list = [c for _, c in crops]
            out_chunks: List[np.ndarray] = []
            bs = 16
            with torch.no_grad():
                for start in range(0, len(pil_list), bs):
                    inputs = processor(images=pil_list[start : start + bs], return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
                    outputs = model(pixel_values=pixel_values)
                    cls_emb = outputs.last_hidden_state[:, 0, :].float()
                    cls_emb = cls_emb / cls_emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    out_chunks.append(cls_emb.cpu().numpy())
            vecs = np.concatenate(out_chunks, axis=0)
            emb_model_name = "dinov2-small"
        finally:
            del model, processor
            if device == "cuda":
                torch.cuda.empty_cache()
    except Exception as exc_tf:
        # Backend 2: torch.hub facebookresearch/dinov2 dinov2_vits14
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device=device, dtype=dtype).eval()
            try:
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
                batch_np = np.stack(
                    [np.asarray(c.resize((224, 224)), dtype=np.float32).transpose(2, 0, 1) / 255.0 for _, c in crops],
                    axis=0,
                )
                batch_np = (batch_np - mean) / std
                out_chunks = []
                bs = 16
                with torch.no_grad():
                    for start in range(0, len(batch_np), bs):
                        ten = torch.from_numpy(batch_np[start : start + bs]).to(device=device, dtype=dtype)
                        feat = model(ten).float()
                        feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        out_chunks.append(feat.cpu().numpy())
                vecs = np.concatenate(out_chunks, axis=0)
                emb_model_name = "dinov2-small"
            finally:
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
        except Exception as exc_hub:
            print(f"[Re-ID] DINOv2 unavailable ({exc_tf}; {exc_hub}) -> using CPU HSV+gradient fallback")
            vecs = np.stack([_compute_crop_hist_embedding(np.asarray(c)) for _, c in crops], axis=0)
            emb_model_name = "hsv_grad_hist_v1"

    for (obj_idx, _), vec in zip(crops, vecs):
        objects[obj_idx]["visual_emb"] = [round(float(v), 4) for v in vec]
        objects[obj_idx]["emb_model"] = emb_model_name

    for im in img_cache.values():
        try:
            im.close()
        except Exception:
            pass

    elapsed = round(time.perf_counter() - t0, 2)
    return emb_model_name, elapsed


# ---------------------------------------------------------------------------
# Live HVWE clean_v2 Bridge
# ---------------------------------------------------------------------------
def ensure_hvwe_unpacked(zip_path: str, local_dir: str) -> str:
    if os.path.isfile(zip_path):
        need = not os.path.isdir(os.path.join(local_dir, "src", "hvwe"))
        if not need and os.path.getmtime(zip_path) > os.path.getmtime(local_dir):
            need = True
        if need:
            os.makedirs(local_dir, exist_ok=True)
            print(f"[HVWE] Unpacking {zip_path} -> {local_dir} ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(local_dir)
        return local_dir
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.isdir(os.path.join(here, "src", "hvwe")):
        return here
    if os.path.isdir(os.path.join(local_dir, "src", "hvwe")):
        return local_dir
    raise FileNotFoundError(f"HVWE clean_v2 not found at {zip_path} or {local_dir}")


def run_hvwe_bridge(
    objects: Sequence[Dict[str, Any]],
    cams: np.ndarray,
    timestamps: Sequence[float],
    sample_dt_sec: float,
    hvwe_steps: int,
    hvwe_root: str,
) -> Dict[str, Any]:
    """
    Feeds the merged 3D Scene Graph objects into HVWE clean_v2 RightHemisphere
    across sampled camera trajectory poses and records latencies & emergent relations.
    """
    src_dir = os.path.join(hvwe_root, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from hvwe.contracts import SensoryPulse
    from hvwe.sdk import RightHemisphere

    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=float(sample_dt_sec), horizon_steps=5)
    n_cams = max(1, len(cams))
    n_steps = max(2, min(int(hvwe_steps), n_cams))
    step_idxs = np.linspace(0, n_cams - 1, n_steps, dtype=int).tolist()

    step_latencies: List[float] = []
    pred_latencies: List[float] = []
    last_res: Dict[str, Any] = {}
    all_hazards: List[Any] = []
    all_attached: List[Tuple[int, int]] = []

    zero_vel = np.zeros(3, dtype=np.float32)
    for si, ci in enumerate(step_idxs):
        cam = cams[ci] if len(cams) > 0 else np.zeros(3, dtype=np.float32)
        me = brain.core.instances[brain.self_id]
        me.coords[0] = float(cam[0])
        me.coords[1] = 0.0
        me.coords[2] = float(cam[2])

        t_now = float(timestamps[ci]) if ci < len(timestamps) else float(si * sample_dt_sec)
        pulses = [
            SensoryPulse(
                source_type_id=1,
                external_ref=int(obj["id"]),
                timestamp=t_now,
                coords=np.asarray(obj["xyz"], dtype=np.float32),
                velocity=zero_vel,
                confidence=float(obj["conf"]),
                frame_id="world",
                half_extents=np.maximum(np.asarray(obj["size"], dtype=np.float32) * 0.5, 0.05),
                name=str(obj["label"]),
            )
            for obj in objects
        ]
        t0 = time.perf_counter()
        last_res = brain.step(pulses)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        fc_ms = float((brain.last_forecast or {}).get("elapsed_ms", 0.0))
        if si >= 1 or n_steps == 1:
            step_latencies.append(dt_ms)
            pred_latencies.append(fc_ms)

        nf = last_res.get("neural_field") or {}
        if nf.get("hazards"):
            all_hazards.extend(nf["hazards"])
        if nf.get("attached"):
            all_attached.extend(nf["attached"])

    routing = last_res.get("cortical_routing") or {}
    summary = {
        "entities_loaded": len(objects),
        "active_objects": int(last_res.get("active_objects", 0)),
        "steps_run": n_steps,
        "step_median_ms": round(float(np.median(step_latencies)) if step_latencies else 0.0, 2),
        "predict_horizon_median_ms": round(float(np.median(pred_latencies)) if pred_latencies else 0.0, 2),
        "decision_mode": str((last_res.get("decision") or {}).get("mode", "")),
        "surprises_count": len(last_res.get("surprises") or {}),
        "world_events_count": len(last_res.get("world_events") or []),
        "social_relations_count": len(last_res.get("social_relations") or []),
        "supports_attached_count": len(set(tuple(x) for x in all_attached)),
        "hazards_count": len(all_hazards),
        "cortical_routing": {
            "threat_physics": len(routing.get("threat_physics") or []),
            "social_utility": len(routing.get("social_utility") or []),
            "novelty_sleep": len(routing.get("novelty_sleep") or []),
        },
    }
    brain.close()
    return summary


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_scene_topview(
    pts: np.ndarray,
    colors: np.ndarray,
    cams: np.ndarray,
    timestamps: Sequence[float],
    objects: Sequence[Dict[str, Any]],
    stats: Dict[str, Any],
    hvwe_summary: Dict[str, Any],
    out_png: str,
    loop_closures: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1.0], height_ratios=[1.2, 1.0])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_y = fig.add_subplot(gs[0, 1])
    ax_txt = fig.add_subplot(gs[1, 1])

    # 1. Left: Top-down X-Z map (desaturated scene points + crisp objects + trajectory + loops)
    if pts.shape[0] > 65000:
        step = max(1, pts.shape[0] // 65000)
        pts_s, col_s = pts[::step], colors[::step]
    else:
        pts_s, col_s = pts, colors

    if pts_s.shape[0] > 0:
        gray = np.mean(col_s, axis=1, keepdims=True)
        muted = np.clip(0.70 * gray + 0.30 * col_s, 0.25, 0.85)
        ax_map.scatter(pts_s[:, 0], pts_s[:, 2], c=muted, s=1.0, alpha=0.40, linewidths=0)

    ax_map.plot(cams[:, 0], cams[:, 2], "-o", color="#e53935", linewidth=2.0, markersize=3.0, label="Camera trajectory", zorder=4)

    accepted_loops = [lc for lc in (loop_closures or []) if lc.get("accepted")]
    for idx_lc, lc in enumerate(accepted_loops):
        fi = int(lc["frame_i"])
        fj = int(lc["frame_j"])
        if 0 <= fi < len(cams) and 0 <= fj < len(cams):
            ax_map.plot(
                [cams[fi, 0], cams[fj, 0]],
                [cams[fi, 2], cams[fj, 2]],
                linestyle="--",
                color="#00bcd4",
                linewidth=2.0,
                alpha=0.90,
                label="Loop closure" if idx_lc == 0 else None,
                zorder=5,
            )

    ax_map.scatter([cams[0, 0]], [cams[0, 2]], c="#00e676", s=85, zorder=6, edgecolors="black", label="Start")
    ax_map.scatter([cams[-1, 0]], [cams[-1, 2]], c="#ffd600", s=85, zorder=6, edgecolors="black", label="End")

    cmap = plt.get_cmap("tab20")
    unique_labels = sorted({o["label"] for o in objects})
    label_color = {lbl: cmap(i % 20) for i, lbl in enumerate(unique_labels)}

    for obj in objects:
        ox, _, oz = obj["xyz"]
        sx, _, sz = obj["size"]
        col = label_color[obj["label"]]
        rect = Rectangle(
            (ox - sx * 0.5, oz - sz * 0.5),
            max(sx, 0.04),
            max(sz, 0.04),
            linewidth=1.3,
            edgecolor=col,
            facecolor=col,
            alpha=0.22,
            zorder=5,
        )
        ax_map.add_patch(rect)
        ax_map.scatter([ox], [oz], c=[col], s=55, edgecolors="black", linewidths=0.7, zorder=7)
        ax_map.annotate(
            f"#{obj['id']} {obj['label']}",
            (ox, oz),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, alpha=0.80, lw=0.8),
            zorder=8,
        )

    backend_lbl = "StreamVGGT" if stats.get("backend") == "streamvggt" else f"VGGT ({len(accepted_loops)} loop(s))"
    ax_map.set_title(
        f"3D Scene Graph Top View (X-Z) — {len(objects)} fused 3D objects [{backend_lbl}]"
    )
    ax_map.set_xlabel("X (VGGT units)")
    ax_map.set_ylabel("Z (VGGT units)")
    ax_map.axis("equal")
    ax_map.grid(True, alpha=0.25)
    ax_map.legend(loc="best", fontsize=8.5)

    # 2. Top-Right: Camera height drift Y(t)
    t_arr = np.asarray(timestamps[: len(cams)], dtype=np.float32)
    ax_y.plot(t_arr, cams[:, 1], "-o", color="#1e88e5", linewidth=1.8, markersize=3)
    ax_y.axhline(0.0, color="gray", linestyle="--", alpha=0.5)
    ax_y.set_title("Camera Height Drift Y(t)")
    ax_y.set_xlabel("Video time (s)")
    ax_y.set_ylabel("ΔY (VGGT units)")
    ax_y.grid(True, alpha=0.25)

    # 3. Bottom-Right: Compact summary box
    ax_txt.axis("off")
    top_cls: Dict[str, int] = {}
    for o in objects:
        top_cls[o["label"]] = top_cls.get(o["label"], 0) + 1
    cls_str = ", ".join(f"{k}:{v}" for k, v in sorted(top_cls.items(), key=lambda kv: -kv[1])[:8]) or "none"
    if stats.get("backend") == "streamvggt":
        geo_line = f"StreamVGGT: {stats['n_frames']} frames (KV<={stats.get('max_kv_frames', CONFIG['max_kv_frames'])}, anchor={stats.get('anchor_frames', CONFIG['anchor_frames'])})"
        time_line = f"StreamVGGT: {stats['vggt_sec']} s | YOLO-World: {stats['yolo_sec']} s"
    else:
        geo_line = f"Frames: {stats['n_frames']} ({stats.get('n_windows', 1)} windows, overlap={CONFIG['overlap_frames']}) | Loops: {stats.get('loops_verified', 0)}"
        time_line = f"VGGT: {stats['vggt_sec']} s | YOLO-World: {stats['yolo_sec']} s"
    summary_lines = [
        "=== 3D Scene Graph + HVWE Summary ===",
        geo_line,
        f"Duration: {stats['video_duration_s']} s | Points: {stats['points_filtered']:,}",
        f"3D Objects: {len(objects)} (raw obs: {stats['raw_observations']}, r={stats['merge_radius']})",
        f"Top classes: {cls_str}",
        time_line,
        f"Peak VRAM: {stats['peak_vram_gb']} GB | GPU: {stats['gpu']}",
        "--- HVWE clean_v2 Bridge ---",
        f"Loaded: {hvwe_summary['entities_loaded']} | Active: {hvwe_summary['active_objects']}",
        f"step(): {hvwe_summary['step_median_ms']} ms | predict_horizon: {hvwe_summary['predict_horizon_median_ms']} ms",
        f"Mode: {hvwe_summary['decision_mode']} | Surprises: {hvwe_summary['surprises_count']} | Hazards: {hvwe_summary['hazards_count']}",
    ]
    ax_txt.text(
        0.02, 0.96, "\n".join(summary_lines),
        va="top", ha="left", fontsize=8.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", fc="#f7f9fc", ec="#b0bec5"),
    )

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Runtime / Colab Helpers
# ---------------------------------------------------------------------------
def ensure_drive(drive_root: str) -> None:
    if os.path.isdir("/content") and not os.path.isdir(drive_root):
        from google.colab import drive
        drive.mount("/content/drive")


def resolve_video_path(cfg: Dict[str, Any], cli_video: Optional[str] = None) -> str:
    for candidate in (cli_video, os.environ.get("HVWE_VIDEO"), cfg.get("video_path")):
        if candidate and os.path.isfile(candidate):
            return candidate

    drive_root = cfg["drive_root"]
    search_dirs = [
        os.path.join(drive_root, "видео для обучения "),
        os.path.join(drive_root, "видео для обучения"),
        os.path.join(drive_root, "hvwe_vsibench", "videos"),
        os.path.join(drive_root, "hvwe_vsibench"),
    ]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if fname.lower().endswith(VIDEO_EXTS):
                full = os.path.join(d, fname)
                if os.path.isfile(full):
                    return full

    for ext in VIDEO_EXTS:
        matches = glob.glob(os.path.join(drive_root, "**", f"*{ext}"), recursive=True)
        if matches:
            return sorted(matches)[0]
    raise FileNotFoundError("No video found. Pass --video <path> or set HVWE_VIDEO=<path>.")


def ensure_dependencies(cfg: Dict[str, Any]) -> None:
    backend = str(cfg.get("backend", "streamvggt")).lower()
    if backend == "streamvggt":
        sv_dir = str(cfg["streamvggt_dir"])
        if not os.path.isdir(sv_dir):
            print("[Setup] Cloning wzzheng/StreamVGGT ...")
            subprocess.check_call(
                ["git", "clone", "--depth", "1", "https://github.com/wzzheng/StreamVGGT.git", sv_dir]
            )
        sv_src = os.path.join(sv_dir, "src")
        if sv_src not in sys.path:
            sys.path.insert(0, sv_src)
    else:
        vggt_dir = str(cfg["vggt_dir"])
        if not os.path.isdir(vggt_dir):
            print("[Setup] Cloning facebookresearch/vggt ...")
            subprocess.check_call(
                ["git", "clone", "--depth", "1", "https://github.com/facebookresearch/vggt.git", vggt_dir]
            )
        if vggt_dir not in sys.path:
            sys.path.insert(0, vggt_dir)

    pkgs = []
    for mod, pkg in (
        ("einops", "einops"),
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("transformers", "transformers"),
        ("ultralytics", "ultralytics"),
    ):
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        print(f"[Setup] Installing missing packages: {pkgs}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _ensure_transformers_compat() -> None:
    """Compat shim if transformers>=5 removes deprecated transformers.file_utils."""
    if "transformers.file_utils" in sys.modules:
        return
    try:
        import transformers.file_utils  # noqa: F401
    except Exception:
        try:
            import transformers.utils as _tf_utils
            sys.modules["transformers.file_utils"] = _tf_utils
        except Exception:
            pass


def prune_kv_cache(
    past_key_values: List[Optional[Tuple[Any, Any]]],
    max_entries: int,
    anchor_entries: int,
) -> List[Optional[Tuple[Any, Any]]]:
    """
    Bounded Anchor + Sliding Window KV-cache pruning for StreamVGGT.
    StreamVGGT stores each block's KV as (k, v) with shape
    (B, num_heads, num_entries, tokens_per_entry, head_dim), concatenated on dim=2.
    Keeps the first anchor_entries (locking world frame 0) + most recent tail entries,
    yielding O(1) GPU memory on arbitrarily long videos.
    """
    if max_entries <= 0:
        return past_key_values
    pruned: List[Optional[Tuple[Any, Any]]] = []
    for kv in past_key_values:
        if kv is None:
            pruned.append(None)
            continue
        k, v = kv
        n = int(k.shape[2])
        if n <= max_entries:
            pruned.append((k, v))
            continue
        a = max(0, min(int(anchor_entries), max_entries - 1))
        tail = max_entries - a
        if isinstance(k, np.ndarray):
            if a > 0:
                k_new = np.ascontiguousarray(np.concatenate([k[:, :, :a], k[:, :, -tail:]], axis=2))
                v_new = np.ascontiguousarray(np.concatenate([v[:, :, :a], v[:, :, -tail:]], axis=2))
            else:
                k_new = np.ascontiguousarray(k[:, :, -tail:])
                v_new = np.ascontiguousarray(v[:, :, -tail:])
        else:
            import torch
            if a > 0:
                k_new = torch.cat([k[:, :, :a], k[:, :, -tail:]], dim=2).contiguous()
                v_new = torch.cat([v[:, :, :a], v[:, :, -tail:]], dim=2).contiguous()
            else:
                k_new = k[:, :, -tail:].contiguous()
                v_new = v[:, :, -tail:].contiguous()
        pruned.append((k_new, v_new))
    return pruned


def load_streamvggt_model(repo_id: str, device: str) -> Any:
    """Loads StreamVGGT weights directly onto target device to avoid Colab 12.7 GB CPU RAM OOM."""
    import gc
    import torch

    _ensure_transformers_compat()
    from streamvggt.models.streamvggt import StreamVGGT

    try:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file as safetensors_load_file

        sf_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        model = StreamVGGT()
        sd = safetensors_load_file(sf_path, device=device)
        try:
            model.load_state_dict(sd, strict=True, assign=True)
        except TypeError:
            model.load_state_dict(sd, strict=True)
        del sd
        gc.collect()
    except Exception as exc:
        print(f"[StreamVGGT] direct safetensors load fallback ({exc}); loading checkpoints.pth ...")
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(repo_id=repo_id, filename="checkpoints.pth")
        model = StreamVGGT()
        ckpt = torch.load(ckpt_path, map_location=device)
        try:
            model.load_state_dict(ckpt, strict=True, assign=True)
        except TypeError:
            model.load_state_dict(ckpt, strict=True)
        del ckpt
        gc.collect()
    model = model.to(device)
    model.eval()
    if device == "cuda":
        torch.cuda.empty_cache()
    return model


def run_streamvggt(
    frame_paths: Sequence[str],
    cfg: Dict[str, Any],
    model: Any = None,
    preprocess_fn: Any = None,
    pose_to_extri_fn: Any = None,
    pose_out: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, str, Dict[str, Any]]:
    """
    Runs StreamVGGT frame-by-frame in a single global coordinate system with
    T4-safe float16 + PyTorch SDPA and bounded anchor+sliding KV-cache (O(1) VRAM).
    Per-frame outputs are moved to CPU immediately so only model + bounded KV stay on GPU.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        cap_major = torch.cuda.get_device_capability()[0]
        dtype = torch.bfloat16 if cap_major >= 8 else torch.float16
        gpu_name = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
    else:
        dtype = torch.float32
        gpu_name = "CPU"

    max_kv_frames = int(cfg.get("max_kv_frames", 36))
    anchor_frames = int(cfg.get("anchor_frames", 4))

    print(
        f"[StreamVGGT] Device: {gpu_name} | dtype: {dtype} | "
        f"frames={len(frame_paths)} | KV-cache<= {max_kv_frames} (anchor={anchor_frames})"
    )

    if preprocess_fn is None or pose_to_extri_fn is None:
        _ensure_transformers_compat()
        if preprocess_fn is None:
            from streamvggt.utils.load_fn import load_and_preprocess_images
            preprocess_fn = load_and_preprocess_images
        if pose_to_extri_fn is None:
            from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri
            pose_to_extri_fn = pose_encoding_to_extri_intri

    owns_model = model is None
    if owns_model:
        model = load_streamvggt_model(str(cfg.get("streamvggt_repo", "lch01/StreamVGGT")), device)

    t0 = time.perf_counter()
    images = preprocess_fn(list(frame_paths))  # (N, 3, H, W) on CPU
    n_frames, _, H, W = images.shape

    past_key_values: List[Optional[Tuple[Any, Any]]] = [None] * int(model.aggregator.depth)
    past_key_values_camera: List[Optional[Tuple[Any, Any]]] = [None] * int(model.camera_head.trunk_depth)
    cam_iters_per_frame = 4
    kv_evictions = 0

    all_pts: List[np.ndarray] = []
    all_conf: List[np.ndarray] = []
    all_pose_enc: List[Any] = []

    with torch.no_grad():
        for i in range(n_frames):
            img_i = images[i : i + 1].unsqueeze(0).to(device, non_blocking=(device == "cuda"))  # (1, 1, 3, H, W)

            with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                agg_out = model.aggregator(
                    img_i,
                    past_key_values=past_key_values,
                    use_cache=True,
                    past_frame_idx=i,
                )
            if isinstance(agg_out, tuple) and len(agg_out) == 3:
                aggregated_tokens, patch_start_idx, past_key_values = agg_out
            else:
                aggregated_tokens, patch_start_idx = agg_out

            # Keep heads in fp32 (matches official StreamVGGT.inference)
            with torch.amp.autocast(device_type=device, enabled=False):
                pose_enc_list, past_key_values_camera = model.camera_head(
                    aggregated_tokens,
                    past_key_values_camera=past_key_values_camera,
                    use_cache=True,
                )
                pose_enc_i = pose_enc_list[-1][:, 0, :]  # (1, 9)

                pts3d_i, pts3d_conf_i = model.point_head(
                    aggregated_tokens,
                    images=img_i,
                    patch_start_idx=patch_start_idx,
                )
                pts3d_i = pts3d_i[:, 0].squeeze(0)       # (H, W, 3)
                pts3d_conf_i = pts3d_conf_i[:, 0].squeeze(0)  # (H, W)

            all_pts.append(pts3d_i.detach().float().cpu().numpy())
            all_conf.append(pts3d_conf_i.detach().float().cpu().numpy())
            all_pose_enc.append(pose_enc_i.detach().float().cpu())

            if i == 0 and past_key_values_camera and past_key_values_camera[0] is not None:
                cam_iters_per_frame = max(1, int(past_key_values_camera[0][0].shape[2]))

            if past_key_values and past_key_values[0] is not None and int(past_key_values[0][0].shape[2]) > max_kv_frames:
                past_key_values = prune_kv_cache(past_key_values, max_kv_frames, anchor_frames)
                kv_evictions += 1
            if (
                past_key_values_camera
                and past_key_values_camera[0] is not None
                and int(past_key_values_camera[0][0].shape[2]) > max_kv_frames * cam_iters_per_frame
            ):
                past_key_values_camera = prune_kv_cache(
                    past_key_values_camera,
                    max_kv_frames * cam_iters_per_frame,
                    anchor_frames * cam_iters_per_frame,
                )

            del img_i, agg_out, aggregated_tokens, pose_enc_list, pose_enc_i, pts3d_i, pts3d_conf_i

    pose_enc_all = torch.cat(all_pose_enc, dim=0).unsqueeze(0)  # (1, N, 9)
    extrinsic, intrinsic = pose_to_extri_fn(pose_enc_all, (H, W))
    ext_np = extrinsic.squeeze(0).detach().float().cpu().numpy()  # (N, 3, 4)

    R_w2c = ext_np[:, :3, :3]
    t_vec = ext_np[:, :3, 3]
    cams = -np.einsum("sji,sj->si", R_w2c, t_vec).astype(np.float32)
    if pose_out is not None:
        pose_out["cam_rots_c2w"] = R_w2c.transpose(0, 2, 1).astype(np.float32)
        pose_out["image_size"] = [int(W), int(H)]
        if intrinsic is not None:
            try:
                int_np = intrinsic.squeeze(0).detach().float().cpu().numpy()
                fx = float(np.median(int_np[:, 0, 0]))
                if fx > 1e-3:
                    fov_h = float(np.degrees(2.0 * np.arctan2(0.5 * float(W), fx)))
                    pose_out["fov_deg"] = float(np.clip(fov_h, 30.0, 120.0))
            except Exception:
                pass

    pts_map = np.stack(all_pts, axis=0).astype(np.float32)
    conf_map = np.stack(all_conf, axis=0).astype(np.float32)
    rgb_map = images.permute(0, 2, 3, 1).float().cpu().numpy().astype(np.float32)

    final_kv_len = (
        int(past_key_values[0][0].shape[2])
        if (past_key_values and past_key_values[0] is not None)
        else 0
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device == "cuda" else 0.0

    del past_key_values, past_key_values_camera, images, pose_enc_all, extrinsic
    if owns_model:
        del model
    if device == "cuda":
        torch.cuda.empty_cache()

    kv_stats = {
        "max_kv_frames": max_kv_frames,
        "anchor_frames": anchor_frames,
        "final_kv_frames": final_kv_len,
        "kv_evictions": kv_evictions,
        "cam_iters_per_frame": cam_iters_per_frame,
    }
    return pts_map, conf_map, cams, rgb_map, elapsed_sec, peak_vram_gb, gpu_name, kv_stats


def extract_video_frames(
    video_path: str,
    out_dir: str,
    sample_dt_sec: float,
    max_frames: int,
) -> Tuple[List[str], List[float], Tuple[int, int], float]:
    """Samples frames uniformly across the ENTIRE video at ~sample_dt_sec (capped at max_frames)."""
    import cv2

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = (total / fps) if total > 0 else 0.0

    if total > 0:
        step = max(1, int(round(fps * sample_dt_sec)))
        idxs = list(range(0, total, step))
        if len(idxs) > max_frames:
            idxs = np.linspace(0, total - 1, max_frames, dtype=int).tolist()
        elif idxs[-1] != total - 1 and (total - 1 - idxs[-1]) > step // 2:
            idxs.append(total - 1)
    else:
        idxs = list(range(0, max_frames * int(round(fps * sample_dt_sec)), max(1, int(round(fps * sample_dt_sec)))))

    paths: List[str] = []
    timestamps: List[float] = []
    orig_hw: Tuple[int, int] = (0, 0)
    for k, fi in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if orig_hw == (0, 0):
            orig_hw = (int(frame.shape[0]), int(frame.shape[1]))
        p = os.path.join(out_dir, f"frame_{k:04d}.jpg")
        cv2.imwrite(p, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        paths.append(p)
        timestamps.append(round(fi / fps, 3))
    cap.release()
    if len(paths) < 4:
        raise RuntimeError(f"Too few frames extracted ({len(paths)}) from {video_path}")
    return paths, timestamps, orig_hw, round(duration_s, 2)


def _run_vggt_pass(
    model: Any,
    img_paths: Sequence[str],
    device: str,
    dtype: Any,
    frame_indices: Sequence[int],
) -> Dict[str, Any]:
    """Single VGGT-1B forward pass returning local 3D points, confidence, camera centers & rotations."""
    import torch
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = load_and_preprocess_images(list(img_paths)).to(device)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            imgs_b = images[None]
            agg_tokens, ps_idx = model.aggregator(imgs_b)
            pose_enc = model.camera_head(agg_tokens)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, imgs_b.shape[-2:])
            depth_map, depth_conf = model.depth_head(agg_tokens, imgs_b, ps_idx)

    ext_np = extrinsic.squeeze(0).float().cpu().numpy()
    int_np = intrinsic.squeeze(0).float().cpu().numpy()
    dep_np = depth_map.squeeze(0).float().cpu().numpy()
    conf_np = depth_conf.squeeze(0).float().cpu().numpy()
    rgb_np = images.permute(0, 2, 3, 1).float().cpu().numpy()

    R_w2c = ext_np[:, :3, :3]
    t_vec = ext_np[:, :3, 3]
    cam_centers = -np.einsum("sji,sj->si", R_w2c, t_vec).astype(np.float32)
    cam_rots = R_w2c.transpose(0, 2, 1).astype(np.float32)  # camera-to-world
    pts_map = unproject_depth_map_to_point_map(dep_np, ext_np, int_np).astype(np.float32)

    del images, imgs_b, agg_tokens, pose_enc, extrinsic, intrinsic, depth_map, depth_conf
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "frame_indices": list(frame_indices),
        "pts_map": pts_map,
        "conf_map": conf_np,
        "cam_centers": cam_centers,
        "cam_rots": cam_rots,
        "rgb_map": rgb_np,
    }


def verify_loop_vggt(
    model: Any,
    device: str,
    dtype: Any,
    frame_paths: Sequence[str],
    win_outputs: Sequence[Dict[str, Any]],
    candidates: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Geometrically verifies loop-closure candidates via a short 8-frame joint VGGT-1B pass
    (k frames from window i + k frames from window j), solving T_{i<-joint} and T_{j<-joint}
    to obtain the relative Sim(3) loop edge T_{i<-j} = T_{i<-joint} o inv(T_{j<-joint}).
    Returns (accepted_loop_edges, all_candidate_records).
    """
    k_per_win = max(2, int(cfg["loop_frames_per_window"]))
    max_rmse_ratio = float(cfg["loop_max_rmse_ratio"])
    scale_lo, scale_hi = cfg["loop_scale_bounds"]
    conf_q = float(cfg["conf_quantile"])
    cam_w = int(cfg["cam_align_weight"])

    accepted_edges: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []

    for cand in candidates:
        wi, wj = int(cand["i"]), int(cand["j"])
        win_i, win_j = win_outputs[wi], win_outputs[wj]
        idxs_i = win_i["frame_indices"]
        idxs_j = win_j["frame_indices"]

        ki = min(k_per_win, len(idxs_i))
        kj = min(k_per_win, len(idxs_j))
        loc_i = np.linspace(0, len(idxs_i) - 1, ki, dtype=int).tolist()
        loc_j = np.linspace(0, len(idxs_j) - 1, kj, dtype=int).tolist()
        joint_global = [idxs_i[p] for p in loc_i] + [idxs_j[p] for p in loc_j]
        joint_paths = [frame_paths[g] for g in joint_global]

        joint_win = _run_vggt_pass(model, joint_paths, device, dtype, joint_global)

        pairs_i = [(loc_i[p], p) for p in range(ki)]
        pairs_j = [(loc_j[p], ki + p) for p in range(kj)]

        si, Ri, ti, rmse_i, _ = compute_window_pair_sim3(
            win_i, joint_win,
            conf_quantile=conf_q,
            scale_bounds=None,
            cam_align_weight=cam_w,
            frame_pairs=pairs_i,
        )
        sj, Rj, tj, rmse_j, _ = compute_window_pair_sim3(
            win_j, joint_win,
            conf_quantile=conf_q,
            scale_bounds=None,
            cam_align_weight=cam_w,
            frame_pairs=pairs_j,
        )

        ext_i = _window_extent(win_i, conf_q)
        ext_j = _window_extent(win_j, conf_q)
        norm_rmse_i = rmse_i / max(ext_i, 0.25)
        norm_rmse_j = rmse_j / max(ext_j, 0.25)

        s_ij, R_ij, t_ij = sim3_compose((si, Ri, ti), sim3_inverse((sj, Rj, tj)))
        det_ok = (np.linalg.det(Ri) > 0.5) and (np.linalg.det(Rj) > 0.5) and (np.linalg.det(R_ij) > 0.5)
        scale_ok = (scale_lo <= s_ij <= scale_hi)
        rmse_ok = (max(norm_rmse_i, norm_rmse_j) <= max_rmse_ratio)
        accepted = bool(det_ok and scale_ok and rmse_ok)

        mid_frame_i = int(idxs_i[len(idxs_i) // 2])
        mid_frame_j = int(idxs_j[len(idxs_j) // 2])
        rec = {
            "i": wi,
            "j": wj,
            "frame_i": mid_frame_i,
            "frame_j": mid_frame_j,
            "sim": cand["sim"],
            "visual_sim": cand["visual_sim"],
            "object_sim": cand["object_sim"],
            "scale": round(float(s_ij), 4),
            "norm_rmse_i": round(float(norm_rmse_i), 4),
            "norm_rmse_j": round(float(norm_rmse_j), 4),
            "accepted": accepted,
        }
        records.append(rec)

        status = "ACCEPTED" if accepted else "REJECTED"
        print(
            f"[LoopClosure] Candidate (w{wi}, w{wj}) sim={cand['sim']:.3f} -> {status} "
            f"(norm_rmse={norm_rmse_i:.4f}/{norm_rmse_j:.4f}, scale={s_ij:.3f})"
        )
        if accepted:
            accepted_edges.append({
                "i": wi,
                "j": wj,
                "s": s_ij,
                "R": R_ij,
                "t": t_ij,
                "weight": float(cfg["loop_edge_weight"]),
            })

    return accepted_edges, records


def run_vggt_with_loop_closure(
    frame_paths: Sequence[str],
    win_indices: Sequence[Sequence[int]],
    loop_candidates: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], float, float, str]:
    """
    Loads VGGT-1B once, runs all overlapping sliding windows, and geometrically verifies
    loop-closure candidates before releasing GPU memory.
    """
    import torch
    from vggt.models.vggt import VGGT

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    print(f"[VGGT] Device: {gpu_name} | dtype: {dtype}")

    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    print(f"[VGGT] Running {len(win_indices)} sliding windows (size={cfg['window_frames']}, overlap={cfg['overlap_frames']}) ...")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    window_outputs: List[Dict[str, Any]] = []
    for idxs in win_indices:
        win_paths = [frame_paths[i] for i in idxs]
        window_outputs.append(_run_vggt_pass(model, win_paths, device, dtype, idxs))

    loop_edges: List[Dict[str, Any]] = []
    loop_records: List[Dict[str, Any]] = []
    if cfg.get("loop_closure_enabled", True) and loop_candidates:
        loop_edges, loop_records = verify_loop_vggt(
            model, device, dtype, frame_paths, window_outputs, loop_candidates, cfg
        )

    vggt_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if device == "cuda" else 0.0, 2)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return window_outputs, loop_edges, loop_records, vggt_sec, peak_vram_gb, gpu_name


def run_yolo_world(
    frame_paths: Sequence[str],
    cfg: Dict[str, Any],
) -> Tuple[List[List[Dict[str, Any]]], float]:
    """Runs open-vocabulary YOLO-World on all sampled frames."""
    from ultralytics import YOLOWorld

    t0 = time.perf_counter()
    yolo = YOLOWorld(cfg["yolo_model"])
    yolo.set_classes(list(cfg["classes"]))

    dets_per_frame: List[List[Dict[str, Any]]] = []
    batch_size = 16
    for start in range(0, len(frame_paths), batch_size):
        batch = list(frame_paths[start : start + batch_size])
        results = yolo.predict(batch, conf=float(cfg["yolo_conf"]), verbose=False)
        for res in results:
            frame_dets: List[Dict[str, Any]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                names = res.names
                for box, c, ci in zip(xyxy, confs, clss):
                    frame_dets.append({
                        "label": str(names[int(ci)]),
                        "conf": float(c),
                        "xyxy": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    })
            dets_per_frame.append(frame_dets)

    del yolo
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    yolo_sec = round(time.perf_counter() - t0, 2)
    return dets_per_frame, yolo_sec


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Universal Video -> 3D Scene Graph -> HVWE clean_v2")
    parser.add_argument("--video", type=str, default=None, help="Path to input video")
    parser.add_argument(
        "--backend",
        type=str,
        choices=("streamvggt", "vggt"),
        default=None,
        help="3D geometry backend (default: streamvggt)",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Max sampled video frames")
    parser.add_argument("--max-kv-frames", type=int, default=None, help="Max frames in StreamVGGT KV-cache")
    parser.add_argument("--anchor-frames", type=int, default=None, help="Anchor frames pinned in KV-cache")
    parser.add_argument("--sample-dt", type=float, default=None, help="Frame sampling interval in seconds")
    parser.add_argument("--fps", type=float, default=None, help="Sampling rate in frames/sec (overrides --sample-dt)")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for scene_graph.json / png")
    args, _ = parser.parse_known_args(argv)

    cfg = dict(CONFIG)
    if args.backend is not None:
        cfg["backend"] = args.backend
    if args.max_frames is not None:
        cfg["max_frames"] = int(args.max_frames)
    if args.max_kv_frames is not None:
        cfg["max_kv_frames"] = int(args.max_kv_frames)
    if args.anchor_frames is not None:
        cfg["anchor_frames"] = int(args.anchor_frames)
    if args.sample_dt is not None:
        cfg["sample_dt_sec"] = float(args.sample_dt)
    if args.fps is not None and args.fps > 0:
        cfg["sample_dt_sec"] = 1.0 / float(args.fps)
    if args.out_dir:
        cfg["out_dir"] = args.out_dir

    backend = str(cfg["backend"]).lower()
    ensure_drive(cfg["drive_root"])
    video_path = resolve_video_path(cfg, cli_video=args.video)
    print(f"[Pipeline] Video: {video_path} | Backend: {backend}")

    ensure_dependencies(cfg)
    frames_dir = "/content/scene_graph_frames" if os.path.isdir("/content") else "/tmp/scene_graph_frames"
    frame_paths, timestamps, orig_hw, duration_s = extract_video_frames(
        video_path, frames_dir, cfg["sample_dt_sec"], cfg["max_frames"]
    )
    print(f"[Pipeline] Sampled {len(frame_paths)} frames across {duration_s}s (orig={orig_hw[1]}x{orig_hw[0]})")

    loop_candidates: List[Dict[str, Any]] = []
    loop_edges: List[Dict[str, Any]] = []
    loop_records: List[Dict[str, Any]] = []
    desc_backend = "streaming_kv"
    pg_stats: Dict[str, Any] = {}
    kv_stats: Dict[str, Any] = {}
    pose_info: Dict[str, Any] = {}
    n_windows = 1

    if backend == "streamvggt":
        # 1. Streaming 3D geometry + poses in one global coordinate frame (O(1) KV-cache)
        pts_map, conf_map, cams, rgb_map, vggt_sec, peak_vram_gb, gpu_name, kv_stats = run_streamvggt(
            frame_paths, cfg, pose_out=pose_info
        )
        pts_map, cams = orient_world_frame(pts_map, cams)
        pts_clean, cols_clean, scene_extent = filter_confident_points(
            pts_map, conf_map, rgb_map,
            conf_quantile=float(cfg["conf_quantile"]),
            outlier_percentiles=cfg["outlier_percentiles"],
        )
        print(
            f"[StreamVGGT] Done in {vggt_sec}s | Peak VRAM: {peak_vram_gb} GB | "
            f"KV final={kv_stats['final_kv_frames']} (evictions={kv_stats['kv_evictions']}) | "
            f"Filtered pts: {pts_clean.shape[0]:,} | Extent: {scene_extent:.2f}"
        )

        # 2. YOLO-World 2D detections (runs after StreamVGGT releases GPU VRAM)
        dets_per_frame, yolo_sec = run_yolo_world(frame_paths, cfg)
    else:
        win_indices = make_sliding_windows(len(frame_paths), cfg["window_frames"], cfg["overlap_frames"])
        n_windows = len(win_indices)

        # 1. Run YOLO-World 2D detections FIRST (feeds both loop-closure object-bags and 3D lifting)
        dets_per_frame, yolo_sec = run_yolo_world(frame_paths, cfg)

        # 2. Universal loop-closure candidate detection (CLIP + object-bag descriptors)
        desc_backend = "disabled"
        if cfg.get("loop_closure_enabled", True) and len(win_indices) >= cfg["loop_min_window_gap"] + 1:
            vis_descs, desc_backend = compute_window_visual_descriptors(frame_paths, win_indices)
            obj_bags = compute_window_object_bags(dets_per_frame, win_indices, cfg["classes"])
            loop_candidates = detect_loop_candidates(
                vis_descs,
                object_bags=obj_bags,
                min_window_gap=int(cfg["loop_min_window_gap"]),
                sim_threshold=float(cfg["loop_sim_threshold"]),
                max_candidates=int(cfg["loop_max_candidates"]),
                visual_weight=float(cfg["loop_visual_weight"]),
            )
            print(f"[LoopClosure] Descriptor={desc_backend} | Candidates={len(loop_candidates)} (th={cfg['loop_sim_threshold']})")

        # 3. Sliding-window VGGT-1B + short joint VGGT loop verification + Global Sim(3) Pose-Graph
        win_outputs, loop_edges, loop_records, vggt_sec, peak_vram_gb, gpu_name = run_vggt_with_loop_closure(
            frame_paths, win_indices, loop_candidates, cfg
        )

        seq_edges: List[Dict[str, Any]] = []
        for k in range(1, len(win_outputs)):
            s, R, t, rmse, inlier_ratio = compute_window_pair_sim3(
                win_outputs[k - 1],
                win_outputs[k],
                conf_quantile=float(cfg["conf_quantile"]),
                scale_bounds=cfg["sim3_scale_bounds"],
                cam_align_weight=int(cfg["cam_align_weight"]),
            )
            seq_edges.append({
                "i": k - 1, "j": k, "s": s, "R": R, "t": t,
                "inlier_rmse": rmse, "inlier_ratio": inlier_ratio, "weight": 1.0,
            })
            print(f"[Sim3] Edge w{k-1}->w{k}: scale={s:.3f}, inlier_rmse={rmse:.4f}, inliers={inlier_ratio*100:.0f}%")

        global_T, pg_stats = optimize_sim3_pose_graph(
            len(win_outputs),
            seq_edges=seq_edges,
            loop_edges=loop_edges,
            loop_edge_weight=float(cfg["loop_edge_weight"]),
        )
        print(
            f"[LoopClosure] Candidates={len(loop_candidates)}, Verified={len(loop_edges)}, "
            f"PoseGraph cost: {pg_stats['cost_before']:.5f} -> {pg_stats['cost_after']:.5f}"
        )

        pts_map, conf_map, cams, rgb_map = merge_aligned_windows(win_outputs, global_T, pose_out=pose_info)
        pts_map, cams = orient_world_frame(pts_map, cams)
        pts_clean, cols_clean, scene_extent = filter_confident_points(
            pts_map, conf_map, rgb_map,
            conf_quantile=float(cfg["conf_quantile"]),
            outlier_percentiles=cfg["outlier_percentiles"],
        )
        print(f"[VGGT] Done in {vggt_sec}s | Peak VRAM: {peak_vram_gb} GB | Filtered pts: {pts_clean.shape[0]:,} | Extent: {scene_extent:.2f}")

    # 3. Lift 2D boxes to 3D -> cKDTree + AABB overlap fusion
    raw_obs = lift_boxes_to_3d(
        dets_per_frame, pts_map, conf_map, orig_hw,
        conf_quantile=float(cfg["conf_quantile"]),
        box_inner_ratio=float(cfg["box_inner_ratio"]),
        min_box_points=int(cfg["min_box_points"]),
    )
    objects, merge_radius = fuse_scene_graph(
        raw_obs, scene_extent=scene_extent,
        merge_radius_ratio=float(cfg["merge_radius_ratio"]),
        min_obs=int(cfg["min_obs"]),
        n_frames=len(frame_paths),
        single_obs_keep_conf=float(cfg["single_obs_keep_conf"]),
        box_overlap_expand_ratio=float(cfg["box_overlap_expand_ratio"]),
    )
    print(f"[3D Scene Graph] YOLO-World {yolo_sec}s | raw obs={len(raw_obs)} -> fused objects={len(objects)} (r={merge_radius})")

    # 3B. Visual Re-ID embeddings (runs after StreamVGGT & YOLO-World freed GPU VRAM)
    reid_model_used = "disabled"
    reid_sec = 0.0
    if cfg.get("reid_enabled", True) and objects:
        reid_model_used, reid_sec = extract_object_visual_embeddings(objects, frame_paths, orig_hw, cfg)
        n_emb = sum(1 for o in objects if o.get("visual_emb") is not None)
        print(f"[Re-ID] Model={reid_model_used} | embedded={n_emb}/{len(objects)} objects in {reid_sec}s")

    camera_poses_c2w = orient_camera_poses(cams, pose_info.get("cam_rots_c2w"))
    fov_deg = float(pose_info.get("fov_deg", cfg.get("default_fov_deg", 68.0)))

    # 4. Live HVWE clean_v2 bridge
    hvwe_root = ensure_hvwe_unpacked(cfg["hvwe_zip_path"], cfg["hvwe_local_dir"])
    hvwe_summary = run_hvwe_bridge(
        objects, cams, timestamps,
        sample_dt_sec=float(cfg["sample_dt_sec"]),
        hvwe_steps=int(cfg["hvwe_steps"]),
        hvwe_root=hvwe_root,
    )
    print(f"[HVWE] Loaded {hvwe_summary['entities_loaded']} entities | step={hvwe_summary['step_median_ms']} ms | predict_horizon={hvwe_summary['predict_horizon_median_ms']} ms")

    # 5. Save outputs
    out_dir = cfg["out_dir"] if (args.out_dir or os.path.isdir(cfg["drive_root"])) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene_out")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "scene_graph.json")
    png_path = os.path.join(out_dir, "scene_topview.png")

    traj_len = float(np.sum(np.linalg.norm(np.diff(cams, axis=0), axis=1))) if len(cams) >= 2 else 0.0
    y_range = float(np.max(cams[:, 1]) - np.min(cams[:, 1])) if len(cams) > 0 else 0.0
    stats = {
        "backend": backend,
        "video_path": video_path,
        "video_duration_s": duration_s,
        "n_frames": len(frame_paths),
        "n_windows": n_windows,
        "max_kv_frames": int(cfg["max_kv_frames"]),
        "anchor_frames": int(cfg["anchor_frames"]),
        "kv_cache": kv_stats,
        "descriptor_backend": desc_backend,
        "loops_candidates": len(loop_candidates),
        "loops_verified": len(loop_edges),
        "gpu": gpu_name,
        "vggt_sec": vggt_sec,
        "yolo_sec": yolo_sec,
        "peak_vram_gb": peak_vram_gb,
        "points_filtered": int(pts_clean.shape[0]),
        "scene_extent": round(scene_extent, 3),
        "trajectory_length": round(traj_len, 4),
        "camera_y_range": round(y_range, 4),
        "raw_observations": len(raw_obs),
        "fused_objects": len(objects),
        "merge_radius": merge_radius,
        "reid_model": reid_model_used,
        "reid_sec": reid_sec,
    }

    payload = {
        "config": cfg,
        "stats": stats,
        "pose_graph": pg_stats,
        "loop_closures": loop_records,
        "timestamps_s": timestamps,
        "camera_centers_xyz": np.round(cams, 4).tolist(),
        "camera_poses_c2w": np.round(camera_poses_c2w, 5).tolist(),
        "camera_intrinsics": {
            "fov_deg": round(fov_deg, 2),
            "image_size": [int(orig_hw[1]), int(orig_hw[0])],
        },
        "objects": objects,
        "fps": round(1.0 / float(cfg["sample_dt_sec"]), 4),
        "frame_timestamps_sec": [round(float(t), 4) for t in timestamps],
        "observations": [
            {
                "frame_idx": int(o["frame_idx"]),
                "label": o["label"],
                "conf": round(float(o["conf"]), 4),
                "center": np.round(np.asarray(o["xyz"], dtype=np.float64), 4).tolist(),
                "size": np.round(np.asarray(o["size"], dtype=np.float64), 4).tolist(),
            }
            for o in raw_obs
        ],
        "hvwe_bridge": hvwe_summary,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    plot_scene_topview(
        pts_clean, cols_clean, cams, timestamps, objects, stats, hvwe_summary, png_path,
        loop_closures=loop_records,
    )
    print(f"[Saved] {json_path}")
    print(f"[Saved] {png_path}")

    try:
        from IPython.display import Image as IPyImage, display
        display(IPyImage(filename=png_path))
    except Exception:
        pass


if __name__ == "__main__":
    main()
