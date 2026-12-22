#!/usr/bin/env python3
"""run_two_visit_reloc.py — Universal Two-Visit 3D Relocalization & Change Detection for HVWE.

Zero hardcoded class names, rooms, or objects:
  1. Builds (or reuses with --reuse) independent 3D scene graphs for visit1 and visit2
     by invoking run_3d_scene_graph.py from the same directory.
  2. Estimates Sim(3) = (s, R, t) aligning visit2 -> visit1 via geometric RANSAC
     (scale-invariant triangle edge-ratio filtering + Umeyama Sim(3) + LO-RANSAC refinement).
     Static room structure forms the consensus inlier set; moved objects remain outliers.
  3. Applies Sim(3) to all visit2 3D objects, per-frame observations, and camera poses,
     then evaluates aligned visit2 against visit1 through HVWE (RightHemisphere +
     FamiliarSceneMonitor with cross-class 3D deduplication), producing compact JSON
     deltas for LLM (DISPLACED_OBJECT, NEW_OBJECT, MISSING_OBJECT), token compression
     metrics, and a top-down diagnostic plot (two_visit_comparison.png).

Usage in Colab:
  %run /content/drive/MyDrive/hvwe_vsibench/clean_v2/run_two_visit_reloc.py \
      --video1 "/content/drive/MyDrive/видео для обучения /IMG_0241.MOV" \
      --video2 "/content/drive/MyDrive/видео для обучения /IMG_0242.MOV" \
      --out-dir /content/reloc_0241_0242 --fps 2.0 --reuse
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(THIS_DIR, "src"), "/content/hvwe_clean_v2/src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from hvwe.anomaly_gate import (
    FamiliarSceneMonitor,
    build_llm_delta,
    deduplicate_objects_3d,
    estimate_tokens,
    is_same_3d_object,
    visual_cosine_sim,
)

# All tunable relocalization, visual Re-ID, and frustum-check thresholds in one place
RELOC_CONFIG: Dict[str, Any] = {
    "inlier_ratio": 0.12,
    "displacement_ratio": 0.16,
    "reid_sim_thresh": 0.62,
    "reid_size_max_ratio": 2.5,
    "occlusion_low_sim": 0.45,
    "occlusion_alt_sim": 0.65,
    "occlusion_margin": 0.15,
    "frustum_fov_deg": 68.0,
    "frustum_min_depth": 0.05,
    "frustum_max_depth_ratio": 2.5,
    "frustum_min_frames": 2,
}
from hvwe.sdk import RightHemisphere, SensoryPulse


# ---------------------------------------------------------------------------
# 1. Pure 3D Geometry: Umeyama Sim(3) & Class-Agnostic Geometric RANSAC
# ---------------------------------------------------------------------------

def umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Closed-form Umeyama (1991) Sim(3): dst ~= s * (src @ R.T) + t, det(R) = +1."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        return None

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    var_s = float(np.mean(np.sum(X * X, axis=1)))
    if var_s < 1e-10:
        return None

    cov = (Y.T @ X) / float(src.shape[0])
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / var_s)
    if not np.isfinite(scale) or scale <= 1e-6:
        return None
    t = mu_d - scale * (R @ mu_s)
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(R)):
        return None
    return scale, R, t


def apply_sim3_points(pts: np.ndarray, scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return (scale * (arr @ R.T)) + t[None, :]


def apply_sim3_size(size: Sequence[float], scale: float, R: np.ndarray) -> List[float]:
    """Transform axis-aligned box extents under Sim(3): |R| @ (s * size)."""
    s_vec = np.maximum(np.asarray(size, dtype=np.float64), 1e-6) * float(scale)
    rot_size = np.abs(R) @ s_vec
    return [float(v) for v in rot_size]


def _label_set(obj: Dict[str, Any]) -> Set[str]:
    out = {str(obj.get("label", "")).strip().lower()}
    for al in obj.get("alt_labels") or ():
        s = str(al).strip().lower()
        if s:
            out.add(s)
    out.discard("")
    return out


def _labels_compatible(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return bool(_label_set(a) & _label_set(b))


def _triangle_signature(pts: np.ndarray, i: int, j: int, k: int) -> Optional[Tuple[float, Tuple[float, float, float]]]:
    p0, p1, p2 = pts[i], pts[j], pts[k]
    d01 = float(np.linalg.norm(p0 - p1))
    d12 = float(np.linalg.norm(p1 - p2))
    d20 = float(np.linalg.norm(p2 - p0))
    perim = d01 + d12 + d20
    if perim < 1e-6:
        return None
    if min(d01, d12, d20) / perim < 0.04:
        return None
    area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
    if area / (perim * perim) < 0.003:
        return None
    return perim, (d01 / perim, d12 / perim, d20 / perim)


def _match_inliers_1to1(
    pts1: np.ndarray,
    pts2_aligned: np.ndarray,
    objs1: Sequence[Dict[str, Any]],
    objs2: Sequence[Dict[str, Any]],
    inlier_thresh: float,
) -> Tuple[List[Tuple[int, int, float]], int, float]:
    """Greedy 1-to-1 nearest-neighbor geometric inliers within inlier_thresh."""
    if pts1.shape[0] == 0 or pts2_aligned.shape[0] == 0:
        return [], 0, float("inf")
    diff = pts1[:, None, :] - pts2_aligned[None, :, :]
    dmat = np.linalg.norm(diff, axis=2)

    cand: List[Tuple[float, int, int]] = []
    n1, n2 = dmat.shape
    for i in range(n1):
        for j in range(n2):
            d = float(dmat[i, j])
            if d <= inlier_thresh:
                cand.append((d, i, j))
    cand.sort(key=lambda x: x[0])

    used1: Set[int] = set()
    used2: Set[int] = set()
    inliers: List[Tuple[int, int, float]] = []
    label_hits = 0
    for d, i, j in cand:
        if i in used1 or j in used2:
            continue
        used1.add(i)
        used2.add(j)
        inliers.append((i, j, d))
        if _labels_compatible(objs1[i], objs2[j]):
            label_hits += 1

    rmse = float(math.sqrt(sum(d * d for _, _, d in inliers) / len(inliers))) if inliers else float("inf")
    return inliers, label_hits, rmse


def estimate_sim3_ransac(
    objs1: Sequence[Dict[str, Any]],
    objs2: Sequence[Dict[str, Any]],
    scene_extent1: float,
    inlier_ratio: float = 0.12,
    edge_ratio_tol: float = 0.14,
    scale_bounds: Tuple[float, float] = (0.2, 5.0),
    max_hypotheses: int = 4000,
) -> Dict[str, Any]:
    """Universal class-agnostic RANSAC Sim(3) aligning objs2 -> objs1.

    Uses scale-invariant triangle edge-ratio filtering + size compatibility + Umeyama Sim(3),
    prioritizing label-consistent triples first and also testing pure geometric triples so
    even renamed objects participate seamlessly in alignment.
    """
    n1, n2 = len(objs1), len(objs2)
    pts1 = np.asarray([o["xyz"] for o in objs1], dtype=np.float64) if n1 else np.zeros((0, 3), dtype=np.float64)
    pts2 = np.asarray([o["xyz"] for o in objs2], dtype=np.float64) if n2 else np.zeros((0, 3), dtype=np.float64)
    sz1 = np.asarray([np.linalg.norm(o.get("size", [0.1, 0.1, 0.1])) for o in objs1], dtype=np.float64) if n1 else np.zeros((0,), dtype=np.float64)
    sz2 = np.asarray([np.linalg.norm(o.get("size", [0.1, 0.1, 0.1])) for o in objs2], dtype=np.float64) if n2 else np.zeros((0,), dtype=np.float64)
    inlier_thresh = max(1e-3, float(inlier_ratio) * float(scene_extent1))

    # Degenerate fallback for < 3 objects
    if n1 < 3 or n2 < 3:
        R_id = np.eye(3, dtype=np.float64)
        t_fallback = (pts1.mean(axis=0) - pts2.mean(axis=0)) if (n1 > 0 and n2 > 0) else np.zeros(3, dtype=np.float64)
        p2_al = apply_sim3_points(pts2, 1.0, R_id, t_fallback) if n2 else pts2
        inliers, lbl_hits, rmse = _match_inliers_1to1(pts1, p2_al, objs1, objs2, inlier_thresh)
        return {
            "scale": 1.0,
            "R": R_id,
            "t": t_fallback,
            "inliers": inliers,
            "label_inliers": lbl_hits,
            "inlier_rmse": rmse if math.isfinite(rmse) else None,
            "inlier_thresh": inlier_thresh,
            "hypotheses_tested": 0,
            "method": "fallback_translation",
        }

    # Cap working set to top-20 strongest objects if scene is huge, while scoring on ALL objects
    idx1_pool = list(range(min(n1, 20)))
    idx2_pool = list(range(min(n2, 20)))

    # Precompute valid non-degenerate triangles in visit1 and visit2
    tris1: List[Tuple[Tuple[int, int, int], float, Tuple[float, float, float]]] = []
    for tri in itertools.combinations(idx1_pool, 3):
        sig = _triangle_signature(pts1, *tri)
        if sig is not None:
            tris1.append((tri, sig[0], sig[1]))

    tris2: List[Tuple[Tuple[int, int, int], float, Tuple[float, float, float]]] = []
    for tri in itertools.combinations(idx2_pool, 3):
        sig = _triangle_signature(pts2, *tri)
        if sig is not None:
            tris2.append((tri, sig[0], sig[1]))

    # Candidate hypothesis triples (priority: label-consistent first, then pure geometric)
    s_min, s_max = scale_bounds
    size_log_tol = math.log(3.5)

    best_score: Tuple[int, int, float] = (-1, -1, -1e9)
    best_model: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
    best_inliers: List[Tuple[int, int, float]] = []
    best_lbl_hits = 0
    best_rmse = float("inf")
    tested = 0

    def _eval_hypothesis(i_tri: Tuple[int, int, int], j_perm: Tuple[int, int, int]) -> None:
        nonlocal best_score, best_model, best_inliers, best_lbl_hits, best_rmse, tested
        tested += 1
        src_p = pts2[list(j_perm)]
        dst_p = pts1[list(i_tri)]
        sol = umeyama_sim3(src_p, dst_p)
        if sol is None:
            return
        sc, R, t = sol
        if not (s_min <= sc <= s_max):
            return
        p2_al = apply_sim3_points(pts2, sc, R, t)
        inl, lhits, rmse = _match_inliers_1to1(pts1, p2_al, objs1, objs2, inlier_thresh)
        score = (len(inl), lhits, -rmse if math.isfinite(rmse) else -1e9)
        if score > best_score:
            best_score = score
            best_model = (sc, R, t)
            best_inliers = inl
            best_lbl_hits = lhits
            best_rmse = rmse

    # Pass A: Label-consistent & partially label-consistent triangle pairs
    # Pass B: Pure geometric triangle pairs (handles complete detector renaming)
    for require_label_matches in (3, 2, 0):
        if tested >= max_hypotheses:
            break
        # Early exit if we already achieved a strong consensus covering >= 80% of min(n1, n2)
        if require_label_matches == 0 and len(best_inliers) >= max(3, int(0.8 * min(n1, n2))):
            break

        for t1, p1, r1 in tris1:
            if tested >= max_hypotheses:
                break
            for t2, p2, r2 in tris2:
                if tested >= max_hypotheses:
                    break
                s_est = p1 / p2
                if not (s_min <= s_est <= s_max):
                    continue
                # Quick sorted edge-ratio filter before testing 6 vertex permutations
                if max(abs(a - b) for a, b in zip(sorted(r1), sorted(r2))) > edge_ratio_tol:
                    continue

                for perm in itertools.permutations(t2):
                    # Check label match count for this pass
                    if require_label_matches > 0:
                        lm = sum(
                            1 for a, b in zip(t1, perm) if _labels_compatible(objs1[a], objs2[b])
                        )
                        if lm < require_label_matches:
                            continue

                    # Check ordered edge ratios for this specific vertex permutation
                    e0 = float(np.linalg.norm(pts2[perm[0]] - pts2[perm[1]])) / p2
                    e1 = float(np.linalg.norm(pts2[perm[1]] - pts2[perm[2]])) / p2
                    e2 = float(np.linalg.norm(pts2[perm[2]] - pts2[perm[0]])) / p2
                    if max(abs(r1[0] - e0), abs(r1[1] - e1), abs(r1[2] - e2)) > edge_ratio_tol:
                        continue

                    # Scale-invariant 3D object size consistency check
                    size_ok = True
                    for a, b in zip(t1, perm):
                        if sz1[a] > 1e-4 and sz2[b] > 1e-4:
                            if abs(math.log((s_est * sz2[b]) / sz1[a])) > size_log_tol:
                                size_ok = False
                                break
                    if not size_ok:
                        continue

                    _eval_hypothesis(t1, perm)
                    if tested >= max_hypotheses:
                        break

    if best_model is None:
        R_id = np.eye(3, dtype=np.float64)
        t_fb = pts1.mean(axis=0) - pts2.mean(axis=0)
        p2_al = apply_sim3_points(pts2, 1.0, R_id, t_fb)
        inl, lhits, rmse = _match_inliers_1to1(pts1, p2_al, objs1, objs2, inlier_thresh)
        return {
            "scale": 1.0,
            "R": R_id,
            "t": t_fb,
            "inliers": inl,
            "label_inliers": lhits,
            "inlier_rmse": rmse if math.isfinite(rmse) else None,
            "inlier_thresh": inlier_thresh,
            "hypotheses_tested": tested,
            "method": "fallback_centroid",
        }

    # LO-RANSAC least-squares refinement on all consensus inliers (2 iterations)
    sc, R, t = best_model
    for _ in range(2):
        if len(best_inliers) < 3:
            break
        src_inl = np.asarray([pts2[j] for _, j, _ in best_inliers], dtype=np.float64)
        dst_inl = np.asarray([pts1[i] for i, _, _ in best_inliers], dtype=np.float64)
        ref = umeyama_sim3(src_inl, dst_inl)
        if ref is None:
            break
        r_sc, r_R, r_t = ref
        if not (s_min <= r_sc <= s_max):
            break
        p2_al = apply_sim3_points(pts2, r_sc, r_R, r_t)
        inl, lhits, rmse = _match_inliers_1to1(pts1, p2_al, objs1, objs2, inlier_thresh)
        if len(inl) >= len(best_inliers) and rmse <= best_rmse + 1e-6:
            sc, R, t = r_sc, r_R, r_t
            best_inliers, best_lbl_hits, best_rmse = inl, lhits, rmse

    return {
        "scale": float(sc),
        "R": R,
        "t": t,
        "inliers": best_inliers,
        "label_inliers": int(best_lbl_hits),
        "inlier_rmse": float(best_rmse) if math.isfinite(best_rmse) else None,
        "inlier_thresh": float(inlier_thresh),
        "hypotheses_tested": int(tested),
        "method": "ransac_umeyama_sim3",
    }


def _obj_visual_sim(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    return visual_cosine_sim(
        a.get("visual_emb"),
        b.get("visual_emb"),
        a.get("emb_model"),
        b.get("emb_model"),
    )


def _size_ratio_compatible(
    size_a: Optional[Sequence[float]],
    size_b: Optional[Sequence[float]],
    max_ratio: float = 2.5,
) -> bool:
    if size_a is None or size_b is None:
        return True
    da = float(np.linalg.norm(np.asarray(size_a, dtype=np.float64)))
    db = float(np.linalg.norm(np.asarray(size_b, dtype=np.float64)))
    if da <= 1e-4 or db <= 1e-4:
        return True
    ratio = max(da / db, db / da)
    return ratio <= float(max_ratio)


def check_point_in_camera_frustums(
    point_xyz: Sequence[float],
    camera_poses_c2w: Sequence[Sequence[Sequence[float]]],
    fov_deg: float = 68.0,
    min_depth: float = 0.05,
    max_depth: float = 10.0,
    image_size: Optional[Sequence[int]] = None,
) -> int:
    """Count how many aligned visit2 camera poses see point_xyz inside their viewing frustum.

    Expects right-handed +Y-up 4x4 c2w matrices where columns 0, 1, 2 are right, up, forward
    and column 3 is camera center in world coordinates.
    """
    if not camera_poses_c2w:
        return 0
    pt = np.asarray(point_xyz, dtype=np.float64)
    tan_h = math.tan(math.radians(0.5 * float(fov_deg)))
    if image_size is not None and len(image_size) == 2 and float(image_size[0]) > 0 and float(image_size[1]) > 0:
        aspect_hw = float(image_size[1]) / float(image_size[0])
        tan_v = tan_h * aspect_hw
    else:
        tan_v = tan_h

    views = 0
    for M_raw in camera_poses_c2w:
        M = np.asarray(M_raw, dtype=np.float64)
        if M.shape != (4, 4):
            continue
        cam_pos = M[:3, 3]
        right = M[:3, 0]
        up = M[:3, 1]
        fwd = M[:3, 2]
        nf = float(np.linalg.norm(fwd))
        nr = float(np.linalg.norm(right))
        nu = float(np.linalg.norm(up))
        if nf <= 1e-8 or nr <= 1e-8 or nu <= 1e-8:
            continue
        fwd = fwd / nf
        right = right / nr
        up = up / nu

        v = pt - cam_pos
        z = float(np.dot(v, fwd))
        if z < float(min_depth) or z > float(max_depth):
            continue
        x = abs(float(np.dot(v, right)))
        y = abs(float(np.dot(v, up)))
        if x <= z * tan_h and y <= z * tan_v:
            views += 1
    return views


def transform_scene_graph_sim3(
    sg: Dict[str, Any],
    scale: float,
    R: np.ndarray,
    t: np.ndarray,
) -> Dict[str, Any]:
    """Return a deep-transformed copy of visit2 scene_graph in visit1's coordinate system."""
    out = dict(sg)
    objs_out: List[Dict[str, Any]] = []
    for o in sg.get("objects") or []:
        co = dict(o)
        xyz = apply_sim3_points(np.asarray([o["xyz"]], dtype=np.float64), scale, R, t)[0]
        co["xyz"] = [round(float(v), 5) for v in xyz]
        if "size" in o and o["size"] is not None:
            co["size"] = [round(float(v), 5) for v in apply_sim3_size(o["size"], scale, R)]
        objs_out.append(co)
    out["objects"] = objs_out

    cams = sg.get("camera_centers_xyz") or []
    if cams:
        cams_al = apply_sim3_points(np.asarray(cams, dtype=np.float64), scale, R, t)
        out["camera_centers_xyz"] = np.round(cams_al, 5).tolist()

    poses = sg.get("camera_poses_c2w") or []
    if poses:
        poses_al: List[List[List[float]]] = []
        for M_raw in poses:
            M = np.asarray(M_raw, dtype=np.float64)
            if M.shape != (4, 4):
                continue
            M_al = np.eye(4, dtype=np.float64)
            M_al[:3, :3] = R @ M[:3, :3]
            M_al[:3, 3] = float(scale) * (R @ M[:3, 3]) + t
            poses_al.append(np.round(M_al, 5).tolist())
        out["camera_poses_c2w"] = poses_al

    obs_in = sg.get("observations") or []
    if obs_in:
        centers = np.asarray([o["center"] for o in obs_in], dtype=np.float64)
        centers_al = apply_sim3_points(centers, scale, R, t)
        obs_out: List[Dict[str, Any]] = []
        for idx, o in enumerate(obs_in):
            co = dict(o)
            co["center"] = [round(float(v), 5) for v in centers_al[idx]]
            if "size" in o and o["size"] is not None:
                co["size"] = [round(float(v), 5) for v in apply_sim3_size(o["size"], scale, R)]
            obs_out.append(co)
        out["observations"] = obs_out

    return out


# ---------------------------------------------------------------------------
# 2. HVWE Two-Visit Comparison (Map-level + Per-frame Replay)
# ---------------------------------------------------------------------------

def compare_two_visits_hvwe(
    sg1: Dict[str, Any],
    sg2: Dict[str, Any],
    out_png_path: Optional[str] = None,
    inlier_ratio: float = RELOC_CONFIG["inlier_ratio"],
    displacement_ratio: float = RELOC_CONFIG["displacement_ratio"],
    reid_sim_thresh: float = RELOC_CONFIG["reid_sim_thresh"],
    reid_size_max_ratio: float = RELOC_CONFIG["reid_size_max_ratio"],
    occlusion_low_sim: float = RELOC_CONFIG["occlusion_low_sim"],
    occlusion_alt_sim: float = RELOC_CONFIG["occlusion_alt_sim"],
    occlusion_margin: float = RELOC_CONFIG["occlusion_margin"],
    frustum_fov_deg: float = RELOC_CONFIG["frustum_fov_deg"],
    frustum_min_frames: int = RELOC_CONFIG["frustum_min_frames"],
) -> Dict[str, Any]:
    """Full two-visit relocalization + HVWE change detection pipeline (no video needed)."""
    stats1 = sg1.get("stats") or {}
    stats2 = sg2.get("stats") or {}
    extent1 = float(stats1.get("scene_extent") or 0.0)
    if extent1 <= 1e-6:
        pts_tmp = np.asarray([o["xyz"] for o in (sg1.get("objects") or [])], dtype=np.float64)
        extent1 = float(np.linalg.norm(pts_tmp.max(axis=0) - pts_tmp.min(axis=0))) if len(pts_tmp) >= 2 else 1.5
    extent2 = float(stats2.get("scene_extent") or 0.0)
    if extent2 <= 1e-6:
        pts_tmp2 = np.asarray([o["xyz"] for o in (sg2.get("objects") or [])], dtype=np.float64)
        extent2 = float(np.linalg.norm(pts_tmp2.max(axis=0) - pts_tmp2.min(axis=0))) if len(pts_tmp2) >= 2 else 1.5

    dedup_r1 = 0.0625 * extent1  # matches FamiliarSceneMonitor.from_scene_extent default (0.25 * extent / 4)
    dedup_r2 = 0.0625 * extent2

    objs1_raw = sg1.get("objects") or []
    objs2_raw = sg2.get("objects") or []
    objs1 = deduplicate_objects_3d(objs1_raw, dist_thresh=dedup_r1, iou_thresh=0.25)
    objs2 = deduplicate_objects_3d(objs2_raw, dist_thresh=dedup_r2, iou_thresh=0.25)

    # Step 2: RANSAC Sim(3) alignment of visit2 -> visit1
    align = estimate_sim3_ransac(
        objs1=objs1,
        objs2=objs2,
        scene_extent1=extent1,
        inlier_ratio=inlier_ratio,
    )
    sc, R, t = align["scale"], align["R"], align["t"]
    sg2_aligned = transform_scene_graph_sim3(sg2, sc, R, t)
    objs2_al = deduplicate_objects_3d(sg2_aligned.get("objects") or [], dist_thresh=dedup_r1, iou_thresh=0.25)

    # Step 3A: Map-level HVWE comparison via RightHemisphere + FamiliarSceneMonitor
    monitor = FamiliarSceneMonitor.from_scene_extent(
        scene_extent=extent1,
        reference_extent_m=4.0,
        displacement_ratio=displacement_ratio,
        confirm_k=2,
        window_m=3,
        cooldown_ticks=12,
    )
    monitor.load_baseline(objs1)
    brain = RightHemisphere(dt=0.5)
    cams2_al = sg2_aligned.get("camera_centers_xyz") or [[0.0, 0.0, 0.0]]
    ego_xyz = np.asarray(cams2_al[0], dtype=np.float32)
    if brain.self_id in brain.core.instances:
        brain.core.instances[brain.self_id].coords = ego_xyz.copy()

    # Associate aligned visit2 objects against visit1 baseline:
    #   Pass 1:  Cross-class 3D place match with visual occlusion-swap protection
    #   Pass 2A: Class-agnostic visual Re-ID displaced match (handles label changes & occlusion swaps)
    #   Pass 2B: Same-label (or alt_label) displaced fallback when visual_emb is absent
    #   Pass 3:  Remaining unmatched visit2 objects -> new_ref >= 1001
    assigned_ref: Dict[int, int] = {}
    used_base: Set[int] = set()
    static_matches: List[Dict[str, Any]] = []
    occlusion_swaps: List[Dict[str, Any]] = []
    reid_matches: Dict[int, Dict[str, Any]] = {}
    max_disp_search = 0.85 * extent1

    # Pass 1: same 3D place (class-agnostic, guarded by visual Re-ID against occlusion swap)
    p1_cands: List[Tuple[float, int, int]] = []
    for j, o2 in enumerate(objs2_al):
        p2 = np.asarray(o2["xyz"], dtype=np.float32)
        s2 = np.asarray(o2["size"], dtype=np.float32) if o2.get("size") is not None else None
        for bid, b_anc in monitor.baseline.items():
            if is_same_3d_object(p2, s2, b_anc["xyz"], b_anc["size"], dist_thresh=monitor.dedup_dist_m, iou_thresh=monitor.dedup_iou_thresh):
                d = float(np.linalg.norm(p2 - b_anc["xyz"]))
                p1_cands.append((d, j, bid))
    p1_cands.sort(key=lambda x: x[0])

    # Pre-index which visit2 indices have a strong static match to some other baseline object
    strong_static_j: Dict[int, Set[int]] = {}
    for _, jj, bbid in p1_cands:
        s_v = _obj_visual_sim(monitor.baseline[bbid], objs2_al[jj])
        if s_v is None or s_v >= occlusion_low_sim:
            strong_static_j.setdefault(jj, set()).add(bbid)

    for d, j, bid in p1_cands:
        if j in assigned_ref or bid in used_base:
            continue
        o2 = objs2_al[j]
        b_anc = monitor.baseline[bid]
        sim_static = _obj_visual_sim(b_anc, o2)

        # Occlusion-swap check: if the object at the old spot looks clearly different,
        # and another visit2 object nearby looks strongly like visit1[bid], break static match
        # so the moved object becomes DISPLACED_OBJECT and the uncovered object becomes NEW_OBJECT.
        if sim_static is not None and sim_static < occlusion_low_sim:
            best_alt: Optional[Tuple[float, int]] = None
            for j_alt, o2_alt in enumerate(objs2_al):
                if j_alt == j or j_alt in assigned_ref:
                    continue
                if any(other_bid != bid for other_bid in strong_static_j.get(j_alt, ())):
                    continue
                p2_alt = np.asarray(o2_alt["xyz"], dtype=np.float32)
                if float(np.linalg.norm(p2_alt - b_anc["xyz"])) > max_disp_search:
                    continue
                if not _size_ratio_compatible(b_anc.get("size"), o2_alt.get("size"), max_ratio=reid_size_max_ratio):
                    continue
                sim_alt = _obj_visual_sim(b_anc, o2_alt)
                if (
                    sim_alt is not None
                    and sim_alt >= occlusion_alt_sim
                    and (sim_alt - sim_static) >= occlusion_margin
                ):
                    if best_alt is None or sim_alt > best_alt[0]:
                        best_alt = (sim_alt, j_alt)
            if best_alt is not None:
                occlusion_swaps.append({
                    "visit1_id": bid,
                    "visit1_label": b_anc["label"],
                    "uncovered_visit2_label": o2["label"],
                    "static_visual_sim": round(float(sim_static), 4),
                    "moved_visit2_label": objs2_al[best_alt[1]]["label"],
                    "moved_visual_sim": round(float(best_alt[0]), 4),
                })
                continue

        assigned_ref[j] = bid
        used_base.add(bid)
        renamed = str(o2["label"]) != str(b_anc["label"])
        rec: Dict[str, Any] = {
            "visit1_id": bid,
            "visit1_label": b_anc["label"],
            "visit2_label": o2["label"],
            "dist": round(d, 5),
            "cross_class_merged": renamed,
        }
        if sim_static is not None:
            rec["visual_sim"] = round(float(sim_static), 4)
        static_matches.append(rec)
        if renamed:
            alts = b_anc.setdefault("alt_labels", [])
            if o2["label"] not in alts:
                alts.append(str(o2["label"]))

    # Pass 2A: Class-agnostic visual Re-ID displaced object match
    reid_cands: List[Tuple[float, float, int, int]] = []
    for j, o2 in enumerate(objs2_al):
        if j in assigned_ref:
            continue
        p2 = np.asarray(o2["xyz"], dtype=np.float32)
        for bid, b_anc in monitor.baseline.items():
            if bid in used_base:
                continue
            d = float(np.linalg.norm(p2 - b_anc["xyz"]))
            if d > max_disp_search:
                continue
            if not _size_ratio_compatible(b_anc.get("size"), o2.get("size"), max_ratio=reid_size_max_ratio):
                continue
            sim = _obj_visual_sim(b_anc, o2)
            if sim is not None and sim >= reid_sim_thresh:
                reid_cands.append((sim, -d, j, bid))
    reid_cands.sort(reverse=True)
    for sim, neg_d, j, bid in reid_cands:
        if j in assigned_ref or bid in used_base:
            continue
        assigned_ref[j] = bid
        used_base.add(bid)
        o2 = objs2_al[j]
        b_anc = monitor.baseline[bid]
        alt_lbl = str(o2["label"]) if str(o2["label"]) != str(b_anc["label"]) else None
        reid_matches[bid] = {
            "visit1_id": bid,
            "visit1_label": str(b_anc["label"]),
            "visit2_label": str(o2["label"]),
            "reid_sim": round(float(sim), 4),
            "dist": round(float(-neg_d), 5),
            "alt_label": alt_lbl,
        }
        if alt_lbl:
            alts = b_anc.setdefault("alt_labels", [])
            if alt_lbl not in alts:
                alts.append(alt_lbl)

    # Pass 2B: displaced same-label (or alt_label) objects (fallback when visual_emb absent)
    p2_cands: List[Tuple[float, int, int]] = []
    for j, o2 in enumerate(objs2_al):
        if j in assigned_ref:
            continue
        p2 = np.asarray(o2["xyz"], dtype=np.float32)
        for bid, b_anc in monitor.baseline.items():
            if bid in used_base:
                continue
            if not _labels_compatible(b_anc, o2):
                continue
            sim = _obj_visual_sim(b_anc, o2)
            if sim is not None and sim < occlusion_low_sim:
                continue
            d = float(np.linalg.norm(p2 - b_anc["xyz"]))
            if d <= max_disp_search:
                p2_cands.append((d, j, bid))
    p2_cands.sort(key=lambda x: x[0])
    for d, j, bid in p2_cands:
        if j in assigned_ref or bid in used_base:
            continue
        assigned_ref[j] = bid
        used_base.add(bid)

    # Pass 3: unmatched visit2 objects -> new track IDs (still checked by FamiliarSceneMonitor 3D dedup)
    next_new_ref = 1001
    for j in range(len(objs2_al)):
        if j not in assigned_ref:
            assigned_ref[j] = next_new_ref
            next_new_ref += 1

    # Feed aligned visit2 objects into RightHemisphere + FamiliarSceneMonitor (confirm_k=2 ticks)
    map_events: List[Dict[str, Any]] = []
    for tick in range(1, 3):
        pulses = []
        for j, o2 in enumerate(objs2_al):
            ref = assigned_ref[j]
            pos = np.asarray(o2["xyz"], dtype=np.float32)
            he = 0.5 * np.asarray(o2["size"], dtype=np.float32) if o2.get("size") is not None else None
            pulses.append(
                SensoryPulse(
                    source_type_id=4,
                    external_ref=ref,
                    coords=pos,
                    velocity=np.zeros(3, dtype=np.float32),
                    half_extents=he,
                    name=str(o2["label"]),
                    confidence=float(o2.get("conf", 0.8)),
                    timestamp=float(tick) * 0.5,
                )
            )
        step_out = brain.step(pulses)
        mon_out = monitor.observe_step(brain, step_out, pulses, tick=tick)
        if mon_out["newly_confirmed"]:
            map_events.extend(mon_out["newly_confirmed"])

    # Attach Re-ID metadata onto confirmed DISPLACED_OBJECT events
    for ev in map_events:
        if ev.get("kind") == "DISPLACED_OBJECT":
            rm = reid_matches.get(int(ev["ref"]))
            if rm is not None:
                ev["reid_sim"] = rm["reid_sim"]
                if rm.get("alt_label"):
                    ev["alt_label"] = rm["alt_label"]

    # Pass 4: Missing baseline objects with camera frustum check
    poses2_al = sg2_aligned.get("camera_poses_c2w") or []
    frustum_check_used = len(poses2_al) > 0
    intr2 = sg2_aligned.get("camera_intrinsics") or {}
    eff_fov_deg = float(intr2.get("fov_deg", frustum_fov_deg))
    eff_img_size = intr2.get("image_size")
    min_depth = float(RELOC_CONFIG["frustum_min_depth"])
    max_depth = max(3.0, float(RELOC_CONFIG["frustum_max_depth_ratio"]) * extent1)
    req_view_frames = min(int(frustum_min_frames), max(1, len(poses2_al)))

    missing_events: List[Dict[str, Any]] = []
    out_of_view_objects: List[Dict[str, Any]] = []
    for bid, b_anc in sorted(monitor.baseline.items()):
        if bid not in used_base:
            base_rec: Dict[str, Any] = {
                "ref": bid,
                "label": b_anc["label"],
                "xyz": b_anc["xyz"].tolist(),
                "dist_m": round(float(np.linalg.norm(b_anc["xyz"] - ego_xyz)), 4),
            }
            if frustum_check_used:
                view_frames = check_point_in_camera_frustums(
                    b_anc["xyz"],
                    poses2_al,
                    fov_deg=eff_fov_deg,
                    min_depth=min_depth,
                    max_depth=max_depth,
                    image_size=eff_img_size,
                )
                base_rec["view_frames"] = int(view_frames)
                if view_frames < req_view_frames:
                    out_of_view_objects.append(base_rec)
                    continue
            miss_ev: Dict[str, Any] = {
                "key": f"MISSING_OBJECT:{bid}",
                "kind": "MISSING_OBJECT",
                **base_rec,
            }
            props = monitor.get_object_properties(bid)
            if props:
                miss_ev["properties"] = props
            missing_events.append(miss_ev)

    all_map_events = map_events + missing_events
    llm_delta_packet = build_llm_delta(
        events=all_map_events,
        tick=2,
        observer_xyz=ego_xyz.tolist(),
        known_scene_objects=len(monitor.baseline),
    )

    # Step 3B: Per-frame observation replay of aligned visit2 against visit1 baseline (if available)
    per_frame_summary: Optional[Dict[str, Any]] = None
    obs2_al = sg2_aligned.get("observations") or []
    if obs2_al:
        per_frame_summary = _replay_aligned_observations(
            baseline_objs=objs1,
            aligned_obs=obs2_al,
            cams_aligned=cams2_al,
            scene_extent=extent1,
            displacement_ratio=displacement_ratio,
        )

    # Token compression metrics
    full_two_visit_tokens = estimate_tokens(sg1) + estimate_tokens(sg2)
    objects_only_tokens = estimate_tokens(objs1_raw) + estimate_tokens(objs2_raw)
    delta_tokens = estimate_tokens(llm_delta_packet)
    compression_vs_full = round(full_two_visit_tokens / max(1, delta_tokens), 2)
    compression_vs_objects = round(objects_only_tokens / max(1, delta_tokens), 2)

    inlier_records = [
        {
            "visit1_id": int(objs1[i]["id"]),
            "visit1_label": str(objs1[i]["label"]),
            "visit2_id": int(objs2[j]["id"]),
            "visit2_label": str(objs2[j]["label"]),
            "residual": round(float(d), 5),
        }
        for i, j, d in align["inliers"]
    ]

    report = {
        "alignment": {
            "method": align["method"],
            "scale": round(float(sc), 6),
            "R": np.round(R, 6).tolist(),
            "t": np.round(t, 6).tolist(),
            "inlier_count": len(align["inliers"]),
            "label_inliers": int(align["label_inliers"]),
            "inlier_rmse": round(float(align["inlier_rmse"]), 5) if align["inlier_rmse"] is not None else None,
            "inlier_thresh": round(float(align["inlier_thresh"]), 5),
            "hypotheses_tested": int(align["hypotheses_tested"]),
            "inlier_pairs": inlier_records,
        },
        "scene_summary": {
            "visit1_extent": round(extent1, 4),
            "visit2_extent_raw": round(extent2, 4),
            "visit1_objects_raw": len(objs1_raw),
            "visit1_objects_dedup": len(objs1),
            "visit2_objects_raw": len(objs2_raw),
            "visit2_objects_dedup": len(objs2_al),
            "displacement_thresh": round(float(monitor.displacement_thresh_m), 5),
            "dedup_dist": round(float(monitor.dedup_dist_m), 5),
        },
        "static_matches": static_matches,
        "reid_matches": list(reid_matches.values()),
        "occlusion_swaps": occlusion_swaps,
        "frustum_check_used": frustum_check_used,
        "out_of_view_objects": out_of_view_objects,
        "cross_class_dedup_merges": int(monitor.dedup_merges) + sum(1 for m in static_matches if m["cross_class_merged"]),
        "llm_delta": llm_delta_packet,
        "delta_counts": {
            "DISPLACED_OBJECT": sum(1 for e in all_map_events if e["kind"] == "DISPLACED_OBJECT"),
            "NEW_OBJECT": sum(1 for e in all_map_events if e["kind"] == "NEW_OBJECT"),
            "MISSING_OBJECT": sum(1 for e in all_map_events if e["kind"] == "MISSING_OBJECT"),
            "OUT_OF_VIEW": len(out_of_view_objects),
        },
        "tokens": {
            "full_two_visit_scene_graphs_tokens": full_two_visit_tokens,
            "objects_only_tokens": objects_only_tokens,
            "llm_delta_tokens": delta_tokens,
            "compression_vs_full_sg_x": compression_vs_full,
            "compression_vs_objects_x": compression_vs_objects,
        },
        "per_frame_replay": per_frame_summary,
    }

    if out_png_path:
        plot_two_visit_comparison(
            objs1=objs1,
            objs2_al=objs2_al,
            cams1=sg1.get("camera_centers_xyz") or [],
            cams2_al=cams2_al,
            events=all_map_events,
            report=report,
            out_png_path=out_png_path,
        )

    return report


def _replay_aligned_observations(
    baseline_objs: Sequence[Dict[str, Any]],
    aligned_obs: Sequence[Dict[str, Any]],
    cams_aligned: Sequence[Sequence[float]],
    scene_extent: float,
    displacement_ratio: float,
) -> Dict[str, Any]:
    """Replay aligned visit2 per-frame observations through RightHemisphere + FamiliarSceneMonitor."""
    monitor = FamiliarSceneMonitor.from_scene_extent(
        scene_extent=scene_extent,
        reference_extent_m=4.0,
        displacement_ratio=displacement_ratio,
        confirm_k=2,
        window_m=3,
        cooldown_ticks=12,
    )
    monitor.load_baseline(baseline_objs)
    brain = RightHemisphere(dt=0.5)

    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for o in aligned_obs:
        by_frame.setdefault(int(o["frame_idx"]), []).append(o)
    frames = sorted(by_frame.keys())

    next_new_ref = 1001
    new_tracks: Dict[int, Dict[str, Any]] = {}
    max_anchor_dist = 0.45 * scene_extent
    max_track_dist = 0.25 * scene_extent

    deltas_emitted: List[Dict[str, Any]] = []
    step_ms_list: List[float] = []

    for fi in frames:
        if fi < len(cams_aligned) and brain.self_id in brain.core.instances:
            brain.core.instances[brain.self_id].coords = np.asarray(cams_aligned[fi], dtype=np.float32)

        dets = by_frame[fi]
        det_pos = [np.asarray(d["center"], dtype=np.float32) for d in dets]
        det_sz = [np.asarray(d.get("size", [0.1, 0.1, 0.1]), dtype=np.float32) for d in dets]
        assigned: Dict[int, int] = {}
        used_base: Set[int] = set()

        # Pass 1: same-label (or alt_label) baseline anchors
        cands: List[Tuple[float, int, int]] = []
        for i, d in enumerate(dets):
            lbl = str(d["label"]).strip().lower()
            for bid, anc in monitor.baseline.items():
                if lbl not in _label_set(anc):
                    continue
                dist = float(np.linalg.norm(det_pos[i] - anc["xyz"]))
                if dist <= max_anchor_dist:
                    cands.append((dist, i, bid))
        cands.sort(key=lambda x: x[0])
        for _, i, bid in cands:
            if i not in assigned and bid not in used_base:
                assigned[i] = bid
                used_base.add(bid)

        # Pass 2: active new-object tracks
        used_tr: Set[int] = set()
        tcands: List[Tuple[float, int, int]] = []
        for i, d in enumerate(dets):
            if i in assigned:
                continue
            lbl = str(d["label"])
            for tid, tr in new_tracks.items():
                if tr["label"] != lbl or (fi - tr["last_frame"]) > 4:
                    continue
                dist = float(np.linalg.norm(det_pos[i] - tr["xyz"]))
                if dist <= max_track_dist:
                    tcands.append((dist, i, tid))
        tcands.sort(key=lambda x: x[0])
        for _, i, tid in tcands:
            if i not in assigned and tid not in used_tr:
                assigned[i] = tid
                used_tr.add(tid)
                new_tracks[tid]["xyz"] = det_pos[i].copy()
                new_tracks[tid]["last_frame"] = fi

        # Pass 3: spawn new track IDs (FamiliarSceneMonitor will cross-class 3D-dedup them!)
        for i, d in enumerate(dets):
            if i not in assigned:
                tid = next_new_ref
                next_new_ref += 1
                assigned[i] = tid
                new_tracks[tid] = {"label": str(d["label"]), "xyz": det_pos[i].copy(), "last_frame": fi}

        pulses = [
            SensoryPulse(
                source_type_id=4,
                external_ref=assigned[i],
                coords=det_pos[i],
                velocity=np.zeros(3, dtype=np.float32),
                half_extents=0.5 * det_sz[i],
                name=str(dets[i]["label"]),
                confidence=float(dets[i].get("conf", 0.7)),
                timestamp=float(fi) * 0.5,
            )
            for i in range(len(dets))
        ]
        t0 = time.perf_counter()
        step_out = brain.step(pulses)
        step_ms_list.append((time.perf_counter() - t0) * 1000.0)
        mon_out = monitor.observe_step(brain, step_out, pulses, tick=fi)
        if mon_out["llm_triggered"]:
            deltas_emitted.append({
                "frame_idx": fi,
                "tokens": mon_out["llm_delta_tokens"],
                "delta": mon_out["llm_delta"],
            })

    return {
        "frames_replayed": len(frames),
        "llm_calls": len(deltas_emitted),
        "suppressed_glitches": int(monitor.gate.suppressed_glitches),
        "dedup_merges": int(monitor.dedup_merges),
        "step_median_ms": round(float(np.median(step_ms_list)), 3) if step_ms_list else 0.0,
        "events": deltas_emitted,
    }


# ---------------------------------------------------------------------------
# 3. Visualization: Top-Down XZ Two-Visit Comparison
# ---------------------------------------------------------------------------

def plot_two_visit_comparison(
    objs1: Sequence[Dict[str, Any]],
    objs2_al: Sequence[Dict[str, Any]],
    cams1: Sequence[Sequence[float]],
    cams2_al: Sequence[Sequence[float]],
    events: Sequence[Dict[str, Any]],
    report: Dict[str, Any],
    out_png_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8), dpi=140)
    ax.set_facecolor("#0f1419")
    fig.patch.set_facecolor("#0f1419")

    # Camera trajectories (top-down XZ)
    if cams1:
        c1 = np.asarray(cams1, dtype=np.float64)
        ax.plot(c1[:, 0], c1[:, 2], color="#4aa8ff", lw=1.6, alpha=0.65, label="Visit 1 camera")
    if cams2_al:
        c2 = np.asarray(cams2_al, dtype=np.float64)
        ax.plot(c2[:, 0], c2[:, 2], color="#5ce1a6", lw=1.6, ls="--", alpha=0.65, label="Visit 2 camera (aligned)")

    # Visit 1 objects
    for o in objs1:
        x, _, z = o["xyz"]
        ax.scatter([x], [z], s=95, facecolors="none", edgecolors="#4aa8ff", linewidths=2.0, zorder=4)
        ax.text(x, z + 0.025, f"V1:{o['label']}#{o['id']}", color="#9bd0ff", fontsize=8, ha="center")

    # Aligned Visit 2 objects
    for o in objs2_al:
        x, _, z = o["xyz"]
        ax.scatter([x], [z], s=55, color="#5ce1a6", marker="^", zorder=5)

    # Highlight confirmed events
    for ev in events:
        kind = ev["kind"]
        if kind == "DISPLACED_OBJECT":
            fx, _, fz = ev["from_xyz"]
            tx, _, tz = ev["to_xyz"]
            ax.annotate(
                "",
                xy=(tx, tz),
                xytext=(fx, fz),
                arrowprops=dict(arrowstyle="->", color="#ff5252", lw=2.5, ls="--"),
                zorder=7,
            )
            ax.scatter([tx], [tz], s=120, color="#ff9800", edgecolors="#ffffff", linewidths=1.2, zorder=8)
            mx, mz = 0.5 * (fx + tx), 0.5 * (fz + tz)
            ax.text(
                mx,
                mz - 0.03,
                f"MOVED {ev['label']} ({ev['shift_m']:.2f})",
                color="#ff8a80",
                fontsize=9,
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#2a1215", ec="#ff5252", alpha=0.85),
            )
        elif kind == "NEW_OBJECT":
            nx, _, nz = ev["xyz"]
            ax.scatter([nx], [nz], s=130, color="#e040fb", marker="*", edgecolors="#ffffff", linewidths=0.8, zorder=8)
            ax.text(nx, nz - 0.035, f"NEW:{ev['label']}", color="#f48fb1", fontsize=9, fontweight="bold", ha="center")
        elif kind == "MISSING_OBJECT":
            mx, _, mz = ev["xyz"]
            ax.scatter([mx], [mz], s=110, color="#ffd54f", marker="x", linewidths=2.2, zorder=8)
            ax.text(mx, mz - 0.035, f"MISSING:{ev['label']}", color="#ffe082", fontsize=8.5, ha="center")

    # Draw OUT_OF_VIEW objects (not in visit2 camera frustum -> suppressed from MISSING)
    for oov in report.get("out_of_view_objects") or []:
        ox, _, oz = oov["xyz"]
        ax.scatter(
            [ox], [oz], s=140, facecolors="none", edgecolors="#8b949e",
            linewidths=1.8, linestyle="--", zorder=7,
        )
        ax.text(ox, oz - 0.04, f"OUT_OF_VIEW:{oov['label']}", color="#8b949e", fontsize=8.0, ha="center")

    al = report["alignment"]
    tok = report["tokens"]
    dc = report["delta_counts"]
    rmse_str = f"{al['inlier_rmse']:.4f}" if al["inlier_rmse"] is not None else "n/a"
    ax.set_title(
        f"HVWE Two-Visit Sim(3) Relocalization | scale={al['scale']:.3f}, inliers={al['inlier_count']}, "
        f"RMSE={rmse_str}\n"
        f"Deltas: moved={dc['DISPLACED_OBJECT']}, new={dc['NEW_OBJECT']}, missing={dc['MISSING_OBJECT']}, oov={dc.get('OUT_OF_VIEW', 0)} | "
        f"LLM delta={tok['llm_delta_tokens']} tok ({tok['compression_vs_full_sg_x']}x vs full SG)",
        color="#f0f6fc",
        fontsize=10.5,
        pad=12,
    )
    ax.set_xlabel("X (Visit 1 frame)", color="#c9d1d9")
    ax.set_ylabel("Z (Visit 1 frame)", color="#c9d1d9")
    ax.tick_params(colors="#8b949e")
    ax.grid(True, color="#30363d", alpha=0.5, ls=":")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right", facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#30363d")

    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png_path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. CLI Orchestration
# ---------------------------------------------------------------------------

def _ensure_scene_graph(
    video_path: Optional[str],
    sg_override: Optional[str],
    visit_dir: str,
    fps: float,
    max_frames: Optional[int],
    reuse: bool,
) -> str:
    if sg_override:
        if not os.path.isfile(sg_override):
            raise FileNotFoundError(f"Scene graph not found: {sg_override}")
        return sg_override

    sg_path = os.path.join(visit_dir, "scene_graph.json")
    if reuse and os.path.isfile(sg_path):
        print(f"[Reuse] {sg_path}")
        return sg_path

    if not video_path:
        raise ValueError("Provide --video1/--video2 (or --sg1/--sg2 for prebuilt scene graphs).")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    sg_script = os.path.join(THIS_DIR, "run_3d_scene_graph.py")
    if not os.path.isfile(sg_script):
        raise FileNotFoundError(f"run_3d_scene_graph.py not found next to {__file__}")

    os.makedirs(visit_dir, exist_ok=True)
    cmd = [
        sys.executable,
        sg_script,
        "--video", video_path,
        "--fps", str(fps),
        "--out-dir", visit_dir,
    ]
    if max_frames is not None:
        cmd.extend(["--max-frames", str(max_frames)])
    print(f"[Run] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    if not os.path.isfile(sg_path):
        raise RuntimeError(f"Expected {sg_path} after running run_3d_scene_graph.py")
    return sg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="HVWE Universal Two-Visit Sim(3) Relocalization")
    parser.add_argument("--video1", type=str, default=None, help="Path to visit 1 video (baseline)")
    parser.add_argument("--video2", type=str, default=None, help="Path to visit 2 video (return visit)")
    parser.add_argument("--sg1", type=str, default=None, help="Optional prebuilt visit1 scene_graph.json")
    parser.add_argument("--sg2", type=str, default=None, help="Optional prebuilt visit2 scene_graph.json")
    parser.add_argument("--out-dir", "--out_dir", dest="out_dir", type=str, default="/content/reloc_out", help="Output directory")
    parser.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate for run_3d_scene_graph.py")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames cap per video")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing visit1/visit2 scene_graph.json if present")
    parser.add_argument("--recompute-emb", action="store_true", help="Force rebuild if cached scene_graph lacks visual_emb or camera_poses_c2w")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    def _load_or_rebuild(video: Optional[str], sg_arg: Optional[str], visit_dir: str, tag: str) -> Dict[str, Any]:
        path = _ensure_scene_graph(video, sg_arg, visit_dir, args.fps, args.max_frames, args.reuse)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        has_emb = any(o.get("visual_emb") is not None for o in (data.get("objects") or []))
        has_poses = bool(data.get("camera_poses_c2w"))
        if args.reuse and (not has_emb or not has_poses):
            if args.recompute_emb and video:
                print(f"[Warn] {tag} cache missing visual_emb/camera_poses_c2w -> recomputing (--recompute-emb)")
                path = _ensure_scene_graph(video, None, visit_dir, args.fps, args.max_frames, reuse=False)
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                print(
                    f"[Warn] {tag} cached scene_graph.json lacks visual_emb={has_emb} / camera_poses_c2w={has_poses}; "
                    f"running in graceful fallback mode (re-run without --reuse or pass --recompute-emb to compute them)."
                )
        return data

    sg1 = _load_or_rebuild(args.video1, args.sg1, os.path.join(args.out_dir, "visit1"), "visit1")
    sg2 = _load_or_rebuild(args.video2, args.sg2, os.path.join(args.out_dir, "visit2"), "visit2")

    out_png = os.path.join(args.out_dir, "two_visit_comparison.png")
    out_json = os.path.join(args.out_dir, "reloc_report.json")
    report = compare_two_visits_hvwe(sg1=sg1, sg2=sg2, out_png_path=out_png)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "alignment": {k: v for k, v in report["alignment"].items() if k not in ("R", "t")},
        "delta_counts": report["delta_counts"],
        "frustum_check_used": report["frustum_check_used"],
        "occlusion_swaps": report["occlusion_swaps"],
        "reid_matches": report["reid_matches"],
        "out_of_view_objects": report["out_of_view_objects"],
        "cross_class_dedup_merges": report["cross_class_dedup_merges"],
        "llm_delta": report["llm_delta"],
        "tokens": report["tokens"],
        "per_frame_replay": {
            k: v for k, v in (report["per_frame_replay"] or {}).items() if k != "events"
        } if report["per_frame_replay"] else None,
        "saved_json": out_json,
        "saved_png": out_png,
    }, ensure_ascii=False, indent=2))

    try:
        from IPython.display import Image as IPyImage, display
        display(IPyImage(filename=out_png))
    except Exception:
        pass


if __name__ == "__main__":
    main()
