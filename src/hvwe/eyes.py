"""Public entrypoints for HVWE v0.3.0 Unified 3D Eyes."""
from __future__ import annotations

import argparse
import ast
import math
import os
import runpy
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .camera_geom import pitch_roll, rc2w_from_up
from .geometry_mode import GeometryMode, resolve_geometry_mode
from .pose_io import (
    CameraIntrinsics,
    PoseTrack,
    detect_upright_rotation_cw_deg,
    load_poses,
    rotate_intrinsics,
    rotate_pose_track_upright,
)
from .unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig

DEFAULT_DEPTH_ID: str = "apple/DepthPro-hf"
DEFAULT_ZMAX_M: float = 60.0
DEFAULT_DEPTH_KF_TRANS_M: float = 0.15
DEFAULT_DEPTH_KF_ROT_DEG: float = 6.0
DEFAULT_DEPTH_KF_MAX_DT_S: float = 1.0

UNIVERSAL_VOCAB: Tuple[str, ...] = (
    "person",
    "car", "truck", "bus", "bicycle", "motorcycle",
    "chair", "table", "desk", "sofa", "cabinet", "door",
    "potted plant", "kettle", "cup", "laptop",
    "backpack", "handbag", "bottle", "tv", "bench", "box", "trash can",
    "cat", "dog", "bird",
)


def parse_class_list(val: Union[str, Iterable[str], None]) -> List[str]:
    """Parse a comma-separated string, Python list literal, or iterable of class names."""
    if not val:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip() for x in s.split(",") if x.strip()]


def build_universal_vocab(
    classes: Union[str, Iterable[str], None] = None,
    extra_classes: Union[str, Iterable[str], None] = None,
    outdoor: Optional[bool] = None,
    is_nature: Optional[bool] = None,
) -> List[str]:
    """Return one universal detection vocabulary regardless of outdoor/nature scene flags.

    Explicit `classes` (HVWE_E3_CLASSES) overrides the default universal vocabulary.
    `extra_classes` (HVWE_VIDEO_EXTRA) is always appended without duplicates.
    """
    _ = (outdoor, is_nature)  # intentionally ignored: no brittle scene-guessing vocab switches
    ovr = parse_class_list(classes)
    base = ovr if ovr else list(UNIVERSAL_VOCAB)
    extra = parse_class_list(extra_classes)
    return list(dict.fromkeys(base + extra))


_METRIC_DEPTH_MARKERS: Tuple[str, ...] = (
    "depthpro",
    "depth-pro",
    "depth_pro",
    "metric",
    "unidepth",
    "zoedepth",
    "metric3d",
)


def is_metric_depth_model(depth_id: Optional[str]) -> bool:
    """Return True if `depth_id` refers to a metric depth model outputting absolute meters."""
    if not depth_id:
        return False
    s = str(depth_id).strip().lower()
    return any(marker in s for marker in _METRIC_DEPTH_MARKERS)


def should_use_known_scale(
    depth_id: Optional[str],
    env_known_scale: Optional[str] = None,
) -> bool:
    """Return whether legacy known-object-size depth rescaling should run.

    Metric depth models already output absolute meters, so known_scale is disabled by default
    to prevent double-scaling on partial/occluded objects. Explicit `HVWE_KNOWN_SCALE`
    ('1'/'true'/'yes' or '0'/'false'/'no') overrides the default.
    """
    if env_known_scale is not None and str(env_known_scale).strip() != "":
        val = str(env_known_scale).strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
        if val in ("0", "false", "no", "off"):
            return False
    return not is_metric_depth_model(depth_id)


def resolve_depth_model_id(
    env_depth_id: Optional[str] = None,
    outdoor: Optional[bool] = None,
) -> str:
    """Resolve the single universal metric depth model ID (ignoring outdoor/indoor flags).

    Explicit `env_depth_id` (HVWE_DEPTH_ID) overrides `DEFAULT_DEPTH_ID`.
    """
    _ = outdoor  # intentionally ignored: one universal zero-shot metric depth model
    if env_depth_id is not None and str(env_depth_id).strip():
        return str(env_depth_id).strip()
    return DEFAULT_DEPTH_ID


def clamp_focal_length_px(
    focal_px: Optional[float],
    width: int,
    height: int,
    min_fov_deg: float = 28.0,
    max_fov_deg: float = 100.0,
) -> Optional[float]:
    """Validate and clamp a predicted focal length (in pixels) to sensible FOV bounds."""
    if focal_px is None:
        return None
    try:
        f_val = float(focal_px)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f_val) or f_val <= 0.0:
        return None
    dim = float(max(int(width), int(height)))
    if dim <= 0.0:
        return None
    f_min = dim / (2.0 * math.tan(math.radians(max_fov_deg) * 0.5))
    f_max = dim / (2.0 * math.tan(math.radians(min_fov_deg) * 0.5))
    return float(np.clip(f_val, f_min, f_max))


def resolve_focal_length_px(
    default_focal_px: float,
    width: int,
    height: int,
    depth_focal_px: Optional[float] = None,
    vp_focal_px: Optional[float] = None,
    people_focal_px: Optional[float] = None,
    external_focal_px: Optional[float] = None,
) -> Tuple[float, str]:
    """Resolve camera focal length (px) and source label.

    Priority:
      0. External calibrated focal length (`external_focal_px`, e.g. from pose intrinsics).
      1. Native metric-depth focal length (`depth_focal_px`, e.g. DepthPro), clamped to FOV bounds.
         Never overwritten by noisy vanishing points, 'fov clamped', or people self-calibration.
      2. Vanishing-point focal length (`vp_focal_px`) when in [0.55, 1.85] * max(W, H).
      3. People vertical-convergence focal length (`people_focal_px`) when valid.
      4. Default FOV focal length (`default_focal_px`), marked 'fov clamped' if `vp_focal_px`
         was out of bounds and no people focal length was used.
    """
    if external_focal_px is not None:
        try:
            f_ext = float(external_focal_px)
        except (TypeError, ValueError):
            f_ext = float("nan")
        if math.isfinite(f_ext) and f_ext > 0.0:
            return f_ext, "external"

    f_dp = clamp_focal_length_px(depth_focal_px, width, height)
    if f_dp is not None:
        return f_dp, "depth_pro"

    dim = float(max(int(width), int(height)))
    f_def = float(default_focal_px)
    vp_clamped = False
    if vp_focal_px is not None:
        try:
            f_vp = float(vp_focal_px)
        except (TypeError, ValueError):
            f_vp = float("nan")
        if math.isfinite(f_vp) and f_vp > 0.0:
            if dim > 0.0 and 0.55 * dim <= f_vp <= 1.85 * dim:
                return f_vp, "vanishing points"
            vp_clamped = True

    if people_focal_px is not None:
        try:
            f_ppl = float(people_focal_px)
        except (TypeError, ValueError):
            f_ppl = float("nan")
        if math.isfinite(f_ppl) and f_ppl > 0.0 and abs(f_ppl - f_def) > 1e-6:
            return f_ppl, "people (vertical convergence)"

    return f_def, ("fov clamped" if vp_clamped else "fov default")


def _to_numpy_f32(val: Any) -> np.ndarray:
    """Convert a tensor/array-like depth map to a finite 2D float32 numpy array."""
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "float"):
        val = val.float()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        arr = val.numpy()
    else:
        arr = np.asarray(val)
    arr = np.asarray(arr, dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    while arr.ndim > 2 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


def _to_optional_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "item"):
        try:
            val = val.item()
        except Exception:
            pass
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f > 0.0) else None


def extract_depth_and_focal(
    processor: Any,
    model_output: Any,
    target_hw: Tuple[int, int],
    resize_fn: Optional[Callable[[np.ndarray, Tuple[int, int]], np.ndarray]] = None,
) -> Tuple[np.ndarray, Optional[float]]:
    """Extract sanitized metric depth (H, W) float32 in meters and optional focal_length (px).

    Uses `processor.post_process_depth_estimation(model_output, target_sizes=[(H, W)])`
    when available (required for `apple/DepthPro-hf`), with a clean fallback to
    `model_output.predicted_depth[0]` + resize for custom models lacking post-processing.
    """
    H, W = int(target_hw[0]), int(target_hw[1])
    focal: Optional[float] = None

    if processor is not None and hasattr(processor, "post_process_depth_estimation"):
        post = processor.post_process_depth_estimation(model_output, target_sizes=[(H, W)])
        item = post[0] if isinstance(post, (list, tuple)) else post
        raw_depth = item["predicted_depth"]
        focal = _to_optional_float(item.get("focal_length") if isinstance(item, dict) else getattr(item, "focal_length", None))
    else:
        pred = model_output["predicted_depth"] if isinstance(model_output, dict) else model_output.predicted_depth
        raw_depth = pred[0] if getattr(pred, "ndim", 3) >= 3 or isinstance(pred, (list, tuple)) else pred

    arr = _to_numpy_f32(raw_depth)
    if arr.shape != (H, W):
        if resize_fn is not None:
            arr = np.asarray(resize_fn(arr, (W, H)), dtype=np.float32)
        else:
            ys = np.clip(np.round(np.linspace(0, max(0, arr.shape[0] - 1), H)).astype(int), 0, max(0, arr.shape[0] - 1))
            xs = np.clip(np.round(np.linspace(0, max(0, arr.shape[1] - 1), W)).astype(int), 0, max(0, arr.shape[1] - 1))
            arr = arr[np.ix_(ys, xs)].astype(np.float32, copy=False)

    # Guarantee finite, non-negative metric depth (invalid/<=0 pixels marked 0.0)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0).astype(np.float32, copy=False)
    return arr, focal


def depth_focal_scale_factor(
    external_focal_px: Optional[float],
    depth_focal_px: Optional[float],
    bounds: Tuple[float, float] = (0.5, 2.0),
) -> float:
    """Scale factor to align focal-dependent metric depth (e.g. DepthPro) to known external focal length.

    DepthPro predicts metric depth proportional to its estimated focal length (`f_pred / W`).
    When calibrated external intrinsics (`f_ext`) are available, multiplying raw depth by
    `f_ext / f_pred` removes systematic focal-mismatch depth inflation.
    """
    f_ext = _to_optional_float(external_focal_px)
    f_dep = _to_optional_float(depth_focal_px)
    if f_ext is None or f_dep is None or f_dep <= 1e-6:
        return 1.0
    ratio = float(f_ext) / float(f_dep)
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(ratio) and lo <= ratio <= hi):
        return 1.0
    return ratio


def parse_eyes_runner_args(
    argv: Optional[Sequence[str]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[Optional[str], str]:
    """Parse `--poses` and `--geometry-mode` CLI flags with env var fallbacks."""
    env_map = os.environ if env is None else env
    default_poses = env_map.get("HVWE_POSES_PATH") or None
    default_mode = str(env_map.get("HVWE_GEOMETRY_MODE") or "auto").strip().lower()
    if default_mode not in ("auto", "spatial_3d", "semantic_2d"):
        default_mode = "auto"

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--poses", dest="poses", default=default_poses)
    parser.add_argument(
        "--geometry-mode",
        dest="geometry_mode",
        choices=("auto", "spatial_3d", "semantic_2d"),
        default=default_mode,
    )
    ns, _ = parser.parse_known_args(list(argv) if argv is not None else None)
    poses_val = str(ns.poses).strip() if ns.poses else None
    return poses_val, str(ns.geometry_mode)


def gravity_orientation_from_pose(
    R_c2w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Derive OpenCV-frame world-up vector, RC2W matrix, pitch_deg, and roll_deg from HVWE R_c2w.

    HVWE pose convention (`pose_io.py`):
      - World (`hvwe_yup`): +X right, +Y up, +Z forward
      - Camera (`hvwe_ruf`): +X right, +Y up, +Z forward
      - `R_c2w` maps camera-frame vectors to world-frame vectors, so world-up [0, 1, 0]^T
        expressed in HVWE camera coordinates is `R_c2w.T @ [0, 1, 0] == R_c2w[1, :]`.
    `camera_geom.py` uses OpenCV camera coordinates (`+X` right, `+Y` down, `+Z` forward),
    so `up_cv = [up_hvwe[0], -up_hvwe[1], up_hvwe[2]]`.
    """
    R = np.asarray(R_c2w, dtype=np.float64).reshape(3, 3)
    up_hvwe = R[1, :].copy()
    n = float(np.linalg.norm(up_hvwe))
    if not math.isfinite(n) or n < 1e-9:
        up_hvwe = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        up_hvwe = up_hvwe / n
    up_cv = np.array([up_hvwe[0], -up_hvwe[1], up_hvwe[2]], dtype=np.float64)
    # Guard against exact +/-Z singularity in rc2w_from_up when camera points straight down/up
    if abs(float(up_cv[2])) > 0.9999:
        rc2w_cv = np.array(
            [
                [1.0, 0.0, 0.0],
                [float(up_cv[0]), float(up_cv[1]), float(up_cv[2])],
                [0.0, -float(math.copysign(1.0, up_cv[2])), 0.0],
            ],
            dtype=np.float64,
        )
    else:
        rc2w_cv = rc2w_from_up(up_cv)
    p_deg, r_deg = pitch_roll(rc2w_cv)
    return up_cv, rc2w_cv, float(p_deg), float(r_deg)


def should_run_depth_keyframe(
    curr_R: Optional[np.ndarray],
    curr_t: Optional[np.ndarray],
    curr_time: float,
    last_R: Optional[np.ndarray],
    last_t: Optional[np.ndarray],
    last_time: Optional[float],
    is_6dof: bool,
    has_prev_depth: bool,
    trans_thresh_m: float = DEFAULT_DEPTH_KF_TRANS_M,
    rot_thresh_deg: float = DEFAULT_DEPTH_KF_ROT_DEG,
    max_dt_s: float = DEFAULT_DEPTH_KF_MAX_DT_S,
) -> bool:
    """Motion-adaptive DepthPro keyframe gate for 6-DoF pose streams.

    Always runs depth when 6-DoF pose is unavailable or no previous depth map exists.
    Under 6-DoF pose, runs a fresh depth keyframe when translation >= `trans_thresh_m`,
    geodesic rotation >= `rot_thresh_deg`, or elapsed time >= `max_dt_s`.
    """
    if (
        not is_6dof
        or not has_prev_depth
        or curr_R is None
        or curr_t is None
        or last_R is None
        or last_t is None
        or last_time is None
    ):
        return True
    t0 = np.asarray(last_t, dtype=np.float64).reshape(3)
    t1 = np.asarray(curr_t, dtype=np.float64).reshape(3)
    R0 = np.asarray(last_R, dtype=np.float64).reshape(3, 3)
    R1 = np.asarray(curr_R, dtype=np.float64).reshape(3, 3)
    if not (np.all(np.isfinite(t0)) and np.all(np.isfinite(t1)) and np.all(np.isfinite(R0)) and np.all(np.isfinite(R1))):
        return True
    trans_m = float(np.linalg.norm(t1 - t0))
    if trans_m >= float(trans_thresh_m):
        return True
    R_rel = R0.T @ R1
    cos_ang = float(np.clip(0.5 * (float(np.trace(R_rel)) - 1.0), -1.0, 1.0))
    rot_deg = math.degrees(math.acos(cos_ang))
    if rot_deg >= float(rot_thresh_deg):
        return True
    dt = float(curr_time) - float(last_time)
    if dt >= float(max_dt_s) or dt < 0.0:
        return True
    return False


__all__ = [
    "DEFAULT_DEPTH_ID",
    "DEFAULT_ZMAX_M",
    "DEFAULT_DEPTH_KF_TRANS_M",
    "DEFAULT_DEPTH_KF_ROT_DEG",
    "DEFAULT_DEPTH_KF_MAX_DT_S",
    "UNIVERSAL_VOCAB",
    "parse_class_list",
    "build_universal_vocab",
    "is_metric_depth_model",
    "should_use_known_scale",
    "resolve_depth_model_id",
    "clamp_focal_length_px",
    "resolve_focal_length_px",
    "parse_eyes_runner_args",
    "extract_depth_and_focal",
    "depth_focal_scale_factor",
    "gravity_orientation_from_pose",
    "should_run_depth_keyframe",
    "PoseTrack",
    "CameraIntrinsics",
    "load_poses",
    "detect_upright_rotation_cw_deg",
    "rotate_intrinsics",
    "rotate_pose_track_upright",
    "GeometryMode",
    "resolve_geometry_mode",
    "UnifiedEyes",
    "UnifiedEyesConfig",
    "FramePacket",
    "Detection3D",
    "run_video",
]


def run_video(
    video_path,
    start=0.0,
    duration=0.0,
    outdoor="auto",
    classes=None,
    out_classes=None,
    in_classes=None,
    extra_classes=None,
    max_roll=12.0,
    fps=5.0,
    out_dir="/content/drive/MyDrive/hvwe_vsibench",
    db_path=None,
    config: Optional[UnifiedEyesConfig] = None,
    poses_path: Optional[str] = None,
    geometry_mode: str = "auto",
):
    """Run HVWE v0.3.0 Unified 3D Eyes on a video file (GPU models in Colab/vision env)."""
    env_backup = os.environ.copy()
    try:
        os.environ["HVWE_NO_PIP"] = "1"
        os.environ["HVWE_VIDEO"] = str(video_path)
        os.environ["HVWE_VIDEO_START"] = str(start)
        os.environ["HVWE_VIDEO_SEC"] = str(duration)
        os.environ["HVWE_VIDEO_OUTDOOR"] = str(outdoor)
        os.environ["HVWE_MAX_ROLL"] = str(max_roll)
        os.environ["HVWE_E3_FPS"] = str(config.fps if config is not None else fps)
        os.environ["HVWE_OUT"] = str(out_dir)
        if config is not None:
            os.environ["HVWE_E3_FOV"] = str(config.fov_deg)
            os.environ["HVWE_E3_VOXEL_SIZE"] = str(config.voxel_size_m)
            os.environ["HVWE_E3_CONFIRM_FRAMES"] = str(config.confirm_frames)
            os.environ["HVWE_E3_CONFIRM_PROB"] = str(config.confirm_prob)
            os.environ["HVWE_E3_MIN_CONF"] = str(config.min_det_conf)
            os.environ["HVWE_E3_MAX_MISS"] = str(config.max_miss_in_view)
            os.environ["HVWE_E3_ASSOC_DIST"] = str(config.assoc_dist_m)
            os.environ["HVWE_E3_PLAUS_MIN"] = str(config.plausibility_min)
        if db_path:
            os.environ["HVWE_DB_PATH"] = str(db_path)
        if poses_path:
            os.environ["HVWE_POSES_PATH"] = str(poses_path)
        os.environ["HVWE_GEOMETRY_MODE"] = str(geometry_mode)
        for key, val in (
            ("HVWE_E3_CLASSES", classes),
            ("HVWE_E3_OUT_CLASSES", out_classes),
            ("HVWE_E3_IN_CLASSES", in_classes),
            ("HVWE_VIDEO_EXTRA", extra_classes),
        ):
            if val is not None:
                os.environ[key] = ",".join(val) if isinstance(val, (list, tuple)) else str(val)
            else:
                os.environ.pop(key, None)

        here = os.path.dirname(os.path.abspath(__file__))
        ns = runpy.run_path(os.path.join(here, "eyes_runner.py"), run_name="__main__")
        return ns.get("M")
    finally:
        os.environ.clear()
        os.environ.update(env_backup)
