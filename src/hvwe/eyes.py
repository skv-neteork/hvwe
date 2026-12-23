"""Public entrypoints for HVWE v0.3.0 Unified 3D Eyes."""
from __future__ import annotations

import os
import runpy
from typing import Optional

from .unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig

__all__ = [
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
