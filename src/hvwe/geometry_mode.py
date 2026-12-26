"""Explicit geometry mode contract for HVWE (3D metric vs 2D semantic)."""
from __future__ import annotations

from enum import Enum
from typing import Union


class GeometryMode(str, Enum):
    """Operating geometry mode for HVWE perception and cognitive pipelines."""

    SPATIAL_3D = "spatial_3d"
    SEMANTIC_2D = "semantic_2d"


def resolve_geometry_mode(
    requested: Union[str, GeometryMode, None],
    has_poses: bool,
    has_depth: bool,
    cam_motion_ok: bool = True,
) -> GeometryMode:
    """Resolve effective GeometryMode from user request and available sensors.

    - Explicit ``"spatial_3d"`` or ``"semantic_2d"`` is honoured directly.
    - ``"auto"`` (or ``None``) selects ``SPATIAL_3D`` when metric depth is available
      alongside either external 6-DoF poses or valid camera motion estimation, and
      falls back cleanly to ``SEMANTIC_2D`` otherwise.
    """
    if isinstance(requested, GeometryMode):
        return requested
    req = str(requested or "auto").strip().lower()
    if req == GeometryMode.SPATIAL_3D.value:
        return GeometryMode.SPATIAL_3D
    if req == GeometryMode.SEMANTIC_2D.value:
        return GeometryMode.SEMANTIC_2D
    if req == "auto":
        if bool(has_depth) and (bool(has_poses) or bool(cam_motion_ok)):
            return GeometryMode.SPATIAL_3D
        return GeometryMode.SEMANTIC_2D
    raise ValueError(
        f"Invalid geometry_mode: {requested!r}. Expected 'auto', 'spatial_3d', or 'semantic_2d'."
    )


__all__ = ["GeometryMode", "resolve_geometry_mode"]
