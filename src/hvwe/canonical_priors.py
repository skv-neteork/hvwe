"""Canonical physical priors for metric scale and low-confidence object properties.

One extensible table drives:
  * monocular / uncalibrated scene-graph metric scale (`estimate_metric_scale`)
  * initial movability when PropertyMemory has no learned observation yet

Learned PropertyMemory evidence always overrides these priors.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Typical longest AABB edge in metres, plus a conservative movability prior.
# `movable=None` means "no class prior; fall back to the metric-size heuristic".
CANONICAL_CLASS_PRIORS: Dict[str, Dict[str, Any]] = {
    "car": {"size_m": 4.50, "movable": False},
    "door": {"size_m": 2.05, "movable": False},
    "chair": {"size_m": 0.90, "movable": True},
    "desk": {"size_m": 1.40, "movable": False},
    "table": {"size_m": 1.40, "movable": False},
    "person": {"size_m": 1.70, "movable": False},
    "sofa": {"size_m": 2.00, "movable": False},
    "bed": {"size_m": 2.00, "movable": False},
    "monitor": {"size_m": 0.60, "movable": False},
    "window": {"size_m": 1.20, "movable": False},
    "trash can": {"size_m": 0.60, "movable": True},
    "box": {"size_m": 0.45, "movable": True},
    "cabinet": {"size_m": 1.80, "movable": False},
    "shelf": {"size_m": 1.60, "movable": False},
    "refrigerator": {"size_m": 1.80, "movable": False},
    "washing machine": {"size_m": 0.85, "movable": False},
    "toilet": {"size_m": 0.70, "movable": False},
    "bathtub": {"size_m": 1.70, "movable": False},
    "sink": {"size_m": 0.60, "movable": False},
    "microwave": {"size_m": 0.50, "movable": False},
    "tv": {"size_m": 1.10, "movable": False},
    "lamp": {"size_m": 0.45, "movable": True},
    "bag": {"size_m": 0.45, "movable": True},
    "stool": {"size_m": 0.70, "movable": True},
}

CLASS_ALIASES: Dict[str, str] = {
    "trashcan": "trash can",
    "garbage can": "trash can",
    "bin": "trash can",
    "waste bin": "trash can",
    "couch": "sofa",
    "television": "tv",
    "screen": "monitor",
    "fridge": "refrigerator",
    "washer": "washing machine",
    "automobile": "car",
    "vehicle": "car",
    "human": "person",
    "people": "person",
}

# Unknown-class fallback after metric scaling: small light items vs bulky structures.
UNKNOWN_MOVABLE_MAX_DIM_M = 0.45
UNKNOWN_MOVABLE_MAX_VOLUME_M3 = 0.05

# Treat a None scale as uncalibrated when the prior estimate is far from 1.
AUTO_SCALE_RATIO_LO = 0.50
AUTO_SCALE_RATIO_HI = 2.00
OUTLIER_RATIO_FACTOR = 3.50


def normalize_class_label(label: Any) -> str:
    raw = str(label or "").strip().lower().replace("_", " ").replace("-", " ")
    raw = " ".join(raw.split())
    return CLASS_ALIASES.get(raw, raw)


def lookup_class_prior(label: Any) -> Optional[Dict[str, Any]]:
    key = normalize_class_label(label)
    prior = CANONICAL_CLASS_PRIORS.get(key)
    return dict(prior) if prior is not None else None


def characteristic_size_m(size_xyz: Any) -> float:
    arr = np.asarray(size_xyz, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.max(np.abs(arr[:3] if arr.size >= 3 else arr)))


def _object_label(obj: Mapping[str, Any]) -> str:
    return str(obj.get("label", obj.get("cls", obj.get("class", "object"))))


def _object_size(obj: Mapping[str, Any]) -> Optional[np.ndarray]:
    if obj.get("size") is not None:
        return np.abs(np.asarray(obj["size"], dtype=np.float64).reshape(3))
    if obj.get("bbox") is not None:
        return np.abs(np.asarray(obj["bbox"], dtype=np.float64).reshape(3))
    if obj.get("extents") is not None:
        return np.abs(np.asarray(obj["extents"], dtype=np.float64).reshape(3))
    if obj.get("half_extents") is not None:
        return np.abs(np.asarray(obj["half_extents"], dtype=np.float64).reshape(3)) * 2.0
    return None


def estimate_metric_scale(
    objects: Sequence[Mapping[str, Any]],
    reference_priors: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Robust median of (prior_size / observed_size) over recognised canonical classes."""
    priors = reference_priors if reference_priors is not None else CANONICAL_CLASS_PRIORS
    ratios: List[float] = []
    used: List[Dict[str, Any]] = []
    for obj in objects or ():
        if not isinstance(obj, Mapping):
            continue
        label = normalize_class_label(_object_label(obj))
        prior = priors.get(label)
        if prior is None:
            alias = CLASS_ALIASES.get(label)
            prior = priors.get(alias) if alias else None
        if not prior or prior.get("size_m") is None:
            continue
        size = _object_size(obj)
        if size is None:
            continue
        observed = characteristic_size_m(size)
        prior_size = float(prior["size_m"])
        if observed <= 1e-8 or prior_size <= 1e-8:
            continue
        ratio = prior_size / observed
        if not np.isfinite(ratio) or ratio <= 0.0:
            continue
        ratios.append(float(ratio))
        used.append({"label": label, "observed_m": observed, "prior_m": prior_size, "ratio": float(ratio)})

    if not ratios:
        return None

    arr = np.asarray(ratios, dtype=np.float64)
    median = float(np.median(arr))
    lo = median / OUTLIER_RATIO_FACTOR
    hi = median * OUTLIER_RATIO_FACTOR
    kept = arr[(arr >= lo) & (arr <= hi)]
    if kept.size == 0:
        kept = arr
    scale = float(np.median(kept))
    return {
        "scale_m": max(1e-6, scale),
        "n_matches": int(len(ratios)),
        "n_inliers": int(kept.size),
        "matches": used,
    }


def resolve_scene_scale(
    scale_m: Union[float, str, None],
    objects: Sequence[Mapping[str, Any]],
    reference_priors: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[float, str]:
    """Return (scale, source). Explicit floats stay verbatim; 'auto'/None may calibrate."""
    if isinstance(scale_m, str):
        token = scale_m.strip().lower()
        if token in ("auto", "auto_prior"):
            est = estimate_metric_scale(objects, reference_priors=reference_priors)
            if est is None:
                return 1.0, "default"
            return float(est["scale_m"]), "auto_prior"
        try:
            return max(1e-6, float(token)), "explicit"
        except ValueError as exc:
            raise ValueError(f"Unsupported scale_m value: {scale_m!r}") from exc

    if scale_m is None:
        est = estimate_metric_scale(objects, reference_priors=reference_priors)
        if est is None:
            return 1.0, "default"
        guessed = float(est["scale_m"])
        if guessed < AUTO_SCALE_RATIO_LO or guessed > AUTO_SCALE_RATIO_HI:
            return guessed, "auto_prior"
        return 1.0, "default"

    return max(1e-6, float(scale_m)), "explicit"


def infer_movable_prior(label: Any, size_xyz: Any) -> bool:
    """Low-confidence movability used only when PropertyMemory has no observation."""
    prior = lookup_class_prior(label)
    if prior is not None and prior.get("movable") is not None:
        return bool(prior["movable"])
    size = np.abs(np.asarray(size_xyz, dtype=np.float64).reshape(-1))
    if size.size < 3:
        size = np.pad(size, (0, max(0, 3 - size.size)), constant_values=0.0)
    max_dim = float(np.max(size[:3]))
    volume = float(np.prod(np.maximum(size[:3], 0.0)))
    return bool(max_dim <= UNKNOWN_MOVABLE_MAX_DIM_M and volume <= UNKNOWN_MOVABLE_MAX_VOLUME_M3)


def raw_objects_from_scene(scene_graph_or_objects: Any) -> List[Mapping[str, Any]]:
    data = scene_graph_or_objects
    if isinstance(data, Mapping):
        raw = data.get("objects", [])
        return [o for o in raw if isinstance(o, Mapping)]
    if isinstance(data, Iterable) and not isinstance(data, (str, bytes)):
        return [o for o in data if isinstance(o, Mapping)]
    return []
