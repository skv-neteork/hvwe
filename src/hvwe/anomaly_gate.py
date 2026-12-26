"""anomaly_gate.py — Mode 1 (Familiar Place) persistence gate & compact LLM delta builder.

Pure geometry + temporal hysteresis layer over HVWE RightHemisphere:
  - PersistenceGate(confirm_k=2, window_m=3): suppresses 1-frame perception glitches
    (teleportations, phantom detections, single-frame velocity spikes) and escalates
    only after K-of-M consistent observations, with deduplication cooldown.
  - Cross-class 3D deduplication (aabb_iou_3d, is_same_3d_object, deduplicate_objects_3d):
    pure 3D-geometry matching (3D distance + 3D AABB IoU) so detector label flips at the
    same 3D location (e.g. microwave -> tv, cabinet -> shelf) merge into the existing
    object instead of spawning false NEW_OBJECT alerts.
  - FamiliarSceneMonitor: compares live SensoryPulse observations and RightHemisphere
    predict_horizon() forecasts against a known 3D scene baseline (no hardcoded classes),
    detecting NEW_OBJECT, DISPLACED_OBJECT, MISSING_OBJECT, and DYNAMIC_HAZARD events.
  - build_llm_delta(): emits a compact JSON delta packet (~40-100 tokens) describing
    only what changed instead of resending the full 3D scene graph or video frames.
"""
from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


def estimate_tokens(obj: Any) -> int:
    """Deterministic lightweight token estimate (~cl100k_base approximation) for JSON payloads."""
    raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    by_chars = max(1, (len(raw) + 3) // 4)
    by_chunks = max(1, len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", raw)))
    return int(round(0.5 * (by_chars + by_chunks)))


def visual_cosine_sim(
    emb_a: Optional[Sequence[float]],
    emb_b: Optional[Sequence[float]],
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
) -> Optional[float]:
    """Return cosine similarity in [-1, 1] if both embeddings are valid and from the same model."""
    if emb_a is None or emb_b is None:
        return None
    if model_a and model_b and str(model_a) != str(model_b):
        return None
    va = np.asarray(emb_a, dtype=np.float32).ravel()
    vb = np.asarray(emb_b, dtype=np.float32).ravel()
    if va.size == 0 or va.size != vb.size:
        return None
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return None
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def aabb_iou_3d(
    xyz_a: Sequence[float],
    size_a: Sequence[float],
    xyz_b: Sequence[float],
    size_b: Sequence[float],
) -> float:
    """Axis-aligned 3D bounding box IoU from center (xyz) and full extents (size)."""
    pa = np.asarray(xyz_a, dtype=np.float32)
    sa = np.maximum(np.asarray(size_a, dtype=np.float32), 0.0)
    pb = np.asarray(xyz_b, dtype=np.float32)
    sb = np.maximum(np.asarray(size_b, dtype=np.float32), 0.0)
    va = float(np.prod(sa))
    vb = float(np.prod(sb))
    if va <= 1e-12 or vb <= 1e-12:
        return 0.0
    lo = np.maximum(pa - 0.5 * sa, pb - 0.5 * sb)
    hi = np.minimum(pa + 0.5 * sa, pb + 0.5 * sb)
    inter = float(np.prod(np.maximum(0.0, hi - lo)))
    if inter <= 0.0:
        return 0.0
    union = va + vb - inter
    return float(inter / union) if union > 1e-12 else 0.0


def is_same_3d_object(
    xyz_a: Sequence[float],
    size_a: Optional[Sequence[float]],
    xyz_b: Sequence[float],
    size_b: Optional[Sequence[float]],
    dist_thresh: float,
    iou_thresh: float = 0.25,
) -> bool:
    """Pure 3D-geometry test: True if two detections occupy the same 3D place (class-agnostic)."""
    pa = np.asarray(xyz_a, dtype=np.float32)
    pb = np.asarray(xyz_b, dtype=np.float32)
    dist = float(np.linalg.norm(pa - pb))
    if dist <= float(dist_thresh):
        return True
    if size_a is not None and size_b is not None and dist <= 2.0 * float(dist_thresh):
        if aabb_iou_3d(pa, size_a, pb, size_b) >= float(iou_thresh):
            return True
    return False


def deduplicate_objects_3d(
    objects: Sequence[Dict[str, Any]],
    dist_thresh: float,
    iou_thresh: float = 0.25,
    preserve_ids: bool = False,
) -> List[Dict[str, Any]]:
    """Cross-class 3D deduplication for a list of scene-graph objects.

    Keeps the most strongly observed object (by obs_count/n_obs, then conf) as the
    canonical label and merges overlapping detections at the same 3D location into it.
    """
    def _rank(o: Dict[str, Any]) -> Tuple[int, float]:
        obs = int(o.get("obs_count", o.get("n_obs", 1)))
        conf = float(o.get("conf", o.get("max_conf", 0.5)))
        return (obs, conf)

    ordered = sorted(objects, key=_rank, reverse=True)
    merged: List[Dict[str, Any]] = []

    for obj in ordered:
        xyz = np.asarray(obj["xyz"], dtype=np.float32)
        size = np.asarray(obj["size"], dtype=np.float32) if "size" in obj and obj["size"] is not None else None
        lbl = str(obj.get("label", ""))

        best_idx: Optional[int] = None
        best_dist = float("inf")
        for idx, kept in enumerate(merged):
            k_xyz = np.asarray(kept["xyz"], dtype=np.float32)
            k_size = np.asarray(kept["size"], dtype=np.float32) if "size" in kept and kept["size"] is not None else None
            if is_same_3d_object(xyz, size, k_xyz, k_size, dist_thresh=dist_thresh, iou_thresh=iou_thresh):
                d = float(np.linalg.norm(xyz - k_xyz))
                if d < best_dist:
                    best_dist = d
                    best_idx = idx

        if best_idx is not None:
            kept = merged[best_idx]
            alts: List[str] = kept.setdefault("alt_labels", [])
            if lbl and lbl != kept.get("label") and lbl not in alts:
                alts.append(lbl)
            for al in obj.get("alt_labels") or []:
                if al and al != kept.get("label") and al not in alts:
                    alts.append(str(al))
            add_obs = int(obj.get("obs_count", obj.get("n_obs", 1)))
            if "obs_count" in kept:
                kept["obs_count"] = int(kept["obs_count"]) + add_obs
            if "n_obs" in kept:
                kept["n_obs"] = int(kept["n_obs"]) + add_obs
            if "max_conf" in kept or "conf" in obj:
                kept["max_conf"] = max(float(kept.get("max_conf", kept.get("conf", 0.0))), float(obj.get("max_conf", obj.get("conf", 0.0))))
            if "visual_emb" not in kept and obj.get("visual_emb") is not None:
                kept["visual_emb"] = obj["visual_emb"]
                if obj.get("emb_model"):
                    kept["emb_model"] = obj["emb_model"]
            if obj.get("properties"):
                kp = dict(kept.get("properties") or {})
                kp.update(obj["properties"])
                kept["properties"] = kp
            kept["merged_count"] = int(kept.get("merged_count", 1)) + 1
        else:
            copy_obj = dict(obj)
            copy_obj["xyz"] = [float(v) for v in xyz]
            if size is not None:
                copy_obj["size"] = [float(v) for v in size]
            copy_obj["alt_labels"] = list(obj.get("alt_labels") or [])
            copy_obj["merged_count"] = int(obj.get("merged_count", 1))
            merged.append(copy_obj)

    if not preserve_ids:
        for new_id, item in enumerate(merged, start=1):
            item["id"] = new_id
    return merged


@dataclass
class PersistenceGate:
    """Generic K-of-M sliding-window anomaly persistence gate with cooldown deduplication."""

    confirm_k: int = 2
    window_m: int = 3
    cooldown_ticks: int = 12
    _history: Dict[str, Deque[bool]] = field(default_factory=dict)
    _last_emitted_tick: Dict[str, int] = field(default_factory=dict)
    _confirmed_active: Set[str] = field(default_factory=set)
    suppressed_glitches: int = 0
    _seen_unconfirmed: Set[str] = field(default_factory=set)

    def reset(self) -> None:
        self._history.clear()
        self._last_emitted_tick.clear()
        self._confirmed_active.clear()
        self._seen_unconfirmed.clear()
        self.suppressed_glitches = 0

    def update(self, tick: int, active_keys: Set[str]) -> Tuple[Set[str], Set[str]]:
        """Update sliding windows for one tick.

        Returns:
            (newly_confirmed, confirmed_active)
        """
        newly_confirmed: Set[str] = set()
        all_keys = set(self._history.keys()) | set(active_keys)

        for key in all_keys:
            hist = self._history.get(key)
            if hist is None:
                hist = deque(maxlen=self.window_m)
                self._history[key] = hist
            is_hit = key in active_keys
            hist.append(is_hit)
            hits = sum(1 for x in hist if x)

            if hits >= self.confirm_k:
                was_confirmed = key in self._confirmed_active
                self._confirmed_active.add(key)
                self._seen_unconfirmed.discard(key)
                last_t = self._last_emitted_tick.get(key, -10**9)
                if (not was_confirmed) or (tick - last_t >= self.cooldown_ticks):
                    newly_confirmed.add(key)
                    self._last_emitted_tick[key] = tick
            elif hits == 0:
                if key in self._seen_unconfirmed:
                    self.suppressed_glitches += 1
                    self._seen_unconfirmed.discard(key)
                self._confirmed_active.discard(key)
                self._last_emitted_tick.pop(key, None)
                if len(hist) >= self.window_m:
                    self._history.pop(key, None)
            else:
                if key not in self._confirmed_active:
                    self._seen_unconfirmed.add(key)

        return newly_confirmed, set(self._confirmed_active)


def build_llm_delta(
    events: Sequence[Dict[str, Any]],
    tick: int,
    observer_xyz: Sequence[float],
    known_scene_objects: int,
) -> Dict[str, Any]:
    """Build a compact JSON delta packet for LLM escalation (only confirmed changes)."""
    compact_items: List[Dict[str, Any]] = []
    for ev in events:
        kind = ev["kind"]
        item: Dict[str, Any] = {
            "kind": kind,
            "ref": int(ev["ref"]),
            "label": str(ev["label"]),
        }
        if kind == "NEW_OBJECT":
            item["xyz"] = [round(float(x), 2) for x in ev["xyz"]]
            item["dist_m"] = round(float(ev["dist_m"]), 2)
        elif kind == "DISPLACED_OBJECT":
            item["from"] = [round(float(x), 2) for x in ev["from_xyz"]]
            item["to"] = [round(float(x), 2) for x in ev["to_xyz"]]
            item["shift_m"] = round(float(ev["shift_m"]), 2)
            if ev.get("reid_sim") is not None:
                item["reid_sim"] = round(float(ev["reid_sim"]), 3)
            if ev.get("alt_label"):
                item["alt_label"] = str(ev["alt_label"])
        elif kind == "MISSING_OBJECT":
            item["xyz"] = [round(float(x), 2) for x in ev["xyz"]]
            if "dist_m" in ev:
                item["dist_m"] = round(float(ev["dist_m"]), 2)
        elif kind == "DYNAMIC_HAZARD":
            item["xyz"] = [round(float(x), 2) for x in ev["xyz"]]
            item["vel"] = [round(float(x), 2) for x in ev["vel"]]
            item["min_dist_m"] = round(float(ev["min_dist_m"]), 2)
            item["ttc_s"] = round(float(ev["ttc_s"]), 2)
            if ev.get("future_impact"):
                item["impact"] = True
        if ev.get("properties"):
            item["properties"] = dict(ev["properties"])
        compact_items.append(item)

    packet = {
        "mode": "familiar_delta",
        "t": int(tick),
        "ego": [round(float(x), 2) for x in observer_xyz],
        "known_n": int(known_scene_objects),
        "deltas": compact_items,
    }
    return packet


class FamiliarSceneMonitor:
    """Mode-1 (Familiar Place) anomaly monitor over HVWE RightHemisphere.

    Operates purely on 3D geometry, kinematics, RightHemisphere.last_forecast
    (predict_horizon), cross-class 3D deduplication, and a K-of-M PersistenceGate.
    Contains zero class-name rules.
    """

    def __init__(
        self,
        displacement_thresh_m: float = 0.25,
        hazard_dist_m: float = 0.90,
        hazard_min_speed_mps: float = 0.25,
        confirm_k: int = 2,
        window_m: int = 3,
        cooldown_ticks: int = 12,
        scene_scale: float = 1.0,
        dedup_dist_m: float = 0.12,
        dedup_iou_thresh: float = 0.25,
        property_memory: Any = None,
        geometry_mode: str = "spatial_3d",
    ) -> None:
        scale = float(scene_scale)
        if scale <= 0.0:
            raise ValueError(f"scene_scale must be positive, got {scene_scale}")
        self.scene_scale = scale
        self.geometry_mode = str(geometry_mode).strip().lower()
        self.displacement_thresh_m = float(displacement_thresh_m) * scale
        self.hazard_dist_m = float(hazard_dist_m) * scale
        self.hazard_min_speed_mps = float(hazard_min_speed_mps) * scale
        self.dedup_dist_m = float(dedup_dist_m) * scale
        self.dedup_iou_thresh = float(dedup_iou_thresh)
        self.gate = PersistenceGate(
            confirm_k=confirm_k,
            window_m=window_m,
            cooldown_ticks=cooldown_ticks,
        )
        self.baseline: Dict[int, Dict[str, Any]] = {}
        self.discovered: Dict[int, Dict[str, Any]] = {}
        self._pending_properties: Dict[int, Dict[str, Any]] = {}
        self.dedup_merges: int = 0
        self.dedup_events: List[Dict[str, Any]] = []
        self.property_memory = property_memory
        self.llm_calls: int = 0
        self.emitted_deltas: List[Dict[str, Any]] = []

    @classmethod
    def from_scene_extent(
        cls,
        scene_extent: float,
        reference_extent_m: float = 4.0,
        displacement_ratio: Optional[float] = None,
        hazard_dist_m: float = 0.90,
        hazard_min_speed_mps: float = 0.25,
        confirm_k: int = 2,
        window_m: int = 3,
        cooldown_ticks: int = 12,
        dedup_dist_m: float = 0.25,
        dedup_iou_thresh: float = 0.25,
    ) -> "FamiliarSceneMonitor":
        """Construct a scale-aware monitor for metric or unscaled (e.g. StreamVGGT) scenes."""
        extent = float(scene_extent)
        if extent <= 0.0:
            raise ValueError(f"scene_extent must be positive, got {scene_extent}")
        scale = extent / float(reference_extent_m)
        mon = cls(
            displacement_thresh_m=0.25,
            hazard_dist_m=hazard_dist_m,
            hazard_min_speed_mps=hazard_min_speed_mps,
            confirm_k=confirm_k,
            window_m=window_m,
            cooldown_ticks=cooldown_ticks,
            scene_scale=scale,
            dedup_dist_m=dedup_dist_m,
            dedup_iou_thresh=dedup_iou_thresh,
        )
        if displacement_ratio is not None:
            mon.displacement_thresh_m = float(displacement_ratio) * extent
        return mon

    def calibrate_from_residuals(
        self,
        residuals: Sequence[float],
        scene_extent: Optional[float] = None,
        noise_quantile: float = 0.90,
        noise_mult: float = 2.5,
        extent_ratio: float = 0.16,
    ) -> Dict[str, float]:
        """Auto-calibrate displacement threshold from baseline window 3D noise residuals."""
        arr = np.asarray(list(residuals), dtype=np.float32)
        p_q = float(np.quantile(arr, noise_quantile)) if arr.size > 0 else 0.0
        noise_floor = float(noise_mult) * p_q
        extent_floor = float(extent_ratio) * float(scene_extent) if scene_extent is not None else 0.0
        calibrated = max(noise_floor, extent_floor)
        if calibrated > 0.0:
            self.displacement_thresh_m = calibrated
        return {
            "noise_quantile": float(noise_quantile),
            "p_quantile": round(p_q, 6),
            "noise_floor": round(noise_floor, 6),
            "extent_floor": round(extent_floor, 6),
            "displacement_thresh": round(self.displacement_thresh_m, 6),
        }

    def load_baseline(self, objects: Sequence[Dict[str, Any]], deduplicate: bool = False) -> int:
        """Load familiar 3D scene anchors from scene_graph objects list."""
        self.baseline.clear()
        self.discovered.clear()
        self.dedup_merges = 0
        self.dedup_events.clear()
        self.gate.reset()
        self.llm_calls = 0
        self.emitted_deltas.clear()
        src_objects = (
            deduplicate_objects_3d(objects, dist_thresh=self.dedup_dist_m, iou_thresh=self.dedup_iou_thresh)
            if deduplicate
            else objects
        )
        for obj in src_objects:
            ref = int(obj["id"])
            xyz = np.asarray(obj["xyz"], dtype=np.float32).copy()
            size = np.asarray(obj.get("size", [0.2, 0.2, 0.2]), dtype=np.float32).copy()
            props = dict(obj.get("properties") or {})
            if ref in self._pending_properties:
                props.update(self._pending_properties[ref])
            entry: Dict[str, Any] = {
                "ref": ref,
                "label": str(obj.get("label", f"obj_{ref}")),
                "xyz": xyz,
                "size": size,
                "alt_labels": list(obj.get("alt_labels") or []),
                "obs_count": int(obj.get("obs_count", obj.get("n_obs", 1))),
                "properties": props,
            }
            if obj.get("visual_emb") is not None:
                entry["visual_emb"] = list(obj["visual_emb"])
            if obj.get("emb_model") is not None:
                entry["emb_model"] = str(obj["emb_model"])
            self.baseline[ref] = entry
        return len(self.baseline)

    def enrich_object(
        self,
        ref: int,
        props: Dict[str, Any],
        cls: Optional[str] = None,
        lod: str = "L1",
        _sync_memory: bool = True,
    ) -> Dict[str, Any]:
        """Lazily attach or update semantic/physical properties on a known or future object ref."""
        r = int(ref)
        if not props:
            return self.get_object_properties(r)
        eff_cls = cls
        if r in self.baseline:
            p = self.baseline[r].setdefault("properties", {})
            p.update(props)
            eff_cls = eff_cls or str(self.baseline[r].get("label", "unknown"))
            out = dict(p)
        elif r in self.discovered:
            p = self.discovered[r].setdefault("properties", {})
            p.update(props)
            eff_cls = eff_cls or str(self.discovered[r].get("label", "unknown"))
            out = dict(p)
        else:
            p = self._pending_properties.setdefault(r, {})
            p.update(props)
            out = dict(p)
        if _sync_memory and self.property_memory is not None:
            for k, v in props.items():
                self.property_memory.teach_instance(str(r), eff_cls or "unknown", str(k), v, lod=lod)
        return out

    def get_effective_properties(self, ref: int, cls: Optional[str] = None, max_lod: str = "L1") -> Dict[str, Any]:
        """Return effective properties (Blueprint + Instance override) filtered by LOD."""
        r = int(ref)
        if self.property_memory is None:
            return self.get_object_properties(r)
        eff_cls = cls
        if eff_cls is None:
            if r in self.baseline:
                eff_cls = str(self.baseline[r].get("label", "unknown"))
            elif r in self.discovered:
                eff_cls = str(self.discovered[r].get("label", "unknown"))
        return self.property_memory.get_effective_properties(str(r), eff_cls or "unknown", max_lod=max_lod)

    def get_object_properties(self, ref: int) -> Dict[str, Any]:
        """Return non-empty properties dict for ref (empty dict if never enriched)."""
        r = int(ref)
        if r in self.baseline and self.baseline[r].get("properties"):
            return dict(self.baseline[r]["properties"])
        if r in self.discovered and self.discovered[r].get("properties"):
            return dict(self.discovered[r]["properties"])
        if r in self._pending_properties and self._pending_properties[r]:
            return dict(self._pending_properties[r])
        return {}

    def _match_known_3d_object(
        self,
        pos: np.ndarray,
        size: Optional[np.ndarray],
        frame_known: Optional[Sequence[Tuple[int, Dict[str, Any], np.ndarray, Optional[np.ndarray]]]] = None,
        displaced_baseline_refs: Optional[Set[int]] = None,
        visual_emb: Optional[Sequence[float]] = None,
        emb_model: Optional[str] = None,
        min_visual_sim: float = 0.45,
    ) -> Optional[Tuple[str, int, Dict[str, Any], float]]:
        """Find closest known 3D object (current-frame, baseline, or discovered) by 3D geometry."""
        best: Optional[Tuple[str, int, Dict[str, Any], float]] = None
        if frame_known:
            for known_ref, obj, f_pos, f_size in frame_known:
                sim = visual_cosine_sim(visual_emb, obj.get("visual_emb"), emb_model, obj.get("emb_model"))
                if sim is not None and sim < min_visual_sim:
                    continue
                if is_same_3d_object(
                    pos,
                    size,
                    f_pos,
                    f_size,
                    dist_thresh=self.dedup_dist_m,
                    iou_thresh=self.dedup_iou_thresh,
                ):
                    d = float(np.linalg.norm(pos - f_pos))
                    if best is None or d < best[3]:
                        best = ("frame", known_ref, obj, d)
        for pool_name, pool in (("baseline", self.baseline), ("discovered", self.discovered)):
            for known_ref, obj in pool.items():
                if pool_name == "baseline" and displaced_baseline_refs and known_ref in displaced_baseline_refs:
                    continue
                sim = visual_cosine_sim(visual_emb, obj.get("visual_emb"), emb_model, obj.get("emb_model"))
                if sim is not None and sim < min_visual_sim:
                    continue
                if is_same_3d_object(
                    pos,
                    size,
                    obj["xyz"],
                    obj.get("size"),
                    dist_thresh=self.dedup_dist_m,
                    iou_thresh=self.dedup_iou_thresh,
                ):
                    d = float(np.linalg.norm(pos - obj["xyz"]))
                    if best is None or d < best[3]:
                        best = (pool_name, known_ref, obj, d)
        return best

    def _check_dynamic_hazard(
        self,
        brain: Any,
        iid: Optional[int],
        pos: np.ndarray,
        vel: np.ndarray,
        me_pos: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        speed = float(np.linalg.norm(vel))
        if speed < self.hazard_min_speed_mps or iid is None:
            return None

        cur_dist = float(np.linalg.norm(pos - me_pos))
        forecast = brain.last_forecast or {}
        dt = float(getattr(brain, "dt", 0.5))

        future_impact = False
        impact_ttc_s: Optional[float] = None
        for ev in forecast.get("upcoming_events") or []:
            if ev.get("type") == "FUTURE_IMPACT":
                a, b = ev.get("a"), ev.get("b")
                if (a == brain.self_id and b == iid) or (b == brain.self_id and a == iid):
                    future_impact = True
                    t_s = float(ev.get("in_ms", 0.0)) / 1000.0
                    if impact_ttc_s is None or t_s < impact_ttc_s:
                        impact_ttc_s = t_s

        traj = (forecast.get("trajectories") or {}).get(iid)
        min_dist = cur_dist
        best_ttc_s = 0.0
        traj_points: List[List[float]] = []

        if traj is not None and len(traj) > 0:
            arr = np.asarray(traj, dtype=np.float32)
            dists = np.linalg.norm(arr - me_pos[None, :], axis=1)
            best_idx = int(np.argmin(dists))
            min_dist = float(dists[best_idx])
            best_ttc_s = float((best_idx + 1) * dt)
            traj_points = [[round(float(v), 3) for v in pt] for pt in arr]
        else:
            horizon = int(getattr(brain.ctrl.foresight, "horizon", 5))
            pts = [pos + vel * ((k + 1) * dt) for k in range(horizon)]
            dists = [float(np.linalg.norm(p - me_pos)) for p in pts]
            best_idx = int(np.argmin(dists))
            min_dist = dists[best_idx]
            best_ttc_s = float((best_idx + 1) * dt)
            traj_points = [[round(float(v), 3) for v in pt] for pt in pts]

        rel_to_me = me_pos - pos
        closing_speed = float(np.dot(vel, rel_to_me) / (cur_dist + 1e-6))
        is_closing = (closing_speed > 0.10 * self.scene_scale) or (min_dist < cur_dist - 0.05 * self.scene_scale)

        if future_impact or (is_closing and min_dist <= self.hazard_dist_m):
            return {
                "min_dist_m": min_dist,
                "ttc_s": impact_ttc_s if impact_ttc_s is not None else best_ttc_s,
                "future_impact": future_impact,
                "closing_speed_mps": closing_speed,
                "predicted_trajectory": traj_points,
            }
        return None

    def _collect_frame_known(
        self, pulses: Sequence[Any]
    ) -> Tuple[List[Tuple[int, Dict[str, Any], np.ndarray, Optional[np.ndarray]]], Set[int]]:
        frame_known: List[Tuple[int, Dict[str, Any], np.ndarray, Optional[np.ndarray]]] = []
        displaced_baseline_refs: Set[int] = set()
        for idx, p in enumerate(pulses or (), start=1):
            if isinstance(p, dict):
                r = int(p.get("external_ref", idx))
                c = np.asarray(p["local_coords"], dtype=np.float32)
                rs = p.get("size")
                s = np.asarray(rs, dtype=np.float32) if rs is not None else None
            else:
                r = int(p.external_ref)
                c = np.asarray(p.coords, dtype=np.float32)
                he = getattr(p, "half_extents", None)
                s = (2.0 * np.asarray(he, dtype=np.float32)) if he is not None else None
            if r in self.baseline:
                frame_known.append((r, self.baseline[r], c, s))
                if self.geometry_mode != "semantic_2d" and float(np.linalg.norm(c - self.baseline[r]["xyz"])) >= self.displacement_thresh_m:
                    displaced_baseline_refs.add(r)
            elif r in self.discovered:
                frame_known.append((r, self.discovered[r], c, s))
        return frame_known, displaced_baseline_refs

    def _collect_step_candidates(
        self,
        brain: Any,
        pulses: Sequence[Any],
        me_pos: np.ndarray,
        surprises: Dict[Any, Any],
        frame_known: List[Tuple[int, Dict[str, Any], np.ndarray, Optional[np.ndarray]]],
        displaced_baseline_refs: Set[int],
        tick: int,
    ) -> Dict[str, Dict[str, Any]]:
        candidate_map: Dict[str, Dict[str, Any]] = {}
        for idx, p in enumerate(pulses or (), start=1):
            if isinstance(p, dict):
                src_id = int(p.get("source_type_id", 4))
                ref = int(p.get("external_ref", idx))
                pos = np.asarray(p["local_coords"], dtype=np.float32)
                vel = np.asarray(p.get("observed_velocity", [0.0, 0.0, 0.0]), dtype=np.float32)
                label = str(p.get("name") or f"obj_{ref}")
                conf = float(p.get("confidence", 0.9))
                raw_size = p.get("size")
                size = np.asarray(raw_size, dtype=np.float32) if raw_size is not None else None
            else:
                src_id = int(p.source_type_id)
                ref = int(p.external_ref)
                pos = np.asarray(p.coords, dtype=np.float32)
                vel = (
                    np.asarray(p.velocity, dtype=np.float32)
                    if p.velocity is not None
                    else np.zeros(3, dtype=np.float32)
                )
                label = str(p.name or f"obj_{ref}")
                conf = float(p.confidence)
                he = getattr(p, "half_extents", None)
                size = (2.0 * np.asarray(he, dtype=np.float32)) if he is not None else None

            iid = brain.core.ext_refs.get((src_id, ref))
            inst = brain.core.instances.get(iid) if iid is not None else None
            eff_vel = inst.velocity if (inst is not None and float(np.linalg.norm(inst.velocity)) > 1e-3) else vel

            if self.geometry_mode != "semantic_2d":
                hz = self._check_dynamic_hazard(brain, iid, pos, eff_vel, me_pos)
                if hz is not None:
                    key = f"DYNAMIC_HAZARD:{ref}"
                    candidate_map[key] = {
                        "key": key, "kind": "DYNAMIC_HAZARD", "ref": ref, "iid": iid,
                        "label": label, "xyz": pos.tolist(), "vel": eff_vel.tolist(),
                        "conf": conf, **hz,
                    }
                    continue

            anchor = self.baseline.get(ref)
            if anchor is not None:
                anchor["obs_count"] = int(anchor.get("obs_count", 1)) + 1
                if self.geometry_mode != "semantic_2d":
                    shift_m = float(np.linalg.norm(pos - anchor["xyz"]))
                    if shift_m >= self.displacement_thresh_m:
                        key = f"DISPLACED_OBJECT:{ref}"
                        ev_disp: Dict[str, Any] = {
                            "key": key, "kind": "DISPLACED_OBJECT", "ref": ref, "iid": iid,
                            "label": anchor["label"], "from_xyz": anchor["xyz"].tolist(),
                            "to_xyz": pos.tolist(), "shift_m": shift_m,
                            "surprise_sigma": float(surprises.get(iid, 0.0)) if iid is not None else 0.0,
                        }
                        props = self.get_object_properties(ref)
                        if props:
                            ev_disp["properties"] = props
                        candidate_map[key] = ev_disp
            else:
                if self.geometry_mode == "semantic_2d":
                    if ref in self.discovered:
                        self.discovered[ref]["obs_count"] = int(self.discovered[ref].get("obs_count", 1)) + 1
                        continue
                else:
                    match = self._match_known_3d_object(
                        pos, size, frame_known=frame_known, displaced_baseline_refs=displaced_baseline_refs,
                    )
                    if match is not None:
                        pool_name, known_ref, known_obj, match_dist = match
                        if known_ref != ref:
                            alts: List[str] = known_obj.setdefault("alt_labels", [])
                            if label != known_obj["label"] and label not in alts:
                                alts.append(label)
                            known_obj["obs_count"] = int(known_obj.get("obs_count", 1)) + 1
                            self.dedup_merges += 1
                            self.dedup_events.append({
                                "tick": int(tick), "pool": pool_name,
                                "incoming_ref": int(ref), "incoming_label": label,
                                "merged_into_ref": int(known_ref),
                                "canonical_label": str(known_obj["label"]),
                                "dist": round(match_dist, 5),
                            })
                        else:
                            known_obj["obs_count"] = int(known_obj.get("obs_count", 1)) + 1
                        continue

                key = f"NEW_OBJECT:{ref}"
                candidate_map[key] = {
                    "key": key, "kind": "NEW_OBJECT", "ref": ref, "iid": iid,
                    "label": label, "xyz": pos.tolist(),
                    "size": size.tolist() if size is not None else None,
                    "dist_m": float(np.linalg.norm(pos - me_pos)), "conf": conf,
                }
        return candidate_map

    def _confirm_step_events(
        self,
        newly_confirmed_keys: Set[str],
        candidate_map: Dict[str, Dict[str, Any]],
        displaced_baseline_refs: Set[int],
        tick: int,
    ) -> List[Dict[str, Any]]:
        newly_confirmed_events: List[Dict[str, Any]] = []
        for k in sorted(newly_confirmed_keys):
            if k not in candidate_map:
                continue
            ev = candidate_map[k]
            if ev["kind"] == "NEW_OBJECT":
                ev_pos = np.asarray(ev["xyz"], dtype=np.float32)
                ev_size = np.asarray(ev["size"], dtype=np.float32) if ev.get("size") is not None else None
                dup = (
                    None
                    if self.geometry_mode == "semantic_2d"
                    else self._match_known_3d_object(ev_pos, ev_size, displaced_baseline_refs=displaced_baseline_refs)
                )
                if dup is not None and dup[1] != ev["ref"]:
                    pool_name, known_ref, known_obj, match_dist = dup
                    alts = known_obj.setdefault("alt_labels", [])
                    if ev["label"] != known_obj["label"] and ev["label"] not in alts:
                        alts.append(ev["label"])
                    known_obj["obs_count"] = int(known_obj.get("obs_count", 1)) + 1
                    self.dedup_merges += 1
                    self.dedup_events.append({
                        "tick": int(tick), "pool": pool_name,
                        "incoming_ref": int(ev["ref"]), "incoming_label": str(ev["label"]),
                        "merged_into_ref": int(known_ref),
                        "canonical_label": str(known_obj["label"]),
                        "dist": round(match_dist, 5),
                    })
                    continue
                disc_ref = int(ev["ref"])
                disc_props = dict(self._pending_properties.pop(disc_ref, {}))
                self.discovered[disc_ref] = {
                    "ref": disc_ref, "label": str(ev["label"]),
                    "xyz": ev_pos.copy(), "size": ev_size.copy() if ev_size is not None else None,
                    "alt_labels": [], "obs_count": 1, "first_tick": int(tick),
                    "properties": disc_props,
                }
                if disc_props and not ev.get("properties"):
                    ev["properties"] = dict(disc_props)
            if ev["kind"] == "DISPLACED_OBJECT" and self.property_memory is not None:
                self.property_memory.observe_property(
                    obj_id=str(ev["ref"]), cls=str(ev.get("label", "unknown")),
                    key="movable", positive=True, lod="L1", weight=0.95, note="DISPLACED_OBJECT",
                )
            if not ev.get("properties"):
                ev_props = self.get_object_properties(int(ev["ref"]))
                if ev_props:
                    ev["properties"] = ev_props
            newly_confirmed_events.append(ev)
        return newly_confirmed_events

    def observe_step(
        self,
        brain: Any,
        step_out: Dict[str, Any],
        pulses: Sequence[Any],
        tick: int,
    ) -> Dict[str, Any]:
        """Evaluate one RightHemisphere.step() against the familiar baseline."""
        me = brain.core.instances.get(brain.self_id)
        me_pos = me.coords.copy() if me is not None else np.zeros(3, dtype=np.float32)

        surprises = step_out.get("surprises") or {}
        surp_vals = [float(v) for v in surprises.values()]
        raw_max_surp = max(surp_vals) if surp_vals else 0.0
        raw_mean_surp = float(np.mean(surp_vals)) if surp_vals else 0.0

        frame_known, displaced_baseline_refs = self._collect_frame_known(pulses)
        candidate_map = self._collect_step_candidates(
            brain, pulses, me_pos, surprises, frame_known, displaced_baseline_refs, tick
        )
        newly_confirmed_keys, confirmed_active_keys = self.gate.update(tick, set(candidate_map.keys()))
        newly_confirmed_events = self._confirm_step_events(
            newly_confirmed_keys, candidate_map, displaced_baseline_refs, tick
        )
        confirmed_active_events = [candidate_map[k] for k in sorted(confirmed_active_keys) if k in candidate_map]

        llm_delta: Optional[Dict[str, Any]] = None
        if newly_confirmed_events:
            llm_delta = build_llm_delta(
                events=newly_confirmed_events,
                tick=tick,
                observer_xyz=me_pos.tolist(),
                known_scene_objects=len(self.baseline),
            )
            self.llm_calls += 1
            self.emitted_deltas.append(llm_delta)

        return {
            "tick": int(tick),
            "candidates_count": len(candidate_map),
            "candidates": list(candidate_map.values()),
            "confirmed_active_count": len(confirmed_active_events),
            "confirmed_active": confirmed_active_events,
            "newly_confirmed": newly_confirmed_events,
            "llm_triggered": llm_delta is not None,
            "llm_delta": llm_delta,
            "llm_delta_tokens": estimate_tokens(llm_delta) if llm_delta is not None else 0,
            "suppressed_glitches": self.gate.suppressed_glitches,
            "dedup_merges": self.dedup_merges,
            "raw_max_surprise": round(raw_max_surp, 4),
            "raw_mean_surprise": round(raw_mean_surp, 4),
        }

