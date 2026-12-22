#!/usr/bin/env python3
"""run_hvwe_live_video_test.py — Live Mode-1 (Familiar Place) HVWE brain test on real per-frame 3D observations.

Zero class-name or frame-index hardcoding:
  1. First ~25% of frames (anchor window) builds the familiar 3D baseline map via
     median clustering and auto-calibrates FamiliarSceneMonitor from observed 3D noise.
  2. Remaining frames replay raw per-frame 3D observations through generic 1-to-1
     online data association -> RightHemisphere.step() -> FamiliarSceneMonitor (2-of-3 PersistenceGate).
  3. Saves honest JSON metrics + 2-panel diagnostic figure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(THIS_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from hvwe.anomaly_gate import FamiliarSceneMonitor, deduplicate_objects_3d, estimate_tokens
from hvwe.sdk import RightHemisphere, SensoryPulse


def _median_vec(vecs: Sequence[Sequence[float]]) -> List[float]:
    arr = np.asarray(vecs, dtype=np.float32)
    return [float(x) for x in np.median(arr, axis=0)]


def build_anchor_baseline(
    observations: Sequence[Dict[str, Any]],
    anchor_frames: int,
    merge_radius: float,
    min_obs: int = 2,
) -> Tuple[List[Dict[str, Any]], List[float]]:
    """Cluster observations inside [0, anchor_frames) into median 3D baseline anchors."""
    win_obs = [o for o in observations if int(o["frame_idx"]) < anchor_frames]
    cluster_r = 1.5 * float(merge_radius)
    clusters: List[Dict[str, Any]] = []

    for o in win_obs:
        pos = np.asarray(o["center"], dtype=np.float32)
        best_cl: Optional[Dict[str, Any]] = None
        best_d = float("inf")
        for cl in clusters:
            if cl["label"] != o["label"]:
                continue
            d = float(np.linalg.norm(pos - np.asarray(cl["xyz"], dtype=np.float32)))
            if d <= cluster_r and d < best_d:
                best_cl = cl
                best_d = d
        if best_cl is not None:
            best_cl["obs"].append(o)
            best_cl["xyz"] = _median_vec([x["center"] for x in best_cl["obs"]])
            best_cl["size"] = _median_vec([x["size"] for x in best_cl["obs"]])
        else:
            clusters.append({
                "label": str(o["label"]),
                "obs": [o],
                "xyz": [float(v) for v in o["center"]],
                "size": [float(v) for v in o["size"]],
            })

    anchors: List[Dict[str, Any]] = []
    residuals: List[float] = []
    next_id = 1
    for cl in clusters:
        if len(cl["obs"]) < min_obs:
            continue
        anchor_xyz = np.asarray(cl["xyz"], dtype=np.float32)
        obs_res = [
            float(np.linalg.norm(np.asarray(x["center"], dtype=np.float32) - anchor_xyz))
            for x in cl["obs"]
        ]
        residuals.extend(obs_res)
        anchors.append({
            "id": next_id,
            "label": cl["label"],
            "xyz": [round(float(v), 5) for v in cl["xyz"]],
            "size": [round(float(v), 5) for v in cl["size"]],
            "n_obs": len(cl["obs"]),
            "med_residual": round(float(np.median(obs_res)), 5),
            "max_residual": round(float(np.max(obs_res)), 5),
        })
        next_id += 1

    anchors = deduplicate_objects_3d(anchors, dist_thresh=max(merge_radius, 0.01), iou_thresh=0.25)
    return anchors, residuals


class OnlineDetectionAssociator:
    """Generic 1-to-1 same-label nearest-neighbor associator for raw per-frame 3D detections."""

    def __init__(
        self,
        anchors: Sequence[Dict[str, Any]],
        scene_extent: float,
        anchor_assoc_ratio: float = 0.40,
        new_track_ratio: float = 0.25,
        track_ttl_frames: int = 4,
    ) -> None:
        self.anchors = {int(a["id"]): a for a in anchors}
        self.max_anchor_dist = float(anchor_assoc_ratio) * float(scene_extent)
        self.max_new_track_dist = float(new_track_ratio) * float(scene_extent)
        self.track_ttl_frames = int(track_ttl_frames)
        self._next_new_ref = 1001
        # ref -> {"label": str, "xyz": np.ndarray, "last_frame": int, "last_t": float}
        self._new_tracks: Dict[int, Dict[str, Any]] = {}
        # ref -> (last_frame, last_t, last_xyz) for finite-difference velocity
        self._last_seen: Dict[int, Tuple[int, float, np.ndarray]] = {}

    def associate(
        self,
        frame_idx: int,
        t_sec: float,
        detections: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return list of detections enriched with stable external_ref and velocity."""
        # Prune stale new tracks
        stale = [
            ref for ref, tr in self._new_tracks.items()
            if (frame_idx - tr["last_frame"]) > self.track_ttl_frames
        ]
        for ref in stale:
            self._new_tracks.pop(ref, None)

        det_pos = [np.asarray(d["center"], dtype=np.float32) for d in detections]
        assigned_ref: Dict[int, int] = {}
        used_anchors: set[int] = set()

        # Pass 1: 1-to-1 greedy nearest-neighbor to baseline anchors of same label
        pairs: List[Tuple[float, int, int]] = []
        for i, d in enumerate(detections):
            lbl = str(d["label"])
            for aid, anc in self.anchors.items():
                if anc["label"] != lbl and lbl not in (anc.get("alt_labels") or ()):
                    continue
                dist = float(np.linalg.norm(det_pos[i] - np.asarray(anc["xyz"], dtype=np.float32)))
                if dist <= self.max_anchor_dist:
                    pairs.append((dist, i, aid))
        pairs.sort(key=lambda x: x[0])
        for dist, i, aid in pairs:
            if i in assigned_ref or aid in used_anchors:
                continue
            assigned_ref[i] = aid
            used_anchors.add(aid)

        # Pass 2: unmatched detections -> active new-object tracks of same label
        used_tracks: set[int] = set()
        tpairs: List[Tuple[float, int, int]] = []
        for i, d in enumerate(detections):
            if i in assigned_ref:
                continue
            lbl = str(d["label"])
            for tid, tr in self._new_tracks.items():
                if tr["label"] != lbl:
                    continue
                dist = float(np.linalg.norm(det_pos[i] - tr["xyz"]))
                if dist <= self.max_new_track_dist:
                    tpairs.append((dist, i, tid))
        tpairs.sort(key=lambda x: x[0])
        for dist, i, tid in tpairs:
            if i in assigned_ref or tid in used_tracks:
                continue
            assigned_ref[i] = tid
            used_tracks.add(tid)
            self._new_tracks[tid]["xyz"] = det_pos[i].copy()
            self._new_tracks[tid]["last_frame"] = frame_idx
            self._new_tracks[tid]["last_t"] = t_sec

        # Pass 3: spawn new track IDs for remaining unmatched detections
        for i, d in enumerate(detections):
            if i in assigned_ref:
                continue
            tid = self._next_new_ref
            self._next_new_ref += 1
            assigned_ref[i] = tid
            self._new_tracks[tid] = {
                "label": str(d["label"]),
                "xyz": det_pos[i].copy(),
                "last_frame": frame_idx,
                "last_t": t_sec,
            }

        enriched: List[Dict[str, Any]] = []
        for i, d in enumerate(detections):
            ref = assigned_ref[i]
            pos = det_pos[i]
            vel = np.zeros(3, dtype=np.float32)
            prev = self._last_seen.get(ref)
            if prev is not None:
                prev_f, prev_t, prev_pos = prev
                dt_seen = t_sec - prev_t
                if 0 < (frame_idx - prev_f) <= 2 and dt_seen > 1e-3:
                    vel = (pos - prev_pos) / float(dt_seen)
            self._last_seen[ref] = (frame_idx, t_sec, pos.copy())
            enriched.append({
                "ref": ref,
                "label": str(d["label"]),
                "conf": float(d.get("conf", 0.5)),
                "center": pos,
                "size": np.asarray(d.get("size", [0.1, 0.1, 0.1]), dtype=np.float32),
                "velocity": vel,
            })

        return enriched


def run_live_video_test(
    scene_graph_path: str,
    out_json_path: str,
    out_png_path: str,
    anchor_ratio: float = 0.25,
    confirm_k: int = 2,
    window_m: int = 3,
    cooldown_ticks: int = 12,
) -> Dict[str, Any]:
    with open(scene_graph_path, "r", encoding="utf-8") as f:
        sg = json.load(f)

    stats = sg.get("stats") or {}
    n_frames = int(stats.get("n_frames") or len(sg.get("timestamps_s") or []))
    timestamps = [float(t) for t in (sg.get("frame_timestamps_sec") or sg.get("timestamps_s") or [])]
    cam_xyz = [np.asarray(c, dtype=np.float32) for c in (sg.get("camera_centers_xyz") or [])]
    observations = sg.get("observations") or []
    scene_extent = float(stats.get("scene_extent", 1.2))
    merge_radius = float(stats.get("merge_radius", 0.08 * scene_extent))
    fps = float(sg.get("fps") or (1.0 / max(1e-3, (timestamps[1] - timestamps[0]) if len(timestamps) > 1 else 0.5)))
    dt = 1.0 / fps

    anchor_frames = max(6, min(n_frames // 2, int(round(anchor_ratio * n_frames))))
    anchors, residuals = build_anchor_baseline(
        observations=observations,
        anchor_frames=anchor_frames,
        merge_radius=merge_radius,
        min_obs=2,
    )

    # Scale-aware & noise-calibrated monitor (zero hardcoded class names)
    monitor = FamiliarSceneMonitor.from_scene_extent(
        scene_extent=scene_extent,
        reference_extent_m=4.0,
        confirm_k=confirm_k,
        window_m=window_m,
        cooldown_ticks=cooldown_ticks,
    )
    calibration = monitor.calibrate_from_residuals(
        residuals=residuals,
        scene_extent=scene_extent,
        noise_quantile=0.90,
        noise_mult=2.5,
        extent_ratio=0.16,
    )
    monitor.load_baseline(anchors)

    # Initialize RightHemisphere
    brain = RightHemisphere(dt=dt)
    associator = OnlineDetectionAssociator(anchors=anchors, scene_extent=scene_extent)

    obs_by_frame: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(n_frames)}
    for o in observations:
        fi = int(o["frame_idx"])
        if 0 <= fi < n_frames:
            obs_by_frame[fi].append(o)

    step_times_ms: List[float] = []
    predict_times_ms: List[float] = []
    per_frame_log: List[Dict[str, Any]] = []
    llm_events_log: List[Dict[str, Any]] = []
    anchor_shift_series: Dict[int, List[Tuple[float, float]]] = {a["id"]: [] for a in anchors}
    anchor_pos_history: Dict[int, List[Tuple[int, float, List[float]]]] = {a["id"]: [] for a in anchors}

    for f in range(n_frames):
        t_sec = timestamps[f] if f < len(timestamps) else f * dt
        if f < len(cam_xyz) and brain.self_id in brain.core.instances:
            brain.core.instances[brain.self_id].coords = cam_xyz[f].copy()

        raw_dets = obs_by_frame[f]
        enriched = associator.associate(frame_idx=f, t_sec=t_sec, detections=raw_dets)

        pulses = [
            SensoryPulse(
                source_type_id=4,
                external_ref=e["ref"],
                coords=e["center"],
                velocity=e["velocity"],
                half_extents=0.5 * e["size"],
                name=e["label"],
                confidence=e["conf"],
                timestamp=t_sec,
            )
            for e in enriched
        ]

        t0 = time.perf_counter()
        step_out = brain.step(pulses)
        t1 = time.perf_counter()
        step_ms = (t1 - t0) * 1000.0
        step_times_ms.append(step_ms)

        tp0 = time.perf_counter()
        _ = brain.ctrl.foresight.predict_horizon(tick=f)
        tp1 = time.perf_counter()
        pred_ms = (tp1 - tp0) * 1000.0
        predict_times_ms.append(pred_ms)

        # Track per-anchor geometric shifts for plotting & diagnostics
        frame_shifts: Dict[int, float] = {}
        for e in enriched:
            ref = e["ref"]
            if ref in monitor.baseline:
                anc_xyz = monitor.baseline[ref]["xyz"]
                sh = float(np.linalg.norm(e["center"] - anc_xyz))
                frame_shifts[ref] = sh
                anchor_shift_series[ref].append((t_sec, sh))
                anchor_pos_history[ref].append((f, t_sec, [round(float(v), 4) for v in e["center"]]))

        if f < anchor_frames:
            # Calibration / habituation window
            per_frame_log.append({
                "frame_idx": f,
                "time_s": round(t_sec, 3),
                "phase": "anchor_window",
                "n_obs": len(enriched),
                "max_anchor_shift": round(max(frame_shifts.values()), 4) if frame_shifts else 0.0,
                "llm_triggered": False,
                "step_ms": round(step_ms, 3),
                "predict_ms": round(pred_ms, 3),
            })
            continue

        mon_out = monitor.observe_step(brain, step_out, pulses, tick=f)
        if mon_out["llm_triggered"]:
            llm_events_log.append({
                "frame_idx": f,
                "time_s": round(t_sec, 3),
                "tokens": mon_out["llm_delta_tokens"],
                "delta": mon_out["llm_delta"],
                "raw_events": [
                    {
                        "kind": ev["kind"],
                        "ref": ev["ref"],
                        "label": ev["label"],
                        "shift_m": round(float(ev.get("shift_m", 0.0)), 4) if "shift_m" in ev else None,
                    }
                    for ev in mon_out["newly_confirmed"]
                ],
            })

        per_frame_log.append({
            "frame_idx": f,
            "time_s": round(t_sec, 3),
            "phase": "live_monitor",
            "n_obs": len(enriched),
            "max_anchor_shift": round(max(frame_shifts.values()), 4) if frame_shifts else 0.0,
            "anchor_shifts": {str(k): round(v, 4) for k, v in frame_shifts.items()},
            "candidates": [
                {"kind": c["kind"], "ref": c["ref"], "label": c["label"]}
                for c in mon_out["candidates"]
            ],
            "newly_confirmed": [
                {"kind": c["kind"], "ref": c["ref"], "label": c["label"]}
                for c in mon_out["newly_confirmed"]
            ],
            "llm_triggered": bool(mon_out["llm_triggered"]),
            "llm_delta_tokens": int(mon_out["llm_delta_tokens"]),
            "raw_mean_surprise": mon_out["raw_mean_surprise"],
            "step_ms": round(step_ms, 3),
            "predict_ms": round(pred_ms, 3),
        })

    # Token comparison vs resending full 3D scene graph (objects only, and full JSON)
    full_objects_tokens = estimate_tokens({"objects": sg.get("objects", [])})
    full_sg_tokens = estimate_tokens({
        "stats": stats,
        "objects": sg.get("objects", []),
        "camera_centers_xyz": sg.get("camera_centers_xyz", []),
    })
    delta_tokens_list = [e["tokens"] for e in llm_events_log]
    mean_delta_tokens = float(np.mean(delta_tokens_list)) if delta_tokens_list else 0.0
    total_delta_tokens = int(sum(delta_tokens_list))
    naive_30frames_objects_tokens = full_objects_tokens * (n_frames - anchor_frames)

    report: Dict[str, Any] = {
        "video": stats.get("video_path"),
        "scene_graph_path": scene_graph_path,
        "n_frames": n_frames,
        "duration_s": round(float(stats.get("video_duration_s", timestamps[-1] if timestamps else 0.0)), 2),
        "fps": round(fps, 2),
        "raw_observations": len(observations),
        "scene_extent": round(scene_extent, 4),
        "merge_radius": round(merge_radius, 4),
        "anchor_window_frames": anchor_frames,
        "anchor_window_end_s": round(timestamps[anchor_frames - 1], 2) if anchor_frames <= len(timestamps) else 0.0,
        "baseline_anchors": anchors,
        "calibration": {
            "scene_scale": round(monitor.scene_scale, 4),
            **calibration,
            "hazard_dist_vggt": round(monitor.hazard_dist_m, 4),
            "hazard_min_speed_vggt_per_s": round(monitor.hazard_min_speed_mps, 4),
        },
        "timing_ms": {
            "step_median_ms": round(float(np.median(step_times_ms)), 3),
            "step_mean_ms": round(float(np.mean(step_times_ms)), 3),
            "predict_horizon_median_ms": round(float(np.median(predict_times_ms)), 3),
            "predict_horizon_mean_ms": round(float(np.mean(predict_times_ms)), 3),
        },
        "llm_summary": {
            "total_frames": n_frames,
            "monitored_frames": n_frames - anchor_frames,
            "llm_calls": monitor.llm_calls,
            "suppressed_glitches": monitor.gate.suppressed_glitches,
            "events": llm_events_log,
        },
        "tokens": {
            "full_scene_objects_tokens_per_frame": full_objects_tokens,
            "full_scene_graph_tokens": full_sg_tokens,
            "naive_live_replay_tokens": naive_30frames_objects_tokens,
            "total_delta_tokens": total_delta_tokens,
            "mean_delta_tokens": round(mean_delta_tokens, 1),
            "delta_tokens_per_call": delta_tokens_list,
            "compression_per_call_vs_objects_x": round(full_objects_tokens / mean_delta_tokens, 1) if mean_delta_tokens > 0 else 0.0,
            "compression_per_call_vs_full_sg_x": round(full_sg_tokens / mean_delta_tokens, 1) if mean_delta_tokens > 0 else 0.0,
            "total_stream_compression_x": round(naive_30frames_objects_tokens / total_delta_tokens, 1) if total_delta_tokens > 0 else 0.0,
        },
        "per_frame": per_frame_log,
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    _render_plot(
        out_png_path=out_png_path,
        report=report,
        anchors=anchors,
        anchor_shift_series=anchor_shift_series,
        anchor_pos_history=anchor_pos_history,
        cam_xyz=cam_xyz,
        llm_events_log=llm_events_log,
        thresh=monitor.displacement_thresh_m,
    )
    return report


def _render_plot(
    out_png_path: str,
    report: Dict[str, Any],
    anchors: Sequence[Dict[str, Any]],
    anchor_shift_series: Dict[int, List[Tuple[float, float]]],
    anchor_pos_history: Dict[int, List[Tuple[int, float, List[float]]]],
    cam_xyz: Sequence[np.ndarray],
    llm_events_log: Sequence[Dict[str, Any]],
    thresh: float,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.6), dpi=160)
    fig.patch.set_facecolor("white")

    displaced_refs: Dict[int, Dict[str, Any]] = {}
    new_obj_events: List[Dict[str, Any]] = []
    for ev_wrap in llm_events_log:
        for d in ev_wrap["delta"]["deltas"]:
            if d["kind"] == "DISPLACED_OBJECT":
                displaced_refs[int(d["ref"])] = {
                    **d,
                    "frame_idx": ev_wrap["frame_idx"],
                    "time_s": ev_wrap["time_s"],
                }
            elif d["kind"] == "NEW_OBJECT":
                new_obj_events.append({
                    **d,
                    "frame_idx": ev_wrap["frame_idx"],
                    "time_s": ev_wrap["time_s"],
                })

    # === Left panel: Per-frame 3D displacement of baseline anchors + LLM triggers ===
    anchor_end_s = report["anchor_window_end_s"]
    ax1.axvspan(0.0, anchor_end_s, color="#E8F1FA", alpha=0.85, label=f"Anchor window (f=0..{report['anchor_window_frames']-1})")

    muted_colors = ["#7F8C8D", "#95A5A6", "#5D6D7E", "#85929E", "#ABB2B9", "#616A6B", "#99A3A4"]
    color_idx = 0
    for a in anchors:
        aid = a["id"]
        pts = anchor_shift_series.get(aid) or []
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if aid in displaced_refs:
            ax1.plot(
                xs, ys, "-o", color="#D9381E", lw=2.8, ms=5.2, zorder=6,
                label=f"#{aid} {a['label']} (DISPLACED)",
            )
        else:
            c = muted_colors[color_idx % len(muted_colors)]
            color_idx += 1
            ax1.plot(
                xs, ys, "-", color=c, lw=1.15, alpha=0.72, zorder=2,
                label=f"#{aid} {a['label']}" if color_idx == 1 else None,
            )
    # Add a single clean legend entry for remaining static anchors
    ax1.plot([], [], "-", color="#7F8C8D", lw=1.15, alpha=0.72, label=f"Other static anchors ({max(0, len(anchors) - len(displaced_refs) - 1)})")

    ax1.axhline(
        thresh, color="#B71C1C", ls="--", lw=1.6, zorder=4,
        label=f"Auto-calibrated thresh = {thresh:.3f}",
    )

    y_max_data = max([thresh * 1.5] + [p[1] for pts in anchor_shift_series.values() for p in pts])
    y_top = y_max_data * 1.24
    ax1.set_ylim(0, y_top)
    ax1.set_xlim(-0.3, report["duration_s"] + 0.6)

    # Numbered vertical markers on the right (no overlapping text!) + clean summary box in open upper-left
    summary_lines = ["Confirmed LLM deltas (2-of-3 gate):"]
    for idx, ev_wrap in enumerate(llm_events_log, start=1):
        t_s = ev_wrap["time_s"]
        kinds = [d["kind"] for d in ev_wrap["delta"]["deltas"]]
        is_disp = "DISPLACED_OBJECT" in kinds
        vc = "#D9381E" if is_disp else "#E67E22"
        ax1.axvline(t_s, color=vc, ls=":", lw=1.7, alpha=0.9, zorder=3)
        badge_y = y_top * (0.94 if (idx % 2 == 1) else 0.85)
        ax1.text(
            t_s, badge_y, f"#{idx}",
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color="white" if is_disp else "#7E3F00",
            bbox=dict(boxstyle="circle,pad=0.22", fc="#D9381E" if is_disp else "#FAD7A0", ec=vc, lw=1.0),
            zorder=8,
        )
        desc = ", ".join(f"{d['kind'].split('_')[0]}: {d['label']}" for d in ev_wrap["delta"]["deltas"])
        mark = "  <-- TARGET" if is_disp else ""
        summary_lines.append(f"  #{idx} @ {t_s:4.1f}s (f={ev_wrap['frame_idx']:2d}): {desc} [{ev_wrap['tokens']} tok]{mark}")

    # Annotate suppressed 1-frame spike if any static anchor spiked above threshold
    for a in anchors:
        aid = a["id"]
        if aid in displaced_refs:
            continue
        pts = anchor_shift_series.get(aid) or []
        spikes = [p for p in pts if p[1] > thresh]
        if spikes:
            sx, sy = max(spikes, key=lambda p: p[1])
            ax1.annotate(
                "1-frame glitch\n(suppressed)",
                xy=(sx, sy),
                xytext=(sx - 2.3, min(y_top * 0.77, sy + 0.02)),
                fontsize=7.8, color="#566573",
                arrowprops=dict(arrowstyle="->", color="#7F8C8D", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.2", fc="#F4F6F7", ec="#BDC3C7", lw=0.7),
                zorder=7,
            )
            break

    ax1.text(
        0.02, 0.73, "\n".join(summary_lines),
        transform=ax1.transAxes, ha="left", va="top",
        fontsize=8.0, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", fc="#FFFDF7", ec="#D5D8DC", lw=0.9, alpha=0.95),
        zorder=9,
    )

    ax1.set_title(
        f"Live HVWE Mode-1 Replay — IMG_0238.MOV (30 frames, {report['duration_s']}s)\n"
        f"LLM calls: {report['llm_summary']['llm_calls']} | Suppressed glitches: {report['llm_summary']['suppressed_glitches']} | "
        f"step()={report['timing_ms']['step_median_ms']:.2f} ms, predict()={report['timing_ms']['predict_horizon_median_ms']:.2f} ms",
        pad=10,
    )
    ax1.set_xlabel("Video time (s)")
    ax1.set_ylabel("3D shift from baseline anchor (VGGT units)")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95)

    # === Right panel: 2D Top-View (X-Z) of room + camera + moved object + new objects ===
    if cam_xyz:
        cx = [float(c[0]) for c in cam_xyz]
        cz = [float(c[2]) for c in cam_xyz]
        ax2.plot(cx, cz, "-o", color="#2980B9", lw=1.6, ms=3.0, alpha=0.82, label="Camera trajectory")
        ax2.scatter([cx[0]], [cz[0]], s=85, color="#27AE60", edgecolors="black", zorder=6, label="Cam start (0s)")
        ax2.scatter([cx[-1]], [cz[-1]], s=85, color="#F1C40F", edgecolors="black", zorder=6, label=f"Cam end ({report['duration_s']}s)")

    # Plot baseline anchors with automatic anti-overlap offsets for co-located anchors
    placed_anchor_pts: List[Tuple[float, float]] = []
    for a in anchors:
        aid = a["id"]
        ax_x, ax_z = a["xyz"][0], a["xyz"][2]
        if aid in displaced_refs:
            ax2.scatter([ax_x], [ax_z], s=140, marker="s", color="#E74C3C", alpha=0.42, edgecolors="#922B21", lw=1.5, zorder=5)
            ax2.text(ax_x - 0.02, ax_z - 0.045, f"#{aid} {a['label']}\n(anchor)", ha="center", va="top", fontsize=8.3, color="#922B21", fontweight="bold")
            hist = anchor_pos_history.get(aid) or []
            if hist:
                hx = [h[2][0] for h in hist]
                hz = [h[2][2] for h in hist]
                ax2.scatter(hx, hz, s=18, color="#E74C3C", alpha=0.32, zorder=4)
            d_ev = displaced_refs[aid]
            nx, nz = d_ev["to"][0], d_ev["to"][2]
            ax2.scatter([nx], [nz], s=165, marker="s", color="#D9381E", edgecolors="black", lw=1.5, zorder=7, label=f"Confirmed move: #{aid} {a['label']}")
            ax2.annotate(
                "",
                xy=(nx, nz),
                xytext=(ax_x, ax_z),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#D9381E", lw=2.5),
                zorder=6,
            )
            ax2.text(
                (ax_x + nx) / 2.0,
                (ax_z + nz) / 2.0 - 0.075,
                f"shift = {d_ev['shift_m']:.2f} VGGT\n(@ t={d_ev['time_s']:.1f}s)",
                ha="center", va="top", fontsize=8.3, fontweight="bold", color="#922B21",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FDEDEC", ec="#D9381E", lw=0.8),
                zorder=8,
            )
        else:
            ax2.scatter([ax_x], [ax_z], s=72, color="#5D6D7E", edgecolors="white", lw=0.8, zorder=4)
            close_count = sum(1 for px, pz in placed_anchor_pts if np.hypot(ax_x - px, ax_z - pz) < 0.08)
            dy = 0.025 if close_count == 0 else -0.042
            va = "bottom" if close_count == 0 else "top"
            ax2.text(ax_x, ax_z + dy, f"#{aid} {a['label']}", ha="center", va=va, fontsize=7.8, color="#2C3E50")
            placed_anchor_pts.append((ax_x, ax_z))

    # Plot confirmed NEW_OBJECT events with clean staggered leader callouts
    right_stack = 0
    for idx, nev in enumerate(new_obj_events):
        nx, nz = nev["xyz"][0], nev["xyz"][2]
        ax2.scatter(
            [nx], [nz], s=115, marker="^", color="#F39C12", edgecolors="black", lw=1.0, zorder=6,
            label="Confirmed NEW_OBJECT" if idx == 0 else None,
        )
        if nx > 0.05:
            # Right wall cluster: fan out labels cleanly to the right/above
            tx = 0.34
            ty = 0.44 + 0.13 * right_stack
            right_stack += 1
            ax2.annotate(
                f"NEW: {nev['label']}\n({nev['time_s']:.1f}s)",
                xy=(nx, nz),
                xytext=(tx, ty),
                ha="left", va="center", fontsize=7.8, color="#935116",
                arrowprops=dict(arrowstyle="->", color="#E67E22", lw=0.9),
                bbox=dict(boxstyle="round,pad=0.18", fc="#FEF5E7", ec="#E67E22", lw=0.7),
                zorder=8,
            )
        else:
            ax2.annotate(
                f"NEW: {nev['label']} ({nev['time_s']:.1f}s)",
                xy=(nx, nz),
                xytext=(nx + 0.03, nz + 0.08),
                ha="center", va="bottom", fontsize=7.8, color="#935116",
                arrowprops=dict(arrowstyle="->", color="#E67E22", lw=0.9),
                bbox=dict(boxstyle="round,pad=0.18", fc="#FEF5E7", ec="#E67E22", lw=0.7),
                zorder=8,
            )

    ax2.set_xlim(-0.92, 0.62)
    ax2.set_ylim(-0.22, 0.96)
    ax2.set_title(
        f"2D Top-View (X–Z) — Real StreamVGGT Room Map (extent={report['scene_extent']:.2f})\n"
        f"Mean LLM delta: {report['tokens']['mean_delta_tokens']:.0f} tok vs {report['tokens']['full_scene_objects_tokens_per_frame']} tok/frame "
        f"({report['tokens']['total_stream_compression_x']:.1f}x stream compression)",
        pad=10,
    )
    ax2.set_xlabel("X (VGGT units)")
    ax2.set_ylabel("Z (VGGT units)")
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(out_png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    ap = argparse.ArgumentParser(description="Live Mode-1 HVWE brain test on per-frame 3D observations.")
    ap.add_argument(
        "--scene-graph",
        default=os.path.join(THIS_DIR, "scene_out_0238", "scene_graph.json"),
    )
    ap.add_argument(
        "--out-json",
        default=os.path.join(THIS_DIR, "brain_live_0238.json"),
    )
    ap.add_argument(
        "--out-png",
        default=os.path.join(THIS_DIR, "brain_live_0238.png"),
    )
    ap.add_argument("--anchor-ratio", type=float, default=0.25)
    args = ap.parse_args()

    rep = run_live_video_test(
        scene_graph_path=args.scene_graph,
        out_json_path=args.out_json,
        out_png_path=args.out_png,
        anchor_ratio=args.anchor_ratio,
    )
    print(json.dumps({
        "n_frames": rep["n_frames"],
        "anchor_window_frames": rep["anchor_window_frames"],
        "baseline_anchors": len(rep["baseline_anchors"]),
        "calibration": rep["calibration"],
        "timing_ms": rep["timing_ms"],
        "llm_summary": rep["llm_summary"],
        "tokens": rep["tokens"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
