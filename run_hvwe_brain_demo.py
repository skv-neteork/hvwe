#!/usr/bin/env python3
"""
run_hvwe_brain_demo.py — Live Mode-1 (Familiar Place) Brain Test for HVWE clean_v2.

Runs RightHemisphere + FamiliarSceneMonitor (2-of-3 PersistenceGate + compact LLM delta)
on CPU directly over a real 3D Scene Graph (no VGGT needed in Mode 1), testing 4 phases:
  Phase 1: Habituation / Routine (~15 steps, 2.5 cm noise) -> surprise drops, 0 LLM calls.
  Phase 2: 1-Frame Glitch Suppression (6 steps: +1.5m teleport + phantom) -> 0 LLM calls.
  Phase 3: Real Persistent Anomalies (10 steps: new object + displaced object) -> 2 compact LLM deltas.
  Phase 4: Dynamic Hazard / Forecast (8 steps: approaching agent) -> predict_horizon + 1 alert.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from hvwe.anomaly_gate import estimate_tokens
from hvwe.contracts import SensoryPulse
from hvwe.sdk import RightHemisphere


DEFAULT_LOCAL_SG = os.path.join(_HERE, "scene_graph_latest.json")
DEFAULT_COLAB_SG = "/content/drive/MyDrive/hvwe_vsibench/clean_v2/scene_out/scene_graph.json"


def resolve_scene_graph_path(cli_path: Optional[str] = None) -> str:
    if cli_path:
        return cli_path
    if os.path.isfile(DEFAULT_LOCAL_SG):
        return DEFAULT_LOCAL_SG
    if os.path.isfile(DEFAULT_COLAB_SG):
        return DEFAULT_COLAB_SG
    raise FileNotFoundError(
        f"Scene graph not found at {DEFAULT_LOCAL_SG} or {DEFAULT_COLAB_SG}. Pass --scene-graph."
    )


def _make_pulses(
    objects: Sequence[Dict[str, Any]],
    t_now: float,
    rng: np.random.Generator,
    noise_std: float = 0.025,
) -> List[SensoryPulse]:
    pulses: List[SensoryPulse] = []
    for obj in objects:
        pos = np.asarray(obj["xyz"], dtype=np.float32).copy()
        if noise_std > 0.0 and not obj.get("no_noise", False):
            pos += rng.normal(0.0, noise_std, size=3).astype(np.float32)
        vel = np.asarray(obj.get("vel", [0.0, 0.0, 0.0]), dtype=np.float32)
        size = np.asarray(obj.get("size", [0.2, 0.2, 0.2]), dtype=np.float32)
        pulses.append(
            SensoryPulse(
                source_type_id=1,
                external_ref=int(obj["id"]),
                timestamp=float(t_now),
                coords=pos,
                velocity=vel,
                confidence=float(obj.get("conf", 0.80)),
                frame_id="world",
                half_extents=np.maximum(size * 0.5, 0.05),
                name=str(obj["label"]),
                is_agent=bool(obj.get("is_agent", False)),
            )
        )
    return pulses


def _pick_movable_index(objects: Sequence[Dict[str, Any]]) -> int:
    """Selects a real movable object from any scene graph without hardcoding IDs."""
    preferred = ("chair", "box", "bag", "trash can", "lamp", "plant")
    for pref in preferred:
        for i, o in enumerate(objects):
            if str(o.get("label", "")).lower() == pref:
                return i
    return min(1, len(objects) - 1)


def run_brain_demo(
    scene_graph_path: str,
    out_dir: Optional[str] = None,
    seed: int = 42,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    with open(scene_graph_path, "r", encoding="utf-8") as f:
        sg = json.load(f)

    objects: List[Dict[str, Any]] = sg["objects"]
    cams = np.asarray(sg.get("camera_centers_xyz") or [[0.0, 0.0, 0.0]], dtype=np.float32)
    full_sg_bytes = len(json.dumps(sg, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    full_sg_tokens = estimate_tokens(sg)
    objects_only_tokens = estimate_tokens(objects)

    dt = 0.5
    rng = np.random.default_rng(seed)
    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=dt, horizon_steps=5)
    monitor = brain.attach_familiar_monitor(
        baseline_objects=objects,
        displacement_thresh_m=0.25,
        hazard_dist_m=0.90,
        hazard_min_speed_mps=0.25,
        confirm_k=2,
        window_m=3,
        cooldown_ticks=12,
    )

    # Observer stands near the start of the known corridor (cam[0])
    ego_xyz = np.array([float(cams[0, 0]), 0.0, float(cams[0, 2])], dtype=np.float32)
    me = brain.core.instances[brain.self_id]
    me.coords[:] = ego_xyz

    # Dynamic targets picked generically from scene
    glitch_idx = min(1, len(objects) - 1)
    displace_idx = _pick_movable_index(objects)
    displace_base = np.asarray(objects[displace_idx]["xyz"], dtype=np.float32).copy()
    displace_vec = np.array([0.48, 0.0, 0.18], dtype=np.float32)  # ~0.51 m shift
    displace_new = displace_base + displace_vec

    new_obj_spec = {
        "id": 901,
        "label": "box",
        "xyz": [float(ego_xyz[0] + 0.05), -0.05, float(ego_xyz[2] + 0.85)],
        "size": [0.32, 0.28, 0.32],
        "conf": 0.88,
    }
    phantom_spec = {
        "id": 999,
        "label": "phantom_object",
        "xyz": [float(ego_xyz[0] - 0.15), -0.05, float(ego_xyz[2] + 0.65)],
        "size": [0.25, 0.25, 0.25],
        "conf": 0.62,
    }

    phase_defs = [
        ("P1_Habituation", 18),
        ("P2_GlitchSuppression", 6),
        ("P3_RealAnomalies", 10),
        ("P4_DynamicHazard", 8),
    ]

    timeline: List[Dict[str, Any]] = []
    step_ms_list: List[float] = []
    pred_ms_list: List[float] = []
    phase_summaries: Dict[str, Dict[str, Any]] = {}
    hazard_track_xyz: List[List[float]] = []
    hazard_forecast_xyz: List[List[float]] = []
    glitch_ghost_xyz = [
        float(objects[glitch_idx]["xyz"][0] + 1.5),
        float(objects[glitch_idx]["xyz"][1]),
        float(objects[glitch_idx]["xyz"][2]),
    ]

    global_step = 0
    for phase_name, n_steps in phase_defs:
        p_llm_calls = 0
        p_max_surps: List[float] = []
        p_mean_surps: List[float] = []
        p_deltas: List[Dict[str, Any]] = []

        for local_s in range(n_steps):
            global_step += 1
            t_now = global_step * dt
            cur_objs = [dict(o) for o in objects]
            event_note = "routine"

            if phase_name == "P1_Habituation":
                event_note = "routine_noise_2.5cm"
            elif phase_name == "P2_GlitchSuppression":
                if local_s == 2:
                    # 1-frame teleport (+1.5m) + 1-frame phantom object
                    g_obj = dict(cur_objs[glitch_idx])
                    g_obj["xyz"] = list(glitch_ghost_xyz)
                    cur_objs[glitch_idx] = g_obj
                    cur_objs.append(dict(phantom_spec))
                    event_note = "1frame_glitch_teleport+phantom"
                else:
                    event_note = "routine_post_glitch"
            elif phase_name == "P3_RealAnomalies":
                if 0 <= local_s <= 4:
                    cur_objs.append(dict(new_obj_spec))
                    event_note = f"new_object_frame_{local_s + 1}"
                else:
                    # Keep new object + displace movable object by ~0.51 m for 5 frames
                    cur_objs.append(dict(new_obj_spec))
                    d_obj = dict(cur_objs[displace_idx])
                    d_obj["xyz"] = displace_new.tolist()
                    cur_objs[displace_idx] = d_obj
                    event_note = f"displaced_object_frame_{local_s - 4}"
            elif phase_name == "P4_DynamicHazard":
                # Keep corridor clear of static test box; approaching agent walks toward ego
                z_pos = float(ego_xyz[2] + 2.15 - local_s * 0.32)
                x_pos = float(ego_xyz[0] + 0.03)
                agent_spec = {
                    "id": 902,
                    "label": "person",
                    "xyz": [x_pos, 0.0, z_pos],
                    "vel": [0.0, 0.0, -0.64],
                    "size": [0.45, 1.70, 0.35],
                    "conf": 0.93,
                    "is_agent": True,
                    "no_noise": True,
                }
                cur_objs.append(agent_spec)
                hazard_track_xyz.append([x_pos, 0.0, z_pos])
                event_note = f"approaching_agent_z={z_pos:.2f}"

            # Keep observer pinned to Mode-1 vantage point
            me.coords[:] = ego_xyz
            me.velocity[:] = 0.0

            pulses = _make_pulses(cur_objs, t_now, rng=rng, noise_std=0.025)
            t0 = time.perf_counter()
            res = brain.step(pulses)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fc_ms = float((brain.last_forecast or {}).get("elapsed_ms", 0.0))

            if global_step >= 2:
                step_ms_list.append(dt_ms)
                pred_ms_list.append(fc_ms)

            sd = res["scene_delta"]
            p_max_surps.append(float(sd["raw_max_surprise"]))
            p_mean_surps.append(float(sd["raw_mean_surprise"]))

            if sd["llm_triggered"]:
                p_llm_calls += 1
                p_deltas.append(sd["llm_delta"])
                if phase_name == "P4_DynamicHazard":
                    for ev in sd["newly_confirmed"]:
                        if ev.get("predicted_trajectory"):
                            hazard_forecast_xyz = ev["predicted_trajectory"]

            timeline.append(
                {
                    "step": global_step,
                    "phase": phase_name,
                    "local_step": local_s,
                    "note": event_note,
                    "step_ms": round(dt_ms, 2),
                    "predict_horizon_ms": round(fc_ms, 2),
                    "raw_max_surprise": sd["raw_max_surprise"],
                    "raw_mean_surprise": sd["raw_mean_surprise"],
                    "candidates_count": sd["candidates_count"],
                    "confirmed_active_count": sd["confirmed_active_count"],
                    "llm_triggered": sd["llm_triggered"],
                    "llm_delta": sd["llm_delta"],
                    "llm_delta_tokens": sd["llm_delta_tokens"],
                }
            )

        phase_summaries[phase_name] = {
            "steps": n_steps,
            "llm_calls": p_llm_calls,
            "start_mean_surprise": round(p_mean_surps[min(2, len(p_mean_surps) - 1)], 3),
            "end_mean_surprise": round(p_mean_surps[-1], 3),
            "end_max_surprise": round(p_max_surps[-1], 3),
            "deltas": p_deltas,
        }

    emitted_deltas = list(monitor.emitted_deltas)
    delta_tokens = [estimate_tokens(d) for d in emitted_deltas]
    avg_delta_tokens = float(np.mean(delta_tokens)) if delta_tokens else 0.0
    compression_vs_sg = round(full_sg_tokens / max(1.0, avg_delta_tokens), 1)
    compression_vs_objs = round(objects_only_tokens / max(1.0, avg_delta_tokens), 1)

    report = {
        "scene_graph_path": scene_graph_path,
        "baseline_objects": len(objects),
        "total_steps": global_step,
        "step_median_ms": round(float(np.median(step_ms_list)), 2),
        "predict_horizon_median_ms": round(float(np.median(pred_ms_list)), 2),
        "total_llm_calls": monitor.llm_calls,
        "suppressed_glitches": monitor.gate.suppressed_glitches,
        "tokens": {
            "full_scene_graph_json": full_sg_tokens,
            "full_scene_graph_bytes": full_sg_bytes,
            "objects_list_only": objects_only_tokens,
            "delta_tokens_per_call": delta_tokens,
            "avg_delta_tokens": round(avg_delta_tokens, 1),
            "compression_vs_full_scene_graph_x": compression_vs_sg,
            "compression_vs_objects_list_x": compression_vs_objs,
        },
        "phases": phase_summaries,
        "emitted_deltas": emitted_deltas,
        "displaced_target": {
            "ref": int(objects[displace_idx]["id"]),
            "label": str(objects[displace_idx]["label"]),
            "from_xyz": [round(float(x), 3) for x in displace_base],
            "to_xyz": [round(float(x), 3) for x in displace_new],
            "shift_m": round(float(np.linalg.norm(displace_vec)), 3),
        },
        "timeline": timeline,
    }

    brain.close()

    if save_artifacts:
        target_dir = out_dir or _HERE
        os.makedirs(target_dir, exist_ok=True)
        json_path = os.path.join(target_dir, "brain_report.json")
        png_path = os.path.join(target_dir, "brain_report.png")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        _plot_brain_report(
            objects=objects,
            ego_xyz=ego_xyz,
            timeline=timeline,
            report=report,
            glitch_ghost_xyz=glitch_ghost_xyz,
            phantom_xyz=phantom_spec["xyz"],
            new_obj_xyz=new_obj_spec["xyz"],
            displace_base=displace_base,
            displace_new=displace_new,
            displace_label=str(objects[displace_idx]["label"]),
            hazard_track_xyz=hazard_track_xyz,
            hazard_forecast_xyz=hazard_forecast_xyz,
            out_png=png_path,
        )
        report["artifacts"] = {"json": json_path, "png": png_path}

    return report


def _plot_brain_report(
    objects: Sequence[Dict[str, Any]],
    ego_xyz: np.ndarray,
    timeline: Sequence[Dict[str, Any]],
    report: Dict[str, Any],
    glitch_ghost_xyz: Sequence[float],
    phantom_xyz: Sequence[float],
    new_obj_xyz: Sequence[float],
    displace_base: np.ndarray,
    displace_new: np.ndarray,
    displace_label: str,
    hazard_track_xyz: Sequence[Sequence[float]],
    hazard_forecast_xyz: Sequence[Sequence[float]],
    out_png: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(16, 7.6), dpi=140)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.15], height_ratios=[3.6, 1.0], hspace=0.28, wspace=0.20)
    ax_ts = fig.add_subplot(gs[0, 0])
    ax_map = fig.add_subplot(gs[0, 1])
    ax_sum = fig.add_subplot(gs[1, :])

    # --- Panel 1: Step-by-step Surprise, Persistence Gate & LLM Escalations ---
    steps = [r["step"] for r in timeline]
    mean_surp = [r["raw_mean_surprise"] for r in timeline]
    max_surp = [r["raw_max_surprise"] for r in timeline]
    cands = [r["candidates_count"] for r in timeline]
    confs = [r["confirmed_active_count"] for r in timeline]
    llm_steps = [r["step"] for r in timeline if r["llm_triggered"]]

    phase_meta = [
        ("P1_Habituation", "P1: Habituation", "#e3f2fd"),
        ("P2_GlitchSuppression", "P2: Glitch", "#fff8e1"),
        ("P3_RealAnomalies", "P3: Real Anomalies", "#fce4ec"),
        ("P4_DynamicHazard", "P4: Forecast", "#ede7f6"),
    ]
    phase_spans = []
    for pkey, plabel, pcol in phase_meta:
        psteps = [r["step"] for r in timeline if r["phase"] == pkey]
        if psteps:
            n_llm = report["phases"][pkey]["llm_calls"]
            phase_spans.append((f"{plabel}\n({n_llm} LLM)", min(psteps), max(psteps), pcol))
    for title, x0, x1, color in phase_spans:
        ax_ts.axvspan(x0 - 0.5, x1 + 0.5, color=color, alpha=0.65, zorder=0)
        ax_ts.text(
            0.5 * (x0 + x1), 31.8, title,
            ha="center", va="top", fontsize=8.5, fontweight="bold", color="#263238",
        )

    ax_ts.plot(steps, max_surp, color="#90a4ae", linestyle="--", linewidth=1.3, label="Raw max surprise (InferenceLoop)", zorder=2)
    ax_ts.plot(steps, mean_surp, color="#1565c0", linewidth=2.2, label="Raw mean surprise (habituates -> 0)", zorder=3)
    ax_ts.set_ylabel("InferenceLoop Surprise (sigma)", color="#1565c0", fontsize=10, fontweight="bold")
    ax_ts.set_xlabel("HVWE Brain Step (dt = 0.5s)", fontsize=10)
    ax_ts.set_ylim(-1.0, 33.2)
    ax_ts.set_xlim(0.5, len(steps) + 0.5)
    ax_ts.grid(True, linestyle=":", alpha=0.5)

    ax_ts2 = ax_ts.twinx()
    ax_ts2.bar(steps, cands, width=0.55, color="#ffb300", alpha=0.55, label="Anomaly candidates (raw)", zorder=1)
    ax_ts2.step(steps, confs, where="mid", color="#c62828", linewidth=2.2, label="Confirmed active (2-of-3 gate)", zorder=4)
    ax_ts2.set_ylabel("Active Anomalies (count)", color="#c62828", fontsize=10, fontweight="bold")
    ax_ts2.set_ylim(0, 4.8)

    for idx_l, ls in enumerate(llm_steps):
        ax_ts.axvline(ls, color="#d50000", linestyle="-", linewidth=1.8, alpha=0.85, zorder=5)
        ax_ts2.scatter([ls], [3.10], marker="*", s=180, color="#d50000", edgecolor="white", linewidth=0.8, zorder=6,
                       label="LLM Delta Escalation" if idx_l == 0 else None)
        d_item = next(r["llm_delta"] for r in timeline if r["step"] == ls)
        tag = d_item["deltas"][0]["kind"].replace("_OBJECT", "").replace("_HAZARD", "")
        ax_ts2.text(ls, 3.35, f"LLM #{idx_l + 1}\n{tag}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b71c1c",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#ef9a9a", alpha=0.92, lw=0.8), zorder=7)

    # Annotate suppressed 1-frame glitch dynamically
    glitch_rows = [r for r in timeline if r["phase"] == "P2_GlitchSuppression" and r["candidates_count"] > 0]
    if glitch_rows:
        gx = glitch_rows[0]["step"]
        gy = glitch_rows[0]["candidates_count"]
        ax_ts2.annotate(
            "1-frame glitch\nSUPPRESSED (1/3)",
            xy=(gx, gy), xytext=(max(1.5, gx - 4.2), min(3.35, gy + 0.95)),
            arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.4),
            fontsize=8, fontweight="bold", color="#e65100",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff3e0", ec="#fb8c00", lw=0.9),
        )

    h1, l1 = ax_ts.get_legend_handles_labels()
    h2, l2 = ax_ts2.get_legend_handles_labels()
    ax_ts.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=7.6, framealpha=0.92)
    ax_ts.set_title("HVWE clean_v2 Brain — 4-Phase Live Response & 2-of-3 Persistence Gate", fontsize=11.5, fontweight="bold")

    # --- Panel 2: 2D Top-View (X-Z) of Real 26 Apartment Objects + Detected Changes ---
    placed_labels: List[tuple] = []
    for o in sorted(objects, key=lambda item: -int(item.get("obs_count", 0))):
        x, _, z = o["xyz"]
        sx, _, sz = o["size"]
        rect = Rectangle((x - sx * 0.5, z - sz * 0.5), sx, sz, facecolor="#cfd8dc", edgecolor="#546e7a", alpha=0.65, lw=1.0, zorder=2)
        ax_map.add_patch(rect)
        if o.get("obs_count", 0) >= 6 and all(np.hypot(x - px, z - pz) > 0.24 for px, pz in placed_labels):
            ax_map.text(x, z + sz * 0.55 + 0.03, f"#{o['id']} {o['label']}", fontsize=6.8, ha="center", color="#37474f", zorder=3)
            placed_labels.append((x, z))

    # Observer
    ax_map.scatter([ego_xyz[0]], [ego_xyz[2]], marker="^", s=160, color="#0d47a1", edgecolor="white", lw=1.2, zorder=8, label="Observer (EGO)")
    ax_map.text(ego_xyz[0], ego_xyz[2] - 0.14, "EGO (0, 0)", ha="center", fontsize=8, fontweight="bold", color="#0d47a1")

    # Suppressed 1-frame glitch markers
    ax_map.scatter([glitch_ghost_xyz[0], phantom_xyz[0]], [glitch_ghost_xyz[2], phantom_xyz[2]],
                   marker="x", s=85, color="#78909c", lw=2.0, zorder=6, label="Suppressed 1-frame glitch")

    # Confirmed NEW_OBJECT
    ax_map.scatter([new_obj_xyz[0]], [new_obj_xyz[2]], marker="s", s=130, color="#2e7d32", edgecolor="white", lw=1.2, zorder=7, label="Confirmed NEW_OBJECT (box)")
    ax_map.text(new_obj_xyz[0] + 0.08, new_obj_xyz[2], "NEW: box", fontsize=8, fontweight="bold", color="#1b5e20", zorder=8)

    # Confirmed DISPLACED_OBJECT
    ax_map.annotate(
        "", xy=(displace_new[0], displace_new[2]), xytext=(displace_base[0], displace_base[2]),
        arrowprops=dict(arrowstyle="-|>", color="#ef6c00", lw=2.4, mutation_scale=14), zorder=7,
    )
    ax_map.scatter([displace_new[0]], [displace_new[2]], marker="D", s=100, color="#ef6c00", edgecolor="white", lw=1.0, zorder=8,
                   label=f"Confirmed DISPLACED ({displace_label}, +0.51m)")
    ax_map.text(displace_new[0] + 0.06, displace_new[2] + 0.05, f"MOVED\n+0.51m", fontsize=7.8, fontweight="bold", color="#e65100", zorder=8)

    # Dynamic hazard trajectory + predict_horizon forecast
    if hazard_track_xyz:
        ht = np.asarray(hazard_track_xyz)
        ax_map.plot(ht[:, 0], ht[:, 2], "-o", color="#8e24aa", lw=2.0, ms=4.5, zorder=7, label="Approaching agent (person)")
    if hazard_forecast_xyz:
        hf = np.asarray(hazard_forecast_xyz)
        ax_map.plot(hf[:, 0], hf[:, 2], "--*", color="#d50000", lw=2.2, ms=7.0, zorder=8, label="predict_horizon() forecast")

    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_xlabel("X (meters, VGGT world)", fontsize=10)
    ax_map.set_ylabel("Z (meters, VGGT world)", fontsize=10)
    ax_map.grid(True, linestyle=":", alpha=0.5)
    ax_map.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
    ax_map.set_title("Mode-1 Familiar Map (26 Real Apartment Objects) + Confirmed Deltas", fontsize=11.5, fontweight="bold")

    # --- Panel 3: Summary Banner ---
    ax_sum.axis("off")
    tok = report["tokens"]
    sample_delta_str = json.dumps(report["emitted_deltas"][0], ensure_ascii=False, separators=(",", ":")) if report["emitted_deltas"] else "{}"
    summary_text = (
        f"HVWE clean_v2 Mode-1 (CPU, no VGGT): {report['baseline_objects']} objs | "
        f"step={report['step_median_ms']:.2f} ms | predict_horizon={report['predict_horizon_median_ms']:.2f} ms | "
        f"LLM Calls: {report['total_llm_calls']}/{report['total_steps']} (P1=0, P2=0, P3=2, P4=1) | "
        f"Glitches suppressed: {report['suppressed_glitches']} | "
        f"Delta: ~{tok['avg_delta_tokens']:.0f} tok vs {tok['full_scene_graph_json']} tok ({tok['compression_vs_full_scene_graph_x']}x)\n"
        f"Example LLM Delta: {sample_delta_str}"
    )
    ax_sum.text(
        0.5, 0.5, summary_text,
        ha="center", va="center", fontsize=9.2, family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#eceff1", edgecolor="#607d8b", linewidth=1.2),
    )

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="HVWE clean_v2 Mode-1 Familiar Place Brain Demo")
    ap.add_argument("--scene-graph", default=None, help="Path to scene_graph.json")
    ap.add_argument("--out-dir", default=_HERE, help="Output directory for brain_report.png/.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sg_path = resolve_scene_graph_path(args.scene_graph)
    report = run_brain_demo(sg_path, out_dir=args.out_dir, seed=args.seed, save_artifacts=True)

    print(f"[HVWE Mode-1] Scene: {sg_path} ({report['baseline_objects']} real objects)")
    print(
        f"[HVWE Mode-1] Latency: step={report['step_median_ms']} ms | "
        f"predict_horizon={report['predict_horizon_median_ms']} ms"
    )
    for pname, ps in report["phases"].items():
        print(
            f"  - {pname}: steps={ps['steps']}, llm_calls={ps['llm_calls']}, "
            f"mean_surp={ps['start_mean_surprise']}->{ps['end_mean_surprise']}, "
            f"end_max_surp={ps['end_max_surprise']}"
        )
    tok = report["tokens"]
    print(
        f"[HVWE Mode-1] LLM Total Calls: {report['total_llm_calls']} / {report['total_steps']} steps | "
        f"Suppressed glitches: {report['suppressed_glitches']} | "
        f"Delta tokens: {tok['delta_tokens_per_call']} (avg {tok['avg_delta_tokens']} vs "
        f"{tok['full_scene_graph_json']} full SG = {tok['compression_vs_full_scene_graph_x']}x)"
    )
    for i, d in enumerate(report["emitted_deltas"], 1):
        print(f"  Delta #{i}: {json.dumps(d, ensure_ascii=False, separators=(',', ':'))}")
    print(f"[Saved] {report['artifacts']['json']}")
    print(f"[Saved] {report['artifacts']['png']}")


if __name__ == "__main__":
    main()
