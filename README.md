<p align="center">
  <img src="assets/hvwe_v0.1.0_demo.gif" alt="HVWE v0.1.0 demo" width="800">
</p>

<h1 align="center">HVWE — Hierarchical Vector World Engine</h1>

<p align="center">
  <strong>v0.3.0</strong> · 3D-first spatial world model for LLM and robotics agents
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Tests-247%20passed-brightgreen.svg" alt="Tests: 247 passed">
  <img src="https://img.shields.io/badge/Runtime-Pure%20CPU-orange.svg" alt="Runtime: Pure CPU">
</p>

<p align="center">
  Persistent metric 3D memory on CPU. Compact JSON deltas for the LLM.<br>
  Core runtime: <code>numpy</code> + SQLite. Zero <code>torch</code>.
</p>

---

**HVWE** is a lightweight, pure-CPU 3D spatial world model ("right hemisphere") for LLM and robotics agents, released under **Apache-2.0**.

Instead of streaming raw video frames into a multimodal LLM every second, HVWE maintains a persistent 3D metric map of rooms, objects, physical laws, and learned affordances on CPU (requiring only `numpy` and SQLite, zero `torch`). Incoming observations are reconciled against the 3D scene baseline so the upstream LLM only receives compact ~48-token JSON deltas when something genuinely changes or poses a hazard.

## What's new in v0.3.0

`v0.3.0` adds **Unified 3D Eyes**, native **6-DoF ARKit / VIO / IMU** pose ingestion, always-on **StructuralMap** geometry, **Deep Sleep** multi-visit consolidation, **Multi-Room Persistent Topology**, and **Block 2 Bayesian Sleep** calibration on top of `v0.2.0` — all pure CPU (`numpy` + single shared `sqlite3` connection, zero `torch`).

- **Unified 3D Eyes (`unified_eyes.py`).** Single universal 3D tracking & Bayesian confirmation loop with zero per-class or per-scene hardcodes, geometry-first association, sustained-shift `static_unlatched` detection (verified on real monocular iPhone kettle-move video), visibility-aware pruning, and always-on 3D `StructuralMap` (walls + traversable floor).
- **Native 6-DoF / 3-DoF external poses (`pose_io.py`).** Direct SpatialCapture ARKit 6-DoF, SpectacularAI VIO, and raw 100 Hz IMU gravity-upright support with per-frame intrinsics and DepthPro metric depth.
- **Deep Sleep & Multi-Room Memory (`deep_sleep.py`, `room_topology.py`).** Pure-NumPy + SQLite multi-visit fusion with `Beta(1, 1)` landmark permanence, majority-vote 2D wall/floor occupancy, 2D structural `SE(2)+dy` alignment with safe refusal, Saddle-Pinch room/portal/shared-wall segmentation, persistent cross-visit `room_id` reconciliation via 2D cell-IoU, cross-label furniture synonyms, and `from_room_id`/`to_room_id` on `MOVED_LANDMARK`.
- **Bayesian Sleep Calibration (`bayesian_sleep.py`).** Fixed 3-level Empirical Bayes shrinkage (`global -> mode -> (mode, space_id)`), isolated `:memory:` raw replay with `SE(2)+dy` before residual scoring, Next-Visit Surprise NLL (`+3*log(sigma)`) + balanced visibility BCE, anti-creep per-visit guard, and `UnexplainedResidualTicket` with `room_breakdown` / `worst_room_id`.
- **Verified on real multi-room 6-DoF walkthroughs (`sc_long1`, `sc_k1` → `sc_k2`, `kettle`).** `sc_long1` (37.5 m): `0.489 m` loop closure, `0` pose jumps, `18` objects, `2` rooms + shared wall (`2.63 m`). `sc_k1 → sc_k2` (Kitchen → Living room): `SE(2)+dy` `yaw=-54.5°`, `wall_overlap=89.2%`, `residual=5.8 cm`, `2` persistent rooms (`rm_1_01`, `rm_1_02`), `1` portal (`1.11 m`), `1` shared wall (`4.92 m`), zero `null` landmark IDs.

See [CHANGELOG.md](CHANGELOG.md) for the full `v0.3.0` and `v0.2.0` release notes.

## VLM vs HVWE

| | Streaming every frame into a VLM | HVWE v0.2.0 |
|---|---|---|
| **World state** | Rebuilt from raw video on each call | Persistent 3D metric map of rooms, objects, physics, and affordances |
| **What the LLM sees** | Full scene context | Compact JSON deltas when something changes or poses a hazard |
| **Measured payload** | `12,251`-token raw scene JSON | **48 tokens** (`192`-byte JSON delta, **255.2×** vs full scene) |
| **Runtime** | Multimodal model in the hot path | Pure CPU: `numpy` + SQLite, zero `torch` |
| **Room recognition** | Re-read from pixels | **0.589 ms** median (`recognize_current_room()`) |
| **Cold restart** | Session-bound context | **16.1 ms** from SQLite, 100% state recovery |

All HVWE figures above are the same measured CPU numbers reported in the performance table below.

## Architecture & Core Modules

| Module | Role |
|---|---|
| `hvwe.sdk.RightHemisphere` | Clean 12-method facade wiring perception ingestion (`step`), persistence (SQLite), room recognition, route prefetch, and mental simulation. Supports `lightweight=True` for sub-millisecond CPU operation without heavy subsystems. |
| `hvwe.property_memory.PropertyMemory` | Hierarchical **Blueprint + Instance × LOD** property store (L0 innate axes, L1 blueprint defaults, L2 instance overrides) with **Beta + SPRT** online learning (e.g., inferring `movable` from observed displacements without hardcoded class names). |
| `hvwe.hippocampus_map.HippocampusMap` | Topological room graph with real **DINOv2 384D** room fingerprints (confidence-weighted L2-normalized mean, with class-composition fallback) and **sliding-window L2 route prefetch** (`plan_and_prefetch_route`, `advance_route_step`) that preloads upcoming rooms' overrides and physics while evicting distant nodes. |
| `hvwe.mental_workspace.MentalWorkspace` | Pure-`numpy` 3D spatial imagination (zero `torch` dependency). Runs `imagine_walk_in_scene` (A*/corridor clearance) and `imagine_carry_in_scene` (rigid-body 3D carry with 90° yaw/roll tilt checks) directly on `scene_graph.json` geometry + `PropertyMemory` + `PhysicsMap`. |
| `hvwe.anomaly_gate.FamiliarSceneMonitor` | Compares live observations against the known 3D scene baseline and `ForesightEngine` rollouts; suppresses static background and emits compact structured JSON deltas (`DISPLACED_OBJECT`, `NEW_OBJECT`, `MISSING_OBJECT`, collision warnings). |
| `hvwe.foresight.ForesightEngine` | Vectorized NumPy physics rollout (`predict_horizon`) with online residual `SkillPattern` learning, `SpatialEngine` support detection, and `ErrorWatchdog` causal diagnosis. |

## Measured CPU Performance (No `torch`, Pure `numpy`)

All numbers below were measured on pure CPU (`torch_loaded: false`) on real reconstructed 3D scenes with **41 real 384D DINOv2 embeddings** (`apartment_0233` with **27 objects** and `cabinet_0238` with **14 objects**):

| Operation | Measured CPU Latency / Metric | Notes |
|---|---|---|
| `recognize_current_room()` | **0.589 ms** median (p95 **1.13 ms**) | 41 real 384D DINOv2 fingerprints (`cosine_sim = 0.9862` under noise, shift & occlusion) |
| `plan_and_prefetch_route()` | **0.497 ms** (`advance`: **0.445 ms**) | 1–2 hop sliding-window L2 + `PhysicsMap` prefetch & eviction |
| `imagine_walk_in_scene()` | **0.979 ms** median (p95 **1.237 ms**) | Pure-`numpy` 3D collision & detour check on 27-object apartment |
| `imagine_carry_in_scene()` | **0.772 ms** median (p95 **1.167 ms**) | 3D carry check with automatic `YAW_90` / `ROLL_90` tilt search |
| Cold restart from SQLite | **16.1 ms** (Colab CPU: **27.6 ms**) | 100% recovery of rooms, 384D fingerprints (`cos = 0.9862`), physics, SPRT & L2 overrides |
| LLM token compression | **48 tokens** (**255.2×** vs full scene) | `192`-byte JSON delta for chair shift (`1005:chair`) vs `12,251`-token raw scene JSON (`68.04×` vs two-visit `reloc` scene graphs) |
| Online property learning | **`movable: CONFIRMED`** (`p = 0.7938`) | Beta + SPRT posterior across 3 visits without hardcoded class names |
| CPU test suite | **204 passed, 1 skipped** | `pytest` with `torch` blocked (only optional `pybullet` benchmark skipped) |

## Installation

Core runtime requires only Python `>= 3.10` and `numpy >= 1.24`:

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[dev]"      # pytest + OpenCV/Pillow/matplotlib used by the test suite
pip install -e ".[viz]"      # matplotlib top-view & report plots
pip install -e ".[sim]"      # pybullet learning-stand benchmark
pip install -e ".[vision]"   # torch, ultralytics, transformers, opencv (GPU eyes)
pip install -e ".[mcp]"      # MCP SDK extra; `hvwe-mcp` itself is a stdio JSON-RPC server
```

## Quick Start

### 1. Run the test suite
```bash
pytest
```

### 2. Run the end-to-end pure-CPU demo
```bash
python run_hvwe_e2e_demo.py
```
This executes the full lifecycle on real 3D scenes in **~0.25 s** on CPU without importing `torch`:
1. Loads multi-room topology (`apartment_0233` with 27 objects, `corridor` with low friction, `cabinet_0238` with 14 objects and L2 overrides).
2. Recognizes the current room using 41 real 384D DINOv2 embeddings under noise, shift, and occlusion (`cosine_sim = 0.9862`).
3. Steps along a route with sliding-window L2 prefetch and eviction.
4. Detects displaced chair `1005:chair`, emits a 48-token JSON delta (`255.2×` compression), and confirms `movable=True` (`p = 0.7938`) via Beta+SPRT.
5. Simulates walking and carrying bulky furniture (with 90° tilt checks) in `MentalWorkspace`.
6. Cold-restarts from SQLite in `16.1 ms` and verifies 100% state recovery.

### 3. Start the MCP stdio server
```bash
hvwe-mcp --db world.hvwe.db
```
The server restores a previously loaded scene from SQLite, so walk/carry tools can run without re-passing `scene_graph`.

### 4. Minimal Python API example
```python
from hvwe import RightHemisphere

brain = RightHemisphere(memory_path="world.db", lightweight=True)
# Plan route & prefetch L2 properties for the next rooms
plan = brain.plan_and_prefetch_route("apartment_0233", "cabinet_0238")
# Mentally test carrying a 1.4 x 0.3 x 0.8 m object across the current 3D scene
res = brain.imagine_carry_in_scene([1.4, 0.3, 0.8], start_xyz=[0.0, 0.5, 0.0], goal_xyz=[0.0, 0.5, 2.5])
print(res["passable"], res["best_orientation"], res["min_clearance_m"])
```

## Repository Layout

- `src/hvwe/` — core pure-CPU world model package (`RightHemisphere`, `HippocampusMap`, `PropertyMemory`, `MentalWorkspace`, `FamiliarSceneMonitor`, `ForesightEngine`)
- `src/hvwe/experimental/` — research modules under active iteration
- `src/hvwe_adapters/` — optional adapters (MCP server, text bridge, ROS 2, YOLO/CLIP vision, audio)
- `examples/vision_frontends/` — optional GPU perception frontends (StreamVGGT, YOLO-World, DINOv2)
- `tests/` — pure-CPU unit and integration test suite (`pytest`, 204 passed, 1 skipped)
- `run_hvwe_e2e_demo.py` — full-cycle pure-CPU demonstration
- `run_hvwe_brain_demo.py` — familiar-scene monitoring & token-compression demo
- `benchmarks/` — learning stand & external physics benchmarks

## License

Licensed under the [Apache License 2.0](LICENSE).
