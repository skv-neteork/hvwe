# Changelog

All notable changes to HVWE are documented in this file.

## [0.3.0] — 2026-12-25

Unified 3D Eyes, native 6-DoF ARKit/VIO/IMU pose ingestion, always-on structural geometry, Deep Sleep multi-visit consolidation, Multi-Room Persistent Topology, and Block 2 Bayesian Sleep calibration.

### Added

- `unified_eyes.py`: single universal 3D-eyes loop (`UnifiedEyes`, `UnifiedEyesConfig`, `FramePacket`, `Detection3D`) with minimal unified configuration, sustained-shift `static_unlatched` detection (for objects moved by hand within a single video), and zero per-class or per-scene hardcodes.
- `pose_io.py`: native SpatialCapture ARKit 6-DoF loader, SpectacularAI VIO 6-DoF support, raw 100 Hz IMU 3-DoF rotation + gravity upright auto-rotation, and per-frame intrinsics.
- `deep_sleep.py`: pure-NumPy + SQLite multi-visit `DeepSleepConsolidator` with `Beta(1, 1)` landmark permanence, majority-vote 2D wall+floor occupancy, 2D structural `SE(2)+dy` alignment with safe refusal, cross-label furniture synonyms, persistent `deep_sleep_rooms` / `deep_sleep_room_edges` with 2D cell-IoU reconciliation + anti-split guard, and `MOVED`/`MISSING` anomaly retention (`from_room_id`/`to_room_id`).
- `room_topology.py`: pure-NumPy 2D geometric room, portal, and shared-wall segmentation (`segment_rooms_from_structure`) with canonical trajectory normalization (`normalize_trajectory_txyz_yaw`), Saddle-Pinch anti-fragmentation, wall-aware object snapping, semantic room naming (`infer_room_name`), and multi-floor / stairway detection (`detect_floor_levels`).
- `bayesian_sleep.py`: Block 2 v1 Bayesian Sleep calibration (`BayesianSleepCalibrator`) with fixed 3-level Empirical Bayes shrinkage (`global -> mode -> (mode, space_id)`), isolated `:memory:` raw replay, Next-Visit Surprise NLL (`+3*log(sigma)`) + balanced visibility BCE, anti-creep per-visit guard, and `UnexplainedResidualTicket` with `room_breakdown` / `worst_room_id`.
- `sdk.py`: unified single shared `sqlite3.Connection` across all `RightHemisphere` subsystems + idempotent `close()`, wired `DeepSleep` + `BayesianSleep` + persistent `get_rooms()`, `rename_room()`, `query_room()`, and `what_changed_in_room()` (with `floor_level` and `stairway` edges) directly into `RightHemisphere`.
- Bayesian multi-frame confirmation gate + geometry-first 3D association (`UnifiedEyes`): single-frame noisy 2D detections and tracker ID switches never pollute the confirmed 3D WorldMap or spawn duplicate objects; confirmed objects persist across brief occlusions, blur frames, and out-of-view camera motion without single-frame jumps.
- `canonical_priors.metric_plausibility()`: universal positive-volume, aspect-ratio, and canonical-size plausibility scoring shared across all classes.
- `world_map.StructuralMap`: sparse world-frame 3D Bayesian occupancy + free-space ray carving + wall AABB clustering + 2D structural export, always active so empty environments still produce readable 3D geometry and traversable workspace maps.
- `camera_geom.classify_camera_motion()` & `resolve_fixed_camera_mode()`: fixes the inverted moving-vs-stationary classifier and prevents standing-start `pose_6dof` walkthroughs from activating the 2D-homography `CamRot` branch.
- Pure-CPU test suites: `tests/test_unified_eyes_v03.py`, `tests/test_deep_sleep_sdk_e2e.py`, `tests/test_bayesian_sleep.py`, `tests/test_room_topology.py`, `tests/test_multi_room_memory.py`, `tests/test_pose_io.py`.

### Changed

- `eyes_runner.py` now delegates frame fusion, object confirmation, and structural mapping to `UnifiedEyes`, uses universal DepthPro metric depth with motion-adaptive keyframe gating, draws clean static object markers on `eyes3_topview.png`, removes legacy Colab auto-installers and football (`players`/`ball`/`passes`) report fields, and exports `unified_scene_graph.json` alongside `eyes3_report.json` and `eyes3_topview.png`.
- `eyes.py` adds `"potted plant"`, `"kettle"`, `"cup"`, `"laptop"` to `UNIVERSAL_VOCAB` and preserves full backward compatibility for `hvwe.eyes.run_video()` while adding optional `config: UnifiedEyesConfig`.

## [0.2.0] — 2026-12-22

Persistent metric world, MCP server, and OBB carry checks on top of `v0.1.0`.

### Added

- Persistent SQLite world database (`WorldDBConfig`, WAL) and event log (`WorldHistory` / `world_commits`) with `diff`, `checkout_at`, TTL pruning, and batch flush.
- Scene workspace persistence: loaded 3D objects and human-readable instance labels survive process restart, including `hvwe-mcp --db`.
- `canonical_priors.py`: automatic metric scaling (`auto_prior`) for uncalibrated monocular scenes, plus data-driven movability priors that PropertyMemory observations can override.
- 2D OBB SAT spatial clearance and carryability imagination, including the MCP tool `hvwe_imagine_carry`.
- Thin pure-CPU `hvwe-mcp` 0.2.0 stdio server with world state, room recognition, walk, carry, world diff, and checkout tools.
- `RightHemisphere.reset_working_scene()` restored on the public SDK so `hvwe.eyes.run_video()` and scene cuts no longer crash with `AttributeError`.
- CPU test suite: **204 passed, 1 skipped** (optional `pybullet` benchmark), including scene-cut / `eyes_runner` regressions.

### Known limitations

- The bundled monocular video extractor (`VGGT` + `YOLO`) is still experimental on long or complex real-world walkthroughs, for example outdoor-to-indoor turns.
- Sliding-window trajectory alignment (`Sim(3)` / pose-graph) and multi-frame instance tracking are scheduled for `v0.3.0`.
- `v0.2.0` assumes a usable `scene_graph.json` (or an equivalent loaded workspace). It does not yet claim robust long-horizon reconstruction from raw walkthrough video.

## [0.1.0] — 2026-12-22

Initial public release: pure-CPU 3D spatial world model, SQLite cold restart, compact LLM deltas, and 180 passing CPU tests.
