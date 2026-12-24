# Changelog

All notable changes to HVWE are documented in this file.

## [0.3.0] — 2026-12-24

Unified 3D Eyes, native 6-DoF ARKit/VIO/IMU pose ingestion, always-on structural geometry, and Deep Sleep multi-visit consolidation.

### Added

- `unified_eyes.py`: single universal 3D-eyes loop (`UnifiedEyes`, `UnifiedEyesConfig`, `FramePacket`, `Detection3D`) with minimal unified configuration and zero per-class or per-scene hardcodes.
- `pose_io.py`: native SpatialCapture ARKit 6-DoF loader, SpectacularAI VIO 6-DoF support, raw 100 Hz IMU 3-DoF rotation + gravity upright auto-rotation, and per-frame intrinsics.
- `deep_sleep.py`: pure-NumPy + SQLite multi-visit `DeepSleepConsolidator` with `Beta(1, 1)` landmark permanence, 2D structural wall+floor `SE(2)+dy` alignment with safe refusal, and rare anomaly retention (`MOVED`/`MISSING`).
- Bayesian multi-frame confirmation gate + geometry-first 3D association (`UnifiedEyes`): single-frame noisy 2D detections and tracker ID switches never pollute the confirmed 3D WorldMap or spawn duplicate objects; confirmed objects persist across brief occlusions, blur frames, and out-of-view camera motion without single-frame jumps.
- `canonical_priors.metric_plausibility()`: universal positive-volume, aspect-ratio, and canonical-size plausibility scoring shared across all classes.
- `world_map.StructuralMap`: sparse world-frame 3D Bayesian occupancy + free-space ray carving + wall AABB clustering + 2D structural export, always active so empty environments still produce readable 3D geometry and traversable workspace maps.
- `camera_geom.classify_camera_motion()` & `resolve_fixed_camera_mode()`: fixes the inverted moving-vs-stationary classifier and prevents standing-start `pose_6dof` walkthroughs from activating the 2D-homography `CamRot` branch.
- Pure-CPU test suite `tests/test_unified_eyes_v03.py` + `tests/test_deep_sleep.py` + `tests/test_pose_io.py` (247 passed, 1 skipped).

### Changed

- `eyes_runner.py` now delegates frame fusion, object confirmation, and structural mapping to `UnifiedEyes`, uses universal DepthPro metric depth with motion-adaptive keyframe gating, draws clean static object markers on `eyes3_topview.png`, and exports `unified_scene_graph.json` alongside `eyes3_report.json` and `eyes3_topview.png`.
- `eyes.py` preserves full backward compatibility for `hvwe.eyes.run_video()` while adding optional `config: UnifiedEyesConfig`.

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
