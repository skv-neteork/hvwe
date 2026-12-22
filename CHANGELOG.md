# Changelog

All notable changes to HVWE are documented in this file.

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
