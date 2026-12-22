"""
Unit & integration tests for StreamVGGT integration in run_3d_scene_graph.py.
Covers:
  1. Bounded anchor+sliding KV-cache pruning on StreamVGGT 5D tensor layout
     (B, num_heads, num_entries, tokens_per_entry, head_dim) for both Aggregator and CameraHead.
  2. End-to-end run_streamvggt() with a synthetic StreamVGGT model over 48 frames
     verifying O(1) KV-cache bound, eviction count, output shapes, and camera centers.
  3. Full downstream pipeline: orient_world_frame -> filter_confident_points ->
     lift_boxes_to_3d -> fuse_scene_graph -> real HVWE clean_v2 bridge ->
     scene_graph.json + scene_topview.png.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_3d_scene_graph as sg


# ---------------------------------------------------------------------------
# Minimal torch shim when running on CPU-only box without PyTorch installed
# ---------------------------------------------------------------------------
class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    @property
    def shape(self):
        return self._arr.shape

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item])

    def unsqueeze(self, dim: int):
        return _FakeTensor(np.expand_dims(self._arr, axis=dim))

    def squeeze(self, dim: int):
        return _FakeTensor(np.squeeze(self._arr, axis=dim))

    def permute(self, *dims):
        return _FakeTensor(np.transpose(self._arr, dims))

    def to(self, *args, **kwargs):
        return self

    def detach(self):
        return self

    def float(self):
        return _FakeTensor(self._arr.astype(np.float32))

    def cpu(self):
        return self

    def contiguous(self):
        return _FakeTensor(np.ascontiguousarray(self._arr))

    def numpy(self):
        return self._arr


def _install_fake_torch_if_missing(monkeypatch):
    try:
        import torch  # noqa: F401
        return False
    except ImportError:
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "torch.float16"
    fake_torch.bfloat16 = "torch.bfloat16"
    fake_torch.float32 = "torch.float32"

    class _Cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def reset_peak_memory_stats():
            pass

        @staticmethod
        def max_memory_allocated():
            return 0

        @staticmethod
        def empty_cache():
            pass

    class _Amp:
        @staticmethod
        @contextlib.contextmanager
        def autocast(**kwargs):
            yield

    fake_torch.cuda = _Cuda()
    fake_torch.amp = _Amp()
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.cat = lambda seq, dim=0: _FakeTensor(
        np.concatenate([t._arr for t in seq], axis=dim)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return True


# ---------------------------------------------------------------------------
# 1. KV-Cache Pruning Tests
# ---------------------------------------------------------------------------
def test_prune_kv_cache_under_limit_unchanged():
    rng = np.random.default_rng(0)
    k = rng.standard_normal((1, 4, 10, 8, 16)).astype(np.float32)
    v = rng.standard_normal((1, 4, 10, 8, 16)).astype(np.float32)
    out = sg.prune_kv_cache([None, (k, v)], max_entries=36, anchor_entries=4)
    assert out[0] is None
    assert out[1][0] is k and out[1][1] is v


def test_prune_kv_cache_anchor_plus_sliding_5d():
    # Encode frame index into tensor values so we can verify exact surviving frames
    n_blocks = 24
    n_frames = 50
    max_kv = 36
    anchor = 4
    pkv = []
    for _ in range(n_blocks):
        k = np.zeros((1, 16, n_frames, 6, 8), dtype=np.float32)
        v = np.zeros((1, 16, n_frames, 6, 8), dtype=np.float32)
        for f in range(n_frames):
            k[:, :, f, :, :] = float(f)
            v[:, :, f, :, :] = float(f + 1000)
        pkv.append((k, v))

    pruned = sg.prune_kv_cache(pkv, max_entries=max_kv, anchor_entries=anchor)
    assert len(pruned) == n_blocks

    expected_frames = list(range(0, anchor)) + list(range(n_frames - (max_kv - anchor), n_frames))
    assert len(expected_frames) == max_kv
    for k_new, v_new in pruned:
        assert k_new.shape == (1, 16, max_kv, 6, 8)
        assert v_new.shape == (1, 16, max_kv, 6, 8)
        assert k_new.flags["C_CONTIGUOUS"]
        assert v_new.flags["C_CONTIGUOUS"]
        got_k = [int(k_new[0, 0, i, 0, 0]) for i in range(max_kv)]
        got_v = [int(v_new[0, 0, i, 0, 0]) - 1000 for i in range(max_kv)]
        assert got_k == expected_frames
        assert got_v == expected_frames


def test_prune_kv_cache_camera_head_4_iters():
    # CameraHead appends 4 entries per frame with tokens_per_entry=1
    cam_iters = 4
    n_frames = 45
    max_kv = 36
    anchor = 4
    pkv_cam = []
    for _ in range(4):
        k = np.arange(n_frames * cam_iters, dtype=np.float32).reshape(1, 1, -1, 1, 1)
        k = np.broadcast_to(k, (1, 16, n_frames * cam_iters, 1, 8)).copy()
        pkv_cam.append((k, k.copy()))

    pruned = sg.prune_kv_cache(pkv_cam, max_entries=max_kv * cam_iters, anchor_entries=anchor * cam_iters)
    assert len(pruned) == 4
    for k_new, _ in pruned:
        assert k_new.shape == (1, 16, max_kv * cam_iters, 1, 8)
        assert int(k_new[0, 0, 0, 0, 0]) == 0
        assert int(k_new[0, 0, anchor * cam_iters - 1, 0, 0]) == anchor * cam_iters - 1
        assert int(k_new[0, 0, -1, 0, 0]) == n_frames * cam_iters - 1


def test_prune_kv_cache_edge_cases():
    k = np.arange(10, dtype=np.float32).reshape(1, 1, 10, 1, 1)
    # anchor=0 -> pure sliding window
    out0 = sg.prune_kv_cache([(k, k)], max_entries=4, anchor_entries=0)
    assert [int(out0[0][0][0, 0, i, 0, 0]) for i in range(4)] == [6, 7, 8, 9]
    # anchor >= max_entries -> clamped to max_entries - 1 so latest frame is always kept
    out_clamp = sg.prune_kv_cache([(k, k)], max_entries=4, anchor_entries=10)
    assert [int(out_clamp[0][0][0, 0, i, 0, 0]) for i in range(4)] == [0, 1, 2, 9]


# ---------------------------------------------------------------------------
# 2. End-to-End StreamVGGT + 3D Scene Graph + HVWE clean_v2 Pipeline Test
# ---------------------------------------------------------------------------
class _MockAggregator:
    def __init__(self, depth: int = 4, num_heads: int = 2, tokens: int = 5, head_dim: int = 4):
        self.depth = depth
        self.num_heads = num_heads
        self.tokens = tokens
        self.head_dim = head_dim
        self.max_seen_kv = 0

    def __call__(self, images, past_key_values=None, use_cache=True, past_frame_idx=0):
        import torch

        if past_key_values and past_key_values[0] is not None:
            self.max_seen_kv = max(self.max_seen_kv, int(past_key_values[0][0].shape[2]))

        new_pkv = []
        for idx in range(self.depth):
            k_cur = np.full((1, self.num_heads, 1, self.tokens, self.head_dim), float(past_frame_idx), dtype=np.float32)
            v_cur = k_cur.copy()
            k_t = _FakeTensor(k_cur) if isinstance(images, _FakeTensor) else torch.from_numpy(k_cur)
            v_t = _FakeTensor(v_cur) if isinstance(images, _FakeTensor) else torch.from_numpy(v_cur)
            if past_key_values is not None and past_key_values[idx] is not None:
                pk, pv = past_key_values[idx]
                k_t = torch.cat([pk, k_t], dim=2)
                v_t = torch.cat([pv, v_t], dim=2)
            new_pkv.append((k_t, v_t))
        return [images], 5, new_pkv


class _MockCameraHead:
    def __init__(self, trunk_depth: int = 2, cam_iters: int = 4):
        self.trunk_depth = trunk_depth
        self.cam_iters = cam_iters
        self.max_seen_kv = 0
        self._step = 0

    def __call__(self, aggregated_tokens, past_key_values_camera=None, use_cache=True):
        import torch

        is_fake = isinstance(aggregated_tokens[0], _FakeTensor)
        if past_key_values_camera and past_key_values_camera[0] is not None:
            self.max_seen_kv = max(self.max_seen_kv, int(past_key_values_camera[0][0].shape[2]))

        new_pkv = []
        for idx in range(self.trunk_depth):
            k_cur = np.full((1, 2, self.cam_iters, 1, 4), float(self._step), dtype=np.float32)
            k_t = _FakeTensor(k_cur) if is_fake else torch.from_numpy(k_cur)
            v_t = _FakeTensor(k_cur.copy()) if is_fake else torch.from_numpy(k_cur.copy())
            if past_key_values_camera is not None and past_key_values_camera[idx] is not None:
                pk, pv = past_key_values_camera[idx]
                k_t = torch.cat([pk, k_t], dim=2)
                v_t = torch.cat([pv, v_t], dim=2)
            new_pkv.append((k_t, v_t))

        # Encode frame index into pose_enc[:, :, 0] (Z translation along corridor + 180° return)
        z = float(self._step) * 0.15 if self._step < 24 else float(47 - self._step) * 0.15
        pose_arr = np.zeros((1, 1, 9), dtype=np.float32)
        pose_arr[0, 0, 2] = -z  # world-to-camera t_z = -cam_z
        pose_t = _FakeTensor(pose_arr) if is_fake else torch.from_numpy(pose_arr)
        self._step += 1
        return [pose_t], new_pkv


class _MockPointHead:
    def __call__(self, aggregated_tokens, images, patch_start_idx=5):
        import torch

        is_fake = isinstance(images, _FakeTensor)
        _, _, _, H, W = images.shape
        xs = np.linspace(-1.5, 1.5, W, dtype=np.float32)
        ys = np.linspace(-0.5, 0.5, H, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx, gy, np.full_like(gx, 2.0)], axis=-1)[None, None]  # (1, 1, H, W, 3)
        conf = np.full((1, 1, H, W), 2.5, dtype=np.float32)
        if is_fake:
            return _FakeTensor(pts), _FakeTensor(conf)
        return torch.from_numpy(pts), torch.from_numpy(conf)


class _MockStreamVGGT:
    def __init__(self):
        self.aggregator = _MockAggregator()
        self.camera_head = _MockCameraHead()
        self.point_head = _MockPointHead()


def test_run_streamvggt_bounded_kv_and_full_hvwe_pipeline(tmp_path, monkeypatch):
    used_fake_torch = _install_fake_torch_if_missing(monkeypatch)

    n_frames = 48
    H, W = 28, 42
    frame_paths = [str(tmp_path / f"frame_{i:04d}.jpg") for i in range(n_frames)]
    timestamps = [round(i * 1.0, 2) for i in range(n_frames)]

    def fake_preprocess(paths):
        arr = np.full((len(paths), 3, H, W), 0.5, dtype=np.float32)
        if used_fake_torch:
            return _FakeTensor(arr)
        import torch
        return torch.from_numpy(arr)

    def fake_pose_to_extri(pose_enc, hw):
        arr = pose_enc.numpy() if hasattr(pose_enc, "numpy") else pose_enc._arr
        # arr: (1, N, 9)
        N = arr.shape[1]
        ext = np.zeros((1, N, 3, 4), dtype=np.float32)
        ext[:, :, 0, 0] = 1.0
        ext[:, :, 1, 1] = 1.0
        ext[:, :, 2, 2] = 1.0
        ext[:, :, :, 3] = arr[:, :, :3]
        if used_fake_torch:
            return _FakeTensor(ext), None
        import torch
        return torch.from_numpy(ext), None

    cfg = dict(sg.CONFIG)
    cfg["max_kv_frames"] = 12
    cfg["anchor_frames"] = 3

    model = _MockStreamVGGT()
    pts_map, conf_map, cams, rgb_map, sec, vram, gpu, kv_stats = sg.run_streamvggt(
        frame_paths,
        cfg,
        model=model,
        preprocess_fn=fake_preprocess,
        pose_to_extri_fn=fake_pose_to_extri,
    )

    # Verify bounded KV-cache invariants
    assert model.aggregator.max_seen_kv <= 12
    assert model.camera_head.max_seen_kv <= 12 * 4
    assert kv_stats["final_kv_frames"] == 12
    assert kv_stats["kv_evictions"] == n_frames - 12
    assert kv_stats["cam_iters_per_frame"] == 4

    # Verify output shapes & 180-degree return trajectory
    assert pts_map.shape == (n_frames, H, W, 3)
    assert conf_map.shape == (n_frames, H, W)
    assert cams.shape == (n_frames, 3)
    assert rgb_map.shape == (n_frames, H, W, 3)
    assert np.all(np.isfinite(pts_map))
    assert np.all(np.isfinite(cams))
    assert abs(float(cams[0, 2]) - float(cams[-1, 2])) < 1e-4  # returned to start Z

    # Downstream: orient -> filter -> lift -> fuse -> HVWE clean_v2 -> json + png
    pts_map, cams = sg.orient_world_frame(pts_map, cams)
    pts_clean, cols_clean, extent = sg.filter_confident_points(
        pts_map, conf_map, rgb_map,
        conf_quantile=cfg["conf_quantile"],
        outlier_percentiles=cfg["outlier_percentiles"],
    )
    assert pts_clean.shape[0] > 0 and extent >= 0.5

    # Synthetic YOLO detections of 2 objects seen across frames
    orig_hw = (1080, 1920)
    dets = []
    for i in range(n_frames):
        dets.append([
            {"label": "bathtub", "conf": 0.85, "xyxy": [200.0, 200.0, 700.0, 800.0]},
            {"label": "door", "conf": 0.78, "xyxy": [1100.0, 150.0, 1650.0, 900.0]},
        ])

    raw_obs = sg.lift_boxes_to_3d(dets, pts_map, conf_map, orig_hw)
    assert len(raw_obs) == n_frames * 2

    objects, merge_r = sg.fuse_scene_graph(raw_obs, scene_extent=extent, n_frames=n_frames)
    assert len(objects) == 2
    assert {o["label"] for o in objects} == {"bathtub", "door"}

    hvwe_summary = sg.run_hvwe_bridge(
        objects, cams, timestamps,
        sample_dt_sec=1.0,
        hvwe_steps=4,
        hvwe_root=str(ROOT),
    )
    assert hvwe_summary["entities_loaded"] == 2
    assert hvwe_summary["step_median_ms"] >= 0.0

    stats = {
        "backend": "streamvggt",
        "video_path": "synthetic.mov",
        "video_duration_s": 48.0,
        "n_frames": n_frames,
        "n_windows": 1,
        "max_kv_frames": 12,
        "anchor_frames": 3,
        "kv_cache": kv_stats,
        "gpu": gpu,
        "vggt_sec": sec,
        "yolo_sec": 0.1,
        "peak_vram_gb": vram,
        "points_filtered": int(pts_clean.shape[0]),
        "raw_observations": len(raw_obs),
        "fused_objects": len(objects),
        "merge_radius": merge_r,
    }
    json_path = tmp_path / "scene_graph.json"
    png_path = tmp_path / "scene_topview.png"
    json_path.write_text(json.dumps({"stats": stats, "objects": objects, "hvwe_bridge": hvwe_summary}), encoding="utf-8")
    sg.plot_scene_topview(pts_clean, cols_clean, cams, timestamps, objects, stats, hvwe_summary, str(png_path))

    assert json.loads(json_path.read_text(encoding="utf-8"))["stats"]["backend"] == "streamvggt"
    assert png_path.exists() and png_path.stat().st_size > 10_000
