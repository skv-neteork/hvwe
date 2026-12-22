"""
run_mono_slam_flat.py — Проверка готового моно-3D реконструктора VGGT-1B (Meta AI / Oxford VGG, CVPR 2025 Best Paper)
на видео квартиры IMG_0233.MOV в Google Colab T4 (15 ГБ VRAM, PyTorch 2.x, без сборки CUDA-ядер).

Запуск одной строкой в Colab:
  %run /content/drive/MyDrive/hvwe_vsibench/clean_v2/run_mono_slam_flat.py
"""
from __future__ import annotations
import glob
import json
import os
import subprocess
import sys
import time
import numpy as np

DRIVE_ROOT = "/content/drive/MyDrive"
OUT_DIR = os.path.join(DRIVE_ROOT, "hvwe_vsibench", "clean_v2", "slam_out")
VGGT_DIR = "/content/vggt"
VIDEO_NAME = "IMG_0233.MOV"
N_FRAMES = 24          # 24 кадра стабильно укладываются в T4 15 ГБ VRAM в float16
MAX_DURATION_S = 35.0  # первые 35 сек прохода по квартире


def ensure_drive():
    if os.path.isdir("/content") and not os.path.isdir(DRIVE_ROOT):
        from google.colab import drive
        drive.mount("/content/drive")


def find_video(filename: str = VIDEO_NAME) -> str:
    candidates = [
        os.path.join(DRIVE_ROOT, "видео для обучения ", filename),  # реальная папка с пробелом в конце
        os.path.join(DRIVE_ROOT, "видео для обучения", filename),
        os.path.join(DRIVE_ROOT, "hvwe_vsibench", "videos", filename),
        os.path.join(DRIVE_ROOT, "hvwe_vsibench", filename),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    matches = glob.glob(os.path.join(DRIVE_ROOT, "**", filename), recursive=True)
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Видео {filename} не найдено на Google Диске. Проверь, что Диск смонтирован в {DRIVE_ROOT}."
    )


def ensure_vggt():
    if not os.path.isdir(VGGT_DIR):
        print("[VGGT] Клонирую facebookresearch/vggt ...")
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/vggt.git", VGGT_DIR])
    # Ставим только лёгкие зависимости (НЕ трогаем предустановленный torch/torchvision в Colab!)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub"])
    if VGGT_DIR not in sys.path:
        sys.path.insert(0, VGGT_DIR)


def extract_frames(video_path: str, out_frames_dir: str, n_frames: int = N_FRAMES, max_dur_s: float = MAX_DURATION_S):
    import cv2
    os.makedirs(out_frames_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frame = min(total - 1, int(fps * max_dur_s)) if total > 0 else int(fps * max_dur_s)
    idxs = np.linspace(0, max(1, max_frame), n_frames, dtype=int)
    paths = []
    timestamps = []
    for k, fi in enumerate(idxs.tolist()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        p = os.path.join(out_frames_dir, f"frame_{k:03d}.jpg")
        cv2.imwrite(p, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        paths.append(p)
        timestamps.append(round(fi / fps, 3))
    cap.release()
    if len(paths) < 4:
        raise RuntimeError(f"Извлечено слишком мало кадров: {len(paths)}")
    return paths, timestamps, fps, total


def align_up_axis(points: np.ndarray, cam_centers: np.ndarray):
    """Выравнивает плоскость движения камеры (PCA) для чистого вида сверху (X-Z) и профиля высоты (Y)."""
    # В OpenCV координатах VGGT: X — вправо, Y — вниз, Z — вперёд. Инвертируем Y чтобы вверх было +Y.
    pts = points.copy()
    cams = cam_centers.copy()
    pts[:, 1] *= -1.0
    cams[:, 1] *= -1.0
    # Сдвигаем начало координат в первую позицию камеры
    origin = cams[0].copy()
    pts -= origin
    cams -= origin
    return pts, cams


def plot_topview(pts: np.ndarray, colors: np.ndarray, cams: np.ndarray, timestamps: list, out_png: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2.2, 1.0]})

    # 1. Вид сверху (X-Z)
    if pts.shape[0] > 60000:
        step = max(1, pts.shape[0] // 60000)
        pts_s = pts[::step]
        col_s = colors[::step]
    else:
        pts_s, col_s = pts, colors

    # Отсекаем редкие выбросы по 2..98 перцентилю
    x_lo, x_hi = np.percentile(pts_s[:, 0], [2, 98])
    z_lo, z_hi = np.percentile(pts_s[:, 2], [2, 98])
    mask = (pts_s[:, 0] >= x_lo) & (pts_s[:, 0] <= x_hi) & (pts_s[:, 2] >= z_lo) & (pts_s[:, 2] <= z_hi)
    ax1.scatter(pts_s[mask, 0], pts_s[mask, 2], c=col_s[mask], s=1.0, alpha=0.55, linewidths=0)
    ax1.plot(cams[:, 0], cams[:, 2], "-o", color="#ff2a2a", linewidth=2.2, markersize=4.5, label="Camera 6-DoF trajectory")
    ax1.scatter([cams[0, 0]], [cams[0, 2]], c="#00e676", s=90, zorder=5, edgecolors="black", label="Start")
    ax1.scatter([cams[-1, 0]], [cams[-1, 2]], c="#ffd600", s=90, zorder=5, edgecolors="black", label="End")
    ax1.set_title("VGGT-1B Mono 3D Reconstruction — Top View (X-Z, unscaled)")
    ax1.set_xlabel("X (VGGT units)")
    ax1.set_ylabel("Z (VGGT units)")
    ax1.axis("equal")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best")

    # 2. Профиль высоты камеры (стабильность Y vs ego_motion.py)
    t_arr = np.asarray(timestamps[:len(cams)], dtype=np.float32)
    ax2.plot(t_arr, cams[:, 1], "-o", color="#1e88e5", linewidth=2.0, markersize=4)
    ax2.axhline(0.0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_title("Camera Height Drift (Y)")
    ax2.set_xlabel("Video time (s)")
    ax2.set_ylabel("ΔY (VGGT units)")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    ensure_drive()
    video_path = find_video(VIDEO_NAME)
    print(f"[VGGT] Найдено видео: {video_path}")
    ensure_vggt()

    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    # T4 имеет Compute Capability 7.5 (bfloat16 только с 8.0+), поэтому на T4 строго float16!
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    print(f"[VGGT] Device: {gpu_name} | autocast dtype: {dtype}")

    frames_dir = "/content/vggt_frames_flat"
    frame_paths, timestamps, fps, total_frames = extract_frames(video_path, frames_dir, N_FRAMES, MAX_DURATION_S)
    print(f"[VGGT] Извлечено {len(frame_paths)} кадров (fps={fps:.1f}, всего кадров={total_frames})")

    t0 = time.perf_counter()
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    t_load = time.perf_counter() - t0
    print(f"[VGGT] Модель загружена за {t_load:.1f} с")

    images = load_and_preprocess_images(frame_paths).to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t1 = time.perf_counter()
    with torch.no_grad():
        with torch.amp.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            imgs_b = images[None]  # (1, S, 3, H, W)
            aggregated_tokens_list, ps_idx = model.aggregator(imgs_b)
            pose_enc = model.camera_head(aggregated_tokens_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, imgs_b.shape[-2:])
            depth_map, depth_conf = model.depth_head(aggregated_tokens_list, imgs_b, ps_idx)
    t_inf = time.perf_counter() - t1
    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device == "cuda" else 0.0
    print(f"[VGGT] Инференс {len(frame_paths)} кадров завершён за {t_inf:.2f} с | Peak VRAM: {peak_vram_gb:.2f} ГБ")

    ext_np = extrinsic.squeeze(0).float().cpu().numpy()   # (S, 3, 4) cam-from-world
    int_np = intrinsic.squeeze(0).float().cpu().numpy()   # (S, 3, 3)
    dep_np = depth_map.squeeze(0).float().cpu().numpy()   # (S, H, W, 1)
    conf_np = depth_conf.squeeze(0).float().cpu().numpy() # (S, H, W)
    rgb_np = images.permute(0, 2, 3, 1).float().cpu().numpy()  # (S, H, W, 3) in [0, 1]

    # Позиции камеры в мировых координатах: C = -R^T @ t
    R = ext_np[:, :3, :3]
    t_vec = ext_np[:, :3, 3]
    cam_centers = -np.einsum("sji,sj->si", R, t_vec)

    # Unproject depth -> 3D облако точек в мировой системе координат
    pts_map = unproject_depth_map_to_point_map(dep_np, ext_np, int_np)  # (S, H, W, 3)
    conf_thresh = float(np.percentile(conf_np, 45))
    valid = conf_np >= conf_thresh
    pts_3d = pts_map[valid]
    col_3d = np.clip(rgb_np[valid], 0.0, 1.0)

    pts_aligned, cams_aligned = align_up_axis(pts_3d, cam_centers)
    step_dists = np.linalg.norm(np.diff(cams_aligned, axis=0), axis=1)
    traj_len = float(np.sum(step_dists))
    y_range = float(np.max(cams_aligned[:, 1]) - np.min(cams_aligned[:, 1]))
    y_std = float(np.std(cams_aligned[:, 1]))

    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = os.path.join(OUT_DIR, "slam_topview.png")
    json_path = os.path.join(OUT_DIR, "slam_report.json")
    plot_topview(pts_aligned, col_3d, cams_aligned, timestamps, png_path)

    report = {
        "model": "facebook/VGGT-1B",
        "video_path": video_path,
        "gpu": gpu_name,
        "dtype": str(dtype),
        "n_frames": len(frame_paths),
        "load_sec": round(t_load, 2),
        "inference_sec": round(t_inf, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "points_total": int(pts_aligned.shape[0]),
        "trajectory_length_units": round(traj_len, 4),
        "camera_y_std_units": round(y_std, 4),
        "camera_y_range_units": round(y_range, 4),
        "y_drift_to_traj_ratio": round(y_range / max(traj_len, 1e-6), 4),
        "timestamps_s": timestamps,
        "camera_centers_xyz": np.round(cams_aligned, 4).tolist(),
        "topview_png": png_path,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[VGGT] Сохранено: {png_path}")
    print(f"[VGGT] Сохранено: {json_path}")
    print(f"[VGGT] Длина траектории: {traj_len:.3f} | Разброс высоты Y: {y_range:.3f} (ratio={report['y_drift_to_traj_ratio']:.3f})")

    try:
        from IPython.display import display, Image as IPyImage
        display(IPyImage(filename=png_path))
    except Exception:
        pass


if __name__ == "__main__":
    main()
