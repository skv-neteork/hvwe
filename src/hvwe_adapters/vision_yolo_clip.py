import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Tuple
from hvwe.contracts import BaseAdapter, SensoryPulse, PolarUncertainty
from .scene_reporter import extract_wb_object_rgb

try:
    import torch
except ImportError:
    torch = None


class BackgroundFlow:
    """Точки фона: Shi-Tomasi вне рамок объектов (с запасом) -> LK-поток туда-обратно -> пары (x, z) в системе камеры по карте
    глубины (тот же масштаб, что у объектов). Своё движение потом ищет RANSAC в SceneStabilizer (жёсткое движение по земле)."""
    def __init__(self, max_pts: int = 200, margin: float = 0.15, min_dist: int = 8):
        self.max_pts, self.margin, self.min_dist = max_pts, margin, min_dist
        self.prev = None
        self.pts, self.ids, self.next_id = np.zeros((0, 2), np.float32), np.zeros(0, np.int64), 0   # a8: точки живут между кадрами
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def reset(self):
        self.prev = None
        self.pts, self.ids = np.zeros((0, 2), np.float32), np.zeros(0, np.int64)

    @staticmethod
    def ground_samples(depth_map, mask, focal_px, zmax, n=32):
        """a12: плотные 3D-точки нижней половины кадра по карте глубины (сетка n×n/2, вне рамок объектов) — для плоскости земли.
        Точки-признаки фона сидят на углах (фасады, края), а гладкий асфальт их почти не даёт; карта глубины есть везде."""
        h, w = mask.shape
        ys, xs = np.meshgrid(np.linspace(h / 2.0 + h / (2 * n), h - 1, n // 2), np.linspace(0, w - 1, n))
        ys, xs = ys.ravel().astype(int), xs.ravel().astype(int)
        keep = mask[ys, xs] > 0
        sy, sx = depth_map.shape[0] / h, depth_map.shape[1] / w
        z = depth_map[np.clip((ys * sy).astype(int), 0, depth_map.shape[0] - 1), np.clip((xs * sx).astype(int), 0, depth_map.shape[1] - 1)]
        keep &= (z > 0.3) & (z < zmax)
        ys, xs, z = ys[keep], xs[keep], z[keep]
        return np.stack([(xs - w / 2.0) * z / focal_px, (h / 2.0 - ys) * z / focal_px, z], 1)

    def step(self, rgb_arr, depth_map, boxes, focal_px: float):
        gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY) if rgb_arr.ndim == 3 else rgb_arr
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        gray = self._clahe.apply(gray)
        out = None
        if self.prev is not None and self.prev[0].shape == gray.shape:
            pg, pd, pboxes = self.prev
            h, w = gray.shape
            mask = np.full((h, w), 255, np.uint8)
            for x1, y1, x2, y2 in list(pboxes) + list(boxes):
                mx, my = self.margin * (x2 - x1), self.margin * (y2 - y1)
                mask[max(0, int(y1 - my)):max(0, int(y2 + my)), max(0, int(x1 - mx)):max(0, int(x2 + mx))] = 0
            # a8: старые точки (номер сохраняется — ориентир карты) + добор новых Shi-Tomasi до max_pts вдали от старых
            old = self.pts
            if len(old):
                xi, yi = np.clip(old[:, 0].astype(int), 0, w - 1), np.clip(old[:, 1].astype(int), 0, h - 1)
                keep = mask[yi, xi] > 0
                old, oid = old[keep], self.ids[keep]
            else:
                oid = self.ids[:0]
            m2 = mask.copy()
            for x, y in old:
                cv2.circle(m2, (int(x), int(y)), self.min_dist, 0, -1)
            nn = self.max_pts - len(old)
            new = cv2.goodFeaturesToTrack(pg, nn, 0.01, self.min_dist, mask=m2) if nn > 0 else None
            new = np.zeros((0, 2), np.float32) if new is None else new.reshape(-1, 2)
            nid = np.arange(self.next_id, self.next_id + len(new), dtype=np.int64); self.next_id += len(new)
            p0 = np.vstack([old, new]).astype(np.float32).reshape(-1, 1, 2)
            ids0 = np.concatenate([oid, nid])
            self.pts, self.ids = np.zeros((0, 2), np.float32), np.zeros(0, np.int64)
            if len(p0) >= 8:
                lk = dict(winSize=(21, 21), maxLevel=3)
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(pg, gray, p0, None, **lk)
                pr, st2, _ = cv2.calcOpticalFlowPyrLK(gray, pg, p1, None, **lk)
                a, b = p0.reshape(-1, 2), p1.reshape(-1, 2)
                ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(a - pr.reshape(-1, 2), axis=1) < 1.0)
                ok &= (b[:, 0] >= 0) & (b[:, 0] < w) & (b[:, 1] >= 0) & (b[:, 1] < h)
                a, b, ids0 = a[ok], b[ok], ids0[ok]
                self.pts, self.ids = b.astype(np.float32), ids0
                if len(a) >= 8:
                    def xz(pts, dm):
                        sy, sx = dm.shape[0] / h, dm.shape[1] / w
                        z = dm[np.clip((pts[:, 1] * sy).astype(int), 0, dm.shape[0] - 1), np.clip((pts[:, 0] * sx).astype(int), 0, dm.shape[1] - 1)]
                        return np.stack([(pts[:, 0] - w / 2.0) * z / focal_px, z], 1), z
                    xa, za = xz(a, pd)
                    xb, zb = xz(b, depth_map)
                    zmax = 0.95 * float(max(pd.max(), depth_map.max()))           # насыщенная глубина (небо) — не опора
                    k = (za > 0.5) & (zb > 0.5) & (za < zmax) & (zb < zmax)
                    yb = (h / 2.0 - b[:, 1]) * zb / focal_px                      # a10: высота точки (вверх +) — для земли
                    out = ((xa[k], xb[k], zb[k], ids0[k], yb[k], a[k], b[k], (float(focal_px), w / 2.0, h / 2.0),
                            self.ground_samples(depth_map, mask, focal_px, zmax))
                           if k.sum() >= 8 else None)     # + номера (a8) + высоты (a10) + пиксели и K (a11) + земля (a12)
        self.prev = (gray.copy(), depth_map, list(boxes))
        return out


class CameraMotionCompensator:
    """Универсальный компенсатор движения камеры методом фазовой корреляции фона."""
    def __init__(self, downscale_w: int = 160):
        self.downscale_w = int(downscale_w)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_ts: Optional[float] = None
        self.last_pan_px: Tuple[float, float] = (0.0, 0.0)

    def reset(self):
        self._prev_gray = None
        self._prev_ts = None
        self.last_pan_px = (0.0, 0.0)

    def estimate_pan_px(self, rgb_arr: np.ndarray, timestamp: float,
                        fg_boxes: Optional[List[Tuple[int, int, int, int]]] = None) -> Tuple[float, float, float]:
        h, w = rgb_arr.shape[:2]
        gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY) if rgb_arr.ndim == 3 else rgb_arr.copy()
        if fg_boxes:
            med = int(np.median(gray[::8, ::8]))
            for (x1, y1, x2, y2) in fg_boxes:
                gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = med

        scale = self.downscale_w / max(1.0, float(w))
        sh = max(32, int(round(h * scale)))
        small = cv2.resize(gray, (self.downscale_w, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

        if self._prev_gray is None or self._prev_gray.shape != small.shape:
            self._prev_gray = small
            self._prev_ts = float(timestamp)
            self.last_pan_px = (0.0, 0.0)
            return 0.0, 0.0, 0.0

        dt = max(1e-4, float(timestamp) - float(self._prev_ts))
        (shift_x, shift_y), response = cv2.phaseCorrelate(self._prev_gray, small)
        self._prev_gray = small
        self._prev_ts = float(timestamp)

        if response < 0.12 or abs(shift_x) > self.downscale_w * 0.25 or abs(shift_y) > sh * 0.25:
            self.last_pan_px = (0.0, 0.0)
            return 0.0, 0.0, dt

        dx_px, dy_px = float(shift_x / scale), float(shift_y / scale)
        self.last_pan_px = (dx_px, dy_px)
        return dx_px, dy_px, dt


class CLIPVisionAdapter:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        from transformers import CLIPProcessor, CLIPModel
        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        self.vocab_prompts = {
            "человек": "a photo of a person", "автобус": "a photo of a bus",
            "машина": "a photo of a car", "мяч": "a photo of a round ball",
            "коробка": "a photo of a square box", "кружка": "a photo of a mug",
            "кот": "a photo of a cat", "собака": "a photo of a dog",
            "стул": "a photo of a chair", "стол": "a photo of a table",
        }
        self.word_vectors = self._build_vocab_vectors()
        self._ema_cache = {}

    def _build_vocab_vectors(self) -> dict:
        with torch.no_grad():
            words, prompts = list(self.vocab_prompts.keys()), list(self.vocab_prompts.values())
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
            embeds = self.model.text_projection(self.model.text_model(**inputs)[1])
            embeds = embeds / embeds.norm(dim=-1, keepdim=True)
            return {w: v.cpu().numpy().astype(np.float32) for w, v in zip(words, embeds)}

    def encode_image(self, image: Image.Image, ext_ref: Optional[int] = None, alpha: float = 0.3) -> np.ndarray:
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            emb = self.model.visual_projection(self.model.vision_model(pixel_values=inputs["pixel_values"])[1])[0]
            emb = (emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
        if ext_ref is not None:
            if ext_ref in self._ema_cache:
                vec = alpha * emb + (1.0 - alpha) * self._ema_cache[ext_ref]
                vec = vec / (np.linalg.norm(vec) + 1e-6)
                self._ema_cache[ext_ref] = vec
                return vec
            self._ema_cache[ext_ref] = emb
        return emb

    def encode_text(self, text: str) -> np.ndarray:
        key = text.strip().lower()
        if key in self.word_vectors:
            return self.word_vectors[key].copy()
        prompt = self.vocab_prompts.get(key, f"a photo of a {key}")
        with torch.no_grad():
            inputs = self.processor(text=[prompt], return_tensors="pt", padding=True).to(self.device)
            emb = self.model.text_projection(self.model.text_model(**inputs)[1])[0]
            emb = (emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
        return emb

    def find_word(self, essence_vec: np.ndarray, threshold: float = 0.22) -> Tuple[Optional[str], float]:
        best_word, best_sim = None, -1.0
        for word, w_vec in self.word_vectors.items():
            sim = float(np.dot(essence_vec, w_vec))
            if sim > best_sim:
                best_sim, best_word = sim, word
        return (best_word, best_sim) if best_sim >= threshold else (None, best_sim)

    def reset_cache(self):
        self._ema_cache.clear()


class DepthProvider:
    # a10: по умолчанию метрическая уличная Depth Anything V2 (выход — метры); при ошибке загрузки — относительная (выход —
    # обратная глубина с неизвестными масштабом/сдвигом). Остаток (масштаб/сдвиг/кривизну) уточняет триангуляция карты (world_map).
    MODELS = ("depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", "depth-anything/Depth-Anything-V2-Small-hf")

    def __init__(self, focal_px: float = 600.0, baseline_m: float = 0.065, load_mono: bool = True, mono_model: Optional[str] = None):
        self.focal_px, self.baseline_m = focal_px, baseline_m
        self.metric = False
        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if (torch is not None and self.device == "cuda") else (torch.float32 if torch is not None else None)
        self.mono_model, self.mono_proc = None, None
        if load_mono:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            for m_id in ((mono_model,) if mono_model else self.MODELS):
                try:
                    self.mono_proc = AutoImageProcessor.from_pretrained(m_id)
                    self.mono_model = AutoModelForDepthEstimation.from_pretrained(m_id, dtype=self.dtype).to(self.device).eval()
                    self.metric = "Metric" in m_id
                    print(f"    глубина: {m_id} ({'метры' if self.metric else 'обратная глубина, масштаб по данным'})")
                    break
                except Exception as e:                       # нет сети/чекпойнта — следующая модель
                    print(f"    глубина: {m_id} не загрузилась ({type(e).__name__}), пробую следующую")
        self.stereo = cv2.StereoSGBM_create(minDisparity=0, numDisparities=64, blockSize=5, P1=8 * 3 * 5**2, P2=32 * 3 * 5**2)

    def prepare(self, images):
        """a11 (интерфейс источника глубины): кадры стенда -> (изображение для детектора, глубина в метрах/ед. карты)."""
        im = images[0]
        im = getattr(im, "data", im)
        im = im if isinstance(im, Image.Image) else Image.fromarray(np.asarray(im))
        return im, self.get_depth_map(im)

    def get_depth_map(self, frame_input, anchors=None) -> np.ndarray:
        if isinstance(frame_input, tuple):
            return self._stereo_depth(frame_input[0], frame_input[1])
        return self._mono_depth(frame_input, anchors=anchors)

    def _mono_depth(self, img: Image.Image, anchors=None) -> np.ndarray:
        with torch.no_grad():
            inp = self.mono_proc(images=img, return_tensors="pt")
            pv = inp["pixel_values"].to(self.device, dtype=self.dtype)
            pred = self.mono_model(pixel_values=pv).predicted_depth
            pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=img.size[::-1], mode="bilinear", align_corners=False)
            raw = pred.squeeze().float().cpu().numpy()
        if self.metric:
            z_map = raw                                       # метры
        else:                                                 # обратная глубина: z = s / raw, s — по медиане (стартовый масштаб ~5 м),
            med = float(np.median(raw[raw > 0])) if (raw > 0).any() else 1.0   # дальше масштаб/сдвиг уточняет триангуляция
            self._med = med if not hasattr(self, "_med") else 0.95 * self._med + 0.05 * med
            z_map = 5.0 * self._med / np.maximum(raw, 1e-3 * self._med)
        # a9 и раньше: линейно по обратной глубине в 1.5–7.5 м — дальнее сжималось (25 м -> 7.5), отсюда заниженный сдвиг камеры
        if anchors:
            ratios, (h, w) = [], z_map.shape
            for (ax, ay, az) in anchors:
                px, py = int(np.clip(ax, 0, w - 1)), int(np.clip(ay, 0, h - 1))
                patch = z_map[max(0, py - 4):py + 4, max(0, px - 4):px + 4]
                est_z = float(np.median(patch)) if patch.size > 0 else az
                if est_z > 0.2 and 0.70 <= (az / est_z) <= 1.35:
                    ratios.append(az / est_z)
            if ratios:
                z_map = z_map * float(np.clip(np.median(ratios), 0.35, 2.8))
        return np.clip(z_map, 0.3, 80.0).astype(np.float32)

    def _stereo_depth(self, left_pil: Image.Image, right_pil: Image.Image) -> np.ndarray:
        lg = cv2.cvtColor(np.array(left_pil), cv2.COLOR_RGB2GRAY)
        rg = cv2.cvtColor(np.array(right_pil), cv2.COLOR_RGB2GRAY)
        rd = self.stereo.compute(lg, rg).astype(np.float32) / 16.0
        disp = np.where(rd > 0.5, rd, 0.5)
        return np.clip((self.focal_px * self.baseline_m) / disp, 0.3, 25.0)

    def estimate_depth(self, frame_input, anchors=None) -> np.ndarray:
        return self.get_depth_map(frame_input, anchors=anchors)

    @staticmethod
    def sample_box_depth(depth_map: np.ndarray, xyxy) -> float:
        h, w = depth_map.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
        dx, dy = max(1, (x2 - x1) // 4), max(1, (y2 - y1) // 4)
        cx1, cx2 = max(0, min(w - 1, x1 + dx)), max(1, min(w, x2 - dx))
        cy1, cy2 = max(0, min(h - 1, y1 + dy)), max(1, min(h, y2 - dy))
        patch = depth_map[cy1:max(cy1 + 1, cy2), cx1:max(cx1 + 1, cx2)]
        return float(np.median(patch)) if patch.size > 0 else 3.0

    def pixel_to_3d(self, u: float, v: float, z: float, w: int, h: int) -> np.ndarray:
        return np.array([(u - w / 2.0) * z / self.focal_px, (h / 2.0 - v) * z / self.focal_px, z], dtype=np.float32)


class Simple3DTracker:
    """Универсальный 3D-трекер с памятью перекрытий."""
    def __init__(self, threshold_m: float = 2.5, max_missing_ticks: int = 30):
        self.tracks: Dict[int, np.ndarray] = {}
        self._meta: Dict[int, dict] = {}
        self.next_id: int = 1
        self.threshold: float = float(threshold_m)
        self.max_missing_ticks: int = int(max_missing_ticks)
        self._step_counter: int = 0

    def prune_stale(self, current_tick: Optional[int] = None):
        tk = self._step_counter if current_tick is None else int(current_tick)
        for tid in [t for t, m in self._meta.items() if (tk - m["last_tick"]) > self.max_missing_ticks]:
            self._meta.pop(tid, None)
            self.tracks.pop(tid, None)

    @staticmethod
    def _aniso_dist(a: np.ndarray, b: np.ndarray) -> float:
        dx, dy, dz = float(a[0] - b[0]), float(a[1] - b[1]), float(a[2] - b[2]) * 0.35
        return float(np.sqrt(dx * dx + dy * dy + dz * dz))

    def match(self, coords_3d: np.ndarray, exclude_ids=None, cls_name: Optional[str] = None,
              rgb: Optional[np.ndarray] = None, essence: Optional[np.ndarray] = None,
              tick: Optional[int] = None) -> int:
        excl = exclude_ids or set()
        tk = self._step_counter if tick is None else int(tick)
        c_norm = (essence / float(np.linalg.norm(essence))) if (essence is not None and float(np.linalg.norm(essence)) > 1e-6) else None
        best_id, best_cost = None, self.threshold
        for tid, pos in self.tracks.items():
            if tid in excl:
                continue
            meta = self._meta.get(tid)
            if meta is not None:
                if (tk - meta["last_tick"]) > self.max_missing_ticks:
                    continue
                if cls_name and meta.get("cls") and meta["cls"] != cls_name:
                    continue
            d = self._aniso_dist(coords_3d, pos)
            if d > self.threshold * 1.25:
                continue
            cost = d
            if meta is not None:
                if rgb is not None and meta.get("rgb") is not None:
                    cost += 0.85 * float(np.linalg.norm(rgb - meta["rgb"]))
                if c_norm is not None and meta.get("ess") is not None and len(c_norm) == len(meta["ess"]):
                    cost += 0.70 * max(0.0, 1.0 - float(np.dot(c_norm, meta["ess"])))
            if cost < best_cost:
                best_cost, best_id = cost, tid

        if best_id is None:
            best_id = self.next_id
            self.next_id += 1
            self._meta[best_id] = {"cls": cls_name, "rgb": rgb.copy() if rgb is not None else None,
                                   "ess": c_norm.copy() if c_norm is not None else None, "last_tick": tk}
        else:
            m = self._meta.setdefault(best_id, {"cls": cls_name, "rgb": None, "ess": None, "last_tick": tk})
            m["last_tick"] = tk
            if cls_name:
                m["cls"] = cls_name
            if rgb is not None:
                m["rgb"] = rgb.copy() if m["rgb"] is None else (0.75 * m["rgb"] + 0.25 * rgb)
            if c_norm is not None:
                ne = c_norm.copy() if m["ess"] is None else (0.75 * m["ess"] + 0.25 * c_norm)
                m["ess"] = ne / (float(np.linalg.norm(ne)) + 1e-6)
        self.tracks[best_id] = coords_3d.copy()
        return best_id

    def end_frame(self):
        self._step_counter += 1
        self.prune_stale(self._step_counter)


class VisionSensoryAdapter(BaseAdapter):
    """Чистый универсальный видео-адаптер v7.4.0 (только видимые данные: 3D, скорость, цвет RGB, CLIP и ярлык)."""
    modality = "vision"
    source_type_id = 4

    def __init__(self, detector, clip_adapter, depth_provider, tracker,
                 compensate_camera: bool = True, min_conf: float = 0.42, clip_refresh_every: int = 1,
                 stabilizer=None, background_flow: bool = True):
        self.detector = detector
        self.clip = clip_adapter
        self.depth = depth_provider
        self.tracker = tracker
        self.min_conf = float(min_conf)
        self.clip_refresh_every = max(1, int(clip_refresh_every))
        self._frame_num: int = 0
        self.cam_comp = CameraMotionCompensator() if compensate_camera else None
        self._prev_state: Dict[int, Tuple[float, np.ndarray]] = {}
        self.last_object_colors: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.last_cam_pan_px: Tuple[float, float] = (0.0, 0.0)
        # SceneStabilizer (hvwe.ego_motion): собственное движение по консенсусу треков, сглаживание, якоря. None = как раньше.
        self.stabilizer = stabilizer
        self.last_raw_pulses: list = []     # копии до стабилизации (для повторного прогона/сравнения)
        self.bg_flow = BackgroundFlow() if background_flow else None
        self.last_bg = None                 # пары точек фона прошлый/текущий кадр (для своего движения)

    def poll(self, rgb_image, timestamp: float) -> list:
        """rgb_image — кадр (PIL/массив) или список кадров стенда (sensors.Image; стерео — левый, правый)."""
        depth_map = None
        if isinstance(rgb_image, (list, tuple)):                     # a11: источник глубины сам готовит кадр (ректификация)
            rgb_image, depth_map = self.depth.prepare(rgb_image)
            rgb_image = rgb_image if isinstance(rgb_image, Image.Image) else Image.fromarray(np.asarray(rgb_image))
        rgb_arr = np.asarray(rgb_image)
        dets = self.detector(rgb_image, verbose=False)[0]
        pulses = list()
        # a12b: кадр без объектов детектора больше не сбрасывает точки фона (раньше bg_flow.reset() стирал номера
        # ориентиров, и карта теряла привязку). Пустой кадр идёт обычным путём: поток фона с пустым списком рамок,
        # стабилизация, _finish.

        depth_map = self.depth.get_depth_map(rgb_image) if depth_map is None else depth_map
        h_img, w_img = depth_map.shape[:2]

        raw_items, fg_boxes = [], []
        for box in (dets.boxes if dets.boxes is not None else []):
            conf = float(box.conf[0])
            if conf < self.min_conf:
                continue
            xyxy = box.xyxy[0].cpu().numpy()
            cls_name = str(dets.names[int(box.cls[0])]).strip().lower()
            x1 = max(0, min(w_img - 1, int(xyxy[0])))
            y1 = max(0, min(h_img - 1, int(xyxy[1])))
            x2 = max(x1 + 1, min(w_img, int(xyxy[2])))
            y2 = max(y1 + 1, min(h_img, int(xyxy[3])))
            raw_items.append((x1, y1, x2, y2, cls_name, conf))
            fg_boxes.append((x1, y1, x2, y2))

        self.last_bg = self.bg_flow.step(rgb_arr, depth_map, fg_boxes, self.depth.focal_px) if self.bg_flow is not None else None
        dx_cam_px, dy_cam_px, dt_cam = (0.0, 0.0, 0.0)
        if self.cam_comp is not None:
            dx_cam_px, dy_cam_px, dt_cam = self.cam_comp.estimate_pan_px(rgb_arr, timestamp, fg_boxes=fg_boxes)
            self.last_cam_pan_px = (dx_cam_px, dy_cam_px)

        used_tracks = set()
        for (x1, y1, x2, y2, cls_name, conf) in raw_items:
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            z = float(self.depth.sample_box_depth(depth_map, (x1, y1, x2, y2)))
            coords = self.depth.pixel_to_3d(cx, cy, z, w_img, h_img)

            is_tall = (y2 - y1) > 1.3 * (x2 - x1)
            all_rgb, up_rgb, lo_rgb = extract_wb_object_rgb(rgb_arr, x1, y1, x2, y2, is_tall=is_tall)
            main_rgb = up_rgb if is_tall else all_rgb

            need_clip = (self.clip_refresh_every <= 1) or (self._frame_num % self.clip_refresh_every == 0)
            if need_clip:
                crop = rgb_image.crop((x1, y1, x2, y2))
                ess = self.clip.encode_image(crop)
                track_id = self.tracker.match(coords, exclude_ids=used_tracks, cls_name=cls_name, rgb=main_rgb, essence=ess)
                used_tracks.add(track_id)
                ess = self.clip.encode_image(crop, ext_ref=track_id)
            else:
                track_id = self.tracker.match(coords, exclude_ids=used_tracks, cls_name=cls_name, rgb=main_rgb, essence=None)
                used_tracks.add(track_id)
                cached = getattr(self.clip, "_ema_cache", {}).get(track_id)
                if cached is not None:
                    ess = cached
                else:
                    crop = rgb_image.crop((x1, y1, x2, y2))
                    ess = self.clip.encode_image(crop, ext_ref=track_id)
            self.last_object_colors[track_id] = (all_rgb, up_rgb, lo_rgb)

            vel = None
            prev = self._prev_state.get(track_id)
            if prev is not None:
                dt_s = float(timestamp) - prev[0]
                if dt_s > 1e-4:
                    raw_v = ((coords - prev[1]) / dt_s).astype(np.float32)
                    if dt_cam > 1e-4:
                        raw_v[0] -= (dx_cam_px * z / self.depth.focal_px) / dt_cam
                        raw_v[1] -= (-dy_cam_px * z / self.depth.focal_px) / dt_cam
                    vel = raw_v
            self._prev_state[track_id] = (float(timestamp), coords.copy())

            hx = max(0.05, 0.5 * (x2 - x1) * z / self.depth.focal_px)
            hy = max(0.05, 0.5 * (y2 - y1) * z / self.depth.focal_px)
            hz = min(hx, hy)

            props = np.full(8, np.nan, dtype=np.float32)
            props[0:3] = main_rgb[:3]

            pulses.append(SensoryPulse(
                source_type_id=self.source_type_id, external_ref=track_id, timestamp=float(timestamp),
                coords=coords, velocity=vel, half_extents=np.array([hx, hy, hz], dtype=np.float32),
                mass=None, is_agent=None, essence_vector=ess, confidence=conf,
                frame_id="ego", modality="vision",
                uncertainty=PolarUncertainty(mode="cartesian", sigma=(0.06 + 0.05 * z, 0.06 + 0.05 * z, 0.06 + 0.05 * z)),   # a12: рамка ~5% дальности поперёк; вдоль — уточняет карта (k_d)
                name=cls_name, props=props,
            ))

        self._frame_num += 1
        self.tracker.end_frame()
        return self._finish(pulses, timestamp)

    def _finish(self, pulses, timestamp):
        import dataclasses
        self.last_raw_pulses = [dataclasses.replace(p, coords=p.coords.copy(),
                                                    velocity=None if p.velocity is None else p.velocity.copy()) for p in pulses]
        if self.stabilizer is None:
            return pulses
        shift = None
        if self.cam_comp is not None and pulses:
            zmed = float(np.median([p.coords[2] for p in pulses]))
            shift = np.array([self.last_cam_pan_px[0] * zmed / self.depth.focal_px, 0.0])
        return self.stabilizer.process(pulses, timestamp, fallback_shift=shift, bg=self.last_bg)
