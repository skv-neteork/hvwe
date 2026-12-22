"""a12b: кадр без объектов детектора не сбрасывает точки фона (номера ориентиров живут дальше)."""
import numpy as np
from PIL import Image
from hvwe_adapters.vision_yolo_clip import VisionSensoryAdapter, Simple3DTracker


class _Depth:
    focal_px = 100.0
    metric = True

    def get_depth_map(self, img):
        return np.linspace(3.0, 8.0, 160, dtype=np.float32)[None].repeat(120, 0)   # не «насыщенная» глубина


class _Empty:
    boxes = None


class _Det:
    def __call__(self, img, verbose=False):
        return [_Empty()]


def _frame(shift, seed=0):
    rng = np.random.default_rng(seed)
    base = (rng.random((120, 200)) * 255).astype(np.uint8)
    img = base[:, shift:shift + 160]
    return Image.fromarray(np.repeat(img[..., None], 3, 2))


def test_empty_detections_keep_background_ids():
    ad = VisionSensoryAdapter(_Det(), None, _Depth(), Simple3DTracker(), compensate_camera=False)
    ad.poll(_frame(0), 0.0)
    ad.poll(_frame(2), 0.1)
    assert ad.last_bg is not None and len(ad.bg_flow.ids) >= 8
    ids_before = set(ad.bg_flow.ids.tolist())
    ad.poll(_frame(4), 0.2)                      # детектор ничего не нашёл
    assert ad.bg_flow.prev is not None           # фон не сброшен
    assert ad.last_bg is not None
    ad.poll(_frame(6), 0.3)
    ids_after = set(ad.last_bg[3].tolist())
    assert len(ids_before & ids_after) >= 8      # те же ориентиры фона продолжают жить


def test_empty_detections_return_no_pulses():
    ad = VisionSensoryAdapter(_Det(), None, _Depth(), Simple3DTracker(), compensate_camera=False)
    assert ad.poll(_frame(0), 0.0) == []
