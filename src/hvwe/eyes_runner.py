# HVWE eyes3 — глаза кормят ядро 3D-мира (a13). Запуск в Colab (T4):  %run /content/hvwe_eyes3_colab_cell.py
# Глаза работают на каждом кадре и не строят свою карту: сначала ПРОСТРАНСТВО (пол, стены, потолок, стыки, двери — SegFormer ADE20K),
# потом объекты (YOLO-pose + BoT-SORT/ReID для людей, YOLO-World для остального). Мир — ядро hvwe: SceneStabilizer + VectorMap +
# StaticnessModel (поза камеры по ориентирам, постоянство, физический шлюз, правило аномалии, ограничения движения, запросы к глазам).
# Настройки (os.environ, всё необязательно):
#   HVWE_VIDEO        путь или шаблон (glob, с **), HVWE_VIDEO_SEC / HVWE_VIDEO_START — отрывок, с
#   HVWE_VIDEO_OUTDOOR  '1' улица / '0' помещение / 'auto' (по разметке первого кадра: небо/дорога -> улица)
#   HVWE_VIDEO_EXTRA  доп. классы через запятую; HVWE_E3_FPS (5) — частота ядра; HVWE_E3_SEG_S (2) — полная разметка пространства
#   HVWE_E3_FOV (70) — угол обзора, град; HVWE_E3_BLINK_EVERY (0) — принудительное моргание каждые N кадров ядра
#   HVWE_E3_OCR=1 — номера (easyocr, если стоит), HVWE_E3_VLM=1 — VLM для незнакомых (заглушка), HVWE_OUT — папка выхода
import os, io, sys, glob, json, time, math, base64, tarfile, subprocess, gc, re, traceback, collections
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
E = os.environ.get
DRY = E('HVWE_DRY', '0') == '1'
BASE = E('HVWE_OUT', '/content/drive/MyDrive/hvwe_vsibench')
if BASE.startswith('/content/drive') and not os.path.isdir('/content/drive/MyDrive'):
    from google.colab import drive
    drive.mount('/content/drive')
WORK = E('HVWE_WORK', '/content/hvwe_vsi_work')
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f'[{(time.time() - T0) / 60:5.1f} мин]', *a, flush=True)


VIDEO = E('HVWE_VIDEO', '')
if any(c in VIDEO for c in '*?['):
    _m = sorted(glob.glob(VIDEO, recursive=True))
    if not _m:
        raise SystemExit('не найдено видео по шаблону: ' + VIDEO)
    VIDEO = _m[0]
if not VIDEO or not os.path.exists(VIDEO):
    raise SystemExit('задай os.environ["HVWE_VIDEO"] — путь к ролику (нет: %r)' % VIDEO)
VSTART, VSEC = float(E('HVWE_VIDEO_START', '0') or 0), float(E('HVWE_VIDEO_SEC', '0') or 0)
EYES_CFG = None
CFG = dict(fps=float(E('HVWE_E3_FPS', '5')), seg_s=float(E('HVWE_E3_SEG_S', '2')), fov=float(E('HVWE_E3_FOV', '70')),
           blink_every=int(E('HVWE_E3_BLINK_EVERY', '0')), blur_ratio=float(E('HVWE_E3_BLINK_BLUR_RATIO', '0.18')), calib_frames=25, free_f=E('HVWE_E3_FREE_F', '1') == '1', size_conf=0.4, scale_n=10, scale_s=30.0, budget=4, look_conf=0.15, pose_conf=0.35, obj_conf=float(E('HVWE_E3_MIN_CONF', '0.18')),
           eyes_only=E('HVWE_E3_EYES_ONLY', '0') == '1', horizons=(0.2, 0.5, 1.0), confirm_n=int(E('HVWE_E3_CONFIRM_FRAMES', '3')), ghost_sigma=6.0, px_err=2.0,
           fixed_inl=0.75, fixed_res=0.035, rekey_every=5, rekey_max=50, pitch_default=15.0, h_default=1.5, posture_max=2.5,
           voxel_size=float(E('HVWE_E3_VOXEL_SIZE', '0.20')), confirm_prob=float(E('HVWE_E3_CONFIRM_PROB', '0.65')),
           max_miss=int(E('HVWE_E3_MAX_MISS', '10')), assoc_dist=float(E('HVWE_E3_ASSOC_DIST', '1.20')),
           plaus_min=float(E('HVWE_E3_PLAUS_MIN', '0.20')),
           ocr=E('HVWE_E3_OCR', '0') == '1', vlm=E('HVWE_E3_VLM', '0') == '1',
           pose=E('HVWE_E3_POSE', 'yolov8m-pose.pt'), yolo=E('HVWE_YOLO', 'yolov8x-worldv2.pt'),
           seg=E('HVWE_E3_SEG', 'nvidia/segformer-b1-finetuned-ade-512-512'))
_stem = re.sub(r'[^0-9A-Za-zЀ-ӿ_-]+', '_', os.path.splitext(os.path.basename(VIDEO))[0]).strip('_')[:60] or 'video'
OUT = os.path.join(BASE, 'eyes3', _stem + (f'_s{VSTART:g}' if VSTART else '') + (f'_d{VSEC:g}' if VSEC else ''))
os.makedirs(OUT, exist_ok=True)


def has(mod):
    return subprocess.run([sys.executable, '-c', 'import ' + mod], capture_output=True).returncode == 0


if E('HVWE_NO_PIP', '0') != '1':
    for mod, spec in (('ultralytics', 'ultralytics'), ('transformers', 'transformers'), ('lap', 'lap')):
        if not has(mod):
            log('ставлю', spec); subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', spec], check=True)
    if not has('clip'):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'git+https://github.com/ultralytics/CLIP.git'], check=True)

import numpy as np
import cv2
import torch

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cpu' and not DRY:
    raise SystemExit('Нет GPU. Среда выполнения -> Сменить тип среды -> T4 GPU.')
for _n, _v in list(globals().items()):                       # модели прошлого %run в этом сеансе — прочь из памяти
    if not _n.startswith('_') and (isinstance(_v, torch.nn.Module) or (type(_v).__module__ or '').split('.')[0] in ('ultralytics', 'transformers')):
        del globals()[_n]
gc.collect()
if DEV == 'cuda':
    torch.cuda.empty_cache()

from hvwe.contracts import SensoryPulse, EyeRequestQueue, PolarUncertainty
from hvwe.camera_geom import (calibrate_from_people, classify_camera_motion, floor_point, height_from_depth, pitch_roll, rc2w_from_up, resolve_fixed_camera_mode, rot_zoom_from_homography,
                              to_pixel, up_from_pitch_roll, up_from_vps, vanishing_points, vertical_plane_point)
from hvwe.ego_motion import SceneStabilizer
from hvwe.eyes import (
    DEFAULT_DEPTH_KF_MAX_DT_S,
    DEFAULT_DEPTH_KF_ROT_DEG,
    DEFAULT_DEPTH_KF_TRANS_M,
    DEFAULT_ZMAX_M,
    build_universal_vocab,
    clamp_focal_length_px,
    depth_focal_scale_factor,
    detect_upright_rotation_cw_deg,
    extract_depth_and_focal,
    gravity_orientation_from_pose,
    is_metric_depth_model,
    load_poses,
    parse_eyes_runner_args,
    resolve_depth_model_id,
    resolve_focal_length_px,
    resolve_geometry_mode,
    rotate_pose_track_upright,
    should_run_depth_keyframe,
    should_use_known_scale,
)
from hvwe.ground import fit_floor, fit_floor_6dof, ray_floor, posture, known_scale, height_above, is_object_on_floor, KNOWN_SIZE
from hvwe.sdk import RightHemisphere
from hvwe.unified_eyes import Detection3D, FramePacket, UnifiedEyes, UnifiedEyesConfig
from hvwe_adapters.vision_yolo_clip import BackgroundFlow
log('ядро hvwe v0.3.0 unified-eyes | устройство', DEV, '| видео', os.path.basename(VIDEO), '| выход', OUT)

# ---------------------------------------------------------------- модели (глаза)
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SegformerForSemanticSegmentation

seg_proc = AutoImageProcessor.from_pretrained(CFG['seg'])
seg_net = SegformerForSemanticSegmentation.from_pretrained(CFG['seg']).to(DEV).eval()
ID2L = {int(k): v.lower() for k, v in seg_net.config.id2label.items()}
LAYOUT = {'floor': {'floor', 'flooring', 'rug', 'carpet', 'mat', 'road', 'route', 'sidewalk', 'pavement', 'path', 'earth', 'ground',
                    'grass', 'field', 'sand', 'stage', 'court', 'land', 'runway', 'dirt track'},
          'indoor_only': {'floor', 'flooring', 'rug', 'carpet', 'mat', 'ceiling', 'cabinet', 'bed', 'sofa', 'couch', 'desk', 'wardrobe', 'chandelier', 'sconce'},
          'nature_cue': {'sky', 'grass', 'earth', 'ground', 'field', 'sand', 'land', 'dirt track', 'path', 'tree', 'plant', 'flora', 'plant life',
                         'mountain', 'mount', 'rock', 'stone', 'water', 'river', 'sea', 'lake', 'waterfall', 'palm', 'hill', 'animal', 'animate being', 'flower', 'bush'},
          'street_cue': {'road', 'route', 'sidewalk', 'pavement', 'car', 'bus', 'truck', 'streetlight', 'traffic light'},
          'wall': {'wall', 'building', 'edifice', 'fence', 'railing', 'Curtain', 'curtain', 'screen', 'board', 'poster', 'mirror', 'column', 'pillar'},
          'ceiling': {'ceiling'}, 'door': {'door', 'double door', 'stairway', 'staircase', 'stairs', 'steps', 'escalator'},
          'window': {'window', 'windowpane'}, 'sky': {'sky'}}
LAB = {g: np.array([i for i, n in ID2L.items() if any(x == n or x in n.split(', ') for x in names)]) for g, names in LAYOUT.items()}
for _g, _names in [('stairs', ['stairs', 'stairway', 'staircase', 'step']), ('ground', ['road', 'sidewalk', 'grass', 'earth', 'path', 'field', 'ground'])]:
    if _g not in LAB:
        LAB[_g] = np.array([i for i, n in ID2L.items() if any(x == n or x in n.split(', ') for x in _names)])


def segment(rgb):
    """Пространство: метки ADE20K -> маски групп (пол, стена, потолок, дверь, окно, небо) в разрешении кадра/2."""
    with torch.no_grad():
        x = seg_proc(images=rgb, return_tensors='pt').to(DEV)
        lg = seg_net(**x).logits[0].argmax(0).cpu().numpy().astype(np.int32)
    h, w = rgb.shape[0] // 2, rgb.shape[1] // 2
    lab = cv2.resize(lg, (w, h), interpolation=cv2.INTER_NEAREST)
    return {g: np.isin(lab, ids) if len(ids) else np.zeros((h, w), bool) for g, ids in LAB.items()}


cap = cv2.VideoCapture(VIDEO)
FPS_V = cap.get(cv2.CAP_PROP_FPS) or 25.0
NF = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
_POSES_PATH, _REQ_GEOM_MODE = parse_eyes_runner_args()
EXT_POSES = load_poses(_POSES_PATH, initial_cam_height_m=0.0) if _POSES_PATH else None
_ORIENT_PROP = getattr(cv2, 'CAP_PROP_ORIENTATION_META', None)
_CV2_ORIENT_META = float(cap.get(_ORIENT_PROP) or 0.0) if _ORIENT_PROP is not None else 0.0
UPRIGHT_ROT_CW_DEG = 0
if EXT_POSES is not None and abs(_CV2_ORIENT_META) < 1e-3:
    UPRIGHT_ROT_CW_DEG = detect_upright_rotation_cw_deg(EXT_POSES)
    if UPRIGHT_ROT_CW_DEG != 0:
        EXT_POSES = rotate_pose_track_upright(EXT_POSES, UPRIGHT_ROT_CW_DEG)
        log(f'авто-поворот кадров по IMU: +{UPRIGHT_ROT_CW_DEG}° CW (cv2_orientation_meta={_CV2_ORIENT_META:.1f})')
_ROT_CV2_CODE = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}.get(UPRIGHT_ROT_CW_DEG)


def _rot_frame(fr):
    if fr is None or _ROT_CV2_CODE is None:
        return fr
    return cv2.rotate(fr, _ROT_CV2_CODE)


cap.set(cv2.CAP_PROP_POS_MSEC, VSTART * 1000.0)
ok, first = cap.read()
if not ok:
    raise SystemExit('не читается видео')
first = _rot_frame(first)
H, W = first.shape[:2]
F_PX = max(W, H) / (2.0 * math.tan(math.radians(CFG['fov']) / 2.0))
KK = (F_PX, W / 2.0, H / 2.0)
m0 = segment(cv2.cvtColor(first, cv2.COLOR_BGR2RGB))
od = E('HVWE_VIDEO_OUTDOOR', 'auto')
# Оцениваем тип среды по 4 кадрам отрезка (защита от крупного плана / боке на первом кадре!)
_probe_masks = [m0]
_cur_pos_f = cap.get(cv2.CAP_PROP_POS_FRAMES)
_v_start = float(E('HVWE_VIDEO_START', '0') or 0)
_v_sec = float(E('HVWE_VIDEO_SEC', '0') or 0)
for _dt_p in (5.0, 15.0, 30.0):
    if _v_sec <= 0 or _dt_p < _v_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, (_v_start + _dt_p) * 1000.0)
        _ok_p, _fr_p = cap.read()
        if _ok_p:
            _fr_p = _rot_frame(_fr_p)
            _probe_masks.append(segment(cv2.cvtColor(_fr_p, cv2.COLOR_BGR2RGB)))
cap.set(cv2.CAP_PROP_POS_FRAMES, _cur_pos_f)

_sky_share  = float(np.mean([m['sky'].mean() for m in _probe_masks]))
_nat_share  = float(np.mean([m['nature_cue'].mean() for m in _probe_masks]))
_str_share  = float(np.mean([m['street_cue'].mean() for m in _probe_masks]))
_ind_share  = float(np.mean([m['indoor_only'].mean() for m in _probe_masks]))
_wall_share = float(np.mean([m['wall'].mean() for m in _probe_masks]))
_ceil_share = float(np.mean([m['ceiling'].mean() for m in _probe_masks]))
print(f"[СРЕДА 4 кадра] sky={_sky_share:.3f} nature={_nat_share:.3f} street={_str_share:.3f} indoor={_ind_share:.3f} wall={_wall_share:.3f} ceil={_ceil_share:.3f}")

OUTDOOR = bool(_sky_share > 0.025 or _str_share > 0.05 or (_nat_share > _ind_share and _ceil_share < 0.02)) if od == 'auto' else (od == '1')
DEPTH_ID = resolve_depth_model_id(E('HVWE_DEPTH_ID', ''), outdoor=OUTDOOR)
METRIC_DEPTH = is_metric_depth_model(DEPTH_ID)
USE_KNOWN_SCALE = should_use_known_scale(DEPTH_ID, env_known_scale=E('HVWE_KNOWN_SCALE', ''))
_d_dtype = torch.float16 if DEV == 'cuda' else torch.float32
dproc = AutoImageProcessor.from_pretrained(DEPTH_ID)
try:
    dnet = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID, dtype=_d_dtype).to(DEV).eval()
except TypeError:
    dnet = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID, torch_dtype=_d_dtype).to(DEV).eval()
_d_param_dtype = next(dnet.parameters()).dtype
ZMAX = float(E('HVWE_ZMAX', str(DEFAULT_ZMAX_M)))


def depth(rgb, return_focal=False):
    with torch.no_grad():
        x = dproc(images=rgb, return_tensors='pt').to(DEV)
        x = {k: (v.to(dtype=_d_param_dtype) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in x.items()}
        out = dnet(**x)
        if hasattr(out, 'predicted_depth') and torch.is_tensor(out.predicted_depth):
            out.predicted_depth = out.predicted_depth.float()
        if hasattr(out, 'field_of_view') and torch.is_tensor(out.field_of_view):
            out.field_of_view = out.field_of_view.float()
        d_arr, f_est = extract_depth_and_focal(
            dproc, out, (H, W),
            resize_fn=lambda a, wh: cv2.resize(a, wh, interpolation=cv2.INTER_LINEAR),
        )
    return (d_arr, f_est) if return_focal else d_arr


import ultralytics
_tdir = os.path.join(os.path.dirname(ultralytics.__file__), 'cfg', 'trackers')
TRK = os.path.join(WORK, 'botsort_reid.yaml')
open(TRK, 'w').write(open(os.path.join(_tdir, 'botsort.yaml')).read().replace('with_reid: False', 'with_reid: True'))
pose_net = YOLO(CFG['pose'])
obj_net = YOLO(CFG['yolo'])
VOCAB = build_universal_vocab(
    classes=E('HVWE_E3_CLASSES', ''),
    extra_classes=E('HVWE_VIDEO_EXTRA', ''),
)
RUN_BALL = False
obj_net.set_classes(VOCAB)
ball_net = None
log(f'кадр {W}x{H}, {FPS_V:.1f} к/с, f={F_PX:.0f}px | {"улица" if OUTDOOR else "помещение"} | глубина {DEPTH_ID.split("/")[-1]} | словарь {VOCAB}')

# ---------------------------------------------------------------- приметы (подпись) — дешёвые признаки рамки
def _lab(img, x1, y1, x2, y2):
    c = img[max(0, int(y1)):max(int(y1) + 1, int(y2)), max(0, int(x1)):max(int(x1) + 1, int(x2))]
    if c.size == 0:
        return np.zeros(3)
    return cv2.cvtColor(c.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64).mean(0) / 255.0


def signature(bgr, b, kp):
    """Верх/низ/обувь (Lab), голова (волосы: тёмные/светлые), кожа (тон лица/рук), доля высоты головы — веса решает ядро."""
    x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1
    up = _lab(bgr, x1 + .25 * w, y1 + .2 * h, x2 - .25 * w, y1 + .5 * h)
    lo = _lab(bgr, x1 + .25 * w, y1 + .55 * h, x2 - .25 * w, y1 + .85 * h)
    sh = _lab(bgr, x1 + .2 * w, y1 + .9 * h, x2 - .2 * w, y2)
    hd = _lab(bgr, x1 + .3 * w, y1, x2 - .3 * w, y1 + .08 * h)
    sk = _lab(bgr, kp[0, 0] - .06 * w, kp[0, 1] - .03 * h, kp[0, 0] + .06 * w, kp[0, 1] + .03 * h) if kp is not None else np.zeros(3)
    return np.concatenate([up, lo, sh, hd[:1], sk[:2], [w / max(h, 1.0)]]).astype(np.float32)


def vlm_describe(crop, cls, _cache={}):
    """Незнакомый объект -> VLM (Florence-2 / Qwen2-VL-2B), один раз на класс, с кэшем. Выключено по умолчанию: заглушка."""
    if not CFG['vlm']:
        return None
    return _cache.setdefault(cls, {'cls': cls, 'note': 'VLM-заглушка: подключить Florence-2'})


ocr = None
if CFG['ocr']:
    try:
        import easyocr
        ocr = easyocr.Reader(['en'], gpu=DEV == 'cuda')
    except Exception as e:
        log('OCR недоступен:', e)


def _pulse(ref, X, he, name, conf, vec=None):
    return SensoryPulse(source_type_id=4, external_ref=int(ref), timestamp=0.0, coords=np.asarray(X, np.float32),
                        velocity=np.zeros(3, np.float32), essence_vector=vec, confidence=float(conf), frame_id='ego', modality='vision',
                        half_extents=np.asarray(he, np.float32), name=name)



# ---------------------------------------------------------------- пространство первым: линии пола, горизонт, фокус, высота камеры
def floor_segments(gray, fmask, min_len=15):
    """Отрезки линий (разметка, доски, плитка, бордюры) внутри маски пола (кадр/2 -> пиксели кадра)."""
    try:
        lsd = cv2.createLineSegmentDetector()
        segs = lsd.detect(gray)[0]
        segs = np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4)
    except Exception:
        e = cv2.Canny(gray, 60, 160)
        segs = cv2.HoughLinesP(e, 1, np.pi / 360, 40, minLineLength=min_len, maxLineGap=4)
        segs = np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float64)
    if not len(segs):
        return segs
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    m = cv2.dilate(fmask.astype(np.uint8), np.ones((7, 7), np.uint8))
    mx = np.clip(((segs[:, 0] + segs[:, 2]) / 4).astype(int), 0, m.shape[1] - 1)
    my = np.clip(((segs[:, 1] + segs[:, 3]) / 4).astype(int), 0, m.shape[0] - 1)
    return segs[(L >= min_len) & (m[my, mx] > 0)]


def floor_pixels(fmask, boxes, n=600, seed=0):
    fm = fmask.copy()
    for x1, y1, x2, y2 in boxes:
        fm[int(y1) // 2:int(y2) // 2 + 1, int(x1) // 2:int(x2) // 2 + 1] = False
    ys, xs = np.nonzero(fm)
    if len(ys) > n:
        sel = np.random.default_rng(seed).choice(len(ys), n, replace=False); ys, xs = ys[sel], xs[sel]
    return xs * 2 + 1, ys * 2 + 1


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
CX, CY = W / 2.0, H / 2.0
_F_DEFAULT = F_PX
_EXT_INTR0 = EXT_POSES.intrinsics_for_frame(0, target_w=W, target_h=H) if EXT_POSES is not None else None
EXT_F_PX = float(_EXT_INTR0.fx) if _EXT_INTR0 is not None else None
GEO = {'f_src': 'fov default', 'up_src': None, 'h_src': None, 'fallback': [], 'upright_rotation_cw_deg': int(UPRIGHT_ROT_CW_DEG)}
g0 = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
g0_eq = _CLAHE.apply(g0)
D0, F_DEPTH0 = depth(cv2.cvtColor(first, cv2.COLOR_BGR2RGB), return_focal=True)
F_PX, GEO['f_src'] = resolve_focal_length_px(
    default_focal_px=_F_DEFAULT, width=W, height=H, depth_focal_px=F_DEPTH0, external_focal_px=EXT_F_PX
)
if GEO['f_src'] in ('external', 'depth_pro'):
    if F_DEPTH0 is not None:
        GEO['f_depth_pro'] = round(float(F_DEPTH0), 1)
    KK = (F_PX, W / 2.0, H / 2.0)
_DEPTH_FOCAL_SCALE = (
    depth_focal_scale_factor(F_PX, F_DEPTH0)
    if (METRIC_DEPTH and GEO['f_src'] == 'external' and F_DEPTH0 is not None)
    else 1.0
)
if abs(_DEPTH_FOCAL_SCALE - 1.0) > 1e-4:
    D0 = D0 * _DEPTH_FOCAL_SCALE
    GEO['depth_focal_scale'] = round(float(_DEPTH_FOCAL_SCALE), 4)
segs0 = floor_segments(g0, m0['floor'])
MAX_ROLL = float(E('HVWE_MAX_ROLL', '12.0'))
vps0 = vanishing_points(segs0) if len(segs0) >= 8 else []
# ---------------------------------------------------------------- камера на месте или движется? (невязка модели «только поворот»)
def lk_homography(g1, g2, mask=None, n=400):
    p0 = cv2.goodFeaturesToTrack(g1, n, 0.01, 7, mask=mask)
    if p0 is None or len(p0) < 15:
        return None, 0.0, 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None, winSize=(31, 31), maxLevel=4)
    ok_ = st.ravel() == 1
    if ok_.sum() < 15:
        return None, 0.0, 0
    Hm, inl = cv2.findHomography(p0[ok_], p1[ok_], cv2.RANSAC, 2.0)
    if Hm is None:
        return None, 0.0, 0
    return Hm, float(inl.mean()), int(inl.sum())


pre, prev_g, k_, feet_s, head_s, lean_s = [], g0_eq, 0, [], [], []
step_f = max(1, int(round(FPS_V / CFG['fps'])))
fr = first
while len(pre) < CFG['calib_frames']:
    rp_ = pose_net.predict(fr, classes=[0], conf=CFG['pose_conf'], verbose=False)[0]     # люди для самокалибровки (без заданного роста)
    if rp_.boxes is not None and len(rp_.boxes):
        for bb, kp in zip(rp_.boxes.xyxy.cpu().numpy(), rp_.keypoints.data.cpu().numpy()):
            if kp[15, 2] > 0.3 and kp[16, 2] > 0.3 and kp[0, 2] > 0.3:
                feet_s.append((0.5 * (kp[15, 0] + kp[16, 0]), max(kp[15, 1], kp[16, 1]))); head_s.append((kp[0, 0], kp[0, 1])); lean_s.append(True)
    ro_ = obj_net.predict(fr, conf=0.3, verbose=False)[0]                      # + рамки людей детектора (макушка = верх рамки)
    if ro_.boxes is not None:
        for bb, cc in zip(ro_.boxes.xyxy.cpu().numpy(), ro_.boxes.cls.cpu().numpy()):
            if ro_.names[int(cc)] == 'person' and bb[3] < 0.98 * H and bb[1] > 0.02 * H:
                feet_s.append((0.5 * (bb[0] + bb[2]), bb[3])); head_s.append((0.5 * (bb[0] + bb[2]), bb[1])); lean_s.append(False)
    for _ in range(step_f):
        ok, fr = cap.read()
    if not ok:
        break
    fr = _rot_frame(fr)
    g = _CLAHE.apply(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    Hm, inr, _n = lk_homography(prev_g, g)
    if Hm is not None:
        pre.append((inr, rot_zoom_from_homography(Hm, F_PX, CX, CY)[2]))
    prev_g = g
_cam_motion = classify_camera_motion(pre, min_inlier_ratio=CFG['fixed_inl'], max_rot_residual=CFG['fixed_res'])
FIXED = resolve_fixed_camera_mode(
    bool(_cam_motion['fixed']),
    camera_env=E('HVWE_E3_CAMERA', 'auto'),
    pose_mode=(EXT_POSES.pose_mode if (EXT_POSES is not None and EXT_POSES.poses) else None),
)
cap.set(cv2.CAP_PROP_POS_MSEC, VSTART * 1000.0)
ok, first = cap.read()
first = _rot_frame(first)
# наклон и фокус: (0) прямой 6-DoF / 3-DoF gravity из внешней позы; иначе визуально: (1) люди; (2) горизонт по линиям пола; (3) пол по глубине
_p0_grav = (
    EXT_POSES.pose_for_frame(0, fallback_t=VSTART)
    if (EXT_POSES is not None and EXT_POSES.poses and EXT_POSES.pose_mode in ('pose_6dof', 'rotation_3dof'))
    else None
)
if _p0_grav is not None:
    F_PX, GEO['f_src'] = resolve_focal_length_px(
        default_focal_px=_F_DEFAULT, width=W, height=H, depth_focal_px=F_DEPTH0, external_focal_px=EXT_F_PX
    )
    KK = (F_PX, W / 2.0, H / 2.0)
    UP0, RC0, _p0, _r0 = gravity_orientation_from_pose(_p0_grav.R_c2w)
    GEO['up_src'] = 'pose_6dof_gravity' if EXT_POSES.pose_mode == 'pose_6dof' else 'rotation_3dof_gravity'
    GEO['people_samples'] = len(feet_s)
else:
    UP0, f_vp = up_from_vps(vps0, F_PX, CX, CY, W)
    GEO['pitch_vp'] = round(pitch_roll(rc2w_from_up(UP0))[0], 1) if UP0 is not None else None
    F_PX, GEO['f_src'] = resolve_focal_length_px(
        default_focal_px=_F_DEFAULT, width=W, height=H, depth_focal_px=F_DEPTH0, vp_focal_px=f_vp, external_focal_px=EXT_F_PX
    )
    cal = calibrate_from_people(
        feet_s, head_s, CX, CY, W, H,
        f_fixed=(F_PX if GEO['f_src'] in ('external', 'depth_pro', 'vanishing points') else None),
        f0=F_PX, lean=lean_s, allow_free_f=CFG['free_f'],
    )
    GEO['people_samples'] = len(feet_s)
    if cal is not None:
        GEO['pitch_people'] = cal[0]
        F_PX, GEO['f_src'] = resolve_focal_length_px(
            default_focal_px=_F_DEFAULT, width=W, height=H,
            depth_focal_px=F_DEPTH0, vp_focal_px=f_vp, people_focal_px=cal[1], external_focal_px=EXT_F_PX,
        )
        UP0, GEO['up_src'] = up_from_pitch_roll(cal[0]), f'people self-calibration ({len(feet_s)} samples)'
    KK = (F_PX, W / 2.0, H / 2.0)
    if cal is not None:
        pass
    elif UP0 is not None:
        GEO['up_src'] = f'horizon from {len(segs0)} floor lines'
    else:
        us, vs = floor_pixels(m0['floor'], [])
        z = D0[vs.clip(0, H - 1), us.clip(0, W - 1)]
        kz = (z > 0.3) & (z < 0.9 * ZMAX)
        fl0 = fit_floor(np.stack([(us - CX) * z / F_PX, (CY - vs) * z / F_PX, z], 1)[kz]) if kz.sum() > 30 else None
        if fl0 is not None:
            n_ = fl0['n']; UP0 = np.array([n_[0], -n_[1], n_[2]]); GEO['up_src'] = 'floor plane from depth'
        pr_ = pitch_roll(rc2w_from_up(UP0))[0] if UP0 is not None else None
        if UP0 is None or not (-5.0 < pr_ < 80.0):
            th = math.radians(CFG['pitch_default'])
            UP0 = np.array([0.0, -math.cos(th), -math.sin(th)]); GEO['up_src'] = 'default pitch'; GEO['fallback'].append('pitch')
    RC0 = rc2w_from_up(UP0)
    _p0, _r0 = pitch_roll(RC0)
    if abs(_r0) > MAX_ROLL or not (-5.0 < _p0 < 80.0):
        _safe_p = _p0 if (-5.0 < _p0 < 80.0) else CFG['pitch_default']
        UP0 = up_from_pitch_roll(_safe_p, 0.0)
        RC0 = rc2w_from_up(UP0)
        GEO['fallback'].append(f'roll_clamped_from_{_r0:.1f}deg')
us, vs = floor_pixels(m0['floor'], [])
_h_bounds = (0.40, 3.00) if not FIXED else (0.30, 30.0)
H_CAM = None
_INIT_FLOOR_Y_WORLD = None
if (
    EXT_POSES is not None
    and EXT_POSES.poses
    and EXT_POSES.pose_mode == 'pose_6dof'
    and len(us)
):
    _p0_ext = EXT_POSES.pose_for_frame(0, fallback_t=VSTART)
    if _p0_ext is not None:
        _z0 = D0[vs.clip(0, H - 1), us.clip(0, W - 1)]
        _kz0 = (_z0 > 0.3) & (_z0 < 0.95 * ZMAX)
        if int(_kz0.sum()) >= 12:
            _fpts0 = np.stack([(us - CX) * _z0 / F_PX, (CY - vs) * _z0 / F_PX, _z0], 1)[_kz0]
            _fl0_6dof = fit_floor_6dof(_fpts0, _p0_ext.R_c2w, _p0_ext.t_c2w, height_bounds=_h_bounds)
            if _fl0_6dof is not None:
                H_CAM = float(_fl0_6dof['cam_h'])
                _INIT_FLOOR_Y_WORLD = float(_fl0_6dof['floor_y_world'])
                GEO['h_src'] = '6dof world floor'
if H_CAM is None:
    H_CAM = height_from_depth(us, vs, D0[vs.clip(0, H - 1), us.clip(0, W - 1)], F_PX, CX, CY, RC0, bounds=_h_bounds) if len(us) else None
    GEO['h_src'] = 'mono depth of floor'
if H_CAM is None or not (_h_bounds[0] <= H_CAM <= _h_bounds[1]):
    H_CAM, GEO['h_src'] = CFG['h_default'], 'default'; GEO['fallback'].append('height')
if (
    EXT_POSES is not None
    and EXT_POSES.poses
    and EXT_POSES.pose_mode != 'pose_6dof'
    and abs(float(EXT_POSES.poses[0].t_c2w[1])) < 0.25
):
    EXT_POSES = load_poses(_POSES_PATH, initial_cam_height_m=H_CAM)
    if UPRIGHT_ROT_CW_DEG != 0:
        EXT_POSES = rotate_pose_track_upright(EXT_POSES, UPRIGHT_ROT_CW_DEG)
GEOM_MODE = resolve_geometry_mode(
    _REQ_GEOM_MODE,
    has_poses=(EXT_POSES is not None and bool(EXT_POSES.poses)),
    has_depth=True,
    cam_motion_ok=True,
)


pr0 = pitch_roll(RC0)
log(f'камера: {"на месте (поворот+зум)" if FIXED else "движется (карта ориентиров)"} | inl {np.median([a for a, _ in pre]) if pre else 0:.2f} '
    f'res {np.median([b for _, b in pre]) if pre else 0:.3f} | f={F_PX:.0f}px ({GEO["f_src"]}) | наклон {pr0[0]:.1f}° крен {pr0[1]:.1f}° '
    f'({GEO["up_src"]}) | высота {H_CAM:.2f} м ({GEO["h_src"]})' + (f' | ЗАПАСНЫЕ ЗНАЧЕНИЯ: {GEO["fallback"]}' if GEO['fallback'] else ''))


class CamRot:
    """Камера на месте: поза кадра = поворот + фокус относительно опорного кадра; цепочка LK + сверка ORB с опорой (без дрейфа)."""
    def __init__(self, g, rc, f):
        self.orb = cv2.ORB_create(1500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.rc, self.f, self.n, self.bad, self.rekeys, self.orb_ok = rc, f, 0, 0, 0, 0
        self._key(g, rc, f, None)

    def _key(self, g, rc, f, mask):
        self.key_g, self.key_rc, self.key_f = g, rc, f
        self.key_kp, self.key_des = self.orb.detectAndCompute(g, mask)
        self.H_k = np.eye(3); self.prev_g, self.since = g, 0

    def step(self, g, mask):
        self.n += 1; self.since += 1
        Hp, _, nin = lk_homography(self.prev_g, g, mask)
        Hk = Hp @ self.H_k if Hp is not None else None
        if self.since % CFG['rekey_every'] == 0 or Hk is None:
            kp, des = self.orb.detectAndCompute(g, mask)
            if des is not None and self.key_des is not None and len(kp) > 20:
                mt = self.bf.match(self.key_des, des)
                if len(mt) >= 20:
                    a = np.float32([self.key_kp[m.queryIdx].pt for m in mt]); b = np.float32([kp[m.trainIdx].pt for m in mt])
                    Ho, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
                    if Ho is not None and inl.sum() >= 40:
                        Hk = Ho; self.orb_ok += 1
        self.prev_g = g
        if Hk is None:
            self.bad += 1
            return self.rc, self.f
        R, f2, res = rot_zoom_from_homography(Hk, self.key_f, CX, CY)
        if res > CFG['fixed_res'] * 3 or not (0.2 * self.key_f < f2 < 5 * self.key_f):
            self.bad += 1
            return self.rc, self.f
        self.H_k, self.rc, self.f = Hk, self.key_rc @ R.T, f2
        if self.since >= CFG['rekey_max']:                  # опора устарела (камера ушла далеко) — новая опора
            self._key(g, self.rc, self.f, mask); self.rekeys += 1
        return self.rc, self.f


def yaw2(rc):
    fw = rc @ np.array([0.0, 0.0, 1.0])
    n = math.hypot(fw[0], fw[2]) or 1.0
    fx, fz = fw[0] / n, fw[2] / n
    return np.array([[fz, fx], [-fx, fz]])


# ---------------------------------------------------------------- главный цикл: единые 3D-глаза v0.3.0
EYES_CFG = UnifiedEyesConfig(
    fps=CFG['fps'],
    fov_deg=CFG['fov'],
    voxel_size_m=CFG['voxel_size'],
    confirm_frames=CFG['confirm_n'],
    confirm_prob=CFG['confirm_prob'],
    min_det_conf=CFG['obj_conf'],
    max_miss_in_view=CFG['max_miss'],
    ghost_sigma_max=CFG['ghost_sigma'],
    assoc_dist_m=CFG['assoc_dist'],
    plausibility_min=CFG['plaus_min'],
    max_depth_m=ZMAX,
    cam_height_m=H_CAM,
)
unified = UnifiedEyes(config=EYES_CFG, hemisphere=None)
if _INIT_FLOOR_Y_WORLD is not None:
    unified.structure.ground_y = float(_INIT_FLOOR_Y_WORLD)
stab = unified.stabilizer
unified.fov_half_tan = (W / 2.0) / F_PX
stab.fov_half_tan = (W / 2.0) / F_PX
DB_WORLD = E('HVWE_DB_PATH', os.path.join(E('HVWE_OUT', '/content/drive/MyDrive/hvwe_vsibench'), 'hvwe_world.db'))
hemisphere = RightHemisphere(memory_path=DB_WORLD, vector_dim=512, dt=1.0 / max(1.0, float(CFG.get('fps', E('HVWE_E3_FPS', '5.0')))), geometry_mode=GEOM_MODE)
_topo_win_ess = collections.deque(maxlen=10)
if hasattr(hemisphere, 'hippocampus'):
    _sdb = hemisphere.hippocampus.db
    _sdb.execute('CREATE TABLE IF NOT EXISTS video_sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, video_name TEXT, space_id INTEGER)')
    _vname = os.path.basename(VIDEO)
    _last_s = _sdb.execute('SELECT video_name, space_id FROM video_sessions ORDER BY id DESC LIMIT 1').fetchone()
    _max_wp = _sdb.execute('SELECT COALESCE(MAX(space_id), 1) FROM world_places').fetchone()[0]
    hemisphere._max_space_id = max(int(getattr(hemisphere, '_max_space_id', 1)), int(_max_wp))
    if _last_s is None or _last_s[0] != _vname:
        _fresh_sid = hemisphere._max_space_id + 1
        hemisphere.reset_working_scene(new_space_id=_fresh_sid)
        hemisphere._max_space_id = _fresh_sid
        _sdb.execute('INSERT INTO video_sessions (video_name, space_id) VALUES (?, ?)', (_vname, _fresh_sid))
        _sdb.commit()
        log(f'[TOPO] новое видео {_vname} -> старт в новом узле #{_fresh_sid}')
_topo_room_ess = []
_topo_room_bps = set()
_topo_diff_streak = 0
_VOX_SZ = float(EYES_CFG.voxel_size_m)
_VOX_CLS = {'wall': 1, 'floor': 2, 'ceiling': 3, 'structure': 1}
_space_sky = {}
callosum_llm = None
probed_classes = {}
callosum_ms_total = 0.0
if E('HVWE_E3_CALLOSUM', '0') == '1' and not CFG['eyes_only'] and not DRY:
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from hvwe.tensor_callosum import FastNativeCallosumLLM
        _c_mid = E('HVWE_CALLOSUM_MODEL', 'Qwen/Qwen2.5-3B-Instruct')
        _bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        class _EdgeBk:
            def __init__(self):
                self.tokenizer = AutoTokenizer.from_pretrained(_c_mid)
                self.model = AutoModelForCausalLM.from_pretrained(_c_mid, quantization_config=_bnb, device_map='auto').eval()
        callosum_llm = FastNativeCallosumLLM(_EdgeBk())
        log('Callosum бортовая LLM подключена:', _c_mid)
    except Exception as _ce:
        log('Callosum отключён (ошибка загрузки):', _ce)
hemi_times_ms = []
cort_route_totals = {'threat_physics': 0, 'social_utility': 0, 'novelty_sleep': 0}
detail_attached_hits = 0
detail_crop_items = 0
queue, bgf = EyeRequestQueue(), BackgroundFlow()
cam = CamRot(g0_eq, RC0, F_PX) if FIXED else None
RC, FT = RC0, F_PX
OBJ_BASE, BALL_BASE = 1_000_000, 2_000_000
floor, masks, last_seg, force_geo = None, m0, -1e9, True
_default_scale_src = f'metric depth ({DEPTH_ID.split("/")[-1]})' if (METRIC_DEPTH and not USE_KNOWN_SCALE) else 'mono depth (camera height)'
scale, scale_src, kscale, scale_used = float(_DEPTH_FOCAL_SCALE), _default_scale_src, [], collections.Counter()
traj = collections.defaultdict(list)        # итоговый объект ядра -> [(t, x, z, predicted, vx, vz, label)]
raw_by_ref = collections.defaultdict(list)  # итоговый объект -> сырые наблюдения глаз (t, x, z)
raw_trk = collections.defaultdict(list)     # номер трекера -> сырые наблюдения (t, x, z, у края кадра)
trk_ids = collections.defaultdict(set)
stature = collections.defaultdict(list); posture_h = collections.defaultdict(list); sigs = {}
layout_w, court_w, floor_w, look_hits, pose_rejected = [], [], [], 0, 0
timing = collections.defaultdict(float); n_core = n_frames = n_blink = 0
_DEPTH_KF_TRANS_M = float(E('HVWE_DEPTH_KF_TRANS_M', str(DEFAULT_DEPTH_KF_TRANS_M)))
_DEPTH_KF_ROT_DEG = float(E('HVWE_DEPTH_KF_ROT_DEG', str(DEFAULT_DEPTH_KF_ROT_DEG)))
_DEPTH_KF_MAX_DT_S = float(E('HVWE_DEPTH_KF_MAX_DT_S', str(DEFAULT_DEPTH_KF_MAX_DT_S)))
_last_depth_R, _last_depth_t, _last_depth_time = None, None, None
D = None
depth_keyframes = 0
depth_skipped = 0
lap_med, balls_prev, ball_next, ball_dets = None, [], 0, 0
t_end = VSTART + VSEC if VSEC > 0 else 1e18
next_core, dt_core = VSTART, 1.0 / CFG['fps']
frame = first


def lift(u, v, D):
    """Пиксель опоры -> (координаты для ядра (камера, y вверх), мир x,z или None, дальность, σ м). Пол — по геометрии, не по глубине."""
    if FIXED:
        q = floor_point(u, v, FT, CX, CY, RC, H_CAM)
        if q is None:
            return None
        P, dist = q
        if dist > ZMAX: return None
        c = yaw2(RC).T @ np.array([P[0], P[2]])
        sg = float(np.clip(0.1 + CFG['px_err'] * dist * dist / (FT * H_CAM), 0.1, 3.0))
        return np.array([c[0], -H_CAM, c[1]]), np.array([P[0], P[2]]), dist, sg
    X = ray_floor(u, v, (FT, CX, CY), floor) if floor is not None else None
    if X is None or float(np.linalg.norm(X)) > ZMAX or X[2] <= 0.3:
        zz = float(D[int(np.clip(v - 1, 0, H - 1)), int(np.clip(u, 0, W - 1))])
        X = np.array([(u - CX) * zz / FT, (CY - v) * zz / FT, zz]); sg = 0.06 + 0.1 * zz
    else:
        hh = max(0.3, floor['cam_h']); dd = float(np.linalg.norm(X))
        sg = float(np.clip(0.1 + CFG['px_err'] * dd * dd / (FT * hh), 0.1, 3.0))
    return X, None, float(np.linalg.norm(X)), sg


def lift_depth(u, v, D):
    """Предмет не на полу (мяч, кольцо): точка по глубине. -> (ядро, мир x,z|None, высота над полом|None, дальность)."""
    zz = float(D[int(np.clip(v, 0, H - 1)), int(np.clip(u, 0, W - 1))])
    r = np.array([(u - CX) / FT, (v - CY) / FT, 1.0]) * zz
    if FIXED:
        Pw = RC @ r + np.array([0.0, H_CAM, 0.0])
        c = yaw2(RC).T @ np.array([Pw[0], Pw[2]])
        return np.array([c[0], Pw[1] - H_CAM, c[1]]), np.array([Pw[0], Pw[2]]), float(Pw[1]), zz
    X = np.array([r[0], -r[1], zz])
    return X, None, (height_above(X, floor) if floor is not None else None), zz


def world_of(xz_core):
    return stab.R @ xz_core + stab.T


try:
    while frame is not None:
        t = VSTART + n_frames / FPS_V
        if t > t_end:
            break
        n_frames += 1
        if t + 1e-6 >= next_core:
            next_core += dt_core
            n_core += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(gray, (160, int(160 * H / W)))
            lv = cv2.Laplacian(g, cv2.CV_64F).var()
            lap_med = lv if lap_med is None else 0.95 * lap_med + 0.05 * lv
            if (CFG['blink_every'] and n_core % CFG['blink_every'] == 0) or lv < CFG['blur_ratio'] * lap_med:
                if not CFG['eyes_only']:
                    unified.step(FramePacket(timestamp=t, is_blur=True))   # моргание: мир живёт прогнозом
                n_blink += 1
            else:
                # Внешняя 6-DoF / 3-DoF поза (до глубины — нужна для motion-adaptive gating DepthPro)
                _cam_pose_override = None
                _ext_is_6dof = False
                if EXT_POSES is not None:
                    _f_intr = EXT_POSES.intrinsics_for_frame(n_frames - 1, target_w=W, target_h=H)
                    if _f_intr is not None:
                        FT = float(_f_intr.fx)
                        unified.fov_half_tan = (W / 2.0) / FT
                        stab.fov_half_tan = (W / 2.0) / FT
                    _ext_pose = EXT_POSES.pose_for_frame(n_frames - 1, fallback_t=t)
                    if _ext_pose is not None:
                        if EXT_POSES.pose_mode == 'pose_6dof':
                            _cam_pose_override = (_ext_pose.R_c2w, _ext_pose.t_c2w)
                            _ext_is_6dof = True
                        else:
                            # rotation_3dof (raw IMU): keep gravity-aligned rotation while VO estimates translation
                            _cam_pose_override = (_ext_pose.R_c2w, None)
                a = time.time()
                orr = obj_net.track(frame, persist=True, tracker=TRK, conf=CFG['obj_conf'], verbose=False)[0]   # детектор+трекер только на core-кадрах после blur-фильтра
                timing['detect+track'] += time.time() - a; a = time.time()
                if force_geo or t - last_seg >= CFG['seg_s']:    # пространство: полная разметка в начале и периодически
                    masks, last_seg, force_geo = segment(rgb), t, False
                    timing['segment'] += time.time() - a; a = time.time()
                _run_depth_kf = should_run_depth_keyframe(
                    curr_R=(_cam_pose_override[0] if _ext_is_6dof and _cam_pose_override is not None else None),
                    curr_t=(_cam_pose_override[1] if _ext_is_6dof and _cam_pose_override is not None else None),
                    curr_time=t,
                    last_R=_last_depth_R,
                    last_t=_last_depth_t,
                    last_time=_last_depth_time,
                    is_6dof=_ext_is_6dof,
                    has_prev_depth=(D is not None),
                    trans_thresh_m=_DEPTH_KF_TRANS_M,
                    rot_thresh_deg=_DEPTH_KF_ROT_DEG,
                    max_dt_s=_DEPTH_KF_MAX_DT_S,
                )
                if _run_depth_kf:
                    D = depth(rgb) if scale == 1.0 else (depth(rgb) * scale)
                    depth_keyframes += 1
                    if _ext_is_6dof and _cam_pose_override is not None:
                        _last_depth_R = np.asarray(_cam_pose_override[0], dtype=np.float64).copy()
                        _last_depth_t = np.asarray(_cam_pose_override[1], dtype=np.float64).copy()
                        _last_depth_time = float(t)
                    timing['depth'] += time.time() - a; a = time.time()
                else:
                    depth_skipped += 1
                ob = orr.boxes
                ab = ob.xyxy.cpu().numpy() if ob is not None and len(ob) else np.zeros((0, 4))
                acls = [orr.names[int(c)] for c in ob.cls.cpu().numpy()] if len(ab) else []
                aconf = ob.conf.cpu().numpy() if len(ab) else np.zeros(0)
                aids = ob.id.cpu().numpy().astype(int) if len(ab) and ob.id is not None else -np.arange(1, len(ab) + 1)
                isp = np.array([c_ == 'person' for c_ in acls], bool)
                boxes, pconf, pids = ab[isp], aconf[isp], aids[isp]
                oboxes, oconf, oids = ab[~isp], aconf[~isp], aids[~isp]
                ocls = [c_ for c_, f_ in zip(acls, isp) if not f_]
                # Структурные 3D-точки среды (пол, стены, потолок) в координатах камеры — всегда активны
                _surf_pts, _surf_lbls = [], []
                if masks is not None:
                    _vsid = int(getattr(hemisphere, 'current_space_id', 1) or 1)
                    if 'sky' in masks and float(masks['sky'].mean()) > 0.05:
                        _space_sky[_vsid] = True
                    _obj_mask = np.zeros(masks['floor'].shape, dtype=bool)
                    for x1, y1, x2, y2 in ab:
                        _obj_mask[max(0, int(y1) // 2):int(y2) // 2 + 1, max(0, int(x1) // 2):int(x2) // 2 + 1] = True
                    for _sname in ('floor', 'wall', 'ceiling'):
                        _mm = masks.get(_sname)
                        if _mm is None or not _mm.any():
                            continue
                        _clean_m = _mm & (~_obj_mask)
                        _ys, _xs = np.where(_clean_m[::12, ::12])
                        if not len(_ys):
                            continue
                        _u = (_xs * 24 + 1).astype(np.float64).clip(0, W - 1)
                        _v = (_ys * 24 + 1).astype(np.float64).clip(0, H - 1)
                        _z = D[_v.astype(int), _u.astype(int)].astype(np.float64)
                        _ok = (_z > 0.35) & (_z < 0.9 * ZMAX)
                        if not np.any(_ok):
                            continue
                        _u, _v, _z = _u[_ok], _v[_ok], _z[_ok]
                        _pts_c = np.stack([(_u - CX) * _z / FT, (CY - _v) * _z / FT, _z], axis=1)
                        _surf_pts.append(_pts_c)
                        _surf_lbls.extend([_sname] * len(_pts_c))
                _surf_arr = np.vstack(_surf_pts) if _surf_pts else None
                # поза камеры: только по пространству (пол/стены/потолок), без людей и предметов
                lay = cv2.resize((masks['floor'] | masks['wall'] | masks['ceiling']).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) * 255
                for x1, y1, x2, y2 in ab:
                    lay[max(0, int(y1) - 4):int(y2) + 4, max(0, int(x1) - 4):int(x2) + 4] = 0
                if lay.mean() < 255 * 0.05:
                    lay = None
                if EXT_POSES is None and FIXED:
                    RC, FT = cam.step(_CLAHE.apply(gray), lay)
                    _cam_pose_override = (yaw2(RC), np.array([0.0, 0.0, H_CAM], dtype=np.float64))
                    _ext_is_6dof = True
                    unified.fov_half_tan = (W / 2.0) / FT
                    stab.fov_half_tan = (W / 2.0) / FT
                timing['camera'] += time.time() - a; a = time.time()
                if len(boxes) > 0:
                    pr = pose_net.predict(frame, classes=[0], conf=CFG['pose_conf'], verbose=False)[0]   # скелеты — к рамкам людей по IoU
                    timing['pose'] += time.time() - a; a = time.time()
                    pk = pr.keypoints.data.cpu().numpy() if pr.boxes is not None and len(pr.boxes) and pr.keypoints is not None else np.zeros((0, 17, 3))
                    pb = pr.boxes.xyxy.cpu().numpy() if len(pk) else np.zeros((0, 4))
                else:
                    pk = np.zeros((0, 17, 3))
                    pb = np.zeros((0, 4))
                kps = []
                for b in boxes:
                    j, best = -1, 0.5
                    if len(pb):
                        ix = np.clip(np.minimum(b[2], pb[:, 2]) - np.maximum(b[0], pb[:, 0]), 0, None) * np.clip(np.minimum(b[3], pb[:, 3]) - np.maximum(b[1], pb[:, 1]), 0, None)
                        iou = ix / ((b[2] - b[0]) * (b[3] - b[1]) + (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]) - ix + 1e-9)
                        j = int(np.argmax(iou)); best = iou[j]
                    kps.append(pk[j] if j >= 0 and best > 0.5 else None)
                if not FIXED:                                       # движущаяся камера: пол по маске + глубине (RANSAC / 6-DoF world floor)
                    us, vs = floor_pixels(masks['floor'], list(ab), 400, n_core)
                    z = D[vs.clip(0, H - 1), us.clip(0, W - 1)]
                    kz = (z > 0.3) & (z < 0.95 * ZMAX)
                    fpts = np.stack([(us - CX) * z / FT, (CY - vs) * z / FT, z], 1)[kz]
                    if _ext_is_6dof and _cam_pose_override is not None and np.asarray(_cam_pose_override[0]).shape == (3, 3):
                        _R6, _t6 = _cam_pose_override[0], _cam_pose_override[1]
                        fl = fit_floor_6dof(fpts, _R6, _t6, height_bounds=EYES_CFG.cam_height_bounds)
                        if fl is not None:
                            _fy_w = (
                                0.85 * float(floor['floor_y_world']) + 0.15 * float(fl['floor_y_world'])
                                if (floor is not None and 'floor_y_world' in floor)
                                else float(fl['floor_y_world'])
                            )
                            _ch = float(_t6[1]) - _fy_w
                            floor = {
                                'n': fl['n'],
                                'd': -_ch,
                                'cam_h': _ch,
                                'floor_y_world': _fy_w,
                                'pitch_deg': fl['pitch_deg'],
                                'inliers': fl['inliers'],
                            }
                            unified.structure.ground_y = float(_fy_w)
                            GEO['h_src'] = '6dof world floor'
                        elif floor is not None and 'floor_y_world' in floor:
                            _fy_w = float(floor['floor_y_world'])
                            _ch = float(_t6[1]) - _fy_w
                            _n_cam = _R6.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
                            _n_cam = _n_cam / max(1e-9, float(np.linalg.norm(_n_cam)))
                            floor = {
                                'n': _n_cam,
                                'd': -_ch,
                                'cam_h': _ch,
                                'floor_y_world': _fy_w,
                                'pitch_deg': float(np.degrees(np.arctan2(_n_cam[2], _n_cam[1]))),
                                'inliers': floor.get('inliers', 0.0),
                            }
                    else:
                        fl = fit_floor(fpts)
                        floor = ({'n': (0.85*floor['n']+0.15*fl['n'])/np.linalg.norm(0.85*floor['n']+0.15*fl['n']), 'd': 0.85*floor['d']+0.15*fl['d'], 'cam_h': 0.9*floor['cam_h']+0.1*fl['cam_h']} if (fl and floor) else (fl or floor))
                        if floor is not None:
                            _h_lo, _h_hi = EYES_CFG.cam_height_bounds
                            if _h_lo <= floor['cam_h'] <= _h_hi:
                                unified.cam_h = float(np.clip(0.85 * unified.cam_h + 0.15 * float(floor['cam_h']), _h_lo, _h_hi))
                    if not _ext_is_6dof:
                        bg = bgf.step(rgb, D, [tuple(b) for b in ab], FT)
                        if bg is not None and len(fpts) >= 12:
                            bg = tuple(bg[:8]) + (fpts,)
                    else:
                        bg = None
                else:
                    bg, fl = None, True
                pulses, dets_3d, po_map, raw_now = [], [], {}, {}
                for b, kp, pid, c in zip(boxes, kps, pids, pconf):
                    x1, y1, x2, y2 = b
                    foot = None
                    if kp is not None and kp[15, 2] > 0.3 and kp[16, 2] > 0.3:
                        foot = (0.5 * (kp[15, 0] + kp[16, 0]), max(kp[15, 1], kp[16, 1]))
                    u, v = foot if foot is not None else (0.5 * (x1 + x2), y2)     # опора: середина лодыжек, иначе низ рамки
                    L = lift(u, v, D)
                    if L is None:
                        continue
                    X, Pw, dist, sg = L
                    wm = (x2 - x1) * dist / FT
                    po = None
                    if kp is not None:
                        if FIXED:
                            Pf = np.array([Pw[0], 0.0, Pw[1]])
                            k3 = [vertical_plane_point(kp[i, 0], kp[i, 1], FT, CX, CY, RC, H_CAM, Pf) for i in range(17)]
                            if all(q is not None for q in k3):
                                po = posture(np.array(k3), kp[:, 2], {'n': np.array([0.0, 1.0, 0.0]), 'd': 0.0})
                        elif floor is not None:
                            zz = float(X[2])
                            k3 = np.stack([(kp[:, 0] - CX) * zz / FT, (CY - kp[:, 1]) * zz / FT, np.full(17, zz)], 1)
                            po = posture(k3, kp[:, 2], floor)
                        if po and po['posture_h'] and (po['posture_h'] > CFG['posture_max'] or (po['stature'] and po['posture_h'] > 1.2 * po['stature'])):
                            po = None; pose_rejected += 1
                    hm = (po['posture_h'] if po and po['posture_h'] else (y2 - y1) * dist / FT)
                    sig_v = signature(frame, b, kp)
                    center_c = np.array([X[0], X[1] + 0.5 * hm, X[2]], dtype=np.float64)
                    dets_3d.append(Detection3D(
                        label='person', center_cam=center_c, half_extents=np.array([wm / 2, hm / 2, wm / 2], dtype=np.float64),
                        confidence=float(c), track_hint=int(pid), uncertainty_m=float(sg), essence_vector=sig_v,
                        bbox_2d=(float(x1), float(y1), float(x2), float(y2)),
                    ))
                    pl = _pulse(pid, X, (wm / 2, hm / 2, wm / 2), 'person', c, sig_v)
                    pl.uncertainty = PolarUncertainty('ground', (sg, sg, sg))
                    pulses.append(pl); po_map[int(pid)] = po
                    edge = x1 < 0.02 * W or x2 > 0.98 * W or y1 < 0.02 * H or y2 > 0.98 * H
                    raw_now[int(pid)] = (Pw, edge)
                for b, cl, c, oid in zip(oboxes, ocls, oconf, oids):
                    x1, y1, x2, y2 = b
                    ks = KNOWN_SIZE.get(cl)
                    uc = 0.5 * (x1 + x2)
                    L_fl = lift(uc, y2, D)
                    X_d, Pw_d, hgt_d, dist_d = lift_depth(uc, 0.5 * (y1 + y2), D)
                    _, _, h_bot, _ = lift_depth(uc, min(H - 1.0, float(y2)), D)
                    _fm = masks.get('floor') if masks is not None else None
                    _bot_on_fm = bool(_fm[int(np.clip(y2 / 2, 0, _fm.shape[0] - 1)), int(np.clip(uc / 2, 0, _fm.shape[1] - 1))]) if _fm is not None else None
                    on_floor = is_object_on_floor(
                        floor_dist=(L_fl[2] if L_fl is not None else None),
                        depth_dist=dist_d,
                        bottom_height_above_floor=h_bot,
                        bottom_on_floor_mask=_bot_on_fm,
                        size_kind=(ks[0] if ks else None),
                    )
                    L = L_fl if on_floor else None
                    if L is not None:
                        X, Pw, dist, sg = L
                    else:
                        X, Pw, hgt, dist = X_d, Pw_d, hgt_d, dist_d; sg = 0.06 + 0.1 * dist
                    wm, hm = (x2 - x1) * dist / FT, (y2 - y1) * dist / FT
                    if USE_KNOWN_SCALE and ks and c >= CFG['size_conf']:
                        meas = {'height': hm, 'len': max(wm, hm), 'diam': wm}.get(ks[0])
                        if ks[0] == 'h_above_floor':
                            meas = lift_depth(0.5 * (x1 + x2), y1, D)[2]
                        if meas and meas > 0:
                            if max(x2 - x1, y2 - y1) >= 24: kscale.append((meas, ks[1])); scale_used[cl] += 1
                    if cl == 'door' and c >= CFG['size_conf']:
                        Ld = lift(0.5 * (x1 + x2), y2, D)
                        if Ld is not None:
                            wd = Ld[1] if Ld[1] is not None else world_of(np.array([Ld[0][0], Ld[0][2]]))
                            if all(math.hypot(wd[0] - d[0], wd[1] - d[1]) > 1.0 for d in stab.exit_zones):
                                stab.exit_zones.append((float(wd[0]), float(wd[1]), max(0.8, wm)))
                    center_c = np.array([X[0], X[1] + (0.5 * hm if L is not None else 0.0), X[2]], dtype=np.float64)
                    dets_3d.append(Detection3D(
                        label=cl, center_cam=center_c, half_extents=np.array([wm / 2, hm / 2, wm / 2], dtype=np.float64),
                        confidence=float(c), track_hint=int(OBJ_BASE + oid), uncertainty_m=float(sg),
                        bbox_2d=(float(x1), float(y1), float(x2), float(y2)),
                    ))
                    pl = _pulse(OBJ_BASE + oid, X, (wm / 2, hm / 2, wm / 2), cl, c)
                    pl.uncertainty = PolarUncertainty('ground', (sg, sg, sg))
                    pulses.append(pl)
                if n_core % 10 == 1:                                 # линии пространства для вида сверху: стыки пол/стена, линии пола
                    jn = masks['floor'] & cv2.dilate(masks['wall'].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                    jy, jx = np.nonzero(jn[::3, ::3])
                    for yy, xx in list(zip(jy * 6, jx * 6))[::max(1, len(jy) // 30)]:
                        Lj = lift(float(xx), float(yy), D)
                        if Lj is not None:
                            layout_w.append(Lj[1] if Lj[1] is not None else world_of(np.array([Lj[0][0], Lj[0][2]])))
                    for s_ in floor_segments(gray, masks['floor'])[:60]:
                        La, Lb = lift(s_[0], s_[1], D), lift(s_[2], s_[3], D)
                        if La is not None and Lb is not None:
                            wa = La[1] if La[1] is not None else world_of(np.array([La[0][0], La[0][2]]))
                            wb = Lb[1] if Lb[1] is not None else world_of(np.array([Lb[0][0], Lb[0][2]]))
                            if np.linalg.norm(wa - wb) < 15:
                                court_w.append((wa, wb))
                    fu, fv = floor_pixels(masks['floor'], list(ab), 80, n_core)
                    for uu, vv in zip(fu, fv):
                        Lf = lift(float(uu), float(vv), D)
                        if Lf is not None and Lf[2] < 60:
                            floor_w.append(Lf[1] if Lf[1] is not None else world_of(np.array([Lf[0][0], Lf[0][2]])))
                timing['lift'] += time.time() - a; a = time.time()
                if CFG['eyes_only']:
                    outp = []
                else:
                    _u_step = unified.step(FramePacket(
                        timestamp=t, detections=dets_3d,
                        surface_points_cam=_surf_arr, surface_labels=_surf_lbls if _surf_arr is not None else None,
                        bg_flow=bg, camera_pose_world=_cam_pose_override, is_blur=False,
                    ))
                    outp = _u_step['confirmed_pulses']
                if not CFG['eyes_only']:
                    _th0 = time.perf_counter()
                    _world_pulses = []
                    _ref_coords = {}
                    for _sp in outp:                                 # строго только подтверждённые объекты WorldMap
                        _r_id = int(_sp.external_ref)
                        _c_w = np.asarray(_sp.coords, dtype=np.float32).copy()
                        _he_y = float(_sp.half_extents[1]) if _sp.half_extents is not None else 0.35
                        _c_w[1] = max(_he_y, float(_c_w[1]) if float(_c_w[1]) > 0.05 else _he_y)
                        _ref_coords[_r_id] = _c_w
                        _world_pulses.append(SensoryPulse(
                            source_type_id=4, external_ref=_r_id, timestamp=float(t),
                            coords=_c_w, velocity=_sp.velocity, essence_vector=_sp.essence_vector,
                            confidence=float(_sp.confidence), frame_id='world', half_extents=_sp.half_extents,
                            name=_sp.name, is_agent=_sp.is_agent, predicted=int(getattr(_sp, 'predicted', 0)),
                        ))

                    if locals().get('req_detail') and locals().get('pboxes'):
                        for _d_ref in list(req_detail)[:2]:
                            _pb = pboxes.get(_d_ref)
                            if _pb is not None and _d_ref in _ref_coords:
                                _x1, _y1, _x2, _y2 = max(0, int(_pb[0])), max(0, int(_pb[1])), min(W, int(_pb[2])), min(H, int(_pb[3]))
                                if (_x2 - _x1) >= 32 and (_y2 - _y1) >= 48:
                                    _crop = frame[_y1:_y2, _x1:_x2]
                                    _dr = obj_net.predict(_crop, imgsz=320, conf=0.25, verbose=False)[0]
                                    if _dr.boxes is not None and len(_dr.boxes):
                                        for _ci in range(min(2, len(_dr.boxes))):
                                            _cname = VOCAB[int(_dr.boxes.cls[_ci])]
                                            if _cname != 'person':
                                                detail_crop_items += 1
                                                _d_ext = 9_000_000 + int(_d_ref) * 10 + _ci
                                                _world_pulses.append(SensoryPulse(
                                                    source_type_id=4, external_ref=_d_ext, timestamp=float(t),
                                                    coords=_ref_coords[_d_ref] + np.array([0.0, 0.3, 0.0], dtype=np.float32),
                                                    confidence=float(_dr.boxes.conf[_ci]), frame_id='world',
                                                    half_extents=np.array([0.12, 0.15, 0.12], dtype=np.float32),
                                                    name=_cname, is_agent=False,
                                                ))

                    _me_obj = hemisphere.core.instances.get(hemisphere.self_id)
                    if _me_obj is not None:
                        if dt_core > 1e-4:
                            _me_obj.velocity[0] = 0.5 * _me_obj.velocity[0] + 0.5 * (float(stab.T[0]) - float(_me_obj.coords[0])) / dt_core
                            _me_obj.velocity[2] = 0.5 * _me_obj.velocity[2] + 0.5 * (float(stab.T[1]) - float(_me_obj.coords[2])) / dt_core
                        _me_obj.coords[0], _me_obj.coords[1], _me_obj.coords[2] = float(stab.T[0]), 0.0, float(stab.T[1])
                    if callosum_llm is not None:
                        for _wp in _world_pulses:
                            _cn = (_wp.name or '').strip().lower()
                            if _cn and _cn not in probed_classes:
                                _cdb = hemisphere.hippocampus.db if hasattr(hemisphere, 'hippocampus') else None
                                _cached_row = None
                                if _cdb is not None:
                                    _cdb.execute('CREATE TABLE IF NOT EXISTS callosum_cache (class_name TEXT PRIMARY KEY, clean_json TEXT, raw_json TEXT)')
                                    _cached_row = _cdb.execute('SELECT clean_json FROM callosum_cache WHERE class_name = ?', (_cn,)).fetchone()
                                if _cached_row is not None:
                                    _clean_p = json.loads(_cached_row[0])
                                    hemisphere.neural_field.set_concept_features(_cn, _clean_p)
                                    probed_classes[_cn] = _clean_p
                                    log(f'[Callosum cache] {_cn} -> clean={_clean_p} (0 мс)')
                                else:
                                    _raw_p = callosum_llm.probe_object_fast(_cn)
                                    callosum_ms_total += float(callosum_llm.last_forward_ms)
                                    _clean_p = {
                                        k: v for k, v in _raw_p.items()
                                        if v >= (0.90 if k == 'conductor' else (0.85 if k in ('thermal', 'electric', 'flammable', 'volatile') else 0.55))
                                        and not (k == 'conductor' and _cn in ('person', 'chair', 'bench', 'sofa', 'backpack', 'handbag'))
                                    }
                                    if _cdb is not None:
                                        _cdb.execute('INSERT OR REPLACE INTO callosum_cache VALUES (?,?,?)', (_cn, json.dumps(_clean_p), json.dumps(_raw_p)))
                                        _cdb.commit()
                                    hemisphere.neural_field.set_concept_features(_cn, _clean_p)
                                    probed_classes[_cn] = _clean_p
                                    log(f'[Callosum live] {_cn} -> clean={_clean_p} | raw={_raw_p} ({callosum_llm.last_forward_ms:.0f} мс)')
                    _h_out = hemisphere.step(_world_pulses, dt=dt_core)
                    detail_attached_hits += len(_h_out.get('neural_field', {}).get('attached', ()))
                _cr = _h_out.get('cortical_routing') or {}
                for _rk in ('threat_physics', 'social_utility', 'novelty_sleep'):
                    cort_route_totals[_rk] += len(_cr.get(_rk) or ())
                    hemi_times_ms.append((time.perf_counter() - _th0) * 1000.0)
                    if hasattr(hemisphere, 'hippocampus'):
                        _hp = hemisphere.hippocampus
                        _sid = int(getattr(hemisphere, 'current_space_id', 1) or 1)
                        _reg = 'outdoor' if OUTDOOR else 'flat'
                        _tick_ess = [np.asarray(pl.essence_vector, dtype=np.float32) for pl in outp if getattr(pl, 'essence_vector', None) is not None]
                        _tick_ess = [v for v in _tick_ess if v.size > 0 and float(np.linalg.norm(v)) > 1e-6]
                        for _inst in hemisphere.core.instances.values():
                            if getattr(_inst, 'blueprint_id', None) is not None:
                                _topo_room_bps.add(int(_inst.blueprint_id))
                        if _tick_ess:
                            _topo_win_ess.append(_tick_ess)
                            _topo_room_ess.extend(_tick_ess)
                            if len(_topo_room_ess) > 64:
                                _topo_room_ess = _topo_room_ess[-64:]
                            _win_flat = [v for _fv in _topo_win_ess for v in _fv]
                            _fp_now = _hp.compute_scene_fingerprint(_win_flat)
                            if _sid not in _hp.place_fingerprints and len(_topo_room_ess) >= 6:
                                _fp0 = _hp.compute_scene_fingerprint(_topo_room_ess)
                                if _fp0 is not None:
                                    _hp.place_fingerprints[_sid] = _fp0
                                    _hp.room_objects_summary[_sid] = sorted(_topo_room_bps)
                            _fp_room = _hp.place_fingerprints.get(_sid)
                            if _fp_now is not None and _fp_room is not None and len(_topo_win_ess) >= 5:
                                _sim = float(np.dot(_fp_now, _fp_room))
                                _topo_diff_streak = (_topo_diff_streak + 1) if _sim < 0.55 else 0
                                if _topo_diff_streak >= 5:
                                    _next_fresh = max(int(getattr(hemisphere, '_max_space_id', _sid)), _sid) + 1
                                    _rec_sid, _is_rec = _hp.register_or_recognize_place(_sid, _topo_room_ess, sorted(_topo_room_bps), _win_flat, _next_fresh)
                                    log(f'[TOPO] переход {_sid} -> {_rec_sid} (recognized={_is_rec}, sim={_sim:.2f})')
                                    hemisphere.reset_working_scene(new_space_id=int(_rec_sid))
                                    hemisphere._max_space_id = max(int(getattr(hemisphere, '_max_space_id', 1)), int(_rec_sid))
                                    _hp.load_chunk_around(int(_rec_sid), radius_hops=1)
                                    _topo_room_ess = _win_flat[-16:]
                                    _topo_room_bps.clear()
                                    _topo_diff_streak = 0
                        _hp.record_dwell(int(hemisphere.current_space_id), ticks=1, region=_reg, zone='room')
                timing['core'] += time.time() - a
                for p in pulses:                                     # сырые глаза (плечо A/B) и связь номеров трекера с объектами мира
                    rid = int(p.external_ref)
                    Pw, edge = raw_now.get(rid, (None, False))
                    if Pw is None and not CFG['eyes_only'] and rid in stab.info:
                        Pw = stab.info[rid]['comp']
                    if Pw is None and not CFG['eyes_only']:
                        r_ = stab.alias.get(rid, rid)
                        if r_ in stab.info:
                            Pw = stab.info[r_]['comp']
                    if Pw is None:
                        Pw = world_of(np.array([p.coords[0], p.coords[2]]))
                    if p.name == 'person':
                        raw_trk[rid].append((t, float(Pw[0]), float(Pw[1]), edge))
                    if CFG['eyes_only']:
                        continue
                    r = stab.alias.get(rid, rid)
                    trk_ids[r].add(rid)
                    Pw_c = stab.info[r]['comp'] if (r in stab.info and 'comp' in stab.info[r]) else Pw
                    raw_by_ref[r].append((t, float(Pw_c[0]), float(Pw_c[1])))
                    if p.name == 'person':
                        sigs[r] = p.essence_vector
                        po = po_map.get(rid)
                        if po and stab.detail_level(r, t) >= 2:
                            if po['stature']: stature[r].append(po['stature'])
                            if po['posture_h']: posture_h[r].append(po['posture_h'])
                for p in outp:
                    oid_u = int(p.external_ref)
                    traj[oid_u].append((t, float(p.coords[0]), float(p.coords[2]), int(p.predicted), float(p.velocity[0]), float(p.velocity[2]), p.name))
                    if oid_u in unified.tracks:
                        trk_ids[oid_u].update(unified.tracks[oid_u].track_hints)
                        if p.essence_vector is not None:
                            sigs[oid_u] = p.essence_vector
                ks = known_scale(kscale[-300:], CFG['scale_n']) if USE_KNOWN_SCALE else None  # масштаб: калибровка в первые CFG['scale_s'] с, дальше заморожен
                if ks is not None and abs(ks[0] - 1.0) > 0.05 and n_core % 25 == 0 and t - VSTART <= CFG['scale_s']:
                    k = float(np.clip(ks[0], 0.7, 1.4))
                    if 1 / 3 <= scale * k <= 3:
                        scale *= k; H_CAM *= k
                        if not CFG['eyes_only']:
                            unified.rescale(k)
                        for kk_, lst in traj.items():
                            traj[kk_] = [(x[0], x[1] * k, x[2] * k, x[3], x[4] * k, x[5] * k, x[6]) for x in lst]
                        for kk_, lst in raw_by_ref.items():
                            raw_by_ref[kk_] = [(x[0], x[1] * k, x[2] * k) + tuple(x[3:]) for x in lst]
                        for kk_, lst in raw_trk.items():
                            raw_trk[kk_] = [(x[0], x[1] * k, x[2] * k, x[3]) for x in lst]
                        layout_w = [q * k for q in layout_w]; floor_w = [q * k for q in floor_w]; court_w = [(a_ * k, b_ * k) for a_, b_ in court_w]
                        scale_src = f'known sizes x{scale:.2f} (' + ', '.join(f'{c_}:{n_}' for c_, n_ in scale_used.most_common()) + ')'
                    kscale.clear()
                if not CFG['eyes_only']:                            # запросы ядра -> глаза (в пределах бюджета кадра)
                    stab.plan_requests(t, queue, geometry_ok=fl is not None)
                    for rq in queue.pop(CFG['budget']):
                        if rq.kind == 'GEOMETRY':
                            force_geo = True
                        elif rq.kind == 'LOOK_FOR' and rq.xz is not None:
                            c = stab.R.T @ (np.array(rq.xz) - stab.T)
                            if c[1] > 0.5:
                                hh = H_CAM if FIXED else (floor['cam_h'] if floor is not None else 1.5)
                                if FIXED:
                                    Pw_ = stab.R @ c + stab.T
                                    uv = to_pixel([Pw_[0], 0.0, Pw_[1]], FT, CX, CY, RC, H_CAM)
                                else:
                                    uv = (CX + FT * c[0] / c[1], CY + FT * hh / c[1])
                                if uv is not None:
                                    u, v = uv; rp = FT * (rq.radius + 1.0) / c[1]
                                    xa, xb, ya, yb = int(max(0, u - rp)), int(min(W, u + rp)), int(max(0, v - 3 * rp)), int(min(H, v + rp))
                                    if xb - xa > 16 and yb - ya > 16:
                                        rr = pose_net.predict(frame[ya:yb, xa:xb], conf=CFG['look_conf'], classes=[0], verbose=False)[0]
                                        look_hits += int(rr.boxes is not None and len(rr.boxes) > 0)
                        elif rq.kind == 'DETAIL' and rq.label not in VOCAB:
                            vlm_describe(None, rq.label)
                    queue.drop_stale(t)
                if n_core % 50 == 0:
                    s = stab.summary()
                    us = unified.summary()
                    log(f't={t - VSTART:6.1f}s ядро {n_core} | подтверждено {us["confirmed_objects"]} (отсеяно кандидатов {us["stats"]["tentative_rejected"]}, '
                        f'сбоев {us["stats"]["glitches_rejected"]}) | структура {us["structure"]["confirmed_occupied"]} вокс / {us["structure"]["free_area_m2"]} м² | '
                        f'ядро {s["core_ms_mean"]} мс | f={FT:.0f} h={unified.cam_h:.2f}')
        ok, frame = cap.read()
        frame = _rot_frame(frame) if ok else None
except Exception:
    traceback.print_exc()
log(f'кадров {n_frames}, кадров ядра {n_core}, морганий {n_blink}, мяч найден {ball_dets} раз')

# ---------------------------------------------------------------- итоги: плечо «мир» против плеча «только глаза»
S = stab.summary()
_cort_queue_before = len(getattr(hemisphere.cortical_memory, '_novel_queue', ()))
_strat = None
if E('HVWE_E3_STRATEGIST', '0') == '1' and not CFG['eyes_only']:
    try:
        _ak = (E('GEMINI_API_KEY', '') or E('GOOGLE_API_KEY', '')).strip()
        if not _ak:
            from google.colab import userdata
            for _sk in ('GEMINI_API_KEY', 'GOOGLE_API_KEY', 'ключь'):
                try:
                    _v = userdata.get(_sk)
                    if _v:
                        _ak = _v.strip()
                        break
                except Exception:
                    pass
        if _ak:
            from hvwe_adapters.cloud_strategist import CloudStrategistAPI
            _strat = CloudStrategistAPI(api_key=_ak, model=E('HVWE_STRATEGIST_MODEL', 'gemini-3.5-flash-lite'))
            log('CloudStrategistAPI подключён для батч-сна:', _strat.model)
    except Exception as _se:
        log('CloudStrategistAPI не подключён:', _se)
if hasattr(hemisphere, 'hippocampus'):
    _vdb = hemisphere.hippocampus.db
    _vdb.execute('CREATE TABLE IF NOT EXISTS space_voxels (space_id INTEGER PRIMARY KEY, voxel_size REAL, has_sky INTEGER, voxels_blob BLOB)')
    _vsid = int(getattr(hemisphere, 'current_space_id', 1) or 1)
    _pts = []
    for _vk in unified.structure._confirmed_keys():
        _cid = _VOX_CLS.get(unified.structure.voxel_surface(_vk), 1)
        _pts.append([int(_vk[0]), int(_vk[1]), int(_vk[2]), int(_cid)])
    if _pts:
        _arr = np.asarray(_pts, dtype=np.int16)
        _vdb.execute('INSERT OR REPLACE INTO space_voxels VALUES (?,?,?,?)', (_vsid, float(_VOX_SZ), int(_space_sky.get(_vsid, False)), _arr.tobytes()))
        _vdb.commit()
UNIFIED_SG = unified.export_scene_graph(space_id=int(getattr(hemisphere, 'current_space_id', 1) or 1))
if not CFG['eyes_only']:
    unified.sync_to_workspace(hemisphere, space_id=UNIFIED_SG['space_id'])
json.dump(UNIFIED_SG, open(os.path.join(OUT, 'unified_scene_graph.json'), 'w'), ensure_ascii=False, indent=1, default=str)
HEMI_SLEEP = hemisphere.sleep_consolidate(strategist=_strat) if not CFG['eyes_only'] else {}
HEMI_SUMMARY = {
    'db_path': DB_WORLD,
    'blueprints_learned': len(hemisphere.core.blueprints),
    'active_lod2_detailed': sum(1 for v in hemisphere.lod_levels.values() if v >= 2),
    'active_lod1_obstacles': sum(1 for v in hemisphere.lod_levels.values() if v == 1),
    'attached_events': int(detail_attached_hits),
    'detail_crop_items': int(detail_crop_items),
    'resonances_last': len(hemisphere.neural_field.last_resonances),
    'hemisphere_ms_mean': round(float(np.mean(hemi_times_ms)), 3) if hemi_times_ms else 0.0,
    'callosum_probed': probed_classes,
    'callosum_ms_total': round(callosum_ms_total, 1),
    'cortical_routing_totals': dict(cort_route_totals),
    'cortical_novel_queue_before_sleep': int(_cort_queue_before),
    'sleep': HEMI_SLEEP,
}
hemisphere.close()
HZ = CFG['horizons']
TOL = 0.6 / CFG['fps']
MIN_N = max(3, CFG['confirm_n'])


def steps_speed(pts):
    """pts [(t, x, z)] -> скорости шагов (разрывы > 0.6 с не считаем)."""
    if len(pts) < 2:
        return np.zeros(0)
    P = np.array([p[:3] for p in pts], dtype=np.float64)
    d = np.diff(P, axis=0)
    ok_ = (d[:, 0] > 1e-3) & (d[:, 0] < 0.6)
    return np.linalg.norm(d[ok_, 1:], axis=1) / d[ok_, 0]


def pred_errors(obs, truth, vel=None):
    """obs/truth: [(t, x, z)]; vel: {t: (vx, vz)} — прогноз ядра. -> {h: {'hvwe','no_motion','const_vel'}} списки ошибок."""
    out = {h: collections.defaultdict(list) for h in HZ}
    if len(truth) < 3:
        return out
    tt = np.array([p[0] for p in truth]); P = np.array([p[1:3] for p in truth], dtype=np.float64)
    for i, (t0, x0, z0) in enumerate(obs):
        j0 = int(np.searchsorted(tt, t0))
        if j0 >= len(tt) or abs(tt[j0] - t0) > 1e-6 or j0 < 1:
            continue
        for h in HZ:
            j1 = int(np.searchsorted(tt, t0 + h - TOL))
            if j1 >= len(tt) or abs(tt[j1] - (t0 + h)) > TOL:
                continue
            gt = P[j1]; hh = tt[j1] - t0
            out[h]['no_motion'].append(float(np.linalg.norm(P[j0] - gt)))
            dtp = tt[j0] - tt[j0 - 1]
            if 0 < dtp < 0.6:
                out[h]['const_vel'].append(float(np.linalg.norm(P[j0] + (P[j0] - P[j0 - 1]) / dtp * hh - gt)))
            if vel is not None and round(t0, 3) in vel:
                vx, vz = vel[round(t0, 3)]
                out[h]['hvwe'].append(float(np.linalg.norm(np.array([x0, z0]) + np.array([vx, vz]) * hh - gt)))
    return out


def merge_err(dst, src):
    for h in HZ:
        for k_, v_ in src[h].items():
            dst[h][k_].extend(v_)


med = lambda v: round(float(np.median(v)), 3) if len(v) else None


def arm_summary(tr_obs, truth_of, vel_of, label):
    """tr_obs: ref -> [(t, x, z)] наблюдаемые положения плеча; truth_of: ref -> сырые наблюдения; vel_of: ref -> {t: v}."""
    errs = {h: collections.defaultdict(list) for h in HZ}
    vmax_l, n2, n10, n_ok = [], 0, 0, 0
    for r, pts in tr_obs.items():
        if len(pts) < MIN_N:
            continue
        n_ok += 1
        dur = pts[-1][0] - pts[0][0]
        n2 += dur >= 2.0; n10 += dur >= 10.0
        sp = steps_speed(pts)
        if len(sp):
            vmax_l.append((float(sp.max()), r))
        merge_err(errs, pred_errors(pts, truth_of.get(r, pts), vel_of.get(r) if vel_of else None))
    vm = sorted(vmax_l, reverse=True)
    return {'arm': label, 'persons_min_frames': n_ok, 'persons_2s': int(n2), 'persons_10s': int(n10),
            'persons_over_9mps': int(sum(v > 9.0 for v, _ in vm)), 'top_vmax': [(r, round(v, 1)) for v, r in vm[:5]],
            'pred_err_m': {str(h): {k_: med(v_) for k_, v_ in errs[h].items()} for h in HZ}}


raw_obs = {r: [(x[0], x[1], x[2]) for x in v] for r, v in raw_trk.items()}
eyes_arm = arm_summary(raw_obs, raw_obs, None, 'eyes only (raw tracker on floor)')
eyes_arm['ended_in_view'] = int(sum(1 for r, v in raw_trk.items() if len(v) >= MIN_N and not v[-1][3] and v[-1][0] < t - 1.0))
persons = []
world_arm = None
if not CFG['eyes_only']:
    persons = [r for r in traj if traj[r][0][6] == 'person' and len([x for x in traj[r] if x[3] == 0]) >= MIN_N]
    obs = {r: [(x[0], x[1], x[2]) for x in traj[r] if x[3] == 0] for r in persons}
    vel = {r: {round(x[0], 3): (x[4], x[5]) for x in traj[r] if x[3] == 0} for r in persons}
    truth = {r: sorted(raw_by_ref.get(r, [])) for r in persons}
    world_arm = arm_summary(obs, truth, vel, 'world (core corrections)')
    world_arm['unexplained_exits'] = S.get('exits', {}).get('unexplained')
    ids_per = [len(trk_ids[r]) for r in persons]
    world_arm['tracker_ids_per_person_median'] = med(ids_per)
    world_arm['tracker_switches_absorbed'] = int(sum(max(0, n - 1) for n in ids_per))
team = {}
if len(persons) >= 2:                                         # цвет команды: 2 кластера по цвету верха (k-means, numpy)
    Xc = np.array([sigs[r][:3] if r in sigs else np.zeros(3) for r in persons])
    c0 = Xc[[0, int(np.argmax(np.linalg.norm(Xc - Xc[0], axis=1)))]]
    for _ in range(10):
        lab = np.argmin(((Xc[:, None] - c0[None]) ** 2).sum(-1), 1)
        c0 = np.array([Xc[lab == k].mean(0) if (lab == k).any() else c0[k] for k in range(2)])
    team = {r: int(l) for r, l in zip(persons, lab)}
rows = []
for r in persons:
    ob = [x for x in traj[r] if x[3] == 0]
    P = np.array([(x[0], x[1], x[2]) for x in ob])
    sp = steps_speed(ob)
    st_ = np.diff(P, axis=0); okk = (st_[:, 0] > 0) & (st_[:, 0] < 0.6)
    rows.append(dict(id=r, team=team.get(r, '-'), frames=len(ob), dur_s=round(float(P[-1, 0] - P[0, 0]), 1),
                     path_m=round(float(np.linalg.norm(st_[okk, 1:], axis=1).sum()), 1),
                     v_mean=round(float(np.median(sp)), 2) if len(sp) else 0.0, v_max=round(float(sp.max()), 2) if len(sp) else 0.0,
                     stature=round(float(np.median(stature[r])), 2) if stature[r] else None,
                     posture_h=round(float(np.median(posture_h[r])), 2) if posture_h[r] else None,
                     tracker_ids=len(trk_ids[r]), zone=[round(float(v), 1) for v in P[:, 1:].mean(0)]))
long_rows = [w for w in rows if w['dur_s'] >= 2.0]
print(f'\nЛюди, видимые >= 2 с: {len(long_rows)} (всего подтверждённых {len(rows)})')
print('  id | команда | кадров | с | путь м | v сред/макс м/с | рост по костям | высота позы | номеров трекера | зона x,z')
for w in sorted(long_rows, key=lambda w: -w['frames'])[:40]:
    print(f"  #{w['id']:>10} | {w['team']} | {w['frames']:4d} | {w['dur_s']:5.1f} | {w['path_m']:6.1f} | {w['v_mean']:.2f}/{w['v_max']:.2f} | {w['stature']} | {w['posture_h']} | {w['tracker_ids']} | {w['zone']}")
stats_ = [w['stature'] for w in long_rows if w['stature']]
balls = [r for r in traj if 'ball' in (traj[r][0][6] or '')]
ball = max(balls, key=lambda r: len(traj[r])) if balls else None
passes = 0
if ball is not None:                                          # кандидаты в передачи: мяч сменил держателя (ближайший < 1.2 м)
    pos_at = collections.defaultdict(list)
    for r in persons:
        for x in traj[r]:
            if x[3] == 0:
                pos_at[round(x[0], 2)].append((x[1], x[2], r))
    hold_prev = None
    for x in traj[ball]:
        cand = [(math.hypot(px - x[1], pz - x[2]), r) for px, pz, r in pos_at.get(round(x[0], 2), [])]
        hcur = min(cand)[1] if cand and min(cand)[0] < 1.2 else None
        if hcur is not None and hold_prev is not None and hcur != hold_prev and team.get(hcur) == team.get(hold_prev):
            passes += 1
        hold_prev = hcur or hold_prev
M = dict(video=VIDEO, outdoor=OUTDOOR, camera='fixed (rotation+zoom)' if FIXED else 'moving (landmark map)', frames=n_frames, core_frames=n_core,
         blinks=n_blink, eyes_only=CFG['eyes_only'],
         geometry=dict(f_px_start=round(float(F_PX), 1), f_px_end=round(float(FT), 1), f_src=GEO['f_src'], f_depth_pro=GEO.get('f_depth_pro'), pitch_deg=round(pr0[0], 1), roll_deg=round(pr0[1], 1),
                       up_src=GEO['up_src'], pitch_people=GEO.get('pitch_people'), pitch_vp=GEO.get('pitch_vp'),
                       people_samples=GEO.get('people_samples'), cam_h_m=round(float(H_CAM if FIXED else (floor['cam_h'] if floor else 0)), 2), h_src=GEO['h_src'],
                       fallback=GEO['fallback'] or None, upright_rotation_cw_deg=int(UPRIGHT_ROT_CW_DEG), cam_bad_frames=cam.bad if cam else None, cam_rekeys=cam.rekeys if cam else None,
                       cam_orb_resets=cam.orb_ok if cam else None),
         scale=scale_src, scale_objects=dict(scale_used), depth_model=DEPTH_ID,
         stature_median_2s=med(stats_), pose_rejected=pose_rejected,
         world=world_arm, eyes=eyes_arm, doors=len(stab.exit_zones), look_for_hits=look_hits,
         requests_issued=dict(queue.issued), ball_detections=ball_dets, ball_points=len(traj[ball]) if ball is not None else 0, passes=passes,
         timing_s={k_: round(v, 1) for k_, v in timing.items()},
         depth_keyframes=int(depth_keyframes),
         depth_skipped=int(depth_skipped),
         is_nature=False,
         run_ball=RUN_BALL,
         vocab=VOCAB,
         unified_eyes=unified.summary(),
         structure=unified.structure.summary(),
         hemisphere=HEMI_SUMMARY,
         core={k_: S[k_] for k_ in ('rejected_jumps', 'skipped_glitches', 'accepted_surprises', 'id_splits', 'camera_corrections', 'reentries',
                                    'exits', 'escalations', 'constrained_updates', 'pushed_apart', 'unconfirmed_dropped', 'core_ms_mean',
                                    'core_ms_max', 'tier_object_frames', 'ghost_dropped', 'blinks') if k_ in S})
print('\nМетрики:', json.dumps(M, ensure_ascii=False, indent=1, default=str))
json.dump(dict(metrics=M, players=rows, ball=[x[:3] for x in traj[ball]] if ball is not None else [],
               confirmed_objects=UNIFIED_SG['confirmed_objects'],
               structural_objects=UNIFIED_SG['structural_objects'],
               jumps=stab.jump_log[:100], escalations=stab.escalations[:50], reentry_errors=stab.reentry_errors[:100]),
          open(os.path.join(OUT, 'eyes3_report.json'), 'w'), ensure_ascii=False, indent=1, default=str)
# вид сверху: структурные стены + свободное пространство + траектория камеры + подтверждённые объекты
_wall_vox = unified.structure.confirmed_voxels(surface='wall')
_free_xz = unified.structure.traversable_footprint()
_cam_xz = [(p[1], p[3]) for p in unified.camera_trajectory]
pts = ([(x[1], x[2]) for r in traj for x in traj[r] if x[3] == 0]
       + [(float(v[0]), float(v[2])) for v in _wall_vox]
       + [(float(v[0]), float(v[1])) for v in _free_xz]
       + _cam_xz
       + [tuple(q) for q in floor_w])
if pts:
    Pp = np.array(pts); lo_, hi_ = np.percentile(Pp, 1, 0) - 2, np.percentile(Pp, 99, 0) + 2
    S_ = 900 / max(1e-3, float(max(hi_ - lo_)))
    img = np.full((int((hi_[1] - lo_[1]) * S_) + 40, int((hi_[0] - lo_[0]) * S_) + 40, 3), 30, np.uint8)
    pix = lambda x, z: (int((x - lo_[0]) * S_) + 20, img.shape[0] - (int((z - lo_[1]) * S_) + 20))
    for q in _free_xz:
        cv2.circle(img, pix(float(q[0]), float(q[1])), max(1, int(0.45 * _VOX_SZ * S_)), (55, 85, 55), -1)
    for v in _wall_vox:
        cv2.circle(img, pix(float(v[0]), float(v[2])), max(2, int(0.5 * _VOX_SZ * S_)), (190, 190, 190), -1)
    for a_, b_ in zip(_cam_xz[:-1], _cam_xz[1:]):
        cv2.line(img, pix(*a_), pix(*b_), (80, 220, 255), 2)
    if len(floor_w) >= 3:
        hull = cv2.convexHull(np.array([pix(*q) for q in floor_w], np.int32))
        cv2.polylines(img, [hull], True, (70, 110, 70), 2)
    for a_, b_ in court_w:
        cv2.line(img, pix(*a_), pix(*b_), (90, 90, 90), 1)
    for q in layout_w:
        cv2.circle(img, pix(*q), 2, (150, 150, 150), -1)
    for zx, zz, zr in stab.exit_zones:
        cv2.circle(img, pix(zx, zz), max(3, int(zr * S_)), (0, 200, 0), 2)
    TEAMC = {0: (80, 80, 255), 1: (255, 170, 60)}
    for r in sorted(traj):
        tr = traj[r]
        col = TEAMC.get(team.get(r), (240, 190, 80))
        _tr_u = unified.tracks.get(r)
        if _tr_u is not None and _tr_u.is_static:
            cv2.circle(img, pix(tr[-1][1], tr[-1][2]), 4, col, -1)
        else:
            for a_, b_ in zip(tr[:-1], tr[1:]):
                if b_[0] - a_[0] < 0.6:
                    cv2.line(img, pix(a_[1], a_[2]), pix(b_[1], b_[2]), col if b_[3] == 0 else (90, 90, 90), 1)
        cv2.putText(img, f'{tr[-1][6]}#{r}', pix(tr[-1][1], tr[-1][2]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    cv2.imwrite(os.path.join(OUT, 'eyes3_topview.png'), img)
log('готово:', OUT)
