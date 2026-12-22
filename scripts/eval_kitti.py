"""a12: проверка прогноза HVWE на KITTI raw — метрическая истина вместо «истины = тот же шумный замер».

Истина: 3D-рамки объектов (tracklet_labels.xml, разметка по лидару) и поза машины (OXTS GPS/IMU).
  --ego gt    — поза камеры из OXTS подаётся в ядро как внешняя абсолютная поза (как ROS odom): судится ТОЛЬКО прогноз.
  --ego hvwe  — поза своя (карта фона по стерео- или моно-глубине): судится поза + прогноз.
  --det_noise — шум глубины «детектора» вдоль луча (доля дальности; моно на улице ~0.4), истина остаётся точной.
Детекции — из той же разметки (без YOLO/CLIP): ошибка — только поза и прогноз, не детектор.
Данные (≈650 МБ): 2011_09_26_drive_0005 sync + tracklets + calib с s3 avg-kitti (см. отчёт / --help).
"""
import argparse, os, sys, json, hashlib
import xml.etree.ElementTree as ET
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_foresight_video import ForesightRecorder, run_eval, evaluate, print_summary, print_passes_ego, collect_report


# ---------- разбор файлов KITTI raw
def read_calib(path):
    d = {}
    for ln in open(path):
        k, _, v = ln.partition(":")
        try:
            d[k.strip()] = np.array([float(x) for x in v.split()])
        except ValueError:
            pass
    return d


def rt(R, T):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.asarray(R).reshape(3, 3), np.asarray(T).reshape(3)
    return M


def load_calib(calib_dir):
    c = read_calib(os.path.join(calib_dir, "calib_cam_to_cam.txt"))
    v = read_calib(os.path.join(calib_dir, "calib_velo_to_cam.txt"))
    i = read_calib(os.path.join(calib_dir, "calib_imu_to_velo.txt"))
    P2, P3 = c["P_rect_02"].reshape(3, 4), c["P_rect_03"].reshape(3, 4)
    R0 = np.eye(4)
    R0[:3, :3] = c["R_rect_00"].reshape(3, 3)
    T2 = np.eye(4)
    T2[0, 3] = P2[0, 3] / P2[0, 0]                         # ректиф. камера 0 -> камера 2 (сдвиг по x)
    velo_cam2 = T2 @ R0 @ rt(v["R"], v["T"])              # лидар -> ректифицированная левая цветная камера
    imu_cam2 = velo_cam2 @ rt(i["R"], i["T"])
    W, H = (int(x) for x in c["S_rect_02"])
    return dict(P2=P2, P3=P3, velo_cam2=velo_cam2, imu_cam2=imu_cam2, W=W, H=H)


def load_timestamps(path):
    ts = []
    for ln in open(path):
        ln = ln.strip()
        if ln:
            d, frac = ln[:19], ln[20:]
            ts.append(datetime.strptime(d, "%Y-%m-%d %H:%M:%S").timestamp() + float("0." + frac))
    return np.array(ts) - ts[0]


def oxts_poses(oxts_dir):
    """OXTS -> T_w_imu (4x4) в метрах: Меркатор с масштабом первого кадра, R = Rz(yaw)Ry(pitch)Rx(roll) (как в devkit KITTI)."""
    files = sorted(f for f in os.listdir(os.path.join(oxts_dir, "data")) if f.endswith(".txt"))
    rows = [np.array([float(x) for x in open(os.path.join(oxts_dir, "data", f)).read().split()]) for f in files]
    er, scale, out = 6378137.0, np.cos(rows[0][0] * np.pi / 180.0), []
    for r in rows:
        lat, lon, alt, roll, pitch, yaw = r[0], r[1], r[2], r[3], r[4], r[5]
        tx = scale * lon * np.pi * er / 180.0
        ty = scale * er * np.log(np.tan((90.0 + lat) * np.pi / 360.0))
        cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        out.append(rt(Rz @ Ry @ Rx, [tx, ty, alt]))
    return out


def cam_pose_2d(T_w_imu, imu_cam2, origin):
    """Поза камеры на плоскости земли в соглашении ядра: comp = R @ (x_вправо, z_вперёд) + T."""
    Twc = T_w_imu @ np.linalg.inv(imu_cam2)
    f = Twc[:2, 2] / max(1e-9, np.linalg.norm(Twc[:2, 2]))     # ось взгляда камеры на (восток, север)
    return np.array([[f[1], f[0]], [-f[0], f[1]]]), Twc[:2, 3] - origin


def load_tracklets(path):
    """-> по кадрам: список (id, класс, центр в лидаре (3,), размеры h,w,l, поворот rz)."""
    root = ET.parse(path).getroot()
    frames = {}
    tid = 0
    for trk in root.iter("item"):
        if trk.find("objectType") is None:
            continue
        typ = trk.find("objectType").text.strip()
        h, w, l = (float(trk.find(k).text) for k in ("h", "w", "l"))
        f0 = int(trk.find("first_frame").text)
        poses = [p for p in trk.find("poses").findall("item")]
        for k, p in enumerate(poses):
            c = np.array([float(p.find(a).text) for a in ("tx", "ty", "tz")])
            c[2] += h / 2.0                                     # tz — низ рамки; берём центр
            frames.setdefault(f0 + k, []).append((tid, typ, c, (h, w, l), float(p.find("rz").text)))
        tid += 1
    return frames, tid


def box_corners_velo(c, hwl, rz):
    h, w, l = hwl
    x, y, z = np.meshgrid([-l / 2, l / 2], [-w / 2, w / 2], [-h / 2, h / 2])
    pts = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    cz, sz = np.cos(rz), np.sin(rz)
    return pts @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]).T + c


def essence_of(name, dim=512):
    rs = np.random.default_rng(int(hashlib.md5(name.encode()).hexdigest()[:8], 16))
    v = rs.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def to_cam2(cal, P):
    P = np.atleast_2d(P)
    return (cal["velo_cam2"] @ np.c_[P, np.ones(len(P))].T).T[:, :3]


def frame_objects(cal, objs, rng, det_noise):
    """Объекты кадра в поле зрения -> (пульсы ядра, точные положения xz, рамки в пикселях)."""
    from hvwe.contracts import SensoryPulse, PolarUncertainty
    fx, cx, cy = cal["P2"][0, 0], cal["P2"][0, 2], cal["P2"][1, 2]
    pulses, truth, boxes = [], {}, []
    for tid, typ, c, hwl, rz in objs:
        pc = to_cam2(cal, c)[0]
        if pc[2] < 1.5:
            continue
        cr = to_cam2(cal, box_corners_velo(c, hwl, rz))
        cr = cr[cr[:, 2] > 0.3]
        if len(cr) < 8:
            continue
        u, v = fx * cr[:, 0] / cr[:, 2] + cx, fx * cr[:, 1] / cr[:, 2] + cy
        x1, y1, x2, y2 = max(0, u.min()), max(0, v.min()), min(cal["W"], u.max()), min(cal["H"], v.max())
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        name = typ.lower()
        core = np.array([pc[0], -pc[1], pc[2]])               # ядро: x вправо, y вверх, z вперёд
        truth[tid] = np.array([core[0], core[2]])
        meas = core * (1.0 + det_noise * rng.normal()) if det_noise > 0 else core   # шум дальности — вдоль луча (как у моно)
        h, w, l = hwl
        pulses.append(SensoryPulse(source_type_id=1, external_ref=tid, timestamp=0.0, coords=meas.astype(np.float32),
                                   half_extents=np.array([w / 2, h / 2, l / 2], np.float32), essence_vector=essence_of(name),
                                   confidence=0.9, frame_id="ego", modality="vision", name=name,
                                   uncertainty=PolarUncertainty(mode="cartesian", sigma=(0.1, 0.1, 0.1 + det_noise * meas[2]))))
        boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return pulses, truth, boxes


def lidar_depth_image(cal, velo_file):
    """Лидар -> разреженная карта глубины (м) в ректифицированной левой цветной камере (ближайшая точка на пиксель)."""
    P = np.fromfile(velo_file, dtype=np.float32).reshape(-1, 4)[:, :3]
    c = to_cam2(cal, P)
    c = c[c[:, 2] > 1.0]
    fx, cx, cy = cal["P2"][0, 0], cal["P2"][0, 2], cal["P2"][1, 2]
    u, v = np.round(fx * c[:, 0] / c[:, 2] + cx).astype(int), np.round(fx * c[:, 1] / c[:, 2] + cy).astype(int)
    ok = (u >= 0) & (u < cal["W"]) & (v >= 0) & (v < cal["H"])
    D = np.full((cal["H"], cal["W"]), np.inf, np.float32)
    np.minimum.at(D, (v[ok], u[ok]), c[ok, 2].astype(np.float32))
    return D


def lidar_check(cal, D, bg, stab, rows):
    """Точки фона: глубина источника (сырая), после калибровки/масштаба и триангулированная картой — против лидара."""
    if bg is None or len(bg) < 7 or bg[6] is None:
        return
    m = stab.map
    for xz, iid, (u, v) in zip(np.asarray(bg[1]), bg[3], np.asarray(bg[6])):
        ui, vi = int(round(u)), int(round(v))
        w = D[max(0, vi - 2):vi + 3, max(0, ui - 2):ui + 3]
        w = w[np.isfinite(w)]
        if not w.size or xz[1] <= 0:
            continue
        zl = float(np.median(w))
        r = m.row.get(int(iid))
        zt = float((stab.R.T @ (m.W[r] - stab.T))[1]) if r is not None and m.tri[r] else None
        rows.append((zl, float(xz[1]), float(m.zmap(np.array([xz[1]]))[0]), zt, float(m.s)))


def print_lidar_check(rows):
    if not rows:
        return
    A = np.array([(a, b, c, np.nan if d is None else d, e) for a, b, c, d, e in rows], float)
    print("\nГлубина фона против лидара (медиана отношения оценка/лидар по дальности лидара; единицы карты ÷ масштаб мира):")
    for lo, hi in ((3, 8), (8, 15), (15, 30), (30, 80)):
        b = A[(A[:, 0] >= lo) & (A[:, 0] < hi)]
        if len(b) < 5:
            continue
        tri = b[np.isfinite(b[:, 3])]
        print(f"    {lo:>2}–{hi:<2} м: n={len(b):>4}  источник {np.median(b[:, 1] / b[:, 0]):.2f}  после калибровки {np.median(b[:, 2] / b[:, 4] / b[:, 0]):.2f}"
              + (f"  триангуляция карты {np.median(tri[:, 3] / tri[:, 4] / tri[:, 0]):.2f} (n={len(tri)})" if len(tri) >= 5 else "  триангуляция карты —"))
    print("    одинаковые числа по строкам = нет искажения формы; рост/падение с дальностью = сжатие/растяжение дальнего")


def kitti_stream(args, cal, tracks, ts, poses2d, stab, ref_offset, depth=None, bgflow=None, imgs=None, lidar_rows=None, seq=None):
    import dataclasses
    rng = np.random.default_rng(args.seed + ref_offset)
    for k in range(len(ts)):
        t = float(ts[k])
        pulses, truth, boxes = frame_objects(cal, tracks.get(k, []), rng, args.det_noise)
        pulses = [dataclasses.replace(p, external_ref=p.external_ref + ref_offset, timestamp=t) for p in pulses]
        truth = {r + ref_offset: v for r, v in truth.items()}
        bg = None
        if args.ego == "gt":
            stab.pose_input = poses2d[k]
        else:
            rgb, dmap = depth.prepare(imgs(k)) if hasattr(depth, "baseline_m") else (imgs(k)[0], depth.get_depth_map(imgs(k)[0]))
            bg = bgflow.step(rgb, dmap, boxes, depth.focal_px)
        out = stab.process(pulses, t, bg=bg)
        if lidar_rows is not None and bg is not None and k % 5 == 0:
            lidar_check(cal, lidar_depth_image(cal, os.path.join(seq, "velodyne_points", "data", f"{k:010d}.bin")), bg, stab, lidar_rows)
        for r, xz in truth.items():                          # точная истина — в мире той же позой, что и вход
            g = stab.alias.get(r, r) if hasattr(stab, "alias") else r
            if g in stab.info:
                stab.info[g]["truth"] = stab.R @ stab.map.calib_xz(xz[None])[0] + stab.T   # в единицах мира HVWE (масштаб/калибровка карты)
        yield t, out


def main():
    ap = argparse.ArgumentParser(description="Проверка прогноза HVWE на KITTI raw (метрическая истина)")
    ap.add_argument("--kitti_dir", required=True, help="папка, где лежит <date>/ (calib_*.txt и <date>_drive_XXXX_sync)")
    ap.add_argument("--date", default="2011_09_26")
    ap.add_argument("--drive", default="0005")
    ap.add_argument("--ego", choices=["gt", "hvwe"], default="gt", help="gt — поза из OXTS (судим только прогноз); hvwe — своя поза")
    ap.add_argument("--depth", choices=["stereo", "mono"], default="stereo", help="для --ego hvwe: глубина фона (стерео image_02/03 или моно-сеть)")
    ap.add_argument("--det_noise", type=float, default=0.0, help="шум дальности объектов, доля (моно на улице ≈ 0.4)")
    ap.add_argument("--horizon_sec", type=float, default=1.0)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--near_m", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--db", default=None)
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()

    from hvwe import RightHemisphere
    from hvwe.staticness import StaticnessModel
    from hvwe.ego_motion import SceneStabilizer, BlueprintExperience
    from hvwe.scene_graph import ThreadGraph
    base = os.path.join(args.kitti_dir, args.date)
    seq = os.path.join(base, f"{args.date}_drive_{args.drive}_sync")
    cal = load_calib(base)
    ts = load_timestamps(os.path.join(seq, "image_02", "timestamps.txt"))
    tracks, n_tr = load_tracklets(os.path.join(seq, "tracklet_labels.xml"))
    Tw = oxts_poses(os.path.join(seq, "oxts"))
    origin = (Tw[0] @ np.linalg.inv(cal["imu_cam2"]))[:2, 3]
    poses2d = [cam_pose_2d(T, cal["imu_cam2"], origin) for T in Tw]
    gt_speed = float(np.mean([np.linalg.norm(poses2d[k + 1][1] - poses2d[k][1]) / max(1e-3, ts[k + 1] - ts[k]) for k in range(len(ts) - 1)]))
    cam_h = float((Tw[0] @ np.linalg.inv(cal["imu_cam2"]))[2, 3] - Tw[0][2, 3]) + 0.93   # IMU OXTS ≈ 0.93 м над дорогой (схема стенда KITTI)
    dt = float(np.median(np.diff(ts)))
    N = max(1, int(round(args.horizon_sec / dt)))
    persistent = args.db is not None
    db = args.db or "hvwe_kitti_tmp.db"
    sdb = db + ".static"
    if not persistent:
        for p in (db, sdb):
            if os.path.exists(p):
                os.remove(p)
    print(f"[1/3] KITTI {args.date}_drive_{args.drive}: кадров {len(ts)}, dt={dt:.3f} с, объектов в разметке {n_tr}; "
          f"поза: {'OXTS (истина)' if args.ego == 'gt' else 'своя, глубина ' + args.depth}; шум дальности {args.det_noise:.0%}; горизонт {N} шагов")
    print(f"    истина: скорость камеры {gt_speed:.2f} м/с; высота камеры ≈ {cam_h:.2f} м (по калибровке стенда)")
    brain = RightHemisphere(memory_path=db, vector_dim=512, dt=dt, horizon_steps=N)
    model, graph = StaticnessModel(sdb), ThreadGraph(sdb)
    depth = bgflow = imgs = None
    if args.ego == "hvwe":
        import cv2
        from hvwe_adapters.vision_yolo_clip import BackgroundFlow, DepthProvider
        from hvwe_adapters.sensors import CameraInfo, StereoDepth
        rd = lambda cam, k: cv2.cvtColor(cv2.imread(os.path.join(seq, cam, "data", f"{k:010d}.png")), cv2.COLOR_BGR2RGB)
        if args.depth == "stereo":
            K = cal["P2"][:, :3]
            Tr = np.eye(4)
            Tr[0, 3] = (cal["P3"][0, 3] - cal["P2"][0, 3]) / cal["P2"][0, 0]    # точка в камере 2 -> в камере 3
            ci = CameraInfo(cal["W"], cal["H"], K)
            depth = StereoDepth(ci, CameraInfo(cal["W"], cal["H"], cal["P3"][:, :3]), Tr)
            imgs = lambda k: [rd("image_02", k), rd("image_03", k)]
            print(f"    стерео: база {depth.baseline_m:.3f} м, фокус {depth.focal_px:.0f} пикс")
        else:
            depth = DepthProvider(focal_px=float(cal["P2"][0, 0]), load_mono=True)
            imgs = lambda k: [rd("image_02", k)]
    rec, learner, pass_stats, lidar_rows = ForesightRecorder(brain, dt, N), None, [], []
    stab = None
    for ps in range(args.passes):
        stab = SceneStabilizer(model, graph=graph, size_blend=0.35)
        if args.ego == "hvwe":
            from hvwe_adapters.vision_yolo_clip import BackgroundFlow
            bgflow = BackgroundFlow()
        if learner is None:
            learner = BlueprintExperience(brain, stab)
        learner.stab = stab
        print(f"[2/3] Проход {ps + 1}/{args.passes}")
        run_eval(kitti_stream(args, cal, tracks, ts, poses2d, stab, ps * 100000, depth, bgflow, imgs,
                              lidar_rows if args.ego == "hvwe" and ps == 0 else None, seq), brain, dt, N, args.near_m,
                 rec=rec, stab=stab, learner=learner, pass_idx=ps)
        stab.finish()
        model.save()
        pass_stats.append(dict(stab.summary(), pass_idx=ps + 1))
    brain.close()
    hs = tuple(h for h in (0.25, 1.0) if h <= N * dt + 1e-9)
    # истина «стоит/едет» — по разметке в мире (поза OXTS): средняя скорость за трек < 0.5 м/с (выше дрожания рамок лидара)
    still_gt = {}
    for k, objs in tracks.items():
        if k < len(poses2d):
            R2, T2 = poses2d[k]
            for tid, typ, c, hwl, rz in objs:
                pc = to_cam2(cal, c)[0]
                still_gt.setdefault(tid, (typ.lower(), []))[1].append((ts[k], R2 @ np.array([pc[0], pc[2]]) + T2))
    gt_label = {}
    for tid, (typ, s) in still_gt.items():
        v = np.linalg.norm(s[-1][1] - s[0][1]) / max(0.5, s[-1][0] - s[0][0])
        gt_label[tid] = f"{typ} {'стоит' if v < 0.5 else 'едет'}"
    group_of = lambda iid: gt_label.get(int(rec.ref_of.get(iid, -1)) % 100000, "?")
    res = evaluate(rec, dt, horizons=hs, near_m=args.near_m, group_of=group_of)
    res["meta"] = {"kitti": f"{args.date}_drive_{args.drive}", "ego": args.ego, "depth": args.depth, "det_noise": args.det_noise,
                   "dt": dt, "horizon_steps": N, "gt_cam_speed": gt_speed, "gt_cam_height": cam_h}
    collect_report(res, rec, stab, learner, model, None, None, None, brain)
    res["passes_ego"] = pass_stats
    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, f"eval_kitti_{args.ego}.json")
    json.dump(res, open(jp, "w"), ensure_ascii=False, indent=1, default=float)
    print("[3/3] Готово:", jp)
    print_summary(res)
    f = lambda d: "—" if not d else f"{d['mean']:.2f}"
    print("\nПо разметке KITTI (класс; стоит/едет — по истине в мире), ошибка ср., м:")
    for g, byh in res["by_group"].items():
        print("    " + f"{g:<18}" + "  ".join(f"+{float(h) * 1000:.0f} мс: n={(a['hvwe'] or {}).get('n', 0):>3} HVWE {f(a['hvwe'])} п.с. {f(a['cv'])} стоит {f(a['still'])}"
                                       for h, a in byh.items()))
    if args.ego == "hvwe":
        s = res["stabilizer"] or {}
        print(f"\nПоза против истины: скорость камеры HVWE {s.get('cam_speed', 0):.2f} м/с vs OXTS {gt_speed:.2f} м/с; "
              f"высота камеры HVWE {s.get('cam_height0')} м vs ≈{cam_h:.2f} м; причина, если не измерена: {s.get('cam_height_why')}")
        print(f"Калибровка глубины: {'включена ' + str(s.get('depth_calib')) if s.get('depth_calib_on') else 'выключена'}; масштаб мира {s.get('world_scale', 1.0):.3f}; "
              f"выигрыш на новых кадрах {s.get('depth_calib_gain')}")
        print_lidar_check(lidar_rows)


if __name__ == "__main__":
    main()
