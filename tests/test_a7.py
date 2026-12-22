"""a7: своё движение по точкам фона (RANSAC) + врождённый запрет самоподтверждения (agent не опора; класс учится только в
кадрах, где своё движение подтверждено фоном). Синтетика follow-cam, воспроизводящая провал реального a6 (tests/followcam.py, follow=True):
три неподвижных объекта, люди с зонтами идут с камерой, 3 прохода с сохраняемой БД подвижности."""
import dataclasses, importlib.util, inspect, os, tempfile
import numpy as np
from hvwe import RightHemisphere
from hvwe.staticness import StaticnessModel
from hvwe.scene_graph import ThreadGraph
from hvwe.ego_motion import SceneStabilizer, BlueprintExperience
from hvwe.watchdog import ErrorWatchdog
from followcam import DT, N, V_CAM, scene

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "eval_foresight_video.py")
_spec = importlib.util.spec_from_file_location("eval_foresight_video", _p)
ev = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ev)
WALKERS, CAR, MOVERS = {10, 11}, 2, {10, 11, 13}
_CACHE = {}


def run_follow(use_bg=True, passes=3, secs=14.0, mono=False, noise=None, vo=False):
    """-> по проходам: P(person статичен), скорость камеры, мировые скорости идущих и припаркованной машины, ошибки +1 с."""
    key = (use_bg, mono, noise, vo)
    if key in _CACHE:
        return _CACHE[key]
    sdb = os.path.join(tempfile.mkdtemp(), "m.db.static")
    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    wd, rec, learner, out = ErrorWatchdog(brain, N, DT), ev.ForesightRecorder(brain, DT, N), None, []
    for ps in range(passes):
        model, graph = StaticnessModel(sdb), ThreadGraph(sdb)            # память переживает проходы (как --db)
        stab = SceneStabilizer(model, graph=graph)
        if vo:
            from hvwe_adapters.sensors import OpenCVVO
            stab.pose_sources.append(OpenCVVO())
        has_bg = "bg" in inspect.signature(stab.process).parameters
        learner = learner or BlueprintExperience(brain, stab)
        learner.stab = stab
        wd.new_pass()
        Th, anc = {}, []

        def gen():
            for t, pl, w in scene(secs, seed=0, follow=True, oncoming=False, passing=False, split_runner=False, mono=mono, depth_noise=noise):
                pl2 = [dataclasses.replace(p, external_ref=p.external_ref + ps * 100000) for p in pl]
                o = stab.process(pl2, t, bg=pl.bg) if (has_bg and use_bg) else stab.process(pl2, t)
                Th[round(t, 1)] = stab.T.copy()
                ci = stab.info.get(CAR + ps * 100000)
                if ci is not None and t > 9.0:                 # машина видна ~5.5 с; с запасом на горизонт подтверждения
                    anc.append(bool(ci["anchor"]))
                yield t, o, pl2
        ev.run_eval(gen(), brain, DT, N, rec=rec, stab=stab, learner=learner, watchdog=wd, pass_idx=ps)
        stab.finish(); model.save()
        sp = {}
        for r, tr in stab.tracks.items():
            sp.setdefault(r % 100000, []).extend(getattr(tr, "speeds", []) or [])
        sp = {r: v for r, v in sp.items() if v}
        if not sp:                                         # a6: скоростей треков не хранит — берём медленный фильтр в конце
            sp = {r % 100000: [float(np.linalg.norm(tr.evid.vel))] for r, tr in stab.tracks.items() if tr.evid is not None}
        med = lambda r: float(np.median(sp[r])) if sp.get(r) else float("nan")
        out.append(dict(anchors=None, p_person=model.cls["person"].posterior_mean, cam=float(np.linalg.norm(Th[12.0] - Th[2.0]) / 10.0),
                        walk=np.nanmean([med(r) for r in WALKERS]), car=med(CAR),
                        car_anchor=float(np.mean(anc)) if anc else 0.0, map=stab.summary().get("map_size", 0)))
    rows = []
    for tick, per in rec.fc.items():
        t0 = rec.t_of_tick[tick]
        for iid, traj in per.items():
            if rec.ref_of[iid] % 100000 not in MOVERS:
                continue
            s = rec.obs[iid]
            i = [k for k, x in enumerate(s) if abs(x[0] - t0) < 1e-9]
            tru = ev._interp(rec.truth[iid], t0 + 1.0)
            if i and tru is not None:
                p0, v = s[i[0]][1], ev._cv_velocity(s, i[0])
                rows.append((int(t0 // ev.PASS_T), np.linalg.norm(traj[-1] - tru), np.linalg.norm(p0 + (v if v is not None else 0.0) - tru), np.linalg.norm(p0 - tru),
                             rec.ref_of[iid] % 100000, round(t0 % ev.PASS_T, 1)))
    full = ev.evaluate(rec, DT)                             # как в сводке eval: якоря и все объекты, +1 с
    out[0]["anchors"] = {k: full["anchors"]["1.0"][k]["mean"] if full["anchors"]["1.0"][k] else None for k in ("hvwe", "cv", "still")}
    out[0]["overall"] = {k: full["by_horizon"]["1.0"][k]["mean"] for k in ("hvwe", "cv", "still")}
    print("якоря +1 с HVWE/п.с./стоит", out[0]["anchors"], "все", out[0]["overall"])
    for ps in range(passes):
        r = [x for x in rows if x[0] == ps]
        out[ps]["err"] = tuple(float(np.mean([x[k] for x in r])) for k in (1, 2, 3))
    for ps, o in enumerate(out):
        print(f"{'фон' if use_bg else 'без фона'}{' моно' if mono else ''} проход {ps + 1}: P(person статичен) {o['p_person']:.2f}, камера {o['cam']:.2f} м/с, "
              f"идущие {o['walk']:.2f} м/с, машина {o['car']:.2f} м/с (опора {100 * o['car_anchor']:.0f}%), карта {o['map']}, +1 с движущиеся HVWE/п.с./стоит " + "/".join(f"{x:.2f}" for x in o["err"]))
    _CACHE[key] = out
    _CACHE[("rows",) + key] = rows
    return out


def test_followcam_background_ego_no_self_confirmation():
    out = run_follow(True)
    for o in out:
        assert o["p_person"] < 0.2                      # класс «человек» не учится статичности
        assert abs(o["cam"] - V_CAM) < 0.2              # своё движение по фону
        assert abs(o["walk"] - V_CAM) < 0.35            # идущие с камерой — 1.4 м/с в мире
        assert o["car"] < 0.3                           # припаркованная машина стоит на всех проходах
        assert o["err"][0] < o["err"][2]                # лучше «стоит»
        assert abs(o["cam"] - V_CAM) < 0.03 * V_CAM and abs(o["walk"] - V_CAM) < 0.03 * V_CAM   # a8: поза по карте, без дрейфа
        assert o["car_anchor"] > 0.5                    # a8: припаркованная машина — опора (по согласованности, без списка классов)
    for o in out[1:]:
        assert o["err"][0] < o["err"][1]                # a8: со 2-го прохода точнее постоянной скорости
    # a8: всплеска 2-го прохода нет (поправки-паттерны применяются, только если доказали точность против прогноза без них)
    assert max(o["err"][0] for o in out) <= 1.15 * out[0]["err"][0] + 0.02
    assert max(o["cam"] for o in out) - min(o["cam"] for o in out) < 0.05


def test_followcam_without_background_reproduces_failure():
    """Та же сцена без точек фона: опор почти нет, мир «едет» с людьми — сцена действительно воспроизводит провал."""
    out = run_follow(False)
    assert any(o["walk"] < 0.8 or o["car"] > 0.5 or abs(o["cam"] - V_CAM) > 0.4 for o in out)


def test_agents_never_anchor_and_class_waits_for_background():
    model = StaticnessModel()
    s = SceneStabilizer(model)
    lo0 = model.data_llr.get("person", 0.0)
    for t, pl, w in scene(6.0, seed=1, follow=True, runner=False, oncoming=False, passing=False):
        s.process(pl, t, bg=None if 2.0 < t < 4.0 else pl.bg)
        assert not any(i["anchor"] for i in s.info.values() if i["cls"] == "person")   # a8: машина может стать опорой, люди — нет
        if 2.0 < t < 4.0:
            lo_mid = model.data_llr.get("person", 0.0)
    assert s.has_bg and model.data_llr["person"] < lo0                         # с фоном: люди — свидетельство движения
    st = s.summary()
    assert st["share_ego_from_bg"] > 0.5 and st["mean_bg_inliers"] >= 8


def test_background_flow_cv2_shift():
    """Адаптер: Shi-Tomasi вне рамок + LK туда-обратно -> пары (x, z); сдвиг кадра на 5 px при глубине 10 м -> 0.083 м вбок."""
    import pytest
    cv2 = pytest.importorskip("cv2")
    from hvwe_adapters.vision_yolo_clip import BackgroundFlow
    from hvwe.ego_motion import background_ego
    g = cv2.GaussianBlur(np.random.default_rng(0).random((520, 700)).astype(np.float32), (0, 0), 2)
    base = ((g - g.min()) / (g.max() - g.min()) * 255).astype(np.uint8)
    im0, im1 = np.dstack([base[20:500, 20:660]] * 3), np.dstack([base[20:500, 25:665]] * 3)
    d = np.full((480, 640), 10.0, np.float32); d[0, 0] = 25.0
    f, box = BackgroundFlow(), [(300, 200, 360, 400)]
    assert f.step(im0, d, box, 600.0) is None
    a, b, z, ids, ys = f.step(im1, d, box, 600.0)[:5]
    assert len(a) >= 50 and len(set(ids.tolist())) == len(ids)
    im2 = np.dstack([base[20:500, 30:670]] * 3)
    a2, b2, z2, ids2, ys2 = f.step(im2, d, box, 600.0)[:5]
    assert len(set(ids.tolist()) & set(ids2.tolist())) >= 0.5 * len(ids)      # a8: точки сохраняют номера между кадрами
    e = background_ego(a, b)
    assert abs(e.t[0] - 5 * 10 / 600) < 0.01 and abs(e.t[1]) < 0.02 and e.inliers.sum() >= 0.9 * len(a)



def test_followcam_mono_depth_compression_a9():
    """a9: та же сцена, но глубина как у DepthProvider (линейно по обратной глубине: дальнее сжато) — так провалился a8 на
    реальном видео (камера 0.49, машина 0.42 м/с). Глубина ориентиров — триангуляцией по лучам, моно калибруется по ней.
    Масштаб карты — калибровочный (пропорции), поэтому проверяем отношения к скорости камеры."""
    out = run_follow(True, mono=True)
    for o in out:
        assert abs(o["walk"] / o["cam"] - 1.0) < 0.05          # идущие с камерой — как камера
        assert o["car"] < 0.2 * o["cam"]                       # припаркованная машина почти стоит (a8: 0.86 от камеры)
        assert o["car_anchor"] > 0.5 and o["p_person"] < 0.2
        assert o["err"][0] < o["err"][1] < o["err"][2]          # точнее постоянной скорости


def test_followcam_inverse_depth_a10():
    """a10: моно — честная обратная глубина с ошибкой масштаба/сдвига (как метрическая Depth Anything); карта уточняет масштаб
    триангуляцией. Неподвижные по карте прогнозируются своим положением на карте — не хуже «стоит» и п.с."""
    out = run_follow(True, mono="inv")
    for o in out:
        assert abs(o["walk"] / o["cam"] - 1.0) < 0.05 and o["car"] < 0.1 * o["cam"] and o["car_anchor"] > 0.5
        assert o["p_person"] < 0.2
    for o in out[1:]:
        assert o["err"][0] < o["err"][1]
    a, al = out[0]["anchors"], out[0]["overall"]
    assert a["hvwe"] <= 1.03 * a["still"] and a["hvwe"] < a["cv"]          # якоря: прогноз = место на карте (= «стоит»)
    assert al["hvwe"] <= al["cv"]
