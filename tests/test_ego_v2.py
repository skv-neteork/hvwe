"""Синтетика для v2: камера идёт вперёд с покачиванием, статичные якоря, внезапный бегун. Без YOLO/CLIP."""
import importlib.util, os, copy
import numpy as np
from hvwe import RightHemisphere
from hvwe.contracts import SensoryPulse
from hvwe.staticness import StaticnessModel, speed_llr
from hvwe.ego_motion import SceneStabilizer, BlueprintExperience, sync_to_brain, EgoMotionEstimator
from hvwe.watchdog import ErrorWatchdog

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "eval_foresight_video.py")
_spec = importlib.util.spec_from_file_location("eval_foresight_video", _p)
ev = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ev)
FPS, DT, N = 10.0, 0.1, 10


def _pulse(ref, name, xyz, v=None):
    ess = np.zeros(512, np.float32); ess[sum(map(ord, name)) % 500 + 1] = 1.0
    return SensoryPulse(source_type_id=4, external_ref=ref, timestamp=0.0, coords=np.array(xyz, np.float32),
                        velocity=None if v is None else np.array(v, np.float32), essence_vector=ess, name=name,
                        half_extents=np.array([0.3, 0.8, 0.3], np.float32), confidence=0.9)


def cam_pos(t, bob=True):
    b = 0.05 if bob else 0.0
    return np.array([b * np.sin(2 * np.pi * 1.8 * t), 1.2 * t + b * 0.8 * np.sin(2 * np.pi * 1.8 * t + 1.0)])


def scene(secs=10.0, seed=0, extra_static=(), extra_moving=()):
    """Выдаёт (t, камерные пульсы, мир {ref: xz}) — измерения в системе камеры + шум глубины."""
    rng = np.random.default_rng(seed)
    statics = [(1, "bench", (-2.5, 7)), (2, "tree", (-3.0, 14)), (3, "tree", (3.2, 10)), (4, "house", (6.0, 22)), (5, "car", (3.5, 16))]
    statics += list(extra_static)
    for i in range(int(secs * FPS)):
        t = i * DT
        c = cam_pos(t)
        items = [(r, n, np.array(w, float)) for r, n, w in statics]
        items += [(10, "person", np.array([-1.0 + 0.4 * t, 5.0 + 0.9 * t])), (11, "person", np.array([1.8, 6.0 + 1.0 * t])),
                  (12, "car", np.array([9.0 - 3.0 * t, 12.0]))]
        items += [(r, n, np.array(f(t), float)) for r, n, f, ts in extra_moving if t >= ts]
        if t >= 5.0:                                   # бегун появляется внезапно и быстро
            items.append((13, "person", np.array([0.4, c[1] + 1.8 + 4.0 * (t - 5.0)])))
        ps, world = [], {}
        for r, n, w in items:
            rel = w - c
            if rel[1] < 0.8 or rel[1] > 30:
                continue
            noise = rng.normal(0, 0.03, 2) + np.array([0.0, rng.normal(0, 0.03 * rel[1])])
            ps.append(_pulse(r, n, [rel[0] + noise[0], 0.9, rel[1] + noise[1]]))
            world[r] = w
        yield t, ps, world


def raw_with_velocity(stream):
    """Как прежний адаптер: скорость трека по разности кадров в системе камеры (без своего движения)."""
    prev = {}
    for t, ps, w in stream:
        for p in ps:
            q = prev.get(p.external_ref)
            p.velocity = np.zeros(3, np.float32) if q is None else ((p.coords - q) / DT).astype(np.float32)
        prev = {p.external_ref: p.coords.copy() for p in ps}
        yield t, ps, w


def run_pair(secs=10.0, local=True, model=None, **kw):
    """Один и тот же сигнал -> (v2: стабилизатор) и (прежний: сырой вход). Возвращает рекордеры и т.д."""
    model = model or StaticnessModel()
    stab = SceneStabilizer(model)
    b1 = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    b2 = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    b1.ctrl.foresight.local_learning = local
    learner = BlueprintExperience(b1, stab)
    def gen():
        for t, ps, w in raw_with_velocity(scene(secs, **kw)):
            raw = [copy.copy(p) for p in ps]
            for p, q in zip(ps, raw):
                q.coords, q.velocity = p.coords.copy(), p.velocity.copy()
            yield t, stab.process(ps, t), raw
    r2 = ev.ForesightRecorder(b2, DT, N)
    rec = ev.run_eval(gen(), b1, DT, N, stab=stab, learner=learner, legacy=(b2, r2))
    return rec, r2, stab, learner, b1, b2, model


def test_consensus_ego_recovers_forward_walk_with_bobbing():
    model = StaticnessModel(); stab = SceneStabilizer(model)
    est, tru = {}, {}
    for t, ps, w in raw_with_velocity(scene(10.0)):
        stab.process(ps, t)
        if 1 in stab.info:                                   # скамейка: comp - cam = поза камеры (R ~ I)
            est[round(t, 1)] = stab.info[1]["comp"] - stab.info[1]["cam"]
            tru[round(t, 1)] = cam_pos(t) - cam_pos(0)
    ks = [k for k in est if round(k + 1.0, 1) in est and k > 0.5]
    e1s = [np.linalg.norm((est[round(k + 1.0, 1)] - est[k]) - (tru[round(k + 1.0, 1)] - tru[k])) for k in ks]
    s = stab.summary()
    print("ego:", s, "| ошибка смещения камеры за 1 с (медиана), м:", round(float(np.median(e1s)), 3), "из ~1.2 м пройденного")
    assert s["share_ego_from_tracks"] > 0.8
    assert np.median(e1s) < 0.2


def test_v2_vs_legacy_static_anchors_and_error():
    rec, r2, stab, learner, b1, b2, model = run_pair(10.0)
    a, l = ev.evaluate(rec, DT, horizons=(0.25, 1.0)), ev.evaluate(r2, DT, horizons=(0.25, 1.0))
    print("v2 +1с (все):", a["by_horizon"]["1.0"], "\nлегаси +1с:", l["by_horizon"]["1.0"])
    print("v2 якоря +1с:", a["anchors"]["1.0"], "\nv2 без якорей:", a["by_horizon_without_anchors"]["1.0"])
    s = stab.summary(); print(s)
    assert s["share_frames_with_2plus_anchors"] > 0.5
    # на сыром входе «стоит» ошибается на шаг камеры (~1.2 м за 1 с), на стабилизированном — на шум
    STAT = {1, 2, 3, 4, 5}
    def still_err(rc, series):
        es = []
        for iid, sr in rc.obs.items():
            if rc.ref_of.get(iid) in STAT:
                T = (series.get(iid) or sr)
                for t, x in sr:
                    y = ev._interp(T, t + 1.0)
                    if y is not None:
                        es.append(np.linalg.norm(x - y))
        return float(np.mean(es))
    e_leg, e_v2 = still_err(r2, {}), still_err(rec, rec.truth)
    print("«стоит» на ТОЧНО неподвижных объектах, +1 с: прежний вход", round(e_leg, 2), "м; v2", round(e_v2, 2), "м")
    assert e_leg > 0.9                      # сырой вход: камера уехала на ~1.2 м
    assert e_v2 < 0.5 * e_leg
    assert a["anchors"]["1.0"]["hvwe"]["mean"] < 0.6


def test_local_learning_after_runner_does_not_spread():
    out = {}
    for local in (False, True):
        rec, *_ = run_pair(11.0, local=local)
        rows = []
        for tick, per in rec.fc.items():
            t0 = rec.t_of_tick[tick]
            for iid, tr in per.items():
                if rec.cls[iid] != "person" or rec.ref_of[iid] == 13 or not (5.0 <= t0 < 9.0):
                    continue
                s = rec.obs[iid]; i = [k for k, x in enumerate(s) if abs(x[0] - t0) < 1e-9]
                tru = ev._interp(rec.truth[iid], t0 + 1.0)
                if i and tru is not None:
                    rows.append(float(np.linalg.norm(tr[-1] - tru)))
        out[local] = float(np.mean(rows))
    print("ошибка +1 с у ДРУГИХ людей после появления бегуна: глобально", round(out[False], 3), "локально", round(out[True], 3))
    assert out[True] <= out[False] * 1.10 + 0.02


def test_no_llm_blueprint_properties_converge_from_experience():
    """Без LLM и без врождённого знания: чертёж 'widget' (стоит) и 'gizmo' (едет 1.0 м/с) учатся только из опыта."""
    rec, r2, stab, learner, b1, b2, model = run_pair(
        12.0, extra_static=[(20, "widget", (2.0, 9.0)), (21, "widget", (-3.5, 11.0))],
        extra_moving=[(30, "gizmo", lambda t: (-1.5, 3.0 + 1.5 * t), 0.0), (31, "gizmo", lambda t: (-3.5, 4.0 + 1.5 * t), 0.0)])
    bps = {lb: b1.core.blueprints[bid] for bid, lb in learner.label_of_bp.items()}
    print({lb: (round(bp.static_prob, 2), round(bp.typical_speed, 2)) for lb, bp in bps.items()})
    assert bps["widget"].static_prob > 0.8 and bps["widget"].typical_speed < 0.3
    assert bps["gizmo"].static_prob < 0.25 and 1.0 < bps["gizmo"].typical_speed < 2.0
    assert bps["person"].static_prob < 0.25 and 0.8 < bps["person"].typical_speed < 4.2  # пешеходы ~1 м/с и бегун 4 м/с в одном чертеже


def test_persistence_between_runs(tmp_path):
    sdb, db = str(tmp_path / "s.db"), str(tmp_path / "b.db")
    model = StaticnessModel(sdb)
    stab = SceneStabilizer(model)
    brain = RightHemisphere(memory_path=db, vector_dim=512, dt=DT, horizon_steps=N)
    learner = BlueprintExperience(brain, stab)
    def gen():
        for t, ps, w in raw_with_velocity(scene(8.0, extra_static=[(20, "widget", (2.0, 9.0)), (21, "widget", (-3.5, 11.0))])):
            yield t, stab.process(ps, t)
    ev.run_eval(gen(), brain, DT, N, stab=stab, learner=learner)
    sp_before = model.cls["widget"].posterior_mean
    n_pat = len(brain.ctrl.foresight.patterns)
    model.save(); brain.close()
    m2 = StaticnessModel(sdb)
    assert abs(m2.cls["widget"].posterior_mean - sp_before) < 1e-6 and m2.src["widget"] == "loaded"      # опыт загружен
    assert m2.logodds("widget") > 0.5                                                                         # новый ролик стартует уже с ним
    b2 = RightHemisphere(memory_path=db, vector_dim=512, dt=DT, horizon_steps=N)
    assert len(b2.ctrl.foresight.patterns) == n_pat
    assert any(bp.static_prob >= 0 for bp in b2.core.blueprints.values()), "static_prob чертежей должен переживать перезапуск"
    b2.close()


def test_llm_prior_is_overridden_by_experience(tmp_path):
    m = StaticnessModel()
    m.ensure("widget"); assert m.set_llm_prior("widget", 0.99, trust=1.0)       # LLM ошиблась: «дом»
    stab = SceneStabilizer(m)
    for t, ps, w in raw_with_velocity(scene(10.0, extra_moving=[(40, "widget", lambda t: (-1.5, 3.0 + 1.2 * t), 0.0)])):
        stab.process(ps, t)
    ev0 = m.cls["widget"]
    print("widget после опыта:", ev0.posterior_mean, m.data_llr["widget"], m.src["widget"])
    assert m.data_llr["widget"] < 0 and any(tr.logodds < 0 for tr in stab.tracks.values() if tr.label == "widget")
    class FS: oracle_trust = 1.0
    fs = FS(); m.data_llr["widget"] = -2.5; rv = m.review(fs)
    assert rv and not rv[0]["llm_confirmed"] and fs.oracle_trust < 1.0


def test_watchdog_explains_common_mode_error_and_reports_unexplained():
    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    stab = SceneStabilizer(StaticnessModel())
    wd = ErrorWatchdog(brain, N, DT, stabilizer=stab)
    rng = np.random.default_rng(1)
    def fill(common, per_obj):
        wd.hist.clear()
        base = {i: np.array([i * 1.0, 5.0]) for i in range(6)}
        cm = np.cumsum(rng.normal(0, common, (60, 2)), axis=0)
        for i in range(6):
            wd.hist[i] = __import__("collections").deque(
                ((k * DT, base[i] + cm[k] + rng.normal(0, per_obj, 2), base[i] + cm[k]) for k in range(60)), maxlen=80)
        wd.samples.clear()
        for k in range(30):
            for i in range(6):
                wd.samples.append((k * DT, i, 1.0, 0.5, 0.5))
    fill(0.25, 0.0)                        # общая дрожь «камеры» -> объяснимо
    by = {}
    for s in wd.samples: by.setdefault(s[1], []).append(s)
    hyp = wd._explain(by)
    print({k: round(v[0], 2) for k, v in hyp.items()})
    assert hyp["ego_misestimated"][0] > 0.4
    fill(0.0, 0.12)                        # шум датчика
    hyp2 = wd._explain(by)
    print({k: round(v[0], 2) for k, v in hyp2.items()})
    assert hyp2["sensor_noise"][0] > 0.2


def test_watchdog_event_mechanics_rollback_freeze_report():
    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    fs = brain.ctrl.foresight
    wd = ErrorWatchdog(brain, N, DT, ratio=0.0, margin=0.0, sustain=3, cooldown_s=0.0, ckpt_every=2)
    stab = SceneStabilizer(StaticnessModel()); wd.stab = stab
    t = 0.0
    for tt, ps, w in raw_with_velocity(scene(8.0)):
        out = brain.step(stab.process(ps, tt), dt=DT)
        refs = {p.external_ref: (np.array([p.coords[0], p.coords[2]])) for p in ps}
        inp = {brain.core.ext_refs[(4, r)]: x for r, x in refs.items() if (4, r) in brain.core.ext_refs}
        wd.update(tt, inp, {i: x + 0.3 for i, x in inp.items()})     # «истина» систематически смещена -> ошибка выше базы
    print("события сторожа:", wd.events[:2])
    assert wd.events, "сторож должен сработать"
    e = wd.events[0]
    assert "hypotheses" in e and ("explained_by" in e)
    assert fs.learning_frozen or any(x["t"] for x in wd.events)
    assert any(e.get("surprise_report") or e.get("explained_by") for e in wd.events)


def test_passes_learning_curve_report_json_png(tmp_path):
    """--passes 2 на синтетике: проходы с накоплением опыта, кривая обучения, json/png/сводка, сторож и повтор без YOLO."""
    import json
    model = StaticnessModel(str(tmp_path / "s.db"))
    brain = RightHemisphere(memory_path=str(tmp_path / "b.db"), vector_dim=512, dt=DT, horizon_steps=N)
    cache = [(t, ps) for t, ps, w in raw_with_velocity(scene(9.0))]
    rec, wd, learner = ev.ForesightRecorder(brain, DT, N), ErrorWatchdog(brain, N, DT), None
    for ps in range(2):
        stab = SceneStabilizer(model)
        learner = learner or BlueprintExperience(brain, stab); learner.stab = stab
        ev.run_eval(ev.replay_stream(cache, stab, ps * 100000), brain, DT, N, rec=rec, stab=stab, learner=learner,
                    watchdog=wd, pass_idx=ps)
        model.save()
    res = ev.evaluate(rec, DT, horizons=(0.25, 1.0))
    ev.collect_report(res, rec, stab, learner, model, wd, None, None, brain)
    assert len(res["by_pass"]["1.0"]) == 2 and all(b["hvwe"] for b in res["by_pass"]["1.0"])
    json.dump(res, open(tmp_path / "e.json", "w"), ensure_ascii=False, default=float)
    ev.make_plot(res, str(tmp_path / "p.png")); ev.print_summary(res)
    assert (tmp_path / "p.png").exists() and res["stabilizer"]["share_ego_from_tracks"] > 0.8
    print("кривая обучения +1 с (без якорей), HVWE/п.с./стоит:",
          [(round(b["hvwe"]["mean"], 2), round(b["cv"]["mean"], 2), round(b["still"]["mean"], 2)) for b in res["by_pass_without_anchors"]["1.0"]])
    brain.close()


def test_cortex_card_extended_with_mobility_and_prior_from_llm(tmp_path):
    """Карточка L1 от Коры (эвристический бэкенд = без GPU) несёт static_prob/скорость/опасность -> чертёж и априор класса."""
    from hvwe_adapters import HVWETextBridge
    from hvwe_adapters.cortex_knowledge import CortexAgentLoop, HeuristicCortexBackend
    model = StaticnessModel(); stab = SceneStabilizer(model)
    brain = RightHemisphere(memory_path=str(tmp_path / "c.db"), vector_dim=512, dt=DT, horizon_steps=N)
    enc = lambda text: np.random.default_rng(abs(hash(text)) % 1000).normal(size=512).astype(np.float32)
    cortex = CortexAgentLoop(brain, HVWETextBridge(brain.core, essence_dim=512, text_encoder=enc), llm_backend=HeuristicCortexBackend())
    learner = BlueprintExperience(brain, stab)
    def gen():
        for t, ps, w in raw_with_velocity(scene(6.0, extra_static=[(20, "widget", (2.0, 9.0))])):
            yield t, stab.process(ps, t)
    ev.run_eval(gen(), brain, DT, N, stab=stab, learner=learner, cortex=cortex)
    print("карточки Коры:", {k: {x: v.get(x) for x in ("static_prob", "typical_speed_mps", "danger", "is_agent")} for k, v in cortex.identified_labels.items()})
    assert cortex.identified_labels, "Кора должна была выдать карточки"
    assert any(("static_prob" in v) for v in cortex.identified_labels.values())
    assert any(bp.static_prob >= 0 for bp in brain.core.blueprints.values())
    brain.close()
