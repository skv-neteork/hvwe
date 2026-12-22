"""a6: нити сцены, якоря по экземпляру, нулевая скорость статики, склейка осколков, сторож new_agent, рефлекс tau,
постоянство объектов, подтверждение склейки сцены. Синтетика follow-cam: tests/followcam.py (без YOLO/CLIP)."""
import copy, dataclasses, importlib.util, os, sqlite3, subprocess, sys
import numpy as np
from hvwe import RightHemisphere
from hvwe.contracts import SensoryPulse
from hvwe.staticness import StaticnessModel
from hvwe.scene_graph import ThreadGraph, LINK_RIGID
from hvwe.ego_motion import SceneStabilizer, BlueprintExperience, sync_to_brain
from hvwe.watchdog import ErrorWatchdog
import followcam as fc
from followcam import DT, N, V_CAM, scene, cam_pos

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "eval_foresight_video.py")
_spec = importlib.util.spec_from_file_location("eval_foresight_video", _p)
ev = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ev)
STATIC_REFS = {1, 4} | {100 + k for k in range(12)} | {200 + k for k in range(6)}
MOVERS = {10, 11, 13, 30, 40}
_CACHE = {}


def run_followcam(passes=3, size_blend=0.0, **kw):
    key = (passes, size_blend, tuple(sorted(kw.items())))
    if key in _CACHE:
        return _CACHE[key]
    model, graph = StaticnessModel(), ThreadGraph()
    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    wd, rec, learner = ErrorWatchdog(brain, N, DT), ev.ForesightRecorder(brain, DT, N), None
    T_hist, out_refs, anchors_by_frame, stabs = [], [], [], []
    for ps in range(passes):
        stab = SceneStabilizer(model, graph=graph, size_blend=size_blend)
        stabs.append(stab)
        learner = learner or BlueprintExperience(brain, stab)
        learner.stab = stab
        wd.new_pass()

        def gen():
            for t, pl, w in scene(14.0, seed=0, **kw):
                bg = pl.bg
                pl = [dataclasses.replace(p, external_ref=p.external_ref + ps * 100000) for p in pl]
                out = stab.process(pl, t, bg=bg)
                T_hist.append((ps, t, stab.T.copy()))
                out_refs.append((ps, t, [(p.external_ref % 100000, p.name, np.asarray(p.coords)[[0, 2]].copy()) for p in out if not p.predicted]))
                anchors_by_frame.append((ps, t, {r % 100000 for r, i in stab.info.items() if i["anchor"]}))
                yield t, out, pl
        ev.run_eval(gen(), brain, DT, N, rec=rec, stab=stab, learner=learner, watchdog=wd, pass_idx=ps)
        stab.finish()
    res = dict(model=model, graph=graph, brain=brain, wd=wd, rec=rec, T=T_hist, out_refs=out_refs, anchors=anchors_by_frame, stabs=stabs)
    _CACHE[key] = res
    return res


def mover_rows(rec, refs=MOVERS):
    rows = []
    for tick, per in rec.fc.items():
        t0 = rec.t_of_tick[tick]
        for iid, traj in per.items():
            ref = rec.ref_of[iid] % 100000
            if ref not in refs:
                continue
            s = rec.obs[iid]
            i = [k for k, x in enumerate(s) if abs(x[0] - t0) < 1e-9]
            tru = ev._interp(rec.truth[iid], t0 + 1.0)
            if i and tru is not None:
                p0, v = s[i[0]][1], ev._cv_velocity(s, i[0])
                rows.append((int(t0 // ev.PASS_T), ref, np.linalg.norm(traj[-1] - tru),
                             np.linalg.norm(p0 + (v if v is not None else 0.0) - tru), np.linalg.norm(p0 - tru)))
    return rows


def test_walkers_excluded_from_anchors_and_ego_speed():
    R = run_followcam()
    for ps, t, anc in R["anchors"]:
        assert not (anc & {10, 11, 13, 14, 15, 20, 21, 30, 40}), (ps, t, anc)         # живые и носимые никогда не опора
        assert anc <= STATIC_REFS
    assert any(len(a) >= 3 for _, t, a in R["anchors"] if t > 3.0)
    T = {(ps, round(t, 1)): T for ps, t, T in R["T"]}
    for ps in range(3):
        speed = np.linalg.norm(T[(ps, 12.0)] - T[(ps, 3.0)]) / 9.0
        print("ego speed pass", ps + 1, round(float(speed), 3), "м/с (истина 1.4)")
        assert abs(speed - V_CAM) < 0.25
    st = R["model"].cls["person"].posterior_mean
    print("класс person: P(статичен) =", round(st, 3))
    assert st < 0.3                         # камера шла за людьми, но мировое свидетельство: люди движутся


def test_errors_do_not_grow_over_three_passes_and_anchors_exact():
    R = run_followcam()
    rows = mover_rows(R["rec"])
    per = [(np.mean([r[2] for r in rows if r[0] == p]), np.mean([r[3] for r in rows if r[0] == p]), np.mean([r[4] for r in rows if r[0] == p])) for p in range(3)]
    print("движущиеся, +1 с, по проходам (HVWE, п.с., стоит):", [tuple(round(float(x), 3) for x in a) for a in per])
    assert per[2][0] <= 1.15 * per[0][0] + 0.05 and per[1][0] <= 1.15 * per[0][0] + 0.05
    assert all(a[0] < a[2] for a in per)                      # лучше «стоит»
    res = ev.evaluate(R["rec"], DT, horizons=(0.25, 1.0))
    a = res["anchors"]["1.0"]
    print("якоря +1 с: HVWE", round(a["hvwe"]["mean"], 3), "стоит", round(a["still"]["mean"], 3), "п.с.", round(a["cv"]["mean"], 3))
    assert a["hvwe"]["mean"] <= 1.05 * a["still"]["mean"] + 0.02          # статика прогнозируется ровно на месте


def test_runner_is_one_track_and_watchdog_picks_new_agent():
    R = run_followcam(1, oncoming=False, passing=False)
    refs = set()
    for ps, t, out in R["out_refs"]:
        refs |= {r for r, n, xz in out if r in (13, 14, 15)}
    print("номера бегуна на выходе:", refs, "| склеено осколков:", R["stabs"][0].stats["merged_fragments"])
    assert refs == {13} and R["stabs"][0].stats["merged_fragments"] >= 2
    rec = R["rec"]
    runner_iids = {i for i, r in rec.ref_of.items() if r % 100000 == 13}
    ev_runner = [e for e in R["wd"].events if set(e["objects_flagged"]) & runner_iids]
    print("события сторожа по бегуну:", [(e["t"], e["explained_by"], e["hypotheses"]) for e in ev_runner])
    assert ev_runner and all(e["explained_by"] == "new_agent" for e in ev_runner)


def test_fragment_merge_rule_is_generic():
    def P(ref, name, x, z, he=(0.3, 0.8, 0.3)):
        return SensoryPulse(4, ref, 0.0, np.array([x, 0.9, z], np.float32), name=name, half_extents=np.array(he, np.float32))
    s = SceneStabilizer(StaticnessModel())
    s.process([P(1, "bench", -3, 9), P(2, "car", 3, 12)], 0.0)
    out = s.process([P(1, "bench", -3, 9), P(2, "car", 3, 12), P(7, "person", 0.0, 5.0), P(8, "person", 0.1, 5.05), P(9, "person", 0.05, 4.95),
                     P(10, "person", 2.5, 5.0)], 0.1)
    names = sorted(p.external_ref for p in out)
    print("после склейки:", names, s.alias)
    assert names == [1, 2, 7, 10]                   # три осколка в одном радиусе -> один; человек в 2.5 м — отдельный
    out = s.process([P(1, "bench", -3, 9), P(2, "car", 3, 12), P(7, "person", 0.0, 5.0), P(8, "person", 2.0, 8.0), P(10, "person", 2.5, 5.0)], 0.2)
    assert 8 in {p.external_ref for p in out}       # разошёлся с главным — снова отдельный объект


def test_looming_tau_scale_free_and_nearmiss_only_moving_cars():
    R = run_followcam(1)
    rec, st = R["rec"], R["stabs"][0]
    iid = next(i for i, r in rec.ref_of.items() if r == 40)
    pairs = [(t, tau, rec.camd[iid][k][1]) for k, (t, tau) in enumerate(rec.tau[iid])]
    ok = [(t, tau, d) for t, tau, d in pairs if np.isfinite(tau) and d > 3]
    true = lambda d: d / (5.0 + V_CAM)
    err = float(np.median([abs(tau - true(d)) / true(d) for t, tau, d in ok]))
    print("tau встречной машины: медианная отн. ошибка", round(err, 3), "| тревог (tau<1 с):", sum(1 for _, tau, _ in pairs if tau < 1.0))
    assert err < 0.2 and any(tau < 1.0 for _, tau, _ in pairs)
    lo = ev.looming_report(rec, DT)
    print("looming:", lo["methods"]["tau"], "| по дальности:", lo["methods"]["cv_dist"])
    assert lo["methods"]["tau"]["events_detected"] >= 1
    # масштаб не важен: все размеры и глубины х2 -> тот же tau
    s1, s2 = SceneStabilizer(StaticnessModel()), SceneStabilizer(StaticnessModel())
    taus = []
    for s, k in ((s1, 1.0), (s2, 2.0)):
        for t, ps, w in scene(6.0, runner=False, passing=False):
            ps = [dataclasses.replace(p, coords=(p.coords * k).astype(np.float32), half_extents=(p.half_extents * k).astype(np.float32)) for p in ps]
            s.process(ps, t)
        taus.append(s.info[40]["tau"])
    print("tau при масштабе 1 и 2:", taus)
    assert abs(taus[0] - taus[1]) / max(taus) < 0.05
    res = ev.evaluate(rec, DT, horizons=(0.25, 1.0))
    e = res["early_warning"]
    print("сближения: учтено событий", len(e["events"]), "пропущено припаркованных/медленных:", e["approaches_by_parked_or_slow_cars_ignored"])
    assert e["approaches_by_parked_or_slow_cars_ignored"] >= 1
    moving = {i for i, r in rec.ref_of.items() if r % 100000 in (30, 40)}
    assert all(x["car"] in moving for x in e["events"])


def test_thread_graph_rigid_core_consolidation_and_backward_compat(tmp_path):
    g = ThreadGraph()
    rng = np.random.default_rng(0)
    stat = {1: np.array([-3.0, 9.0]), 2: np.array([3.5, 12.0]), 3: np.array([-3.0, 21.0]), 4: np.array([3.5, 30.0])}
    walk = {10: np.array([-0.5, 4.0]), 11: np.array([0.7, 4.2])}
    labels = {1: "bench", 2: "car", 3: "bench", 4: "car", 10: "person", 11: "person"}
    for k in range(40):
        t = k * 0.1
        cam = np.array([0.0, 1.4 * t])
        pos = {r: p - cam + rng.normal(0, 0.05, 2) for r, p in stat.items()}
        pos.update({r: p + np.array([0.0, 1.4 * t]) - cam + rng.normal(0, 0.05, 2) for r, p in walk.items()})
        g.update(t, pos, labels, {r: float(p[1]) for r, p in pos.items()})
    w = {1: 1.0, 2: 0.05, 3: 1.0, 4: 0.05, 10: 0.05, 11: 0.05}
    core, mem = g.rigid_core(list(w), w)
    print("жёсткое ядро:", sorted(core), "| нить person-person", round(g.s(10, 11), 2), "| person-bench", round(g.s(10, 1), 2), "| bench-car", round(g.s(1, 2), 2))
    assert core == {1, 2, 3, 4} and g.s(10, 11) >= LINK_RIGID and g.s(10, 1) < 0.2
    # те же нити при другом масштабе глубины: структура до масштаба
    g2 = ThreadGraph()
    for k in range(40):
        t = k * 0.1; cam = np.array([0.0, 1.4 * t])
        g2.update(t, {r: (p - cam) * 1.7 for r, p in stat.items()}, labels, {r: 1.0 for r in stat})
    assert all(g2.s(a, b) >= LINK_RIGID for a in stat for b in stat if a < b)
    # консолидация по парам классов, обратная совместимость БД (старая БД без таблицы thread_links)
    path = str(tmp_path / "old.static")
    c = sqlite3.connect(path); c.execute("CREATE TABLE static_classes (label TEXT PRIMARY KEY, alpha REAL, beta REAL, llr REAL, conf INTEGER, miss INTEGER, data_llr REAL, src TEXT, props TEXT, reviewed INTEGER)"); c.commit(); c.close()
    g3 = ThreadGraph(path)
    g3.labels.update(labels); g3.dist, g3.strength = g.dist, g.strength
    g3.consolidate(min_len=10)
    g4 = ThreadGraph(path)
    print("консолидировано по парам классов:", {k: round(v[0], 2) for k, v in g4.pair.items()})
    assert g4.pair[("bench", "car")][0] > 0.5 and g4.pair[("person", "person")][0] > 0.5 and g4.pair[("bench", "person")][0] < 0.3
    assert StaticnessModel(path).cls == {}                      # модель подвижности читает ту же БД без ошибок


def test_size_depth_blend_reduces_depth_noise():
    errs = {}
    for sb in (0.0, 0.35):
        s = SceneStabilizer(StaticnessModel(), size_blend=sb)
        e = []
        for t, ps, w in scene(14.0, seed=3, runner=False, passing=False, oncoming=False):
            true = {}
            for p in ps:
                true[p.external_ref] = None
            s.process(ps, t)
            for r, inf in s.info.items():
                wz = w.get(r)
                if wz is not None and t > 4:
                    e.append(abs(inf["cam"][1] - (wz[1] - cam_pos(t)[1])) / max(1.0, wz[1] - cam_pos(t)[1]))
        errs[sb] = float(np.mean(e))
    print("относительная ошибка глубины: моно", round(errs[0.0], 4), "| смесь с размером", round(errs[0.35], 4))
    assert errs[0.35] < errs[0.0]


def test_camera_turn_keeps_scene_objects_live_and_recovers_them():
    brain = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    s = SceneStabilizer(StaticnessModel())
    cuts, iid_before, iid_after, ghosts = 0, {}, {}, 0
    for t, ps, w in scene(14.0, turn=(3.0, 4.6, 7.0, 8.6, 90.0), reref_gap=3.0):
        out = s.process(ps, t)
        ghosts += sum(1 for p in out if p.predicted)
        o = brain.step(out, dt=DT)
        sync_to_brain(brain, s)
        cuts += int(o["scene_cut"])
        if abs(t - 3.0) < 1e-6:
            iid_before = {r: i for (st, r), i in brain.core.ext_refs.items() if st == 4}
        if abs(t - 13.9) < 1e-6:
            iid_after = {r: i for (st, r), i in brain.core.ext_refs.items() if st == 4}
    kept = [r for r in iid_before if r in iid_after and iid_after[r] == iid_before[r]]
    print("SCENE_CUT:", cuts, "| прогнозных пульсов вне кадра:", ghosts, "| возвратов:", s.stats["reentries"],
          "| ошибки возврата, м:", [e["err_m"] for e in s.reentry_errors][:8], "| те же экземпляры до/после:", len(kept), "из", len(iid_before))
    assert cuts == 0 and ghosts > 100
    assert s.stats["reentries"] >= 3 and len(kept) >= 3
    assert all(e["err_m"] < 5.0 for e in s.reentry_errors)


def test_ghost_uncertainty_grows_and_far_ghosts_go_to_place_memory():
    s = SceneStabilizer(StaticnessModel(), ghost_sigma_max=1.0)
    for k in range(12):
        s.process([SensoryPulse(4, 5, 0.0, np.array([0.0, 0.9, 10.0 - 0.14 * k], np.float32), name="person",
                                half_extents=np.array([0.3, 0.85, 0.3], np.float32)), SensoryPulse(4, 6, 0.0, np.array([3.0, 0.9, 12.0], np.float32), name="bench")], 0.1 * k)
    sig = []
    for k in range(12, 80):
        s.process([SensoryPulse(4, 6, 0.0, np.array([3.0, 0.9, 12.0 - 0.14 * k], np.float32), name="bench")], 0.1 * k)
        tr = s.tracks.get(5)
        if tr is not None:
            sig.append(float(np.sqrt(max(tr.free.P[0, 0], tr.free.P[1, 1]))))
    print("sigma призрака, м:", [round(x, 2) for x in sig[::5]], "| в память места:", s.place_memory[:2])
    assert sig[-1] > sig[0] and 5 not in s.tracks and any(m["label"] == "person" for m in s.place_memory)


def test_scene_cut_confirmation_and_ego_explained_exit():
    def P(ref, x, z, pred=0):
        return SensoryPulse(4, ref, 0.0, np.array([x, 0.9, z], np.float32), name="car", predicted=pred,
                            essence_vector=np.eye(512, dtype=np.float32)[ref % 500 + 1])
    old = [P(1, -2, 6), P(2, 0, 6), P(3, 2, 6), P(4, 4, 6)]
    # а) v2-поведение по умолчанию: склейка сразу
    b = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    b.step(old, dt=DT)
    assert b.step([P(9, 0, 9)], dt=DT)["scene_cut"] is True
    # б) подтверждение: загородили/развернулись на пару кадров, старое вернулось -> склейки нет
    b = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    b.scene_cut_confirm_ticks = 3
    b.step(old, dt=DT)
    cuts = [b.step([P(9, 0, 9)], dt=DT)["scene_cut"], b.step([P(9, 0, 9)], dt=DT)["scene_cut"], b.step(old, dt=DT)["scene_cut"], b.step(old, dt=DT)["scene_cut"]]
    print("б) склейки:", cuts, "отменено ложных:", b.false_cuts_cancelled)
    assert not any(cuts) and b.false_cuts_cancelled == 1 and len(b.core.instances) >= 5
    # в) настоящая склейка: старое не вернулось за 3 кадра -> подтверждена
    b = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    b.scene_cut_confirm_ticks = 3
    b.step(old, dt=DT)
    cuts = [b.step([P(9, 0, 9)], dt=DT)["scene_cut"] for _ in range(4)]
    print("в) склейки:", cuts)
    assert cuts == [False, False, False, True]      # обнаружено на 1-м кадре, подтверждено через 3 кадра
    # г) исчезновение объяснено своим движением (прогноз «вне кадра»): склейка не срабатывает даже без подтверждения
    b = RightHemisphere(memory_path=":memory:", vector_dim=512, dt=DT, horizon_steps=N)
    b.step(old, dt=DT)
    assert b.step([P(1, -2, 6, 2), P(2, 0, 6, 2), P(3, 2, 6, 2), P(4, 4, 6, 2), P(9, 0, 9)], dt=DT)["scene_cut"] is False


def test_colab_command_flags_match_script():
    out = subprocess.run([sys.executable, _p, "--help"], capture_output=True, text=True, cwd=os.path.dirname(_p)).stdout
    for flag in ("--video", "--sample_fps", "--max_sec", "--db", "--passes", "--out_dir"):
        assert flag in out, flag


def test_sparse_statics_walkers_still_excluded():
    model = StaticnessModel()
    for ps in range(3):
        s, anc, Th = SceneStabilizer(model), set(), {}
        for t, pl, w in scene(7.0, seed=0, sparse=True, runner=False, oncoming=False, passing=False):
            s.process(pl, t, bg=pl.bg); Th[round(t, 1)] = s.T.copy()
            if t > 1.5:
                anc |= {r for r, i in s.info.items() if i["anchor"]}
        sp = float(np.linalg.norm(Th[6.0] - Th[1.0]) / 5)
        print("редкая статика, проход", ps + 1, "опоры:", sorted(anc), "скорость камеры", round(sp, 2), "P(person статичен)", round(model.cls["person"].posterior_mean, 2))
        assert anc <= {1, 2, 3, 4} and sp > 0.9
    assert model.cls["person"].posterior_mean < 0.2
