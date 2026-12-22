"""
Проверка прогноза полушария HVWE на реальном видео, v2. Ядро почти не трогаем (см. CHANGES), логика — в модулях:
  hvwe.ego_motion (собственное движение, сглаживание, якоря, опыт чертежей), hvwe.staticness (подвижность классов),
  hvwe.watchdog (сторож ошибки), hvwe_adapters.cortex_knowledge (карточка L1 от Коры/эвристики).
Сверка: прогноз полушария +250 мс и +1 с против положения трека позже; базовые линии «стоит» и «пост. скорость» получают ТОТ ЖЕ
(стабилизированный, сглаженный) вход. Рядом — прогон «как раньше» (сырой вход) для справки.
--passes N: то же видео N раз подряд с накоплением опыта (кривая обучения). --db файл: память переживает запуски.
Выход: eval_foresight.json, eval_foresight.png, сводка по-русски.
"""
import argparse, json, os
from collections import defaultdict
import numpy as np

CAR_CLS = {"car", "truck", "bus"}
PERSON_CLS = {"person"}
MOVING_MPS = 1.0         # сближение считается только если машина реально едет (скорость выше порога)
LOOM_NEAR_M = 3.0        # «столкновение» для рефлекса приближения: дальность до камеры < порога
PASS_T = 1000.0          # сдвиг времени между проходами (время ряда = t + проход * PASS_T)


def cls_group(name):
    n = (name or "").lower()
    return "person" if n in PERSON_CLS else ("car" if n in CAR_CLS else "other")


class ForesightRecorder:
    """Читает прогнозы полушария через публичный brain.last_forecast; ничего в ядре не меняет."""

    def __init__(self, brain, dt, horizon_steps):
        self.brain, self.dt, self.N = brain, dt, horizon_steps
        self.obs = defaultdict(list)                     # iid -> [(t, xz)]  вход, который видело полушарие
        self.truth = defaultdict(list)                   # iid -> [(t, xz)]  положение без сглаживания (после компенсации)
        self.cls, self.ref_of, self.cap, self.danger = {}, {}, {}, {}
        self.fc = defaultdict(dict)                      # tick -> {iid: traj_xz (N,2)}
        self.t_of_tick, self.pass_of_tick = {}, {}
        self.anchor_ticks = set()                        # (iid, tick) — объект был подтверждённым якорем
        self.surp = defaultdict(list)
        self.fc_missing = 0
        self.cur_in, self.cur_truth = {}, {}
        self.tau, self.camd = defaultdict(list), defaultdict(list)     # рефлекс приближения: tau(t), дальность до камеры(t)

    def tick(self, t, pulses, out, stab=None, pass_idx=0):
        b = self.brain
        me = b.core.instances[b.self_id]
        tg = t + pass_idx * PASS_T
        self.t_of_tick[b.tick], self.pass_of_tick[b.tick] = tg, pass_idx
        seen, self.cur_in, self.cur_truth = set(), {}, {}
        for p in pulses:
            if getattr(p, 'predicted', 0):                # прогноз вне кадра — не наблюдение
                continue
            iid = b.core.ext_refs.get((p.source_type_id, p.external_ref))
            if iid is None or iid not in b.core.instances:
                continue
            w, _ = p.to_world_coords_and_cov(ego_pos=me.coords, ego_yaw_rad=0.0)
            xz = np.array([w[0], w[2]], dtype=np.float64)
            self.obs[iid].append((tg, xz))
            tru = xz
            inf = stab.info.get(p.external_ref) if stab is not None else None
            if inf is not None:
                tru = inf.get("truth", inf["comp"]) + (xz - np.array([p.coords[0], p.coords[2]], dtype=np.float64))   # a12: истина извне (KITTI)
                if inf["anchor"]:
                    self.anchor_ticks.add((iid, b.tick))
                cap = stab.model.speed_cap(inf["cls"])
                if cap is not None:
                    self.cap[iid] = cap
                self.danger[iid] = stab.model.danger(inf["cls"])
                self.tau[iid].append((tg, float(inf.get("tau", float("inf")))))
                self.camd[iid].append((tg, float(np.linalg.norm(inf["cam"]))))
            self.truth[iid].append((tg, tru))
            self.cur_in[iid], self.cur_truth[iid] = xz, tru
            self.cls.setdefault(iid, getattr(p, "name", None))
            self.ref_of[iid] = p.external_ref
            seen.add(iid)
        for k, v in ((out or {}).get("surprises") or {}).items():
            self.surp[int(k)].append((tg, float(v)))
        fc = getattr(b, "last_forecast", None)
        if fc is None or fc.get("born_tick") != b.tick:
            self.fc_missing += 1
            return
        for iid, tr in fc["trajectories"].items():
            if iid in seen:
                self.fc[b.tick][iid] = np.asarray(tr, dtype=np.float64)[:, [0, 2]]


# ---------- оффлайн-оценка ----------
def _interp(series, t):
    """Положение по наблюдениям в момент t (линейно); None если t вне наблюдаемого отрезка или дыра > 1.5 с."""
    ts = [s[0] for s in series]
    j = int(np.searchsorted(ts, t))
    if j < len(ts) and abs(ts[j] - t) < 1e-9:
        return series[j][1]
    if j == 0 or j >= len(ts):
        return None
    (t0, p0), (t1, p1) = series[j - 1], series[j]
    if t1 - t0 > 1.5:
        return None
    return p0 + (p1 - p0) * (t - t0) / (t1 - t0)


def _cv_velocity(series, idx):
    pts = series[max(0, idx - 2): idx + 1]
    if len(pts) < 2 or pts[-1][0] - pts[0][0] < 1e-6:
        return None
    return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])


def _speed_at(series, t, half=0.5):
    a, b = _interp(series, t - half), _interp(series, t + half)
    if a is None or b is None:
        a, b = _interp(series, t - half), _interp(series, t)
        half = half / 2
    return None if a is None or b is None else float(np.linalg.norm(b - a)) / (2 * half)


def _stat(xs):
    return {"mean": float(np.mean(xs)), "median": float(np.median(xs)), "n": len(xs)} if xs else None


def _agg(rows, h):
    sub = [r for r in rows if r["h"] == h]
    return {k: _stat([r[k] for r in sub]) for k in ("hvwe", "cv", "still")}


def evaluate(rec, dt, horizons=(0.25, 1.0), near_m=2.0, block_s=5.0, group_of=None):
    """group_of(iid) -> имя группы (a12: внешняя разметка, напр. KITTI «car стоит/едет»)."""
    rows, gated = [], 0
    idx_of = {iid: {round(t, 6): i for i, (t, _) in enumerate(s)} for iid, s in rec.obs.items()}
    truth_of = getattr(rec, "truth", None) or {}
    caps = getattr(rec, "cap", {})
    anch = getattr(rec, "anchor_ticks", set())
    for tick, per in rec.fc.items():
        t0 = rec.t_of_tick[tick]
        for iid, traj in per.items():
            s = rec.obs[iid]
            i = idx_of[iid].get(round(t0, 6))
            if i is None:
                continue
            p0, v, T = s[i][1], _cv_velocity(s, i), (truth_of.get(iid) or s)
            for h in horizons:
                true = _interp(T, t0 + h)
                k = h / dt
                if true is None or k > len(traj) + 1e-9:
                    continue
                k0, k1 = int(np.floor(k)), min(len(traj), int(np.ceil(k)))
                P = lambda kk: p0 if kk == 0 else traj[kk - 1]
                hv = P(k0) + (P(k1) - P(k0)) * (k - k0)
                cap = caps.get(iid)
                if cap is not None and np.linalg.norm(hv - p0) > cap * h + 0.2:      # типичная скорость класса ограничивает прогноз
                    hv = p0 + (hv - p0) * (cap * h + 0.2) / np.linalg.norm(hv - p0)
                    gated += 1
                cv = p0 + (v if v is not None else 0.0) * h
                rows.append(dict(t=t0 % PASS_T, ps=int(round(t0 // PASS_T)), iid=iid, cls=cls_group(rec.cls.get(iid)), h=h,
                                 anchor=(iid, tick) in anch,
                                 hvwe=float(np.linalg.norm(hv - true)), cv=float(np.linalg.norm(cv - true)),
                                 still=float(np.linalg.norm(p0 - true))))
    res = {"n_rows": len(rows), "horizons_s": list(horizons), "forecasts_gated_by_class_speed": gated}
    res["by_horizon"] = {str(h): _agg(rows, h) for h in horizons}
    res["by_class"] = {g: {str(h): _agg([r for r in rows if r["cls"] == g], h) for h in horizons} for g in ("person", "car", "other")}
    mv = [r for r in rows if not r["anchor"]]
    res["by_class_moving"] = {g: {str(h): _agg([r for r in mv if r["cls"] == g], h) for h in horizons} for g in ("person", "car", "other")}
    res["by_horizon_without_anchors"] = {str(h): _agg(mv, h) for h in horizons}
    res["anchors"] = {str(h): _agg([r for r in rows if r["anchor"]], h) for h in horizons}
    if group_of is not None:
        gs = {r["iid"]: group_of(r["iid"]) for r in rows}
        res["by_group"] = {g: {str(h): _agg([r for r in rows if gs[r["iid"]] == g], h) for h in horizons} for g in sorted(set(gs.values()))}
    npass = max([r["ps"] for r in rows], default=0) + 1
    res["by_pass"] = {str(h): [{"pass": p + 1, **_agg([r for r in rows if r["ps"] == p], h)} for p in range(npass)] for h in horizons}
    res["by_pass_without_anchors"] = {str(h): [{"pass": p + 1, **_agg([r for r in mv if r["ps"] == p], h)} for p in range(npass)] for h in horizons}
    tmax = max([r["t"] for r in rows], default=0.0)
    nb = int(tmax // block_s) + 1
    res["by_time"] = {}
    for h in horizons:
        arr = []
        for b in range(nb):
            sub = [r for r in rows if r["h"] == h and b * block_s <= r["t"] < (b + 1) * block_s]
            arr.append({"t0": b * block_s, "n": len(sub),
                        **{k: (float(np.mean([r[k] for r in sub])) if sub else None) for k in ("hvwe", "cv", "still")}})
        res["by_time"][str(h)] = arr
    res["hvwe_beats_cv_frac"] = {str(h): (float(np.mean([r["hvwe"] < r["cv"] for r in rows if r["h"] == h]))
                                          if any(r["h"] == h for r in rows) else None) for h in horizons}
    res["surprise"] = surprise_report(rec, dt)
    res["early_warning"] = early_warning(rec, dt, near_m)
    res["looming"] = looming_report(rec, dt)
    return res


def surprise_report(rec, dt):
    objs = []
    for iid, s in rec.obs.items():
        if len(s) < 4:
            continue
        t_birth = s[0][0]
        first = [(t, p) for t, p in s if t - t_birth <= 1.0]
        sp = [np.linalg.norm(first[i + 1][1] - first[i][1]) / max(1e-6, first[i + 1][0] - first[i][0]) for i in range(len(first) - 1)]
        speed = float(np.median(sp)) if sp else 0.0
        sg = rec.surp.get(iid, [])
        s_first = [v for t, v in sg if t - t_birth <= 1.0]
        s_later = [v for t, v in sg if t - t_birth > 1.0]
        objs.append({"iid": iid, "cls": rec.cls.get(iid), "t_birth": round(t_birth % PASS_T, 2), "pass": int(t_birth // PASS_T) + 1,
                     "speed_mps": round(speed, 2),
                     "surprise_first_1s_max": round(max(s_first), 2) if s_first else None,
                     "surprise_later_median": round(float(np.median(s_later)), 2) if s_later else None})
    fast_new = [o for o in objs if o["t_birth"] > 0.5 and o["speed_mps"] >= 1.5]
    ok = [o for o in objs if o["surprise_first_1s_max"] is not None and o["surprise_later_median"] is not None]
    return {"objects": sorted(objs, key=lambda o: -(o["surprise_first_1s_max"] or 0))[:8], "fast_newcomers": fast_new,
            "mean_first_1s_max": float(np.mean([o["surprise_first_1s_max"] for o in ok])) if ok else None,
            "mean_later_median": float(np.mean([o["surprise_later_median"] for o in ok])) if ok else None}


def early_warning(rec, dt, near_m):
    """Порог сближения умножается на (0.8 + 0.4*опасность класса машины): опасное предупреждаем раньше."""
    cars = [i for i in rec.obs if cls_group(rec.cls.get(i)) == "car"]
    people = [i for i in rec.obs if cls_group(rec.cls.get(i)) == "person"]
    danger = getattr(rec, "danger", {})
    nm = lambda c: near_m * (0.8 + 0.4 * danger.get(c, 0.5))
    H = None
    out = {"near_m": near_m, "pairs": 0, "events": [], "methods": {}}
    flags = {"hvwe": defaultdict(list), "cv": defaultdict(list)}
    for tick, per in rec.fc.items():
        t0 = rec.t_of_tick[tick]
        for c in cars:
            for p in people:
                if c in per and p in per:
                    H = len(per[c]) * dt
                    pc, pp = rec.obs[c], rec.obs[p]
                    ic = next((k for k, (t, _) in enumerate(pc) if abs(t - t0) < 1e-9), None)
                    ip = next((k for k, (t, _) in enumerate(pp) if abs(t - t0) < 1e-9), None)
                    if ic is None or ip is None or np.linalg.norm(pc[ic][1] - pp[ip][1]) < nm(c):
                        continue
                    sp_c = _speed_at(pc, t0)
                    if sp_c is None or sp_c < MOVING_MPS:          # припаркованная машина — не опасность
                        continue
                    ks = np.arange(1, len(per[c]) + 1)
                    d_h = np.linalg.norm(per[c] - per[p], axis=1)
                    vc, vp = _cv_velocity(pc, ic), _cv_velocity(pp, ip)
                    if vc is None or vp is None:
                        continue
                    d_c = np.linalg.norm((pc[ic][1] - pp[ip][1])[None, :] + np.outer(ks * dt, vc - vp), axis=1)
                    if d_h.min() < nm(c):
                        flags["hvwe"][(c, p)].append(t0)
                    if d_c.min() < nm(c):
                        flags["cv"][(c, p)].append(t0)
    if H is None:
        out["note"] = "нет пар машина-человек с прогнозом"
        return out
    out["horizon_s"] = H
    events = []
    n_parked = 0
    for c in cars:
        for p in people:
            tc = {round(t, 6): x for t, x in rec.obs[c]}
            prev_near = False
            for t, xp in rec.obs[p]:
                xc = tc.get(round(t, 6))
                if xc is None:
                    continue
                near = np.linalg.norm(xc - xp) < nm(c)
                if near and not prev_near:
                    sp_c = _speed_at(rec.obs[c], t)
                    if sp_c is not None and sp_c >= MOVING_MPS:
                        events.append((c, p, t))
                    else:
                        n_parked += 1
                    
                prev_near = near
    out["pairs"] = len({(c, p) for c in cars for p in people})
    out["moving_speed_thr_mps"] = MOVING_MPS
    out["approaches_by_parked_or_slow_cars_ignored"] = n_parked
    for m in ("hvwe", "cv"):
        leads, tp_ev, flagged_ticks, good_ticks = [], 0, 0, 0
        for (c, p, te) in events:
            fl = [t for t in flags[m].get((c, p), []) if te - H - 1e-9 <= t < te]
            if fl:
                tp_ev += 1
                leads.append(te - min(fl))
        ev_by_pair = defaultdict(list)
        for c, p, te in events:
            ev_by_pair[(c, p)].append(te)
        for pair, fl in flags[m].items():
            for t in fl:
                flagged_ticks += 1
                if any(t < te <= t + H + 1e-9 for te in ev_by_pair.get(pair, [])):
                    good_ticks += 1
        out["methods"][m] = {"events_detected": tp_ev, "events_total": len(events),
                             "mean_lead_s": float(np.mean(leads)) if leads else None,
                             "max_lead_s": float(np.max(leads)) if leads else None,
                             "flag_ticks": flagged_ticks, "flag_precision": (good_ticks / flagged_ticks) if flagged_ticks else None}
    out["events"] = [{"car": c, "person": p, "t": round(t % PASS_T, 2), "pass": int(t // PASS_T) + 1} for c, p, t in events][:20]
    return out


def looming_report(rec, dt, horizon=1.0):
    """Врождённый рефлекс приближения: tau = размер / (d размер / dt) по росту рамки (без абсолютных чисел), тревога при tau < горизонта.
    «Событие» — дальность до камеры стала < LOOM_NEAR_M; базовая линия — постоянная скорость сближения по дальности (нужна глубина)."""
    out = {"horizon_s": horizon, "near_cam_m": LOOM_NEAR_M, "methods": {}}
    ev = {}
    for iid, s in rec.camd.items():
        te = next((t for t, d in s if d < LOOM_NEAR_M), None)
        if te is not None and len(s) > 5:
            ev[iid] = te
    alarms = {"tau": defaultdict(list), "cv_dist": defaultdict(list)}
    for iid, s in rec.tau.items():
        for t, tau in s:
            if tau < horizon:
                alarms["tau"][iid].append(t)
    for iid, s in rec.camd.items():
        for t, d in s:
            a = _interp(s, t - 0.5)
            if a is not None and (a - d) > 0.15 and d / ((a - d) / 0.5) < horizon:
                alarms["cv_dist"][iid].append(t)
    out["events"] = len(ev)
    for m, al in alarms.items():
        leads, hit, good, tot = [], 0, 0, 0
        for iid, te in ev.items():
            fl = [t for t in al.get(iid, []) if te - 2 * horizon <= t < te]
            if fl:
                hit += 1
                leads.append(te - min(fl))
        for iid, ts in al.items():
            for t in ts:
                tot += 1
                good += int(iid in ev and t < ev[iid] <= t + 2 * horizon)
        out["methods"][m] = {"events_detected": hit, "events_total": len(ev), "mean_lead_s": float(np.mean(leads)) if leads else None,
                             "alarm_objects": len(al), "alarm_ticks": tot, "alarm_precision": (good / tot) if tot else None}
    return out


def make_plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = res["horizons_s"]
    ncol = len(hs) + 1 + (1 if len(res["by_pass"][str(hs[0])]) > 1 else 0)
    fig, axs = plt.subplots(1, ncol, figsize=(5 * ncol, 4))
    axs = np.atleast_1d(axs)
    for ax, h in zip(axs, hs):
        bt = res["by_time"][str(h)]
        x = [b["t0"] + 2.5 for b in bt]
        for k, lab, st in (("hvwe", "HVWE", "-o"), ("cv", "пост. скорость", "--s"), ("still", "стоит", ":^")):
            ax.plot(x, [np.nan if b[k] is None else b[k] for b in bt], st, label=lab)
        ax.set_title(f"Ошибка прогноза +{int(h * 1000)} мс (все проходы)"); ax.set_xlabel("время, с (блоки по 5 с)"); ax.set_ylabel("м"); ax.legend()
    i = len(hs)
    if len(res["by_pass"][str(hs[0])]) > 1:
        ax = axs[i]; i += 1
        for h, ls in zip(hs, ("-", "--")):
            bp = res["by_pass_without_anchors"][str(h)]
            for k, lab, c in (("hvwe", "HVWE", "C0"), ("cv", "п.с.", "C1"), ("still", "стоит", "C2")):
                ax.plot([b["pass"] for b in bp], [np.nan if not b[k] else b[k]["mean"] for b in bp], ls, color=c, marker="o",
                        label=f"{lab} +{int(h * 1000)}мс")
        ax.set_title("Кривая обучения: ошибка по проходам"); ax.set_xlabel("проход"); ax.set_ylabel("м"); ax.legend(fontsize=7)
    ax = axs[i]
    objs = res["surprise"]["objects"]
    if objs:
        ax.bar([f'{o["cls"]}#{o["iid"]}\nt={o["t_birth"]}' for o in objs], [o["surprise_first_1s_max"] or 0 for o in objs])
        ax.set_title("Сюрприз (σ) новых объектов, 1-я секунда"); ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def _f2(x):
    return "—" if x is None else f"{x:.2f}"


def _ratio(st, early_s=3.0):
    """Скорости в единицах карты (масштаб калибровочный): важны пропорции — ранние люди / камера."""
    sp = st.get("track_speeds", [])
    t0 = min([x["t_born"] for x in sp], default=0.0)
    early = [x["speed"] for x in sp if x["label"] == "person" and x["t_born"] - t0 <= early_s]
    return f"{np.median(early) / st['cam_speed']:.2f}" if early and st.get("cam_speed", 0) > 0.05 else "—"


def print_passes_ego(pe, early_s=3.0):
    """По проходам: доля своего движения по фону, среднее число согласных точек фона, скорость камеры; мировые скорости
    ранних людей (появились в первые early_s с) и машин (медиана измеренной скорости трека)."""
    for st in pe or []:
        sp = st.get("track_speeds", [])
        t0 = min([x["t_born"] for x in sp], default=0.0)
        early = [x["speed"] for x in sp if x["label"] == "person" and x["t_born"] - t0 <= early_s]
        cars = sorted([(x["t_born"] - t0, x["speed"]) for x in sp if x["label"] == "car"])[:6]
        print(f"Проход {st['pass_idx']}: своё движение по фону {100 * st.get('share_ego_from_bg', 0):.0f}% кадров "
              f"(в среднем {st.get('mean_bg_inliers', 0):.0f} точек фона), по трекам {100 * st['share_ego_from_tracks']:.0f}%, "
              f"скорость камеры {st.get('cam_speed', 0):.2f} м/с; ранние люди: {[round(v, 2) for v in early]} м/с; "
              f"машины (t появления, м/с): {[(round(a, 1), b) for a, b in cars]}"
              + (f"; карта {st['map_size']} точек (стоят {100 * st['map_static_share']:.0f}%), поза по карте подтверждена "
                 f"{100 * st['map_confirmed_share']:.0f}% кадров, согласных {st['map_mean_inliers']:.0f}/кадр, опоры-объекты "
                 f"{st['mean_anchors_per_frame']:.1f}/кадр (в позе {st['map_obj_inliers_per_frame']:.1f}), ошибка моно-глубины {100 * st['noise_depth_share']:.0f}%; "
                 f"триангулировано {100 * st.get('map_tri_share', 0):.0f}% стоящих, медианная дальность {st.get('map_median_depth', 0):.1f} (ед. карты), "
                 f"калибровка глубины {st.get('depth_calib')} ({st.get('depth_calib_fits', 0)} обн.); люди/камера {_ratio(st):s}; "
                 f"высота камеры над землёй {_f2(st.get('cam_height0'))} -> {_f2(st.get('cam_height_now'))}"
                 + (f" (не измерена: {st['cam_height_why']})" if st.get("cam_height0") is None and st.get("cam_height_why") else "")
                 + f"; выигрыш калибровки на новых кадрах {'—' if st.get('depth_calib_gain') is None else format(st['depth_calib_gain'], '.3f')}"
                 + "".join(f"; поза [{k}]: скорость камеры {v['cam_speed']:.2f} м/с, невязка направлений {v['residual']:.4f}, "
                           f"вес {100 * v['weight']:.0f}% ({v['frames']} кадров)" for k, v in (st.get("pose_sources") or {}).items())
                 if "map_size" in st else ""))


def print_summary(res):
    f = lambda d, k: "—" if not d or d.get(k) is None else f"{d[k]:.2f}"
    print("\n=== ПРОВЕРКА ПРОГНОЗА ПОЛУШАРИЯ v7.7.0a12b (ошибка в метрах, плоскость земли) ===")
    for h in res["horizons_s"]:
        bh = res["by_horizon"][str(h)]
        print(f"+{int(h * 1000)} мс: HVWE ср {f(bh['hvwe'], 'mean')} / мед {f(bh['hvwe'], 'median')} | "
              f"пост.скорость ср {f(bh['cv'], 'mean')} / мед {f(bh['cv'], 'median')} | стоит ср {f(bh['still'], 'mean')} "
              f"(n={bh['hvwe']['n'] if bh['hvwe'] else 0}); HVWE лучше п.с. в {100 * (res['hvwe_beats_cv_frac'][str(h)] or 0):.0f}% случаев")
        for g in ("person", "car", "other"):
            c = res["by_class_moving"][g][str(h)]
            if c["hvwe"]:
                print(f"    {g:7s} без якорей n={c['hvwe']['n']:4d}  HVWE {f(c['hvwe'], 'mean')}  п.с. {f(c['cv'], 'mean')}  стоит {f(c['still'], 'mean')}")
        a = res["anchors"][str(h)]
        if a["hvwe"]:
            print(f"    якоря (статика) n={a['hvwe']['n']}  HVWE {f(a['hvwe'], 'mean')}  п.с. {f(a['cv'], 'mean')}  стоит {f(a['still'], 'mean')}")
            if a["still"] and a["still"].get("mean") is not None:      # a12: якорь не движется -> «стоит» = разность двух шумных замеров
                print(f"    шумовой пол замера (по якорям, «стоит»/√2): ≈ {a['still']['mean'] / 2 ** 0.5:.2f} м — ошибки около этого "
                      f"не различимы: «истина» здесь — такой же шумный замер")
        bt = [b for b in res["by_time"][str(h)] if b["hvwe"] is not None]
        if len(bt) >= 2:
            print("    динамика HVWE по блокам 5 с: " + " → ".join(f"{b['hvwe']:.2f}" for b in bt) +
                  "   (п.с.: " + " → ".join(f"{b['cv']:.2f}" for b in bt) + ")")
        bp = res["by_pass_without_anchors"][str(h)]
        if len(bp) > 1:
            print("    ПРОХОДЫ (без якорей), HVWE: " + " → ".join(f"{b['hvwe']['mean']:.2f}" if b["hvwe"] else "—" for b in bp) +
                  "  | п.с.: " + " → ".join(f"{b['cv']['mean']:.2f}" if b["cv"] else "—" for b in bp) +
                  "  | стоит: " + " → ".join(f"{b['still']['mean']:.2f}" if b["still"] else "—" for b in bp))
    lg = res.get("legacy")
    if lg:
        print("Справка, как раньше (сырой вход, без компенсации/якорей): " + "; ".join(
            f"+{int(float(h) * 1000)} мс HVWE {f(v['hvwe'], 'mean')} / п.с. {f(v['cv'], 'mean')} / стоит {f(v['still'], 'mean')}"
            for h, v in lg["by_horizon"].items()))
    st = res.get("stabilizer")
    if st:
        print(f"Собственное движение: по трекам в {100 * st['share_ego_from_tracks']:.0f}% кадров, запасной вариант {100 * st['share_fallback']:.0f}%; "
              f"кадров с ≥2 якорями {100 * st['share_frames_with_2plus_anchors']:.0f}% (в среднем {st['mean_anchors_per_frame']:.1f} якоря/кадр); "
              f"треки в конце: {st['tracks_by_final_state']}")
        print(f"Граф нитей: размер жёсткого ядра в конце {st['world_core_size']}; склеено осколков треков {st['merged_fragments']}; "
              f"возвратов объектов из-за кадра {st['reentries']}; ушло в память места {st['ghost_dropped']}; жёстких сбросов сцены {st['hard_resets']}")
    print_passes_ego(res.get("passes_ego"))
    cl = res.get("classes")
    if cl:
        print("Подвижность классов (P статичен; источник; свидетельство опыта): " + "; ".join(
            f"{c['label']} {c['p_static']:.2f} [{c['source']}, {c['data_llr']:+.1f}, {c['kind']}]" for c in cl[:8]))
    bpx = res.get("blueprints")
    if bpx:
        print("Чертежи (из опыта/LLM): " + "; ".join(f"bp{b['bp']}({b['label']}) статичен {b['static_prob']:.2f}, скорость {b['typical_speed']:.2f} м/с ({b.get('speed_src', '?')})" for b in bpx[:6]))
    if res.get("cortex"):
        print(f"Кора: {res['cortex']}")
    for e in res.get("watchdog", [])[:6]:
        print(f"Сторож t={e['t']} с: ошибка {e['err_hvwe']} vs база {e['err_baseline']}; откат={e['rolled_back']}; "
              f"объяснение: {e.get('explained_by') or 'нет → SURPRISE_REPORT'}; гипотезы {e['hypotheses']}")
    if not res.get("watchdog"):
        print("Сторож ошибки: срабатываний не было")
    s = res["surprise"]
    print(f"Сюрприз: у новых объектов в 1-ю секунду макс {s['mean_first_1s_max']}σ против медианы потом {s['mean_later_median']}σ")
    for o in s["fast_newcomers"][:3]:
        print(f"    быстрый новичок {o['cls']}#{o['iid']} появился t={o['t_birth']} с, {o['speed_mps']} м/с, сюрприз {o['surprise_first_1s_max']}σ")
    lo = res.get("looming")
    if lo and lo["methods"]:
        print(f"Рефлекс приближения tau<{lo['horizon_s']:.1f} с (рост рамки, без абсолютных чисел); «событие» — ближе {lo['near_cam_m']} м к камере, их {lo['events']}:")
        for m, name in (("tau", "tau (рост рамки)"), ("cv_dist", "по дальности, пост.скор.")):
            x = lo["methods"][m]
            ml = "—" if x["mean_lead_s"] is None else f"{x['mean_lead_s']:.2f} с"
            pr = "—" if x["alarm_precision"] is None else f"{100 * x['alarm_precision']:.0f}%"
            print(f"    {name}: поймано {x['events_detected']}/{x['events_total']}, ср. упреждение {ml}, объектов с тревогой {x['alarm_objects']}, точность тревог {pr}")
    e = res["early_warning"]
    if "methods" in e and e["methods"]:
        print(f"(сближения припаркованных/медленных машин не считаются: пропущено {e.get('approaches_by_parked_or_slow_cars_ignored', 0)}, порог скорости {e.get('moving_speed_thr_mps')} м/с)")
        print(f"Раннее предупреждение «машина ближе {e['near_m']} м к человеку» (порог ×опасность класса, горизонт {e['horizon_s']:.1f} с), реальных сближений: {len(e['events'])}")
        for m, name in (("hvwe", "HVWE"), ("cv", "пост.скорость")):
            x = e["methods"][m]
            ml = "—" if x["mean_lead_s"] is None else f"{x['mean_lead_s']:.2f} с"
            pr = "—" if x["flag_precision"] is None else f"{100 * x['flag_precision']:.0f}%"
            print(f"    {name}: поймано {x['events_detected']}/{x['events_total']}, ср. упреждение {ml}, точность тревог {pr}")
    else:
        print("Раннее предупреждение: " + e.get("note", "нет данных"))


# ---------- прогон ----------
def run_eval(pulse_stream, brain, dt, horizon_steps, near_m=2.0, rec=None, stab=None, learner=None, watchdog=None,
             cortex=None, legacy=None, pass_idx=0):
    """pulse_stream даёт (t, pulses) или (t, pulses, raw_pulses); legacy = (brain2, recorder2) — прогон на сыром входе."""
    from hvwe.ego_motion import sync_to_brain
    rec = rec or ForesightRecorder(brain, dt, horizon_steps)
    for item in pulse_stream:
        t, pulses = item[0], item[1]
        if stab is not None:
            sync_to_brain(brain, stab)        # a10: неподвижные по карте — до прогноза (прогноз = положение на карте, без запаздывания)
        out = brain.step(pulses, dt=dt)
        rec.tick(t, pulses, out, stab=stab, pass_idx=pass_idx)
        if stab is not None:
            sync_to_brain(brain, stab)
            if learner is not None:
                learner.update()
            old = rec.fc.get(brain.tick - horizon_steps)                 # созревший прогноз: кто точнее, «стоит» или модель
            if old:
                for iid, traj in old.items():
                    tr = rec.truth.get(iid)
                    if iid in rec.cur_truth and tr and iid in rec.ref_of:
                        born = next((x for x in reversed(rec.obs[iid]) if abs(x[0] - (rec.t_of_tick[brain.tick] - horizon_steps * dt)) < 1e-6), None)
                        if born is not None:
                            stab.observe_forecast_error(rec.ref_of[iid], float(np.linalg.norm(traj[-1] - rec.cur_truth[iid])),
                                                        float(np.linalg.norm(born[1] - rec.cur_truth[iid])), weight=0.05)
            if brain.tick % 50 == 0:
                stab.model.review(brain.ctrl.foresight)
        if watchdog is not None:
            watchdog.stab = stab
            watchdog.update(t, rec.cur_in, rec.cur_truth)
        if cortex is not None and brain.tick % 10 == 0:
            cortex.handle_identify_requests(max_per_call=2)
            if stab is not None:
                stab.model.sync_from_cortex(cortex, trust=brain.ctrl.foresight.oracle_trust)
        if legacy is not None and len(item) > 2:
            b2, r2 = legacy
            o2 = b2.step(item[2], dt=dt)
            r2.tick(t, item[2], o2, stab=None, pass_idx=pass_idx)
    return rec


def build_inputs(args):
    """a11: входной слой по конфигу стенда (--rig) или по одному источнику (--video: файл / номер камеры / URL).
    -> (FrameSet, источник глубины, ImuState | None, итератор IMU | None)."""
    from hvwe_adapters.sensors import OpenCVSource, FrameSet, StereoDepth, ImuState, load_rig, camera, relative_pose, read_imu_csv
    from hvwe_adapters.vision_yolo_clip import DepthProvider
    if not args.rig:
        return FrameSet([OpenCVSource(args.video, None, args.sample_fps, args.max_sec)]), DepthProvider(load_mono=True), None, None
    rig = load_rig(args.rig)
    names = rig.get("stereo") or [rig["cameras"][0]["name"]]
    cams = [camera(rig, n) for n in names]
    frames = FrameSet([OpenCVSource(c["source"], c["info"], args.sample_fps, args.max_sec, c["name"]) for c in cams])
    if len(cams) >= 2:
        depth = StereoDepth(cams[0]["info"], cams[1]["info"], relative_pose(cams[0]["T"], cams[1]["T"]))
        print(f"    глубина: стерео {names[0]}+{names[1]}, база {depth.baseline_m:.3f} м (из внешних параметров), фокус {depth.focal_px:.0f} пикс")
    else:
        depth = DepthProvider(focal_px=cams[0]["info"].fx, load_mono=True)
    imu = imu_it = None
    if rig.get("imu"):
        imu = ImuState(relative_pose(rig["imu"]["T"], cams[0]["T"]))
        imu_it = iter(read_imu_csv(rig["imu"]["source"]))
        print("    IMU:", rig["imu"]["source"], "(гравитация -> нормаль земли, гироскоп -> поворот)")
    return frames, depth, imu, imu_it


def video_stream(args, vision, cache=None, frames=None, imu=None, imu_it=None, stab=None):
    pend = None
    for ims in frames:
        t = ims[0].header.stamp
        if imu is not None:                       # IMU до времени кадра
            while True:
                m = pend if pend is not None else next(imu_it, None)
                if m is None or m.header.stamp > t:
                    pend = m
                    break
                pend = None
                imu.feed(m)
            if stab is not None:
                stab.map.up = imu.up_core()
        pulses = vision.poll(ims, timestamp=t)
        raw = vision.last_raw_pulses
        if cache is not None:
            cache.append((t, raw, getattr(vision, "last_bg", None)))
        yield t, pulses, raw


def replay_stream(cache, stab, ref_offset):
    """Повтор уже распознанного видео (без YOLO/CLIP): сырые пульсы -> свежий стабилизатор -> полушарие."""
    import dataclasses
    for item in cache:
        t, raw, bg = item if len(item) == 3 else (item[0], item[1], None)
        raw2 = [dataclasses.replace(p, external_ref=p.external_ref + ref_offset, coords=p.coords.copy(),
                                    velocity=None if p.velocity is None else p.velocity.copy()) for p in raw]
        yield t, stab.process([dataclasses.replace(p, coords=p.coords.copy()) for p in raw2], t, bg=bg), raw2


def collect_report(res, rec, stab, learner, model, wd, cortex, legacy_res, brain):
    res["stabilizer"] = stab.summary() if stab else None
    res["classes"] = model.report() if model else []
    bps = []
    if learner is not None:
        for bid, lb in learner.label_of_bp.items():
            bp = brain.core.blueprints.get(bid)
            if bp is not None:
                bps.append({"bp": bid, "label": lb, "static_prob": bp.static_prob, "typical_speed": bp.typical_speed, "danger": bp.danger,
                            "speed_src": "опыт" if bid in getattr(learner, "speed_learned", ()) else "априори"})
        res["blueprint_experience_events"] = learner.events
    res["blueprints"] = bps
    res["watchdog"] = wd.events if wd else []
    res["cortex"] = ({"identified": [r.get("label") for r in cortex.identify_log]} if cortex else None)
    if legacy_res is not None:
        res["legacy"] = {"by_horizon": legacy_res["by_horizon"], "by_pass": legacy_res["by_pass"]}
    return res


def main():
    ap = argparse.ArgumentParser(description="Оценка прогноза HVWE на видео (v2)")
    ap.add_argument("--video", default=None, help="файл, номер камеры OpenCV (0) или URL потока (rtsp://...)")
    ap.add_argument("--rig", default=None, help="a11: JSON-конфиг стенда (камеры с K/D/T_rig_cam, стерео-пара, IMU) — вместо --video")
    ap.add_argument("--sample_fps", type=float, default=10.0)
    ap.add_argument("--max_sec", type=float, default=45.0)
    ap.add_argument("--horizon_sec", type=float, default=1.0)
    ap.add_argument("--yolo_model", default="yolov8m.pt")
    ap.add_argument("--world_classes", default="", help="YOLO-World: классы через запятую (tree trunk,pole,...); модель yolov8s-worldv2.pt. Не проверено на боксе.")
    ap.add_argument("--clip_every", type=int, default=3)
    ap.add_argument("--near_m", type=float, default=2.0)
    ap.add_argument("--vo", choices=["off", "opencv"], default="off", help="a11: второй источник позы — визуальная одометрия OpenCV (существенная матрица)")
    ap.add_argument("--cam_height", type=float, default=None, help="a10: высота камеры над землёй, м (если известна); иначе оценивается по земле в первых кадрах")
    ap.add_argument("--db", default=None, help="файл SQLite полушария; если задан — память и выученная подвижность переживают запуски")
    ap.add_argument("--passes", type=int, default=1, help="сколько раз подряд проиграть видео (кривая обучения)")
    ap.add_argument("--cortex", default="heuristic", choices=["off", "heuristic", "qwen"], help="карточки L1 (static_prob, скорость, опасность)")
    ap.add_argument("--qwen_model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--no_legacy", action="store_true")
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()
    if not args.video and not args.rig:
        ap.error("нужен --video (файл / номер камеры / URL) или --rig (конфиг стенда)")
    args.video = args.video or args.rig

    from ultralytics import YOLO
    from hvwe import RightHemisphere
    from hvwe.staticness import StaticnessModel
    from hvwe.ego_motion import SceneStabilizer, BlueprintExperience
    from hvwe.scene_graph import ThreadGraph
    from hvwe.watchdog import ErrorWatchdog
    from hvwe_adapters.vision_yolo_clip import CLIPVisionAdapter, DepthProvider, Simple3DTracker, VisionSensoryAdapter
    dt = 1.0 / args.sample_fps
    N = max(1, int(round(args.horizon_sec / dt)))
    persistent = args.db is not None
    db = args.db or "hvwe_eval_tmp.db"
    sdb = db + ".static"
    if not persistent:
        for pth in (db, sdb, db + ".legacy"):
            if os.path.exists(pth):
                os.remove(pth)
    print(f"[1/3] Зрение; полушарие: dt={dt:.2f} с, горизонт {N} шагов; память: {db} ({'сохраняется' if persistent else 'временная'}); проходов: {args.passes}")
    brain = RightHemisphere(memory_path=db, vector_dim=512, dt=dt, horizon_steps=N)
    model = StaticnessModel(sdb)
    print(f"    выученных классов подвижности загружено: {len(model.cls)}; шаблонов прогноза в памяти: {len(brain.ctrl.foresight.patterns)}")
    legacy = None
    if not args.no_legacy:
        if os.path.exists(db + ".legacy"):
            os.remove(db + ".legacy")
        b2 = RightHemisphere(memory_path=db + ".legacy", vector_dim=512, dt=dt, horizon_steps=N)
        legacy = (b2, ForesightRecorder(b2, dt, N))
    if args.world_classes:
        from ultralytics import YOLOWorld
        det = YOLOWorld(args.yolo_model if "world" in args.yolo_model else "yolov8s-worldv2.pt")
        det.set_classes([c.strip() for c in args.world_classes.split(",") if c.strip()])
    else:
        det = YOLO(args.yolo_model)
    clip_ad = CLIPVisionAdapter()
    graph = ThreadGraph(sdb)          # нити: консолидация по парам классов лежит в той же БД подвижности (таблица thread_links)
    frames, depth_src, imu, imu_it = build_inputs(args)
    from hvwe_adapters.sensors import OpenCVVO, ImuGyroPose
    ps_now = [0]

    def mk_stab():
        st_ = SceneStabilizer(model, graph=graph, size_blend=0.35)
        st_.map.H0, st_.map.H_fixed = args.cam_height, args.cam_height is not None   # известная высота камеры (м) -> мир в метрах; иначе по земле
        if args.vo == "opencv":
            st_.pose_sources.append(OpenCVVO())
        if imu is not None and ps_now[0] == 0:            # гироскоп — только в живом проходе (повторы без IMU)
            st_.pose_sources.append(ImuGyroPose(imu))
        if imu is not None:
            st_.map.up = imu.up_core()
        return st_
    stab = mk_stab()
    vision = VisionSensoryAdapter(det, clip_ad, depth_src, Simple3DTracker(threshold_m=2.5, max_missing_ticks=30),
                                  compensate_camera=True, clip_refresh_every=args.clip_every, stabilizer=stab)
    cortex = None
    if args.cortex != "off":
        from hvwe_adapters import HVWETextBridge
        from hvwe_adapters.cortex_knowledge import CortexAgentLoop, QwenColabBackend, HeuristicCortexBackend
        bridge = HVWETextBridge(brain.core, essence_dim=512, text_encoder=clip_ad.encode_text)
        backend = HeuristicCortexBackend() if args.cortex == "heuristic" else QwenColabBackend(model_id=args.qwen_model, load_in_4bit=True)
        cortex = CortexAgentLoop(brain, bridge, llm_backend=backend)
    wd = ErrorWatchdog(brain, N, dt, stabilizer=stab)
    rec, cache = ForesightRecorder(brain, dt, N), []
    learner, pass_stats = None, []
    for ps in range(args.passes):
        ps_now[0] = ps
        if ps > 0:
            stab = mk_stab()
        if learner is None:
            learner = BlueprintExperience(brain, stab)
        learner.stab = stab
        wd.new_pass()
        print(f"[2/3] Проход {ps + 1}/{args.passes}: {args.video} (до {args.max_sec:.0f} с)...")
        stream = video_stream(args, vision, cache, frames, imu, imu_it, stab) if ps == 0 else replay_stream(cache, stab, ps * 100000)
        run_eval(stream, brain, dt, N, args.near_m, rec=rec, stab=stab, learner=learner, watchdog=wd, cortex=cortex,
                 legacy=legacy, pass_idx=ps)
        stab.finish()
        model.save()
        pass_stats.append(dict(stab.summary(), pass_idx=ps + 1))
    brain.close()
    hs = tuple(h for h in (0.25, 1.0) if h <= N * dt + 1e-9)
    res = evaluate(rec, dt, horizons=hs, near_m=args.near_m)
    lres = evaluate(legacy[1], dt, horizons=hs, near_m=args.near_m) if legacy else None
    if legacy:
        legacy[0].close()
    res["meta"] = {"video": args.video, "dt": dt, "horizon_steps": N, "ticks": len(rec.t_of_tick), "passes": args.passes,
                   "forecast_missing_ticks": rec.fc_missing, "objects": len(rec.obs), "db": db, "persistent": persistent}
    collect_report(res, rec, stab, learner, model, wd, cortex, lres, brain)
    res["passes_ego"] = pass_stats
    os.makedirs(args.out_dir, exist_ok=True)
    jp, pp = os.path.join(args.out_dir, "eval_foresight.json"), os.path.join(args.out_dir, "eval_foresight.png")
    json.dump(res, open(jp, "w"), ensure_ascii=False, indent=1, default=float)
    try:
        make_plot(res, pp)
    except Exception as ex:
        print("график не построен:", ex)
    print("[3/3] Готово:", jp, pp)
    print_summary(res)


if __name__ == "__main__":
    main()
