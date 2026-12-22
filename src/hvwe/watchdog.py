"""
Сторож ошибки (метакогнитивная отсечка). Следит за трендом ошибки прогноза полушария против СВОЕЙ базовой линии
(«стоит»/«постоянная скорость» на том же входе), в целом и по объектам. Если ошибка устойчиво выше базовой или растёт:
  1) обучение замораживается, выученное с последней хорошей контрольной точки откатывается (foresight.restore_learning);
  2) перебор объяснений: каждая гипотеза проверяется на недавнем окне — «уменьшит ли ошибку, если применить»:
       ego_misestimated — общий дрейф всех треков (ошибка собственного движения) вычесть;
       sensor_noise     — сильнее сгладить вход;
       new_agent        — основная доля избыточной ошибки у одного объекта: учить только его/не учить его (локализация);
       law_changed      — у объекта простая CV-схема точнее модели: принять изменение закона (форк чертежа);
  3) если ни одна не объясняет (выигрыш < min_gain) — SURPRISE_REPORT вверх по мозолистому телу (callosum / callosum_v2).
События пишутся в self.events (идут в json и в сводку).
"""
from collections import deque
from typing import Dict, Optional

import numpy as np


class ErrorWatchdog:
    def __init__(self, brain, horizon_steps: int, dt: float, stabilizer=None, window_s: float = 4.0, sustain: int = 12,
                 ratio: float = 1.25, margin: float = 0.06, min_gain: float = 0.25, cooldown_s: float = 4.0,
                 freeze_s: float = 2.0, ckpt_every: int = 10):
        self.brain, self.N, self.dt, self.stab = brain, int(horizon_steps), float(dt), stabilizer
        self.win, self.sustain, self.ratio, self.margin = window_s, sustain, ratio, margin
        self.min_gain, self.cooldown, self.freeze_s, self.ckpt_every = min_gain, cooldown_s, freeze_s, ckpt_every
        self.fc: Dict[int, dict] = {}
        self.hist: Dict[int, deque] = {}               # iid -> (t, вход xz, истина xz)
        self.samples: deque = deque()                  # (t, iid, e_h, e_still, e_cv)
        self.snaps: deque = deque(maxlen=3)            # (tick, snapshot)
        self.events: list = []
        self.bad_streak, self.good_streak = 0, 0
        self.last_event_t, self.unfreeze_t, self.tick_n = -1e9, -1.0, 0
        self.frozen_until: Dict[int, float] = {}
        self.first_seen: Dict[int, float] = {}         # iid -> когда впервые увидели (новичок = нет истории закона)
        self.t0 = None

    def new_pass(self):
        """Новый проход/ролик: время и номера объектов начинаются заново — прошлые окна, снимки обучения и «новички» не переносятся
        (иначе откат вернул бы выученное в другой сцене). События (self.events) копятся."""
        self.fc.clear(); self.hist.clear(); self.samples.clear(); self.snaps.clear(); self.first_seen.clear(); self.frozen_until.clear()
        self.bad_streak = self.good_streak = 0
        self.last_event_t, self.unfreeze_t, self.tick_n, self.t0 = -1e9, -1.0, 0, None
        self.brain.ctrl.foresight.learning_frozen = False
        self.brain.ctrl.foresight.frozen_iids.clear()

    # ---------- вход
    def update(self, t: float, inp: Dict[int, np.ndarray], truth: Dict[int, np.ndarray]) -> Optional[dict]:
        b, fs = self.brain, self.brain.ctrl.foresight
        self.tick_n += 1
        self.t0 = t if self.t0 is None else self.t0
        for iid in inp:
            self.first_seen.setdefault(iid, t)
            self.hist.setdefault(iid, deque(maxlen=int(self.win / self.dt) + self.N + 5)).append((t, inp[iid], truth.get(iid, inp[iid])))
        f = getattr(b, "last_forecast", None)
        if f is not None and f.get("born_tick") == b.tick:
            self.fc[b.tick] = {i: np.asarray(tr)[:, [0, 2]] for i, tr in f["trajectories"].items() if i in inp}
        old = self.fc.pop(b.tick - self.N, None)
        for k in [k for k in self.fc if k < b.tick - self.N - 2]:
            self.fc.pop(k)
        if t >= self.unfreeze_t and fs.learning_frozen:
            fs.learning_frozen = False
        for i in [i for i, u in self.frozen_until.items() if t >= u]:
            self.frozen_until.pop(i); fs.frozen_iids.pop(i, None)
        if old:
            for iid, traj in old.items():
                h = self.hist.get(iid)
                if h is None or iid not in truth or len(h) <= self.N:
                    continue
                p0 = h[-1 - self.N][1]
                pts = [x[1] for x in list(h)[-self.N - 3: -self.N]]
                v = (pts[-1] - pts[0]) / (max(1, len(pts) - 1) * self.dt) if len(pts) >= 2 else np.zeros(2)
                e_h, e_s = float(np.linalg.norm(traj[-1] - truth[iid])), float(np.linalg.norm(p0 - truth[iid]))
                e_cv = float(np.linalg.norm(p0 + v * self.N * self.dt - truth[iid]))
                self.samples.append((t, iid, e_h, e_s, e_cv))
        while self.samples and self.samples[0][0] < t - self.win:
            self.samples.popleft()
        return self._judge(t)

    # ---------- суждение
    def _stats(self, sub):
        if not sub:
            return None
        a = np.array([[s[2], min(s[3], s[4])] for s in sub])
        return float(a[:, 0].mean()), float(a[:, 1].mean())

    def _judge(self, t):
        st = self._stats(list(self.samples))
        if st is None or len(self.samples) < 10:
            return None
        eh, eb = st
        half = len(self.samples) // 2
        s1, s2 = self._stats(list(self.samples)[:half]), self._stats(list(self.samples)[half:])
        rising = s1 and s2 and s2[0] > 1.5 * s1[0] and s2[0] > s2[1] + self.margin
        excess = eh > self.ratio * eb + self.margin
        by = {}
        for s in self.samples:
            by.setdefault(s[1], []).append(s)
        obj_bad = [i for i, sub in by.items() if len(sub) >= 8 and (lambda x: x[0] > self.ratio * x[1] + 2 * self.margin)(self._stats(sub))]
        bad = excess or rising or bool(obj_bad)
        healthy = (not bad) and not self.brain.ctrl.foresight.learning_frozen
        self.bad_streak = self.bad_streak + 1 if bad else 0
        self.good_streak = self.good_streak + 1 if healthy else 0
        if healthy and self.good_streak >= 5 and self.tick_n % self.ckpt_every == 0:
            self.snaps.append((self.tick_n, self.brain.ctrl.foresight.snapshot_learning()))
        if self.bad_streak >= self.sustain and t - self.last_event_t >= self.cooldown:
            return self._act(t, eh, eb, by, obj_bad)
        return None

    # ---------- действие
    def _act(self, t, eh, eb, by, obj_bad):
        fs = self.brain.ctrl.foresight
        ev = {"t": round(t, 2), "err_hvwe": round(eh, 3), "err_baseline": round(eb, 3), "objects_flagged": [int(i) for i in obj_bad]}
        snap = next((s for k, s in reversed(self.snaps) if k <= self.tick_n - self.sustain), None)
        ev["rolled_back"] = snap is not None
        if snap is not None:
            fs.restore_learning(snap)
        fs.learning_frozen, self.unfreeze_t = True, t + self.freeze_s
        hyp = self._explain(by)
        ev["hypotheses"] = {k: round(v[0], 2) for k, v in hyp.items()}
        name, (gain, apply) = max(hyp.items(), key=lambda kv: kv[1][0])
        if gain >= self.min_gain:
            ev["explained_by"] = name
            ev["action"] = apply()
        else:
            ev["explained_by"] = None
            ev["surprise_report"] = self._report(t, eh, eb, hyp)
        self.events.append(ev)
        self.last_event_t, self.bad_streak = t, 0
        return ev

    def _explain(self, by) -> dict:
        """Окно недавних данных -> выигрыш каждой гипотезы (доля убранной избыточной ошибки) и действие-применение."""
        H = self.N * self.dt
        ids = [i for i in by if i in self.hist and len(self.hist[i]) > self.N + 3]
        def cv_err(series_in, series_tr, drift=None):
            es = []
            for k in range(3, len(series_in) - self.N):
                p, vv = series_in[k], (series_in[k] - series_in[k - 3]) / (3 * self.dt)
                tr = series_tr[k + self.N]
                if drift is not None:
                    tr = tr - drift * H
                es.append(min(np.linalg.norm(p - tr), np.linalg.norm(p + vv * H - tr)))
            return float(np.mean(es)) if es else 0.0
        data = {i: (np.array([x[1] for x in self.hist[i]]), np.array([x[2] for x in self.hist[i]])) for i in ids}
        base = {i: cv_err(*data[i]) for i in ids}
        e0 = float(np.mean(list(base.values()))) if base else 0.0
        out = {}
        # 1) собственное движение оценено неверно: общее для всех треков смещение на каждом шаге (дрожь шагов, дрейф)
        if ids:
            keyed = {i: {round(x[0], 6): k for k, x in enumerate(self.hist[i])} for i in ids}
            times = sorted({t for d in keyed.values() for t in d})
            cum, c, mean_step = {times[0]: np.zeros(2)}, np.zeros(2), []
            for ta, tb in zip(times[:-1], times[1:]):
                ds = [data[i][1][keyed[i][tb]] - data[i][1][keyed[i][ta]] for i in ids if ta in keyed[i] and tb in keyed[i]]
                step = np.median(np.array(ds), axis=0) if len(ds) >= 3 else np.zeros(2)
                c = c + step
                cum[tb] = c.copy()
                mean_step.append(step / max(1e-6, tb - ta))
            def corr(i, which):
                return data[i][which] - np.array([cum[t] for t in sorted(keyed[i])])
            ex = [cv_err(corr(i, 0), corr(i, 1)) for i in ids]
            g = 1 - float(np.mean(ex)) / max(e0, 1e-6) if len(ids) >= 3 else 0.0
            def ap_ego(d=np.mean(mean_step, axis=0) if mean_step else np.zeros(2)):
                if self.stab is not None:
                    self.stab.ego_bias = self.stab.ego_bias + d
                    self.stab.ego.thr0 *= 0.8
                return {"ego_bias_mps": [round(float(x), 3) for x in d], "ego_inlier_threshold_x0.8": True}
            out["ego_misestimated"] = (g, ap_ego)
            # 2) шум датчика: дополнительное сглаживание входа
            def ema(a, al=0.35):
                o = a.copy()
                for k in range(1, len(a)):
                    o[k] = al * a[k] + (1 - al) * o[k - 1]
                return o
            es = float(np.mean([cv_err(ema(data[i][0]), data[i][1]) for i in ids]))
            def ap_noise():
                if self.stab is not None:
                    self.stab.w_vel *= 0.8
                return {"smoothing": "w_vel x0.8"}
            out["sensor_noise"] = (1 - es / max(e0, 1e-6), ap_noise)
        # 3) новый агент: локализовать обучение на одном объекте
        ex_by = {i: max(0.0, np.mean([s[2] - min(s[3], s[4]) for s in sub])) * len(sub) for i, sub in by.items()}
        tot = sum(ex_by.values())
        top = max(ex_by, key=ex_by.get) if ex_by else None
        if top is not None and tot > 0:
            def ap_agent(i=top):
                self.frozen_until[i] = self.unfreeze_t + self.freeze_s
                self.brain.ctrl.foresight.frozen_iids[i] = self.frozen_until[i]
                return {"localized_iid": int(i)}
            n_o = max(2, len(by))
            share = max(0.0, (ex_by[top] / tot - 1.0 / n_o) / (1.0 - 1.0 / n_o)) if len(by) >= 2 else 0.0   # доля сверх равномерной
            # новички: объекты, появившиеся в окне ошибки (после старта), не имеют истории закона -> избыток ошибки у них = «новый агент»
            tw = max(self.hist[i][-1][0] for i in by if i in self.hist) if any(i in self.hist for i in by) else 0.0
            young = {i for i in by if self.first_seen.get(i, -1e9) > max((self.t0 if self.t0 is not None else -1e9) + 2 * self.dt, tw - self.win)}
            young_share = sum(ex_by[i] for i in young) / tot
            top_young = top in young                       # у новичка нет прежнего закона, который мог бы измениться
            out["new_agent"] = (max(share, young_share, ex_by[top] / tot if top_young else 0.0), ap_agent)
            # 4) закон изменился: у объекта CV точнее модели -> принять (форк чертежа)
            sub = by[top]
            eh_o, ecv_o = float(np.mean([s[2] for s in sub])), float(np.mean([s[4] for s in sub]))
            def ap_law(i=top, e=eh_o):
                fs = self.brain.ctrl.foresight
                for p in fs.patterns:
                    if p.owners == {i}:
                        p.residual_curve[:] = 0.0
                nbp = None
                try:
                    nbp = self.brain.core.observe_prediction_error_and_fork(int(i), float(e))
                except Exception:
                    pass
                return {"accepted_change_iid": int(i), "forked_bp": nbp}
            out["law_changed"] = ((1 - ecv_o / max(eh_o, 1e-6) if eh_o > ecv_o else 0.0) * (0.0 if top_young else 1.0 - young_share), ap_law)   # закон менять нечему, если почти всё у новичков
        return out or {"none": (0.0, lambda: None)}

    def _report(self, t, eh, eb, hyp):
        payload = {"t": round(t, 2), "err_hvwe": round(eh, 3), "err_baseline": round(eb, 3),
                   "tried": {k: round(v[0], 2) for k, v in hyp.items()}, "note": "ошибка растёт, объяснения не найдены"}
        b = self.brain
        try:
            from .callosum import P2_MANDATORY
            b.callosum.emit(P2_MANDATORY, "SURPRISE_REPORT", payload, b.tick)
        except Exception:
            pass
        cx = getattr(b, "cortex", None)
        if cx is not None:
            try:
                cx.surprise_report("forecast_error", "ошибка ≈ базовой", {"hvwe": eh, "baseline": eb}, tried=list(hyp))
            except Exception:
                pass
        return payload
