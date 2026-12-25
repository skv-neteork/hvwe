"""Block 2 v1: Bayesian Sleep on Residuals & Next-Visit Surprise (pure NumPy + SQLite).

Implements the minimal self-verifying calibration loop for HVWE Deep Sleep:
1. Fixed 3-level hierarchy: ``global -> mode -> (mode, space_id)`` with
   Empirical Bayes shrinkage for ``SensorNoiseModel`` (sigma) and
   ``ResidualPrior`` (delta_xyz, sigma).
2. Raw replay in ``sqlite3.connect(':memory:')`` strictly over raw
   ``EpisodeData`` observations, with ``SE(2)+dy`` alignment ALWAYS executed
   before residual measurement (separating camera/world drift from object/sensor
   residuals).
3. Proper scoring rule gate (Next-Visit Surprise = Gaussian NLL with
   ``+3*log(sigma)`` anti-cheat penalty + visibility BCE), balanced equally
   between ``static`` and ``changed`` (MOVED/MISSING) items, averaged equally
   per visit, with an anti-creep per-visit guard against ``best_seen[v] + eps``.
4. Clean boundary with code: persistent high residuals emit a compact
   ``UnexplainedResidualTicket`` for manual PR + pytest rather than autonomous
   code mutation.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hvwe.deep_sleep import (
    ConsolidatedLandmark,
    DeepSleepConfig,
    DeepSleepConsolidator,
    EpisodeData,
    _norm_label,
)


# ------------------------------------------------------------------ config & data


@dataclass
class BayesianSleepConfig:
    """Hyperparameters for the Block 2 Bayesian Sleep calibration gate."""

    shrinkage_k: float = 5.0
    default_sigma_m: float = 0.25
    min_sigma_m: float = 0.04
    max_sigma_m: float = 2.0
    max_delta_m: float = 0.50
    min_gain_nat: float = 0.02
    max_visit_degradation_nat: float = 0.15
    prob_eps: float = 1e-3
    unexplained_surprise_thresh: float = 4.5
    unexplained_mean_err_m: float = 0.65
    min_ticket_obs: int = 3


@dataclass
class ContextCalibration:
    """Calibrated sensor noise & systematic residual prior for one context key."""

    context_key: str
    delta_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    sigma_m: float = 0.25
    n_obs: int = 0

    def __post_init__(self) -> None:
        self.delta_xyz = np.asarray(self.delta_xyz, dtype=np.float64).reshape(3)
        self.sigma_m = max(1e-3, float(self.sigma_m))
        self.n_obs = max(0, int(self.n_obs))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_key": self.context_key,
            "delta_xyz": [round(float(x), 5) for x in self.delta_xyz],
            "sigma_m": round(float(self.sigma_m), 5),
            "n_obs": int(self.n_obs),
        }


@dataclass
class UnexplainedResidualTicket:
    """Structured signal emitted when a systematic error cannot be fixed by calibration."""

    context_key: str
    mean_surprise: float
    mean_error_m: float
    n_obs: int
    sample_episode_ids: List[str] = field(default_factory=list)
    recommended_action: str = "inspect_core_mechanism_pr"
    created_ts: float = field(default_factory=time.time)
    room_breakdown: Dict[str, Dict[str, float]] = field(default_factory=dict)
    worst_room_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "context_key": self.context_key,
            "mean_surprise": round(float(self.mean_surprise), 4),
            "mean_error_m": round(float(self.mean_error_m), 4),
            "n_obs": int(self.n_obs),
            "sample_episode_ids": list(self.sample_episode_ids[:5]),
            "recommended_action": self.recommended_action,
            "created_ts": float(self.created_ts),
        }
        if self.room_breakdown:
            d["room_breakdown"] = dict(self.room_breakdown)
        if self.worst_room_id is not None:
            d["worst_room_id"] = self.worst_room_id
        return d


@dataclass
class CalibrationGateResult:
    """Outcome of one `:memory:` replay + Next-Visit Surprise gate check."""

    accepted: bool
    reason: str
    baseline_mean_surprise: float
    candidate_mean_surprise: float
    baseline_by_visit: Dict[str, float] = field(default_factory=dict)
    candidate_by_visit: Dict[str, float] = field(default_factory=dict)
    calibrations: Dict[str, ContextCalibration] = field(default_factory=dict)
    tickets: List[UnexplainedResidualTicket] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "reason": str(self.reason),
            "baseline_mean_surprise": round(float(self.baseline_mean_surprise), 5),
            "candidate_mean_surprise": round(float(self.candidate_mean_surprise), 5),
            "baseline_by_visit": {k: round(float(v), 5) for k, v in self.baseline_by_visit.items()},
            "candidate_by_visit": {k: round(float(v), 5) for k, v in self.candidate_by_visit.items()},
            "calibrations": {k: v.to_dict() for k, v in self.calibrations.items()},
            "tickets": [t.to_dict() for t in self.tickets],
        }


# ------------------------------------------------------------------ hierarchy & scoring


def context_chain(geometry_mode: str, space_id: int) -> Tuple[str, str, str]:
    """Fixed 3-level hierarchy: ``global -> mode -> (mode, space_id)``."""
    mode = str(geometry_mode or "pose_6dof").strip().lower() or "pose_6dof"
    return ("global", f"mode:{mode}", f"mode:{mode}|space:{int(space_id)}")


def empirical_bayes_shrink(
    sample_mean: np.ndarray,
    sample_var: float,
    n_obs: int,
    parent_mean: np.ndarray,
    parent_var: float,
    shrinkage_k: float = 5.0,
) -> Tuple[np.ndarray, float]:
    """Empirical Bayes shrinkage toward parent level (pure NumPy)."""
    n = max(0.0, float(n_obs))
    k = max(1e-6, float(shrinkage_k))
    denom = n + k
    mu = (n * np.asarray(sample_mean, dtype=np.float64) + k * np.asarray(parent_mean, dtype=np.float64)) / denom
    var = (n * max(0.0, float(sample_var)) + k * max(1e-6, float(parent_var))) / denom
    return mu, float(var)


def gaussian_pos_nll(err_xyz: np.ndarray, sigma_m: float) -> float:
    """Isotropic 3D Gaussian negative log-likelihood (proper scoring rule).

    Contains ``+3 * log(sigma)`` so inflating sigma to hide a real ``MOVED``
    displacement is mathematically penalized.
    """
    sig = max(1e-3, float(sigma_m))
    sq = float(np.dot(err_xyz, err_xyz))
    return 0.5 * sq / (sig * sig) + 3.0 * math.log(sig)


def visibility_bce(observed: bool, pred_prob: float, eps: float = 1e-3) -> float:
    """Binary cross-entropy (strictly proper scoring rule for visibility)."""
    p = float(np.clip(pred_prob, eps, 1.0 - eps))
    return -math.log(p) if observed else -math.log(1.0 - p)


def balanced_visit_surprise(static_scores: Sequence[float], changed_scores: Sequence[float]) -> float:
    """Combine static and changed (MOVED/MISSING) surprises with equal group weight.

    Prevents rare changed objects (e.g. 2% MOVED/MISSING) from drowning inside
    98% static background objects.
    """
    has_s = len(static_scores) > 0
    has_c = len(changed_scores) > 0
    if has_s and has_c:
        return 0.5 * float(np.mean(static_scores)) + 0.5 * float(np.mean(changed_scores))
    if has_s:
        return float(np.mean(static_scores))
    if has_c:
        return float(np.mean(changed_scores))
    return 0.0


# ------------------------------------------------------------------ SQLite persistence


def init_bayesian_sleep_schema(conn: sqlite3.Connection) -> None:
    """Create Block 2 calibration, best-seen surprise, and residual ticket tables."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS deep_sleep_calibrations (
            context_key TEXT PRIMARY KEY,
            delta_json  TEXT NOT NULL,
            sigma_m     REAL NOT NULL,
            n_obs       INTEGER NOT NULL,
            updated_ts  REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS deep_sleep_best_surprise (
            episode_id    TEXT PRIMARY KEY,
            best_surprise REAL NOT NULL,
            updated_ts    REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS deep_sleep_residual_tickets (
            ticket_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            context_key  TEXT NOT NULL,
            mean_surprise REAL NOT NULL,
            mean_error_m REAL NOT NULL,
            n_obs        INTEGER NOT NULL,
            episodes_json TEXT NOT NULL,
            action       TEXT NOT NULL,
            created_ts   REAL NOT NULL
        )
        """
    )
    conn.commit()


def load_calibrations(conn: sqlite3.Connection) -> Dict[str, ContextCalibration]:
    init_bayesian_sleep_schema(conn)
    out: Dict[str, ContextCalibration] = {}
    for row in conn.execute("SELECT context_key, delta_json, sigma_m, n_obs FROM deep_sleep_calibrations"):
        out[str(row[0])] = ContextCalibration(
            context_key=str(row[0]),
            delta_xyz=np.asarray(json.loads(row[1]), dtype=np.float64),
            sigma_m=float(row[2]),
            n_obs=int(row[3]),
        )
    return out


def save_calibrations(conn: sqlite3.Connection, calibrations: Dict[str, ContextCalibration]) -> None:
    init_bayesian_sleep_schema(conn)
    now = time.time()
    for key, cal in calibrations.items():
        conn.execute(
            """
            INSERT OR REPLACE INTO deep_sleep_calibrations (
                context_key, delta_json, sigma_m, n_obs, updated_ts
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (key, json.dumps([float(x) for x in cal.delta_xyz]), float(cal.sigma_m), int(cal.n_obs), now),
        )
    conn.commit()


def load_best_surprise(conn: sqlite3.Connection) -> Dict[str, float]:
    init_bayesian_sleep_schema(conn)
    return {
        str(row[0]): float(row[1])
        for row in conn.execute("SELECT episode_id, best_surprise FROM deep_sleep_best_surprise")
    }


def save_best_surprise(conn: sqlite3.Connection, best_map: Dict[str, float]) -> None:
    init_bayesian_sleep_schema(conn)
    now = time.time()
    for eid, val in best_map.items():
        conn.execute(
            """
            INSERT OR REPLACE INTO deep_sleep_best_surprise (episode_id, best_surprise, updated_ts)
            VALUES (?, ?, ?)
            """,
            (str(eid), float(val), now),
        )
    conn.commit()


def save_residual_tickets(conn: sqlite3.Connection, tickets: Sequence[UnexplainedResidualTicket]) -> None:
    if not tickets:
        return
    init_bayesian_sleep_schema(conn)
    for tk in tickets:
        conn.execute(
            """
            INSERT INTO deep_sleep_residual_tickets (
                context_key, mean_surprise, mean_error_m, n_obs, episodes_json, action, created_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tk.context_key,
                float(tk.mean_surprise),
                float(tk.mean_error_m),
                int(tk.n_obs),
                json.dumps(list(tk.sample_episode_ids[:5])),
                tk.recommended_action,
                float(tk.created_ts),
            ),
        )
    conn.commit()


# ------------------------------------------------------------------ calibrator & replay gate


class BayesianSleepCalibrator:
    """Self-verifying Bayesian sleep calibrator using `:memory:` raw replay."""

    def __init__(
        self,
        config: Optional[BayesianSleepConfig] = None,
        sleep_config: Optional[DeepSleepConfig] = None,
    ) -> None:
        self.cfg = config or BayesianSleepConfig()
        self.sleep_cfg = sleep_config or DeepSleepConfig()

    def lookup_calibration(
        self,
        calibrations: Dict[str, ContextCalibration],
        geometry_mode: str,
        space_id: int,
    ) -> ContextCalibration:
        """Resolve most-specific available calibration along the 3-level hierarchy."""
        k_glob, k_mode, k_space = context_chain(geometry_mode, space_id)
        for key in (k_space, k_mode, k_glob):
            if key in calibrations:
                return calibrations[key]
        return ContextCalibration(context_key=k_glob, delta_xyz=np.zeros(3), sigma_m=self.cfg.default_sigma_m, n_obs=0)

    def _score_and_collect_replay(
        self,
        raw_episodes: Sequence[EpisodeData],
        calibrations: Dict[str, ContextCalibration],
    ) -> Tuple[Dict[str, float], Dict[str, List[np.ndarray]], Dict[str, List[Tuple[str, float, float]]]]:
        """Replay raw episodes from scratch in SQLite `:memory:`.

        SE(2)+dy alignment ALWAYS runs before residual measurement.
        Returns:
          - ``visit_surprise``: episode_id -> balanced Next-Visit Surprise
          - ``residuals_by_ctx``: context_key -> list of 3D post-alignment error vectors (static matches)
          - ``ctx_eval``: leaf context_key -> list of (episode_id, pos_nll, err_norm_m)
        """
        ordered = sorted(raw_episodes, key=lambda e: float(e.timestamp))
        mem_conn = sqlite3.connect(":memory:")
        try:
            ds = DeepSleepConsolidator(mem_conn, config=self.sleep_cfg)
            visit_surprise: Dict[str, float] = {}
            residuals_by_ctx: Dict[str, List[np.ndarray]] = {}
            ctx_eval: Dict[str, List[Tuple[str, float, float]]] = {}

            for ep in ordered:
                sid = int(ep.space_id)
                prior_lms = ds.get_landmarks(space_id=sid)
                if prior_lms:
                    # 1) Align episode into memory frame FIRST (SE(2)+dy strictly before residuals!)
                    aligned_ep, align_info = ds._align_episode_frame(ep, prior_lms)
                    if align_info.status != "unaligned":
                        cal = self.lookup_calibration(calibrations, ep.geometry_mode, sid)
                        k_glob, k_mode, k_space = context_chain(ep.geometry_mode, sid)
                        static_scores: List[float] = []
                        changed_scores: List[float] = []
                        matched_lms: set[str] = set()

                        # Match aligned observations to prior landmarks (nearest same-label within gate)
                        for obj in aligned_ep.objects:
                            lbl = _norm_label(obj.label)
                            best_lm: Optional[ConsolidatedLandmark] = None
                            best_dist = float("inf")
                            for lm in prior_lms:
                                if lm.landmark_id in matched_lms:
                                    continue
                                if _norm_label(lm.label) != lbl:
                                    continue
                                pred_pos = lm.xyz + cal.delta_xyz
                                d = float(np.linalg.norm(obj.xyz - pred_pos))
                                if d < best_dist:
                                    best_dist = d
                                    best_lm = lm
                            if best_lm is None or best_dist > max(self.sleep_cfg.max_match_dist_m * 2.0, 2.0):
                                continue
                            matched_lms.add(best_lm.landmark_id)
                            raw_err = obj.xyz - best_lm.xyz
                            pred_err = obj.xyz - (best_lm.xyz + cal.delta_xyz)
                            pred_sig = math.hypot(best_lm.sigma_m, cal.sigma_m)
                            nll_p = gaussian_pos_nll(pred_err, pred_sig)
                            bce_v = visibility_bce(True, best_lm.presence_prob, eps=self.cfg.prob_eps)
                            score = nll_p + bce_v
                            is_moved = float(np.linalg.norm(raw_err)) >= self.sleep_cfg.moved_min_dist_m
                            if is_moved:
                                changed_scores.append(score)
                            else:
                                static_scores.append(score)
                                for ck in (k_glob, k_mode, k_space):
                                    residuals_by_ctx.setdefault(ck, []).append(raw_err)
                            ctx_eval.setdefault(k_space, []).append(
                                (str(ep.episode_id), nll_p, float(np.linalg.norm(pred_err)), best_lm.room_id)
                            )

                        # Missing landmarks inside observed volume -> changed group
                        for lm in prior_lms:
                            if lm.landmark_id in matched_lms:
                                continue
                            if ds._is_position_observed(lm.xyz, aligned_ep):
                                bce_miss = visibility_bce(False, lm.presence_prob, eps=self.cfg.prob_eps)
                                changed_scores.append(bce_miss)

                        if static_scores or changed_scores:
                            visit_surprise[str(ep.episode_id)] = balanced_visit_surprise(static_scores, changed_scores)

                # Advance :memory: world state chronologically
                ds.consolidate_episode(ep)

            return visit_surprise, residuals_by_ctx, ctx_eval
        finally:
            mem_conn.close()

    def fit_hierarchical_calibrations(
        self,
        residuals_by_ctx: Dict[str, List[np.ndarray]],
    ) -> Dict[str, ContextCalibration]:
        """Fit 3-level Empirical Bayes calibrations top-down: global -> mode -> (mode, space)."""
        k = self.cfg.shrinkage_k
        prior_var = self.cfg.default_sigma_m ** 2
        zero3 = np.zeros(3, dtype=np.float64)
        out: Dict[str, ContextCalibration] = {}

        def _fit_node(key: str, parent_mu: np.ndarray, parent_var: float) -> ContextCalibration:
            errs = residuals_by_ctx.get(key, [])
            n = len(errs)
            if n == 0:
                return ContextCalibration(
                    context_key=key,
                    delta_xyz=parent_mu.copy(),
                    sigma_m=float(np.clip(math.sqrt(parent_var), self.cfg.min_sigma_m, self.cfg.max_sigma_m)),
                    n_obs=0,
                )
            arr = np.asarray(errs, dtype=np.float64)
            s_mean = np.mean(arr, axis=0)
            centered = arr - s_mean
            # Per-axis isotropic variance (mean squared deviation across 3 axes)
            s_var = float(np.mean(np.sum(centered * centered, axis=1) / 3.0))
            mu, var = empirical_bayes_shrink(s_mean, s_var, n, parent_mu, parent_var, shrinkage_k=k)
            mu_norm = float(np.linalg.norm(mu))
            if mu_norm > self.cfg.max_delta_m:
                mu = mu * (self.cfg.max_delta_m / mu_norm)
            sig = float(np.clip(math.sqrt(max(1e-6, var)), self.cfg.min_sigma_m, self.cfg.max_sigma_m))
            return ContextCalibration(context_key=key, delta_xyz=mu, sigma_m=sig, n_obs=n)

        # Level 0: global
        cal_glob = _fit_node("global", zero3, prior_var)
        out["global"] = cal_glob

        # Level 1: mode:*
        mode_keys = sorted(key for key in residuals_by_ctx if key.startswith("mode:") and "|space:" not in key)
        for mk in mode_keys:
            out[mk] = _fit_node(mk, cal_glob.delta_xyz, cal_glob.sigma_m ** 2)

        # Level 2: mode:*|space:*
        space_keys = sorted(key for key in residuals_by_ctx if "|space:" in key)
        for sk in space_keys:
            mk = sk.split("|space:", 1)[0]
            parent = out.get(mk, cal_glob)
            out[sk] = _fit_node(sk, parent.delta_xyz, parent.sigma_m ** 2)

        return out

    def calibrate_and_gate(
        self,
        raw_episodes: Sequence[EpisodeData],
        conn: sqlite3.Connection,
        candidate_override: Optional[Dict[str, ContextCalibration]] = None,
    ) -> CalibrationGateResult:
        """Run baseline + candidate `:memory:` replay, enforce anti-creep gate, persist if accepted."""
        init_bayesian_sleep_schema(conn)
        current_cals = load_calibrations(conn)
        stored_best = load_best_surprise(conn)

        base_by_visit, residuals_by_ctx, _ = self._score_and_collect_replay(raw_episodes, current_cals)
        if not base_by_visit:
            return CalibrationGateResult(
                accepted=False,
                reason="insufficient_visits",
                baseline_mean_surprise=0.0,
                candidate_mean_surprise=0.0,
                calibrations=current_cals,
            )

        candidate_cals = (
            dict(candidate_override)
            if candidate_override is not None
            else self.fit_hierarchical_calibrations(residuals_by_ctx)
        )
        cand_by_visit, _, cand_ctx_eval = self._score_and_collect_replay(raw_episodes, candidate_cals)

        common_visits = sorted(set(base_by_visit) & set(cand_by_visit))
        if not common_visits:
            return CalibrationGateResult(
                accepted=False,
                reason="no_comparable_visits",
                baseline_mean_surprise=float(np.mean(list(base_by_visit.values()))),
                candidate_mean_surprise=0.0,
                baseline_by_visit=base_by_visit,
                calibrations=current_cals,
            )

        # Equal-weight mean across visits
        base_mean = float(np.mean([base_by_visit[v] for v in common_visits]))
        cand_mean = float(np.mean([cand_by_visit[v] for v in common_visits]))

        # Anti-creep per-visit guard: compare against min(stored_best[v], base_by_visit[v]) + eps
        regressed_visit: Optional[str] = None
        for v in common_visits:
            anchor = min(stored_best.get(v, base_by_visit[v]), base_by_visit[v])
            if cand_by_visit[v] > anchor + self.cfg.max_visit_degradation_nat:
                regressed_visit = v
                break

        accepted = False
        if regressed_visit is not None:
            reason = f"regressed_visit:{regressed_visit}"
        elif cand_mean >= base_mean - self.cfg.min_gain_nat:
            reason = "no_gain"
        else:
            accepted = True
            reason = "accepted"

        # Emit unexplained_residual tickets for contexts that still have high error after calibration
        eval_source = cand_ctx_eval if accepted else self._score_and_collect_replay(raw_episodes, current_cals)[2]
        tickets: List[UnexplainedResidualTicket] = []
        for ck, items in sorted(eval_source.items()):
            if len(items) < self.cfg.min_ticket_obs:
                continue
            mean_s = float(np.mean([it[1] for it in items]))
            mean_e = float(np.mean([it[2] for it in items]))
            if mean_s >= self.cfg.unexplained_surprise_thresh or mean_e >= self.cfg.unexplained_mean_err_m:
                eids = sorted({it[0] for it in items})
                by_room: Dict[str, List[Tuple[float, float]]] = {}
                for it in items:
                    rid = it[3] if len(it) > 3 else None
                    if rid:
                        by_room.setdefault(str(rid), []).append((float(it[1]), float(it[2])))
                room_breakdown: Dict[str, Dict[str, float]] = {}
                for rid, vals in sorted(by_room.items()):
                    room_breakdown[rid] = {
                        "mean_surprise": round(float(np.mean([v[0] for v in vals])), 4),
                        "mean_error_m": round(float(np.mean([v[1] for v in vals])), 4),
                        "n_obs": int(len(vals)),
                    }
                worst_room_id = (
                    max(room_breakdown.keys(), key=lambda r: room_breakdown[r]["mean_error_m"])
                    if room_breakdown
                    else None
                )
                tickets.append(
                    UnexplainedResidualTicket(
                        context_key=ck,
                        mean_surprise=mean_s,
                        mean_error_m=mean_e,
                        n_obs=len(items),
                        sample_episode_ids=eids[:5],
                        room_breakdown=room_breakdown,
                        worst_room_id=worst_room_id,
                    )
                )

        if accepted:
            save_calibrations(conn, candidate_cals)
            updated_best = dict(stored_best)
            for v in common_visits:
                updated_best[v] = min(updated_best.get(v, base_by_visit[v]), base_by_visit[v], cand_by_visit[v])
            save_best_surprise(conn, updated_best)
        else:
            # Record baseline best_seen on first run so future runs have an anti-creep anchor
            updated_best = dict(stored_best)
            changed_best = False
            for v in common_visits:
                if v not in updated_best:
                    updated_best[v] = base_by_visit[v]
                    changed_best = True
            if changed_best:
                save_best_surprise(conn, updated_best)

        if tickets:
            save_residual_tickets(conn, tickets)

        return CalibrationGateResult(
            accepted=accepted,
            reason=reason,
            baseline_mean_surprise=base_mean,
            candidate_mean_surprise=cand_mean,
            baseline_by_visit=base_by_visit,
            candidate_by_visit=cand_by_visit,
            calibrations=candidate_cals if accepted else current_cals,
            tickets=tickets,
        )
