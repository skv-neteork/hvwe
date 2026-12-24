"""
PropertyMemory — ортогональная память свойств и попарных взаимодействий HVWE.

Две независимые оси (не склеиваются):
  1. Наследование:
     - Blueprint (общие свойства класса)
     - Instance override (личные отличия конкретного объекта из опыта или обучения)
  2. Глубина загрузки (LOD):
     - L1: быстрые рефлекторные флаги/сигналы (подвижность, сигналы, личные исключения L1)
     - L2: рабочие физические оси + компактная матрица попарных взаимодействий (prefetch по цели/маршруту)
     - L3: 3D-части (part_schema) и подробная история взаимодействий (только при контакте / DETAIL)

Двунаправленное обучение на базе байесовского SPRT Вальда (hvwe.bayes_laws.HypothesisEvidence):
  - Снизу вверх: observe_property() обновляет Instance; отклонение от Blueprint фиксируется как
    Instance override; независимое подтверждение (или опровержение) на >= min_instances_to_generalize
    экземплярах одного класса автоматически дистиллируется вверх в Blueprint класса.
  - Сверху вниз: teach_blueprint() / teach_instance() задают мягкий априор (Beta prior), который
    опыт снизу вверх проверяет через SPRT и может подтвердить или опровергнуть.
"""
from __future__ import annotations

import json
import sqlite3
from .world_history import enable_wal
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .bayes_laws import HypothesisEvidence

# Универсальный врождённый минимум физических осей (без привязки к названиям классов)
INNATE_AXES: Tuple[str, ...] = ("animate", "movable", "supportive", "passable", "solid")

LOD_ORDER: Dict[str, int] = {"L1": 1, "L2": 2, "L3": 3}
_INT_TO_LOD: Dict[int, str] = {1: "L1", 2: "L2", 3: "L3"}


def normalize_lod(lod: Union[str, int]) -> str:
    if isinstance(lod, int):
        if lod in _INT_TO_LOD:
            return _INT_TO_LOD[lod]
        raise ValueError(f"Unsupported LOD level: {lod}")
    key = str(lod).strip().upper()
    if key in LOD_ORDER:
        return key
    raise ValueError(f"Unsupported LOD level: {lod!r}")


def _allowed_lods(max_lod: Union[str, int]) -> Tuple[str, ...]:
    lvl = LOD_ORDER[normalize_lod(max_lod)]
    return tuple(k for k, v in LOD_ORDER.items() if v <= lvl)


def _norm_key(s: Any) -> str:
    return str(s).strip().lower()


def _parse_prior_value(value_or_prob: Any) -> Tuple[float, Any]:
    """Разбирает вход учителя (bool / float prob / структурированное значение) в (prob, value)."""
    if isinstance(value_or_prob, bool):
        return (0.90 if value_or_prob else 0.10), value_or_prob
    if isinstance(value_or_prob, (int, float)):
        p = max(0.05, min(0.95, float(value_or_prob)))
        return p, None
    # Структурированное свойство (напр. список сигналов, словарь параметров, part_schema)
    return 0.90, value_or_prob


def _evidence_from_row(
    alpha: float,
    beta: float,
    llr: float,
    confirmations: int,
    opportunity_misses: int,
) -> HypothesisEvidence:
    return HypothesisEvidence(
        alpha=float(alpha),
        beta=float(beta),
        llr=float(llr),
        confirmations=int(confirmations),
        opportunity_misses=int(opportunity_misses),
    )


def _sprt_status_from_step(prev_status: str, step_result: str) -> str:
    if step_result == "CONFIRMED":
        return "CONFIRMED"
    if step_result == "DEBUNKED":
        return "DEBUNKED"
    if step_result in ("QUARANTINE", "DEMOTE_TO_QUARANTINE"):
        return "QUARANTINE"
    return prev_status


def _format_entry(
    *,
    ev: HypothesisEvidence,
    status: str,
    lod: str,
    source: str,
    scope: str,
    value: Any = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "prob": round(float(ev.posterior_mean), 4),
        "lower_ci_95": round(float(ev.lower_ci_95), 4),
        "status": status,
        "lod": lod,
        "source": source,
        "scope": scope,
        "alpha": round(float(ev.alpha), 4),
        "beta": round(float(ev.beta), 4),
        "llr": round(float(ev.llr), 4),
        "confirmations": int(ev.confirmations),
        "opportunity_misses": int(ev.opportunity_misses),
    }
    if value is not None:
        out["value"] = value
    return out


class PropertyMemory:
    """
    Компактная SQLite-память свойств Blueprint + Instance × LOD (L1/L2/L3)
    и вероятностной матрицы попарных взаимодействий на базе SPRT Вальда.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        min_instances_to_generalize: int = 3,
        auto_commit: bool = True,
        conn: Optional[sqlite3.Connection] = None,
    ):
        self.db_path = db_path
        self.min_instances_to_generalize = max(2, int(min_instances_to_generalize))
        self.db = conn if conn is not None else sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        enable_wal(self.db)
        self.auto_commit = bool(auto_commit)
        self._dirty_writes = 0
        self.db.row_factory = sqlite3.Row
        self._init_schema()
        # Горячий кеш упреждающей подгрузки (prefetch_for_route)
        self._prefetched: Dict[str, Dict[str, Any]] = {}
        # Диагностические счётчики обращений по уровням LOD (чтобы проверять, что L2/L3 не грузятся при L1)
        self.lod_load_counts: Dict[str, int] = {"L1": 0, "L2": 0, "L3": 0}

    def _init_schema(self) -> None:
        cur = self.db.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS prop_blueprints (
                cls TEXT NOT NULL,
                prop_key TEXT NOT NULL,
                lod TEXT NOT NULL,
                source TEXT NOT NULL,
                alpha REAL NOT NULL,
                beta REAL NOT NULL,
                llr REAL NOT NULL,
                confirmations INTEGER NOT NULL,
                opportunity_misses INTEGER NOT NULL,
                status TEXT NOT NULL,
                value_json TEXT,
                updated_at REAL NOT NULL,
                PRIMARY KEY (cls, prop_key)
            );
            CREATE INDEX IF NOT EXISTS idx_prop_bp_cls_lod ON prop_blueprints(cls, lod);

            CREATE TABLE IF NOT EXISTS prop_instances (
                obj_id TEXT NOT NULL,
                cls TEXT NOT NULL,
                prop_key TEXT NOT NULL,
                lod TEXT NOT NULL,
                source TEXT NOT NULL,
                alpha REAL NOT NULL,
                beta REAL NOT NULL,
                llr REAL NOT NULL,
                confirmations INTEGER NOT NULL,
                opportunity_misses INTEGER NOT NULL,
                status TEXT NOT NULL,
                is_override INTEGER NOT NULL DEFAULT 0,
                value_json TEXT,
                updated_at REAL NOT NULL,
                PRIMARY KEY (obj_id, prop_key)
            );
            CREATE INDEX IF NOT EXISTS idx_prop_inst_obj_lod ON prop_instances(obj_id, lod);
            CREATE INDEX IF NOT EXISTS idx_prop_inst_cls_key ON prop_instances(cls, prop_key, status);

            CREATE TABLE IF NOT EXISTS prop_interactions (
                actor_cls TEXT NOT NULL,
                target_cls TEXT NOT NULL,
                outcome_key TEXT NOT NULL,
                lod TEXT NOT NULL,
                source TEXT NOT NULL,
                alpha REAL NOT NULL,
                beta REAL NOT NULL,
                llr REAL NOT NULL,
                confirmations INTEGER NOT NULL,
                opportunity_misses INTEGER NOT NULL,
                status TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (actor_cls, target_cls, outcome_key)
            );

            CREATE TABLE IF NOT EXISTS prop_l3_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                obj_id TEXT NOT NULL,
                cls TEXT NOT NULL,
                prop_key TEXT NOT NULL,
                positive INTEGER NOT NULL,
                weight REAL NOT NULL,
                note TEXT,
                ts REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_prop_hist_obj ON prop_l3_history(obj_id, id DESC);
            """
        )
        self.db.commit()

    # ------------------------------------------------------------------
    # Сверху вниз (учитель / LLM -> мягкий априор, проверяемый опытом)
    # ------------------------------------------------------------------

    def teach_blueprint(
        self,
        cls: str,
        key: str,
        value_or_prob: Any,
        lod: Union[str, int] = "L2",
        strength: float = 2.0,
    ) -> Dict[str, Any]:
        c = _norm_key(cls)
        k = _norm_key(key)
        lod_s = normalize_lod(lod)
        prob, val = _parse_prior_value(value_or_prob)
        s = max(0.2, float(strength))
        alpha = 1.0 + prob * s
        beta = 1.0 + (1.0 - prob) * s
        now = time.time()
        val_json = json.dumps(val, ensure_ascii=False) if val is not None else None
        self.db.execute(
            """
            INSERT INTO prop_blueprints
                (cls, prop_key, lod, source, alpha, beta, llr, confirmations, opportunity_misses, status, value_json, updated_at)
            VALUES (?, ?, ?, 'prior', ?, ?, 0.0, 0, 0, 'PRIOR', ?, ?)
            ON CONFLICT(cls, prop_key) DO UPDATE SET
                lod=excluded.lod,
                source='prior',
                alpha=excluded.alpha,
                beta=excluded.beta,
                llr=0.0,
                confirmations=0,
                opportunity_misses=0,
                status='PRIOR',
                value_json=excluded.value_json,
                updated_at=excluded.updated_at
            """,
            (c, k, lod_s, alpha, beta, val_json, now),
        )
        self._maybe_commit()
        self._invalidate_prefetch(cls=c)
        ev = HypothesisEvidence(alpha=alpha, beta=beta, llr=0.0)
        return _format_entry(ev=ev, status="PRIOR", lod=lod_s, source="prior", scope="blueprint", value=val)

    def teach_instance(
        self,
        obj_id: Any,
        cls: str,
        key: str,
        value_or_prob: Any,
        lod: Union[str, int] = "L2",
        strength: float = 2.0,
    ) -> Dict[str, Any]:
        oid = str(obj_id)
        c = _norm_key(cls)
        k = _norm_key(key)
        lod_s = normalize_lod(lod)
        prob, val = _parse_prior_value(value_or_prob)
        s = max(0.2, float(strength))
        alpha = 1.0 + prob * s
        beta = 1.0 + (1.0 - prob) * s
        now = time.time()
        val_json = json.dumps(val, ensure_ascii=False) if val is not None else None
        self.db.execute(
            """
            INSERT INTO prop_instances
                (obj_id, cls, prop_key, lod, source, alpha, beta, llr, confirmations, opportunity_misses, status, is_override, value_json, updated_at)
            VALUES (?, ?, ?, ?, 'prior', ?, ?, 0.0, 0, 0, 'PRIOR', 1, ?, ?)
            ON CONFLICT(obj_id, prop_key) DO UPDATE SET
                cls=excluded.cls,
                lod=excluded.lod,
                source='prior',
                alpha=excluded.alpha,
                beta=excluded.beta,
                llr=0.0,
                confirmations=0,
                opportunity_misses=0,
                status='PRIOR',
                is_override=1,
                value_json=excluded.value_json,
                updated_at=excluded.updated_at
            """,
            (oid, c, k, lod_s, alpha, beta, val_json, now),
        )
        self._maybe_commit()
        self._invalidate_prefetch(obj_id=oid)
        ev = HypothesisEvidence(alpha=alpha, beta=beta, llr=0.0)
        return _format_entry(ev=ev, status="PRIOR", lod=lod_s, source="prior", scope="instance_override", value=val)

    # ------------------------------------------------------------------
    # Снизу вверх (опыт -> Instance SPRT -> override или дистилляция в Blueprint)
    # ------------------------------------------------------------------

    def observe_property(
        self,
        obj_id: Any,
        cls: str,
        key: str,
        positive: bool,
        lod: Union[str, int] = "L2",
        weight: float = 1.0,
        value: Any = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        oid = str(obj_id)
        c = _norm_key(cls)
        k = _norm_key(key)
        lod_s = normalize_lod(lod)
        now = time.time()

        bp_row = self.db.execute(
            "SELECT * FROM prop_blueprints WHERE cls=? AND prop_key=?",
            (c, k),
        ).fetchone()
        inst_row = self.db.execute(
            "SELECT * FROM prop_instances WHERE obj_id=? AND prop_key=?",
            (oid, k),
        ).fetchone()

        if inst_row is not None:
            ev = _evidence_from_row(
                inst_row["alpha"],
                inst_row["beta"],
                inst_row["llr"],
                inst_row["confirmations"],
                inst_row["opportunity_misses"],
            )
            prev_status = str(inst_row["status"])
            prev_val = json.loads(inst_row["value_json"]) if inst_row["value_json"] else None
            eff_lod = inst_row["lod"] if LOD_ORDER[inst_row["lod"]] < LOD_ORDER[lod_s] else lod_s
        elif bp_row is not None:
            # Начинаем с мягкого априора Blueprint (не переносим llr класса, чтобы опыт экземпляра решал через SPRT)
            bp_p = float(bp_row["alpha"]) / max(1e-6, float(bp_row["alpha"]) + float(bp_row["beta"]))
            soft_s = min(2.0, max(0.5, float(bp_row["alpha"]) + float(bp_row["beta"]) - 2.0))
            ev = HypothesisEvidence(
                alpha=1.0 + bp_p * soft_s,
                beta=1.0 + (1.0 - bp_p) * soft_s,
                llr=0.0,
            )
            prev_status = "QUARANTINE"
            prev_val = json.loads(bp_row["value_json"]) if bp_row["value_json"] else None
            eff_lod = bp_row["lod"] if LOD_ORDER[bp_row["lod"]] < LOD_ORDER[lod_s] else lod_s
        else:
            ev = HypothesisEvidence()
            prev_status = "QUARANTINE"
            prev_val = None
            eff_lod = lod_s

        step_res = ev.observe_support(weight) if positive else ev.observe_opportunity_miss(weight)
        status = _sprt_status_from_step(prev_status, step_res)
        eff_val = value if value is not None else prev_val
        val_json = json.dumps(eff_val, ensure_ascii=False) if eff_val is not None else None

        # Проверяем, отклоняется ли экземпляр от Blueprint класса -> Instance override
        is_override = 0
        if bp_row is not None:
            bp_prob = float(bp_row["alpha"]) / max(1e-6, float(bp_row["alpha"]) + float(bp_row["beta"]))
            bp_positive = bp_prob >= 0.5
            if (bp_positive and status == "DEBUNKED") or ((not bp_positive) and status == "CONFIRMED"):
                is_override = 1
            elif inst_row is not None and int(inst_row["is_override"]) == 1:
                # Сохраняем override, если отклонение сохраняется
                if (bp_positive and ev.posterior_mean < 0.5) or ((not bp_positive) and ev.posterior_mean >= 0.5):
                    is_override = 1
        elif inst_row is not None and int(inst_row["is_override"]) == 1:
            is_override = 1

        self.db.execute(
            """
            INSERT INTO prop_instances
                (obj_id, cls, prop_key, lod, source, alpha, beta, llr, confirmations, opportunity_misses, status, is_override, value_json, updated_at)
            VALUES (?, ?, ?, ?, 'experience', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(obj_id, prop_key) DO UPDATE SET
                cls=excluded.cls,
                lod=excluded.lod,
                source='experience',
                alpha=excluded.alpha,
                beta=excluded.beta,
                llr=excluded.llr,
                confirmations=excluded.confirmations,
                opportunity_misses=excluded.opportunity_misses,
                status=excluded.status,
                is_override=excluded.is_override,
                value_json=excluded.value_json,
                updated_at=excluded.updated_at
            """,
            (
                oid, c, k, eff_lod,
                ev.alpha, ev.beta, ev.llr, ev.confirmations, ev.opportunity_misses,
                status, is_override, val_json, now,
            ),
        )
        # Пишем компактную историю (читается только на L3)
        self.db.execute(
            """
            INSERT INTO prop_l3_history (obj_id, cls, prop_key, positive, weight, note, ts)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (oid, c, k, 1 if positive else 0, float(weight), note, now),
        )

        # Проверяем автоматическую дистилляцию вверх в Blueprint класса
        distilled = self._maybe_distill_to_blueprint(c, k, eff_lod, now)
        self._maybe_commit()
        self._invalidate_prefetch(obj_id=oid, cls=c if distilled else None)

        res = _format_entry(
            ev=ev,
            status=status,
            lod=eff_lod,
            source="experience",
            scope="instance_override" if is_override else "instance",
            value=eff_val,
        )
        res["is_override"] = bool(is_override)
        res["distilled_to_blueprint"] = distilled
        return res

    def _maybe_distill_to_blueprint(self, cls: str, key: str, lod: str, now: float) -> bool:
        """
        Если >= min_instances_to_generalize независимых экземпляров класса имеют
        CONFIRMED (или DEBUNKED) по свойству, дистиллируем знание в Blueprint класса.
        """
        for target_status in ("CONFIRMED", "DEBUNKED"):
            rows = self.db.execute(
                """
                SELECT alpha, beta, llr, confirmations, opportunity_misses, lod, value_json
                FROM prop_instances
                WHERE cls=? AND prop_key=? AND status=?
                """,
                (cls, key, target_status),
            ).fetchall()
            if len(rows) < self.min_instances_to_generalize:
                continue

            # Если Blueprint уже дистиллирован с тем же статусом и не стал слабее — просто обновим агрегат
            agg_alpha = 1.0 + sum(max(0.0, float(r["alpha"]) - 1.0) for r in rows)
            agg_beta = 1.0 + sum(max(0.0, float(r["beta"]) - 1.0) for r in rows)
            agg_llr = sum(float(r["llr"]) for r in rows)
            agg_conf = sum(int(r["confirmations"]) for r in rows)
            agg_miss = sum(int(r["opportunity_misses"]) for r in rows)
            best_lod = min((str(r["lod"]) for r in rows), key=lambda x: LOD_ORDER[x])
            val_json = next((r["value_json"] for r in rows if r["value_json"] is not None), None)

            self.db.execute(
                """
                INSERT INTO prop_blueprints
                    (cls, prop_key, lod, source, alpha, beta, llr, confirmations, opportunity_misses, status, value_json, updated_at)
                VALUES (?, ?, ?, 'distilled', ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cls, prop_key) DO UPDATE SET
                    lod=excluded.lod,
                    source='distilled',
                    alpha=excluded.alpha,
                    beta=excluded.beta,
                    llr=excluded.llr,
                    confirmations=excluded.confirmations,
                    opportunity_misses=excluded.opportunity_misses,
                    status=excluded.status,
                    value_json=COALESCE(excluded.value_json, prop_blueprints.value_json),
                    updated_at=excluded.updated_at
                """,
                (cls, key, best_lod, agg_alpha, agg_beta, agg_llr, agg_conf, agg_miss, target_status, val_json, now),
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Чтение эффективных свойств с ортогональным LOD-фильтром
    # ------------------------------------------------------------------

    def get_effective_properties(
        self,
        obj_id: Any,
        cls: str,
        max_lod: Union[str, int] = "L2",
        include_l3_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Возвращает эффективный словарь свойств (Blueprint + Instance override),
        строго отфильтрованный до max_lod (не загружает L2/L3 при запросе L1).
        """
        oid = str(obj_id)
        c = _norm_key(cls)
        lod_s = normalize_lod(max_lod)
        allowed = _allowed_lods(lod_s)
        self.lod_load_counts[lod_s] += 1

        placeholders = ",".join("?" for _ in allowed)
        bp_rows = self.db.execute(
            f"SELECT * FROM prop_blueprints WHERE cls=? AND lod IN ({placeholders})",
            (c, *allowed),
        ).fetchall()
        inst_rows = self.db.execute(
            f"SELECT * FROM prop_instances WHERE obj_id=? AND lod IN ({placeholders})",
            (oid, *allowed),
        ).fetchall()

        merged: Dict[str, Any] = {}
        for r in bp_rows:
            ev = _evidence_from_row(r["alpha"], r["beta"], r["llr"], r["confirmations"], r["opportunity_misses"])
            val = json.loads(r["value_json"]) if r["value_json"] else None
            merged[str(r["prop_key"])] = _format_entry(
                ev=ev,
                status=str(r["status"]),
                lod=str(r["lod"]),
                source=str(r["source"]),
                scope="blueprint",
                value=val,
            )

        for r in inst_rows:
            k = str(r["prop_key"])
            ev = _evidence_from_row(r["alpha"], r["beta"], r["llr"], r["confirmations"], r["opportunity_misses"])
            val = json.loads(r["value_json"]) if r["value_json"] else None
            is_ovr = bool(int(r["is_override"]))
            # Instance перекрывает Blueprint, если это override или у Blueprint нет этого свойства,
            # или у Instance уже есть SPRT-подтверждённый/опровергнутый опыт.
            if k not in merged or is_ovr or str(r["status"]) in ("CONFIRMED", "DEBUNKED") or str(r["source"]) == "experience":
                merged[k] = _format_entry(
                    ev=ev,
                    status=str(r["status"]),
                    lod=str(r["lod"]),
                    source=str(r["source"]),
                    scope="instance_override" if (is_ovr or k in merged) else "instance",
                    value=val,
                )

        if lod_s == "L3" and include_l3_history:
            hist_rows = self.db.execute(
                """
                SELECT prop_key, positive, weight, note, ts
                FROM prop_l3_history
                WHERE obj_id=?
                ORDER BY id DESC
                LIMIT 20
                """,
                (oid,),
            ).fetchall()
            if hist_rows:
                merged["_l3_history"] = [
                    {
                        "key": str(h["prop_key"]),
                        "positive": bool(h["positive"]),
                        "weight": float(h["weight"]),
                        "note": h["note"],
                        "ts": float(h["ts"]),
                    }
                    for h in hist_rows
                ]
        return merged

    def get_blueprint_properties(self, cls: str, max_lod: Union[str, int] = "L3") -> Dict[str, Any]:
        c = _norm_key(cls)
        allowed = _allowed_lods(max_lod)
        placeholders = ",".join("?" for _ in allowed)
        rows = self.db.execute(
            f"SELECT * FROM prop_blueprints WHERE cls=? AND lod IN ({placeholders})",
            (c, *allowed),
        ).fetchall()
        out: Dict[str, Any] = {}
        for r in rows:
            ev = _evidence_from_row(r["alpha"], r["beta"], r["llr"], r["confirmations"], r["opportunity_misses"])
            val = json.loads(r["value_json"]) if r["value_json"] else None
            out[str(r["prop_key"])] = _format_entry(
                ev=ev,
                status=str(r["status"]),
                lod=str(r["lod"]),
                source=str(r["source"]),
                scope="blueprint",
                value=val,
            )
        return out

    # ------------------------------------------------------------------
    # Упреждающая подгрузка L2 по маршруту / цели
    # ------------------------------------------------------------------

    def prefetch_for_route(
        self,
        object_ids_and_classes: Sequence[Union[Tuple[Any, str], Dict[str, Any]]],
        goal_keys: Optional[Iterable[str]] = None,
        max_lod: Union[str, int] = "L2",
    ) -> Dict[str, Dict[str, Any]]:
        """
        Упреждающе подгружает L1..max_lod свойства для объектов впереди по маршруту
        или релевантных цели (goal_keys) в горячий кеш _prefetched.
        """
        lod_s = normalize_lod(max_lod)
        gkeys = {_norm_key(k) for k in goal_keys} if goal_keys else None
        result: Dict[str, Dict[str, Any]] = {}
        for item in object_ids_and_classes:
            if isinstance(item, dict):
                oid = str(item.get("obj_id", item.get("id", item.get("ref"))))
                cls = str(item.get("cls", item.get("label", "unknown")))
            else:
                oid, cls = str(item[0]), str(item[1])
            props = self.get_effective_properties(oid, cls, max_lod=lod_s)
            if gkeys is not None:
                # Оставляем все L1-сигналы + запрошенные целевые ключи на L2/L3
                props = {
                    k: v for k, v in props.items()
                    if (isinstance(v, dict) and v.get("lod") == "L1") or (k in gkeys)
                }
            self._prefetched[oid] = {"cls": _norm_key(cls), "max_lod": lod_s, "props": props}
            result[oid] = props
        return result

    def get_prefetched(self, obj_id: Any) -> Optional[Dict[str, Any]]:
        entry = self._prefetched.get(str(obj_id))
        return dict(entry["props"]) if entry is not None else None

    def evict_prefetched(self, keep_obj_ids: Optional[Iterable[Any]] = None) -> int:
        if keep_obj_ids is None:
            n = len(self._prefetched)
            self._prefetched.clear()
            return n
        keep = {str(x) for x in keep_obj_ids}
        removed = 0
        for k in [oid for oid in list(self._prefetched.keys()) if oid not in keep]:
            self._prefetched.pop(k, None)
            removed += 1
        return removed

    def _invalidate_prefetch(self, obj_id: Optional[str] = None, cls: Optional[str] = None) -> None:
        if obj_id is not None:
            self._prefetched.pop(str(obj_id), None)
        if cls is not None:
            c = _norm_key(cls)
            for k in [oid for oid, v in self._prefetched.items() if v.get("cls") == c]:
                self._prefetched.pop(k, None)

    # ------------------------------------------------------------------
    # Компактная матрица попарных взаимодействий (SPRT)
    # ------------------------------------------------------------------

    def observe_interaction(
        self,
        actor_cls: str,
        target_cls: str,
        outcome_key: str,
        positive: bool,
        weight: float = 1.0,
        lod: Union[str, int] = "L2",
    ) -> Dict[str, Any]:
        a = _norm_key(actor_cls)
        t = _norm_key(target_cls)
        k = _norm_key(outcome_key)
        lod_s = normalize_lod(lod)
        now = time.time()

        row = self.db.execute(
            "SELECT * FROM prop_interactions WHERE actor_cls=? AND target_cls=? AND outcome_key=?",
            (a, t, k),
        ).fetchone()
        if row is not None:
            ev = _evidence_from_row(row["alpha"], row["beta"], row["llr"], row["confirmations"], row["opportunity_misses"])
            prev_status = str(row["status"])
        else:
            ev = HypothesisEvidence()
            prev_status = "QUARANTINE"

        step_res = ev.observe_support(weight) if positive else ev.observe_opportunity_miss(weight)
        status = _sprt_status_from_step(prev_status, step_res)

        self.db.execute(
            """
            INSERT INTO prop_interactions
                (actor_cls, target_cls, outcome_key, lod, source, alpha, beta, llr, confirmations, opportunity_misses, status, updated_at)
            VALUES (?, ?, ?, ?, 'experience', ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(actor_cls, target_cls, outcome_key) DO UPDATE SET
                lod=excluded.lod,
                source='experience',
                alpha=excluded.alpha,
                beta=excluded.beta,
                llr=excluded.llr,
                confirmations=excluded.confirmations,
                opportunity_misses=excluded.opportunity_misses,
                status=excluded.status,
                updated_at=excluded.updated_at
            """,
            (a, t, k, lod_s, ev.alpha, ev.beta, ev.llr, ev.confirmations, ev.opportunity_misses, status, now),
        )
        self._maybe_commit()
        return {
            "actor_cls": a,
            "target_cls": t,
            "outcome_key": k,
            "prob": round(float(ev.posterior_mean), 4),
            "lower_ci_95": round(float(ev.lower_ci_95), 4),
            "status": status,
            "llr": round(float(ev.llr), 4),
            "confirmations": int(ev.confirmations),
            "opportunity_misses": int(ev.opportunity_misses),
            "known": True,
        }

    def predict_interaction(
        self,
        actor_cls: str,
        target_cls: str,
        outcome_key: str,
    ) -> Dict[str, Any]:
        a = _norm_key(actor_cls)
        t = _norm_key(target_cls)
        k = _norm_key(outcome_key)
        row = self.db.execute(
            "SELECT * FROM prop_interactions WHERE actor_cls=? AND target_cls=? AND outcome_key=?",
            (a, t, k),
        ).fetchone()
        if row is None:
            return {
                "actor_cls": a,
                "target_cls": t,
                "outcome_key": k,
                "prob": 0.5,
                "lower_ci_95": 0.0,
                "status": "UNKNOWN",
                "llr": 0.0,
                "confirmations": 0,
                "opportunity_misses": 0,
                "known": False,
            }
        ev = _evidence_from_row(row["alpha"], row["beta"], row["llr"], row["confirmations"], row["opportunity_misses"])
        return {
            "actor_cls": a,
            "target_cls": t,
            "outcome_key": k,
            "prob": round(float(ev.posterior_mean), 4),
            "lower_ci_95": round(float(ev.lower_ci_95), 4),
            "status": str(row["status"]),
            "llr": round(float(ev.llr), 4),
            "confirmations": int(ev.confirmations),
            "opportunity_misses": int(ev.opportunity_misses),
            "known": True,
        }

    @property
    def conn(self) -> sqlite3.Connection:
        return self.db

    def _maybe_commit(self) -> None:
        self._dirty_writes += 1
        if self.auto_commit:
            self.flush()

    def flush(self) -> int:
        """Сбрасывает накопленные изменения свойств в SQLite одним коммитом (идемпотентно)."""
        if self.db is None:
            return 0
        n = self._dirty_writes
        try:
            in_tx = bool(self.db.in_transaction)
        except sqlite3.ProgrammingError:
            return 0
        if n > 0 or in_tx:
            self.db.commit()
            self._dirty_writes = 0
        return n

    def prune_stale(self, ttl_sec: float = 3600.0, now_ts: Optional[float] = None) -> int:
        """Удаляет старые неподтверждённые наблюдения старше TTL (не трогая CONFIRMED и PRIOR)."""
        if self.db is None:
            return 0
        cutoff = (time.time() if now_ts is None else float(now_ts)) - float(ttl_sec)
        cur = self.db.execute(
            "DELETE FROM prop_instances WHERE status NOT IN ('CONFIRMED', 'PRIOR') AND updated_at < ?",
            (cutoff,),
        )
        self.db.commit()
        if hasattr(self, "_prefetch_cache") and isinstance(self._prefetch_cache, dict):
            self._prefetch_cache.clear()
        return cur.rowcount

    def close(self) -> None:
        self.flush()
        if getattr(self, "db", None) is not None:
            try:
                self.db.close()
            except Exception:
                pass
            self.db = None
