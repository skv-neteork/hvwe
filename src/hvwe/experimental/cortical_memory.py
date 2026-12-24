"""
cortical_memory.py — Единая корковая память парных взаимодействий + 3-полочный маршрутизатор HVWE:
  1. Гиппокамп (SQLite): архив пар + safety_policies (батч-коммиты через flush(), без commit() на каждый вызов).
  2. Кора (RAM, W_cort 64x64 + familiarity 64x64): Widrow-Hoff delta-rule без искажения знака.
  3. Плотный гибридный 64D-вектор: 32D семантики + 32D ортогональной проекции 16 поведенческих осей (0 пустых слотов).
  4. 3-полочный маршрутизатор route_focus: реальный 3D-поиск соседей через spatial_hash / cKDTree.
"""
from __future__ import annotations
import sqlite3
import time
from typing import Dict, List, Optional
import numpy as np
from ..spatial_hash import query_pairs_radius


class CorticalPairMemory:
    def __init__(self, db_path: str = ":memory:", dim: int = 64, in_dim: int = 512, seed: int = 42, conn: Optional[sqlite3.Connection] = None):
        self.db_path = db_path
        self.dim = int(dim)
        self.in_dim = int(in_dim)
        self.sem_dim = self.dim // 2
        self.beh_dim = self.dim - self.sem_dim
        self.W_cort = np.zeros((self.dim, self.dim), dtype=np.float32)
        self.familiarity = np.zeros((self.dim, self.dim), dtype=np.float32)

        rng = np.random.default_rng(seed)
        self._proj = rng.normal(0.0, 1.0 / np.sqrt(self.in_dim), size=(self.in_dim, self.dim)).astype(np.float32)
        self._proj_sem = rng.normal(0.0, 1.0 / np.sqrt(self.in_dim), size=(self.in_dim, self.sem_dim)).astype(np.float32)
        # Ортогональная (QR) проекция 16 плотных поведенческих признаков -> beh_dim (32D), 0 пустых слотов
        q_raw = rng.normal(0.0, 1.0, size=(self.beh_dim, 16)).astype(np.float32)
        q_orth, _ = np.linalg.qr(q_raw)
        self._proj_beh = q_orth.T.astype(np.float32)  # (16, 32)

        # Компактные 16D поведенческие признаки (EMA опыта) по ключам объектов/классов
        self._behav_16: Dict[str, np.ndarray] = {}
        self._behav_hits: Dict[str, int] = {}

        # Буфер дедупликации новизны (Этаж 2 -> сон)
        self._novel_queue: List[dict] = []
        self._dirty: bool = False

        self._conn = conn if conn is not None else sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        if self.db_path != ":memory:":
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except Exception:
                pass
        self._init_schema()
        self.reload_from_db()

    def _init_schema(self):
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cortical_pairs (
                context TEXT NOT NULL,
                label_a TEXT NOT NULL,
                label_b TEXT NOT NULL,
                vec_a BLOB NOT NULL,
                vec_b BLOB NOT NULL,
                outcome REAL NOT NULL,
                strength REAL NOT NULL DEFAULT 1.0,
                hits INTEGER NOT NULL DEFAULT 1,
                updated_ts REAL NOT NULL,
                PRIMARY KEY (context, label_a, label_b)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cortical_policies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                context TEXT NOT NULL,
                policy_text TEXT NOT NULL UNIQUE,
                created_ts REAL NOT NULL
            )
        """)
        self._conn.commit()

    def flush(self) -> None:
        """Сбрасывает накопленные изменения в SQLite (батч-коммит)."""
        if self._conn is not None and self._dirty:
            self._conn.commit()
            self._dirty = False

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32).ravel()
        n = float(np.linalg.norm(arr))
        return (arr / (n + 1e-8)).astype(np.float32)

    def project_512_to_64(self, vec_512: np.ndarray) -> np.ndarray:
        v = np.asarray(vec_512, dtype=np.float32).ravel()
        if v.shape[0] == self.dim:
            out = v.copy()
        elif v.shape[0] == self.in_dim:
            out = v @ self._proj
        else:
            out = np.zeros(self.dim, dtype=np.float32)
            n = min(self.dim, v.shape[0])
            out[:n] = v[:n]
        return self._unit(out)

    def update_behavioral_vec(
        self,
        key: str,
        mass: float = 1.0,
        speed: float = 0.0,
        is_agent: bool = False,
        static_ticks: int = 0,
        props: Optional[np.ndarray] = None,
        ema: float = 0.35,
    ) -> np.ndarray:
        """Обновляет компактный 16D-вектор физического/поведенческого опыта (без пустых слотов)."""
        raw = np.zeros(16, dtype=np.float32)
        raw[0] = float(np.tanh(np.log1p(max(0.0, mass)) / 3.0))
        raw[1] = float(np.tanh(max(0.0, speed) / 3.0))
        raw[2] = 1.0 if is_agent else -1.0
        raw[3] = float(np.tanh(static_ticks / 10.0))
        if props is not None and len(props) > 0:
            p = np.asarray(props, dtype=np.float32).ravel()
            for i in range(min(8, len(p))):
                val = 0.0 if np.isnan(p[i]) else float(p[i])
                raw[4 + i] = float(np.clip(val, -1.0, 1.0))
        # Нелинейные комбинации физических осей
        raw[12] = raw[0] * raw[3]          # тяжёлый + неподвижный
        raw[13] = raw[1] * raw[2]          # быстрый + агент
        raw[14] = (1.0 - raw[3]) * raw[1]  # подвижный пассивный предмет
        raw[15] = raw[0] * raw[1]          # импульс (масса * скорость)

        prev = self._behav_16.get(key)
        vec = raw if prev is None else ((1.0 - ema) * prev + ema * raw)
        self._behav_16[key] = vec.astype(np.float32)
        self._behav_hits[key] = self._behav_hits.get(key, 0) + 1
        return self._behav_16[key]

    def build_hybrid_64(self, key: str, essence_512: np.ndarray) -> np.ndarray:
        """Склеивает 32D семантики + 32D ортогонально развёрнутого поведения (все 64 слота активны)."""
        v = np.asarray(essence_512, dtype=np.float32).ravel()
        if v.shape[0] == self.in_dim:
            sem = v @ self._proj_sem
        else:
            sem = np.zeros(self.sem_dim, dtype=np.float32)
            n = min(self.sem_dim, v.shape[0])
            sem[:n] = v[:n]
        sem = self._unit(sem)

        beh16 = self._behav_16.get(key)
        hits = self._behav_hits.get(key, 0)
        out = np.zeros(self.dim, dtype=np.float32)
        if beh16 is None or hits == 0:
            out[:self.sem_dim] = sem
        else:
            beh_dense = self._unit(beh16 @ self._proj_beh)
            # Вес поведения плавно растёт до 0.78 (все 32 поведенческих + 32 семантических слота плотные, 0 пустых)
            alpha = min(0.78, 0.30 + 0.10 * hits)
            out[:self.sem_dim] = (1.0 - alpha) * sem
            out[self.sem_dim:] = alpha * beh_dense
        return self._unit(out)

    def _update_matrices(
        self,
        va: np.ndarray,
        vb: np.ndarray,
        outcome: float,
        lr: float = 0.65,
        lr_fam: float = 0.35,
        target_fam: float = 1.0,
    ) -> None:
        """
        Widrow-Hoff delta-rule для симметричных билинейных матриц W_cort и familiarity.
        Сохраняет знак outer (без np.abs!), поэтому va @ familiarity @ vb монотонно растёт к 1.0.
        """
        va = self._unit(va)
        vb = self._unit(vb)
        outer = np.outer(va, vb) + np.outer(vb, va)
        denom = 1.0 + float(np.dot(va, vb)) ** 2  # точная норма: va @ (outer / denom) @ vb == 1.0

        cur_w = float(va @ self.W_cort @ vb)
        dw = float(lr) * (float(outcome) - cur_w) / denom
        self.W_cort = np.clip(self.W_cort + dw * outer, -2.0, 2.0)

        cur_fam = float(np.clip(va @ self.familiarity @ vb, 0.0, 1.0))
        df = float(lr_fam) * (float(target_fam) - cur_fam) / denom
        self.familiarity = np.clip(self.familiarity + df * outer, -2.0, 2.0)

    def evaluate(
        self,
        v64_a: np.ndarray,
        v64_b: np.ndarray,
        innate_signal: float = 0.0,
        dist: float = 0.5,
        sigma: float = 1.0,
        surprise: float = 0.0,
    ) -> Dict[str, object]:
        va = self._unit(v64_a)
        vb = self._unit(v64_b)
        gate = float(np.exp(-0.5 * (dist / max(0.1, sigma)) ** 2))
        cort_sig = float(va @ self.W_cort @ vb) * gate
        fam = float(np.clip(va @ self.familiarity @ vb, 0.0, 1.0))
        novelty = 1.0 - fam

        # 1. Врождённый инстинкт неприкосновенен
        if innate_signal >= 0.70:
            action = "FAST_VETO"
        # 2. Физический сюрприз сбрасывает INHIBITED (защита от «вечного бана»)
        elif surprise >= 3.0:
            action = "SURPRISE_OVERRIDE"
        elif cort_sig >= 0.25:
            action = "PROACTIVE_REACTION"
        elif cort_sig <= -0.15:
            action = "INHIBITED"
        elif novelty >= 0.60:
            action = "ATTENTION_SLEEP"
        else:
            action = "ROUTINE"

        return {
            "innate": round(float(innate_signal), 3),
            "cortical": round(cort_sig, 3),
            "familiarity": round(fam, 3),
            "novelty": round(novelty, 3),
            "action": action,
        }

    def _enqueue_novel(
        self,
        label_a: str,
        v64_a: np.ndarray,
        label_b: str,
        v64_b: np.ndarray,
        hazard_flag: bool = False,
        surprise: float = 0.0,
    ) -> dict:
        """Буфер дедупликации Этажа 2: склейка по имени или по косинусу > 0.85 для bp_*."""
        is_unnamed = label_a.startswith("bp_") or label_b.startswith("bp_")
        pair_key = tuple(sorted((label_a, label_b)))

        for card in self._novel_queue:
            if card["hazard_flag"] != hazard_flag:
                continue
            if not is_unnamed and card["pair_key"] == pair_key:
                card["streak"] += 1
                card["max_surprise"] = max(card["max_surprise"], float(surprise))
                return card
            if is_unnamed and card["is_unnamed"]:
                cos_ab = float(np.dot(v64_a, card["va"])) * float(np.dot(v64_b, card["vb"]))
                cos_ba = float(np.dot(v64_a, card["vb"])) * float(np.dot(v64_b, card["va"]))
                if max(cos_ab, cos_ba) > 0.85:
                    card["streak"] += 1
                    card["max_surprise"] = max(card["max_surprise"], float(surprise))
                    return card

        card = {
            "pair_key": pair_key,
            "is_unnamed": is_unnamed,
            "hazard_flag": hazard_flag,
            "va": v64_a.copy(),
            "vb": v64_b.copy(),
            "streak": 1,
            "max_surprise": float(surprise),
        }
        self._novel_queue.append(card)
        if len(self._novel_queue) > 64:
            self._novel_queue.sort(key=lambda c: (c["max_surprise"], c["streak"]), reverse=True)
            self._novel_queue = self._novel_queue[:32]
        return card

    def get_sleep_batch(self, max_items: int = 5, min_streak: int = 3) -> List[dict]:
        """Возвращает топ-карточек для ночного Стратега (устойчивые >=3 тактов или сюрприз >=3.0)."""
        ready = [
            c for c in self._novel_queue
            if c["streak"] >= min_streak or c["max_surprise"] >= 3.0
        ]
        ready.sort(key=lambda c: (c["max_surprise"], c["streak"]), reverse=True)
        return ready[:max_items]

    def route_focus(self, items: List[dict], max_dist: float = 3.5) -> Dict[str, List[dict]]:
        """
        3-полочный маршрутизатор Этажа 1 -> Этажа 2:
          - threat_physics: инстинкт, сильное возбуждение W_cort или физический сюрприз
          - social_utility: живые агенты / социальное взаимодействие
          - novelty_sleep: устойчивая новизна (после буфера дедупликации)
        Парные соседи ищутся по реальным 3D-координатам через spatial_hash / cKDTree (не по индексу!).
        """
        routes: Dict[str, List[dict]] = {
            "threat_physics": [],
            "social_utility": [],
            "novelty_sleep": [],
        }
        n = len(items)
        if n == 0:
            return routes

        skip_pair = [False] * n
        for i, a in enumerate(items):
            lbl_a = str(a.get("label", f"bp_{a.get('bp_id', i)}"))
            surp_a = float(a.get("surprise", 0.0))
            innate_a = float(a.get("innate", 0.0))
            if innate_a >= 0.70 or surp_a >= 3.0:
                routes["threat_physics"].append({"label": lbl_a, "reason": "INSTINCT_OR_SURPRISE", "surprise": surp_a})
                skip_pair[i] = True
                continue
            if bool(a.get("is_agent", False)):
                routes["social_utility"].append({"label": lbl_a, "reason": "AGENT_INTERACTION"})

        if n < 2:
            return routes

        coords = np.array([np.asarray(it["coords"], dtype=np.float32) for it in items], dtype=np.float32)
        pairs = query_pairs_radius(coords, float(max_dist))
        for i, j in pairs.tolist():
            if skip_pair[i] or skip_pair[j]:
                continue
            a, b = items[i], items[j]
            lbl_a = str(a.get("label", f"bp_{a.get('bp_id', i)}"))
            lbl_b = str(b.get("label", f"bp_{b.get('bp_id', j)}"))
            va, vb = a["v64"], b["v64"]
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            ev = self.evaluate(
                va, vb,
                innate_signal=max(float(a.get("innate", 0.0)), float(b.get("innate", 0.0))),
                dist=dist,
                surprise=max(float(a.get("surprise", 0.0)), float(b.get("surprise", 0.0))),
            )
            act = ev["action"]
            if act in ("FAST_VETO", "PROACTIVE_REACTION", "SURPRISE_OVERRIDE"):
                routes["threat_physics"].append({"pair": (lbl_a, lbl_b), "eval": ev})
            elif act == "ATTENTION_SLEEP":
                card = self._enqueue_novel(
                    lbl_a, va, lbl_b, vb,
                    hazard_flag=(bool(a.get("hazard_flag", False)) or bool(b.get("hazard_flag", False))),
                    surprise=max(float(a.get("surprise", 0.0)), float(b.get("surprise", 0.0))),
                )
                if card["streak"] >= 3 or card["max_surprise"] >= 3.0:
                    routes["novelty_sleep"].append({"pair": card["pair_key"], "streak": card["streak"]})
        return routes

    def record_experience(
        self,
        label_a: str,
        v64_a: np.ndarray,
        label_b: str,
        v64_b: np.ndarray,
        outcome: float,
        context: str = "default",
        lr: float = 0.65,
        lr_fam: float = 0.35,
        commit: bool = False,
    ):
        a, b = (label_a, label_b) if label_a <= label_b else (label_b, label_a)
        va, vb = (v64_a, v64_b) if label_a <= label_b else (v64_b, v64_a)
        va = self._unit(va)
        vb = self._unit(vb)

        cur = self._conn.cursor()
        cur.execute(
            "SELECT outcome, hits FROM cortical_pairs WHERE context=? AND label_a=? AND label_b=?",
            (context, a, b),
        )
        row = cur.fetchone()
        now = time.time()
        if row is not None:
            new_out = 0.7 * float(row[0]) + 0.3 * float(outcome)
            hits = int(row[1]) + 1
            cur.execute(
                "UPDATE cortical_pairs SET vec_a=?, vec_b=?, outcome=?, hits=?, updated_ts=? "
                "WHERE context=? AND label_a=? AND label_b=?",
                (va.tobytes(), vb.tobytes(), new_out, hits, now, context, a, b),
            )
        else:
            new_out = float(outcome)
            cur.execute(
                "INSERT INTO cortical_pairs(context, label_a, label_b, vec_a, vec_b, outcome, strength, hits, updated_ts) "
                "VALUES (?, ?, ?, ?, ?, ?, 1.0, 1, ?)",
                (context, a, b, va.tobytes(), vb.tobytes(), new_out, now),
            )
        self._dirty = True
        if commit:
            self.flush()

        # Немедленное онлайн-обновление быстрых матриц коры (Widrow-Hoff delta-rule)
        self._update_matrices(va, vb, outcome=new_out, lr=lr, lr_fam=lr_fam, target_fam=1.0)

    def add_policy(self, policy_text: str, context: str = "default"):
        if not policy_text or not policy_text.strip():
            return
        cur = self._conn.cursor()
        cur.execute(
            "INSERT OR IGNORE INTO cortical_policies(context, policy_text, created_ts) VALUES (?, ?, ?)",
            (context, policy_text.strip(), time.time()),
        )
        self._dirty = True
        self.flush()

    def get_policies(self, context: str = "default") -> List[str]:
        cur = self._conn.cursor()
        cur.execute("SELECT policy_text FROM cortical_policies WHERE context=? ORDER BY id DESC LIMIT 64", (context,))
        return [r[0] for r in cur.fetchall()]

    def reload_from_db(self, context: str = "default", top_k: int = 256) -> int:
        """Восстанавливает W_cort и familiarity из SQLite при старте (0 вызовов LLM)."""
        return self.sleep_homeostasis(context=context, decay=0.0, top_k=top_k)

    def sleep_homeostasis(
        self,
        context: str = "default",
        decay: float = 0.85,
        top_k: int = 256,
        replay_epochs: int = 2,
    ) -> int:
        """
        Синаптический гомеостаз во сне:
        - батч-сброс SQLite (flush),
        - мягкое забывание (decay) + многопроходный delta-rule replay до top_k пар (по умолчанию 256).
        """
        self.flush()
        cur = self._conn.cursor()
        cur.execute(
            "SELECT vec_a, vec_b, outcome, hits FROM cortical_pairs "
            "WHERE context=? ORDER BY hits DESC, updated_ts DESC LIMIT ?",
            (context, int(top_k)),
        )
        rows = cur.fetchall()
        self.W_cort *= float(decay)
        self.familiarity *= float(decay)
        if not rows:
            return 0

        parsed = [
            (
                np.frombuffer(b_a, dtype=np.float32).copy(),
                np.frombuffer(b_b, dtype=np.float32).copy(),
                float(out_val),
                1.0 - (0.65 ** max(1, int(hits))),
            )
            for b_a, b_b, out_val, hits in rows
        ]
        epochs = max(1, int(replay_epochs))
        for _ in range(epochs):
            for va, vb, out_val, target_fam in parsed:
                self._update_matrices(va, vb, outcome=out_val, lr=0.75, lr_fam=0.75, target_fam=target_fam)
        return len(parsed)

    def close(self):
        if self._conn is not None:
            self.flush()
            self._conn.close()
            self._conn = None
