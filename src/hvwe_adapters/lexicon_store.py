from typing import Optional
import re
import json
import sqlite3
import numpy as np


class ExternalMemoryHook:
    """Интерфейс подключения внешней символьно-векторной памяти (например, SKV) к TextBridge."""
    def store_fact(self, tag: str, payload: dict) -> bool:
        return True

    def recall_facts(self, query: str, limit: int = 5) -> list:
        return list()


class LexiconStore:
    """
    Модуль 1 декомпозиции TextBridge:
    Хранит внешний словарь имён/алиасов, связку (имя <-> external_ref <-> instance_id)
    и переводит текстовые концепты в единое векторное поле ядра.
    """

    SOURCE_TYPE_ID = 77

    def __init__(self, core, lexicon_path: str = ":memory:", space_id: int = 1,
                 essence_dim: int = 64, text_encoder=None):
        self.core = core
        self.space_id = space_id
        self.essence_dim = essence_dim
        self.text_encoder = text_encoder

        self.db = sqlite3.connect(lexicon_path, timeout=30.0)
        self.pulse_seq = 1000
        self.timestamp = 1_000_000

        self.name_to_ref = {}
        self.ref_to_name = {}
        self.name_to_id = {}
        self.id_to_name = {}
        self.alias_to_name = {}
        self.essence_by_name = {}
        self.next_external_ref = 1000

        self._init_db()
        self._load_lexicon()

    def _norm(self, text: str) -> str:
        text = text.lower().replace("ё", "е")
        text = re.sub(r"[^0-9a-zа-яё\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _init_db(self):
        cur = self.db.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS lexicon (
                name TEXT PRIMARY KEY,
                external_ref INTEGER UNIQUE,
                instance_id INTEGER,
                blueprint_id INTEGER,
                space_id INTEGER,
                essence_json TEXT
            );
        """)
        self.db.commit()

    def _load_lexicon(self):
        cur = self.db.cursor()
        for name, external_ref, instance_id, blueprint_id, essence_json in cur.execute(
            "SELECT name, external_ref, instance_id, blueprint_id, essence_json FROM lexicon"
        ):
            self.name_to_ref[name] = external_ref
            self.ref_to_name[external_ref] = name
            if instance_id is not None:
                self.name_to_id[name] = instance_id
                self.id_to_name[instance_id] = name
            if essence_json:
                self.essence_by_name[name] = np.array(json.loads(essence_json), dtype=np.float32)
        row = cur.execute("SELECT COALESCE(MAX(external_ref), 999) FROM lexicon").fetchone()
        self.next_external_ref = int(row[0]) + 1

    def add_alias(self, alias: str, canonical_name: str):
        alias = self._norm(alias)
        canonical_name = self._norm(canonical_name)
        if alias and canonical_name:
            self.alias_to_name[alias] = canonical_name

    def get_instance_id(self, name: str):
        return self.name_to_id.get(self._norm(name))

    def get_name(self, instance_id: int) -> str:
        return self.id_to_name.get(instance_id, f"объект #{instance_id}")

    @staticmethod
    def _contains_phrase(text: str, phrase: str) -> bool:
        if not phrase:
            return False
        return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None

    def _find_best_known_name(self, text: str):
        best_canonical = None
        best_len = -1
        for name in self.name_to_id.keys():
            if self._contains_phrase(text, name) and len(name) > best_len:
                best_canonical, best_len = name, len(name)
        for alias, canonical in self.alias_to_name.items():
            if canonical in self.name_to_id and self._contains_phrase(text, alias) and len(alias) > best_len:
                best_canonical, best_len = canonical, len(alias)
        return best_canonical

    def _get_or_create_ref(self, name: str, blueprint_id: Optional[int] = None) -> int:
        name = self._norm(name)
        if name in self.name_to_ref:
            return self.name_to_ref[name]
        ref = self.next_external_ref
        self.next_external_ref += 1
        self.name_to_ref[name] = ref
        self.ref_to_name[ref] = name
        self.db.execute(
            """
            INSERT OR REPLACE INTO lexicon
            (name, external_ref, instance_id, blueprint_id, space_id, essence_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, ref, None, blueprint_id, self.space_id, None),
        )
        self.db.commit()
        return ref

    def _store_essence(self, name: str, essence: np.ndarray):
        name = self._norm(name)
        self.essence_by_name[name] = essence
        self.db.execute("UPDATE lexicon SET essence_json=? WHERE name=?", (json.dumps(essence.tolist()), name))
        self.db.commit()

    def _get_or_create_essence(self, name: str, blueprint_id: Optional[int], external_ref: int) -> np.ndarray:
        name = self._norm(name)
        if name in self.essence_by_name:
            return self.essence_by_name[name]

        if blueprint_id is not None and blueprint_id in self.core.blueprints:
            base = self.core.blueprints[blueprint_id].essence_anchor.astype(np.float32).copy()
            dim = len(base)
        elif self.text_encoder is not None:
            base = self.text_encoder(name).astype(np.float32)
            dim = len(base)
        else:
            dim = self.essence_dim
            base = np.zeros(dim, dtype=np.float32)
            base[external_ref % dim] = 1.0

        rng = np.random.default_rng(external_ref)
        noise_scale = 0.015 if self.text_encoder is not None else 0.12
        noise = rng.normal(loc=0.0, scale=noise_scale, size=dim).astype(np.float32)
        vec = base + noise
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vec = vec.astype(np.float32)
        self._store_essence(name, vec)
        return vec

    def bind_instance(self, name: str, instance_id: int, blueprint_id: Optional[int] = None):
        name = self._norm(name)
        external_ref = self._get_or_create_ref(name, blueprint_id)
        self.name_to_id[name] = instance_id
        self.id_to_name[instance_id] = name
        self.core.ext_refs[(self.SOURCE_TYPE_ID, external_ref)] = instance_id
        if not getattr(self.core, "is_replay", False) and getattr(self.core, "db", None) is not None:
            self.core.db.execute(
                "INSERT OR REPLACE INTO ext_refs VALUES (?, ?, ?)",
                (self.SOURCE_TYPE_ID, external_ref, instance_id),
            )
            self.core.db.commit()

        essence_json = json.dumps(self.essence_by_name[name].tolist()) if name in self.essence_by_name else None
        self.db.execute(
            """
            UPDATE lexicon
            SET instance_id=?, blueprint_id=?, essence_json=COALESCE(?, essence_json)
            WHERE name=?
            """,
            (instance_id, blueprint_id, essence_json, name),
        )
        self.db.commit()

    def _unbind_instance(self, name: str, instance_id: int):
        name = self._norm(name)
        self.name_to_id.pop(name, None)
        self.id_to_name.pop(instance_id, None)
        self.db.execute("UPDATE lexicon SET instance_id=NULL WHERE name=?", (name,))
        self.db.commit()

    def resolve_concept_vector(self, concept: str, cross_modal_tau: float = 0.23) -> np.ndarray:
        norm_c = self._norm(concept)
        known = self._find_best_known_name(norm_c)
        if known and known in self.essence_by_name:
            v = self.essence_by_name[known]
            return (v / (np.linalg.norm(v) + 1e-6)).astype(np.float32)

        if self.text_encoder is not None:
            t_vec = self.text_encoder(concept).astype(np.float32)
            t_vec = t_vec / (np.linalg.norm(t_vec) + 1e-6)
            best_vis, best_sim = None, cross_modal_tau
            for inst in self.core.instances.values():
                if len(inst.essence) != len(t_vec):
                    continue
                iv = inst.essence / (np.linalg.norm(inst.essence) + 1e-6)
                sim = float(np.dot(t_vec, iv))
                if sim > best_sim:
                    best_sim, best_vis = sim, iv
            return best_vis.copy() if best_vis is not None else t_vec

        return self._get_or_create_essence(norm_c, None, self._get_or_create_ref(norm_c))

    def _resolve_arg_to_vec_and_id(self, arg) -> tuple:
        if isinstance(arg, int):
            inst = self.core.instances.get(arg)
            if inst is None:
                return None, arg
            v = inst.essence / (np.linalg.norm(inst.essence) + 1e-6)
            return v.astype(np.float32), arg
        iid = self.get_instance_id(str(arg))
        vec = self.resolve_concept_vector(str(arg))
        return vec, iid
