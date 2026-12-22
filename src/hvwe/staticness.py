"""
Обучаемая подвижность: класс (опыт между видео) -> экземпляр (этот объект сейчас). Три уровня:
  статика (якорь) / пассив (движется только если толкнуть) / агент (движется сам; inst.is_agent, SocialProfile.max_speed).

Класс: Beta(alpha=«не двигается», beta=«двигается») + SPRT (HypothesisEvidence из bayes_laws), хранится в SQLite.
Начальные псевдосчёты берутся (по приоритету): сохранённый опыт > карточка Коры (L1: Blueprint.static_prob, масштаб по доверию
к LLM) > врождённая таблица INNATE (грубые «задатки», разной силы) > нейтрально Beta(1,1).
Экземпляр: логит «статичен» стартует от априора класса и обновляется онлайн (остаточная скорость после компенсации
собственного движения; сравнение прогнозов «стоит» и «движется»). Свидетельство экземпляра медленно обновляет класс.
Якорь = экземпляр с логитом >= SPRT_UP.
"""
import json
import math
import sqlite3
from .world_history import enable_wal
from typing import Dict, Optional

import numpy as np

from .bayes_laws import HypothesisEvidence

SPRT_UP, SPRT_LOW = 2.2, -1.6      # те же пороги, что у HypothesisEvidence (атрибуты slots-класса недоступны на уровне класса)

# (псевдосчёт «статичен», псевдосчёт «двигается», вид, типичная скорость м/с, опасность)
_STRONG, _MED, _WEAK = (30.0, 1.5), (10.0, 2.0), (4.0, 2.0)
INNATE: Dict[str, tuple] = {}


def _reg(names, counts, kind, speed, danger):
    for n in names.split(","):
        INNATE[n.strip()] = (counts[0], counts[1], kind, speed, danger)


_reg("terrain,hill,ground,mountain,building,house,wall,road marking,road markings,crosswalk,road,sidewalk,bridge,"
     "рельеф,холм,земля,здание,дом,стена,разметка,дорога,тротуар,мост", _STRONG, "static", 0.0, 0.0)
_reg("tree,tree trunk,pole,lamp post,street light,traffic light,sign,stop sign,fire hydrant,parking meter,fence,potted plant,"
     "дерево,ствол,столб,фонарь,светофор,знак,гидрант,забор", _MED, "static", 0.0, 0.05)
_reg("bench,trash can,trash bin,bin,chair,dining table,table,couch,скамейка,скамья,урна,стул,стол,диван", _WEAK, "static", 0.0, 0.05)
_reg("person,человек,люди", (1.5, 30.0), "agent", 1.4, 0.5)
_reg("dog,cat,horse,cow,sheep,bird,animal,собака,кошка,лошадь,корова,овца,птица", (1.5, 20.0), "agent", 2.0, 0.4)
_reg("bicycle,motorcycle,scooter,велосипед,мотоцикл,самокат", (2.0, 12.0), "agent", 5.0, 0.7)
_reg("car,truck,bus,автомобиль,машина,грузовик,автобус", (3.0, 10.0), "agent", 8.0, 0.9)    # машины паркуются: средний априор
_reg("ball,sports ball,bottle,cup,umbrella,backpack,handbag,suitcase,мяч,бутылка,кружка,зонт,рюкзак,сумка", (2.0, 6.0), "passive", 0.5, 0.1)


# a13: физика класса — (макс. скорость м/с, макс. ускорение м/с²). Совпадение вне радиуса vmax·dt + 3σ невозможно (ошибка глаз).
PHYS_MAX: Dict[str, tuple] = {}
for _n, _v in (("person,человек,люди", (9.0, 8.0)), ("dog,cat,animal,собака,кошка", (15.0, 10.0)),
               ("horse,cow,sheep,лошадь,корова,овца", (15.0, 6.0)), ("bird,птица", (25.0, 20.0)),
               ("bicycle,scooter,велосипед,самокат", (15.0, 4.0)), ("motorcycle,мотоцикл", (40.0, 8.0)),
               ("car,truck,bus,автомобиль,машина,грузовик,автобус", (40.0, 8.0)),
               ("ball,sports ball,basketball,мяч", (20.0, 60.0)),
               ("bottle,cup,umbrella,backpack,handbag,suitcase,бутылка,кружка,зонт,рюкзак,сумка", (12.0, 20.0)),
               ("bench,chair,table,dining table,couch,trash can,скамейка,стул,стол,диван,урна", (0.5, 1.0)),
               ("basketball hoop,hoop,door,building,house,wall,tree,pole,дерево,столб,дом,стена,дверь", (0.05, 0.1))):
    for _k in _n.split(","):
        PHYS_MAX[_k.strip()] = _v


def phys_max(label: Optional[str]) -> Optional[tuple]:
    """(vmax, amax) по метке (точное совпадение, затем самое длинное вхождение); None — физика класса неизвестна (не режем)."""
    lb = (label or "").lower().strip()
    if not lb:
        return None
    if lb in PHYS_MAX:
        return PHYS_MAX[lb]
    key = next((k for k in sorted(PHYS_MAX, key=len, reverse=True) if k in lb), None)
    return None if key is None else PHYS_MAX[key]


def innate_spec(label: Optional[str]) -> Optional[dict]:
    """Врождённая карточка по метке (точное совпадение, затем самое длинное вхождение ключа); None, если метка неизвестна."""
    lb = (label or "").lower().strip()
    if not lb:
        return None
    key = lb if lb in INNATE else next((k for k in sorted(INNATE, key=len, reverse=True) if k in lb), None)
    if key is None:
        return None
    a, b, kind, sp, dg = INNATE[key]
    return {"alpha": a, "beta": b, "kind": kind, "static_prob": a / (a + b), "typical_speed_mps": sp, "danger": dg,
            "is_agent": kind == "agent"}


def speed_llr(vx: float, vz: float, sigma_v: float, sigma_move: float = 0.8) -> float:
    """ln p(v|статичен) - ln p(v|движется): шум оценки скорости против широкого распределения скоростей."""
    s2 = vx * vx + vz * vz
    a = max(0.2, sigma_v) ** 2
    b = sigma_move ** 2 + a
    return math.log(b / a) - 0.5 * s2 * (1.0 / a - 1.0 / b)


class StaticnessModel:
    """Классовые апостериоры подвижности по метке + карточки (скорость, опасность, вид). Персистентны (SQLite)."""

    def __init__(self, path: Optional[str] = None):
        self.cls: Dict[str, HypothesisEvidence] = {}
        self.src: Dict[str, str] = {}          # neutral | innate | llm | loaded
        self.data_llr: Dict[str, float] = {}   # накопленное свидетельство опыта (без априора)
        self.props: Dict[str, dict] = {}       # typical_speed_mps, danger, kind
        self.reviewed: set = set()
        self.path, self.db = path, None
        if path:
            self.db = sqlite3.connect(path, timeout=30.0)
            enable_wal(self.db)
            self.db.execute("CREATE TABLE IF NOT EXISTS static_classes (label TEXT PRIMARY KEY, alpha REAL, beta REAL, llr REAL,"
                            " conf INTEGER, miss INTEGER, data_llr REAL, src TEXT, props TEXT, reviewed INTEGER)")
            for lb, a, b, llr, cf, ms, dl, src, pr, rv in self.db.execute("SELECT * FROM static_classes"):
                ev = HypothesisEvidence(alpha=a, beta=b, llr=llr, opportunity_misses=ms, confirmations=cf)
                self.cls[lb], self.data_llr[lb], self.props[lb] = ev, dl, json.loads(pr or "{}")
                self.src[lb] = "loaded" if abs(dl) > 1e-9 or src == "loaded" else src
                if rv:
                    self.reviewed.add(lb)

    def save(self):
        if self.db is None:
            return
        for lb, ev in self.cls.items():
            self.db.execute("INSERT OR REPLACE INTO static_classes VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (lb, ev.alpha, ev.beta, ev.llr, ev.confirmations, ev.opportunity_misses, self.data_llr.get(lb, 0.0),
                             self.src.get(lb, "neutral"), json.dumps(self.props.get(lb, {})), int(lb in self.reviewed)))
        self.db.commit()

    def ensure(self, label: str) -> HypothesisEvidence:
        ev = self.cls.get(label)
        if ev is None:
            sp = innate_spec(label)
            if sp is not None:
                ev, self.src[label] = HypothesisEvidence(alpha=sp["alpha"], beta=sp["beta"]), "innate"
                self.props[label] = {"typical_speed_mps": sp["typical_speed_mps"], "danger": sp["danger"], "kind": sp["kind"]}
            else:
                ev, self.src[label] = HypothesisEvidence(), "neutral"
            self.cls[label], self.data_llr[label] = ev, 0.0
        return ev

    def set_llm_prior(self, label: str, static_prob: float, trust: float = 0.5, props: Optional[dict] = None) -> bool:
        """Карточка Коры (blueprint.static_prob). Сила априора ~ уверенность ответа и доверие к LLM; опыт не перезаписывается."""
        self.ensure(label)
        if props:
            self.props.setdefault(label, {}).update({k: v for k, v in props.items() if v is not None})
        if self.src[label] in ("loaded", "llm"):
            return False
        p = float(np.clip(static_prob, 0.0, 1.0))
        strength = 20.0 * (0.3 + 0.7 * abs(2 * p - 1.0)) * float(np.clip(2.0 * trust, 0.5, 1.5))
        ev = self.cls[label]
        ev.alpha, ev.beta, self.src[label] = max(1.0, p * strength), max(1.0, (1 - p) * strength), "llm"
        return True

    def sync_from_cortex(self, cortex, trust: float = 1.0) -> int:
        """Забрать карточки Коры (CortexAgentLoop.identified_labels) для меток видимых объектов."""
        n = 0
        try:
            from hvwe_adapters.scene_reporter import clean_concept_label
        except Exception:
            clean_concept_label = lambda s: s.lower()
        for lb in list(self.cls):
            spec = getattr(cortex, "identified_labels", {}).get(clean_concept_label(lb))
            if spec and spec.get("static_prob") is not None:
                kind = "agent" if spec.get("is_agent") else ("static" if float(spec["static_prob"]) >= 0.8 else "passive")
                n += self.set_llm_prior(lb, float(spec["static_prob"]), trust, {
                    "typical_speed_mps": spec.get("typical_speed_mps"), "danger": spec.get("danger"), "kind": kind})
        return n

    def logodds(self, label: str) -> float:
        ev = self.ensure(label)
        return float(np.clip(math.log(ev.alpha / ev.beta), -4.0, 4.0))

    def kind(self, label: str) -> str:
        self.ensure(label)
        k = self.props.get(label, {}).get("kind")
        return k or ("static" if self.cls[label].posterior_mean >= 0.8 else "passive")

    def speed_cap(self, label: str) -> Optional[float]:
        sp = self.props.get(label, {}).get("typical_speed_mps")
        return None if sp is None else 2.5 * float(sp) + 0.5

    def danger(self, label: str, default: float = 0.5) -> float:
        d = self.props.get(label, {}).get("danger")
        return default if d is None else float(d)

    def observe_class(self, label: str, lr: float, w: float = 0.05):
        """Свидетельство экземпляра -> класс, медленно (w мало; априор в свидетельство не входит)."""
        ev = self.ensure(label)
        lr = float(np.clip(lr, -3.0, 3.0))
        self.data_llr[label] = self.data_llr.get(label, 0.0) + w * lr
        if lr >= 1.0:
            ev.observe_support(w)
        elif lr <= -1.0:
            ev.observe_opportunity_miss(w)

    def review(self, foresight=None) -> list:
        """Опыт подтвердил/опроверг карточку LLM: обновить доверие (foresight.oracle_trust); при опровержении ослабить априор."""
        out = []
        for lb, src in list(self.src.items()):
            dl = self.data_llr.get(lb, 0.0)
            if src != "llm" or lb in self.reviewed or abs(dl) < 2.2:
                continue
            ev = self.cls[lb]
            ok = (dl > 0) == (ev.posterior_mean > 0.5)
            self.reviewed.add(lb)
            if foresight is not None:
                foresight.oracle_trust = min(1.0, round(foresight.oracle_trust + 0.08, 3)) if ok else round(foresight.oracle_trust * 0.6, 3)
            if not ok:
                ev.alpha, ev.beta = max(1.0, ev.alpha * 0.3), max(1.0, ev.beta * 0.3)
            out.append({"label": lb, "llm_confirmed": ok, "data_llr": round(dl, 2)})
        return out

    def report(self) -> list:
        rows = []
        for lb, ev in self.cls.items():
            rows.append({"label": lb, "p_static": round(ev.posterior_mean, 3), "alpha": round(ev.alpha, 1), "beta": round(ev.beta, 1),
                         "source": self.src.get(lb), "data_llr": round(self.data_llr.get(lb, 0.0), 2), "kind": self.kind(lb),
                         "sprt": "static" if ev.llr >= SPRT_UP else ("movable" if ev.llr <= SPRT_LOW else "undecided")})
        return sorted(rows, key=lambda r: -abs(r["data_llr"]))
