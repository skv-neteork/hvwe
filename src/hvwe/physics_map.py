"""physics_map — РАЗРЕЖЕННЫЙ и АДАПТИВНЫЙ слой физики места, привязанный к местам/чанкам hippocampus_map.
Разреженность: запись есть только там, где опыт/SPRT показал реальное отклонение от физики по умолчанию; остальное — «коробочки»
с законами по умолчанию и без записи. Свойства самого предмета (смещение центра масс) здесь не хранятся: они привязаны к ID объекта.
Адаптивность: важные (salience/цель) и опасные (risk: край стола, перекрёсток со светофором) места получают более мелкую клетку
(квадродерево: уровень L делит базовую клетку на 4^L), более частую перепроверку и более высокий приоритет прогноза; скучное остаётся грубым.
Ключ: (space_id, уровень, ix, iz)."""
from __future__ import annotations
import sqlite3
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULTS = {"mu": 0.30, "e": 0.20}
MIN_ABS = {"mu": 0.06, "e": 0.15}      # меньше этого отклонением не считается
LEVEL_AT = (0.3, 0.6, 0.85)            # пороги приоритета для уровней 1, 2, 3
Key = Tuple[int, int, int, int]
Base = Tuple[int, int, int]


class PlacePhysics:
    def __init__(self, db: Optional[sqlite3.Connection] = None, cell_m: float = 0.2, defaults: Optional[dict] = None,
                 recheck_ticks: int = 64):
        self.cell_m, self.defaults, self.recheck_ticks = float(cell_m), dict(defaults or DEFAULTS), int(recheck_ticks)
        self.cells: Dict[Key, Dict[str, dict]] = {}     # key -> {prop: {"mean","std","n"}}
        self.focus: Dict[Base, Tuple[int, float]] = {}  # базовая клетка -> (уровень, приоритет)
        self.last_check: Dict[Base, int] = {}
        self.db = db
        if db is not None:
            db.execute("CREATE TABLE IF NOT EXISTS place_physics2 (space_id INT, lvl INT, ix INT, iz INT, prop TEXT, mean REAL, std REAL, n REAL,"
                       " PRIMARY KEY (space_id, lvl, ix, iz, prop))")
            db.execute("CREATE TABLE IF NOT EXISTS place_focus (space_id INT, ix INT, iz INT, lvl INT, prio REAL, PRIMARY KEY (space_id, ix, iz))")
            for s, lv, ix, iz, p, m, sd, n in db.execute("SELECT * FROM place_physics2"):
                self.cells.setdefault((s, lv, ix, iz), {})[p] = {"mean": m, "std": sd, "n": n}
            for s, ix, iz, lv, pr in db.execute("SELECT * FROM place_focus"):
                self.focus[(s, ix, iz)] = (lv, pr)

    # ---- геометрия
    def base(self, space_id: int, x: float, z: float = 0.0) -> Base:
        return int(space_id), int(x // self.cell_m), int(z // self.cell_m)

    def key(self, space_id: int, x: float, z: float = 0.0) -> Key:
        lv = self.focus.get(self.base(space_id, x, z), (0, 0.0))[0]
        size = self.cell_m / (2 ** lv)
        return int(space_id), lv, int(x // size), int(z // size)

    def cell_size(self, key: Key) -> float:
        return self.cell_m / (2 ** key[1])

    def _base_of(self, key: Key) -> Base:
        k = 2 ** key[1]
        return key[0], key[2] // k, key[3] // k

    # ---- адаптивная детализация по риску/важности
    def mark(self, space_id: int, x: float, z: float = 0.0, risk: float = 0.0, salience: float = 0.0) -> int:
        """Задать важность/опасность места (0..1). Возвращает уровень. Старые грубые записи остаются валидными для дочерних клеток (поиск вверх по дереву)."""
        b = self.base(space_id, x, z)
        prio = max(0.0, min(1.0, max(float(risk), float(salience))))
        lv = sum(prio >= t for t in LEVEL_AT)
        old_lv, old_pr = self.focus.get(b, (0, 0.0))
        if lv > 0 or b in self.focus:
            self.focus[b] = (max(lv, old_lv), max(prio, old_pr))
        return self.focus.get(b, (0, 0.0))[0]

    def priority(self, space_id: int, x: float, z: float = 0.0) -> float:
        """Приоритет прогноза в этом месте: выше у опасных/важных."""
        return self.focus.get(self.base(space_id, x, z), (0, 0.0))[1]

    def due(self, space_id: int, x: float, z: float, tick: int) -> bool:
        """Пора ли перепроверить место: период делится на 2^уровень (уровень 3 — в 8 раз чаще грубого)."""
        b = self.base(space_id, x, z)
        lv = self.focus.get(b, (0, 0.0))[0]
        if tick - self.last_check.get(b, -10**9) >= max(1, self.recheck_ticks // (2 ** lv)):
            self.last_check[b] = tick
            return True
        return False

    def ranked(self, places: Iterable[Tuple[int, float, float]]) -> List[Tuple[int, float, float]]:
        """Порядок обработки прогнозов: по убыванию приоритета."""
        return sorted(places, key=lambda p: -self.priority(*p))

    # ---- автоматический вывод важности/риска из накопленного опыта (без ручной разметки)
    def register_fall(self, space_id: int, x: float, z: float = 0.0):
        """Наблюдалось падение/срыв в этом месте: максимальный риск (край, обрыв)."""
        self.mark(space_id, x, z, risk=1.0)

    def auto_mark(self, space_id: int) -> int:
        """Из поправок физики: чем сильнее отклонение, тем выше важность; скользкое (меньше умолчания) ещё и опасно. Возвращает число размеченных мест."""
        n = 0
        for key, d in list(self.cells.items()):
            if key[0] != space_id or "mu" not in d and "e" not in d:
                continue
            x = (key[2] + 0.5) * self.cell_size(key)
            z = (key[3] + 0.5) * self.cell_size(key)
            sal = max(abs(v["mean"] - self.defaults[p]) / self.defaults[p] for p, v in d.items())
            slip = (self.defaults["mu"] - d["mu"]["mean"]) / self.defaults["mu"] if "mu" in d else 0.0
            self.mark(space_id, x, z, risk=max(0.0, slip) * 0.95, salience=min(1.0, sal) * 0.9)
            n += 1
        return n

    # ---- разреженные поправки физики
    def deviates(self, prop: str, mean: float, std: float) -> bool:
        d = abs(mean - self.defaults[prop])
        return d > max(2.0 * std, MIN_ABS[prop], 0.3 * self.defaults[prop] if prop == "mu" else 0.0)

    def update(self, key: Key, prop: str, mean: float, std: float, n: float = 1.0) -> bool:
        """Записать поправку, ТОЛЬКО если отклонение значимо; иначе удалить старую запись. True = запись есть."""
        if self.deviates(prop, mean, std):
            self.cells.setdefault(key, {})[prop] = {"mean": float(mean), "std": float(std), "n": float(n)}
            return True
        c = self.cells.get(key)
        if c and prop in c:
            del c[prop]
            if not c:
                del self.cells[key]
        return False

    def lookup(self, key: Key, prop: str) -> float:
        """Значение в клетке; если мелкой записи нет — берётся запись родительской (более грубой) клетки; иначе умолчание."""
        s, lv, ix, iz = key
        while True:
            v = self.cells.get((s, lv, ix, iz), {}).get(prop)
            if v is not None:
                return v["mean"]
            if lv == 0:
                return self.defaults[prop]
            lv, ix, iz = lv - 1, ix // 2, iz // 2

    def recall(self, space_id: int) -> Dict[Key, Dict[str, dict]]:
        return {k: v for k, v in self.cells.items() if k[0] == int(space_id)}

    def preload(self, route: Iterable[int]) -> Dict[int, Dict[Key, Dict[str, dict]]]:
        """Поправки всех мест маршрута (подгружаются вместе с чанками hippocampus_map). Места без записей не попадают."""
        out = {}
        for s in route:
            r = self.recall(s)
            if r:
                out[int(s)] = r
        return out

    @property
    def n_base_cells(self) -> int:
        """Сколько разных базовых (грубых) клеток имеют записи — честная мера разреженности при любой детализации."""
        return len({self._base_of(k) for k in self.cells})

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    def save(self):
        if self.db is None:
            return
        self.db.execute("DELETE FROM place_physics2")
        self.db.execute("DELETE FROM place_focus")
        self.db.executemany("INSERT INTO place_physics2 VALUES (?,?,?,?,?,?,?,?)",
                            [(k[0], k[1], k[2], k[3], p, v["mean"], v["std"], v["n"]) for k, d in self.cells.items() for p, v in d.items()])
        self.db.executemany("INSERT INTO place_focus VALUES (?,?,?,?,?)", [(b[0], b[1], b[2], lv, pr) for b, (lv, pr) in self.focus.items()])
        self.db.commit()
