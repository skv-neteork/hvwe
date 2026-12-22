import sqlite3
from hvwe.physics_map import PlacePhysics
from hvwe.callosum_v2 import Callosum, NAVIGATE
from hvwe.hippocampus_map import TopologicalHippocampus


def test_sparse_only_real_deviations_stored():
    pm = PlacePhysics()
    k = pm.key(1, -0.5)
    assert pm.update(k, "mu", 0.05, 0.02, n=12)               # масло: значимое отклонение -> запись
    assert not pm.update(pm.key(1, 0.5), "mu", 0.31, 0.03)     # как по умолчанию -> записи нет
    assert not pm.update(pm.key(1, 0.7), "mu", 0.40, 0.20)     # отклонение в пределах неопределённости -> записи нет
    assert pm.n_cells == 1 and pm.lookup(pm.key(1, 0.5), "mu") == 0.30
    assert not pm.update(k, "mu", 0.29, 0.02) and pm.n_cells == 0      # физика вернулась к умолчанию -> запись удаляется


def test_place_anchored_recall_and_route_preload_and_persistence():
    db = sqlite3.connect(":memory:")
    pm = PlacePhysics(db)
    pm.update(pm.key(1, -0.5), "mu", 0.05, 0.02, n=10)         # в месте 1 скользко
    pm.update(pm.key(3, 0.1), "e", 0.60, 0.10, n=5)            # в месте 3 упругий борт
    pm.save()
    pm2 = PlacePhysics(db)                                     # «после перезапуска»: возвращаемся и вспоминаем
    assert pm2.n_cells == 2 and pm2.lookup(pm2.key(1, -0.5), "mu") == 0.05
    hip = TopologicalHippocampus()
    hip.adj_graph = {1: {2}, 2: {1, 3}, 3: {2}}
    cc = Callosum(hippocampus=hip, physics_map=pm2)
    r = cc.apply_down({"type": NAVIGATE, "from": 1, "to": 3, "radius": 1})
    assert r["route"] == [1, 2, 3] and set(r["physics"]) == {1, 3}   # место 2 — просто коробочка, записи нет
    assert pm2.recall(2) == {}



def test_adaptive_detail_by_risk_and_salience():
    pm = PlacePhysics(recheck_ticks=64)
    edge, boring = (0.95, 0.0), (-0.5, 0.0)
    assert pm.mark(1, *edge, risk=0.95) == 3                  # край стола: самая мелкая клетка
    assert pm.mark(1, 0.1, 0.0, salience=0.65) == 2           # важное место: средняя детализация
    assert pm.key(1, *edge)[1] == 3 and pm.key(1, *boring)[1] == 0
    assert pm.cell_size(pm.key(1, *edge)) == 0.2 / 8 and pm.cell_size(pm.key(1, *boring)) == 0.2
    assert pm.priority(1, *edge) > pm.priority(1, 0.1, 0.0) > pm.priority(1, *boring) == 0.0
    assert pm.ranked([(1, *boring), (1, *edge)])[0] == (1, *edge)     # опасное считается первым
    ticks = lambda x: sum(pm.due(1, x, 0.0, t) for t in range(256))
    assert ticks(0.95) > 4 * ticks(-0.5)                     # опасное перепроверяется заметно чаще скучного
    pm.update(pm.key(1, -0.5), "mu", 0.05, 0.02)             # скучное остаётся одной грубой коробкой
    pm2 = PlacePhysics()
    k0 = pm2.key(1, 0.95)
    pm2.update(k0, "mu", 0.04, 0.02)
    pm2.mark(1, 0.95, 0.0, risk=1.0)                          # повышение уровня: грубая запись остаётся валидной для мелких клеток
    assert pm2.n_cells == 1 and pm2.lookup(pm2.key(1, 0.95), "mu") == 0.04 and pm2.key(1, 0.95)[1] == 3
