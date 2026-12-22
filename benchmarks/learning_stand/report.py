"""results.jsonl -> learning_curves.png + results.md (числа считаются из данных, ничего не вписано руками)."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = [json.loads(l) for l in open(HERE / "results.jsonl")]
ARMS = sorted({r["arm"] for r in R})
LAB = {"1_default_sim": "1 симулятор по умолчанию", "2_hvwe_alone": "2 HVWE один", "3_hvwe_plus_llm": "3 HVWE + LLM (stub)", "4_sim_sysid": "4 симулятор + sysID"}
NS = len({r["seed"] for r in R}); NE = max(r["ep"] for r in R) + 1


def sel(arm, kind=None, lo=0, hi=10**9):
    return [r for r in R if r["arm"] == arm and (kind is None or r["kind"] == kind) and lo <= r["ep"] < hi]


def m(rs, k):
    return float(np.mean([r[k] for r in rs])) if rs else float("nan")


def se(rs, k):
    return float(np.std([r[k] for r in rs]) / np.sqrt(len(rs))) if len(rs) > 1 else float("nan")


bins = list(range(0, NE, 5))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for a in ARMS:
    for j, (kind, k, t) in enumerate([("push", "e1", "Толчки: ошибка прогноза на 1 с, м"), ("place", "e3", "Постановки у края: ошибка на 3 с, м"), (None, "e3", "Все эпизоды: ошибка на 3 с, м")]):
        ys = [m(sel(a, kind, b, b + 5), k) for b in bins]
        ax[j].plot([b + 2.5 for b in bins], ys, marker="o", label=LAB.get(a, a))
        ax[j].set_title(t); ax[j].set_xlabel("эпизод"); ax[j].grid(alpha=.3)
ax[0].legend(fontsize=8)
fig.suptitle(f"HVWE v7.7.0a1: стенд скрытой физики, {NS} сидов x {NE} эпизодов (среднее по блокам по 5)")
plt.tight_layout(); plt.savefig(HERE / "learning_curves.png", dpi=110)

rng = [(0, 10), (10, 25), (25, NE)]
L = [f"# Результаты стенда самообучения (сидов: {NS}, эпизодов: {NE}, {len(R)//len(ARMS)//NS*0 + NS*NE} на руку)\n",
     "Скрытая реальность — PyBullet; HVWE видит только шумные позиции/скорости (σ_pos=2 мм, σ_vel=0.03 м/с, 30 Гц). Ошибка — евклидово расстояние до истинного положения центра куба. ±SE по эпизодам.\n"]
L.append("## Ошибка прогноза, м (средняя) по блокам эпизодов\n\n| рука | толчки e1 (1 с): эп.1-10 | 11-25 | 26-%d | постановки e3 (3 с): 1-10 | 11-25 | 26-%d | все e250 (0.27 с) | все e3 |\n|---|---|---|---|---|---|---|---|---|" % (NE, NE))
for a in ARMS:
    p = [f"{m(sel(a,'push',lo,hi),'e1'):.3f}±{se(sel(a,'push',lo,hi),'e1'):.3f}" for lo, hi in rng]
    q = [f"{m(sel(a,'place',lo,hi),'e3'):.3f}±{se(sel(a,'place',lo,hi),'e3'):.3f}" for lo, hi in rng]
    L.append(f"| {LAB.get(a,a)} | " + " | ".join(p) + " | " + " | ".join(q) + f" | {m(sel(a),'e250'):.3f} | {m(sel(a),'e3'):.3f} |")
L.append("\n## Предсказание падения у края (постановки), доля верных\n\n| рука | эп.1-10 | 11-25 | 26-%d |\n|---|---|---|---|" % NE)
for a in ARMS:
    acc = [np.mean([r["fell"] == r["pred_fell"] for r in sel(a, "place", lo, hi)]) for lo, hi in rng]
    L.append(f"| {LAB.get(a,a)} | " + " | ".join(f"{x:.2f}" for x in acc) + " |")
L.append("\n## Задержка реакции (мс, медиана)\n")
for a in ARMS:
    rs = sel(a)
    L.append(f"- {LAB.get(a,a)}: реакция {np.median([r['lat_ms'] for r in rs]):.3f} мс, обучение после эпизода {np.median([r['learn_ms'] for r in rs]):.2f} мс (медианы; {rs[0]['latency_kind']}: " + ("L1-рефлекс, грубый прогноз на 1 с" if rs[0]['latency_kind'] == 'reflex' else "полный прогноз симулятором на 3 с") + ")")
ex = [r["extra"] for r in R if "extra" in r]
e3 = [x for x in ex if "llm_calls" in x]
e4 = [x for x in ex if "fit_ms" in x]
if e3:
    S = lambda k: sum(x[k] for x in e3)
    L.append(f"- Рука 3: путь вверх L2 к LLM (заглушка) в среднем {np.mean([x['llm_ms'] for x in e3]):.2f} мс; у реальной LLM это сотни мс — секунды (НЕ измерено).")
    L.append(f"\n## Канал Callosum v2 (рука 3, суммарно по {NS} сидам; LLM = детерминированная заглушка, 30% ответов намеренно неверны)\n")
    L.append(f"- вызовов LLM: {S('llm_calls')} (≈{S('llm_calls')/NS:.1f} за {NE} эпизодов); гипотез: {S('hyps')}; подтверждено SPRT: {S('confirmed')}; отвергнуто: {S('rejected')}; не решено: {S('pending')}")
    L.append(f"- гипотез, неверных по скрытой истине (стенд её знает; включает неточные, не только намеренно испорченные), выдано: {S('wrong_issued')}, из них отвергнуто SPRT: {S('wrong_rejected')}; верных отвергнуто по ошибке: {S('good_rejected')}")
L.append("\n![кривые](learning_curves.png)\n")
(HERE / "results_numbers.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
