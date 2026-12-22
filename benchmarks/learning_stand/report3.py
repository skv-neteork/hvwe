"""results_plan.jsonl + results_transfer.jsonl -> learning_curves_a3.png + results3_numbers.md"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
P = [json.loads(l) for l in open(HERE / "results_plan.jsonl")]
T = [json.loads(l) for l in open(HERE / "results_transfer.jsonl")]
L = ["# Планирование через воображение и перенос (v7.7.0a3)\n"]
NS = len({r["seed"] for r in P}); NT = len([r for r in P if r["mode"] == "A" and r["seed"] == 0])
LAB = {"A": "A без воображения", "B": "B воображение, модель по умолчанию", "C": "C воображение, выученная модель"}
L.append(f"## Планирование: {NS} сидов x {NT} задач (толчок куба в цель через стол с маслом и краями; до 4 реальных попыток)\n")
L.append("| рука | успех с 1-й попытки | успех за ≤4 | попыток до успеха (неудача=4) | падений на задачу | ударов о борт на задачу | итераций воображения |\n|---|---|---|---|---|---|---|")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
res = {}
for m in "ABC":
    q = [r for r in P if r["mode"] == m]
    first, succ = np.mean([r["first"] for r in q]), np.mean([r["success"] for r in q])
    att = np.mean([r["attempts"] if r["success"] else 4 for r in q])
    res[m] = (first, succ, att)
    L.append(f"| {LAB[m]} | {first:.2f}±{np.std([r['first'] for r in q])/np.sqrt(len(q)):.2f} | {succ:.2f} | {att:.2f} | {np.mean([r['falls'] for r in q]):.2f} | {np.mean([r['collisions'] for r in q]):.2f} | {np.mean([r['iters'] for r in q]):.1f} |")
c = [r for r in P if r["mode"] == "C" and r["task"] == NT - 1]
it = np.mean([r["iters"] for r in P if r["mode"] == "C"])
steps_task = np.mean([r["steps"] / max(1, sum(q["iters"] for q in P if q["mode"] == "C" and q["seed"] == r["seed"])) for r in c])    # steps накапливаются по задачам
L.append(f"\nКарта физики мест (рука C): разреженно записано {np.mean([r['base_cells'] for r in c]):.1f} базовых клеток из 10 (всего записей {np.mean([r['stored_cells'] for r in c]):.1f}), мест с повышенной детализацией (риск/важность выведены автоматически из поправок и наблюдённых падений): {np.mean([r['marked'] for r in c]):.1f}.")
L.append(f"Адаптивный шаг воображения: в среднем {steps_task:.0f} шагов на прокрутку против 720 при равномерном dt=1/240 (мельче только у опасных клеток).\n")
x = np.arange(3)
ax[0].bar(x - 0.2, [res[m][0] for m in "ABC"], 0.4, label="с 1-й попытки"); ax[0].bar(x + 0.2, [res[m][1] for m in "ABC"], 0.4, label="за ≤4 попытки")
ax[0].set_xticks(x); ax[0].set_xticklabels(["A без воображ.", "B дефолт-модель", "C выуч. модель"], fontsize=8); ax[0].set_title("Планирование: доля успехов"); ax[0].legend(fontsize=8)

NSd = len({r["seed"] for r in T})
L.append(f"## Перенос на стол B ({NSd} сидов на условие, 20 эпизодов на B), ошибка на 3 с, м; mu_err0 — ошибка карты трения ДО первого эпизода\n")
ARMS = ["scratch", "place_only", "pos_copy", "transfer"]
AL = {"scratch": "с нуля", "place_only": "память по месту", "pos_copy": "копия карты A по координатам", "transfer": "перенос правил (SPRT)"}
for j, cond in enumerate(["consistent", "shifted"]):
    L.append(f"\n**{cond}** ({'смысл тегов на B тот же' if cond == 'consistent' else 'тег glossy на B на деле сухой: правило ложно'})\n\n| рука | mu_err0 | e3, эп. 1–5 | 6–10 | 11–20 | падение верно 1–10 |\n|---|---|---|---|---|---|")
    for a in ARMS:
        q = [r for r in T if r["cond"] == cond and r["arm"] == a]
        f = lambda lo, hi: np.mean([r["e3"] for r in q if lo <= r["ep"] < hi])
        pl = [r for r in q if r["kind"] == "place" and r["ep"] < 10]
        L.append(f"| {AL[a]} | {np.mean([r['mu_err0'] for r in q if r['ep']==0]):.3f} | {f(0,5):.3f} | {f(5,10):.3f} | {f(10,20):.3f} | {np.mean([r['fell']==r['pred_fell'] for r in pl]):.2f} |")
        ax[1 + j].plot(range(1, 21), [np.mean([r["e3"] for r in q if r["ep"] == i]) for i in range(20)], marker="o", ms=3, label=AL[a])
    ax[1 + j].set_title(f"Перенос на стол B ({cond}): ошибка на 3 с, м"); ax[1 + j].set_xlabel("эпизод на B"); ax[1 + j].grid(alpha=.3)
ax[1].legend(fontsize=8)
rs = [r["rules"] for r in T if r["ep"] == 0 and r["arm"] == "transfer" and r["cond"] == "consistent"]
cnt = {}
for d in rs:
    for tag, (v, st) in d.items():
        cnt[(tag, st)] = cnt.get((tag, st), 0) + 1
L.append(f"\nПравила, выведенные на A (по сидам, consistent): " + ", ".join(f"{t}/{s}: {n}" for (t, s), n in sorted(cnt.items())))
plt.suptitle("HVWE v7.7.0a3: планирование через воображение и перенос"); plt.tight_layout(); plt.savefig(HERE / "learning_curves_a3.png", dpi=100)
(HERE / "results3_numbers.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
