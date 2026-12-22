"""results_plan2.jsonl -> learning_curves_a4.png + results4_numbers.md"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = [json.loads(l) for l in open(HERE / "results_plan2.jsonl")]
ARMS = ["L", "C_a3", "C_os", "C_osu", "B_osu"]
LAB = {"L": "L (LLM-only)", "C_a3": "C_a3 (карта, статика)", "C_os": "C_os (+1-shot)", "C_osu": "C_osu (+неопр./проба)", "B_osu": "B_osu (холодный)"}
NS = len({r["seed"] for r in R})
att = lambda r: r["attempts"] if r["success"] else 4


def agg(q, k):
    return float(np.mean([att(r) if k == "att" else r[k] for r in q]))


def ci(q, k):
    v = [att(r) if k == "att" else r[k] for r in q]
    return float(np.std(v) / np.sqrt(len(v)))


L = [f"# Обучение с одного промаха, неопределённость, трудная задача (v7.7.0a4)\n", f"{NS} сидов x 15 задач, до 4 реальных попыток; ± = ст. ошибка по задачам.\n"]
fig, ax = plt.subplots(1, 4, figsize=(22, 4.6))
for ti, kind in enumerate(("direct", "bank")):
    L.append(f"## Задача {'direct (толчок в цель)' if kind == 'direct' else 'bank (бильярд от борта, масло на пути)'}\n")
    L.append("| рука | успех с 1-й | успех ≤2 | успех ≤4 | попыток до успеха | падений/задачу (с пробами) | проб/задачу | повторных воображений/задачу | прокруток воображения/задачу |\n|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        q = [r for r in R if r["arm"] == a and r["kind"] == kind]
        last = [r for r in q if r["task"] == 14]
        rolls = np.mean([r["rollouts"] for r in last]) / 15 if last else 0
        L.append(f"| {LAB[a]} | {agg(q,'first'):.2f}±{ci(q,'first'):.2f} | {agg(q,'by2'):.2f} | {agg(q,'success'):.2f} | {agg(q,'att'):.2f}±{ci(q,'att'):.2f} | {agg(q,'falls'):.2f} | {agg(q,'probes'):.2f} | {agg(q,'re_imag'):.2f} | {rolls:.0f} |")
    L.append("")
    x = np.arange(len(ARMS))
    for j, (k, t) in enumerate((("first", "с 1-й"), ("by2", "≤2 попыток"), ("success", "≤4"))):
        ax[ti].bar(x + (j - 1) * 0.27, [agg([r for r in R if r["arm"] == a and r["kind"] == kind], k) for a in ARMS], 0.27, label=t)
    ax[ti].set_xticks(x); ax[ti].set_xticklabels(["L", "C_a3", "C_os", "C_osu", "B_osu"]); ax[ti].set_ylim(0, 1.05)
    ax[ti].set_title(("direct" if kind == "direct" else "bank shot") + ": доля успехов"); ax[ti].legend(fontsize=8)
L.append("## Холодный старт (задачи 0–2) против поздних (3–14): успех с 1-й / попыток до успеха\n\n| рука | задача | 0–2 с 1-й | 3–14 с 1-й | 0–2 попыток | 3–14 попыток |\n|---|---|---|---|---|---|")
for kind in ("direct", "bank"):
    for a in ARMS:
        e = [r for r in R if r["arm"] == a and r["kind"] == kind and r["task"] < 3]
        l = [r for r in R if r["arm"] == a and r["kind"] == kind and r["task"] >= 3]
        L.append(f"| {a} | {kind} | {agg(e,'first'):.2f} | {agg(l,'first'):.2f} | {agg(e,'att'):.2f} | {agg(l,'att'):.2f} |")
for ti, kind in enumerate(("direct", "bank")):
    for a in ARMS:
        q = [r for r in R if r["arm"] == a and r["kind"] == kind]
        ax[2].plot(range(15), [np.mean([att(r) for r in q if r["task"] == i]) for i in range(15)], label=f"{a} {kind}", ls="-" if kind == "bank" else ":")
ax[2].set_title("попыток до успеха по номеру задачи (сплошная: bank, пунктир: direct)"); ax[2].legend(fontsize=6, ncol=2); ax[2].set_xlabel("задача")
cold = [np.mean([r["first"] for r in R if r["arm"] == a and r["kind"] == k and r["task"] < 3]) for a in ("C_osu", "B_osu") for k in ("direct", "bank")]
late = [np.mean([r["first"] for r in R if r["arm"] == a and r["kind"] == k and r["task"] >= 3]) for a in ("C_osu", "B_osu") for k in ("direct", "bank")]
xx = np.arange(4); ax[3].bar(xx - 0.2, cold, 0.4, label="задачи 0–2"); ax[3].bar(xx + 0.2, late, 0.4, label="3–14")
ax[3].set_xticks(xx); ax[3].set_xticklabels(["C_osu\ndirect", "C_osu\nbank", "B_osu\ndirect", "B_osu\nbank"], fontsize=8); ax[3].set_title("успех с 1-й попытки: холодный старт vs поздние"); ax[3].legend(fontsize=8)
S = [r for r in R if r["task"] == 14 and r["arm"] in ("C_os", "C_osu", "B_osu")]
L.append(f"\n## Обучение с одного промаха (в конце 15 задач, среднее на сид/рука): предварительных поправок {np.mean([r['one_shot'] for r in S]):.1f}, подтверждено SPRT {np.mean([r['confirmed'] for r in S]):.1f}, откат {np.mean([r['rolled_back'] for r in S]):.1f}.")
L.append("\nЗамечания: поправка к положению центра масс по точке опрокидывания (com_from_tip) реализована и покрыта тестом, но в этих задачах не задействована (толчки трение-доминантные); обучение углу в стенде — внутризадачная поправка бокового промаха.")
(HERE / "results4_numbers.md").write_text("\n".join(L) + "\n")
plt.tight_layout(); plt.savefig(HERE / "learning_curves_a4.png", dpi=110)
print("\n".join(L))
