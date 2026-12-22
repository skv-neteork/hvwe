"""results2.jsonl -> learning_curves_a2.png + results2_numbers.md"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = [json.loads(l) for l in open(HERE / "results2.jsonl")]
ARMS = ["a_hvwe_alone", "b_llm_notes_fixed", "c_hvwe_llm_active", "c0_hvwe_llm_passive", "d_sysid_notes", "d0_sysid"]
LAB = {"a_hvwe_alone": "a HVWE один", "b_llm_notes_fixed": "b LLM по заметкам (фикс.)", "c_hvwe_llm_active": "c HVWE+LLM+акт.тесты",
       "c0_hvwe_llm_passive": "c0 HVWE+LLM пассивно", "d_sysid_notes": "d sysID+заметки", "d0_sysid": "d0 sysID без заметок"}
CONDS = ["clean", "mixed", "adversarial"]
NS = len({r["seed"] for r in R}); NE = max(r["ep"] for r in R) + 1


def sel(cond, arm, kind=None, lo=0, hi=10**9, seeds=None):
    return [r for r in R if r["cond"] == cond and r["arm"] == arm and (kind is None or r["kind"] == kind) and lo <= r["ep"] < hi
            and (seeds is None or r["seed"] in seeds)]


def m(rs, k):
    return float(np.mean([r[k] for r in rs])) if rs else float("nan")


def se(rs, k):
    return float(np.std([r[k] for r in rs]) / np.sqrt(len(rs))) if len(rs) > 1 else float("nan")


bins = list(range(0, NE, 5))
fig, ax = plt.subplots(2, 3, figsize=(17, 8))
for j, c in enumerate(CONDS):
    for a in ARMS:
        for i, (kind, k) in enumerate([(None, "e3"), ("push", "e1")]):
            ax[i][j].plot([b + 2.5 for b in bins], [m(sel(c, a, kind, b, b + 5), k) for b in bins], marker="o", ms=3, label=LAB[a],
                          ls="--" if a.startswith("c0") else "-")
    ax[0][j].set_title(f"заметки: {c} — все эпизоды, ошибка на 3 с, м"); ax[1][j].set_title(f"{c} — толчки, ошибка на 1 с, м")
    for i in (0, 1):
        ax[i][j].grid(alpha=.3); ax[i][j].set_xlabel("эпизод")
ax[0][0].legend(fontsize=7)
fig.suptitle(f"HVWE v7.7.0a2: заметки сцены + активные тесты, {NS} сидов x {NE} эпизодов на условие")
plt.tight_layout(); plt.savefig(HERE / "learning_curves_a2.png", dpi=100)

L = [f"# Стенд 2 (v7.7.0a2): сидов на условие {NS}, эпизодов {NE}\n"]
L.append("Условия заметок (3 заметки на сид: трение / груз / упругость): clean — все точные и верные; mixed — 50% точные, 25% расплывчатые, 25% обманчивые; adversarial — все обманчивые. Мир (сторона масла, сторона груза, упругость) случайный на сид. ±SE по эпизодам.\n")
L.append("## Ошибка прогноза на 3 с, м (все эпизоды): эпизоды 1–10 | 11–25 | 26–50; и толчки e1 в 1–10\n")
for c in CONDS:
    L.append(f"\n**{c}**\n\n| рука | e3 1–10 | 11–25 | 26–{NE} | толчки e1, 1–10 | падение верно, 1–10 |\n|---|---|---|---|---|---|")
    for a in ARMS:
        v = [f"{m(sel(c,a,None,lo,hi),'e3'):.3f}±{se(sel(c,a,None,lo,hi),'e3'):.3f}" for lo, hi in [(0, 10), (10, 25), (25, NE)]]
        pl = sel(c, a, "place", 0, 10)
        L.append(f"| {LAB[a]} | " + " | ".join(v) + f" | {m(sel(c,a,'push',0,10),'e1'):.3f} | {np.mean([r['fell']==r['pred_fell'] for r in pl]):.2f} |")
# влияние обманчивых заметок в mixed: сиды без/с обманчивыми заметками
L.append("\n## Влияние обманчивых заметок (условие mixed): эпизоды 1–10, e3, м\n\n| рука | сиды без обманчивых заметок | сиды с ≥1 обманчивой | разница |\n|---|---|---|---|")
meta = {r["seed"]: r["notes_meta"] for r in R if r["cond"] == "mixed" and r["ep"] == 0 and r["arm"] == ARMS[0]}
good = {s for s, mm in meta.items() if "wrong" not in mm}
bad = set(meta) - good
for a in ARMS:
    g, b = m(sel("mixed", a, None, 0, 10, good), "e3"), m(sel("mixed", a, None, 0, 10, bad), "e3")
    L.append(f"| {LAB[a]} | {g:.3f} (сидов {len(good)}) | {b:.3f} (сидов {len(bad)}) | {b-g:+.3f} |")
# гипотезы
L.append("\n## Гипотезы LLM из заметок: пассивная проверка против активных тестов (сумма по сидам)\n\n| условие | рука | гипотез | из них неверных | решено SPRT | эпизодов до решения (среднее по решённым) | доп. опытов до решения | неверных отвергнуто | верных отвергнуто по ошибке | неверных подтверждено | доп. опытов всего |\n|---|---|---|---|---|---|---|---|---|---|---|")
for c in CONDS:
    for a in ["c0_hvwe_llm_passive", "c_hvwe_llm_active"]:
        ex = [r["extra"] for r in R if r["cond"] == c and r["arm"] == a and "extra" in r]
        S = lambda k: sum(x[k] for x in ex)
        ept = [v for x in ex for v in x["ep_to_resolve"]]
        xpt = [v for x in ex for v in x["exp_to_resolve"]]
        L.append(f"| {c} | {LAB[a]} | {S('hyps')} | {S('wrong')} | {S('resolved')} ({100*S('resolved')/max(1,S('hyps')):.0f}%) | {np.mean(ept) if ept else float('nan'):.1f} | {np.mean(xpt) if xpt else float('nan'):.1f} | {S('rejected_wrong')}/{S('wrong')} | {S('rejected_good')} | {S('confirmed_wrong')} | {S('n_exp')} |")
L.append("\n![кривые](learning_curves_a2.png)\n")
(HERE / "results2_numbers.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
