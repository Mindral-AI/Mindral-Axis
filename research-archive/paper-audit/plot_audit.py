from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
a = json.loads((ROOT / "evidence/independent_audit.json").read_text(encoding="utf-8"))
theme = ["#862c42", "#216180", "#4b775a", "#7d5c2f", "#6e5c95"]
fig, panels = plt.subplots(1,2,figsize=(8.5,4.0))
c1 = a["c1"]["low_dose_cells"]
e6 = a["e6"]["prediction_cells"]

for axis,title in zip(panels,("Qwen3-4B · C1","Granite 4.1-3B · E6")):
    axis.set_title(title, fontsize=11, loc="left")
    axis.grid(alpha=.21,linewidth=.55)
    axis.set_axisbelow(True)
    axis.set_xlabel("Predicted mean margin shift (logits)",fontsize=9)
    axis.tick_params(labelsize=8)
    axis.spines[["right","top"]].set_visible(False)
panels[0].set_ylabel("Observed mean margin shift (logits)",fontsize=9)

for k, n in enumerate(("pairs","verb_free","tqa","arith","multi")):
    data = [x for x in c1 if x["set"]==n]
    name = {"pairs":"Pairs","verb_free":"Verb-free","tqa":"TruthfulQA","arith":"Arithmetic","multi":"Multi-tool"}[n]
    panels[0].scatter([x["global"] for x in data],[x["actual"] for x in data],s=22,color=theme[k],label=name,alpha=.86)
panels[0].plot([0,10.4],[0,10.4],color="#9199a3",linestyle="--",linewidth=.75)
panels[0].set_xlim(0,10.66)
panels[0].set_ylim(0,10.66)
panels[0].legend(loc="upper left", bbox_to_anchor=(0,.88),fontsize=7.5,frameon=False)
panels[0].text(.035,.95,"35 cells · r = 0.912",transform=panels[0].transAxes,fontsize=9)

for k, n in enumerate(("pairs","verb_free")):
    for marker, selection, legend in (("o",True,"random"),("D",False,"native")):
        data = [x for x in e6 if x["dataset"]==n and x["direction"].startswith("random_")==selection]
        label = ("Pairs" if n=="pairs" else "Verb-free") + " " + legend
        panels[1].scatter([x["global"] for x in data],[x["actual"] for x in data],s=28 if not selection else 19,
                           marker=marker,color=theme[k],label=label,alpha=.77)
panels[1].plot([-.65,2.7],[-.65,2.7],color="#9199a3",linestyle="--",linewidth=.75)
panels[1].set_xlim(-.60,2.75)
panels[1].set_ylim(-.60,2.75)
panels[1].legend(loc="upper left",bbox_to_anchor=(0,.88),fontsize=7.5,frameon=False)
panels[1].text(.035,.95,"44 cells · r = 0.975",transform=panels[1].transAxes,fontsize=9)
fig.tight_layout(pad=1.1)
fig.savefig(ROOT / "figures/final_prediction_calibration.pdf")
plt.close(fig)

data = a["e6"]["baseline_margin_strata"]
fig, panels = plt.subplots(1,2,figsize=(8.5,3.55),sharey=True)
bins = ("0–1","1–3","3–6","6+")
for axis, arm in zip(panels,("induction","removal")):
    for k,n in enumerate(("verb_free","pairs","tqa")):
        label = {"pairs":"Pairs","verb_free":"Verb-free","tqa":"TruthfulQA"}[n]
        groups = data[f"{n}/{arm}"]
        rates = [100*x["flips"]["g_hat"]/x["n"] if x["n"] else np.nan for x in groups]
        axis.plot(bins,rates,marker="o",linewidth=1.5,markersize=4,color=theme[k],
                  label=label,linestyle="--" if (n=="tqa" and arm=="induction") else "-")
    axis.set_title(arm.capitalize(),loc="left",fontsize=11)
    axis.set_ylim(-4,106)
    axis.set_yticks([0,25,50,75,100])
    axis.grid(axis="y",alpha=.22,linewidth=.55)
    axis.spines[["right","top"]].set_visible(False)
    axis.set_xlabel("Absolute unperturbed margin (logits)",fontsize=9)
    axis.tick_params(labelsize=8)
panels[0].set_ylabel("First-token decision changes (%)",fontsize=9)
panels[1].legend(loc="lower left",frameon=False,fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "figures/final_e6_margin_strata.pdf")
plt.close(fig)
