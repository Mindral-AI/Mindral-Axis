from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).parent
d = json.loads((root / "panl_causal.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(2, 1, figsize=(10.4, 7.7),
                         gridspec_kw={"height_ratios":[1,1.08]}, layout="constrained")
fig.suptitle("Granite 4.1-3B | Verifica dopo la risposta provvisoria", fontsize=16,fontweight="bold")
blue, orange, gray = "#17727D","#B4491C","#697982"
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
s=d["all_layers"]
x=[row["block"] for row in s]
axes[0].plot(x,[row["error_auc_selection_text_plus_activation"] for row in s],color=gray,
             label="Selezione | testo, confidenza e stato interno")
axes[0].plot(x,[row["error_auc_test_text_plus_activation"] for row in s],color=blue,
             label="Test | testo, confidenza e stato interno")
axes[0].axhline(d["metrics"]["text_plus_draft_confidence_baseline_auc"],color=orange,linestyle="--",
                label="Test | testo e confidenza della bozza")
axes[0].axhline(d["metrics"]["draft_margin_only_auc"],color="#8A6B99",linestyle="-.",linewidth=1.2,
                label="Test | solo margine della bozza")
axes[0].axvline(d["selected_error_block"], color="#B5C2C7",linestyle=":")
axes[0].set_ylabel("AUROC per predire l’errore")
axes[0].set_xlabel("Blocco")
axes[0].legend(frameon=False, loc="best")
axes[0].set_xlim(1,len(x))
c=d["causal"]
a=d["attention_access_tests"]
values=[c["block_error_coordinate"],d["rescue_vs_block"],c["block_action_coordinate_at_same_layer"],
        a["block_newline_access"],a["block_adjacent_delimiter_access"]]
names=["Ablazione\nerrore","Ripristino\nvs ablazione","Ablazione\nazione","Maschera sul\ntoken di a capo","Maschera sul\ndelimitatore"]
indices=np.arange(len(values))
for parameter,color,offset,label in (("m",blue,-.10,"Variazione di M"),("auc",orange,.10,"Variazione AUROC")):
    y=np.array([v[f"change_{parameter}"] for v in values])
    e=np.array([v["paired_ci"][f"{parameter}_delta_ci95"] for v in values])
    bars=np.maximum(0,np.vstack((y-e[:,0],e[:,1]-y)))
    axes[1].errorbar(indices+offset,y,yerr=bars,linestyle="none",marker="o",capsize=3,color=color,label=label)
axes[1].axhline(0,color="#8A9AA3",linewidth=1)
axes[1].set_xticks(indices,names)
axes[1].set_ylabel("Differenza appaiata e IC al 95%")
axes[1].legend(frameon=False,loc="best")
fig.savefig(root/"granite_verifica_post_risposta.png",dpi=170,facecolor="white")


