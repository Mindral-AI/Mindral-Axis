import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).parent
report = json.loads((root / "results.json").read_text(encoding="utf-8"))
scan = report["scan_calibration"]
trace = report["residual_along_internal_axis"]
x = np.arange(1, len(scan) + 1)
internal = report["selected_internal_before_last_10"] + 1
late = report["selected_global"] + 1
colors = {"teal": "#007F82", "orange": "#B95019", "ink": "#182C3E", "gray": "#607180"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": colors["ink"],
    "axes.labelcolor": colors["ink"], "xtick.color": colors["gray"], "ytick.color": colors["gray"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.spines.bottom": False,
})
fig, axes = plt.subplots(3, 1, figsize=(11, 9.2), sharex=True, layout="constrained")
fig.set_facecolor("#FFFFFF")
fig.suptitle("La direzione che favorisce <tool_call> in Granite 4.1-3B", fontsize=17, fontweight="bold")
for ax in axes:
    ax.axhline(0, color="#B8C6CE", linewidth=1)
    ax.grid(axis="y", color="#E4EAEE", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.axvspan(13.7, 14.3, color="#607180", alpha=0.15)
    ax.axvline(internal, color=colors["teal"], linestyle=":", linewidth=1.5)
    ax.axvline(late, color=colors["orange"], linestyle=":", linewidth=1.5)
    ax.set_xlim(0.5, len(scan) + 0.6)
    ax.set_ymargin(0.15)
    ax.tick_params(length=0)

axes[0].plot(x, [s["add_margin"] for s in scan], color=colors["teal"], linewidth=2,
             label="Aggiunta alle risposte dirette")
axes[0].plot(x, [s["subtract_margin"] for s in scan], color=colors["orange"], linewidth=2,
             label="Sottrazione dalle chiamate")
axes[0].set_title("Intervento per blocco sulla serie di selezione", loc="left", fontweight="bold")
axes[0].set_ylabel("Variazione del margine\nnella direzione attesa")
axes[0].legend(loc="upper left", frameon=False, ncol=2)

axes[1].plot(x, [row["residual_contrast"] for row in trace], color=colors["ink"], linewidth=2)
axes[1].set_title(f"Accumulo lungo la direzione fissata al blocco {internal}", loc="left", fontweight="bold")
axes[1].set_ylabel("Chiamata − risposta\ngià proiettate sulla direzione")

axes[2].bar(x - 0.18, [row["attention_write_contrast"] for row in trace], color=colors["teal"],
            width=0.35, label="Attenzione")
axes[2].bar(x + 0.18, [row["mlp_write_contrast"] for row in trace], color=colors["orange"],
            width=0.35, label="MLP")
axes[2].set_title("Contributo di attenzione e MLP alla direzione fissata", loc="left", fontweight="bold")
axes[2].set_ylabel("Differenza del contributo\nproiettato")
axes[2].set_xticks([1, 5, 10, 14, 20, 25, internal, 35, late])
axes[2].set_xlabel("Blocco (numerazione da 1)")
axes[2].legend(loc="upper left", frameon=False, ncol=2)

fig.savefig(root / "mappa_blocchi_granite.png", dpi=170, facecolor=fig.get_facecolor())

