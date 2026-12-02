from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).parent
r = json.loads((root / "transport_30_40.json").read_text(encoding="utf-8"))
e = json.loads((root / "transport_endpoint.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), layout="constrained")
fig.suptitle("Granite 4.1-3B | La preferenza di chiamata tra i blocchi 30 e 40",
             fontsize=15, fontweight="bold")
teal, amber, ink = "#007D79", "#A74D19", "#16354A"
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_xticks(range(30, 41))
    ax.set_xlim(29.75, 40.25)
x = [t["block"] for t in r["trajectory"]]
axes[0].plot(x, [t["cosine_with_source_axis"] for t in r["trajectory"]],
             marker="o", color=teal, label="Similarità con la direzione iniziale del 30")
axes[0].plot(x, [t["cosine_with_independent_natural_call_answer_axis"] for t in e["cosine_by_block"]],
             marker="o", color=amber, label="Similarità con la direzione chiamata–risposta del blocco")
axes[0].set_ylabel("Similarità coseno")
axes[0].set_ylim(0, 1.08)
axes[0].legend(frameon=False, loc="lower left")
x = [t["block"] for t in r["rank1_scan"]]
axes[1].plot(x, [t["calls_among_converted"] for t in r["rank1_scan"]],
             marker="o", color=ink, label="Dopo il blocco della componente propagata")
lo = [min(z["calls_among_converted"] for z in t["random_equal_norm"]) for t in r["rank1_scan"]]
hi = [max(z["calls_among_converted"] for z in t["random_equal_norm"]) for t in r["rank1_scan"]]
axes[1].fill_between(x, lo, hi, color="#A1B2B7", alpha=0.55, label="Intervallo dei controlli casuali")
axes[1].plot(x, hi, color="#A1B2B7", alpha=0.8, linewidth=1)
rescue = r["rescue_tests"][0]
axes[1].scatter(rescue["destination"], rescue["calls_among_converted"],
                marker="D", s=65, color=amber, zorder=5, label="Ripristino al blocco 34 dopo il blocco al 32")
axes[1].annotate("", xy=(rescue["destination"], 38.5), xytext=(rescue["blocker"], 9.5),
                 arrowprops={"arrowstyle": "->", "color": amber, "linewidth": 1.5})
axes[1].set_ylim(0, 44)
axes[1].set_ylabel("Chiamate al primo token\nsu 40 casi convertiti al blocco 30")
axes[1].set_xlabel("Blocco (numerazione da 1)")
axes[1].legend(frameon=False, loc="center right")
fig.savefig(root / "granite_trasporto_30_40.png", dpi=170, facecolor="white")

