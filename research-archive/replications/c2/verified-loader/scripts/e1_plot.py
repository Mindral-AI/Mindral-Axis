"""E1 figures, generated only from results/<...>/summary.json written by e1_vector.py.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e1_plot.py --config configs\\e1_qwen3_4b.yaml
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tc_lib as lib

# Categorical slots in fixed order; text always in ink colours, never in series colours.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=10)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def legend(ax, **kwargs):
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, handlelength=1.6, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = lib.load_config(args.config)
    summary = json.loads((lib.ROOT / cfg["vector"]["output_dir"] / "summary.json").read_text(encoding="utf-8"))
    held, sweep, meta = summary["heldout"], summary["layer_sweep"], summary["meta"]
    tag = cfg["vector"]["output_dir"].split("/")[-1]
    model = meta["model_id"].split("/")[-1]
    note = f"{model}, {meta['dtype']}, commit {meta['git_commit'][:7]}, {meta['analysis']}"
    out_dir = lib.ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    line = {"linewidth": 2, "marker": "o", "markersize": 4.5}

    # ---- Figure 1: where in depth the vector works (validation pairs, train split only)
    layers = [row["layer"] for row in sweep]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE)
    ax = axes[0]
    style(ax, "Effect of the vector on the call logit, by layer", "layer (0-based, block input)", "share of the clean-corrupt gap")
    ax.plot(layers, [row["suff"] for row in sweep], color=BLUE, label="sufficiency (add to corrupt)", **line)
    ax.plot(layers, [row["necc"] for row in sweep], color=ORANGE, label="necessity (remove from clean)", **line)
    ax.axvline(held["layer"], color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
    ax.annotate(f"layer {held['layer']}", (held["layer"], ax.get_ylim()[1]), xytext=(4, -10), textcoords="offset points", fontsize=8, color=INK2)
    legend(ax, loc="upper left")
    ax = axes[1]
    style(ax, "Share of prompts whose first token is <tool_call>", "layer (0-based, block input)", "top-1 rate")
    ax.plot(layers, [row["add_top1"] for row in sweep], color=BLUE, label="corrupt, vector added", **line)
    ax.plot(layers, [row["remove_top1"] for row in sweep], color=ORANGE, label="clean, vector removed", **line)
    ax.plot(layers, [row["patch_top1"] for row in sweep], color=AQUA, label="corrupt, clean state patched in", **line)
    ax.axvline(held["layer"], color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_ylim(-0.03, 1.03)
    legend(ax, loc="center left")
    fig.text(0.01, 0.01, f"{note}; {summary['n_validation']} validation pairs", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path1 = out_dir / f"{tag}_layer_sweep.png"
    fig.savefig(path1, dpi=200, facecolor=SURFACE)
    plt.close(fig)

    # ---- Figure 2: dose-response on held-out pairs at the primary layer
    dose = held["dose_response"]
    alphas = [d["alpha"] for d in dose]
    rand = held["random"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE)
    ax = axes[0]
    style(ax, f"Dose-response at layer {held['layer']}", "multiple of the vector (alpha)", "share of the clean-corrupt gap")
    ax.plot(alphas, [d["sufficiency"] for d in dose], color=BLUE, label="sufficiency (add to corrupt)", **line)
    ax.plot(alphas, [d["necessity"] for d in dose], color=ORANGE, label="necessity (remove from clean)", **line)
    # Random directions of equal norm were run at alpha = 1 only: show their full range there.
    for offset, key in ((-0.03, "sufficiency"), (0.03, "necessity")):
        ax.plot([1 + offset, 1 + offset], [rand[key]["min"], rand[key]["max"]], color=MUTED, linewidth=2, solid_capstyle="round")
        ax.plot([1 + offset], [rand[key]["mean"]], marker="o", markersize=5, color=MUTED, linestyle="none")
    ax.plot([], [], color=MUTED, linewidth=2, marker="o", markersize=5, label=f"{rand['n_directions']} random directions, same norm (min-max)")
    legend(ax, loc="upper left")
    ax = axes[1]
    style(ax, "Share of prompts whose first token is <tool_call>", "multiple of the vector (alpha)", "top-1 rate")
    ax.plot(alphas, [d["add_top1"] for d in dose], color=BLUE, label="corrupt, vector added", **line)
    ax.plot(alphas, [d["remove_top1"] for d in dose], color=ORANGE, label="clean, vector removed", **line)
    ax.set_ylim(-0.03, 1.03)
    legend(ax, loc="center right")
    fig.text(0.01, 0.01, f"{note}; {held['n_heldout']} held-out pairs", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path2 = out_dir / f"{tag}_dose_response.png"
    fig.savefig(path2, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {path1}\nsaved {path2}")


if __name__ == "__main__":
    main()
