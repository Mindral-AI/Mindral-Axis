"""E2 figure, generated only from results/<...>/summary.json written by e2_transfer.py.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e2_plot.py --config configs\\e2_qwen3_4b_verb_free.yaml
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tc_lib as lib
from e1_plot import BLUE, MUTED, SURFACE, legend, style


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--alpha", default="1.0")
    args = parser.parse_args()
    cfg = lib.load_config(args.config)
    summary = json.loads((lib.ROOT / cfg["output_dir"] / "summary.json").read_text(encoding="utf-8"))
    meta = summary["meta"]
    groups = ["all"] + sorted(cfg["domains"])
    labels = ["all"] + [f"{d}\n{cfg['domains'][d]}" for d in sorted(cfg["domains"])]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), facecolor=SURFACE)
    titles = {
        "induction": "Induction: requests that did not call, vector added",
        "removal": "Removal: requests that called, vector subtracted",
    }
    for ax, arm in zip(axes, ("induction", "removal")):
        style(ax, titles[arm], "", "share of requests whose decision flips")
        for x, name in enumerate(groups):
            block = summary["arms"][arm][name]
            if not block["n"]:
                ax.annotate("no requests", (x, 0.5), ha="center", fontsize=7, color=MUTED)
                continue
            rate = block["vector"][args.alpha]["flip_rate"]
            rnd = block["random"][args.alpha]["flip_rate"]
            # Random directions: full range over the directions, mean as a dot.
            ax.plot([x + 0.14, x + 0.14], [rnd["min"], rnd["max"]], color=MUTED, linewidth=2, solid_capstyle="round")
            ax.plot([x + 0.14], [rnd["mean"]], marker="o", markersize=6, color=MUTED, linestyle="none")
            # Vector: point estimate with its 95% bootstrap interval.
            ax.plot([x - 0.14, x - 0.14], rate["ci95"], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot([x - 0.14], [rate["value"]], marker="o", markersize=7, color=BLUE, linestyle="none")
            ax.annotate(f"n={block['n']}", (x, -0.115), ha="center", fontsize=7, color=MUTED, annotation_clip=False)
        ax.plot([], [], color=BLUE, linewidth=2, marker="o", markersize=7, label="tool-call vector (95% CI)")
        ax.plot([], [], color=MUTED, linewidth=2, marker="o", markersize=6, label=f"{cfg['n_random']} random directions, same norm (min-max)")
        ax.set_xticks(range(len(groups)), labels)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(-0.04, 1.04)
        legend(ax, loc="center right" if arm == "induction" else "lower right")
    note = (f"{meta['model_id'].split('/')[-1]}, {meta['dtype']}, layer {summary['layer']}, alpha {args.alpha}, "
            f"commit {meta['git_commit'][:7]}; verb-free requests, vector fitted on write_file verb pairs")
    fig.text(0.01, 0.01, note, fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_dir = lib.ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{cfg['output_dir'].split('/')[-1]}_alpha{args.alpha}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
