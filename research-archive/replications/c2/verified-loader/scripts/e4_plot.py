"""E4 figure, generated only from results/<...>/summary.json written by e4_directions.py.

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e4_plot.py --config configs\\e4_qwen3_4b_directions.yaml
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tc_lib as lib
from e1_plot import BLUE, INK2, MUTED, SURFACE, style

ROWS = [
    ("v_pair", "v_pair (verb pairs, mean difference)"),
    ("v_nat (norm of v_pair)", "v_nat (natural calls), same norm"),
    ("w_probe_pair (norm of v_pair)", "probe on verb pairs, same norm"),
    ("w_probe_nat (norm of v_pair)", "probe on natural calls, same norm"),
    ("v_nat (natural norm)", "v_nat at its own norm"),
    ("v_pair, part parallel to v_nat", "v_pair: part parallel to v_nat"),
    ("v_pair, rest orthogonal to v_nat", "v_pair: rest orthogonal to v_nat"),
    ("v_nat, part parallel to v_pair", "v_nat: part parallel to v_pair"),
    ("v_nat, rest orthogonal to v_pair", "v_nat: rest orthogonal to v_pair"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = lib.load_config(args.config)
    summary = json.loads((lib.ROOT / cfg["output_dir"] / "summary.json").read_text(encoding="utf-8"))
    dirs, meta = summary["directions"], summary["meta"]
    rnd = dirs["random (norm of v_pair)"]

    panels = [
        ("pairs_sufficiency", f"Verb pairs, held-out (n={summary['n_heldout_pairs']})", "sufficiency: share of the clean-corrupt gap"),
        ("vf_induction_rate", f"Verb-free requests that did not call (n={summary['n_test_quiet']})", "share of requests that start calling"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, sharey=True)
    ys = list(range(len(ROWS)))[::-1]
    for ax, (key, title, xlabel) in zip(axes, panels):
        style(ax, title, xlabel, "")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e1e0d9", linewidth=0.8)
        # Random directions of the same norm: full range as a band behind the marks.
        ax.axvspan(rnd[key]["min"], rnd[key]["max"], color=MUTED, alpha=0.18, linewidth=0)
        ax.axvline(rnd[key]["mean"], color=MUTED, linewidth=1)
        for y, (name, _label) in zip(ys, ROWS):
            m = dirs[name][key]
            ax.plot(m["ci95"], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot([m["value"]], [y], marker="o", markersize=7, color=BLUE, linestyle="none")
            ax.annotate(f"{m['value']:.2f}", (m["ci95"][1], y), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_yticks(ys, [label for _name, label in ROWS])
        ax.tick_params(axis="y", labelsize=8.5, colors=INK2)
        ax.axhline(4.5, color="#c3c2b7", linewidth=0.8)  # separates full directions from pieces
    handles = [
        plt.Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=7, label="direction (95% CI)"),
        plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.3, label=f"{cfg['n_random']} random directions, norm of v_pair (range, line = mean)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8, labelcolor=INK2)
    note = (f"{meta['model_id'].split('/')[-1]}, {meta['dtype']}, layer {summary['layer']}, commit {meta['git_commit'][:7]}; "
            f"cosine(v_pair, v_nat) = {summary['cosines']['v_pair']['v_nat']:.2f}")
    fig.text(0.01, 0.01, note, fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out_dir = lib.ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{cfg['output_dir'].split('/')[-1]}_cross_effects.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
