"""Reproduce the two-panel C1 figure from the pinned workstation log."""

import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "865ed93:research-log.md"


def source_data():
    log = subprocess.check_output(["git", "show", SOURCE], cwd=ROOT, encoding="utf-8")
    gradient = next(line for line in log.splitlines() if line.startswith("| ĝ, α = 0.25 |"))
    best = next(line for line in log.splitlines() if line.startswith("| migliore di E5, α = 0.25"))
    columns = gradient.split("|")[2:-1]
    means = [float(re.search(r"\+([0-9.]+)", column).group(1)) for column in columns]
    bounds = [tuple(map(float, re.search(r"\[([0-9.]+), ([0-9.]+)\]", column).groups()))
              for column in columns]
    reference = [float(re.search(r"\+([0-9.]+)", column).group(1)) for column in best.split("|")[2:-1]]
    decomposition = next(line for line in log.splitlines() if line.startswith("- **Scomposizione (D2)"))
    action_names = ("v_pair", "v_nat", "v_prop", "v_act_tqa")
    energies = dict(re.findall(chr(96) + r"(v_[a-z_]+)" + chr(96) + r" (0\.\d{3})", decomposition))
    shares = dict(re.findall(chr(96) + r"(v_[a-z_]+)" + chr(96) + r" (1\.\d+|0\.\d+) /", decomposition))
    return means, bounds, reference, [100 * float(energies[name]) for name in action_names], [
        100 * float(shares[name]) for name in action_names]


def main():
    means, intervals, reference, energy, recovered = source_data()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#223845", "text.color": "#223845"})
    blue, grey, red = "#245b78", "#8195a3", "#9d432b"
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.25), layout="constrained")
    y = np.arange(5)
    bounds = np.asarray(intervals).T
    left.errorbar(means, y + 0.11, xerr=[np.asarray(means) - bounds[0], bounds[1] - means],
                  fmt="o", color=blue, capsize=2, label="Margin-gradient direction")
    left.scatter(reference, y - 0.11, marker="D", s=16, color=grey, label="Best E5 direction")
    left.set(yticks=y, yticklabels=["Pairs", "Verb-free", "TruthfulQA", "Arithmetic", "Multi-tool"],
             xlabel="Mean margin shift (logits)", xlim=(0, 32))
    left.invert_yaxis()
    left.set_title("A   Matched dose 0.25", loc="left", fontweight="bold")
    left.legend(loc="lower center", bbox_to_anchor=(0.5, -0.39), frameon=False, fontsize=8)
    for label, x, effect in zip(("Paired", "Natural", "Propensity", "TruthfulQA action"), energy, recovered):
        right.scatter(x, effect, color=red, s=22, zorder=3)
        offset = (4, 5) if label != "TruthfulQA action" else (4, -10)
        right.annotate(label, (x, effect), xytext=offset, textcoords="offset points", fontsize=8)
    right.axhline(100, color=grey, linewidth=1, linestyle="--")
    right.set(xlabel="Squared norm in projection (%)", ylabel="Mean margin effect recovered (%)",
              xlim=(0, 4.7), ylim=(85, 123), yticks=(90, 100, 110, 120))
    right.set_title("B   Unrescaled projections", loc="left", fontweight="bold")
    for axis in (left, right):
        axis.grid(axis="x", color="#e1e9ed", linewidth=0.6)
        axis.set_axisbelow(True)
    output = Path(__file__).resolve().parent / "c1-overview.png"
    fig.savefig(output, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
