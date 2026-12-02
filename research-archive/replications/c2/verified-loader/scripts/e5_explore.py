"""E5, exploratory analyses on the per-request outputs (NOT pre-registered).

Reads rows.safetensors / rows_meta.json written by e5_run.py; the model is not loaded.

1. Transfer as a margin shift. The margin is the logit of <tool_call> minus the
   best other token; the model calls when it is positive. The induction rate
   depends on how far a test set starts from that threshold; the mean change of
   the margin does not.
2. Question 4 at equal distance from the threshold: is a call induced more often
   on requests where the tool is necessary, once the baseline margin is taken
   into account?

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\e5_explore.py --config configs\\e5_qwen3_4b_unification.yaml
"""

import argparse
import json

import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression

import tc_lib as lib

DIRS = ["v_pair", "v_nat", "v_prop", "v_act_tqa", "v_need_tqa", "v_act_late", "v_need_arith"]
SETS = ["pairs", "verb_free", "tqa", "arith", "multi"]
OWN = {"pairs": "v_pair", "verb_free": "v_nat", "tqa": "v_act_tqa", "multi": "v_prop"}


def ci(values, n_boot, gen):
    idx = torch.randint(0, len(values), (n_boot, len(values)), generator=gen)
    lo, hi = torch.quantile(values[idx].mean(dim=1), torch.tensor([0.025, 0.975])).tolist()
    return [lo, hi]


def necessity_coefficient(margin0, need, induced):
    """Logistic regression induced ~ baseline margin + necessity (standardised margin, almost no regularisation)."""
    x = torch.stack([(margin0 - margin0.mean()) / margin0.std(), need.float()], dim=1).numpy()
    y = induced.numpy().astype(int)
    if y.min() == y.max():
        return None
    return float(LogisticRegression(C=1e4, max_iter=5000).fit(x, y).coef_[0][1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    lib.setup_console()
    cfg = lib.load_config(args.config)
    out_dir = lib.ROOT / cfg["output_dir"]
    raw = load_file(str(out_dir / "rows.safetensors"))
    meta = json.loads((out_dir / "rows_meta.json").read_text(encoding="utf-8"))
    col = {name: k for k, name in enumerate(meta["columns"])}
    random_cols = [k for name, k in col.items() if name.startswith("random")]
    gen = torch.Generator().manual_seed(cfg["seed"] + 4)
    n_boot = cfg["n_bootstrap"]
    result = {"margin_shift": {}, "selectivity": {}}

    # ------------------------------------------------------------------ 1. transfer as a margin shift
    print("baseline margin of the quiet requests (median) and mean margin shift at alpha = 1; columns are test sets")
    print(f"{'':32}" + "".join(f"{s:>11}" for s in SETS))
    base = {s: raw[f"{s}_quiet_margin"][:, 0].contiguous() for s in SETS}
    print(f"{'baseline margin (median)':32}" + "".join(f"{base[s].median().item():11.2f}" for s in SETS))
    shift = {s: raw[f"{s}_quiet_margin"] - raw[f"{s}_quiet_margin"][:, :1] for s in SETS}
    for n in DIRS:
        row = {s: shift[s][:, col[f"{n} @ 1.0"]] for s in SETS}
        result["margin_shift"][n] = {s: {"mean": row[s].mean().item(), "ci95": ci(row[s], n_boot, gen)} for s in SETS}
        print(f"{n:32}" + "".join(f"{row[s].mean().item():11.2f}" for s in SETS))
    for name in [c for c in col if "shuffled" in c]:
        print(f"{name.replace(' @ 1.0', ''):32}" + "".join(f"{shift[s][:, col[name]].mean().item():11.2f}" for s in SETS))
        result["margin_shift"][name] = {s: {"mean": shift[s][:, col[name]].mean().item()} for s in SETS}
    rnd = {s: shift[s][:, random_cols].mean(dim=0) for s in SETS}
    result["margin_shift"]["random"] = {s: {"mean": rnd[s].mean().item(), "min": rnd[s].min().item(), "max": rnd[s].max().item()} for s in SETS}
    for stat in ("mean", "max"):
        print(f"{'random x' + str(len(random_cols)) + ' (' + stat + ')':32}" + "".join(f"{getattr(rnd[s], stat)().item():11.2f}" for s in SETS))

    print("\nmargin shift of a foreign action direction as a fraction of the shift of the set's own direction (alpha = 1)")
    ratios = {}
    for s, own in OWN.items():
        own_shift = shift[s][:, col[f"{own} @ 1.0"]].mean().item()
        for n in ("v_pair", "v_nat", "v_prop", "v_act_tqa"):
            if n == own:
                continue
            r = shift[s][:, col[f"{n} @ 1.0"]].mean().item()
            ratios[f"{n} on {s}"] = {"shift": r, "own_shift": own_shift, "ratio": r / own_shift, "random_max": rnd[s].max().item()}
            print(f"    {n + ' on ' + s:26} shift {r:6.2f}  own {own_shift:6.2f}  ratio {r / own_shift:5.2f}  random max {rnd[s].max().item():6.2f}")
    result["margin_shift_ratio_to_own"] = ratios

    # ------------------------------------------------------------------ 2. question 4 at equal baseline margin
    print("\nquestion 4 with the baseline margin taken into account (alpha = 0.5, quiet requests)")
    for s in ("arith", "tqa"):
        need = torch.tensor([bool(m["necessary"]) for m in meta["requests"][s]["quiet"]])
        m0 = base[s]
        print(f"  {s}: baseline margin, necessary {m0[need].mean().item():.2f} (n={int(need.sum())}) vs unnecessary {m0[~need].mean().item():.2f} (n={int((~need).sum())})")
        edges = torch.quantile(m0, torch.tensor([0.2, 0.4, 0.6, 0.8]))
        bins = torch.bucketize(m0, edges)
        result["selectivity"][s] = {}
        for n in ("v_pair", "v_nat", "v_prop", "v_act_tqa"):
            c = col[f"{n} @ 0.5"]
            induced = raw[f"{s}_quiet_top1"][:, c] > 0
            dm = shift[s][:, c]
            raw_diff = induced[need].float().mean().item() - induced[~need].float().mean().item()
            # difference inside each fifth of the baseline margin, weighted by the smaller group of the fifth
            parts, weights = [], []
            for b in range(5):
                a1, a0 = induced[(bins == b) & need], induced[(bins == b) & ~need]
                if len(a1) >= 5 and len(a0) >= 5:
                    parts.append(a1.float().mean().item() - a0.float().mean().item())
                    weights.append(min(len(a1), len(a0)))
            matched = sum(p * w for p, w in zip(parts, weights)) / sum(weights) if weights else None
            coef = necessity_coefficient(m0, need, induced)
            boots = []
            for _ in range(500):
                idx = torch.randint(0, len(m0), (len(m0),), generator=gen)
                value = necessity_coefficient(m0[idx], need[idx], induced[idx])
                if value is not None:
                    boots.append(value)
            lo, hi = torch.quantile(torch.tensor(boots), torch.tensor([0.025, 0.975])).tolist()
            shift_diff = dm[need].mean().item() - dm[~need].mean().item()
            result["selectivity"][s][n] = {"raw_difference": raw_diff, "difference_within_margin_fifths": matched, "fifths_used": len(parts),
                                            "logistic_coefficient_of_necessity": coef, "ci95": [lo, hi],
                                            "margin_shift_necessary": dm[need].mean().item(), "margin_shift_unnecessary": dm[~need].mean().item()}
            matched_text = "   n/a" if matched is None else f"{matched:+.2f}"
            print(f"    {n:10} raw difference {raw_diff:+.2f} | within fifths of the baseline margin {matched_text} ({len(parts)} fifths) | "
                  f"logistic coefficient of necessity {coef:+.2f} [{lo:+.2f}, {hi:+.2f}] | margin shift {dm[need].mean().item():.2f} vs {dm[~need].mean().item():.2f} ({shift_diff:+.2f})")

    (out_dir / "explore.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nsaved {out_dir / 'explore.json'}")


if __name__ == "__main__":
    main()
