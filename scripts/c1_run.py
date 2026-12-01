"""C1: test of the margin-gradient direction (Qwen3-4B, layer 26, last token).

Pre-registration: research-log.md, entry "C1: pre-registrazione definitiva" of 2026-11-26, as amended
the same day (entry "decisioni di Angelo su C1 ed emendamento") and on 2026-11-30 (entry "C1, secondo
emendamento alla pre-registrazione": fixed strength order, rho >= 11/14, no outcome when the anchors fail,
undefined shares below 1.0 logit, low coherence with a stable mean axis, paired bootstrap for 1(iii) and 2(ii)).
Every threshold lives in configs/c1_qwen3_4b_gradient.yaml and is fixed there.

Vocabulary:
- margin: logit of the call token minus the best other logit; the model calls when it is > 0.
- g_i: gradient of the margin with respect to the layer state of prompt i (c1_gradient.py).
- g_hat: the reference direction: mean of the unit gradients inside each set, then mean over
  the sets with equal weight, then normalised. Estimated on the quiet fit requests of E5.
- g_raw[s]: mean of the raw gradients of set s; used for first-order predictions in logits.
- quiet request: one that does not call at baseline; steering tries to make it call.

Stages (each one reads what the previous one saved in the output folder):
  gradients      per-prompt gradients on the E5 fit splits and on the E5 quiet test requests
  validate       finite pushes against the first-order prediction, on 50 quiet fit requests per set
  interventions  g_hat, Sigma g_hat, anchors, random controls and the decomposition of the action
                 directions (part along g_hat, rest orthogonal to it) on the E5 quiet test requests
  analyze        geometry, proportionality on the 35 cells of E5, outcome (no model)

Run from D:\\mindral (not before the pre-registration has been read by both):
    .\\.venv\\Scripts\\python.exe scripts\\c1_run.py --config configs\\c1_qwen3_4b_gradient.yaml --stage dry-run
    .\\.venv\\Scripts\\python.exe scripts\\c1_run.py --config configs\\c1_qwen3_4b_gradient.yaml --limit 5
    .\\.venv\\Scripts\\python.exe scripts\\c1_run.py --config configs\\c1_qwen3_4b_gradient.yaml
Self-test on a tiny random model (no data, no download):
    .\\.venv\\Scripts\\python.exe scripts\\c1_run.py --self-test
"""

import argparse
import json
import math
import sys
import time

import torch
from safetensors.torch import load_file, save_file

import tc_lib as lib
from c1_gradient import decision_gradients, freeze
from c1_splits import SETS, e5_splits, read_jsonl, verify

DIRECTIONS = ["v_pair", "v_nat", "v_prop", "v_act_tqa", "v_need_tqa", "v_act_late", "v_need_arith"]  # the order of the E5 columns
SHUFFLED = ["v_prop", "v_act_tqa", "v_need_tqa", "v_act_late", "v_need_arith"]
STAGES = ["gradients", "validate", "interventions", "analyze"]
KINDS = ["global", "set", "prompt"]


# ---------------------------------------------------------------------------------------------- small statistics
def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)


def pearson(x, y):
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    x, y = x - x.mean(), y - y.mean()
    den = x.norm() * y.norm()
    return (x @ y / den).item() if den > 0 else float("nan")


def ranks(x):
    """Ranks from 1, ties get their average rank."""
    x = torch.as_tensor(x, dtype=torch.float64)
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(1, len(x) + 1, dtype=torch.float64)
    for value in x.unique():
        same = x == value
        r[same] = r[same].mean()
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def boot_mean(values, n_boot, gen):
    """Mean and 95% bootstrap interval (same recipe as e1_vector.py)."""
    values = values.float()
    idx = torch.randint(0, values.shape[0], (n_boot, values.shape[0]), generator=gen)
    lo, hi = torch.quantile(values[idx].mean(dim=1), torch.tensor([0.025, 0.975])).tolist()
    return {"value": values.mean().item(), "ci95": [lo, hi]}


def paired_lower_bound(a, b, n_boot, gen, factor=1.0):
    """Paired bootstrap of the per-request difference a_i - factor * b_i (second amendment, point 6).

    a, b: per-request margin shifts on the same requests, in the same order. Requests are resampled with
    replacement; the interval is the 95% percentile interval of the mean difference and "lower" is its lower end.
    """
    r = boot_mean(a.double() - factor * b.double(), n_boot, gen)
    return {"mean_difference": r["value"], "ci95": r["ci95"], "lower": r["ci95"][0]}


def d2_shares(whole, along, rest, dec):
    """Shares of the whole-vector effect carried by the part along g_hat and by the rest, with the E4 reading.

    Second amendment, point 4: when the whole-vector shift (signed) is below dec["min_whole_shift"] the shares are
    not computed: they would be unstable or change sign. The raw shifts are reported by the caller in any case.
    """
    if whole < dec.get("min_whole_shift", float("-inf")):
        return {"share_along": None, "share_rest": None, "sum_of_shares": None, "reading": "undefined (whole-vector shift below the minimum)"}
    share_along, share_rest = along / whole, rest / whole
    reading = ("shared axis" if share_along >= dec["shared_axis_min_parallel"] and share_rest <= dec["shared_axis_max_rest"]
               else "distinct axes" if share_rest >= dec["distinct_axes_min_rest"] else "mixed")
    return {"share_along": share_along, "share_rest": share_rest, "sum_of_shares": share_along + share_rest, "reading": reading}


def mean_defined(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------------------------------------- directions from gradients
def aggregate(grads, split_half_draws=0, gen=None):
    """grads: {set: [n, hidden]} raw per-prompt gradients. Returns the reference direction and its diagnostics.

    R[s] is the norm of the mean of the unit gradients of set s, which equals the mean cosine
    between one prompt's gradient and the direction of its set: 1 = all gradients parallel.
    """
    names = list(grads)
    units = {s: unit(grads[s].double()) for s in names}
    mean_unit = {s: units[s].mean(dim=0) for s in names}

    def direction(sets, source=mean_unit):
        return unit(torch.stack([source[s] for s in sets]).mean(dim=0))

    g_hat = direction(names)
    out = {
        "g_hat": g_hat,
        "g_raw": {s: grads[s].double().mean(dim=0) for s in names},
        "set_direction": {s: unit(mean_unit[s]) for s in names},
        "leave_one_out": {s: direction([t for t in names if t != s]) for s in names} if len(names) > 1 else {},
        "R": {s: mean_unit[s].norm().item() for s in names},
        "between_sets": {f"{a}|{b}": cosine(mean_unit[a], mean_unit[b]).item() for i, a in enumerate(names) for b in names[i + 1:]},
        "pc1_share": {},
        "n": {s: grads[s].shape[0] for s in names},
    }
    for s in names:
        sv = torch.linalg.svdvals(units[s])
        out["pc1_share"][s] = (sv[0] ** 2 / (sv ** 2).sum()).item()
    out["g_hat_equal_direction_weights"] = direction(names, out["set_direction"])  # descriptive variant: every set direction normalised first
    if split_half_draws and gen is not None:
        cosines = []
        for _ in range(split_half_draws):
            half_a, half_b = {}, {}
            for s in names:
                order = torch.randperm(units[s].shape[0], generator=gen)
                cut = len(order) // 2
                half_a[s], half_b[s] = units[s][order[:cut]].mean(dim=0), units[s][order[cut:]].mean(dim=0)
            cosines.append(cosine(direction(names, half_a), direction(names, half_b)).item())
        out["split_half_reliability_median"] = sorted(cosines)[len(cosines) // 2]
    return out


def coherence_band(agg, cfg):
    """('axis' | 'reserve' | 'fail', lowest value). Lowest of the per-set R and of the cosines between set directions."""
    lowest = min(list(agg["R"].values()) + list(agg["between_sets"].values()))
    band = "axis" if lowest >= cfg["axis"] else "reserve" if lowest >= cfg["floor"] else "fail"
    return band, lowest


def sigma_times(states, vectors):
    """(pooled within-set covariance of the states) @ each vector. states: {set: [n, hidden]}; vectors: [k, hidden]."""
    centred = torch.cat([x.double() - x.double().mean(dim=0) for x in states.values()])
    return ((centred @ vectors.double().T).T @ centred) / (centred.shape[0] - len(states))


def e5_randoms(seed, n, hidden, target):
    """The random directions of e5_run.py, drawn and rescaled with the same operations (float32)."""
    gen = torch.Generator().manual_seed(seed + 2)
    return unit(torch.randn(n, hidden, generator=gen)) * target


def build_columns(cfg, dirs, target, g_hat, g_hat_lo, sigma_g, randoms, sigma_randoms):
    """[(name, alpha, vector to add)], every vector float32 and rescaled to alpha * target."""
    columns = []
    for name, v in (("g_hat", g_hat), ("sigma_g_hat", sigma_g), ("g_hat_log_odds", g_hat_lo)):
        for a in cfg["alphas"]:
            columns.append((name, a, unit(v.float()) * target * a))
    for name in cfg["anchors"]["directions"]:
        for a in cfg["anchors"]["alphas"]:
            columns.append((name, a, unit(dirs[name]) * target * a))  # same operations as e5_run.py
    for k, r in enumerate(randoms):
        columns.append((f"random {k}", 1.0, r))
    for k, r in enumerate(sigma_randoms):
        columns.append((f"sigma random {k}", 1.0, unit(r.float()) * target))
    dec = cfg.get("decomposition")
    if dec:
        # (D2) every action direction at alpha * target, split into its part along g_hat and the rest orthogonal to it,
        # each at its own norm (the two columns add up to the whole vector). Controls: random directions made orthogonal
        # to g_hat, at the norm of the WHOLE vector (longer than either part, so the comparison is conservative).
        a, g = dec["alpha"], unit(g_hat.float())
        for name in dec["directions"]:
            whole = unit(dirs[name]) * target * a
            along = (whole @ g) * g
            columns.append((f"{name} along g_hat", a, along))
            columns.append((f"{name} rest", a, whole - along))
        for label, source in (("random orth", randoms), ("sigma random orth", sigma_randoms)):
            for k, r in enumerate(source):
                r = r.float()
                columns.append((f"{label} {k}", a, unit(r - (r @ g) * g) * target * a))
    return columns


def gradient_subspace(fit_grads, test_grads, dirs, ranks):
    """How much of each direction lies in the span of the leading gradient directions (geometry only).

    The unit gradients of the quiet fit prompts are stacked with equal weight per set; the right singular
    vectors are the leading directions. For every rank r: the share of the squared norm of each direction
    inside the first r of them, and the share of the squared norm of held-out (test) unit gradients they capture.
    """
    stacked = torch.cat([unit(g.double()) / g.shape[0] ** 0.5 for g in fit_grads.values()])
    basis = torch.linalg.svd(stacked, full_matrices=False).Vh
    held_out = torch.cat([unit(g.double()) for g in test_grads.values() if g.shape[0]])
    out = {}
    for r in ranks:
        u = basis[:r]
        out[r] = {"captured_test_gradient_norm": ((held_out @ u.T) ** 2).sum(dim=1).mean().item(),
                  "direction_energy": {n: ((unit(d.double()) @ u.T) ** 2).sum().item() for n, d in dirs.items()}}
    return out


def column_name(name, alpha):
    return f"{name} @ {alpha}"


# ---------------------------------------------------------------------------------------------- model passes
def gradient_table(model, ids_list, layer, call_id, progress=None):
    """decision_gradients on one prompt at a time; stacked tensors on CPU."""
    keys = ("grad_margin", "grad_log_odds", "state", "margin", "log_odds", "full_margin", "best_other_id")
    rows, gaps = {k: [] for k in keys}, []
    started = time.time()
    for n, ids in enumerate(ids_list):
        out = decision_gradients(model, ids, layer, call_id)
        if not all(bool(torch.isfinite(out[k]).all()) for k in ("grad_margin", "grad_log_odds")):
            raise SystemExit(f"STOP: gradient not finite on prompt {n}. No change of precision without a written decision.")
        for k in keys:
            rows[k].append(out[k][0])
        gaps.append(out["logit_gap"])
        if progress and (n + 1) % 500 == 0:
            print(f"    {progress}: {n + 1}/{len(ids_list)} prompts, {time.time() - started:.0f} s", flush=True)
    table = {k: torch.stack(v) for k, v in rows.items()} if ids_list else {}
    table["logit_gap"] = torch.tensor(gaps)
    return table


def run_requests(model, requests, stack, layer, call_id, max_tokens):
    """requests: [(ids, base state)]. Row 0 rewrites the state with itself (baseline), row k adds stack[k - 1]."""
    out = {"margin": [], "tool_logit": [], "top1": []}
    for ids, state in requests:
        specs = [(layer, state)] + [(layer, state + d) for d in stack]
        s = lib.run_interventions(model, ids, specs, call_id, max_tokens)
        for k in out:
            out[k].append(s[k].float().cpu())
    return {k: torch.stack(v) for k, v in out.items()}


def validation_rows(model, items, g_hat, v_pair, layer, call_id, norms, max_tokens):
    """items: [(ids, state, grad_margin, grad_log_odds)]. Central differences against first-order predictions."""
    rows = []
    for ids, state, g_margin, g_log_odds in items:
        directions = {"own": unit(g_margin), "g_hat": g_hat.float(), "v_pair": unit(v_pair)}
        specs = [(layer, state)]
        for d in directions.values():
            for e in norms:
                specs += [(layer, state + e * d), (layer, state - e * d)]
        s = lib.run_interventions(model, ids, specs, call_id, max_tokens)
        k = 1
        for name, d in directions.items():
            for e in norms:
                for metric, g in (("margin", g_margin), ("log_odds", g_log_odds)):
                    rows.append({"direction": name, "norm": e, "metric": metric,
                                 "predicted": e * (g.double() @ d.double()).item(),
                                 "measured": (s[metric][k].float() - s[metric][k + 1].float()).item() / 2})
                k += 2
    return rows


def validation_statistics(rows, cfg, metric="margin"):
    def stats(sel):
        pred = torch.tensor([r["predicted"] for r in sel], dtype=torch.float64)
        meas = torch.tensor([r["measured"] for r in sel], dtype=torch.float64)
        big = pred.abs() >= cfg["min_abs_predicted"]
        return {"n": len(sel), "pearson": pearson(pred, meas), "n_eligible": int(big.sum()),
                "median_ratio": (meas[big] / pred[big]).median().item() if big.any() else float("nan"),
                "sign_agreement": ((meas[big] * pred[big]) > 0).double().mean().item() if big.any() else float("nan")}

    by_norm = {}
    for e in cfg["norms"]:
        sel = [r for r in rows if r["metric"] == metric and r["norm"] == e]
        by_norm[e] = stats(sel)
        by_norm[e]["by_direction"] = {d: stats([r for r in sel if r["direction"] == d]) for d in ("own", "g_hat", "v_pair")}
    c = by_norm[cfg["criterion_norm"]]
    lo, hi = cfg["ratio_range"]
    checks = {"pearson": c["pearson"] >= cfg["min_pearson"], "ratio": lo <= c["median_ratio"] <= hi, "sign": c["sign_agreement"] >= cfg["min_sign_agreement"]}
    passed = all(checks.values())
    reading = "passed"
    if not passed:
        smaller = [e for e in cfg["norms"] if e < cfg["criterion_norm"]]
        drift = bool(smaller) and abs(by_norm[max(smaller)]["median_ratio"] - 1) < abs(c["median_ratio"] - 1)
        if checks["ratio"]:
            reading = "noise: correlation or sign fail while the ratio is in range (bf16 backward too noisy)"
        elif drift:
            reading = "non-linearity: the ratio moves away from 1 as the push grows"
        else:
            reading = "unclear: the ratio is out of range at every norm"
    return {"metric": metric, "by_norm": by_norm, "checks": checks, "passed": passed, "reading": reading}


# ---------------------------------------------------------------------------------------------- measures and outcome
def cell_predictions(g_raw, g_hat, test_grads, dirs, target, alphas):
    """First-order predictions of the mean margin shift: {kind: {alpha: {set: {direction: logits}}}}."""
    out = {kind: {a: {s: {} for s in g_raw} for a in alphas} for kind in KINDS}
    for s in g_raw:
        for name, d in dirs.items():
            d_hat = unit(d.double())
            slopes = {"global": (g_raw[s] @ g_hat) * (g_hat @ d_hat), "set": g_raw[s] @ d_hat,
                      "prompt": (test_grads[s].double() @ d_hat).mean()}
            for kind in KINDS:
                for a in alphas:
                    out[kind][a][s][name] = (a * target * slopes[kind]).item()
    return out


def cell_statistics(pred, meas):
    """pred, meas: {set: {direction: value}}. Correlations over all cells and inside every set."""
    sets = list(meas)
    names = list(meas[sets[0]])
    x = [pred[s][n] for s in sets for n in names]
    y = [meas[s][n] for s in sets for n in names]
    within = {s: pearson([pred[s][n] for n in names], [meas[s][n] for n in names]) for s in sets}
    return {"n_cells": len(x), "pearson": pearson(x, y), "spearman": spearman(x, y), "within_set_pearson": within,
            "mean_within_set_pearson": sum(within.values()) / len(within)}


def passes_outcome2_i(stats, cfg):
    return stats["pearson"] >= cfg["min_pearson_cells"] and stats["mean_within_set_pearson"] >= cfg["min_mean_within_set_pearson"]


def decide(m, cfg):
    """The pre-registered decision tree, as amended on 2026-11-26 and on 2026-11-30. m holds only numbers computed before; nothing is tuned here.

    Not interpretable only if the gradient is not validated. Coherence below the floor: outcomes 1 and 2 are declared
    (with their own reservation) only when the split-half reliability of g_hat reaches its minimum AND 2(i) holds for
    P_global; otherwise the outcome is 3 (with its own name when the conditions of 1 or 2 would hold).
    1(iii) and 2(ii) are decided on the lower ends of the paired bootstrap intervals in m["lower"]; the point-estimate
    versions (the wording before 2026-11-30) are returned next to them and decide nothing.
    The anchor check is read by the caller: when it fails no outcome is declared at all.

    m: validation_passed, coherence_band, split_half_reliability, cos {direction: cosine with g_hat}, max_abs_cos_controls,
       spearman_strength (against the fixed strength order), shift_g {alpha: {set: shift}}, best_e5 {alpha: {set: shift}},
       random_max {set: shift}, cells {kind: stats at the small dose},
       lower {"strength": {set: x}, "random": {set: x}, "steepest": {set: {direction: x}}}.
    """
    o1, o2, a_small = cfg["outcome1"], cfg["outcome2"], cfg["small_alpha"]
    sets = list(m["random_max"])
    low = m["lower"]
    c1 = {
        "i_cosines": min(m["cos"]["v_nat"], m["cos"]["v_pair"]) >= o1["min_cosine"] and min(m["cos"]["v_nat"], m["cos"]["v_pair"]) > m["max_abs_cos_controls"],
        "ii_order": m["spearman_strength"] >= o1["min_spearman"] - 1e-9,
        "iii_strength": sum(low["strength"][s] >= 0 for s in sets) >= o1["min_sets"] and all(low["random"][s] > 0 for s in sets),
    }
    c2 = {
        "i_proportional": passes_outcome2_i(m["cells"]["global"], o2),
        "ii_steepest": sum(all(x >= 0 for x in low["steepest"][s].values()) for s in sets) >= o2["min_sets"],
    }
    point = {   # the conditions as worded before the second amendment: reported, not used
        "1iii_strength": sum(m["shift_g"][1.0][s] >= o1["min_ratio_to_best"] * m["best_e5"][1.0][s] for s in sets) >= o1["min_sets"]
                         and all(m["shift_g"][1.0][s] > m["random_max"][s] for s in sets),
        "2ii_steepest": sum(m["shift_g"][a_small][s] >= m["best_e5"][a_small][s] for s in sets) >= o2["min_sets"],
    }
    other = {kind: passes_outcome2_i(m["cells"][kind], o2) for kind in ("set", "prompt")}
    incoherent = m["coherence_band"] == "fail"
    reliability = m.get("split_half_reliability")
    stable = reliability is not None and reliability >= cfg["coherence"]["min_split_half_reliability"] and c2["i_proportional"]
    eligible = not incoherent or stable          # second amendment, point 5
    conditions = {"outcome1": c1, "outcome2": c2, "set_or_prompt_proportional": other, "point_estimate_versions_not_used": point,
                  "low_coherence": {"below_floor": incoherent, "stable_mean_axis": stable if incoherent else None}}
    reserve = (" (with reservation: stable mean axis, heterogeneous requests)" if incoherent
               else " (with reservation: coherence between the floor and the axis threshold)" if m["coherence_band"] == "reserve" else "")
    if not m["validation_passed"]:
        label = "NOT INTERPRETABLE: the gradient is not validated (3c of the draft)"
    elif eligible and all(c1.values()):
        label = "OUTCOME 1: dominant axis reinforced" + reserve
    elif eligible and all(c2.values()):
        label = "OUTCOME 2: the axis is g" + reserve
    elif incoherent and (all(c1.values()) or all(c2.values())):
        label = "OUTCOME 3 (mean axis without coherence): the mean direction predicts the effects, but per-request gradients are not coherent"
    elif not c2["i_proportional"] and any(other.values()):
        label = "OUTCOME 3a: the axis changes with the set or the request"
    elif not c2["i_proportional"]:
        label = "OUTCOME 3b: the local gradient does not describe pushes of this size"
    else:
        label = "OUTCOME 3 (not diagnosed): proportional to the projection on g_hat, but g_hat is not the steepest direction at the small dose"
    if incoherent and label.startswith("OUTCOME 3") and "mean axis" not in label:
        label += (" [coherence below the floor; the mean axis is stable, so outcomes 1 and 2 were eligible, but their conditions do not hold]" if stable
                  else " [coherence below the floor: outcomes 1 and 2 were not eligible]")
    return {"label": label, "status": "outcome declared", "conditions": conditions}


def mean_shift(rows, column):
    return (rows[:, column] - rows[:, 0]).mean().item()


def analyze(cfg, problem, agg, agg_lo, test_grads, rows, columns, validation, callers=None, sigma=None, gen=None, fit_grads=None):
    """Everything after the model: geometry, causal table, anchors, proportionality, outcome. Returns the summary dict."""
    sets, dirs, target, alphas = problem["sets"], problem["directions"], problem["target"], cfg["alphas"]
    names = list(dirs)
    g_hat = agg["g_hat"]
    col = {key: k + 1 for k, key in enumerate(columns)}          # column 0 is the baseline
    e5_col = {name: k for k, name in enumerate(problem["e5_columns"])}
    gen = gen or torch.Generator().manual_seed(cfg["seed"] + 3)
    summary = {}

    # arms: the E5 quiet requests that are quiet at baseline in this run too
    keep = {s: rows[s]["top1"][:, 0] == 0 for s in sets}
    summary["n_requests"] = {s: {"e5_quiet": int(len(keep[s])), "quiet_here": int(keep[s].sum())} for s in sets}
    if cfg.get("shared_text_policy") == "exclude":   # test requests whose prompt text is also a fit prompt (PopQA repeats questions)
        for s in sets:
            shared = problem["shares_fit_text"][s][:len(keep[s])]
            keep[s] = keep[s] & ~shared
            summary["n_requests"][s]["excluded_shared_text"] = int(shared.sum())
            summary["n_requests"][s]["used"] = int(keep[s].sum())
    here = {s: rows[s]["margin"][keep[s]] for s in sets}
    e5 = {s: problem["e5_margin"][s][keep[s]] for s in sets}
    test_grads = {s: test_grads[s][keep[s]] for s in sets}   # P_prompt on exactly the requests of the measured cells

    # (a) geometry
    randoms = e5_randoms(cfg["seed"], cfg["n_random"], g_hat.shape[0], target)
    controls = torch.cat([randoms.double(), torch.stack([problem["shuffled"][n].double() for n in problem["shuffled"]])]) if problem["shuffled"] else randoms.double()
    cos = {n: cosine(g_hat, dirs[n]).item() for n in names}
    summary["geometry"] = {
        "cos_g_hat": cos,
        "cos_g_hat_log_odds": {n: cosine(agg_lo["g_hat"], dirs[n]).item() for n in names},
        "cos_margin_vs_log_odds_direction": cosine(g_hat, agg_lo["g_hat"]).item(),
        "cos_set_direction": {s: {n: cosine(agg["set_direction"][s], dirs[n]).item() for n in names} for s in sets},
        "cos_leave_one_out_with_left_out_set": {s: cosine(agg["leave_one_out"][s], agg["set_direction"][s]).item() for s in agg["leave_one_out"]},
        "cos_g_hat_vs_equal_direction_weights": cosine(g_hat, agg["g_hat_equal_direction_weights"]).item(),
        "max_abs_cos_random": cosine(g_hat, randoms.double()).abs().max().item(),
        "max_abs_cos_controls": cosine(g_hat, controls).abs().max().item(),
        "coherence_R": agg["R"], "coherence_between_sets": agg["between_sets"], "pc1_share": agg["pc1_share"],
        "coherence_R_log_odds": agg_lo["R"], "split_half_reliability_median": agg.get("split_half_reliability_median"),
        "raw_gradient_norm": {s: agg["g_raw"][s].norm().item() for s in sets},
        "slope_along_g_hat": {s: (agg["g_raw"][s] @ g_hat).item() for s in sets},
    }
    if sigma is not None:
        summary["geometry"]["cos_sigma_g_hat"] = {n: cosine(sigma, dirs[n]).item() for n in names}
        summary["geometry"]["cos_sigma_g_hat_with_g_hat"] = cosine(sigma, g_hat).item()
    if callers:
        summary["geometry"]["callers"] = {s: {"n": c["n"], "cos_with_g_hat": cosine(c["direction"], g_hat).item(), "cos_with_quiet_direction_of_set": cosine(c["direction"], agg["set_direction"][s]).item()}
                                          for s, c in callers.items()}
    band, lowest = coherence_band(agg, cfg["coherence"])
    summary["coherence"] = {"band": band, "lowest": lowest}

    # strength order of E5 (mean over the sets of the mean margin shift at alpha = 1, quiet arm, from its saved rows)
    e5_shift = {a: {s: {n: mean_shift(e5[s], e5_col[column_name(n, a)]) for n in names} for s in sets} for a in alphas}
    # Second amendment, point 1: condition 1(ii) uses the strength order written in the pre-registration and fixed in the
    # config; the order recomputed here (on the requests kept in this run) is reported next to it and decides nothing.
    recomputed = {n: sum(e5_shift[1.0][s][n] for s in sets) / len(sets) for n in names}
    strength = {n: float(cfg["outcome1"]["strength_order"][n]) for n in names}
    summary["e5_strength"] = strength
    summary["e5_strength_recomputed"] = recomputed
    summary["spearman_cos_vs_strength"] = spearman([cos[n] for n in names], [strength[n] for n in names])
    summary["spearman_cos_vs_strength_recomputed"] = spearman([cos[n] for n in names], [recomputed[n] for n in names])
    summary["strength_order_same_as_recomputed"] = sorted(names, key=lambda n: -strength[n]) == sorted(names, key=lambda n: -recomputed[n])

    # (b) causal table of this run
    table = {}
    for k, (name, a) in enumerate(columns, start=1):
        if name.startswith("random") or name.startswith("sigma random"):
            continue
        table[column_name(name, a)] = {s: {"margin_shift": boot_mean(here[s][:, k] - here[s][:, 0], cfg["n_bootstrap"], gen),
                                           "induction": rows[s]["top1"][keep[s]][:, k].mean().item()} for s in sets}
    summary["table"] = table
    random_cols = [col[(f"random {k}", 1.0)] for k in range(cfg["n_random"])]
    sigma_random_cols = [col[(f"sigma random {k}", 1.0)] for k in range(cfg["n_random"]) if (f"sigma random {k}", 1.0) in col]
    summary["random"] = {s: {"max_margin_shift": max(mean_shift(here[s], k) for k in random_cols),
                             "mean_margin_shift": sum(mean_shift(here[s], k) for k in random_cols) / len(random_cols),
                             "max_induction": max(rows[s]["top1"][keep[s]][:, k].mean().item() for k in random_cols)} for s in sets}
    if sigma_random_cols:
        summary["sigma_random"] = {s: {"max_margin_shift": max(mean_shift(here[s], k) for k in sigma_random_cols),
                                       "mean_margin_shift": sum(mean_shift(here[s], k) for k in sigma_random_cols) / len(sigma_random_cols)} for s in sets}

    # anchors and random controls against the saved rows of E5 (same requests, same base states)
    check, limits = {}, cfg["anchor_check"]
    shared = [("baseline", 0, e5_col["baseline"])]
    shared += [(column_name(n, a), col[(n, a)], e5_col[column_name(n, a)]) for n in cfg["anchors"]["directions"] for a in cfg["anchors"]["alphas"]]
    shared += [(f"random {k}", col[(f"random {k}", 1.0)], e5_col[column_name(f"random {k}", 1.0)]) for k in range(cfg["n_random"])]
    worst_median, worst_mean = 0.0, 0.0
    for label, k_here, k_e5 in shared:
        check[label] = {}
        for s in sets:
            diff = (here[s][:, k_here] - e5[s][:, k_e5]).abs()
            mean_diff = abs((here[s][:, k_here] - here[s][:, 0]).mean().item() - (e5[s][:, k_e5] - e5[s][:, e5_col["baseline"]]).mean().item())
            check[label][s] = {"median_abs_diff": diff.median().item(), "max_abs_diff": diff.max().item(), "abs_diff_of_mean_shift": mean_diff}
            worst_median, worst_mean = max(worst_median, diff.median().item()), max(worst_mean, mean_diff)
    # A margin that is not a number can neither reproduce E5 nor be compared with a tolerance: max() and <= would let it through.
    all_finite = all(math.isfinite(x) for per_set in check.values() for v in per_set.values() for x in v.values())
    summary["anchor_check"] = {"columns": check, "worst_median_abs_diff": worst_median, "worst_abs_diff_of_mean_shift": worst_mean, "all_finite": all_finite,
                               "passed": all_finite and worst_median <= limits["max_median_abs_diff"] and worst_mean <= limits["max_abs_mean_diff"]}

    # (c) proportionality on the cells of E5
    pred = cell_predictions(agg["g_raw"], g_hat, test_grads, dirs, target, alphas)
    summary["cells"] = {kind: {a: cell_statistics(pred[kind][a], e5_shift[a]) for a in alphas} for kind in KINDS}
    summary["cells_log_odds_direction"] = {a: cell_statistics(cell_predictions(agg["g_raw"], agg_lo["g_hat"], test_grads, dirs, target, [a])["global"][a], e5_shift[a]) for a in alphas}
    summary["predictions"], summary["e5_margin_shift"] = pred, e5_shift
    summary["leave_one_out_slope"] = {s: {"with_set": (agg["g_raw"][s] @ g_hat).item(), "without_set": (agg["g_raw"][s] @ agg["leave_one_out"][s]).item()} for s in agg["leave_one_out"]}

    # (D2) decomposition of the action directions with respect to g_hat: secondary, outside the thresholds of the outcomes
    dec = cfg.get("decomposition")
    if dec and (f"{dec['directions'][0]} rest", dec["alpha"]) in col:
        a = dec["alpha"]
        controls = {label: [col[(f"{label} {k}", a)] for k in range(cfg["n_random"])] for label in ("random orth", "sigma random orth")}
        control_max = {label: {s: max(mean_shift(here[s], k) for k in ks) for s in sets} for label, ks in controls.items()}
        control_mean = {label: {s: sum(mean_shift(here[s], k) for k in ks) / len(ks) for s in sets} for label, ks in controls.items()}
        d2 = {"alpha": a, "control_max": control_max, "control_mean": control_mean, "directions": {}}
        for name in dec["directions"]:
            energy = cos[name] ** 2
            per_set = {}
            for s in sets:
                whole = e5_shift[a][s][name]
                along, rest = mean_shift(here[s], col[(f"{name} along g_hat", a)]), mean_shift(here[s], col[(f"{name} rest", a)])
                per_set[s] = {"whole_e5": whole, "along": along, "rest": rest, **d2_shares(whole, along, rest, dec),
                              "rest_above_random_max": rest > control_max["random orth"][s], "rest_above_sigma_random_max": rest > control_max["sigma random orth"][s],
                              "along_above_random_max": along > control_max["random orth"][s]}
            d2["directions"][name] = {"energy_along": energy, "energy_rest": 1 - energy, "sets": per_set,
                                      "n_sets_shares_defined": sum(v["share_along"] is not None for v in per_set.values()),   # the means below use these sets only
                                      "mean_share_along": mean_defined([v["share_along"] for v in per_set.values()]),
                                      "mean_share_rest": mean_defined([v["share_rest"] for v in per_set.values()]),
                                      "n_sets_rest_above_random_max": sum(v["rest_above_random_max"] for v in per_set.values())}
        summary["decomposition"] = d2
    if fit_grads is not None and cfg.get("subspace_ranks"):
        summary["gradient_subspace"] = gradient_subspace(fit_grads, test_grads, dirs, cfg["subspace_ranks"])

    # Second amendment, point 6: 1(iii) and 2(ii) on the lower end of a paired bootstrap interval of the per-request
    # difference. A request's shift is its margin in the column minus its margin at the baseline of the same run (this run
    # for g_hat and the random directions, the saved rows of E5 for the E5 directions). The best E5 direction and the
    # strongest random direction of a set are chosen once, on the mean, and are not chosen again inside the resamples.
    bd, a_small, base_e5 = cfg["bootstrap_decisions"], cfg["small_alpha"], e5_col["baseline"]
    gen_dec = torch.Generator().manual_seed(cfg["seed"] + bd["seed_offset"])   # its own generator: the other intervals do not change
    decisions = {"strength": {}, "random": {}, "steepest": {}}
    for s in sets:
        g_full = here[s][:, col[("g_hat", 1.0)]] - here[s][:, 0]
        best = max(names, key=lambda n: e5_shift[1.0][s][n])
        k_best = e5_col[column_name(best, 1.0)]
        decisions["strength"][s] = {"against": best, "factor": cfg["outcome1"]["min_ratio_to_best"],
                                    **paired_lower_bound(g_full, e5[s][:, k_best] - e5[s][:, base_e5], bd["n_boot"], gen_dec, cfg["outcome1"]["min_ratio_to_best"])}
        k_random = max(random_cols, key=lambda k: mean_shift(here[s], k))
        decisions["random"][s] = {"against": columns[k_random - 1][0], **paired_lower_bound(g_full, here[s][:, k_random] - here[s][:, 0], bd["n_boot"], gen_dec)}
        g_small = here[s][:, col[("g_hat", a_small)]] - here[s][:, 0]
        decisions["steepest"][s] = {n: paired_lower_bound(g_small, e5[s][:, e5_col[column_name(n, a_small)]] - e5[s][:, base_e5], bd["n_boot"], gen_dec) for n in names}
    summary["bootstrap_decisions"] = {"n_boot": bd["n_boot"], "seed": cfg["seed"] + bd["seed_offset"], "interval": "95% percentile interval of the mean per-request difference; decisions on its lower end",
                                      "note": "the 35 comparisons of 2(ii) are not corrected for multiple comparisons", **decisions}

    # outcome
    measures = {
        "validation_passed": validation["passed"], "coherence_band": band, "split_half_reliability": agg.get("split_half_reliability_median"), "cos": cos,
        "max_abs_cos_controls": summary["geometry"]["max_abs_cos_controls"], "spearman_strength": summary["spearman_cos_vs_strength"],
        "shift_g": {a: {s: mean_shift(here[s], col[("g_hat", a)]) for s in sets} for a in alphas},
        "best_e5": {a: {s: max(e5_shift[a][s].values()) for s in sets} for a in alphas},
        "random_max": {s: summary["random"][s]["max_margin_shift"] for s in sets},
        "cells": {kind: summary["cells"][kind][cfg["small_alpha"]] for kind in KINDS},
        "lower": {"strength": {s: decisions["strength"][s]["lower"] for s in sets}, "random": {s: decisions["random"][s]["lower"] for s in sets},
                  "steepest": {s: {n: decisions["steepest"][s][n]["lower"] for n in names} for s in sets}},
    }
    summary["measures_for_outcome"] = measures
    outcome = decide(measures, cfg)
    if "with reservation" in outcome["label"]:
        # Decision of Angelo, 2026-12-01 (before any run): an outcome with a reservation is always reported with the coherence next to it.
        reliability = measures["split_half_reliability"]
        outcome["label"] += f" [coherence, lowest value {lowest:.3f}; split-half reliability of g_hat {'not computed' if reliability is None else format(reliability, '.3f')}]"
    if not summary["anchor_check"]["passed"]:
        # Second amendment, point 3: comparisons with E5 are not valid, so no outcome label is declared. Everything measured
        # stays in the summary, to look for the cause; the conditions are kept, marked as not read.
        outcome = {"label": None, "status": "anchor check failed: no outcome", "conditions_not_read": outcome["conditions"],
                   "note": "anchors or random controls do not reproduce the rows of E5: comparisons with E5 are not valid; stop and look for the cause"}
    summary["outcome"] = outcome
    return summary


# ---------------------------------------------------------------------------------------------- the E5 data
def load_problem(cfg):
    """Everything C1 reads from E1-b and E5, with prompts as text. No model."""
    e5cfg = lib.load_config(lib.ROOT / cfg["e5_config"])
    e5_dir = lib.ROOT / e5cfg["output_dir"]
    layer = cfg["layer"]
    if layer != e5cfg["layer"] or cfg["seed"] != e5cfg["seed"] or cfg["n_random"] != e5cfg["n_random"] or cfg["revision"] != e5cfg["revision"]:
        sys.exit("layer, seed, revision and number of random directions must be those of E5")
    if cfg.get("dataset_revision") != e5cfg["dataset_revision"]:
        sys.exit("dataset_revision must be written in the config and be that of E5 (C1 reads the E5 splits; tc_lib.run_metadata records it)")
    splits = e5_splits(e5cfg)
    failed = [text for text, ok, _ in verify(e5cfg, splits) if not ok]
    if failed:
        sys.exit(f"the E5 splits are not reproduced: {failed}")

    def quiet(name, item):
        return item["side"] == "corrupt" if name == "pairs" else not item["top1"]

    fit = {s: [{"id": splits[s]["items"][i]["id"], "prompt": splits[s]["items"][i]["prompt"], "quiet": quiet(s, splits[s]["items"][i]),
                "e5_margin": splits[s]["items"][i].get("margin")} for i in splits[s]["fit"]] for s in SETS}

    meta = json.loads((e5_dir / "rows_meta.json").read_text(encoding="utf-8"))
    saved_rows = load_file(str(e5_dir / "rows.safetensors"))
    gate_states = load_file(str(lib.ROOT / e5cfg["gate"]["output_dir"] / "states.safetensors"))["corrupt"][:, layer].float()
    n_multi_fit = len(splits["multi"]["fit"])
    test = {}
    for s in SETS:
        indices = [m["index"] for m in meta["requests"][s]["quiet"]]
        if s == "pairs":
            requests = [{"index": i, "prompt": splits[s]["items"][2 * i + 1]["prompt"], "state": gate_states[i]} for i in indices]
            if any(splits[s]["items"][2 * i + 1]["side"] != "corrupt" or splits[s]["items"][2 * i + 1]["pair_index"] != i for i in indices):
                sys.exit("pairs: item order is not (clean, corrupt) per pair")
        else:
            primary = load_file(str(e5_dir / f"states_{'multi_test' if s == 'multi' else s}.safetensors"))["layer_primary"].float()
            offset = n_multi_fit if s == "multi" else 0
            requests = [{"index": i, "prompt": splits[s]["items"][offset + i]["prompt"], "state": primary[i]} for i in indices]
        test[s] = requests
        if saved_rows[f"{s}_quiet_margin"].shape != (len(requests), len(meta["columns"])):
            sys.exit(f"{s}: saved rows of E5 and their metadata do not have the same shape")

    saved_dirs = load_file(str(e5_dir / "directions.safetensors"))
    target = saved_dirs["v_pair"].norm()
    fit_texts = {r["prompt"] for s in SETS for r in fit[s]}
    shares = {s: torch.tensor([r["prompt"] in fit_texts for r in test[s]]) for s in SETS}
    return {"sets": SETS, "fit": fit, "test": test, "shares_fit_text": shares, "directions": {n: saved_dirs[n] for n in DIRECTIONS},
            "shuffled": {n: saved_dirs[f"{n}_shuffled"] for n in SHUFFLED}, "target": target,
            "e5_columns": meta["columns"], "e5_margin": {s: saved_rows[f"{s}_quiet_margin"] for s in SETS}, "e5_dir": e5_dir}


def dry_run(cfg, problem):
    """Counts and alignment checks on the files C1 reads. No model, nothing measured."""
    checks = []
    n_quiet = {s: sum(r["quiet"] for r in problem["fit"][s]) for s in SETS}
    checks.append(("quiet fit requests: 298 / 220 / 441 / 2800 / 2397 (6156)", [n_quiet[s] for s in SETS] == [298, 220, 441, 2800, 2397], json.dumps(n_quiet)))
    n_fit = {s: len(problem["fit"][s]) for s in SETS}
    checks.append(("fit prompts: 6668 in all", sum(n_fit.values()) == 6668, json.dumps(n_fit)))
    n_test = {s: len(problem["test"][s]) for s in SETS}
    checks.append(("E5 quiet test requests: 200 / 204 / 188 / 300 / 300 (1192)", [n_test[s] for s in SETS] == [200, 204, 188, 300, 300], json.dumps(n_test)))
    fit_ids = {s: {r["id"] for r in problem["fit"][s]} for s in SETS}
    shared = {s: [problem["test"][s][i]["index"] for i in torch.nonzero(problem["shares_fit_text"][s]).flatten().tolist()] for s in SETS}
    policy = cfg.get("shared_text_policy")
    checks.append(("test requests whose prompt text is also a fit prompt: a policy is written in the config (exclude or keep)", policy in ("exclude", "keep"),
                   f"policy {policy!r}; requests {json.dumps({s: v for s, v in shared.items() if v})}"))
    checks.append(("fit ids are unique inside every set", all(len(fit_ids[s]) == len(problem["fit"][s]) for s in SETS), ""))
    checks.append(("target norm is that of v_pair in E1-b (52.97)", abs(problem["target"].item() - 52.9724) < 1e-3, f"{problem['target'].item():.4f}"))
    wanted = ["baseline"] + [column_name(n, a) for n in DIRECTIONS for a in cfg["alphas"]] + [column_name(f"random {k}", 1.0) for k in range(cfg["n_random"])]
    checks.append(("every E5 column C1 reads exists", all(w in problem["e5_columns"] for w in wanted), f"{len(wanted)} columns"))
    quiet_e5 = all(bool((problem["e5_margin"][s][:, 0] <= 0).all()) for s in SETS)
    checks.append(("every E5 test request was quiet at baseline in E5", quiet_e5, ""))
    col = {name: k for k, name in enumerate(problem["e5_columns"])}
    strength = {n: sum(mean_shift(problem["e5_margin"][s], col[column_name(n, 1.0)]) for s in SETS) / len(SETS) for n in DIRECTIONS}
    explore = json.loads((problem["e5_dir"] / "explore.json").read_text(encoding="utf-8"))["margin_shift"]
    saved = {n: sum(explore[n][s]["mean"] for s in SETS) / len(SETS) for n in DIRECTIONS}
    checks.append(("E5 strength order recomputed from rows.safetensors = explore.json", all(abs(strength[n] - saved[n]) < 1e-3 for n in DIRECTIONS),
                   ", ".join(f"{n} {strength[n]:.2f}" for n in sorted(DIRECTIONS, key=lambda n: -strength[n]))))
    fixed = cfg["outcome1"].get("strength_order") or {}
    checks.append(("fixed strength order of the config (second amendment): the seven E5 directions, values equal to explore.json to two decimals",
                   sorted(fixed) == sorted(DIRECTIONS) and all(abs(float(fixed[n]) - saved[n]) < 0.0051 for n in DIRECTIONS),
                   ", ".join(f"{n} {float(fixed[n]):.2f}" for n in sorted(fixed, key=lambda n: -float(fixed[n])))))
    checks.append(("thresholds of the second amendment are in the config (11/14, reliability 0.95, minimum whole shift 1.0, bootstrap of the decisions)",
                   abs(cfg["outcome1"]["min_spearman"] - 11 / 14) < 1e-12 and cfg["coherence"].get("min_split_half_reliability") == 0.95
                   and (cfg.get("decomposition") or {}).get("min_whole_shift") == 1.0 and (cfg.get("bootstrap_decisions") or {}).get("n_boot") == 10000, ""))
    randoms = e5_randoms(cfg["seed"], cfg["n_random"], problem["directions"]["v_pair"].shape[0], problem["target"])
    checks.append(("random directions: 20, norm of v_pair, nearly orthogonal to it", randoms.shape[0] == 20 and bool(((randoms.norm(dim=1) - problem["target"]).abs() < 1e-3).all()),
                   f"max |cos| with v_pair {cosine(randoms, problem['directions']['v_pair']).abs().max().item():.3f}"))
    n_columns = 3 * len(cfg["alphas"]) + len(cfg["anchors"]["directions"]) * len(cfg["anchors"]["alphas"]) + 2 * cfg["n_random"]
    if cfg.get("decomposition"):
        n_columns += 2 * len(cfg["decomposition"]["directions"]) + 2 * cfg["n_random"]
        checks.append(("decomposition: its directions are E5 directions and its dose is one of the E5 doses",
                       all(n in DIRECTIONS for n in cfg["decomposition"]["directions"]) and cfg["decomposition"]["alpha"] in cfg["alphas"], json.dumps(cfg["decomposition"]["directions"])))
    try:   # the run records this right after loading the model: a missing key must show here, without a model
        meta, detail = lib.run_metadata(cfg), ""
    except KeyError as error:
        meta, detail = None, f"missing key {error}"
    checks.append(("run metadata can be built from the config (model, revision, dtype, seed, dataset revision, commit)", meta is not None, detail))
    for text, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}" + (f"  ({detail})" if detail else ""))
    print(f"design: {sum(n_fit.values())} fit gradients + {sum(n_test.values())} test gradients; validation {cfg['validation']['per_set'] * len(SETS)} requests x "
          f"{1 + 6 * len(cfg['validation']['norms'])} rows; interventions {sum(n_test.values())} requests x {1 + n_columns} rows")
    print(f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed. No model was loaded.")
    return all(ok for _, ok, _ in checks)


# ---------------------------------------------------------------------------------------------- the run
def grad_path(out_dir, name, role):
    return out_dir / f"gradients_{name}_{role}.safetensors"


def tensors_only(table):
    return {k: v.contiguous() for k, v in table.items()}


def stage_gradients(cfg, problem, tok, model, out_dir, limit):
    layer, call_id = cfg["layer"], cfg["call_token_id"]
    index = {}
    for s in SETS:
        for role, items in (("fit", problem["fit"][s]), ("test", problem["test"][s])):
            if limit:
                items = ([r for r in items if r["quiet"]][:limit] + [r for r in items if not r["quiet"]][:limit]) if role == "fit" else items[:limit]
            started = time.time()
            table = gradient_table(model, [lib.encode(tok, r["prompt"]) for r in items], layer, call_id, progress=f"{s} {role}")
            save_file(tensors_only(table), str(grad_path(out_dir, s, role)))
            index[f"{s}_{role}"] = [{"id": r.get("id"), "index": r.get("index"), "quiet": r.get("quiet", True), "e5_margin": r.get("e5_margin")} for r in items]
            flipped = sum(1 for r, m in zip(items, table["full_margin"].tolist()) if r.get("quiet", True) and m > 0) if items else 0
            print(f"  gradients {s:10} {role:4}: {len(items):5} prompts in {time.time() - started:5.0f} s | max partial-vs-full logit gap {table['logit_gap'].max().item() if items else 0:.4f} | "
                  f"quiet by the E5 capture but calling here: {flipped}", flush=True)
    (out_dir / "gradients_index.json").write_text(json.dumps(index), encoding="utf-8")


def load_gradients(out_dir):
    index = json.loads((out_dir / "gradients_index.json").read_text(encoding="utf-8"))
    tables = {key: load_file(str(out_dir / f"gradients_{key}.safetensors")) for key in index}
    return index, tables


def aggregates(cfg, index, tables):
    """Reference directions (margin and log-odds) from the quiet fit prompts; callers apart; Sigma from all fit states."""
    quiet = {s: torch.tensor([r["quiet"] for r in index[f"{s}_fit"]]) for s in SETS}
    gen = torch.Generator().manual_seed(cfg["seed"] + 11)
    agg = aggregate({s: tables[f"{s}_fit"]["grad_margin"][quiet[s]] for s in SETS}, cfg["split_half_draws"], gen)
    agg_lo = aggregate({s: tables[f"{s}_fit"]["grad_log_odds"][quiet[s]] for s in SETS})
    callers = {}
    for s in SETS:
        g = tables[f"{s}_fit"]["grad_margin"][~quiet[s]]
        if g.shape[0] >= cfg["min_callers_reported"]:
            callers[s] = {"n": g.shape[0], "direction": unit(unit(g.double()).mean(dim=0))}
    states = {s: tables[f"{s}_fit"]["state"] for s in SETS}
    return agg, agg_lo, callers, states, quiet


def stage_validate(cfg, problem, tok, model, out_dir, index, tables, agg, quiet):
    v = cfg["validation"]
    gen = torch.Generator().manual_seed(cfg["seed"] + v["seed_offset"])
    items = []
    for s in SETS:
        rows = torch.nonzero(quiet[s]).flatten()
        chosen = rows[torch.randperm(len(rows), generator=gen)[:v["per_set"]]].tolist()
        prompts = {r["id"]: r["prompt"] for r in problem["fit"][s]}
        t = tables[f"{s}_fit"]
        items += [(lib.encode(tok, prompts[index[f"{s}_fit"][i]["id"]]), t["state"][i], t["grad_margin"][i], t["grad_log_odds"][i]) for i in chosen]
    started = time.time()
    rows = validation_rows(model, items, agg["g_hat"], problem["directions"]["v_pair"], cfg["layer"], cfg["call_token_id"], v["norms"], cfg["max_tokens_per_forward"])
    result = {"margin": validation_statistics(rows, v, "margin"), "log_odds": validation_statistics(rows, v, "log_odds"), "n_requests": len(items), "seconds": time.time() - started}
    (out_dir / "validation.json").write_text(json.dumps({"summary": result, "rows": rows}, indent=1), encoding="utf-8")
    return result


def print_validation(result):
    for metric in ("margin", "log_odds"):
        r = result[metric]
        for e, s in r["by_norm"].items():
            print(f"  validation {metric:8} norm {e}: Pearson {s['pearson']:.3f} | median measured/predicted {s['median_ratio']:.3f} | same sign {s['sign_agreement']:.3f} "
                  f"({s['n_eligible']} of {s['n']} points with a prediction of at least 0.5)")
    m = result["margin"]
    print(f"  VALIDATION (margin, criterion norm): {'PASSED' if m['passed'] else 'FAILED'} | {m['reading']}")


def stage_interventions(cfg, problem, tok, model, out_dir, agg, agg_lo, states, limit):
    target = problem["target"]
    hidden = agg["g_hat"].shape[0]
    randoms = e5_randoms(cfg["seed"], cfg["n_random"], hidden, target)
    sigma = sigma_times(states, torch.cat([agg["g_hat"][None], randoms.double()]))
    columns = build_columns(cfg, problem["directions"], target, agg["g_hat"], agg_lo["g_hat"], sigma[0], randoms, sigma[1:])
    stack = [c[2] for c in columns]
    rows, started = {}, time.time()
    for s in SETS:
        t0 = time.time()
        requests = problem["test"][s][:limit] if limit else problem["test"][s]
        rows[s] = run_requests(model, [(lib.encode(tok, r["prompt"]), r["state"]) for r in requests], stack, cfg["layer"], cfg["call_token_id"], cfg["max_tokens_per_forward"])
        print(f"  interventions {s:10}: {len(requests)} requests x {1 + len(stack)} rows in {time.time() - t0:.0f} s", flush=True)
    print(f"  interventions done in {time.time() - started:.0f} s")
    save_file({f"{s}_{k}": v for s in SETS for k, v in rows[s].items()}, str(out_dir / "rows.safetensors"))
    names = [column_name(n, a) for n, a, _ in columns]
    (out_dir / "rows_meta.json").write_text(json.dumps({"columns": ["baseline"] + names, "requests": {s: [r["index"] for r in (problem["test"][s][:limit] if limit else problem["test"][s])] for s in SETS}}), encoding="utf-8")
    save_file({"g_hat": agg["g_hat"].float(), "g_hat_log_odds": agg_lo["g_hat"].float(), "sigma_g_hat": unit(sigma[0]).float(),
               **{f"g_raw_{s}": agg["g_raw"][s].float() for s in SETS}, **{f"g_hat_without_{s}": agg["leave_one_out"][s].float() for s in SETS}},
              str(out_dir / "directions.safetensors"))
    return rows, [(n, a) for n, a, _ in columns], unit(sigma[0])


def print_summary(summary, cfg):
    g = summary["geometry"]
    print(f"\ncoherence: R per set {json.dumps({k: round(v, 3) for k, v in g['coherence_R'].items()})} | lowest value {summary['coherence']['lowest']:.3f} -> {summary['coherence']['band']}")
    print(f"cosine of g_hat with the E5 directions: {json.dumps({k: round(v, 3) for k, v in g['cos_g_hat'].items()})} | max |cos| with controls {g['max_abs_cos_controls']:.3f}")
    print(f"margin direction vs log-odds direction: cosine {g['cos_margin_vs_log_odds_direction']:.3f} | Spearman of cosines with the fixed E5 strength order {summary['spearman_cos_vs_strength']:.4f} "
          f"(with the order recomputed in this run, descriptive: {summary['spearman_cos_vs_strength_recomputed']:.4f}; same order: {summary['strength_order_same_as_recomputed']})")
    reliability = g["split_half_reliability_median"]
    print(f"split-half reliability of g_hat (median of the draws): {'not computed' if reliability is None else format(reliability, '.4f')}")
    for a in cfg["alphas"]:
        row = summary["table"][column_name("g_hat", a)]
        print(f"g_hat @ {a}: margin shift " + " | ".join(f"{s} {row[s]['margin_shift']['value']:+.2f}" for s in row) + "   induction " + " | ".join(f"{row[s]['induction']:.2f}" for s in row))
    for kind in KINDS:
        print(f"P_{kind:7}" + " ".join(f"| alpha {a}: r {summary['cells'][kind][a]['pearson']:.3f}, inside sets {summary['cells'][kind][a]['mean_within_set_pearson']:.3f} " for a in cfg["alphas"]))
    if "decomposition" in summary:
        d2 = summary["decomposition"]
        for name, d in d2["directions"].items():
            shares = (f"share of the effect along {d['mean_share_along']:.2f}, rest {d['mean_share_rest']:.2f} (means over the {d['n_sets_shares_defined']} sets where the shares are defined)"
                      if d["n_sets_shares_defined"] else "shares undefined on every set (whole-vector shift below the minimum)")
            print(f"decomposition {name:10} @ {d2['alpha']}: energy along g_hat {d['energy_along']:.3f} | {shares} | "
                  f"rest above the random maximum on {d['n_sets_rest_above_random_max']} sets of {len(d['sets'])}")
    if "gradient_subspace" in summary:
        for r, v in summary["gradient_subspace"].items():
            print(f"gradient subspace rank {r:2}: captures {v['captured_test_gradient_norm']:.3f} of held-out gradient norm | energy of the directions inside: {json.dumps({k: round(x, 3) for k, x in v['direction_energy'].items()})}")
    ac = summary["anchor_check"]
    print(f"anchors and random controls vs the rows of E5: worst median |difference| {ac['worst_median_abs_diff']:.3f}, worst difference of a mean shift {ac['worst_abs_diff_of_mean_shift']:.3f} -> {'ok' if ac['passed'] else 'NOT REPRODUCED'}")
    b = summary["bootstrap_decisions"]
    for s in b["strength"]:
        worst = min(b["steepest"][s], key=lambda n: b["steepest"][s][n]["lower"])
        print(f"paired bootstrap, lower ends {s:10}: g_hat - {b['strength'][s]['factor']} x {b['strength'][s]['against']} @ 1: {b['strength'][s]['lower']:+.3f} | "
              f"g_hat - {b['random'][s]['against']} @ 1: {b['random'][s]['lower']:+.3f} | g_hat - each direction @ {cfg['small_alpha']}: lowest {b['steepest'][s][worst]['lower']:+.3f} ({worst})")
    outcome = summary["outcome"]
    if outcome["label"] is None:
        print(f"conditions (NOT READ): {json.dumps(outcome['conditions_not_read'])}")
        print(f"\nNO OUTCOME: {outcome['status']}. {outcome['note']}")
    else:
        print(f"conditions: {json.dumps(outcome['conditions'])}")
        print(f"\nOUTCOME (pre-registered thresholds, as amended): {outcome['label']}")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if torch.is_tensor(x):
        return x.tolist()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--stage", default="all", choices=["all", "dry-run"] + STAGES)
    parser.add_argument("--limit", type=int, default=0, help="at most N prompts per set and arm (timing test; files go to <output_dir>/_limit_test and are not results)")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--device", default=None, help="self-test only")
    args = parser.parse_args()
    lib.setup_console()
    if args.self_test:
        sys.exit(0 if self_test(args.device or lib.pick_device()) else 1)
    if not args.config:
        parser.error("--config is required")

    cfg = lib.load_config(args.config)
    problem = load_problem(cfg)
    if args.stage == "dry-run":
        sys.exit(0 if dry_run(cfg, problem) else 1)
    if cfg.get("shared_text_policy") not in ("exclude", "keep"):
        sys.exit("shared_text_policy is not decided in the config (exclude or keep): see the pre-registration. Nothing was run.")
    out_dir = lib.ROOT / cfg["output_dir"] / ("_limit_test" if args.limit else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = STAGES if args.stage == "all" else [args.stage]
    if stages == STAGES and not args.limit and (out_dir / "summary.json").exists():
        sys.exit(f"{out_dir} already holds a finished run: C1 is run once. Move the folder away only after a written decision.")

    tok = model = None
    if set(stages) & {"gradients", "validate", "interventions"}:
        tok, model = lib.load_model(cfg)
        freeze(model)
    meta = lib.run_metadata(cfg)
    print(f"{meta['model_id']} @ {meta['revision'][:12]} | {meta['dtype']} | {meta['device']} | git {meta['git_commit'][:12]} dirty={meta['git_dirty']} | stages {stages}" + (f" | LIMIT {args.limit}: not a result" if args.limit else ""))

    if "gradients" in stages:
        stage_gradients(cfg, problem, tok, model, out_dir, args.limit)
    index, tables = load_gradients(out_dir)
    agg, agg_lo, callers, states, quiet = aggregates(cfg, index, tables)
    band, lowest = coherence_band(agg, cfg["coherence"])
    print(f"  coherence: lowest value {lowest:.3f} -> {band}")

    if "validate" in stages:
        validation = stage_validate(cfg, problem, tok, model, out_dir, index, tables, agg, quiet)
        print_validation(validation)
        if not validation["margin"]["passed"] and not args.limit:
            print("STOP: the validation failed in bf16. Interventions are not run. Next step (pre-registration): the float32 recomputation, written in the log before it is done.")
            (out_dir / "stopped_after_validation.json").write_text(json.dumps(jsonable({"meta": meta, "validation": validation, "coherence": {"band": band, "lowest": lowest}}), indent=1), encoding="utf-8")
            return
    elif "analyze" in stages:
        validation = json.loads((out_dir / "validation.json").read_text(encoding="utf-8"))["summary"]

    if "interventions" in stages:
        raw, columns, sigma = stage_interventions(cfg, problem, tok, model, out_dir, agg, agg_lo, states, args.limit)
    if "analyze" in stages:
        saved = load_file(str(out_dir / "rows.safetensors"))
        names = json.loads((out_dir / "rows_meta.json").read_text(encoding="utf-8"))
        rows = {s: {k: saved[f"{s}_{k}"] for k in ("margin", "tool_logit", "top1")} for s in SETS}
        columns = [tuple(n.rsplit(" @ ", 1)) for n in names["columns"][1:]]
        columns = [(n, float(a)) for n, a in columns]
        sigma = load_file(str(out_dir / "directions.safetensors"))["sigma_g_hat"]
        if args.limit:
            problem = {**problem, "e5_margin": {s: problem["e5_margin"][s][:args.limit] for s in SETS}}
        test_grads = {s: tables[f"{s}_test"]["grad_margin"] for s in SETS}
        fit_grads = {s: tables[f"{s}_fit"]["grad_margin"][quiet[s]] for s in SETS}
        summary = analyze(cfg, problem, agg, agg_lo, test_grads, rows, columns, validation["margin"], callers, sigma, fit_grads=fit_grads)
        summary["validation"] = validation
        print_summary(summary, cfg)
        (out_dir / "summary.json").write_text(json.dumps(jsonable({"meta": meta, "limit": args.limit, **summary}), indent=1), encoding="utf-8")
        print(f"saved {out_dir / 'summary.json'}")
    if model is not None and torch.cuda.is_available():
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


# ---------------------------------------------------------------------------------------------- self-test
def self_test(device):
    """The whole pipeline on a tiny random model with made-up sets, plus known-answer checks of the pure functions."""
    from c1_gradient import CALL_ID, HIDDEN, LAYER, SEQ_LEN, VOCAB, build_tiny

    results = []

    def report(name, ok, detail=""):
        results.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    print(f"tiny random Qwen3 model, float32 on {device}")
    model = build_tiny().to(device)
    gen = torch.Generator().manual_seed(123)
    sets = ["a", "b", "c", "d", "e"]
    n_fit, n_test, max_tokens = 14, 6, 4000

    # statistics with known answers
    report("pearson and spearman on known vectors", abs(pearson([1, 2, 3, 4], [2, 4, 6, 8]) - 1) < 1e-12 and abs(spearman([1, 2, 3, 4, 5, 6, 7], [2, 1, 3, 4, 5, 6, 7]) - (1 - 6 * 2 / 336)) < 1e-12
           and abs(spearman([1, 1, 2], [1, 1, 2]) - 1) < 1e-12)

    # aggregate on gradients built around one axis w, with a different scale per prompt
    w = unit(torch.randn(HIDDEN, generator=gen).double())
    built = {s: (torch.rand(40, 1, generator=gen).double() * 10 + 0.1) * (w + 0.05 * torch.randn(40, HIDDEN, generator=gen).double()) for s in sets}
    agg0 = aggregate(built, 20, torch.Generator().manual_seed(1))
    direct_R = {s: cosine(unit(built[s]), agg0["set_direction"][s]).mean().item() for s in sets}
    report("aggregate: g_hat recovers the common axis whatever the scale of each prompt", cosine(agg0["g_hat"], w).item() > 0.99 and abs(agg0["g_hat"].norm().item() - 1) < 1e-9,
           f"cosine {cosine(agg0['g_hat'], w).item():.4f}")
    report("aggregate: R equals the mean cosine with the set direction", max(abs(direct_R[s] - agg0["R"][s]) for s in sets) < 1e-9, f"R {agg0['R']['a']:.3f}")
    report("aggregate: leave-one-out and split-half are computed", len(agg0["leave_one_out"]) == 5 and agg0["split_half_reliability_median"] > 0.9)
    opposite = dict(built, e=-built["e"])
    band, lowest = coherence_band(aggregate(opposite), {"axis": 0.7, "floor": 0.4})
    report("coherence: one set pointing the other way gives 'fail'", band == "fail" and lowest < 0 and coherence_band(agg0, {"axis": 0.7, "floor": 0.4})[0] == "axis")

    x = {s: torch.randn(30, HIDDEN, generator=gen) for s in sets}
    vectors = torch.randn(3, HIDDEN, generator=gen)
    centred = torch.cat([x[s].double() - x[s].double().mean(dim=0) for s in sets])
    explicit = vectors.double() @ (centred.T @ centred / (centred.shape[0] - len(sets)))
    report("sigma_times equals the explicit covariance product", (sigma_times(x, vectors) - explicit).abs().max().item() < 1e-9)
    r1, r2 = e5_randoms(0, 20, HIDDEN, torch.tensor(3.0)), e5_randoms(0, 20, HIDDEN, torch.tensor(3.0))
    reference = torch.randn(20, HIDDEN, generator=torch.Generator().manual_seed(2))
    report("random directions: the draw of e5_run.py, reproducible, rescaled", torch.equal(r1, r2) and torch.equal(r1, reference / reference.norm(dim=-1, keepdim=True) * torch.tensor(3.0)))

    # a made-up problem: five sets of random prompts, seven directions, "E5" rows measured on this same tiny model
    ids = {s: {role: [torch.randint(0, VOCAB, (1, SEQ_LEN), generator=gen).to(device) for _ in range(n)] for role, n in (("fit", n_fit), ("test", n_test))} for s in sets}
    fit = {s: gradient_table(model, ids[s]["fit"], LAYER, CALL_ID) for s in sets}
    test = {s: gradient_table(model, ids[s]["test"], LAYER, CALL_ID) for s in sets}
    report("gradient table: finite, partial forward equals full forward", all(bool(torch.isfinite(fit[s]["grad_margin"]).all()) and fit[s]["logit_gap"].max().item() < 1e-4 for s in sets))
    agg = aggregate({s: fit[s]["grad_margin"] for s in sets}, 10, torch.Generator().manual_seed(2))
    agg_lo = aggregate({s: fit[s]["grad_log_odds"] for s in sets})
    state_norm = torch.cat([fit[s]["state"] for s in sets]).norm(dim=-1).mean().item()

    cfg = {"seed": 0, "alphas": [0.25, 0.5, 1.0], "small_alpha": 0.25, "anchors": {"directions": ["v_pair", "v_nat"], "alphas": [0.25, 1.0]}, "n_random": 20,
           "anchor_check": {"max_median_abs_diff": 0.25, "max_abs_mean_diff": 0.25}, "coherence": {"axis": 0.7, "floor": 0.4, "min_split_half_reliability": 0.95}, "n_bootstrap": 200,
           "outcome1": {"min_cosine": 0.30, "min_spearman": 11 / 14, "min_ratio_to_best": 0.60, "min_sets": 4,
                        "strength_order": {"v_nat": 21.05, "v_pair": 19.15, "v_act_tqa": 14.82, "v_prop": 10.91, "v_need_tqa": 4.57, "v_need_arith": 4.07, "v_act_late": 1.30}},
           "outcome2": {"min_pearson_cells": 0.9, "min_mean_within_set_pearson": 0.8, "min_sets": 4}, "shared_text_policy": "exclude", "subspace_ranks": [1, 2, 4, 8, 16],
           "bootstrap_decisions": {"n_boot": 200, "seed_offset": 4},
           # the tiny pushes move the margin by much less than a logit: no minimum here, so that every share is defined (the minimum is tested apart)
           "decomposition": {"directions": ["v_pair", "v_nat", "v_prop", "v_act_tqa"], "alpha": 0.25, "shared_axis_min_parallel": 0.6, "shared_axis_max_rest": 0.3, "distinct_axes_min_rest": 0.6,
                             "min_whole_shift": float("-inf")},
           "validation": {"norms": [0.01, 0.02, 0.05], "criterion_norm": 0.05, "min_pearson": 0.9, "ratio_range": [0.8, 1.25], "min_abs_predicted": 1e-4, "min_sign_agreement": 0.95}}
    dirs = {n: torch.randn(HIDDEN, generator=gen) for n in DIRECTIONS}
    dirs["v_nat"] = agg["g_hat"].float() * 2 + 0.3 * dirs["v_nat"]   # one direction close to g_hat, so that the cells are not all noise
    target = torch.tensor(0.02 * state_norm)                          # tiny pushes: the first-order prediction must hold
    randoms = e5_randoms(cfg["seed"], cfg["n_random"], HIDDEN, target)
    e5_stack = [unit(dirs[n]) * target * a for n in DIRECTIONS for a in cfg["alphas"]] + list(randoms)
    e5_columns = ["baseline"] + [column_name(n, a) for n in DIRECTIONS for a in cfg["alphas"]] + [column_name(f"random {k}", 1.0) for k in range(20)]
    requests = {s: [(i, st) for i, st in zip(ids[s]["test"], test[s]["state"])] for s in sets}
    e5_rows = {s: run_requests(model, requests[s], e5_stack, LAYER, CALL_ID, max_tokens) for s in sets}
    # force every test request to count as quiet: the tiny model has no meaningful decision
    shares = {s: torch.zeros(n_test, dtype=torch.bool) for s in sets}
    shares["e"][0] = True                 # one made-up test request "shares its text with a fit prompt": it must leave every measure
    problem = {"sets": sets, "directions": dirs, "shuffled": {}, "target": target, "e5_columns": e5_columns, "e5_margin": {s: e5_rows[s]["margin"] for s in sets},
               "shares_fit_text": shares}

    items = [(i, st, gm, gl) for s in sets for i, st, gm, gl in zip(ids[s]["fit"][:4], fit[s]["state"], fit[s]["grad_margin"], fit[s]["grad_log_odds"])]
    v_rows = validation_rows(model, items, agg["g_hat"], dirs["v_pair"], LAYER, CALL_ID, cfg["validation"]["norms"], max_tokens)
    val = validation_statistics(v_rows, cfg["validation"], "margin")
    c = val["by_norm"][0.05]
    report("validation: small pushes follow the first-order prediction (sign and scale conventions)", val["passed"] and abs(c["median_ratio"] - 1) < 0.1,
           f"Pearson {c['pearson']:.4f}, median ratio {c['median_ratio']:.3f}, same sign {c['sign_agreement']:.3f}, {c['n_eligible']} points")
    val_lo = validation_statistics(v_rows, cfg["validation"], "log_odds")
    report("validation: the same for the log-odds", val_lo["passed"], f"Pearson {val_lo['by_norm'][0.05]['pearson']:.4f}")
    bad = [dict(r, measured=-r["measured"]) for r in v_rows]
    report("validation: a sign error is caught", not validation_statistics(bad, cfg["validation"], "margin")["passed"])

    states = {s: fit[s]["state"] for s in sets}
    sigma = sigma_times(states, torch.cat([agg["g_hat"][None], randoms.double()]))
    columns = build_columns(cfg, dirs, target, agg["g_hat"], agg_lo["g_hat"], sigma[0], randoms, sigma[1:])
    report("columns: 101 in all; the first 9 + 4 + 20 + 20 at alpha times the target norm", len(columns) == 101 and all(abs(v.norm().item() - a * target.item()) < 1e-6 for _, a, v in columns[:53]))
    by_name = {(n, a): v for n, a, v in columns}
    g32 = unit(agg["g_hat"].float())
    whole_ok = all((by_name[(f"{n} along g_hat", 0.25)] + by_name[(f"{n} rest", 0.25)] - unit(dirs[n]) * target * 0.25).abs().max().item() < 1e-6 for n in cfg["decomposition"]["directions"])
    orth_ok = all(abs((by_name[(f"{n} rest", 0.25)] @ g32).item()) < 1e-5 for n in cfg["decomposition"]["directions"])
    ctrl = [v for n, a, v in columns if "orth" in n]
    report("decomposition: 8 + 40 columns; the two parts add up to the whole vector, the rest is orthogonal to g_hat", len(ctrl) == 40 and whole_ok and orth_ok)
    report("decomposition controls: orthogonal to g_hat, at the norm of the whole vector", all(abs((v @ g32).item()) < 1e-5 and abs(v.norm().item() - 0.25 * target.item()) < 1e-6 for v in ctrl))
    rows = {s: run_requests(model, requests[s], [c[2] for c in columns], LAYER, CALL_ID, max_tokens) for s in sets}
    for s in sets:                       # every request quiet at baseline, as in the real arms
        rows[s]["top1"][:, 0] = 0
    summary = analyze(cfg, problem, agg, agg_lo, {s: test[s]["grad_margin"] for s in sets}, rows, [(n, a) for n, a, _ in columns], val, None, unit(sigma[0]),
                      fit_grads={s: fit[s]["grad_margin"] for s in sets})
    report("a test request that shares its text with a fit prompt is left out of every measure", summary["n_requests"]["e"]["used"] == n_test - 1 and summary["n_requests"]["a"]["used"] == n_test)
    d2 = summary["decomposition"]["directions"]
    additive = max(abs(v["sum_of_shares"] - 1) for d in d2.values() for v in d["sets"].values())
    report("decomposition: with tiny pushes the two parts add up to the effect of the whole direction", additive < 0.1 and abs(d2["v_nat"]["energy_along"] + d2["v_nat"]["energy_rest"] - 1) < 1e-9,
           f"largest |sum of shares - 1| {additive:.3f}; v_nat energy along g_hat {d2['v_nat']['energy_along']:.3f}, share of the effect {d2['v_nat']['mean_share_along']:.2f}")
    sub = summary["gradient_subspace"]
    report("gradient subspace: energy and captured norm grow with the rank and stay in [0, 1]",
           all(0 <= sub[r]["captured_test_gradient_norm"] <= 1 + 1e-9 for r in sub) and sub[16]["captured_test_gradient_norm"] >= sub[1]["captured_test_gradient_norm"]
           and all(sub[16]["direction_energy"][n] >= sub[1]["direction_energy"][n] - 1e-9 for n in DIRECTIONS),
           f"rank 1 captures {sub[1]['captured_test_gradient_norm']:.3f}, rank 16 {sub[16]['captured_test_gradient_norm']:.3f}")
    known = gradient_subspace(built, built, {"w": w, "other": unit(torch.randn(HIDDEN, generator=gen).double())}, [1])
    report("gradient subspace: a direction equal to the common axis has energy 1 at rank 1", known[1]["direction_energy"]["w"] > 0.99 and known[1]["direction_energy"]["other"] < 0.3)
    ac = summary["anchor_check"]
    report("anchors, random controls and baseline reproduce the 'E5' rows of the same model", ac["passed"] and ac["worst_median_abs_diff"] < 1e-4, f"worst median |difference| {ac['worst_median_abs_diff']:.1e}")
    p = summary["cells"]["prompt"]
    report("P_prompt predicts the measured cells when pushes are tiny (35 cells)", p[0.25]["n_cells"] == 35 and p[0.25]["pearson"] > 0.99 and p[1.0]["pearson"] > 0.95, f"r {p[0.25]['pearson']:.4f} at 0.25, {p[1.0]['pearson']:.4f} at 1")
    pred, meas = summary["predictions"]["prompt"][0.25], summary["e5_margin_shift"][0.25]
    worst = max(abs(pred[s][n] - meas[s][n]) for s in sets for n in DIRECTIONS) / max(abs(meas[s][n]) for s in sets for n in DIRECTIONS)
    report("P_prompt has the right scale (logits), not only the right order", worst < 0.1, f"largest error / largest shift {worst:.3f}")
    used = {s: ~shares[s] for s in sets}
    first_order = {s: (test[s]["grad_margin"][used[s]].double() @ agg["g_hat"]).mean().item() * target.item() for s in sets}
    shift = summary["measures_for_outcome"]["shift_g"][1.0]
    worst_g = max(abs(shift[s] - first_order[s]) / abs(first_order[s]) for s in sets)
    report("the g_hat column is g_hat at the target norm (its shift equals the first-order value)", worst_g < 0.1, f"largest relative error {worst_g:.3f}")
    report("summary is serialisable and has an outcome label", bool(json.dumps(jsonable(summary))) and summary["outcome"]["status"] == "outcome declared"
           and summary["outcome"]["label"].split(":")[0] in ("OUTCOME 1", "OUTCOME 2", "OUTCOME 3a", "OUTCOME 3b", "OUTCOME 3 (not diagnosed)", "OUTCOME 3 (mean axis without coherence)", "NOT INTERPRETABLE"),
           summary["outcome"]["label"])

    tagged = dict(summary["measures_for_outcome"], coherence_band="reserve", spearman_strength=0.1, cells={k: {"pearson": 0.95, "mean_within_set_pearson": 0.9} for k in KINDS},
                  lower={"strength": {s: 1.0 for s in sets}, "random": {s: 1.0 for s in sets}, "steepest": {s: {n: 1.0 for n in DIRECTIONS} for s in sets}})
    report("an outcome with a reservation carries the coherence value in its label (the label read by the tree is unchanged)",
           decide(tagged, cfg)["label"].startswith("OUTCOME 2: the axis is g (with reservation")
           and (("with reservation" in summary["outcome"]["label"]) == ("[coherence, lowest value" in summary["outcome"]["label"])), summary["outcome"]["label"])
    # ---- second amendment (2026-11-30), point by point
    # point 1: condition 1(ii) uses the strength order fixed in the config, not the one recomputed on this run's requests
    fixed = cfg["outcome1"]["strength_order"]
    cos_here = summary["geometry"]["cos_g_hat"]
    report("fixed strength order: the Spearman of the decision uses the config values; the recomputed order is reported apart",
           summary["e5_strength"] == fixed and abs(summary["spearman_cos_vs_strength"] - spearman([cos_here[n] for n in DIRECTIONS], [fixed[n] for n in DIRECTIONS])) < 1e-12
           and summary["measures_for_outcome"]["spearman_strength"] == summary["spearman_cos_vs_strength"]
           and max(abs(summary["e5_strength_recomputed"][n] - fixed[n]) for n in DIRECTIONS) > 1 and "spearman_cos_vs_strength_recomputed" in summary,
           f"fixed {summary['spearman_cos_vs_strength']:.3f}, recomputed {summary['spearman_cos_vs_strength_recomputed']:.3f}")
    # point 2: with seven values rho = 1 - sum(d^2) / 56; 12 gives exactly 11/14 and passes, 14 gives 0.75 and does not
    rho12, rho14 = spearman([1, 2, 3, 4, 5, 6, 7], [3, 2, 1, 5, 4, 7, 6]), spearman([1, 2, 3, 4, 5, 6, 7], [3, 2, 1, 4, 6, 7, 5])
    report("Spearman threshold: sum of squared rank differences 12 is 11/14 and 14 is 0.75", abs(rho12 - 11 / 14) < 1e-12 and abs(rho14 - 0.75) < 1e-12 and rho12 < 0.786,
           f"{rho12:.6f}, {rho14:.6f}")
    # point 4: shares of the decomposition are undefined below the minimum whole-vector shift (signed)
    dec1 = dict(cfg["decomposition"], min_whole_shift=1.0)
    below, at, negative = d2_shares(0.99, 0.6, 0.3, dec1), d2_shares(1.0, 0.7, 0.2, dec1), d2_shares(-3.0, -2.0, -1.0, dec1)
    report("decomposition: shares undefined below 1.0 logit of whole-vector shift (also when it is negative), defined at 1.0",
           below["share_along"] is None and below["sum_of_shares"] is None and below["reading"].startswith("undefined") and negative["share_rest"] is None
           and abs(at["share_along"] - 0.7) < 1e-12 and at["reading"] == "shared axis" and mean_defined([None, 0.4, 0.6]) == 0.5 and mean_defined([None]) is None)
    wholes = sorted(v["whole_e5"] for d in d2.values() for v in d["sets"].values())
    cut = (wholes[len(wholes) // 2 - 1] + wholes[len(wholes) // 2]) / 2      # a minimum that leaves about half of the cells undefined
    summary_cut = analyze(dict(cfg, decomposition=dict(cfg["decomposition"], min_whole_shift=cut)), problem, agg, agg_lo, {s: test[s]["grad_margin"] for s in sets}, rows,
                          [(n, a) for n, a, _ in columns], val, None, unit(sigma[0]), fit_grads={s: fit[s]["grad_margin"] for s in sets})
    cells_cut = [(v, d2[name]["sets"][s]) for name, d in summary_cut["decomposition"]["directions"].items() for s, v in d["sets"].items()]
    report("decomposition in the pipeline: cells below the minimum keep their raw shifts and have no shares; the others are unchanged; the outcome does not move",
           all((v["share_along"] is None) == (v["whole_e5"] < cut) and v["along"] == full["along"] and v["rest"] == full["rest"] and (v["share_along"] is None or v["share_along"] == full["share_along"])
               for v, full in cells_cut) and 0 < sum(v["share_along"] is None for v, _ in cells_cut) < len(cells_cut)
           and summary_cut["outcome"]["label"] == summary["outcome"]["label"] and bool(json.dumps(jsonable(summary_cut))),
           f"{sum(v['share_along'] is None for v, _ in cells_cut)} of {len(cells_cut)} cells undefined")
    # point 3: when the anchors do not reproduce the rows of E5 no outcome is declared, and the measures are still there
    broken = dict(problem, e5_margin={s: problem["e5_margin"][s].clone() for s in sets})
    broken["e5_margin"]["b"][:, e5_columns.index(column_name("v_pair", 1.0))] += 1.0
    summary_bad = analyze(cfg, broken, agg, agg_lo, {s: test[s]["grad_margin"] for s in sets}, rows, [(n, a) for n, a, _ in columns], val, None, unit(sigma[0]),
                          fit_grads={s: fit[s]["grad_margin"] for s in sets})
    report("anchor check failed: no outcome label, the stop state is written, measures and conditions are saved",
           not summary_bad["anchor_check"]["passed"] and summary_bad["outcome"]["label"] is None and summary_bad["outcome"]["status"] == "anchor check failed: no outcome"
           and "conditions" not in summary_bad["outcome"] and "outcome1" in summary_bad["outcome"]["conditions_not_read"] and "table" in summary_bad and "cells" in summary_bad
           and "bootstrap_decisions" in summary_bad and bool(json.dumps(jsonable(summary_bad))), summary_bad["outcome"]["status"])
    not_a_number = dict(problem, e5_margin={s: problem["e5_margin"][s].clone() for s in sets})
    not_a_number["e5_margin"]["c"][0, e5_columns.index(column_name("v_nat", 0.25))] = float("nan")
    summary_nan = analyze(cfg, not_a_number, agg, agg_lo, {s: test[s]["grad_margin"] for s in sets}, rows, [(n, a) for n, a, _ in columns], val, None, unit(sigma[0]),
                          fit_grads={s: fit[s]["grad_margin"] for s in sets})
    report("anchor check: a margin that is not a number fails the check (no outcome) instead of passing unnoticed",
           not summary_nan["anchor_check"]["all_finite"] and not summary_nan["anchor_check"]["passed"] and summary_nan["outcome"]["label"] is None
           and summary["anchor_check"]["all_finite"] and bool(json.dumps(jsonable(summary_nan))))
    # point 6: paired bootstrap on cases with a known answer
    gb = lambda: torch.Generator().manual_seed(7)   # noqa: E731
    base_shift = torch.linspace(1.0, 5.0, 60)
    plus_one = paired_lower_bound(base_shift + 1.0, base_shift, 500, gb())                    # constant difference +1: the interval is the point +1
    equal = paired_lower_bound(base_shift, base_shift, 500, gb())                             # no difference: lower end exactly 0 (">= 0" holds, "> 0" does not)
    ratio_ok = paired_lower_bound(0.6 * base_shift, base_shift, 500, gb(), factor=0.6)        # exactly 60% of the reference: lower end 0
    ratio_low = paired_lower_bound(0.59 * base_shift, base_shift, 500, gb(), factor=0.6)      # 59%: every difference is negative
    noisy = paired_lower_bound(torch.linspace(-1.0, 1.1, 100), torch.zeros(100), 2000, gb())  # mean +0.05, wide spread: the point estimate passes, the lower end does not
    report("paired bootstrap: known answers (constant difference, equality, the 60% factor, a positive mean that is not established)",
           abs(plus_one["lower"] - 1) < 1e-6 and abs(plus_one["ci95"][1] - 1) < 1e-6 and equal["lower"] == 0 and abs(ratio_ok["lower"]) < 1e-6 and ratio_low["lower"] < 0 and ratio_low["ci95"][1] < 0
           and noisy["mean_difference"] > 0 and noisy["lower"] < 0 < noisy["ci95"][1],
           f"noisy case: mean {noisy['mean_difference']:+.3f}, interval [{noisy['ci95'][0]:+.3f}, {noisy['ci95'][1]:+.3f}]")
    bdec = summary["bootstrap_decisions"]
    low_m = summary["measures_for_outcome"]["lower"]
    report("paired bootstrap in the pipeline: 5 + 5 + 35 comparisons, each interval contains its mean difference, the lower ends are what the decision reads; same seed, same numbers",
           all(len(bdec["steepest"][s]) == 7 and low_m["strength"][s] == bdec["strength"][s]["lower"] and low_m["random"][s] == bdec["random"][s]["lower"]
               and bdec["strength"][s]["against"] in DIRECTIONS and bdec["random"][s]["against"].startswith("random ")
               and all(v["ci95"][0] <= v["mean_difference"] <= v["ci95"][1] for v in [bdec["strength"][s], bdec["random"][s], *bdec["steepest"][s].values()]) for s in sets)
           and summary_cut["bootstrap_decisions"] == bdec)

    # decision tree on made-up numbers
    good_cells = {"pearson": 0.95, "mean_within_set_pearson": 0.9}
    bad_cells = {"pearson": 0.5, "mean_within_set_pearson": 0.2}
    names5 = sets

    def lower(strength=3.0, random=13.0, steepest=1.0, **per_set):
        """Lower ends of the paired intervals; per_set overrides, e.g. strength_a=-1.0 or steepest_b={"v_nat": -0.5}."""
        out = {"strength": {s: strength for s in names5}, "random": {s: random for s in names5}, "steepest": {s: {n: steepest for n in DIRECTIONS} for s in names5}}
        for key, value in per_set.items():
            kind, s = key.rsplit("_", 1)
            out[kind][s] = dict(out[kind][s], **value) if kind == "steepest" else value
        return out

    def measures(**changes):
        m = {"validation_passed": True, "coherence_band": "axis", "split_half_reliability": 0.99, "cos": {"v_nat": 0.5, "v_pair": 0.45}, "max_abs_cos_controls": 0.1, "spearman_strength": 0.9,
             "shift_g": {1.0: {s: 15.0 for s in names5}, 0.25: {s: 6.0 for s in names5}}, "best_e5": {1.0: {s: 20.0 for s in names5}, 0.25: {s: 5.0 for s in names5}},
             "random_max": {s: 2.0 for s in names5}, "cells": {"global": good_cells, "set": good_cells, "prompt": good_cells}, "lower": lower()}
        m.update(changes)
        return m

    only_set = {"global": bad_cells, "set": good_cells, "prompt": bad_cells}
    nothing = {"global": bad_cells, "set": bad_cells, "prompt": bad_cells}
    not_steepest = lower(steepest_a={"v_nat": -0.5}, steepest_b={"v_pair": -0.1})   # 2(ii) holds on 3 sets only
    stable = " (with reservation: stable mean axis, heterogeneous requests)"
    cases = [
        ("all conditions of outcome 1", measures(), "OUTCOME 1: dominant axis reinforced"),
        ("coherence in the middle band", measures(coherence_band="reserve"), "OUTCOME 1: dominant axis reinforced (with reservation: coherence between"),
        ("cosine below 0.30 -> outcome 2", measures(cos={"v_nat": 0.5, "v_pair": 0.2}), "OUTCOME 2"),
        ("cosine not above the controls -> outcome 2", measures(max_abs_cos_controls=0.6), "OUTCOME 2"),
        ("sum of squared rank differences 12 (rho 11/14) passes 1(ii)", measures(spearman_strength=rho12), "OUTCOME 1"),
        ("sum of squared rank differences 14 (rho 0.75) does not -> outcome 2", measures(spearman_strength=rho14), "OUTCOME 2"),
        ("1(iii): lower end exactly 0 against 60% of the best direction passes", measures(lower=lower(strength=0.0)), "OUTCOME 1"),
        ("1(iii): lower end below 0 on two sets -> outcome 2", measures(lower=lower(strength_a=-0.01, strength_b=-2.0)), "OUTCOME 2"),
        ("1(iii): lower end below 0 on one set only still passes (4 of 5)", measures(lower=lower(strength_a=-0.01)), "OUTCOME 1"),
        ("1(iii): lower end exactly 0 against the strongest random direction on one set does not pass -> outcome 2", measures(lower=lower(random_c=0.0)), "OUTCOME 2"),
        ("1(iii): the point estimates would pass, the lower ends do not -> outcome 2", measures(lower=lower(strength=-0.3)), "OUTCOME 2"),
        ("2(ii): one direction below 0 on one set still passes (4 of 5)", measures(spearman_strength=0.1, lower=lower(steepest_a={"v_nat": -0.5})), "OUTCOME 2"),
        ("2(ii): lower end exactly 0 for every direction passes", measures(spearman_strength=0.1, lower=lower(steepest=0.0)), "OUTCOME 2"),
        ("2(ii): a direction below 0 on two sets -> not the steepest", measures(spearman_strength=0.1, lower=not_steepest), "OUTCOME 3 (not diagnosed)"),
        ("2(ii): the point estimates would pass (6 against 5), the lower ends do not", measures(spearman_strength=0.1, lower=lower(steepest=-0.2)), "OUTCOME 3 (not diagnosed)"),
        ("neither 1 nor 2, P_set proportional", measures(spearman_strength=0.1, cells=only_set), "OUTCOME 3a"),
        ("neither 1 nor 2, nothing proportional", measures(spearman_strength=0.1, cells=nothing), "OUTCOME 3b"),
        ("validation failed", measures(validation_passed=False), "NOT INTERPRETABLE: the gradient"),
        ("validation failed and coherence below the floor", measures(validation_passed=False, coherence_band="fail"), "NOT INTERPRETABLE: the gradient"),
        ("low coherence, reliability 0.99, 2(i) holds, conditions of outcome 1", measures(coherence_band="fail"), "OUTCOME 1: dominant axis reinforced" + stable),
        ("low coherence, reliability exactly 0.95, 2(i) holds, conditions of outcome 1", measures(coherence_band="fail", split_half_reliability=0.95), "OUTCOME 1: dominant axis reinforced" + stable),
        ("low coherence, reliability 0.99, 2(i) holds, conditions of outcome 2", measures(coherence_band="fail", spearman_strength=0.1), "OUTCOME 2: the axis is g" + stable),
        ("low coherence, reliability 0.94, conditions of outcome 1 -> outcome 3", measures(coherence_band="fail", split_half_reliability=0.94), "OUTCOME 3 (mean axis without coherence)"),
        ("low coherence, reliability 0.94, conditions of outcome 2 -> outcome 3", measures(coherence_band="fail", split_half_reliability=0.94, spearman_strength=0.1), "OUTCOME 3 (mean axis without coherence)"),
        ("low coherence, reliability not computed, conditions of outcome 1 -> outcome 3", measures(coherence_band="fail", split_half_reliability=None), "OUTCOME 3 (mean axis without coherence)"),
        ("low coherence, reliability 0.99, 2(i) fails, conditions of outcome 1 -> outcome 3", measures(coherence_band="fail", cells=only_set), "OUTCOME 3 (mean axis without coherence)"),
        ("low coherence, reliability 0.99, 2(i) holds, neither 1 nor 2", measures(coherence_band="fail", spearman_strength=0.1, lower=not_steepest), "OUTCOME 3 (not diagnosed)"),
        ("low coherence, reliability 0.94, 2(i) holds, neither 1 nor 2", measures(coherence_band="fail", split_half_reliability=0.94, spearman_strength=0.1, lower=not_steepest), "OUTCOME 3 (not diagnosed)"),
        ("low coherence, P_set proportional", measures(coherence_band="fail", spearman_strength=0.1, cells=only_set), "OUTCOME 3a"),
        ("low coherence, nothing proportional", measures(coherence_band="fail", spearman_strength=0.1, cells=nothing), "OUTCOME 3b"),
    ]
    decided = [(text, decide(m, cfg), expected) for text, m, expected in cases]
    wrong = [f"{text} -> {d['label']}" for text, d, expected in decided if not d["label"].startswith(expected)]
    report(f"decision tree: {len(cases)} made-up cases give the label of the pre-registration with its two amendments", not wrong, "; ".join(wrong))
    eligible_note = decide(measures(coherence_band="fail", spearman_strength=0.1, lower=not_steepest), cfg)["label"]
    not_eligible_note = decide(measures(coherence_band="fail", split_half_reliability=0.94, spearman_strength=0.1, lower=not_steepest), cfg)["label"]
    point = decide(measures(lower=lower(strength=-0.3)), cfg)["conditions"]["point_estimate_versions_not_used"]
    report("decision tree: the note on low coherence says whether outcomes 1 and 2 were eligible; the point-estimate versions are reported and decide nothing",
           "were eligible" in eligible_note and "were not eligible" in not_eligible_note and point["1iii_strength"] is True and point["2ii_steepest"] is True)

    print(f"{sum(results)}/{len(results)} checks passed on {device}.")
    return all(results)


if __name__ == "__main__":
    main()
