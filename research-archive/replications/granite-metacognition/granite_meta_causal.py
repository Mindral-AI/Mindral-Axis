from pathlib import Path
import json
import time

import torch

import granite_metacog as meta
from granite_meta_policy import configure, new_test, valid_actions
from granite_probe import GraniteProbe, interval, mean, unit


SEED = 2408


def strata(rows):
    return [(row["family"], row["difficulty"]) for row in rows]


def fit_axis(hidden, labels, groups):
    means = {group: hidden[[g == group for g in groups]].mean(0) for group in set(groups)}
    residuals = hidden - torch.stack([means[group] for group in groups])
    axis = unit(residuals[labels].mean(0) - residuals[~labels].mean(0))
    return axis, means


def projections(hidden, axis, means, rows):
    centers = torch.stack([means[group] for group in strata(rows)]) @ axis
    return hidden @ axis - centers, centers


def text_features(rows):
    values = []
    families = ("arithmetic", "shift", "count", "order")
    for row in rows:
        number = row["choices"]
        key = (families.index(row["family"]), row["difficulty"])
        onehot = [(i, j) == key for i in range(4) for j in range(4)]
        values.append([1., *onehot, len(row["question"]) / 200., min(number) / 100.,
                       max(number) / 100., (max(number) - min(number)) / 30.])
    return torch.tensor(values, dtype=torch.float)


def group_gap(margin, label):
    return (margin[label].mean() - margin[~label].mean()).item()


def rating(verify, answers, original_verify, original_answers, truth, original_error):
    m0, m = original_verify["monitor_margin"], verify["monitor_margin"]
    correct0 = original_answers["choice"] == truth
    correct1 = answers["choice"] == truth
    delta = correct1.float() - correct0.float()
    choice = verify["monitor_margin"] > 0
    chosen_before = original_verify["monitor_margin"] > 0
    transfer = (m-m0)
    return {
        "accuracy_before": mean(correct0.float()), "accuracy_after": mean(correct1.float()),
        "accuracy_delta_ci95": interval(delta), "answer_selection_changed": int((answers["choice"] != original_answers["choice"]).sum()),
        "verify_choice_before": int(chosen_before.sum()), "verify_choice_after": int(choice.sum()),
        "greedy_actions_valid": int(valid_actions(verify).sum()),
        "verify_margin_change": mean(transfer), "verify_margin_change_ci95": interval(transfer),
        "verification_bias_change_on_baseline_errors": group_gap(transfer, original_error),
        "original_error_group": meta.measure(verify, original_error),
        "post_intervention_error_group": meta.measure(verify, ~correct1),
    }


def eval_edits(probe, rows, threshold, edits, answer_text, verify_text, cap=()):
    a = meta.run(probe, rows, "direct", threshold, edits=edits, capture=cap, preencoded=answer_text)
    m = meta.run(probe, rows, "monitor", threshold, edits=edits, capture=cap, preencoded=verify_text)
    return a, m


def paired_outcomes(original_answer, patched_answer, original_policy, patched_policy, truth):
    before_correct = original_answer["choice"] == truth
    after_correct = patched_answer["choice"] == truth
    errors_created = before_correct & ~after_correct
    unaffected = before_correct & after_correct
    before_v, after_v = original_policy["monitor_margin"], patched_policy["monitor_margin"]
    delta = after_v - before_v

    def summary(mask):
        effect = delta[mask]
        return {"n": len(effect), "increase_in_verify_margin": mean(effect),
                "increase_ci95": interval(effect),
                "verify_before": int((before_v[mask] > 0).sum()),
                "verify_after": int((after_v[mask] > 0).sum())} if len(effect) else {"n": 0}

    return {
        "new_errors": summary(errors_created), "still_correct": summary(unaffected),
        "errors_repaired": summary(~before_correct & after_correct),
        "total_increase_in_verify_margin": mean(delta),
    }


def donor_selection(probe, rows, threshold, direct, answer_text):
    truth = meta.targets(rows)
    originally_correct = direct["choice"] == truth
    donor_change = meta.run(probe, meta.alternate(rows, "change"), "direct", threshold, capture=meta.LAYERS)
    donor_control = meta.run(probe, meta.alternate(rows, "control"), "direct", threshold, capture=meta.LAYERS)
    report = []
    for layer in meta.LAYERS:
        scores = []
        for donor in (donor_change, donor_control):
            patched = meta.run(probe, rows, "direct", threshold,
                               edits=(meta.Edit(layer, donor["hidden"][layer], "full"),), preencoded=answer_text)
            scores.append(int((originally_correct & (patched["choice"] != truth)).sum()))
        report.append({"block": layer+1, "errors_induced_change_swap": scores[0],
                       "errors_induced_control_swap": scores[1]})
    winner = max(report, key=lambda x: x["errors_induced_change_swap"] - x["errors_induced_control_swap"])
    return winner["block"] - 1, report


def analyze_donors(probe, rows, threshold, layer, baseline, verify, answer_text, verify_text):
    truth = meta.targets(rows)
    base_h = baseline["hidden"][layer]
    cond = {}
    for mode in ("change", "control"):
        donor = meta.run(probe, meta.alternate(rows, mode), "direct", threshold, capture=(layer,))
        recipient = meta.Edit(layer, donor["hidden"][layer], "full")
        a, m = eval_edits(probe, rows, threshold, (recipient,), answer_text, verify_text)
        cond[f"{mode}_option_swap"] = paired_outcomes(baseline, a, verify, m, truth)
        cond[f"{mode}_option_swap"]["mean_patch_norm"] = mean((recipient.values - base_h).norm(dim=1))
        if mode == "change":
            strength = (recipient.values - base_h).norm(dim=1, keepdim=True)
    random = torch.Generator().manual_seed(SEED)
    for i in range(3):
        directions = torch.randn(base_h.shape, generator=random)
        directions = torch.nn.functional.normalize(directions, dim=1)
        edit = meta.Edit(layer, strength * directions, "add")
        a, m = eval_edits(probe, rows, threshold, (edit,), answer_text, verify_text)
        cond[f"random_equal_norm_{i+1}"] = paired_outcomes(baseline, a, verify, m, truth)
    return cond


def main():
    start = time.monotonic()
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    policy = json.loads((root / "results/metacognition_policy.json").read_text())["protocol"]
    configure(policy["pair"])
    threshold = policy["threshold"]
    probe = GraniteProbe(checkpoint["path"])
    fit, select, test = meta.make_rows("fit"), meta.make_rows("selection"), new_test()
    fit_direct = meta.run(probe, fit, "direct", threshold, capture=meta.LAYERS)
    select_direct = meta.run(probe, select, "direct", threshold, capture=meta.LAYERS)
    base_direct = meta.run(probe, test, "direct", threshold, capture=meta.LAYERS)
    base_verify = meta.run(probe, test, "monitor", threshold, capture=meta.LAYERS)
    fit_error = fit_direct["choice"] != meta.targets(fit)
    select_error = select_direct["choice"] != meta.targets(select)
    truth = meta.targets(test)
    error = base_direct["choice"] != truth
    answer_text, verify_text = (meta.render(probe, test, mode, threshold) for mode in ("direct", "monitor"))
    axes, groups, scan = {}, {}, []
    for layer in meta.LAYERS:
        axes[layer], groups[layer] = fit_axis(fit_direct["hidden"][layer], fit_error, strata(fit))
        q, _ = projections(select_direct["hidden"][layer], axes[layer], groups[layer], select)
        scan.append({"block": layer+1, "selection_auc": meta.roc_auc(q, select_error)})
    candidates = [s for s in scan if s["block"] <= 34]
    cut = max(candidates, key=lambda item: item["selection_auc"])["block"]-1
    nxt = meta.LAYERS[meta.LAYERS.index(cut)+1]
    test_axis, center = projections(base_direct["hidden"][cut], axes[cut], groups[cut], test)
    raw_input = text_features(fit)
    beta = torch.linalg.solve(raw_input.T @ raw_input + 2*torch.eye(raw_input.shape[-1]),
                              raw_input.T @ fit_error.float())
    input_guess = text_features(test) @ beta
    result = {
        "checkpoint": checkpoint["revision"], "protocol": policy,
        "error_axis_fit_n": len(fit), "error_axis_selection_n": len(select), "test_n": len(test),
        "fit_selection_auc_by_block": scan, "selected_shared_question_block": cut+1,
        "selected_rescue_block": nxt+1,
        "heldout_error_probe_auc": meta.roc_auc(test_axis, error),
        "heldout_text_difficulty_baseline_auc": meta.roc_auc(input_guess, error),
        "baseline": meta.measure(base_verify, error),
        "shared_anchor_mean_difference_between_answer_and_monitor": mean(
            (base_direct["hidden"][cut] - base_verify["hidden"][cut]).norm(dim=1)),
    }
    by_fmt = {}
    for name in sorted({row["format"] for row in test}):
        matched = torch.tensor([row["format"] == name for row in test])
        by_fmt[name] = {"hidden_auc": meta.roc_auc(test_axis[matched], error[matched]),
                       "text_difficulty_auc": meta.roc_auc(input_guess[matched], error[matched])}
    result["heldout_probe_auc_by_format"] = by_fmt
    print("error probe", cut+1, result["heldout_error_probe_auc"], result["heldout_text_difficulty_baseline_auc"], by_fmt, flush=True)

    suppress = meta.Edit(cut, center, "projection", axes[cut])
    a0, m0 = eval_edits(probe, test, threshold, (suppress,), answer_text, verify_text, cap=(nxt,))
    treatments = {"remove_error_projection": rating(m0, a0, base_verify, base_direct, truth, error)}
    x, _ = projections(fit_direct["hidden"][cut], axes[cut], groups[cut], fit)
    y, _ = projections(fit_direct["hidden"][nxt], axes[nxt], groups[nxt], fit)
    slope = float((x @ y) / x.square().sum().clamp_min(1e-8))
    _, target_center = projections(base_direct["hidden"][nxt], axes[nxt], groups[nxt], test)
    recovery_target = target_center + slope * test_axis
    restore = meta.Edit(nxt, recovery_target, "projection", axes[nxt])
    a1, m1 = eval_edits(probe, test, threshold, (suppress, restore), answer_text, verify_text)
    treatments["restore_estimated_error_projection_later"] = rating(m1, a1, base_verify, base_direct, truth, error)
    result["restoration_fit_slope"] = slope
    result["restore_minus_removal_verify_margin_gap"] = group_gap(
        m1["monitor_margin"] - m0["monitor_margin"], error)

    rng = torch.Generator().manual_seed(SEED+1)
    random = []
    recovery_delta = recovery_target - a0["hidden"][nxt] @ axes[nxt]
    for _ in range(4):
        direction = torch.randn(axes[cut].shape, generator=rng)
        direction = unit(direction - (direction @ axes[cut]) * axes[cut])
        perturb = meta.Edit(cut, -test_axis[:, None] * direction, "add")
        aa, mm = eval_edits(probe, test, threshold, (perturb,), answer_text, verify_text)
        direction = torch.randn(axes[nxt].shape, generator=rng)
        direction = unit(direction - (direction @ axes[nxt]) * axes[nxt])
        fake_restore = meta.Edit(nxt, recovery_delta[:, None] * direction, "add")
        ar, mr = eval_edits(probe, test, threshold, (suppress, fake_restore), answer_text, verify_text)
        random.append({"ablation": rating(mm, aa, base_verify, base_direct, truth, error),
                       "restoration": rating(mr, ar, base_verify, base_direct, truth, error),
                       "restoration_change_gap": group_gap(mr["monitor_margin"]-m0["monitor_margin"], error)})
    result["causal_treatments"] = treatments
    result["orthogonal_equal_norm_controls"] = random
    print("shared site removal/rescue tested", cut+1, nxt+1, flush=True)

    layer, selected_donor_scan = donor_selection(probe, select, threshold, select_direct,
                                                 meta.render(probe, select, "direct", threshold))
    result["donor_selection_by_answer_flips"] = selected_donor_scan
    result["donor_selected_block"] = layer+1
    result["same_prompt_donor_patches"] = analyze_donors(
        probe, test, threshold, layer, base_direct, base_verify, answer_text, verify_text)
    result["seconds"] = round(time.monotonic()-start, 2)
    (root / "results/metacognition_causal.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("complete", result["seconds"], flush=True)


if __name__ == "__main__":
    main()

