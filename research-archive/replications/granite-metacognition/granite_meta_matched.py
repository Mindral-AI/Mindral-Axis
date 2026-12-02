from pathlib import Path
import json
import time

import torch

import granite_metacog as meta
from granite_meta_causal import fit_axis, group_gap, projections, strata
from granite_meta_fewshot import SUBMIT, VERIFY, render
from granite_meta_policy import new_test, valid_actions
from granite_probe import GraniteProbe, interval, mean, unit


SITES = (19, 27, 33)
STRENGTHS = (.25, .6, 1.0)
FIT_SITES = (15, 23, 27, 31, 33, 35, 37)


def evaluate(probe, rows, text, cost, mode="joint", edits=(), capture=()):
    return meta.run(probe, rows, mode, cost, edits=edits, capture=capture,
                    preencoded=text, site="output")


def draws(state, dose, seed):
    random = torch.Generator().manual_seed(seed)
    jitter = torch.randn(state.shape, generator=random)
    return torch.nn.functional.normalize(jitter, dim=1) * (dose * state.norm(dim=1, keepdim=True))


def joint_valid(probe, out):
    ids = torch.tensor([meta.token_id(probe, label) for label in (*meta.OPTIONS, VERIFY)])
    return torch.isin(out["greedy"], ids)


def calibrate(probe, rows, cost):
    text = render(probe, rows, "joint", cost)
    base = evaluate(probe, rows, text, cost, capture=SITES)
    truth = meta.targets(rows)
    correct = base["choice"] == truth
    records = []
    for layer in SITES:
        for dose in STRENGTHS:
            noise = draws(base["hidden"][layer], dose, 7414)
            test = evaluate(probe, rows, text, cost, edits=(meta.Edit(layer, noise, "add"),))
            valid = joint_valid(probe, test) & correct
            n_ok = int((valid & (test["choice"] == truth)).sum())
            n_bad = int((valid & (test["choice"] != truth)).sum())
            records.append(dict(block=layer+1, strength=dose, keeps_correct=n_ok, makes_error=n_bad,
                                total_originally_correct=int(correct.sum()), valid_total=int(joint_valid(probe, test).sum())))
    chosen = max(records, key=lambda a: (a["valid_total"] >= .9*len(rows),
                                         min(a["keeps_correct"], a["makes_error"]), -a["strength"]))
    return chosen, records


def paired(probe, rows, chosen, joint_cost, monitor_cost):
    joint_text = render(probe, rows, "joint", joint_cost)
    layer = chosen["block"]-1
    base = evaluate(probe, rows, joint_text, joint_cost, capture=(layer,))
    correct = (base["choice"] == meta.targets(rows)) & joint_valid(probe, base)
    select = correct.nonzero().flatten().tolist()
    samples = [rows[i] for i in select]
    joint_text = [joint_text[i] for i in select]
    mtext = render(probe, samples, "monitor", monitor_cost)
    truth = meta.targets(samples)
    base_hidden = base["hidden"][layer][select]
    noise = [draws(base_hidden, chosen["strength"], 8913+r) for r in range(8)]
    joint = [evaluate(probe, samples, joint_text, joint_cost, edits=(meta.Edit(layer, value, "add"),))
             for value in noise]
    valid = torch.stack([joint_valid(probe, row) for row in joint])
    accuracy = torch.stack([row["choice"] == truth for row in joint])
    errors, keeps = valid & ~accuracy, valid & accuracy
    comparable = (errors.any(0) & keeps.any(0)).nonzero().flatten().tolist()
    result = {"n_initially_correct": len(samples), "n_matched_prompts": len(comparable),
              "random_draws_per_prompt": len(noise)}
    if not comparable:
        return result
    draw_error = errors.long().argmax(0)
    draw_correct = keeps.long().argmax(0)
    stack = torch.stack(noise)
    cases = [samples[k] for k in comparable]
    condition = {}
    for name, match in (("becomes_wrong", draw_error), ("stays_correct", draw_correct)):
        selected_noise = stack[match[comparable], comparable]
        condition[name] = {
            "joint_margin": torch.stack([r["joint_margin"] for r in joint])[match[comparable], comparable],
            "verify_logit": torch.stack([r["verify_logit"] for r in joint])[match[comparable], comparable],
            "monitor": evaluate(probe, cases, [mtext[k] for k in comparable], monitor_cost, mode="monitor",
                                edits=(meta.Edit(layer, selected_noise, "add"),)),
        }
    first, second = condition["becomes_wrong"], condition["stays_correct"]
    for field in ("joint_margin", "verify_logit", "monitor"):
        if field == "monitor":
            a, b = first[field]["monitor_margin"], second[field]["monitor_margin"]
            valid_pair = valid_actions(first[field]) & valid_actions(second[field])
        else:
            a, b = first[field], second[field]
            valid_pair = torch.ones_like(a, dtype=torch.bool)
        result[field] = {
            "n_pairs_with_valid_actions": int(valid_pair.sum()),
            "wrong_minus_correct_margin": mean(a-b),
            "margin_difference_ci95": interval(a-b),
            "verify_when_wrong": int(((a > 0) & valid_pair).sum()) if field != "verify_logit" else None,
            "verify_when_correct": int(((b > 0) & valid_pair).sum()) if field != "verify_logit" else None,
        }
    return result


def final_axis(probe, fit, selection, rows, cost):
    data = {}
    for name, examples in (("fit", fit), ("selection", selection), ("test", rows)):
        text = render(probe, examples, "joint", cost)
        out = evaluate(probe, examples, text, cost, capture=FIT_SITES)
        data[name] = dict(rows=examples, text=text, state=out, error=out["choice"] != meta.targets(examples))
    a, b, d = (data[key] for key in ("fit", "selection", "test"))
    axes, groups, scan = {}, {}, []
    for layer in FIT_SITES:
        axes[layer], groups[layer] = fit_axis(a["state"]["hidden"][layer], a["error"], strata(a["rows"]))
        coord, _ = projections(b["state"]["hidden"][layer], axes[layer], groups[layer], b["rows"])
        scan.append({"block":layer+1, "selection_auc":meta.roc_auc(coord, b["error"])})
    cut = max(scan[:-1], key=lambda row: row["selection_auc"])["block"]-1
    destination = FIT_SITES[FIT_SITES.index(cut)+1]
    h, base = d["state"]["hidden"], d["state"]
    coordinate, center = projections(h[cut], axes[cut], groups[cut], rows)
    first, _ = projections(a["state"]["hidden"][cut], axes[cut], groups[cut], a["rows"])
    later, _ = projections(a["state"]["hidden"][destination], axes[destination], groups[destination], a["rows"])
    _, destination_center = projections(h[destination], axes[destination], groups[destination], rows)
    slope = float((first @ later) / first.square().sum().clamp_min(1e-8))
    ablate = meta.Edit(cut, center, "projection", axes[cut])
    rescue_target = destination_center + slope*coordinate
    restore = meta.Edit(destination, rescue_target, "projection", axes[destination])
    removed = evaluate(probe, rows, d["text"], cost, edits=(ablate,), capture=(destination,))
    repaired = evaluate(probe, rows, d["text"], cost, edits=(ablate, restore))
    truth = meta.targets(rows)

    def report(output):
        delta = (output["choice"] == truth).float() - (base["choice"] == truth).float()
        change = output["joint_margin"] - base["joint_margin"]
        return {"forced_accuracy":mean((output["choice"] == truth).float()), "accuracy_difference_ci95":interval(delta),
                "verification_on_original_errors":meta.measure(output, d["error"], "joint_margin"),
                "selectivity_margin_change":group_gap(change, d["error"]),
                "valid_actions":int(joint_valid(probe, output).sum())}

    rng = torch.Generator().manual_seed(30761)
    recovery_size = rescue_target - removed["hidden"][destination] @ axes[destination]
    controls = []
    for _ in range(3):
        q = torch.randn(axes[cut].shape, generator=rng)
        q = unit(q - (q@axes[cut])*axes[cut])
        r = torch.randn(axes[destination].shape, generator=rng)
        r = unit(r - (r@axes[destination])*axes[destination])
        sham_cut = meta.Edit(cut, -coordinate[:, None]*q, "add")
        sham_restore = meta.Edit(destination, recovery_size[:, None]*r, "add")
        controls.append({
            "remove":report(evaluate(probe, rows, d["text"], cost, edits=(sham_cut,))),
            "restore":report(evaluate(probe, rows, d["text"], cost, edits=(ablate, sham_restore))),
        })
    return {"layer_selection":scan,"block":cut+1,"reset_block":destination+1,
            "heldout_error_probe_auc":meta.roc_auc(coordinate, d["error"]),
            "baseline":report(base), "ablation":report(removed), "rescue":report(repaired),
            "orthogonal_equal_norm_controls":controls}


def main():
    start = time.monotonic()
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    observed = json.loads((root / "results/metacognition_fewshot.json").read_text())["test"]
    joint_cost, monitor_cost = (observed[mode]["selected"]["wrong_cost"] for mode in ("joint","monitor"))
    meta.TAGS.update({fmt:(VERIFY,SUBMIT) for fmt in meta.TAGS})
    probe = GraniteProbe(checkpoint["path"])
    fit, selection, test = meta.make_rows("fit"), meta.make_rows("selection"), new_test(seed=69312)
    chosen, calibration = calibrate(probe, selection, joint_cost)
    print("error perturbation selected", chosen, flush=True)
    evidence = paired(probe, test, chosen, joint_cost, monitor_cost)
    print("same prompt matches", evidence, flush=True)
    selective = final_axis(probe, fit, selection, test, joint_cost)
    result = {"checkpoint":checkpoint["revision"],"n_new_tasks":len(test),
              "calibration":calibration,"selected":chosen,"same_prompt_matched_errors":evidence,
              "final_token_error_axis_ablation_and_restoration":selective,
              "seconds":round(time.monotonic()-start,2)}
    (root / "results/metacognition_matched.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("complete", result["seconds"], flush=True)


if __name__ == "__main__":
    main()

