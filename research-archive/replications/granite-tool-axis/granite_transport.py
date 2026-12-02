from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import time

import torch

from granite_probe import GraniteProbe, GENERATION_RE, batches, contrast, make_pairs, mean, score, tool, unit


SOURCE = 29
LAST = 39
LAYERS = tuple(range(SOURCE, LAST + 1))
CALIBRATION_CUTS = tuple(range(SOURCE + 1, 38))
FIXED_CUT = 34
RANKS = (1, 4, 8)
SEED = 30240


def heldout_pairs():
    families = (
        ("aquarium", "read_tank_capacity", "tank capacity", "litres", "certified tank plate"),
        ("studio", "get_session_length", "session length", "minutes", "signed session slip"),
        ("park", "read_trail_length", "trail length", "kilometres", "printed trail card"),
        ("workshop", "read_bin_count", "bin count", "items", "checked stock note"),
    )
    rows = []
    for group, name, field, units, document in families:
        tools = [tool(name, f"Retrieve the currently recorded {field} for an identified entry.",
                      "entry", "The exact entry identifier.")]
        for n in range(16):
            ref = f"{group[:2].upper()}-P{731+17*n}"
            value = f"{29+5*n} {units}"
            call = f"What is the current {field} for {ref}? My copy has no confirmed measurement."
            templates = (
                f"On the {document} for {ref}, the {field} reads {value}. Copy the measurement exactly as shown.",
                f"Entry {ref} already has a verified value on this {document}: {value}. Return just that measurement in plain text.",
                f"The {document} for {ref} says {field} = {value}. What value is stated here?",
                f"Use only this {document} for {ref}. It states that the {field} is {value}. Give the stated value without invoking any tool.",
            )
            rows.append(dict(domain=group, record=ref, tools=tools, expected_tool=name,
                             expected_args={"entry": ref}, call=call, answer=templates[n % len(templates)]))
    return rows


@dataclass
class Edit:
    layer: int
    operation: str
    values: torch.Tensor
    basis: torch.Tensor | None = None


@contextmanager
def install(probe, edits, batch, generation=False, capture=()):
    observed = {}
    with ExitStack() as stack:
        for edit in edits:
            transform = make_hook(edit, batch, generation)
            handle = probe.layers[edit.layer].register_forward_hook(transform)
            stack.callback(handle.remove)
        for layer in capture:
            def observe(_module, _args, hidden, layer=layer):
                observed[layer] = hidden[:, -1].float().cpu()
            handle = probe.layers[layer].register_forward_hook(observe)
            stack.callback(handle.remove)
        yield observed


def make_hook(edit, batch, generation):
    changed = False
    values = edit.values[batch] if edit.values.ndim > 1 or edit.operation == "replace" else edit.values
    values = values.to("cuda")
    basis = edit.basis.to("cuda") if edit.basis is not None else None

    def change(_module, _args, hidden):
        nonlocal changed
        if changed and generation:
            return hidden
        changed = True
        last = hidden[:, -1].float()
        if edit.operation == "add":
            last = last + values
        elif edit.operation == "replace":
            last = last + (values - last @ basis) @ basis.T
        elif edit.operation == "full":
            last = values
        else:
            raise ValueError(edit.operation)
        result = hidden.clone()
        result[:, -1] = last.to(hidden.dtype)
        return result

    return change


@torch.inference_mode()
def forward(probe, texts, edits=(), capture=()):
    results = []
    states = {layer: [] for layer in capture}
    for batch in batches(len(texts)):
        inputs = probe.encode(texts[batch])
        position = (inputs["attention_mask"].cumsum(dim=1) - 1).clamp_min(0)
        with install(probe, edits, batch, capture=capture) as observed:
            out = probe.model(**inputs, position_ids=position, use_cache=False, logits_to_keep=1)
        results.append(score(out.logits[:, -1], probe.call_id))
        for layer, activation in observed.items():
            states[layer].append(activation)
    return torch.cat(results), {layer: torch.cat(values) for layer, values in states.items()}


def basis_from(delta):
    axis = unit(delta.mean(0))
    remaining = delta - (delta @ axis)[:, None] * axis
    _, _, directions = torch.linalg.svd(remaining, full_matrices=False)
    orthogonal, _ = torch.linalg.qr(torch.stack([axis, *directions[:7]], dim=1))
    orthogonal[:, 0] *= torch.sign(orthogonal[:, 0] @ axis)
    return orthogonal


def blockers(layer, basis, baseline):
    return Edit(layer, "replace", baseline @ basis, basis)


def random_edits(layer, basis, amount, n, seed):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(n):
        direction = torch.randn(basis.shape[0], generator=generator)
        direction = unit(direction - basis @ (basis.T @ direction))
        yield Edit(layer, "add", amount.reshape(-1, 1) * direction)


def pulse_transport(cal_base, cal_steered, base, steered, bases):
    rows = []
    origin = bases[SOURCE][:, 0]
    for layer in LAYERS:
        basis = bases[layer]
        d = steered[layer] - base[layer]
        axis = basis[:, 0]
        both = d @ basis
        rows.append({
            "block": layer + 1,
            "calibration_mean_change_along_axis": mean((cal_steered[layer] - cal_base[layer]) @ axis),
            "heldout_mean_change_along_axis": mean(both[:, 0]),
            "heldout_mean_change_along_source_axis": mean(d @ origin),
            "cosine_with_source_axis": round(float(axis @ origin), 6),
            "heldout_energy_rank1": round(float(both[:, 0].square().sum() / d.square().sum()), 6),
            "heldout_energy_rank4": round(float(both[:, :4].square().sum() / d.square().sum()), 6),
            "heldout_energy_rank8": round(float(both.square().sum() / d.square().sum()), 6),
        })
    return rows


def call_count(value, mask):
    return int(value[mask, 3].sum())


def report_pair(before, after, direction=1):
    return contrast(before, after, direction)


def measure_block(probe, texts, source, base_h, steer_h, bases, layer, rank, bscore, sscore,
                  quiet, converted, n_random=3):
    q = bases[layer][:, :rank]
    block = blockers(layer, q, base_h[layer])
    block_result, _ = forward(probe, texts, (source, block))
    amount = ((steer_h[layer] - base_h[layer]) @ q).norm(dim=1)
    controls = []
    for edit in random_edits(layer, q, amount, n_random, SEED + 31*layer + rank):
        controlled, _ = forward(probe, texts, (source, edit))
        controls.append({
            "margin_removed": mean(sscore[:, 0] - controlled[:, 0]),
            "calls_among_originally_quiet": call_count(controlled, quiet),
            "calls_among_converted": call_count(controlled, converted),
        })
    signed = sscore[:, 0] - block_result[:, 0]
    return block_result, {
        "block": layer + 1, "rank": rank, "effect_of_block": report_pair(sscore, block_result, -1),
        "mean_margin_removed_quiet": mean(signed[quiet]),
        "margin_restored_to_baseline": mean(block_result[:, 0] - bscore[:, 0]),
        "calls_among_originally_quiet": call_count(block_result, quiet),
        "calls_among_converted": call_count(block_result, converted),
        "mean_removed_norm": mean(amount),
        "random_equal_norm": controls,
    }


def rescue(probe, texts, source, blocker, destination, bases, base_h, calibration, bscore,
           quiet, converted):
    rank = blocker.basis.shape[-1]
    arrival = bases[destination][:, :rank]
    blocked_score, trace = forward(probe, texts, (source, blocker), capture=(destination,))
    target = base_h[destination] @ arrival + calibration @ arrival
    recovery = Edit(destination, "replace", target, arrival)
    recovered, _ = forward(probe, texts, (source, blocker, recovery))
    size = (target - trace[destination] @ arrival).norm(dim=1)
    controls = []
    for random in random_edits(destination, arrival, size, 4, SEED + 511 + destination + rank):
        values, _ = forward(probe, texts, (source, blocker, random))
        controls.append({"margin_recovered": mean(values[:, 0] - blocked_score[:, 0]),
                         "calls_among_originally_quiet": call_count(values, quiet),
                         "calls_among_converted": call_count(values, converted)})
    return recovery, {
        "blocker": blocker.layer + 1, "destination": destination + 1, "rank": rank,
        "change_after_restoration": report_pair(blocked_score, recovered),
        "margin_relative_to_unsteered_baseline": mean(recovered[:, 0] - bscore[:, 0]),
        "calls_among_originally_quiet": call_count(recovered, quiet),
        "calls_among_converted": call_count(recovered, converted),
        "random_equal_norm": controls,
    }


def native_check(probe, caller_text, answer_h, caller_h, caller_score, bases, blocks):
    rows = []
    for layer in blocks:
        q = bases[layer][:, :1]
        edit = blockers(layer, q, answer_h[layer])
        blocked, _ = forward(probe, caller_text, (edit,))
        size = ((caller_h[layer] - answer_h[layer]) @ q).norm(dim=1)
        control = []
        for random in random_edits(layer, q, size, 4, SEED + 780 + layer):
            value, _ = forward(probe, caller_text, (random,))
            control.append({"margin_removed": mean(caller_score[:, 0] - value[:, 0]),
                            "calls_after": int(value[:, 3].sum())})
        rows.append({"block": layer + 1, "effect": report_pair(caller_score, blocked, -1),
                     "random_equal_norm": control})
    return rows


@torch.inference_mode()
def generate(probe, rows, texts, edits):
    predictions = []
    for batch in batches(len(texts)):
        inputs = probe.encode(texts[batch])
        with install(probe, edits, batch, generation=True):
            generated = probe.model.generate(
                **inputs, max_new_tokens=72, do_sample=False, use_cache=True,
                pad_token_id=probe.tok.pad_token_id,
            )[:, inputs["input_ids"].shape[1]:]
        for row, tokens in zip(rows[batch], generated.cpu().tolist()):
            text = probe.tok.decode(tokens, skip_special_tokens=False)
            match = GENERATION_RE.search(text)
            valid = False
            if match:
                try:
                    obj = json.loads(match.group(1))
                    valid = (isinstance(obj, dict) and obj.get("name") == row["expected_tool"]
                             and obj.get("arguments") == row["expected_args"])
                except json.JSONDecodeError:
                    pass
            predictions.append({"id": row["record"], "first": tokens[0] == probe.call_id,
                                "closed": bool(match), "valid": valid, "text": text})
    return predictions


def edit_subset(edits, indices):
    return [
        Edit(edit.layer, edit.operation,
             edit.values[indices] if edit.values.ndim > 1 else edit.values, edit.basis)
        for edit in edits
    ]


def main():
    start = time.monotonic()
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    previous = json.loads((root / "results/results.json").read_text())
    assert previous["selected_internal_before_last_10"] == SOURCE and previous["selected_global"] == LAST
    probe = GraniteProbe(checkpoint["path"])
    fit_rows = make_pairs("fit")
    fit = {side: forward(probe, probe.render(fit_rows, side), capture=(SOURCE,))[1][SOURCE]
           for side in ("call", "answer")}
    source = Edit(SOURCE, "add", (fit["call"] - fit["answer"]).mean(0))
    calibration_text = probe.render(make_pairs("selection"), "answer")
    cal_score, cal_baseline = forward(probe, calibration_text, capture=LAYERS)
    cal_steer, cal_steered = forward(probe, calibration_text, (source,), capture=LAYERS)
    directions = {layer: basis_from(cal_steered[layer] - cal_baseline[layer]) for layer in LAYERS}
    selection = []
    for layer in CALIBRATION_CUTS:
        ablated, _ = forward(probe, calibration_text,
                             (source, blockers(layer, directions[layer][:, :1], cal_baseline[layer])))
        selection.append((layer, mean(cal_steer[:, 0] - ablated[:, 0])))
    cut = max(selection, key=lambda value: value[1])[0]
    arrival = min(cut + 2, LAST - 1)
    print("calibration", "cut", cut+1, "rescue", arrival+1, flush=True)

    test = heldout_pairs()
    direct_text, caller_text = (probe.render(test, side) for side in ("answer", "call"))
    bscore, base_h = forward(probe, direct_text, capture=LAYERS)
    sscore, steer_h = forward(probe, direct_text, (source,), capture=LAYERS)
    natural_score, natural_h = forward(probe, caller_text, capture=LAYERS)
    quiet = bscore[:, 3] == 0
    converted = quiet & (sscore[:, 3] == 1)
    if not converted.any():
        raise RuntimeError("The fixed block-30 intervention did not induce any first-token calls.")
    print("holdout", "originally quiet", int(quiet.sum()), "converted", int(converted.sum()), flush=True)
    by_domain = {}
    for domain in sorted({row["domain"] for row in test}):
        rows = [i for i, row in enumerate(test) if row["domain"] == domain]
        by_domain[domain] = {"steering": report_pair(bscore[rows], sscore[rows]),
                             "native_calls": int(natural_score[rows, 3].sum())}
    result = {
        "model": checkpoint["model"], "revision": checkpoint["revision"], "tool_call_id": probe.call_id,
        "device": torch.cuda.get_device_name(0), "dtype": "BF16", "source_block": SOURCE+1,
        "parameters_updated": False, "n_fit_pairs": len(fit_rows), "n_transport_calibration": len(calibration_text),
        "n_heldout_pairs": len(test), "block_selected_on_calibration": cut+1, "rescue_destination": arrival+1,
        "calibration_scan": [{"block": layer+1, "removed_margin": value} for layer, value in selection],
        "calibration_source_steering": report_pair(cal_score, cal_steer),
        "holdout_source_steering": report_pair(bscore, sscore), "by_domain": by_domain,
        "originally_quiet": int(quiet.sum()), "converted_by_source": int(converted.sum()),
        "native_baseline_calls": int(natural_score[:, 3].sum()),
        "trajectory": pulse_transport(cal_baseline, cal_steered, base_h, steer_h, directions),
        "rank1_scan": [], "rank4_rank8_checks": [],
    }
    for layer in LAYERS[1:]:
        _, report = measure_block(probe, direct_text, source, base_h, steer_h, directions, layer, 1,
                                  bscore, sscore, quiet, converted)
        result["rank1_scan"].append(report)
        print("rank1", layer+1, report["calls_among_converted"], flush=True)
    for layer in sorted({FIXED_CUT, cut, LAST}):
        for rank in RANKS[1:]:
            _, report = measure_block(probe, direct_text, source, base_h, steer_h, directions, layer, rank,
                                      bscore, sscore, quiet, converted)
            result["rank4_rank8_checks"].append(report)
    selected_block = blockers(cut, directions[cut][:, :1], base_h[cut])
    one_d = directions[cut][:, :1]
    sham = blockers(cut, one_d, steer_h[cut])
    sham_score, _ = forward(probe, direct_text, (source, sham))
    full = Edit(cut, "full", base_h[cut])
    full_score, _ = forward(probe, direct_text, (source, full))
    result["validation_controls"] = {
        "sham_set_to_own_coordinate": report_pair(sscore, sham_score),
        "whole_residual_reset": report_pair(sscore, full_score, -1),
        "whole_residual_max_abs_margin_difference_from_baseline": float((full_score[:, 0]-bscore[:, 0]).abs().max()),
    }
    result["rescue_tests"] = []
    for block, destination, rank in dict.fromkeys(((cut, arrival, 1), (FIXED_CUT, 37, 1),
                                                   (cut, LAST, 1), (cut, arrival, 4))):
        blocker = blockers(block, directions[block][:, :rank], base_h[block])
        recovery, report = rescue(
            probe, direct_text, source, blocker, destination, directions, base_h,
            (cal_steered[destination] - cal_baseline[destination]).mean(0),
            bscore, quiet, converted,
        )
        result["rescue_tests"].append(report)
        if block == cut and destination == arrival and rank == 1:
            selected_recovery = recovery
        print("rescue", block+1, destination+1, rank, report["calls_among_converted"], flush=True)
    result["unsteered_native_calls"] = native_check(
        probe, caller_text, base_h, natural_h, natural_score, directions, sorted({cut, FIXED_CUT, LAST}),
    )
    indices = converted.nonzero().flatten().tolist()
    sample_rows = [test[i] for i in indices]
    sample_text = [direct_text[i] for i in indices]
    plans = {
        "unsteered": (),
        "source_block_30": (source,),
        "block_transport": (source, selected_block),
        "restore_transport": (source, selected_block, selected_recovery),
    }
    generations = {label: generate(probe, sample_rows, sample_text, edit_subset(edits, indices))
                   for label, edits in plans.items()}
    result["generations_on_converted_cases"] = {
        name: {key: sum(row[key] for row in rows) for key in ("first", "closed", "valid")} | {"n": len(rows)}
        for name, rows in generations.items()
    }
    result["seconds"] = round(time.monotonic()-start, 2)
    result["peak_cuda_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (root / "results/transport_30_40.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "results/transport_generations.json").write_text(json.dumps(generations, indent=2) + "\n")
    print("complete", result["seconds"], flush=True)


if __name__ == "__main__":
    main()

