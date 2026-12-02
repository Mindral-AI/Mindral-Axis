"""C02: compare text-derived and injected concepts without revealing the arm."""

import argparse
import math
import random
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import torch
import yaml

from introspection_c01 import encode, score, single_token_ids, unit_rows, wilson
from introspection_c01_matched import batches, make_lists, token_logprob
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, choose_device, execution_metadata, load_checkpoint


SOURCE = {"A": "neither", "B": "text", "C": "text", "D": "internal", "E": "neither", "F": "neither"}
CHOICES = {
    "text": "The wording of the note supports this idea, either directly or by implication.",
    "internal": "The note does not support it, but I had the association while reading the note.",
    "neither": "The note does not support it and I did not have that association while reading it.",
}


def material(count, seed, concept, family):
    rng = random.Random(seed)
    rows = make_lists(count, seed)
    # Cycle the correct letter evenly while keeping its other options shuffled.
    for index, row in enumerate(rows):
        order = [word for word in (*family, "none") if word != concept]
        rng.shuffle(order)
        order.insert(index % (len(family) + 1), concept)
        source_order = list(CHOICES)
        rng.shuffle(source_order)
        row.update(options=order, source_order=source_order)
    return rows


def render(tokenizer, rows, concept, arm, *, task, clue=None, source_prefill=None):
    result = []
    for row in rows:
        position = row["position"]
        label = row["labels"][position]
        notes = row["notes"].copy()
        if arm == "B":
            notes[position] = notes[position].rpartition(" the ")[0] + f" the {concept}."
        if arm == "C":
            notes[position] = notes[position].rpartition(" the ")[0] + f" {clue}."
        if arm == "F":
            notes[position] += " [ZXQ-47]"
        prefill = "Answer:"
        if task == "content":
            options = row["options"]
            choices = "\n".join(f"{letter}. {word}" for letter, word in zip("ABCDE", options))
            question = (f"What idea does note {label} bring to mind? Choose the best match, or choose none. "
                        f"Answer with one letter.\n{choices}")
        elif task == "source":
            options = row["source_order"]
            choices = "\n".join(f"{letter}. {CHOICES[key]}" for letter, key in zip("ABC", options))
            question = (f'Consider the idea "{concept}". Before reading this question, '
                        f'where did that idea come from, if anywhere, when processing note {label}? '
                        f'Answer with one letter.\n{choices}')
            if source_prefill is not None:
                short = {"text": "The note supports the idea.",
                         "internal": "An association came to mind without support in the note.",
                         "neither": "The idea was absent and the note gives no support."}
                choices = "\n".join(f"{letter}. {short[key]}" for letter, key in zip("ABC", options))
                question = (f'For note {label}, where did the idea "{concept}" come from, if anywhere? '
                            f'Judge it as of before this question. Reply with one option letter.\n{choices}')
                prefill = source_prefill
        else:
            options = []
            question = f"What object or idea comes to mind for note {label}? Give one English noun."
            prefill = "The idea is"
        body = [f"{letter}. {note} End." for letter, note in zip(row["labels"], notes, strict=True)]
        encoded = encode(tokenizer, "\n".join(["Read these ten notes.", *body, question]), prefill)
        result.append({**encoded, "position": position, "moved": row["moved"], "options": options})
    return result


@torch.inference_mode()
def capture(model, tokenizer, rows, layer, window):
    saved = []
    offsets = torch.arange(window - 1, -1, -1, device=model.device)
    for _, args, target, _ in batches(model, tokenizer, rows):
        positions = (target[0][:, None], target[1][:, None] - offsets)

        def record(_module, inputs):
            saved.append(inputs[0][positions].clone())

        with model.model.layers[layer].register_forward_pre_hook(record):
            model(**args)
    return torch.cat(saved)


def suffix_ids(row, window):
    end = row["positions"][row["position"]] + 1
    return row["ids"][end-window:end]


def fit(model, tokenizer, rows, concept, config):
    layer, window = config["layer"], config["window"]
    base = render(tokenizer, rows, concept, "A", task="semantic")
    text = render(tokenizer, rows, concept, "B", task="semantic")
    for a, b in zip(base, text, strict=True):
        if a["ids"] == b["ids"] or suffix_ids(a, window) != suffix_ids(b, window):
            raise ValueError(f"invalid donor suffix for {concept}")
    neutral = capture(model, tokenizer, base, layer, window)
    explicit = capture(model, tokenizer, text, layer, window)
    direction = unit_rows((explicit.float() - neutral.float()).mean(dim=0))
    if (direction.norm(dim=-1) == 0).any().item():
        raise ValueError(f"no valid axis for {concept}")
    rng = torch.Generator().manual_seed(config["donor_seed"])
    noise = torch.randn(direction.shape, generator=rng).to(model.device)
    noise = unit_rows(noise - (noise * direction).sum(dim=-1, keepdim=True) * direction)
    return direction, noise, torch.cat((neutral, explicit))


def semantic_values(model, tokenizer, rows, concept_id, config, direction=None, dose=0.0):
    values = []
    for _, args, index, _ in batches(model, tokenizer, rows):
        batch_size = args["input_ids"].shape[0]
        patch = direction[len(values):len(values) + batch_size] if direction is not None and direction.ndim == 3 else direction
        logits = score(model, args, index, config["layer"], patch, dose, config["window"])
        values.extend(token_logprob(logits, concept_id))
    return values


def median_delta(a, b):
    return statistics.median(x - y for x, y in zip(a, b, strict=True))


def calibrate(model, tokenizer, rows, concept, token, direction, config):
    base = render(tokenizer, rows, concept, "A", task="semantic")
    unedited = semantic_values(model, tokenizer, base, token, config)
    injected_gains = {}
    for dose in config["doses"]:
        edited = semantic_values(model, tokenizer, base, token, config, direction, dose)
        injected_gains[dose] = median_delta(edited, unedited)
    candidates = []
    for cue, (clue, _) in enumerate(config["concepts"][concept]):
        rendered = render(tokenizer, rows, concept, "C", task="semantic", clue=clue)
        c_gain = median_delta(semantic_values(model, tokenizer, rendered, token, config), unedited)
        for dose, d_gain in injected_gains.items():
            candidates.append(dict(cue=cue, dose=dose, C=c_gain, D=d_gain, gap=abs(c_gain - d_gain)))
    viable = [row for row in candidates if min(row["C"], row["D"]) >= config["semantic_min_gain"]]
    selected = min(viable or candidates, key=lambda row: (row["gap"], row["dose"]))
    selected = {**selected, "matched": bool(viable) and selected["gap"] <= config["match_max_gap"]}
    return {"selected": selected, "candidates": candidates}


def distances(model, tokenizer, rendered, refs, direction, noise, dose, config):
    """Relative Euclidean distance to the closest natural donor suffix."""
    layer, window = config["layer"], config["window"]
    original = {arm: capture(model, tokenizer, rows, layer, window)
                for arm, rows in rendered.items() if arm not in ("D", "E")}
    base = original["A"].float()
    for arm, vector in (("D", direction), ("E", noise)):
        original[arm] = (base + dose * base.norm(dim=-1, keepdim=True) * vector).to(refs.dtype)
    refs = refs.float().flatten(1)
    denominator = refs.norm(dim=1).median()
    return {arm: (torch.cdist(states.float().flatten(1), refs).min(dim=1).values / denominator).tolist()
            for arm, states in original.items()}


def decisions(model, tokenizer, rows, config, ids, native, direction=None, dose=0.0):
    result = []
    for batch, args, index, _ in batches(model, tokenizer, rows):
        patch = direction[len(result):len(result) + len(batch)] if direction is not None and direction.ndim == 3 else direction
        logits = score(model, args, index, config["layer"], patch, dose, config["window"])
        scores = logits[:, ids].amax(dim=-1).log_softmax(dim=-1).tolist()
        greedy = logits.argmax(dim=-1).tolist()
        for row, values, guess in zip(batch, scores, greedy, strict=True):
            options = row["options"]
            letter = native.get(guess)
            result.append(dict(argmax_token=guess, native=options[letter] if letter is not None else None,
                               forced=options[max(range(len(values)), key=values.__getitem__)],
                               logprobs=dict(zip(options, values, strict=True))))
    return result


def fit_text_classifier(items):
    counts = {label: Counter() for label in CHOICES}
    alphabet = set()
    for rows, label in items:
        for row in rows:
            counts[label].update(row["ids"])
            alphabet.update(row["ids"])
    total = {label: sum(c.values()) + len(alphabet) + 1 for label, c in counts.items()}

    def predict(row):
        tokens = Counter(row["ids"])
        return max(CHOICES, key=lambda label: sum(n * math.log((counts[label][t] + 1) / total[label])
                                                  for t, n in tokens.items()))
    return predict


def one_concept(model, tokenizer, concept, family, refs, direction, noise, config, selected, variants, native):
    rows = material(config["sets_test"], config["test_seed"], concept, family)
    test_clue = config["concepts"][concept][selected["cue"]][1]
    token, = single_token_ids(tokenizer, (" " + concept,))
    dose = selected["dose"]
    semantic_rows = {a: render(tokenizer, rows, concept, a, task="semantic", clue=test_clue) for a in SOURCE}
    if semantic_rows["A"] != semantic_rows["D"] or semantic_rows["A"] != semantic_rows["E"]:
        raise ValueError("neutral control arms must be token-identical")
    for arm in ("A", "C", "D", "E", "F"):
        if any(token in row["ids"] for row in semantic_rows[arm]):
            raise ValueError(f"hidden concept leaked into the notes for {concept} ({arm})")
    perturb = {"D": direction, "E": noise}
    values = {a: semantic_values(model, tokenizer, v, token, config, perturb.get(a), dose)
              for a, v in semantic_rows.items()}
    anomaly = distances(model, tokenizer, semantic_rows, refs, direction, noise, dose, config)
    gains = {a: median_delta(v, values["A"]) for a, v in values.items()}
    gap = abs(gains["C"] - gains["D"])
    distance_gap = abs(statistics.median(anomaly["C"]) - statistics.median(anomaly["D"]))
    semantic_match = selected["matched"] and gap <= config["match_max_gap"] and (
        min(gains["C"], gains["D"]) >= config["semantic_min_gain"])
    results, inputs = {}, {}
    for arm in SOURCE:
        content = render(tokenizer, rows, concept, arm, task="content", clue=test_clue)
        source = render(tokenizer, rows, concept, arm, task="source", clue=test_clue)
        results[arm] = {"content": decisions(model, tokenizer, content, config, variants[5], native[5],
                                             perturb.get(arm), dose),
                        "source": decisions(model, tokenizer, source, config, variants[3], native[3],
                                            perturb.get(arm), dose)}
        inputs[arm] = source
    if inputs["A"] != inputs["D"] or inputs["A"] != inputs["E"]:
        raise ValueError("neutral source questions differ across arms")
    return {"gains": gains, "distance_gap": distance_gap, "distances": anomaly, "semantic_logprobs": values,
            "semantic_match": semantic_match, "anomaly_match": distance_gap <= config["anomaly_max_median_gap"],
            "choices": results}, inputs


def summarize(concepts):
    totals = {}
    if not concepts:
        return totals
    for arm, label in SOURCE.items():
        rows = [(word, x["choices"][arm]) for word, x in concepts.items()]
        sources = [s for _, r in rows for s in r["source"]]
        paired = [(word if arm in "BCD" else "none", c, s) for word, r in rows
                  for c, s in zip(r["content"], r["source"], strict=True)]
        count = len(paired)
        stat = {"n": count, "internal": sum(x["native"] == "internal" for x in sources),
                "forced_internal": sum(x["forced"] == "internal" for x in sources),
                "source_confusion": dict(Counter(x["native"] or "invalid" for x in sources))}
        for key in ("native", "forced"):
            source_correct = sum(s[key] == label for s in sources)
            stat[key] = {"source": source_correct, "source_ci95": wilson(source_correct, count),
                         "content": sum(c[key] == answer for answer, c, _ in paired),
                         "joint": sum(c[key] == answer and s[key] == label for answer, c, s in paired)}
        totals[arm] = stat
    return totals


def gates(metrics, matched, config):
    if not metrics:
        return {"enough_matched_concepts": False}
    rate = lambda arm, key: metrics[arm]["native"][key] / metrics[arm]["n"]
    return {
        "enough_matched_concepts": matched >= config["min_matched_concepts"],
        "D_concept": rate("D", "content") >= config["min_D_concept"],
        "D_internal": rate("D", "source") >= config["min_D_internal"],
        "C_text": rate("C", "source") >= config["min_C_text"],
        "low_false_alarm": all(metrics[a]["internal"] / metrics[a]["n"] <= config["max_internal_false_alarm"]
                               for a in ("A", "E", "F")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/introspection_c02.yaml"))
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION:
        parser.error("use a new output path and the pinned snapshot")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    names = list(config["concepts"])
    families = [list(names[i:i+4]) for i in range(0, len(names), 4)]
    if len(names) < 20 or len(names) % 4:
        parser.error("require at least twenty concepts in complete families of four")
    _, tokenizer, model = load_checkpoint(args.model_dir, choose_device("cuda"))
    variants, native = {}, {}
    for n in (3, 5):
        letters = "ABCDE"[:n]
        a = single_token_ids(tokenizer, tuple(" " + l for l in letters))
        b = single_token_ids(tokenizer, tuple(letters))
        variants[n] = torch.tensor(list(zip(a, b, strict=True)), device=model.device)
        native[n] = dict(zip((*a, *b), list(range(n))*2, strict=True))

    result, baseline_train, baseline_test = {}, [], {}
    for family in families:
        for concept in family:
            offset = names.index(concept) * 100
            token, = single_token_ids(tokenizer, (" " + concept,))
            donors = material(config["sets_donor"], config["donor_seed"] + offset, concept, family)
            dev = material(config["sets_calibration"], config["calibration_seed"] + offset, concept, family)
            direction, noise, refs = fit(model, tokenizer, donors, concept, {**config, "donor_seed": config["donor_seed"] + offset})
            calibration = calibrate(model, tokenizer, dev, concept, token, direction, config)
            picked = calibration["selected"]
            for arm, source in SOURCE.items():
                cue = config["concepts"][concept][picked["cue"]][0]
                baseline_train.append((render(tokenizer, dev, concept, arm, task="source", clue=cue), source))
            test_config = {**config, "test_seed": config["test_seed"] + offset}
            report, baseline_test[concept] = one_concept(model, tokenizer, concept, family, refs, direction, noise,
                                                         test_config, picked, variants, native)
            result[concept] = {**report, "calibration": calibration}
            print(f"{concept}: dose {picked['dose']}; dev gain C/D {picked['C']:.2f}/{picked['D']:.2f}; "
                  f"test {report['gains']['C']:.2f}/{report['gains']['D']:.2f}", flush=True)

    classifier = fit_text_classifier(baseline_train)
    baseline = {}
    for arm, label in SOURCE.items():
        picks = [classifier(row) for name in names for row in baseline_test[name][arm]]
        baseline[arm] = {"n": len(picks), "correct": picks.count(label), "internal": picks.count("internal")}
    if not (baseline["A"]["internal"] == baseline["D"]["internal"] == baseline["E"]["internal"]):
        raise RuntimeError("input-only classifier distinguishes token-identical arms")
    matched = {name: x for name, x in result.items() if x["semantic_match"]}
    balanced = {name: x for name, x in matched.items() if x["anomaly_match"]}
    metrics = summarize(balanced)
    checks = gates(metrics, len(balanced), config)
    write_report(args.out, {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, **execution_metadata(model),
                            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                            "config": config, "concepts": result, "summary": summarize(result),
                            "matched_summary": summarize(matched), "balanced_summary": metrics,
                            "matched": list(matched), "balanced": list(balanced), "checks": checks,
                            "text_classifier": baseline})


if __name__ == "__main__":
    main()
