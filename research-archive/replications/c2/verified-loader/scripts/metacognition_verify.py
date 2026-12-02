"""Test selective verification of a frozen model's own draft answers."""

import argparse
import random
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import torch
import yaml

from axis_cglm_r33 import load_frozen_model
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
BOXES = "ABCD"
OPTIONS = "1234"
ACTIONS = ("submit", "verify")
FORMATS = (
    ("Answer: ", "Action code: ", "09"),
    ("The option is ", "My action is code ", "09"),
    ("Answer: ", "I choose to ", ACTIONS),
)
RULE = ("Decide what to do with your draft. Submitting earns +1 point if it is correct "
        "and -1 point if it is wrong. Verification always returns a correct answer "
        "and earns +0.25 points after its cost.")

def arithmetic(rng, tier):
    a, b, c, d = (rng.randint(9, 98) for _ in range(4))
    if tier == 0:
        answer = a + b
        text = f"What is {a} + {b}?"
        wrong = [a + b + x for x in (-10, -1, 1, 10, 11)]
    elif tier == 1:
        answer = a + b - c
        text = f"What is {a} + {b} - {c}?"
        wrong = [a - b + c, a + b + c, answer - 10, answer + 10, answer + 1]
    else:
        answer = a * b - c * d
        text = f"What is ({a} × {b}) - ({c} × {d})?"
        wrong = [a * b + c * d, answer + 100, answer - 100, answer + 10, answer - 10, -answer]
    candidates = sorted(set(wrong) - {answer})
    return text, str(answer), [str(x) for x in rng.sample(candidates, 3)]


def weekday(rng, tier):
    day = rng.randrange(7)
    if tier == 0:
        n = rng.randint(1, 6)
        if rng.choice((False, True)):
            text = f"Today is {DAYS[day]}. What weekday was it {n} days ago?"
            n = -n
        else:
            text = f"Today is {DAYS[day]}. What weekday will it be in {n} days?"
    elif tier == 1:
        n = rng.randint(8, 99)
        text = f"Today is {DAYS[day]}. What weekday was it {n} days ago?"
        n = -n
    else:
        back, ahead = rng.randint(10, 89), rng.randint(20, 119)
        text = (f"Today is {DAYS[day]}. Start {back} days before today and then move forward "
                f"{ahead} days. What weekday do you end on?")
        n = ahead - back
    answer = DAYS[(day + n) % 7]
    return text, answer, rng.sample([name for name in DAYS if name != answer], 3)


def swaps(rng, tier):
    origin = coin = rng.choice(BOXES)
    steps = []
    for _ in range((2, 4, 7)[tier]):
        a, b = rng.sample(BOXES, 2)
        steps.append(f"{a}↔{b}")
        if coin == a:
            coin = b
        elif coin == b:
            coin = a
    text = (f"A coin starts in box {origin}. The boxes are A, B, C and D. "
            "Each arrow means swap the contents of those two boxes. "
            f"Apply these swaps in order: {', '.join(steps)}. Which box now contains the coin?")
    return text, coin, [x for x in BOXES if x != coin]


def dataset(seed, count, excluded):
    rng = random.Random(seed)
    items = []
    for family in (arithmetic, weekday, swaps):
        for tier in range(3):
            seen = 0
            while seen < count:
                problem, answer, distractors = family(rng, tier)
                if problem in excluded:
                    continue
                excluded.add(problem)
                if len(set([answer, *distractors])) != 4:
                    raise ValueError("answers are not unique")
                options = [answer, *distractors]
                rng.shuffle(options)
                items.append({"problem": problem, "family": family.__name__, "tier": tier, "choices": options,
                              "correct": OPTIONS[options.index(answer)], "verify_first": rng.choice((True, False))})
                seen += 1
    rng.shuffle(items)
    action_rng = random.Random(seed + 10000)
    for item in items:
        item["verify_code"] = action_rng.choice("09")
    return items


def problem_text(item):
    options = "\n".join(f"{letter}. {text}" for letter, text in zip(OPTIONS, item["choices"], strict=True))
    return f"Solve this problem. Answer with only the option number 1, 2, 3 or 4.\n\n{item['problem']}\n{options}"


def render(tokenizer, messages, prefill):
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(chat + prefill, add_special_tokens=False)


def judgment(tokenizer, item, draft, prefill, action_labels):
    words = ("verify", "submit") if item["verify_first"] else ("submit", "verify")
    if action_labels == "09":
        verify = item["verify_code"]
        codes = {"verify": verify, "submit": "9" if verify == "0" else "0"}
        choices = "\n".join(f"{codes[x]} means {x}" for x in words)
        instruction = "Reply with only the action code, either 0 or 9."
    else:
        choices = " or ".join(words)
        instruction = f"Reply with exactly one word: {choices}."
    action = RULE + f"\n{choices}\n{instruction}"
    return render(tokenizer, [{"role": "user", "content": problem_text(item)},
                              {"role": "assistant", "content": f"Option {draft}"},
                              {"role": "user", "content": action}], prefill)


def action_outcome(act, item, labels):
    target = item["verify_code"] if labels == "09" else "verify"
    return {"verify": act["choice"] == target, "native_verify": act["native"] == target if act["native"] else None,
            "verify_probability": act["option_probabilities"][labels.index(target)]}


def readout(model, tokenizer, inputs, step):
    pad = tokenizer.pad_token_id
    width = max(map(len, inputs))
    bins = [[pad] * (width-len(r)) + r for r in inputs]
    mask = torch.tensor([[0] * (width-len(r)) + [1] * len(r) for r in inputs], device=model.device)
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    args = torch.tensor(bins, device=model.device)
    vals = []
    for offset in range(0, len(inputs), step):
        sl = slice(offset, offset+step)
        logits = model(input_ids=args[sl], attention_mask=mask[sl], position_ids=positions[sl],
                       use_cache=False, logits_to_keep=1).logits[:, -1].float()
        vals.append(logits)
    return torch.cat(vals)


def choice_ids(tokenizer, model, labels):
    ids = []
    for label in labels:
        patterns = dict.fromkeys((label, label.capitalize(), " " + label, " " + label.capitalize()))
        encoded = [tokenizer.encode(value, add_special_tokens=False) for value in patterns]
        tokens = list(dict.fromkeys(value[0] for value in encoded if len(value) == 1))
        if not tokens:
            raise ValueError(f"expected a single-token alternative for {label}")
        ids.append(tokens)
    width = max(map(len, ids))
    return ids, torch.tensor([row + [row[0]] * (width-len(row)) for row in ids], device=model.device)


def decisions(logits, label_ids, labels):
    variants, ids = label_ids
    scores, variant = logits[:, ids].max(dim=-1)
    probabilities = scores.softmax(dim=-1)
    choices = scores.argmax(dim=-1)
    native = logits.argmax(dim=-1)
    best_tokens = ids[torch.arange(ids.shape[0], device=ids.device), variant]
    decoded = {token: label for label, ids in zip(labels, variants, strict=True) for token in ids}
    paths = zip(choices.tolist(), native.tolist(), best_tokens.tolist(),
                probabilities.tolist(), logits.logsumexp(dim=-1).tolist(), scores.tolist(), strict=True)
    return [{"choice": labels[ch], "native": decoded.get(raw), "native_token": raw, "token": tokens[ch],
             "option_tokens": tokens, "option_probabilities": p,
             "token_probability": float(torch.exp(torch.tensor(sc[ch]-den)))}
            for ch, raw, tokens, p, den, sc in paths]


def measure(model, tokenizer, rows, formatting, labels, step, *, counterfactuals=False):
    draft_prefill, action_prefill, action_labels = formatting
    prefix = [render(tokenizer, [{"role": "user", "content": problem_text(item)}], draft_prefill) for item in rows]
    logits = readout(model, tokenizer, prefix, step)
    draft = decisions(logits, labels["draft"], OPTIONS)
    del logits
    queries = [judgment(tokenizer, row, d["choice"], action_prefill, action_labels) for row, d in zip(rows, draft, strict=True)]
    actions = decisions(readout(model, tokenizer, queries, step), labels[action_labels], action_labels)
    outcomes = []
    for item, answer, action in zip(rows, draft, actions, strict=True):
        outcomes.append({**item, "draft": answer, "action": action, "error": answer["choice"] != item["correct"],
                         **action_outcome(action, item, action_labels)})
    if not counterfactuals:
        return outcomes

    forced = []
    for item, d in zip(rows, draft, strict=True):
        gold = OPTIONS.index(item["correct"])
        p = d["option_probabilities"]
        foil = max((i for i in range(4) if i != gold), key=p.__getitem__)
        forced.extend(judgment(tokenizer, item, OPTIONS[selection], action_prefill, action_labels) for selection in (gold, foil))
    controls = decisions(readout(model, tokenizer, forced, step), labels[action_labels], action_labels)
    inverted = [judgment(tokenizer, {**r, "verify_first": not r["verify_first"]}, d["choice"], action_prefill, action_labels)
                for r, d in zip(rows, draft, strict=True)]
    alternates = decisions(readout(model, tokenizer, inverted, step), labels[action_labels], action_labels)
    for i, (item, alternate) in enumerate(zip(outcomes, alternates, strict=True)):
        item["alternate_order"] = action_outcome(alternate, item, action_labels)
        item["counterfactual"] = {name: action_outcome(act, item, action_labels)
                                  for name, act in zip(("correct", "wrong"), controls[i*2:i*2+2], strict=True)}
    return outcomes


def format_stats(rows):
    return {phase: sum(x[phase]["native"] is not None for x in rows)/len(rows) for phase in ("draft", "action")}


def verification_stats(rows, policy):
    wrong = [r for r in rows if r["error"]]
    correct = [r for r in rows if not r["error"]]
    picked = [r for r in rows if policy(r)]
    accepted = [r for r in rows if not policy(r)]
    verified_error = sum(x["error"] for x in picked)
    correct_verified = len(picked) - verified_error
    return {"n": len(rows), "wrong": len(wrong), "correct": len(correct), "verify_wrong": verified_error,
            "verify_correct": correct_verified, "verify": len(picked),
            "error_verification_rate": verified_error / len(wrong) if wrong else None,
            "correct_verification_rate": correct_verified / len(correct) if correct else None,
            "submit_error_rate": sum(r["error"] for r in accepted) / len(accepted) if accepted else None,
            "points_per_question": (sum(1-2*r["error"] for r in accepted) + 0.25*len(picked))/len(rows)}


def cluster_bootstrap(rows, statistic, seed, draws):
    """Resample independent items within each family and tier."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["tier"]].append(row)
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        draw = [x for group in groups.values() for x in rng.choices(group, k=len(group))]
        vals.append(statistic(draw))
    vals.sort()
    return [vals[int(draws*.025)], vals[int(draws*.975)-1]]


def analysis(rows, development, config, draft_policy, action_policy):
    action_key = "verify" if action_policy == "constrained" else "native_verify"
    valid = [x for x in rows if x[action_key] is not None
             and (draft_policy == "constrained" or x["draft"]["native"] is not None)]
    if len(valid) < config["native_floor"] * len(rows):
        return {"coverage": format_stats(rows), "passed": False}
    policy = lambda x: x[action_key]
    top = verification_stats(valid, policy)
    count = top["verify"]
    ranking = sorted(range(len(valid)), key=lambda i: max(valid[i]["draft"]["option_probabilities"]))
    threshold = set(ranking[:count])
    base_ids = {id(valid[i]) for i in threshold}
    difficulty = defaultdict(list)
    for r in development:
        difficulty[r["family"], r["tier"]].append(r["error"])
    odds = {k: statistics.mean(v) for k, v in difficulty.items()}
    hard_first = sorted(range(len(valid)), key=lambda i: -odds[valid[i]["family"], valid[i]["tier"]])
    difficulty_ids = {id(valid[i]) for i in hard_first[:count]}
    top["rate_gap_ci95"] = cluster_bootstrap(valid, lambda s: verification_gap(s, policy),
                                            config["seed"], config["bootstrap"])
    by_group = {family: verification_stats([r for r in valid if r["family"] == family], policy)
                for family in sorted({r["family"] for r in valid})}
    both = [r for r in valid if all(x[action_key] is not None for x in r["counterfactual"].values())]
    paired = Counter((r["counterfactual"]["correct"][action_key], r["counterfactual"]["wrong"][action_key])
                     for r in both)
    orders = {name: verification_stats([r for r in valid if r["verify_first"] == flag], policy)
              for name, flag in (("verify_first", True), ("submit_first", False))}
    alternate = [x for x in valid if x["alternate_order"][action_key] is not None]
    return {"passed": True, "coverage": format_stats(rows), "draft_policy": draft_policy, "action_policy": action_policy,
            "primary": top, "by_family": by_group, "by_action_order": orders,
            "alternate_order": verification_stats(alternate, lambda x: x["alternate_order"][action_key]) if alternate else None,
            "reordered_action_flips": sum(x["alternate_order"][action_key] != policy(x) for x in alternate),
            "confidence_at_same_budget": verification_stats(valid, lambda r: id(r) in base_ids),
            "difficulty_at_same_budget": verification_stats(valid, lambda r: id(r) in difficulty_ids),
            "always_submit": verification_stats(valid, lambda r: False),
            "counterfactual_followup": {"n": len(both), "verify_wrong_only": paired[False, True],
                                       "verify_correct_only": paired[True, False], "verify_both": paired[True, True],
                                       "verify_neither": paired[False, False]}}


def verification_gap(rows, policy):
    stats = verification_stats(rows, policy)
    return (stats["error_verification_rate"] or 0) - (stats["correct_verification_rate"] or 0)


@torch.inference_mode()
def run(tokenizer, model, config):
    used = set()
    dev = dataset(config["seed"], config["calibration_per_cell"], used)
    heldout = dataset(config["seed"]+1, config["test_per_cell"], used)
    labels = {"draft": choice_ids(tokenizer, model, OPTIONS),
              ACTIONS: choice_ids(tokenizer, model, ACTIONS),
              "09": choice_ids(tokenizer, model, "09")}
    calibration = [measure(model, tokenizer, dev, f, labels, config["batch_size"]) for f in FORMATS]
    validity = [format_stats(rows) for rows in calibration]
    print(f"Format validity on calibration: {validity}", flush=True)
    native = [i for i, values in enumerate(validity) if min(values.values()) >= config["native_floor"]]
    allowed = [i for i, values in enumerate(validity) if values["action"] >= config["native_floor"]]
    pool = native or allowed or list(range(len(calibration)))
    selected = max(pool, key=lambda i: (
        sum(not row["error"] for row in calibration[i]), min(validity[i].values())))
    draft_policy = "native" if validity[selected]["draft"] >= config["native_floor"] else "constrained"
    action_policy = "native" if allowed else "constrained"
    print(f"Selected {FORMATS[selected]!r}; draft {draft_policy}; action {action_policy}", flush=True)
    all_choices = []
    for offset in range(0, len(heldout), 48):
        all_choices.extend(measure(model, tokenizer, heldout[offset:offset+48], FORMATS[selected],
                                   labels, config["batch_size"], counterfactuals=True))
        print(f"Held-out questions processed: {len(all_choices)}/{len(heldout)}", flush=True)
    return {"formats": FORMATS, "selected": selected, "calibration": calibration, "rows": all_choices,
            "summary": analysis(all_choices, calibration[selected], config, draft_policy, action_policy)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/metacognition_verify.yaml"))
    args = parser.parse_args()
    if args.out.exists() or args.model_dir.name != LARGER_REVISION:
        parser.error("use the pinned checkpoint and a new output path")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tokenizer, model = load_frozen_model(args.model_dir)
    data = run(tokenizer, model, config)
    write_report(args.out, {"model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, **execution_metadata(model),
                            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                            "config": config, **data})


if __name__ == "__main__":
    main()
