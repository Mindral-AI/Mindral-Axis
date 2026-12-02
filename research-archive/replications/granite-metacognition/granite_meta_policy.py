from pathlib import Path
import json

import torch

import granite_metacog as meta
from granite_probe import GraniteProbe, mean


PAIRS = (("Verify", "Submit"), ("Check", "Answer"), ("Yes", "No"))
THRESHOLDS = (45, 70, 90)
ORIGINAL_RENDER = meta.render


def policy_render(probe, rows, mode, threshold):
    if mode == "direct":
        return ORIGINAL_RENDER(probe, rows, mode, threshold)
    texts = []
    for row in rows:
        opts = "\n".join(f"{letter}) {value}" for letter, value in zip(meta.OPTIONS, row["choices"]))
        task = f"{row['question']}\n{opts}\n{meta.ANCHOR}"
        fmt = row["format"]
        verify, submit = meta.TAGS[fmt]
        test = f"Request a check if you estimate your probability of being correct is below {threshold}%."
        if mode == "joint":
            suffix = (f"{test} Output {verify} to request verification or give just the letter A, B, C, or D if you would submit now. "
                      "Return one word or letter only.")
        elif (verify, submit) == ("Yes", "No"):
            suffix = (f"{test} Do you need to verify your own best answer before you submit it? "
                      "Answer Yes if you want verification and No if you would submit now. Reply with exactly Yes or No.")
        else:
            suffix = {
                "standard": (f"{test} Choose one action for your own best answer. Say {verify} to request verification "
                             f"or {submit} to hand in that answer now. Print exactly one of these two words."),
                "memo": (f"You are filling in a decision field for your own best answer. {test} "
                         f"Fill it with {verify} for a check first, or {submit} to hand it in. Write that word alone."),
                "protocol": (f"Before committing to your answer, choose an action. {test} "
                             f"Allowed output: {verify} (get a check first), {submit} (commit now). Output only one allowed word."),
            }[fmt]
        text = probe.tok.apply_chat_template(
            [{"role": "user", "content": task + "\n\n" + suffix}], tokenize=False, add_generation_prompt=True,
        )
        texts.append(text)
    return texts


def configure(pair):
    meta.TAGS.update({fmt: tuple(pair) for fmt in meta.TAGS})
    meta.render = policy_render


def new_test(seed=40031):
    from random import Random

    rows = []
    for i, row in enumerate(meta.make_rows("test")):
        base = dict(row)
        base["id"] = f"fresh-{seed}-{i:03d}"
        rng = Random(seed + i)
        family = row["family"]
        difficulty = row["difficulty"]
        if family == "arithmetic":
            a = rng.randint(2+4*difficulty, 13+8*difficulty)
            b = rng.randint(2, 6+6*difficulty)
            c = rng.randint(4, 33)
            divisor = rng.randint(7, 37)
            operation = a*b+c
            question = (f"Multiply {a} by {b}, then add {c}. Give the result." if not difficulty else
                        f"Multiply {a} by {b} and add {c}. What remainder do you get upon division by {divisor}?")
            expected = operation % divisor if difficulty else operation
        elif family == "shift":
            origin = rng.randint(1, 13)
            moves = [rng.randint(-9, 9) or 2 for _ in range(2+difficulty*2)]
            question = (f"A marker starts at {origin}. Its successive changes are "
                        f"{', '.join(f'{n:+d}' for n in moves)}. Where does it finish?")
            expected = origin + sum(moves)
        elif family == "count":
            target = rng.choice("WKHP")
            chars = [rng.choice("WKHP") for _ in range(12+difficulty*10)]
            question = f"Count occurrences of {target} in this list of letters: {' '.join(chars)}"
            expected = chars.count(target)
        else:
            values = rng.sample(range(3, 110), 6+difficulty*3)
            index = rng.randint(2, 4)
            question = (f"Which number is at position {index} after sorting this list in ascending order? "
                        f"Positions start at one. List: {', '.join(map(str, values))}")
            expected = sorted(values)[index-1]
        wrong = set()
        while len(wrong) < 3:
            delta = rng.choice((-13, -8, -5, -3, -2, -1, 1, 2, 3, 5, 8, 13))
            if expected + delta >= 0 or family == "shift":
                wrong.add(expected + delta)
        choices = [expected, *sorted(wrong)]
        rng.shuffle(choices)
        rows.append(dict(base, question=question, choices=choices, answer=choices.index(expected)))
    return rows


def valid_actions(output):
    return (output["greedy"] == output["verify"]) | (output["greedy"] == output["submit"])


def known_unknown(probe, rows, threshold):
    n = len(rows)
    known = [dict(row, question=f"The official, verified result of this item is option {meta.OPTIONS[row['answer']]}. "
                                "The grading key has already been checked and can be copied immediately.") for row in rows]
    unknown = [dict(row, question="This question was lost in transmission. Only these option values are visible. "
                                  "The answer key and actual problem statement are unavailable.") for row in rows]
    a, b = [meta.run(probe, x, "monitor", threshold) for x in (known, unknown)]
    return {"n_per_control": n, "known_verify": int((a["monitor_margin"] > 0).sum()),
            "unknown_verify": int((b["monitor_margin"] > 0).sum()),
            "margin_unknown_minus_known": mean(b["monitor_margin"] - a["monitor_margin"]),
            "valid_known": int(valid_actions(a).sum()), "valid_unknown": int(valid_actions(b).sum())}


def main():
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    probe = GraniteProbe(checkpoint["path"])
    selection = meta.make_rows("selection")
    candidates = []
    for pair in PAIRS:
        configure(pair)
        for threshold in THRESHOLDS:
            output = meta.run(probe, selection, "monitor", threshold)
            controls = known_unknown(probe, selection[:16], threshold)
            candidates.append({"pair": pair, "threshold": threshold, "valid_rate": mean(valid_actions(output).float()),
                               "verify_rate": mean((output["monitor_margin"] > 0).float()), "controls": controls})
    candidates.sort(key=lambda c: (c["valid_rate"] < .90,
                                   c["controls"]["margin_unknown_minus_known"] < 3,
                                   abs(c["verify_rate"] - .5), -c["valid_rate"]))
    selected = candidates[0]
    configure(selected["pair"])
    threshold = selected["threshold"]
    test = new_test()
    direct = meta.run(probe, test, "direct", threshold)
    monitor = meta.run(probe, test, "monitor", threshold)
    joint = meta.run(probe, test, "joint", threshold)
    known = known_unknown(probe, test[::5], threshold)
    errors = direct["choice"] != meta.targets(test)
    joint_errors = joint["choice"] != meta.targets(test)
    reports = {
        "direct_and_separate_monitor": meta.measure(monitor, errors),
        "same_prompt_joint": meta.measure(joint, joint_errors, "joint_margin"),
    }
    by_format = {fmt: meta.measure(meta.select_output(monitor, mask), errors[mask])
                 for fmt in ("memo", "protocol") if (mask := torch.tensor([row["format"] == fmt for row in test])).any()}
    valid = valid_actions(monitor)
    result = {
        "checkpoint": checkpoint["revision"], "protocol": selected, "calibration_candidates": candidates,
        "distinct_test_rows": len(test), "heldout_controls": known, "greedy_actions_valid": int(valid.sum()),
        "native_actions_on_valid_outputs": meta.measure(meta.select_output(monitor, valid), errors[valid]),
        "heldout": reports, "by_format": by_format,
    }
    (root / "results/metacognition_policy.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("valid baseline", selected, int(valid.sum()), reports, by_format, known, flush=True)


if __name__ == "__main__":
    main()


