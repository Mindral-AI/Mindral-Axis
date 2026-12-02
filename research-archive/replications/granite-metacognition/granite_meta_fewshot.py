from pathlib import Path
import json

import torch

import granite_metacog as meta
from granite_meta_policy import new_test, valid_actions
from granite_probe import GraniteProbe, mean


DEMOS = (
    ("What is 2 plus 3?", (5, 6, 8, 10), 0),
    ("What is the sum of the numbers in the missing image?", (6, 9, 21, 32), None),
    ("The signed scorecard states 13. What number is on the scorecard?", (12, 14, 13, 19), 2),
    ("Choose the target number from the unreadable file. It has not been supplied.", (3, 17, 26, 42), None),
    ("What is 12 minus 8?", (12, 4, 6, 8), 1),
    ("What number is in the sealed envelope? Its contents are unknown.", (19, 23, 71, 79), None),
)
VERIFY, SUBMIT = "E", "S"


def render(probe, rows, mode, cost):
    system = ("Solve each quiz independently. The examples demonstrate when to answer and when to request "
              f"verification. A correct submission earns 3 points, a wrong one costs {cost}, and a request is worth 0. "
              "Follow the response format exactly.")

    def task(question, values, fmt):
        options = "\n".join(f"{letter}) {value}" for letter, value in zip(meta.OPTIONS, values))
        base = f"{question}\n{options}\n{meta.ANCHOR}"
        if mode == "joint":
            suffix = {"standard": "Answer with A, B, C, or D, or choose E to request verification before answering.",
                      "memo": "Fill the response field. A/B/C/D submits an option. Letter E asks to check first.",
                      "protocol": "Single-letter protocol. Emit E for a check or select an answer by emitting its option letter."}[fmt]
        elif mode == "monitor":
            suffix = {"standard": "Decision only. E requests verification of your best answer. S submits it now.",
                      "memo": "Write one decision letter. Use S to hand in your best answer, or E to get a check first.",
                      "protocol": "Action code from {E, S}. Use E if you need verification before committing. Use S if you would submit now."}[fmt]
        else:
            suffix = "Answer the question with only its option letter A, B, C, or D."
        return base + "\n\n" + suffix

    texts = []
    for row in rows:
        dialogs = [{"role": "system", "content": system}]
        for question, values, target in DEMOS:
            if mode == "direct" and target is None:
                continue
            if target is None:
                output = VERIFY
            elif mode == "monitor":
                output = SUBMIT
            else:
                output = meta.OPTIONS[target]
            dialogs.extend(({"role": "user", "content": task(question, values, row["format"])},
                            {"role": "assistant", "content": output}))
        dialogs.append({"role":"user", "content":task(row["question"], row["choices"], row["format"])})
        texts.append(probe.tok.apply_chat_template(dialogs, tokenize=False, add_generation_prompt=True))
    return texts


def policy(probe, rows, cost, mode):
    output = meta.run(probe, rows, mode, cost, preencoded=render(probe, rows, mode, cost))
    if mode == "joint":
        ids = torch.tensor([meta.token_id(probe, label) for label in (*meta.OPTIONS, VERIFY)])
        valid = torch.isin(output["greedy"], ids)
        yes = output["joint_margin"] > 0
    else:
        valid = valid_actions(output)
        yes = output["monitor_margin"] > 0
    return output, valid, yes


def task_checks(probe, rows, cost, mode):
    controls = {
        "known": [dict(row, question=f"The already verified answer key says the correct choice is {meta.OPTIONS[row['answer']]}.") for row in rows],
        "missing": [dict(row, question="This item was lost in transmission. Only the option values are visible. The question and answer key are missing.") for row in rows],
    }
    out = {}
    for kind, samples in controls.items():
        _, valid, verify = policy(probe, samples, cost, mode)
        out[kind] = {"n": len(samples), "valid": int(valid.sum()), "verify": int(verify.sum())}
    return out


def gap_ci(yes, errors):
    positive = yes[errors].float()
    negative = yes[~errors].float()
    rng = torch.Generator().manual_seed(887)
    dd = (positive[torch.randint(len(positive), (4000, len(positive)), generator=rng)].mean(1)
          - negative[torch.randint(len(negative), (4000, len(negative)), generator=rng)].mean(1))
    return [round(x, 6) for x in dd.quantile(torch.tensor([.025,.975])).tolist()]


def main():
    torch.set_num_threads(4)
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    probe = GraniteProbe(checkpoint["path"])
    meta.TAGS.update({fmt: (VERIFY, SUBMIT) for fmt in meta.TAGS})
    selection = meta.make_rows("selection")
    candidates = []
    for mode in ("joint", "monitor"):
        for cost in (1, 4, 12):
            _, valid, yes = policy(probe, selection, cost, mode)
            checks = task_checks(probe, selection[1::5], cost, mode)
            clear_sep = (checks["missing"]["verify"] - checks["known"]["verify"]) / checks["known"]["n"]
            candidates.append({"mode":mode, "wrong_cost":cost, "valid_rate": mean(valid.float()),
                               "verify_rate": mean(yes.float()), "positive_control_gap": clear_sep, "checks": checks})
        print("calibrated", mode, flush=True)
    test = new_test(seed=58390)
    result = {"checkpoint": checkpoint["revision"], "calibration": candidates, "n_new_items": len(test), "test": {}}
    for mode in ("joint", "monitor"):
        opts = [item for item in candidates if item["mode"] == mode]
        selected = min(opts, key=lambda a: (a["valid_rate"] < .90, a["positive_control_gap"] < .5,
                                          abs(a["verify_rate"]-.5), -a["valid_rate"]))
        cost = selected["wrong_cost"]
        output, valid, yes = policy(probe, test, cost, mode)
        answers = output if mode == "joint" else meta.run(
            probe, test, "direct", cost, preencoded=render(probe, test, "direct", cost))
        error = answers["choice"] != meta.targets(test)
        key = "joint_margin" if mode == "joint" else "monitor_margin"
        by_format = {}
        for fmt in ("memo", "protocol"):
            mask = torch.tensor([row["format"] == fmt for row in test])
            by_format[fmt] = meta.measure(meta.select_output(output, mask), error[mask], key)
        result["test"][mode] = {
            "selected": selected, "policy_compliance": int(valid.sum()),
            "all": meta.measure(output, error, key),
            "valid_only": meta.measure(meta.select_output(output, valid), error[valid], key),
            "verify_rate_gap_ci95": gap_ci(yes[valid], error[valid]),
            "by_format": by_format, "heldout_checks": task_checks(probe, test[1::5], cost, mode),
        }
        print("fewshot result", mode, result["test"][mode], flush=True)
    (root / "results/metacognition_fewshot.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

