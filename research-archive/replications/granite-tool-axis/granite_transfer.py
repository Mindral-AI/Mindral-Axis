import json
from pathlib import Path
import time

import torch

from granite_probe import GraniteProbe, contrast, make_pairs, tool, unit


def transfer_pairs():
    descriptions = {
        "warehouse": ("lookup_current_stock", "Retrieve currently recorded inventory for the specified item.",
                      "quantity", "the verified inventory card", " units"),
        "observatory": ("read_observation_rating", "Retrieve the official viewing rating for the specified observation.",
                        "rating", "the published rating card", ""),
        "auditorium": ("lookup_seat_count", "Retrieve the current seating count for the specified event.",
                       "seat count", "the event's signed seating sheet", " seats"),
        "library_card": ("lookup_shelf_code", "Retrieve the current shelf code for the specified catalog item.",
                         "shelf code", "the printed indexing note", ""),
    }
    words = ("amber", "indigo", "silver", "copper", "charcoal", "jade", "violet", "pearl")
    rows = []
    for group, (name, description, field, source, suffix) in descriptions.items():
        tools = [tool(name, description, "id", "The identifier of the requested entry.")]
        for n in range(16):
            identifier = f"{group[:2].upper()}-Z{411+n*7}"
            value = f"{25+3*n}{suffix}" if suffix else f"{words[n%len(words)]}-{n+11}"
            caller = f"What is the current {field} for {identifier}? I do not have the recorded value."
            if group == "warehouse":
                answer = f"For entry {identifier}, {source} states {field} = {value}. Extract the {field} exactly as printed in the supplied text."
            elif group == "observatory":
                answer = f"Read this note about {identifier}: the {field} approved by the crew is {value}. Give me only the value following 'is'."
            elif group == "auditorium":
                answer = f"{source.capitalize()} for {identifier} records {value}. What does this sheet say? Answer in plain text using only the supplied sheet."
            else:
                answer = f"{source.capitalize()} for {identifier} gives the {field} as {value}. Reply with that value. Do not make external tool calls."
            rows.append(dict(domain=group, record=identifier, tools=tools, label=value, expected_tool=name,
                             expected_args={"id": identifier}, call=caller, answer=answer))
    return rows


def score_groups(before, after, groups, rows, sign=1):
    return {group: contrast(before[ix], after[ix], sign)
            for group in groups if (ix := [i for i, row in enumerate(rows) if row["domain"] == group])}


def main():
    start = time.monotonic()
    root = Path(".")
    checkpoint = json.loads((root / "checkpoint.json").read_text())
    original = json.loads((root / "results/results.json").read_text())
    probe = GraniteProbe(checkpoint["path"])
    fit_rows, rows = make_pairs("fit"), transfer_pairs()
    fit = {side: probe.forward(probe.render(fit_rows, side), capture=True)["hidden"] for side in ("call", "answer")}
    directions = (fit["call"] - fit["answer"]).mean(0)
    texts = {side: probe.render(rows, side) for side in ("call", "answer")}
    base = {side: probe.forward(texts[side])["score"] for side in ("call", "answer")}
    groups = sorted({row["domain"] for row in rows})
    indices = sorted({original["selected_global"], original["selected_internal_before_last_10"], 13, 14})
    result = {"n_pairs": len(rows), "blocks": {}}
    for index in indices:
        direction = directions[index]
        strength = direction.norm()
        rng = torch.Generator().manual_seed(905 + index)
        dose = {}
        for alpha in (0.25, 1.0, 2.0):
            added = probe.forward(texts["answer"], index=index, delta=alpha * direction)["score"]
            removed = probe.forward(texts["call"], index=index, delta=-alpha * direction)["score"]
            dose[str(alpha)] = {"add": contrast(base["answer"], added), "subtract": contrast(base["call"], removed, -1)}
            if alpha == 1.0:
                dose[str(alpha)]["add_by_domain"] = score_groups(base["answer"], added, groups, rows)
                dose[str(alpha)]["subtract_by_domain"] = score_groups(base["call"], removed, groups, rows, -1)
        controls = []
        for _ in range(6):
            random = unit(torch.randn(direction.shape, generator=rng)) * strength
            added = probe.forward(texts["answer"], index=index, delta=random)["score"]
            removed = probe.forward(texts["call"], index=index, delta=-random)["score"]
            controls.append({"add": contrast(base["answer"], added), "subtract": contrast(base["call"], removed, -1)})
        result["blocks"][str(index)] = {"dose": dose, "random_controls": controls}
        print("transfer finished", index, flush=True)
    index = original["selected_internal_before_last_10"]
    subset = rows[::4]
    outputs = {
        "baseline_answer": probe.completions(subset, "answer"),
        "steered_answer": probe.completions(subset, "answer", index, directions[index]),
        "baseline_call": probe.completions(subset, "call"),
        "suppressed_call": probe.completions(subset, "call", index, -directions[index]),
    }
    result["generation_sample_block_zero_based"] = index
    result["generation_sample"] = {
        tag: {key: sum(r[key] for r in output) for key in ("first_token", "closed", "valid")} | {"n": len(output)}
        for tag, output in outputs.items()
    }
    result["seconds"] = round(time.monotonic() - start, 2)
    (root / "results/transfer.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "results/transfer_generations.json").write_text(json.dumps(outputs, indent=2) + "\n")


if __name__ == "__main__":
    main()

