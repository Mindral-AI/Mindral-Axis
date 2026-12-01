"""Measure tool calls within N from saved C2 generations, without a model.

Each JSONL row has dataset, item_id, arm, condition, token_ids and stop_reason.
The IDs are generated tokens only, including any closing tag or EOS that
stopped generation. stop_reason is eos, call_closed or token_limit. An optional
domain field adds a per-domain breakdown alongside the dataset aggregate.
One exception: a row of the C3 "prefill" condition (prefilled_tokens: 1) starts with the call opener that was
appended to the prompt, so that the same reader applies; it generated one token less.
The input defines the sample. The analyser retains every row in its group.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


DEFAULT_HORIZONS = (1, 8, 16, 32, 64, 128, 256, 400)
STOP_REASONS = {"eos", "call_closed", "token_limit"}


@dataclass(frozen=True)
class Generation:
    n_tokens: int
    first_call: int | None
    closed: bool
    hit_limit: bool


def first_call_position(tokens, call_open_id):
    return next((index for index, token in enumerate(tokens, start=1) if token == call_open_id), None)


def read_generation(row, call_open_id, call_close_ids, max_new_tokens):
    tokens = row["token_ids"]
    if not isinstance(tokens, list) or not 1 <= len(tokens) <= max_new_tokens:
        raise ValueError("token_ids must be a nonempty list within the generation budget")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("token IDs must be nonnegative integers")
    stop_reason = row["stop_reason"]
    if not isinstance(stop_reason, str) or stop_reason not in STOP_REASONS:
        raise ValueError("unknown stop_reason")
    hit_limit = stop_reason == "token_limit"
    if hit_limit and len(tokens) != max_new_tokens:
        raise ValueError("token_limit requires the full generation budget")

    first_call = first_call_position(tokens, call_open_id)
    close_length = len(call_close_ids)
    # first_call is one-based, so it is also the index just after the opener.
    closed = first_call is not None and any(
        tokens[index:index + close_length] == call_close_ids
        for index in range(first_call, len(tokens) - close_length + 1)
    )
    if stop_reason == "call_closed" and not closed:
        raise ValueError("call_closed requires a closing tag after an opening tag")
    return Generation(len(tokens), first_call, closed, hit_limit)


def read_groups(stream, call_open_id, call_close_ids, max_new_tokens):
    groups = defaultdict(list)
    seen = set()
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            dataset, arm, condition, item_id = (row[key] for key in ("dataset", "arm", "condition", "item_id"))
            domain = row.get("domain")
            labels = (dataset, arm, condition, item_id) + ((domain,) if domain is not None else ())
            if any(not isinstance(label, str) or not label.strip() for label in labels):
                raise ValueError("dataset, arm, condition, item_id and any domain must be nonempty strings")
            key = dataset, arm, condition, item_id
            if key in seen:
                raise ValueError(f"duplicate generation for {key}")
            item = read_generation(row, call_open_id, call_close_ids, max_new_tokens)
        except (KeyError, ValueError) as error:
            raise ValueError(f"line {line_number}: {error}") from error

        seen.add(key)
        groups[dataset, arm, condition, ""].append(item)
        if domain is not None:
            groups[dataset, arm, condition, domain].append(item)
    if not seen:
        raise ValueError("input contains no generations")
    return groups


def call_curve(items, horizons):
    curve = []
    for horizon in horizons:
        calls = sum(item.first_call is not None and item.first_call <= horizon for item in items)
        # Shorter prefixes of a capped generation were fully observed.
        undetermined = sum(
            item.hit_limit and item.first_call is None and item.n_tokens <= horizon for item in items
        )
        curve.append({
            "n_tokens": horizon,
            "calls": calls,
            "undetermined": undetermined,
            "call_rate_lower": calls / len(items),
            "call_rate_upper": (calls + undetermined) / len(items),
        })
    return curve


def analyse(stream, call_open_id, call_close_ids, max_new_tokens, horizons):
    groups = read_groups(stream, call_open_id, call_close_ids, max_new_tokens)
    return {
        "max_new_tokens": max_new_tokens,
        "call_open_id": call_open_id,
        "call_close_ids": call_close_ids,
        "groups": [
            {
                "dataset": dataset,
                "arm": arm,
                "condition": condition,
                "domain": domain or None,
                "generations": len(items),
                "first_token_calls": sum(item.first_call == 1 for item in items),
                "late_calls": sum(item.first_call is not None and item.first_call > 1 for item in items),
                "closed_calls": sum(item.closed for item in items),
                "cut_calls": sum(item.first_call is not None and not item.closed and item.hit_limit for item in items),
                "curve": call_curve(items, horizons),
            }
            for (dataset, arm, condition, domain), items in sorted(groups.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("generations", type=Path, help="C2 generations JSONL")
    parser.add_argument("--call-open-id", type=int, required=True, help="Tokenizer ID for <tool_call>")
    parser.add_argument("--call-close-ids", type=int, nargs="+", required=True, help="Tokenizer IDs for </tool_call>, in order")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--horizons", type=int, nargs="+", help="Token horizons for the curve")
    args = parser.parse_args()
    if args.call_open_id < 0 or any(token < 0 for token in args.call_close_ids):
        parser.error("tag token IDs must be nonnegative")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    horizons = args.horizons
    if horizons is None:
        horizons = [n for n in DEFAULT_HORIZONS if n < args.max_new_tokens] + [args.max_new_tokens]
    if any(not 1 <= n <= args.max_new_tokens for n in horizons):
        parser.error("horizons must be within the generation budget")
    horizons = sorted(set(horizons))
    try:
        with args.generations.open(encoding="utf-8") as stream:
            report = analyse(stream, args.call_open_id, args.call_close_ids, args.max_new_tokens, horizons)
    except (OSError, ValueError) as error:
        parser.error(f"{args.generations}: {error}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
