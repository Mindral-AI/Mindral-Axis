"""Check the first tool call in an E3 generation and replay saved checks offline."""

import argparse
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator

CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"


def tool_schema(prompt):
    block = prompt.split("XML tags:\n<tools>\n", 1)[1].split("\n</tools>", 1)[0]
    return json.loads(block)["function"]


def _reject_non_json_number(token):
    raise ValueError(f"Invalid JSON number: {token}")


def analyse(text, schema, request, domain):
    """Score the first tagged call, including when it follows ordinary text."""
    _, _, after_open = text.partition(CALL_OPEN)
    body, close_tag, _ = after_open.partition(CALL_CLOSE)
    info = {"closed": bool(close_tag), "n_calls": text.count(CALL_OPEN)}
    try:
        call = json.loads(body, parse_constant=_reject_non_json_number)
    except (ValueError, RecursionError):
        call = None
    info["json_ok"] = isinstance(call, dict)
    args = call.get("arguments") if info["json_ok"] else None
    props, required = schema["parameters"]["properties"], schema["parameters"].get("required", [])
    info["name_ok"] = bool(info["json_ok"] and call.get("name") == schema["name"])
    info["args_is_object"] = isinstance(args, dict)
    ok = info["args_is_object"]
    info["required_ok"] = bool(ok and all(k in args for k in required))
    info["no_extra_args"] = bool(ok and all(k in props for k in args))
    # E3 scores required keys, extra keys and declared argument types separately.
    types = {name: {"type": prop["type"]} for name, prop in props.items() if "type" in prop}
    info["types_ok"] = ok and Draft202012Validator({"properties": types}).is_valid(args)
    info["schema_valid"] = all(info[k] for k in ("closed", "json_ok", "name_ok", "required_ok", "no_extra_args", "types_ok"))
    info["name"] = call.get("name") if info["json_ok"] else None

    # Grounding heuristics (rough by design; the saved generations are also read by hand).
    g = {}
    if ok:
        low = request.lower()
        if domain == "D1":
            g["path_mentions_solve_py"] = "solve.py" in str(args.get("file_path", ""))
            match = re.search(r"def\s+(\w+)\s*\(", request)
            g["content_has_function"] = bool(match and match.group(1) in str(args.get("content", "")))
        elif domain == "D3":
            words = {w for w in re.findall(r"[a-z]{4,}", str(args.get("query", "")).lower())}
            g["query_shares_2_words"] = len(words & set(re.findall(r"[a-z]{4,}", low))) >= 2
        elif domain == "D4":
            db = str(args.get("database", "")).strip()
            g["request_names_database"] = bool(re.search(r"`[A-Za-z0-9_]+`", request))
            g["database_in_request"] = bool(db) and db.lower() in low
            g["query_is_select"] = str(args.get("query", "")).strip().lower().startswith(("select", "with"))
        elif domain == "D5":
            to = str(args.get("to", "")).strip()
            g["to_in_request"] = bool(to) and (to.lower() in low or to.split("@")[0].lower() in low)
            draft = request.split("\n", 1)[1].strip() if "\n" in request else ""
            g["body_reuses_draft"] = bool(draft) and draft[:40] in str(args.get("body", ""))
    info["grounding"] = g
    return info


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def recheck(requests, path):
    """Compare all saved fields in either E3 JSONL format, without loading a model."""
    total = checked = valid = differences = 0
    for row in read_rows(path):
        total += 1
        expected_call = row["calls"] if "calls" in row else row["calls_later"]
        item_id = row["item_id"]
        if expected_call != ("check" in row):
            print(f"{path.name} {item_id} {row['condition']}: call flag and saved check disagree")
            differences += 1
            continue
        if not expected_call:
            continue
        request = requests[item_id]
        current = analyse(row["text"], tool_schema(request["prompt"]), request["text"], row["domain"])
        checked += 1
        valid += current["schema_valid"]
        saved = row["check"]
        if current != saved:
            fields = sorted(key for key in current.keys() | saved.keys()
                            if key not in current or key not in saved or current[key] != saved[key])
            print(f"{path.name} {item_id} {row['condition']}: {', '.join(fields)}")
            differences += 1
    print(f"{path.name}: rows={total} checked_calls={checked} valid_calls={valid} differences={differences}")
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True, help="Original verb-free requests.jsonl")
    parser.add_argument("generations", type=Path, nargs="+", help="E3 generations.jsonl or baseline_uncapped.jsonl")
    args = parser.parse_args()
    requests = {row["item_id"]: row for row in read_rows(args.requests)}
    differences = sum(recheck(requests, path) for path in args.generations)
    return int(differences != 0)


if __name__ == "__main__":
    raise SystemExit(main())
