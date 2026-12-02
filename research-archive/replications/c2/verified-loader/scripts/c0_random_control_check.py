"""C0, technical check of the random controls of E1-b. Not an experiment.

In C0 the 20 random directions and the label-shuffled vector gave different numbers on the Mac and on the
workstation. The two machines had admitted different train pairs (299 and 298), so e1_vector.py drew
different controls. This check reruns e1_vector.py on the workstation with the Mac's admitted pairs and the
workstation's states: same draws as the Mac, other machine.

    prepare   builds a new gate folder (workstation rows and states, the Mac's admitted flags) and checks,
              without the model, that this machine draws the same label signs as the Mac did
    compare   after the run: this machine against the Mac's summary.json, one random direction at a time
              where the values exist

Run from D:\\mindral:
    .\\.venv\\Scripts\\python.exe scripts\\c0_random_control_check.py prepare
    .\\.venv\\Scripts\\python.exe scripts\\e1_vector.py --config configs\\e1_qwen3_4b_macset.yaml
    .\\.venv\\Scripts\\python.exe scripts\\c0_random_control_check.py compare
"""

import argparse
import json
import shutil
import sys

import torch
from safetensors.torch import load_file

import tc_lib as lib

MAC = lib.ROOT / "results" / "_collab" / "anmol" / "c0-20261125" / "results"
MAC_STATES = lib.ROOT / "results" / "_handoff" / "e1_gate_qwen3_4b_states_layer26_mac_20261125.safetensors"
WS_GATE = lib.ROOT / "results" / "e1_gate_qwen3_4b"
NEW_GATE = lib.ROOT / "results" / "e1_gate_qwen3_4b_macset"
NEW_VECTOR = lib.ROOT / "results" / "e1_vector_qwen3_4b_macset"
TOLERANCE = 0.05
LAYER = 26


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare():
    if NEW_GATE.exists() or NEW_VECTOR.exists():
        sys.exit(f"{NEW_GATE} or {NEW_VECTOR} already exists: nothing is overwritten")
    ws_rows, mac_rows = read_jsonl(WS_GATE / "pairs.jsonl"), read_jsonl(MAC / "e1_gate_qwen3_4b" / "pairs.jsonl")
    if [r["sample_id"] for r in ws_rows] != [r["sample_id"] for r in mac_rows]:
        sys.exit("the two pairs.jsonl are not in the same order")
    mac_summary = json.loads((MAC / "e1_vector_qwen3_4b" / "summary.json").read_text(encoding="utf-8"))
    changed = [w["sample_id"] for w, m in zip(ws_rows, mac_rows) if w["admitted"] != m["admitted"]]
    rows = [dict(w, admitted=m["admitted"]) for w, m in zip(ws_rows, mac_rows)]
    train = [i for i, r in enumerate(rows) if r["split"] == "train" and r["admitted"]]
    held = [i for i, r in enumerate(rows) if r["split"] == "heldout" and r["admitted"]]
    print(f"admitted flags taken from the Mac: {len(changed)} pairs change ({changed}); train {len(train)}, held-out {len(held)}")
    if len(train) != mac_summary["n_train_admitted"] or len(held) != mac_summary["heldout"]["n_heldout"]:
        sys.exit("the admitted counts are not those of the Mac's summary.json")

    # Same draws as the Mac? The Mac did not save its controls, but it saved two numbers of the label-shuffled
    # vector (norm before rescaling, cosine with the vector) that depend on the drawn signs. With the Mac's own
    # layer states and this machine's generator they must come out the same.
    cfg = lib.load_config(lib.ROOT / "configs" / "e1_qwen3_4b.yaml")
    mac_states = load_file(str(MAC_STATES))
    diff = mac_states["clean"] - mac_states["corrupt"]
    gen = torch.Generator().manual_seed(cfg["seed"])
    torch.randperm(len(train), generator=gen)
    v = diff[train].mean(dim=0)
    torch.randn(cfg["vector"]["n_random"], v.shape[0], generator=gen)
    signs = (torch.randint(0, 2, (len(train),), generator=gen) * 2 - 1).float()
    shuffled = (signs[:, None] * diff[train]).mean(dim=0)
    here = {"norm_before_rescaling": shuffled.norm().item(), "cosine_with_vector": torch.nn.functional.cosine_similarity(shuffled, v, dim=0).item(), "vector_norm": v.norm().item()}
    there = {"norm_before_rescaling": mac_summary["heldout"]["shuffled"]["norm_before_rescaling"], "cosine_with_vector": mac_summary["heldout"]["shuffled"]["cosine_with_vector"],
             "vector_norm": mac_summary["heldout"]["vector_norm"]}
    same = all(abs(here[k] - there[k]) < 1e-4 for k in here)
    print(f"label-shuffled vector from the Mac's states with this machine's generator: {json.dumps(here)}")
    print(f"the Mac's own numbers:                                                     {json.dumps(there)}")
    print(f"same draws on the two machines: {same}")
    if not same:
        sys.exit("STOP: this machine does not draw the Mac's controls. The check cannot separate the draw from the machine. Nothing was written.")

    NEW_GATE.mkdir(parents=True)
    (NEW_GATE / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = json.loads((WS_GATE / "summary.json").read_text(encoding="utf-8"))
    summary["note"] = "copy of the workstation gate with the admitted flags of the Mac (C0 random control check); logits, margins and states are the workstation's"
    (NEW_GATE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copyfile(WS_GATE / "states.safetensors", NEW_GATE / "states.safetensors")
    print(f"written {NEW_GATE} (pairs.jsonl, summary.json, a copy of the workstation states)")


def compare():
    here = json.loads((NEW_VECTOR / "summary.json").read_text(encoding="utf-8"))["heldout"]
    mac = json.loads((MAC / "e1_vector_qwen3_4b" / "summary.json").read_text(encoding="utf-8"))["heldout"]
    ws = json.loads((lib.ROOT / "results" / "e1_vector_qwen3_4b" / "summary.json").read_text(encoding="utf-8"))["heldout"]
    rows = [(f"random {m}, {stat}", lambda h, m=m, stat=stat: h["random"][m][stat]) for m in ("sufficiency", "necessity") for stat in ("mean", "max")]
    rows += [(f"shuffled, {m}", lambda h, m=m: h["shuffled"][m]) for m in ("sufficiency", "necessity")]
    print(f"{'quantity':30} {'here (Mac draws)':>17} {'Mac':>9} {'difference':>11} {'workstation, own draws':>23}")
    worst = 0.0
    for name, get in rows:
        d = get(here) - get(mac)
        worst = max(worst, abs(d))
        print(f"{name:30} {get(here):+17.4f} {get(mac):+9.4f} {d:+11.4f} {get(ws):+23.4f}")
    print(f"largest |difference| {worst:.4f} | tolerance {TOLERANCE} -> {'WITHIN' if worst <= TOLERANCE else 'OUTSIDE'}")
    print("not thresholded: " + " | ".join(f"{k} here {get(here):+.4f}, Mac {get(mac):+.4f}" for k, get in (
        ("random suff min", lambda h: h["random"]["sufficiency"]["min"]), ("random necc min", lambda h: h["random"]["necessity"]["min"]),
        ("vector suff", lambda h: h["sufficiency"]["value"]), ("vector necc", lambda h: h["necessity"]["value"]),
        ("shuffled cosine", lambda h: h["shuffled"]["cosine_with_vector"]), ("shuffled norm", lambda h: h["shuffled"]["norm_before_rescaling"]))))
    for m in ("sufficiency", "necessity"):
        values = here["random"][m].get("values")
        if values:
            print(f"the 20 random directions, {m}: " + " ".join(f"{x:+.3f}" for x in values))
    result = {"tolerance": TOLERANCE, "largest_abs_difference": worst, "within": worst <= TOLERANCE,
              "rows": {name: {"here": get(here), "mac": get(mac), "workstation_own_draws": get(ws)} for name, get in rows}}
    (NEW_VECTOR / "compare_with_mac.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {NEW_VECTOR / 'compare_with_mac.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "compare"])
    lib.setup_console()
    {"prepare": prepare, "compare": compare}[parser.parse_args().step]()
