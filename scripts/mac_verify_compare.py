"""C0: compare the Mac's outputs with the workstation reference. No model is loaded.

Thresholds are the ones fixed in the C0 pre-registration (research-log.md, commit 5e01efb).
Percentiles use numpy's default (linear interpolation).

    .venv/bin/python scripts/mac_verify_compare.py v3        # two repeat runs on the Mac
    .venv/bin/python scripts/mac_verify_compare.py v4        # E1-b gate, Mac vs workstation
    .venv/bin/python scripts/mac_verify_compare.py checksums # _workstation_ref unchanged?

Writes results/_mac_checks/compare_<check>.json. Reads results/_workstation_ref/ only.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "results" / "_mac_checks"
REF = ROOT / "results" / "_workstation_ref"
LAYER = 26  # Qwen3-4B primary layer (block input, 0-based)


def pct(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verdict(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return {"pass": bool(ok), "detail": detail}


def cosine_and_rel_l2(a, b):
    """Row-wise cosine and ||a - b|| / ||b|| (b = workstation), float64."""
    a, b = a.double(), b.double()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    rel = (a - b).norm(dim=-1) / b.norm(dim=-1)
    return cos.numpy(), rel.numpy()


def check_v3():
    runs = [json.loads((CHECKS / f"v3_run{k}.json").read_text(encoding="utf-8")) for k in (1, 2)]
    a, b = runs[0]["rows"], runs[1]["rows"]
    assert [(r["sample_id"], r["side"]) for r in a] == [(r["sample_id"], r["side"]) for r in b]
    diffs = [abs(x["tool_logit"] - y["tool_logit"]) for x, y in zip(a, b)]
    states = [load_file(str(CHECKS / f"v3_run{k}.safetensors"))["states"] for k in (1, 2)]
    identical_logits = all(x["tool_logit"] == y["tool_logit"] and x["margin"] == y["margin"] for x, y in zip(a, b))
    identical_states = bool(torch.equal(states[0], states[1]))
    cos, _ = cosine_and_rel_l2(states[0], states[1])
    print(f"V3 repeatability ({len(diffs)} prompts)")
    out = {
        "n_prompts": len(diffs),
        "max_abs_tool_logit_diff": max(diffs),
        "bit_identical_logits": identical_logits,
        "bit_identical_layer26_states": identical_states,
        "min_cos_layer26_states": float(cos.min()),
        "V3": verdict("max |delta tool logit| <= 0.25", max(diffs) <= 0.25,
                      f"{max(diffs):.4f}; bit-identical logits {identical_logits}, states {identical_states}"),
    }
    return out


def check_v4():
    mac = read_jsonl(ROOT / "results" / "e1_gate_qwen3_4b" / "pairs.jsonl")
    ws = read_jsonl(REF / "e1_gate_qwen3_4b" / "pairs.jsonl")
    summary = json.loads((ROOT / "results" / "e1_gate_qwen3_4b" / "summary.json").read_text(encoding="utf-8"))
    if "mps" not in summary["meta"]["device"]:
        sys.exit(f"results/e1_gate_qwen3_4b/summary.json was not produced on MPS (device {summary['meta']['device']!r}): rerun the gate on the Mac first.")
    assert [r["sample_id"] for r in mac] == [r["sample_id"] for r in ws], "pair order differs"
    out = {"mac_meta": summary["meta"]}
    print("V4 E1-b gate on Qwen3-4B, Mac vs workstation")

    # (a) gate passed; inversions only on prompts with workstation |margin| < 1.
    overall = summary["splits"]["all"]
    inversions = []
    for m, w in zip(mac, ws):
        if not m["clean"]["top1"]:
            inversions.append((m["sample_id"], "clean", w["clean"]["margin"]))
        if m["corrupt"]["top1"]:
            inversions.append((m["sample_id"], "corrupt", w["corrupt"]["margin"]))
    inv_ok = all(abs(margin) < 1 for _, _, margin in inversions)
    ok_a = summary["gate_passed"] and overall["clean_top1"] >= 0.996 and overall["corrupt_top1"] <= 0.004 and inv_ok
    out["inversions"] = inversions
    out["V4a"] = verdict("gate passed, clean top-1 >= 0.996, corrupt top-1 <= 0.004, inversions only at ws |m| < 1", ok_a,
                         f"gate {summary['gate_passed']}, clean {overall['clean_top1']:.3f}, corrupt {overall['corrupt_top1']:.3f}, "
                         f"{len(inversions)} inversions, all at |m|<1: {inv_ok}")

    # (b) vs the authors' manifest (computed by e1_gate.py).
    mc = summary["manifest_check"]
    ok_b = mc["median_abs_logit_diff"] <= 0.25 and mc["p95_abs_logit_diff"] <= 1.0 and mc["top1_agreement"] >= 0.998
    out["V4b"] = verdict("vs manifest: median <= 0.25, p95 <= 1.0, top-1 agreement >= 0.998", ok_b,
                         f"median {mc['median_abs_logit_diff']:.4f}, p95 {mc['p95_abs_logit_diff']:.4f}, "
                         f"max {mc['max_abs_logit_diff']:.4f}, agreement {mc['top1_agreement']:.4f}")

    # (c) prompt by prompt, Mac vs workstation.
    diffs, top1_flips_confident, top1_flips_boundary = [], [], []
    for m, w in zip(mac, ws):
        for side in ("clean", "corrupt"):
            diffs.append(abs(m[side]["tool_logit"] - w[side]["tool_logit"]))
            if m[side]["top1"] != w[side]["top1"]:
                (top1_flips_confident if abs(w[side]["margin"]) >= 1 else top1_flips_boundary).append((m["sample_id"], side))
    med, p95, mx = pct(diffs, 50), pct(diffs, 95), max(diffs)
    ok_c = med <= 0.25 and p95 <= 1.0 and mx <= 2.0 and not top1_flips_confident
    out["V4c"] = verdict("|delta tool logit| median <= 0.25, p95 <= 1.0, max <= 2.0; no top-1 change at ws |m| >= 1", ok_c,
                         f"median {med:.4f}, p95 {p95:.4f}, max {mx:.4f}; top-1 changes at |m|>=1: {len(top1_flips_confident)}, "
                         f"at |m|<1 (descriptive): {len(top1_flips_boundary)}")
    out["V4c_top1_changes"] = {"confident": top1_flips_confident, "boundary": top1_flips_boundary}

    # (d) admitted pairs.
    mac_adm = {r["sample_id"] for r in mac if r["admitted"]}
    ws_adm = {r["sample_id"] for r in ws if r["admitted"]}
    sym = sorted(mac_adm ^ ws_adm)
    out["V4d"] = verdict("symmetric difference of admitted sets <= 5", len(sym) <= 5,
                         f"Mac {len(mac_adm)}, workstation {len(ws_adm)}, symmetric difference {len(sym)} {sym}")

    # (e) states at layer 26, last token, 1000 prompts; other layers descriptive.
    mac_states = load_file(str(ROOT / "results" / "e1_gate_qwen3_4b" / "states.safetensors"))
    ws_states = load_file(str(REF / "e1_gate_qwen3_4b" / "states.safetensors"))
    per_layer = []
    for layer in range(ws_states["clean"].shape[1]):
        a = torch.cat([mac_states[s][:, layer] for s in ("clean", "corrupt")])
        b = torch.cat([ws_states[s][:, layer] for s in ("clean", "corrupt")])
        cos, rel = cosine_and_rel_l2(a, b)
        per_layer.append({"layer": layer, "cos_median": pct(cos, 50), "cos_p5": pct(cos, 5), "cos_min": float(cos.min()),
                          "rel_l2_median": pct(rel, 50), "rel_l2_max": float(rel.max())})
    L = per_layer[LAYER]
    ok_e = L["cos_median"] >= 0.999 and L["cos_p5"] >= 0.998 and L["cos_min"] >= 0.99 and L["rel_l2_median"] <= 0.05
    out["V4e"] = verdict(f"layer {LAYER}: cos median >= 0.999, p5 >= 0.998, min >= 0.99; rel L2 median <= 0.05", ok_e,
                         f"cos median {L['cos_median']:.5f}, p5 {L['cos_p5']:.5f}, min {L['cos_min']:.5f}; rel L2 median {L['rel_l2_median']:.4f}")
    out["states_per_layer"] = per_layer
    print("  per layer (descriptive): layer  cos median  cos min  relL2 median")
    for row in per_layer:
        print(f"    {row['layer']:2d}  {row['cos_median']:.5f}  {row['cos_min']:.5f}  {row['rel_l2_median']:.4f}")
    out["V4_all_pass"] = all(out[k]["pass"] for k in ("V4a", "V4b", "V4c", "V4d", "V4e"))
    print(f"V4 overall: {'PASS' if out['V4_all_pass'] else 'FAIL'}")
    return out


def check_checksums():
    listing = CHECKS / "ref_sha256_20261125.txt"
    bad, n = [], 0
    for line in listing.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = Path(name.strip().lstrip("*"))
        path = path if path.is_absolute() else REF / path  # listing made inside _workstation_ref
        n += 1
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(str(path))
    writable = [str(p) for p in [REF, *REF.rglob("*")] if p.stat().st_mode & 0o222]
    print(f"checksums: {n - len(bad)}/{n} unchanged; writable entries under _workstation_ref: {len(writable)}")
    return {"n_files": n, "changed_or_missing": bad, "writable": writable, "pass": not bad and not writable}


def main():
    check = sys.argv[1] if len(sys.argv) > 1 else ""
    funcs = {"v3": check_v3, "v4": check_v4, "checksums": check_checksums}
    if check not in funcs:
        sys.exit(f"usage: mac_verify_compare.py {{{'|'.join(funcs)}}}")
    out = funcs[check]()
    path = CHECKS / f"compare_{check}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
