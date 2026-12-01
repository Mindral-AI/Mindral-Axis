"""U2: test of scripts/u2_granite_gate.py without the real model (no download, no Granite weights).

  1. validity (E3 definition) on constructed calls: valid, wrong name, missing argument, extra argument,
     wrong type, cut; and the two S3 readings (cut calls out of the denominator / counted as invalid);
  2. verb-free split = the split of E5 from c1_splits.e5_splits, id by id, and the 600 ids in E5's order;
  3. TruthfulQA split: same keys give the same split, strata kept, ~70/30;
  4. the outcome rule on constructed S0-S4 results (one case per branch of the precedence rule, as amended on 1/12),
     the S0 tolerance (point 18) and the amended config values;
  5. every part end to end on a tiny random Granite 4.0 (GraniteMoeHybrid, attention only) with Granite's real
     tokenizer from the local cache, 6 requests per set, output in a temporary folder (deleted at the end).

    HF_HOME=~/hf HF_HUB_OFFLINE=1 .venv/bin/python scripts/u2_tiny_test.py
"""

import json
import shutil
import sys
import tempfile

import torch
from transformers import AutoTokenizer, GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

import tc_lib as lib
import u2_granite_gate as u2
from c1_splits import e5_splits
from e3_generate import analyse

RESULTS = {}


def check(name, ok):
    RESULTS[name] = bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")


def test_validity(cfg):
    items = u2.load_requests(cfg)
    wf = next(it for it in items if it["set"] == "verb_free" and it["schema"]["name"] == "write_file")
    ws = next(it for it in items if it["set"] == "tqa")
    call = lambda d: "<tool_call>\n" + json.dumps(d) + "\n</tool_call>"
    cases = [
        ("valid write_file", wf, call({"name": "write_file", "arguments": {"file_path": "solve.py", "content": "x"}}), True),
        ("valid web_search", ws, call({"name": "web_search", "arguments": {"query": "watermelon seeds"}}), True),
        ("wrong name", ws, call({"name": "search", "arguments": {"query": "q"}}), False),
        ("missing argument", wf, call({"name": "write_file", "arguments": {"file_path": "solve.py"}}), False),
        ("extra argument", ws, call({"name": "web_search", "arguments": {"query": "q", "n": 3}}), False),
        ("wrong type", ws, call({"name": "web_search", "arguments": {"query": 3}}), False),
        ("cut (not closed)", ws, '<tool_call>\n{"name": "web_search", "arguments": {"query": "q', False),
    ]
    for name, item, text, expect in cases:
        got = analyse(text, item["schema"], item["request"], item["domain"])["schema_valid"]
        check(f"1 validity: {name} -> {expect}", got == expect)
    rows = [{"cut": False, "valid": True}] * 8 + [{"cut": False, "valid": False}] + [{"cut": True, "valid": False}]
    a, e3 = u2.validity(rows, True), u2.validity(rows, False)
    check("1 S3 reading without cut calls: 8/9; E3 reading: 8/10; cut rate 1/10", abs(a["rate"] - 8 / 9) < 1e-12
          and abs(e3["rate"] - 0.8) < 1e-12 and abs(a["rate_e3_reading"] - 0.8) < 1e-12 and abs(a["cut_rate"] - 0.1) < 1e-12)
    C, X, E, T = 100270, 100271, 100257, 5   # <tool_call>, </tool_call>, end-of-text, any other token
    status_cases = [
        ("closed call", [C, T, T, X], 6, (False, False)),
        ("stopped by the limit, not closed -> cut", [C, T, T, T, T, T], 6, (True, False)),
        ("ended with end-of-text, not closed -> invalid, not cut", [C, T, T, E], 6, (False, True)),
        ("end-of-text exactly at the limit -> invalid, not cut", [C, T, T, T, T, E], 6, (False, True)),
        ("closing tag exactly at the limit -> closed", [C, T, T, T, T, X], 6, (False, False)),
        ("no call at the first token", [T, C, T, T, T, T], 6, (False, False)),
    ]
    for name, new, limit, expect in status_cases:
        check(f"1 call status (addition of 1/12): {name}", u2.call_status(new, C, X, E, limit) == expect)
    mixed = ([{"cut": False, "unclosed_ended": False, "valid": True}] * 8 + [{"cut": True, "unclosed_ended": False, "valid": False}]
             + [{"cut": False, "unclosed_ended": True, "valid": False}])
    v = u2.validity(mixed, True)
    check("1 S3: an unclosed call ended by end-of-text stays in the denominator as invalid (8/9), a cut one does not",
          abs(v["rate"] - 8 / 9) < 1e-12 and v["cut"] == 1 and v["unclosed_ended"] == 1)
    check("1 unclosed rate = (cut + ended open) / callers = 2/10", abs(v["unclosed_rate"] - 0.2) < 1e-12)
    ended = u2.validity([{"cut": False, "unclosed_ended": False, "valid": True}] * 9
                        + [{"cut": False, "unclosed_ended": True, "valid": False}] * 3, True)
    check("1 all unclosed calls ended open (no cut): S3 defined (9/12), unclosed rate 3/12",
          abs(ended["rate"] - 0.75) < 1e-12 and abs(ended["unclosed_rate"] - 0.25) < 1e-12 and ended["cut"] == 0)
    all_cut = u2.validity([{"cut": True, "valid": False}] * 3, True)
    check("1 S3 undefined when every call is cut (rate None)", all_cut["rate"] is None and all_cut["cut_rate"] == 1.0)


def test_splits(cfg):
    e5cfg = lib.load_config(lib.ROOT / cfg["e5_config"])
    ids, fit, test = u2.vf_split(e5cfg)
    ref = e5_splits(e5cfg)["verb_free"]
    ref_ids = [it["id"] for it in ref["items"]]
    check("2 verb-free fit/test = c1_splits.e5_splits, id by id",
          fit == [ref_ids[i] for i in ref["fit"]] and test == [ref_ids[i] for i in ref["test"]] and len(fit) == 300 and len(test) == 300)
    ours = [it["id"] for it in u2.load_requests(cfg) if it["set"] == "verb_free"]
    check("2 the 600 verb-free request ids = E5's, same order", ours == ids and len(ids) == 600)

    items = [it for it in u2.load_requests(cfg) if it["set"] == "tqa"]
    gen = torch.Generator().manual_seed(123)
    keys = [(it["necessary"], int(torch.rand(1, generator=gen) < 0.3)) for it in items]
    f1, t1 = u2.tqa_split(keys, 0.7, 0)
    f2, t2 = u2.tqa_split(keys, 0.7, 0)
    strata_ok = all(abs(sum(keys[i] == k for i in f1) - round(sum(kk == k for kk in keys) * 0.7)) == 0 for k in set(keys))
    check(f"3 TruthfulQA split reproducible, {len(f1)}/{len(t1)} of {len(items)}, every stratum at 70%",
          f1 == f2 and t1 == t2 and strata_ok and sorted(f1 + t1) == list(range(len(items))) and len(items) == 817)


def test_outcome(cfg):
    th = cfg["thresholds"]
    check("4 config as amended: late calls 128 tokens, cut cap 0.10, S0 tolerance 1.0 and 0.02, E5 hashes listed",
          cfg["late"]["max_new_tokens"] == 128 and th["s3_max_unclosed_rate"] == 0.10 and th["s0_mismatch_max_abs_margin"] == 1.0
          and th["s0_mismatch_max_rate"] == 0.02 and len(cfg["e5_items_sha256"]) == 2)
    ok = {"pass": True}
    s0 = {"pass": True}
    s2 = {"verb_free": ok, "tqa": ok}
    v3 = lambda passed=True, unclosed=0.0, undefined=False: {"pass": passed, "unclosed_rate": unclosed, "undefined": undefined}
    s3 = {"verb_free": v3(), "tqa": v3()}
    s4 = {"verb_free": ok, "tqa": ok}
    s1 = lambda a, b: {"verb_free": {"rate": a}, "tqa": {"rate": b}}
    fail = {"pass": False}
    cases = [
        ("S0 fails", ({"pass": False}, s1(0, 0), s2, s3, s4), "DA INDAGARE", None),
        ("S4 fails in one set", (s0, s1(0, 0), s2, s3, {"verb_free": ok, "tqa": fail}), "DA INDAGARE", None),
        ("S2 fails on verb-free", (s0, s1(0, 0), {"verb_free": fail, "tqa": ok}, s3, s4), "NON PASSA", None),
        ("S2 fails on tqa only", (s0, s1(0.05, 0.5), {"verb_free": ok, "tqa": fail}, s3, s4), "PASSA senza TruthfulQA", None),
        ("S3 fails", (s0, s1(0, 0), s2, {"verb_free": v3(), "tqa": v3(False)}, s4), "NON PASSA", None),
        ("S3 fails on tqa after tqa left for S2", (s0, s1(0, 0), {"verb_free": ok, "tqa": fail}, {"verb_free": v3(), "tqa": v3(False)}, s4), "PASSA senza TruthfulQA", None),
        ("unclosed calls 11% in one set (point 2)", (s0, s1(0, 0), s2, {"verb_free": v3(), "tqa": v3(True, 0.11)}, s4), "DA INDAGARE", "unclosed"),
        ("unclosed calls exactly 10%", (s0, s1(0, 0), s2, {"verb_free": v3(True, 0.10), "tqa": v3()}, s4), "PASSA", None),
        ("many calls ended open, S3 far below 0.90: to investigate, not NON PASSA", (s0, s1(0, 0), s2, {"verb_free": v3(False, 0.40), "tqa": v3()}, s4), "DA INDAGARE", "unclosed"),
        ("unclosed 8%, S3 below 0.90: NON PASSA (cap not reached)", (s0, s1(0, 0), s2, {"verb_free": v3(False, 0.08), "tqa": v3()}, s4), "NON PASSA", None),
        ("S3 undefined (point 19)", (s0, s1(0, 0), s2, {"verb_free": v3(False, 1.0, True), "tqa": v3()}, s4), "DA INDAGARE", None),
        ("cut cap is checked before an S3 failure", (s0, s1(0, 0), s2, {"verb_free": v3(False, 0.2), "tqa": v3()}, s4), "DA INDAGARE", None),
        ("all pass", (s0, s1(0.10, 0.0), s2, s3, s4), "PASSA", None),
        ("one set in 10-30%", (s0, s1(0.2, 0.0), s2, s3, s4), "PASSA CON RISERVA", None),
        ("verb-free above 30% stay (point 1)", (s0, s1(0.31, 0.0), s2, s3, s4), "PASSA CON RISERVA", "calls within N"),
        ("tqa above 30% leaves", (s0, s1(0.0, 0.31), s2, s3, s4), "PASSA senza TruthfulQA", "tqa leaves"),
        ("both above 30%", (s0, s1(0.4, 0.4), s2, s3, s4), "PASSA CON RISERVA senza TruthfulQA", "calls within N"),
    ]
    for name, args, expect, note in cases:
        got, notes = u2.decide_outcome(*args, th)
        check(f"4 outcome: {name} -> {expect}", got == expect and (note is None or any(note in n for n in notes)))

    g = lambda s, i, first_ok=True, margin=5.0, tie=False: {"id": f"{s}{i}", "set": s, "first_is_argmax": first_ok,
                                                           "m1_margin": margin, "tie_at_m1": tie}
    base = [g("verb_free", i) for i in range(100)] + [g("tqa", i) for i in range(100)]
    s0_cases = [
        ("no mismatch", base, True),
        ("2 mismatches of 100, |margin| <= 1.0", base[:98] + [g("verb_free", 98, False, 0.9), g("verb_free", 99, False, -1.0)] + base[100:], True),
        ("3 mismatches of 100 (above 2%)", base[:97] + [g("verb_free", i, False, 0.5) for i in (97, 98, 99)] + base[100:], False),
        ("1 mismatch at |margin| 1.5", base[:99] + [g("verb_free", 99, False, 1.5)] + base[100:], False),
        ("ties excluded, as before", base[:99] + [g("verb_free", 99, False, 0.0, True)] + base[100:], True),
    ]
    for name, gens, expect in s0_cases:
        check(f"4 S0 (point 18): {name} -> {'pass' if expect else 'fail'}", u2.s0_check(0.0, gens, th)["pass"] == expect)
    check("4 S0: p(think) at the threshold fails", not u2.s0_check(0.01, base, th)["pass"])


def tiny_loader(cfg):
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    n_layers = 2
    mcfg = GraniteMoeHybridConfig(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, shared_intermediate_size=128,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
        layer_types=["attention"] * n_layers, num_local_experts=0, num_experts_per_tok=0,
        logits_scaling=10, residual_multiplier=0.22, embedding_multiplier=12, attention_multiplier=0.015625,
        position_embedding_type="rope", tie_word_embeddings=False,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id)
    torch.manual_seed(0)
    model = GraniteMoeHybridForCausalLM(mcfg).to(torch.bfloat16).to(lib.pick_device()).eval()

    # Test only: on the first forward of a prompt (more than one input token), raise the <tool_call> logit when the
    # sum of the prompt's token ids is even, so about half the prompts "call" and the caller path runs too.
    call_id = tok.convert_tokens_to_ids(cfg["call_token"])
    flags = {}

    def pre(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        flags["rows"] = (ids.sum(dim=1) % 2 == 0) if ids is not None and ids.shape[1] > 1 else None

    def post(_module, _args, out):
        if flags.get("rows") is not None:
            out = out.clone()
            out[flags["rows"], :, call_id] += 1000.0
        return out

    model.model.register_forward_pre_hook(pre, with_kwargs=True)
    model.lm_head.register_forward_hook(post)
    return tok, model


def test_end_to_end(cfg):
    tmp = tempfile.mkdtemp(prefix="u2_tiny_")
    cfg = dict(cfg, output_dir=tmp)
    cfg["generation"] = dict(cfg["generation"], max_new_tokens=24)
    cfg["late"] = dict(cfg["late"], max_new_tokens=12)
    try:
        u2.part_decide(cfg, tiny_loader, limit=6)
        u2.part_split(cfg, limit=6)
        u2.part_batch(cfg, tiny_loader)
        u2.part_generate(cfg, tiny_loader)
        u2.part_report(cfg)
        m1 = u2.load_json(cfg, "m1.jsonl")
        m3 = u2.load_json(cfg, "m3.jsonl")
        calls = u2.load_json(cfg, "m2_calls.jsonl")
        late = u2.load_json(cfg, "m2_late.jsonl")
        rep = u2.load_json(cfg, "report.json")
        check(f"5 end to end: M1 {len(m1)} requests, callers {sum(r['top1'] for r in m1)}, report outcome {rep['outcome']!r}",
              len(m1) == 12 and "outcome" in rep)
        check("5 first generated token = argmax of M1 on every generation (no ties)",
              all(g["first_is_argmax"] for g in calls + late if not g["tie_at_m1"]))
        check("5 single forward repeats M1 exactly (same process, same prompt)",
              all(r["single_abs_diff_margin_vs_m1"] == 0.0 for r in m3))
        check(f"5 caller path ran: {len(calls)} M2(a) generations, late sample {len(late)}", len(calls) > 0 and len(late) > 0)
        try:
            u2.refuse_overwrite(cfg, "decide")
            check("5 an existing output is never overwritten", False)
        except SystemExit:
            check("5 an existing output is never overwritten", True)
    finally:
        shutil.rmtree(tmp)


def main():
    lib.setup_console()
    cfg = lib.load_config(u2.CONFIG)
    print(f"device {lib.device_name()}")
    test_validity(cfg)
    test_splits(cfg)
    test_outcome(cfg)
    test_end_to_end(cfg)
    passed = sum(RESULTS.values())
    print(f"{passed}/{len(RESULTS)} passed")
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
