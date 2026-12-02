"""Recompute C1 gradients with a float32 suffix after a failed BF16 validation."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

import c1_run as c1
import tc_lib as lib
from axis_cglm_r33 import load_frozen_model
from c1_gradient import _first, build_tiny, decision_gradients, freeze


CHUNK_SIZE = 64


class LayerReached(Exception):
    """Exit inference as soon as the saved layer input is available."""


@torch.no_grad()
def capture(model, ids, layer):
    saved = None

    def collect(_module, args):
        nonlocal saved
        saved = args[0].detach().cpu()
        raise LayerReached

    hook = model.model.layers[layer].register_forward_pre_hook(collect)
    try:
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    except LayerReached:
        return saved
    finally:
        hook.remove()
    raise RuntimeError(f"forward did not reach decoder block {layer}")


class FloatSuffix(nn.Module):
    def __init__(self, config, layer, *, allocation_device):
        super().__init__()
        self.config = config
        if not 0 <= layer < config.num_hidden_layers or any(
                kind != "full_attention" for kind in config.layer_types[layer:]):
            raise ValueError("the fallback requires a full-attention Qwen3 suffix")
        with torch.device(allocation_device):
            self.layers = nn.ModuleList(Qwen3DecoderLayer(config, i) for i in range(layer, config.num_hidden_layers))
            self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.rotary = Qwen3RotaryEmbedding(config)
        freeze(self)

    def logits(self, hidden):
        position = torch.arange(hidden.size(1), device=hidden.device)
        position_ids = position[None, :]
        mask = create_causal_mask(config=self.config, input_embeds=hidden, attention_mask=None,
                                  cache_position=position, past_key_values=None, position_ids=position_ids)
        rotary = self.rotary(hidden, position_ids)
        for block in self.layers:
            hidden = _first(block(hidden, attention_mask=mask, position_ids=position_ids,
                                  position_embeddings=rotary, cache_position=position, use_cache=False))
        return self.lm_head(self.norm(hidden[:, -1:, :]))[:, -1, :]


def load_suffix(snapshot, layer, device):
    from accelerate.utils import set_module_tensor_to_device

    cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    cfg._attn_implementation = "sdpa"
    suffix = FloatSuffix(cfg, layer, allocation_device="meta")
    suffix.rotary.to(device)
    weights = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard_targets = {}
    for dest, target in suffix.named_parameters():
        if dest.startswith("layers."):
            index, name = dest.removeprefix("layers.").split(".", 1)
            src = f"model.layers.{layer + int(index)}.{name}"
        elif dest == "lm_head.weight":
            src = "model.embed_tokens.weight" if cfg.tie_word_embeddings else dest
        else:
            src = f"model.{dest}"
        shard_targets.setdefault(weights[src], []).append((src, dest, target))

    for shard, targets in shard_targets.items():
        with (snapshot / shard).open("rb") as stream:
            header_len = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(header_len))
            for src, dest, target in targets:
                record = header[src]
                start, stop = record["data_offsets"]
                if record["dtype"] != "BF16" or tuple(record["shape"]) != tuple(target.shape) or stop-start != target.numel()*2:
                    raise ValueError(f"unexpected checkpoint tensor {src}")
                stream.seek(8 + header_len + start)
                raw = bytearray(stop-start)
                if stream.readinto(raw) != len(raw):
                    raise ValueError(f"incomplete checkpoint tensor {src}")
                value = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(target.shape)
                set_module_tensor_to_device(suffix, dest, device, value=value, dtype=torch.float32)
                del value, raw
    if any(p.dtype != torch.float32 or p.device != torch.device(device) for p in suffix.parameters()):
        raise RuntimeError("the suffix was not loaded wholly in float32 on the requested device")
    return suffix


def gradients(suffix, hidden, call_id):
    hidden = hidden.to(device=suffix.lm_head.weight.device, dtype=torch.float32)
    h = hidden[:, -1].detach().clone().requires_grad_(True)
    logits = suffix.logits(torch.cat([hidden[:, :-1], h[:, None]], dim=1))
    scores = lib.scores(logits, call_id)
    g_margin, = torch.autograd.grad(scores["margin"].sum(), h, retain_graph=True)
    g_log_odds, = torch.autograd.grad(scores["log_odds"].sum(), h)
    return {key: value.detach().cpu() for key, value in {
        "state": h, "grad_margin": g_margin, "grad_log_odds": g_log_odds,
        **{k: scores[k] for k in ("margin", "log_odds", "tool_logit", "best_other_id")},
    }.items()}


def write_tensor(path, table):
    temp = path.with_suffix(".tmp")
    save_file({key: value.contiguous() for key, value in table.items()}, str(temp))
    temp.replace(path)


def verified_chunk(file, expected):
    saved = load_file(str(file))
    data, offsets = saved["hidden"], saved["offsets"]
    offsets = offsets.tolist()
    if (data.dtype != torch.bfloat16 or not offsets or offsets[0] != 0 or offsets[-1] != len(data)
            or len(offsets) != len(expected) + 1 or any(b <= a for a, b in zip(offsets, offsets[1:]))):
        raise ValueError(f"invalid capture shape in {file}")
    if not torch.equal(data[torch.tensor(offsets[1:])-1].float(), expected):
        raise ValueError(f"capture does not reproduce the original BF16 states in {file}")
    return [data[a:b].unsqueeze(0) for a, b in zip(offsets, offsets[1:])]


def capture_sets(cfg, problem, index, tables, snapshot, cpu_backed, output):
    tok, model = load_frozen_model(snapshot, cpu_backed_prefix=cpu_backed)
    for key, rows in index.items():
        name, role = key.rsplit("_", 1)
        prompts = problem["fit" if role == "fit" else "test"][name]
        id_field = "id" if role == "fit" else "index"
        by_id = {r[id_field]: r["prompt"] for r in prompts}
        for start in range(0, len(rows), CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, len(rows))
            dest = output / f"capture_{key}_{start:06}.safetensors"
            expected = tables[key]["state"][start:stop]
            if not dest.is_file():
                states, offsets = [], [0]
                for row in rows[start:stop]:
                    ids = lib.encode(tok, by_id[row[id_field]])
                    state = capture(model, ids, cfg["layer"])[0]
                    states.append(state)
                    offsets.append(offsets[-1] + state.size(0))
                write_tensor(dest, {"hidden": torch.cat(states), "offsets": torch.tensor(offsets)})
            verified_chunk(dest, expected)
        print(f"captured and verified {key}: {len(rows)} prompts", flush=True)


def replay_sets(cfg, index, tables, snapshot, output):
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    suffix = load_suffix(snapshot, cfg["layer"], device)
    for key, rows in index.items():
        out = output / f"gradients_{key}.safetensors"
        if out.is_file():
            saved = load_file(str(out))
            if len(saved["state"]) != len(rows) or not torch.equal(saved["state"], tables[key]["state"]):
                raise ValueError(f"saved float32 gradients do not align with {key}")
            print(f"using {len(rows)} saved float32 gradients for {key}", flush=True)
            continue
        result = []
        for start in range(0, len(rows), CHUNK_SIZE):
            states = verified_chunk(output / f"capture_{key}_{start:06}.safetensors",
                                    tables[key]["state"][start:start + CHUNK_SIZE])
            result.extend(gradients(suffix, h, cfg["call_token_id"]) for h in states)
        table = {k: torch.cat([x[k] for x in result]) for k in result[0]}
        if not all(torch.isfinite(table[k]).all() for k in ("grad_margin", "grad_log_odds", "margin", "log_odds")):
            raise ValueError(f"non-finite float32 gradients or scores in {key}")
        table["full_margin"] = tables[key]["full_margin"]
        table["logit_gap"] = tables[key]["logit_gap"]
        write_tensor(out, table)
        print(f"recomputed {key}: {len(rows)} float32 gradients", flush=True)
    (output / "gradients_index.json").write_text(json.dumps(index), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--stage", choices=("capture", "replay", "validate"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--bf16-run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model-snapshot", type=Path)
    parser.add_argument("--cpu-backed-prefix", type=int, default=16)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if any(x is None for x in (args.stage, args.config, args.reference_root, args.bf16_run, args.out, args.model_snapshot)):
        parser.error("stage, config, reference-root, bf16-run, out and model-snapshot are required")
    lib.setup_console()
    cfg = lib.load_config(args.config)
    if args.model_snapshot.name != cfg["revision"] or args.bf16_run.resolve() == args.out.resolve():
        parser.error("use the pinned checkpoint and a separate fallback output")
    prior = json.loads((args.bf16_run / "validation.json").read_text(encoding="utf-8"))["summary"]
    if prior["margin"]["passed"] or prior["n_requests"] != cfg["validation"]["per_set"] * len(c1.SETS):
        parser.error("fallback requires failure of the full BF16 margin validation")
    args.out.mkdir(parents=True, exist_ok=True)
    problem = c1.load_problem(cfg, args.reference_root.resolve(), with_states=False)
    index, tables = c1.load_gradients(args.bf16_run)
    if args.stage == "capture":
        capture_sets(cfg, problem, index, tables, args.model_snapshot, args.cpu_backed_prefix, args.out)
    elif args.stage == "replay":
        replay_sets(cfg, index, tables, args.model_snapshot, args.out)
    else:
        index, float_tables = c1.load_gradients(args.out)
        agg, _, _, _, quiet = c1.aggregates(cfg, index, float_tables)
        tok, model = load_frozen_model(args.model_snapshot, cpu_backed_prefix=args.cpu_backed_prefix)
        result = c1.stage_validate(cfg, problem, tok, model, args.out, index, float_tables, agg, quiet)
        c1.print_validation(result)
        meta = {"gradient_dtype": "float32", "intervention_dtype": "bfloat16",
                "status": "validated" if result["margin"]["passed"] else "not_interpretable"}
        (args.out / "fallback_status.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def self_test():
    torch.manual_seed(543)
    torch.set_num_threads(2)
    model = freeze(build_tiny())
    layer, call_id = 5, 7
    alt = FloatSuffix(model.config, layer, allocation_device="cpu")
    alt.layers.load_state_dict(model.model.layers[layer:].state_dict())
    alt.norm.load_state_dict(model.model.norm.state_dict())
    alt.lm_head.load_state_dict(model.lm_head.state_dict())
    for width in (1, 13, 61):
        ids = torch.randint(0, model.config.vocab_size, (1, width))
        original = decision_gradients(model, ids, layer, call_id)
        h = capture(model, ids, layer)
        calc = gradients(alt, h, call_id)
        for key in calc:
            torch.testing.assert_close(calc[key], original[key], rtol=0, atol=0)
    print("Three lengths, including one token: captured states, scores and both gradients match exactly.")

    model.config.tie_word_embeddings = True
    model.tie_weights()
    model.to(dtype=torch.bfloat16)
    with tempfile.TemporaryDirectory() as temp:
        restored_path = Path(temp)
        model.save_pretrained(restored_path, max_shard_size="25KB")
        restored = load_suffix(restored_path, layer, torch.device("cpu"))
        rounded = model.float()
        for actual, expected in zip(restored.layers.parameters(), rounded.model.layers[layer:].parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(restored.norm.weight, rounded.model.norm.weight, rtol=0, atol=0)
        torch.testing.assert_close(restored.lm_head.weight, rounded.model.embed_tokens.weight, rtol=0, atol=0)
        states = torch.randn(1, 5, rounded.config.hidden_size).to(torch.bfloat16)
        first, last = states[:, :2], states[:, 2:]
        capture_path = restored_path / "captured.safetensors"
        write_tensor(capture_path, {"hidden": states[0], "offsets": torch.tensor([0, 2, 5])})
        a, b = verified_chunk(capture_path, torch.cat([first[:, -1], last[:, -1]]).float())
        torch.testing.assert_close(a, first, rtol=0, atol=0)
        torch.testing.assert_close(b, last, rtol=0, atol=0)
    print("Shard loading, float32 conversion, tied head and variable-length disk captures match exactly.")


if __name__ == "__main__":
    main()
