"""Index Qwen weights and record their local operands during one complete generation."""

import argparse
import hashlib
import json
import re
import zipfile
from bisect import bisect_right
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from jspace_pilot import render
from latent_state_access import LARGER_REVISION, choose_device, execution_metadata, load_checkpoint


PROMPT = "Perché le foglie sono verdi? Rispondi in una sola frase breve."
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "int64": torch.int64}


def tensor_hash(tensor):
    digest = hashlib.sha256()
    for chunk in tensor.detach().reshape(-1).split(1048576):
        digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def inventory(model, model_dir):
    shards = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    parameters = {}
    names = {}
    offset = 0
    for name, value in model.named_parameters(remove_duplicate=False):
        identity = id(value)
        if identity not in parameters:
            if name not in shards:
                raise RuntimeError(f"no checkpoint entry for {name}")
            count = value.numel()
            parameters[identity] = {
                "name": name, "aliases": [], "shape": list(value.shape), "start": offset, "stop": offset + count,
                "dtype": str(value.dtype).removeprefix("torch."), "shard": shards[name], "sha256": tensor_hash(value),
            }
            offset += count
        record = parameters[identity]
        if name != record["name"]:
            record["aliases"].append(name)
        names[name] = record["name"]

    modules = {}
    for name, module in model.named_modules():
        local = dict(module.named_parameters(recurse=False))
        if not local:
            continue
        if isinstance(module, torch.nn.Linear) and set(local) <= {"weight", "bias"}:
            operation = "linear"
        elif isinstance(module, torch.nn.Embedding) and set(local) == {"weight"}:
            operation = "embedding"
        elif type(module).__name__ == "Qwen3RMSNorm" and set(local) == {"weight"}:
            operation = "rmsnorm"
        else:
            raise RuntimeError(f"unsupported parameterized module {name} ({type(module).__name__})")
        layer = re.match(r"model\.layers\.(\d+)\.", name)
        modules[name] = {"operation": operation, "block": int(layer[1]) if layer else None,
                         "parameters": {key: names[f"{name}.{key}"] for key in local}}
    covered = {param for module in modules.values() for param in module["parameters"].values()}
    if covered != {record["name"] for record in parameters.values()}:
        raise RuntimeError("some parameter tensors have no matching recorded operation")
    return list(parameters.values()), modules


class Operands:
    def __init__(self, specifications):
        self.specifications = specifications
        self.factors = []
        self.by_module = {}
        self.storage = {}
        self.audit = {}

    def reset(self):
        self.factors.clear()
        self.by_module.clear()
        self.storage.clear()

    def hook(self, name):
        operation = self.specifications[name]["operation"]

        def record(module, args, output):
            if name in self.by_module:
                raise RuntimeError(f"{name} executed more than once in this forward")
            raw = args[0].detach()
            if operation == "rmsnorm":
                x = raw.float()
                factor = (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + module.variance_epsilon)).to(raw.dtype)
            else:
                factor = raw
            key = (factor.data_ptr(), factor.shape, factor.stride(), factor.dtype)
            if key not in self.storage:
                self.storage[key] = len(self.factors)
                self.factors.append(factor)
            self.by_module[name] = self.storage[key]
            if name not in self.audit:
                if operation == "linear":
                    item = factor.reshape(-1, factor.shape[-1])[-1]
                    predicted = item.float() @ module.weight[0].float()
                    if module.bias is not None:
                        predicted += module.bias[0].float()
                elif operation == "embedding":
                    predicted = module.weight[factor.flatten()[-1], 0]
                else:
                    predicted = factor.reshape(-1, factor.shape[-1])[-1, 0] * module.weight[0]
                actual = output.reshape(-1, output.shape[-1])[-1, 0].float()
                predicted = predicted.to(output.dtype).float()
                if not torch.isclose(actual, predicted, rtol=0.02, atol=0.02):
                    raise RuntimeError(f"local contribution did not reconstruct {name}")
                self.audit[name] = {"reconstructed": float(predicted), "actual": float(actual)}

        return record

    def serialize(self):
        if self.by_module.keys() != self.specifications.keys():
            raise RuntimeError("a parameterized module was not recorded")
        payload = bytearray()
        factors = []
        for tensor in self.factors:
            value = tensor.cpu().contiguous()
            dtype = str(value.dtype).removeprefix("torch.")
            if dtype not in DTYPES:
                raise RuntimeError(f"unrecognized operand dtype: {dtype}")
            start = len(payload)
            payload.extend(value.view(torch.uint8).numpy().tobytes())
            factors.append({"start": start, "stop": len(payload), "shape": list(value.shape), "dtype": dtype})
        return payload, factors, dict(self.by_module)


@torch.no_grad()
def record_generation(model, tokenizer, ids, modules, archive, limit):
    collector = Operands(modules)
    written = []
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    cache = None
    tokens = []
    position = 0
    current = ids
    available = dict(model.named_modules())
    with ExitStack() as hooks:
        for name in modules:
            hooks.callback(available[name].register_forward_hook(collector.hook(name)).remove)
        for step in range(limit):
            collector.reset()
            prediction = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = prediction.past_key_values
            token = int(prediction.logits[0, -1].argmax())
            tokens.append(token)
            payload, factors, by_module = collector.serialize()
            path = f"operands/{step:04}.bin"
            archive.writestr(path, payload)
            written.append({
                "step": step, "input_positions_start": position, "input_token_ids": current[0].tolist(),
                "emitted_token_id": token, "emitted_text": tokenizer.decode([token]),
                "payload": path, "factors": factors, "module_factors": by_module,
            })
            position += current.shape[1]
            if step % 8 == 0:
                print(f"Recorded {step + 1} generation steps", flush=True)
            if token in eos:
                break
            current = torch.tensor([[token]], device=model.device)
    if tokens[-1] not in eos:
        raise RuntimeError("the generation did not reach EOS")

    reference = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, temperature=None, top_p=None, top_k=None,
        max_new_tokens=limit, use_cache=True,
    )
    if reference[0, ids.shape[1]:].tolist() != tokens:
        raise RuntimeError("the recorded generation differed from model.generate")
    return written, collector.audit, tokenizer.decode(tokens, skip_special_tokens=True)


def trace(args):
    if args.model_dir.name != LARGER_REVISION or args.limit < 1:
        raise ValueError("use the pinned Qwen3-1.7B snapshot and a positive limit")
    _, tokenizer, model = load_checkpoint(args.model_dir, choose_device("cuda"))
    print("Hashing and indexing all unique model weights", flush=True)
    parameters, modules = inventory(model, args.model_dir)
    ids = render(tokenizer, args.prompt).to(model.device)
    with zipfile.ZipFile(args.out, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        steps, audit, answer = record_generation(model, tokenizer, ids, modules, archive, args.limit)
        manifest = {
            "model": "Qwen/Qwen3-1.7B", "revision": LARGER_REVISION, **execution_metadata(model),
            "prompt": args.prompt, "answer": answer, "ending": "EOS", "block_count": len(model.model.layers),
            "unique_parameter_count": parameters[-1]["stop"], "parameter_tensors": parameters,
            "modules": modules, "steps": steps, "prefill_reconstruction_audit": audit,
            "indexing": "zero-based, unique global IDs with row-major coordinates; stop is exclusive",
        }
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    print(f"Saved {args.out}", flush=True)


def manifest(archive):
    return json.loads(archive.read("manifest.json"))


def audit(args):
    with zipfile.ZipFile(args.archive) as back:
        data = manifest(back)
        error = back.testzip()
        if error:
            raise ValueError(f"invalid archive member: {error}")
    if args.model_dir.name != data["revision"]:
        raise ValueError("checkpoint revision differs from the archive")
    groups = {}
    for parameter in data["parameter_tensors"]:
        groups.setdefault(parameter["shard"], []).append(parameter)
    for shard, records in groups.items():
        with safe_open(args.model_dir / shard, framework="pt", device="cpu") as reader:
            for record in records:
                value = reader.get_tensor(record["name"])
                if list(value.shape) != record["shape"] or tensor_hash(value) != record["sha256"]:
                    raise ValueError(f"checkpoint tensor differs from CUDA tensor: {record['name']}")
    print(json.dumps({"parameters_verified": data["unique_parameter_count"],
                      "tensors_verified": len(data["parameter_tensors"]), "modules": len(data["modules"]),
                      "steps": len(data["steps"]), "gpu": data["gpu"], "peak_bytes": data["peak_cuda_memory_bytes"]}))


def coordinates(flat, shape):
    indexes = []
    for width in reversed(shape):
        flat, index = divmod(flat, width)
        indexes.append(index)
    return tuple(reversed(indexes))


def enumerate_parameters(args):
    with zipfile.ZipFile(args.archive) as archive:
        data = manifest(archive)
    blocks = {}
    for scope in (None, *range(data["block_count"])):
        names = {tensor for module in data["modules"].values() if module["block"] == scope
                 for tensor in module["parameters"].values()}
        blocks["shared" if scope is None else str(scope)] = [
            record for record in data["parameter_tensors"] if record["name"] in names
        ]
    if args.block is not None and str(args.block) not in blocks:
        raise ValueError(f"block must be between 0 and {data['block_count'] - 1}")
    selected = blocks if args.block is None else {str(args.block): blocks[str(args.block)]}
    print(json.dumps(selected, indent=2))


def resolve_parameter(args, records, total):
    if args.parameter_id is not None:
        if args.coordinate is not None or not 0 <= args.parameter_id < total:
            raise ValueError("use a valid global ID without a separate coordinate")
        index = bisect_right([item["start"] for item in records], args.parameter_id) - 1
        parameter = records[index]
        coord = coordinates(args.parameter_id - parameter["start"], parameter["shape"])
        return args.parameter_id, parameter, coord
    parameter = next((p for p in records if args.tensor in (p["name"], *p["aliases"])), None)
    if parameter is None or args.coordinate is None:
        raise ValueError("an existing tensor and its coordinate are required")
    coord = tuple(args.coordinate)
    shape = parameter["shape"]
    if len(coord) != len(shape) or any(not 0 <= index < length for index, length in zip(coord, shape)):
        raise ValueError(f"the coordinate is outside the tensor shape {shape}")
    flat = 0
    for length, index in zip(shape, coord):
        flat = flat * length + index
    return parameter["start"] + flat, parameter, coord


def inspect_parameter(args):
    with zipfile.ZipFile(args.archive) as archive:
        data = manifest(archive)
        if args.model_dir.name != data["revision"]:
            raise ValueError("checkpoint revision differs from the archive")
        if not 0 <= args.step < len(data["steps"]):
            raise ValueError("step is outside the recorded range")
        ident, parameter, coordinate = resolve_parameter(args, data["parameter_tensors"], data["unique_parameter_count"])
        with safe_open(args.model_dir / parameter["shard"], framework="pt", device="cpu") as reader:
            weight = float(reader.get_slice(parameter["name"])[coordinate].item())
        step = data["steps"][args.step]
        payload = archive.read(step["payload"])
        uses = []
        for name, module in data["modules"].items():
            for field, tensor in module["parameters"].items():
                if tensor != parameter["name"]:
                    continue
                meta = step["factors"][step["module_factors"][name]]
                values = torch.frombuffer(bytearray(payload[meta["start"]:meta["stop"]]), dtype=DTYPES[meta["dtype"]])
                values = values.reshape(meta["shape"])
                if module["operation"] == "embedding":
                    multipliers = values[0].eq(coordinate[0]).int()
                elif field == "bias":
                    multipliers = torch.ones_like(values[0, :, 0])
                else:
                    multipliers = values[0, ..., coordinate[-1]].float()
                position_start = step["input_positions_start"] + len(step["input_token_ids"]) - multipliers.shape[0]
                uses.append({"module": name, "block": module["block"], "input_position_start": position_start,
                             "operand": multipliers.tolist(), "local_contribution": (multipliers * weight).tolist()})
    print(json.dumps({"parameter_id": ident, "tensor": parameter["name"], "coordinate": coordinate,
                      "weight": weight, "step": args.step, "uses": uses}, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("trace", help="record all parameter operands on CUDA")
    build.add_argument("--model-dir", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--prompt", default=PROMPT)
    build.add_argument("--limit", type=int, default=48)
    build.set_defaults(run=trace)
    verify = commands.add_parser("audit", help="check the archive and every weight against the checkpoint")
    verify.add_argument("--model-dir", type=Path, required=True)
    verify.add_argument("--archive", type=Path, required=True)
    verify.set_defaults(run=audit)
    index = commands.add_parser("list", help="list parameter tensors by block")
    index.add_argument("--archive", type=Path, required=True)
    index.add_argument("--block", type=int)
    index.set_defaults(run=enumerate_parameters)
    query = commands.add_parser("inspect", help="show a single parameter's uses in a recorded step")
    query.add_argument("--model-dir", type=Path, required=True)
    query.add_argument("--archive", type=Path, required=True)
    selector = query.add_mutually_exclusive_group(required=True)
    selector.add_argument("--parameter-id", type=int)
    selector.add_argument("--tensor")
    query.add_argument("--coordinate", nargs="+", type=int)
    query.add_argument("--step", type=int, required=True)
    query.set_defaults(run=inspect_parameter)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
