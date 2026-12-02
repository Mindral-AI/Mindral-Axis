"""Inspect the public Granite MoE router and sampled expert weights via HTTP ranges."""

import argparse
import json
from pathlib import Path

import requests
import torch


MODEL = "ibm-granite/granite-3.1-1b-a400m-instruct"
REVISION = "0da7a48b0276d500ce5922fd2b33944091fc6c09"
FILE_SIZE = 2669283096
EXPERT_LAYERS = (0, 11, 23)


def read_range(session, url, offset, length):
    end = offset + length - 1
    with session.get(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                     stream=True, timeout=(15, 60)) as response:
        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{FILE_SIZE}":
            raise ValueError(f"unexpected response for bytes {offset}-{end}: HTTP {response.status_code}")
        data = response.raw.read(length)
    if len(data) != length:
        raise IOError(f"incomplete range at byte {offset}")
    return data


def tensor(session, url, header, data_start, name, shape):
    entry = header[name]
    size = 2
    for dimension in shape:
        size *= dimension
    start, stop = entry["data_offsets"]
    if entry["shape"] != list(shape) or entry["dtype"] != "BF16" or stop - start != size:
        raise ValueError(f"unexpected SafeTensors metadata for {name}")
    if start < 0 or data_start + stop > FILE_SIZE:
        raise ValueError(f"invalid tensor offset for {name}")
    raw = read_range(session, url, data_start + start, size)
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).float()


def router_geometry(router, outputs):
    unit = torch.nn.functional.normalize(router, dim=1)
    n, width = unit.shape
    other = ~torch.eye(n, dtype=torch.bool)
    cosines = unit @ unit.T
    singular = torch.linalg.svdvals(unit)
    energies = singular.square()
    result = {
        "router_norm_min": float(router.norm(dim=1).min()),
        "router_norm_max": float(router.norm(dim=1).max()),
        "mean_abs_pairwise_router_cosine": float(cosines[other].abs().mean()),
        "router_effective_rank": float(energies.sum().square() / energies.square().sum()),
    }
    if outputs is not None:
        # For each expert e, measure the fraction of its output matrix's
        # squared norm along each unit routing direction j.
        fraction = (unit[None] @ outputs).square().sum(dim=-1) / outputs.square().sum(dim=(1, 2))[:, None]
        own = fraction.diagonal()
        result["expert_output_alignment"] = {
            "isotropic_reference": 1 / width,
            "own_mean": float(own.mean()),
            "other_mean": float(fraction[other].mean()),
            "own_percentile_among_other_routers": (
                ((fraction < own[:, None]) & other).sum(dim=1) / (n - 1)
            ).tolist(),
            "own_energy_fraction": own.tolist(),
        }
    return result


def report_layer(router, outputs=None):
    # Common offsets add the same logit to every expert for a given input.
    # Centering removes this routing-invariant component.
    centered = router - router.mean(dim=0, keepdim=True)
    return {"raw": router_geometry(router, outputs), "centered": router_geometry(centered, outputs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    torch.set_num_threads(4)
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/model.safetensors"
    with requests.Session() as session:
        header_size = int.from_bytes(read_range(session, url, 0, 8), "little")
        if not 0 < header_size < 1_000_000:
            raise ValueError("invalid SafeTensors header size")
        header = json.loads(read_range(session, url, 8, header_size))
        data_start = 8 + header_size
        layers = {}
        for layer in range(24):
            prefix = f"model.layers.{layer}.block_sparse_moe."
            router = tensor(session, url, header, data_start, prefix + "router.layer.weight", (32, 1024))
            outputs = None
            if layer in EXPERT_LAYERS:
                outputs = tensor(session, url, header, data_start, prefix + "output_linear.weight", (32, 1024, 512))
            layers[layer] = report_layer(router, outputs)
            print(f"Layer {layer + 1}/24", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"model": MODEL, "revision": REVISION, "experts_per_layer": 32, "routing_top_k": 8,
                   "expert_layers_examined": EXPERT_LAYERS, "layers": layers}, stream, indent=2, allow_nan=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
