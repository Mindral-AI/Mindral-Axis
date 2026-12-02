"""Use the main C2/C3 generator with the accepted RTX 5060 BF16 loader."""

import hashlib
import platform
import sys
from pathlib import Path

import accelerate
import torch

import c2_generate as c2


ROOT = Path(__file__).resolve().parent
LOADER_PATH = ROOT / "verified-loader/scripts"
LOADER_BLOB = "dde31f9af6675a34c02de02c4ccf847915018a89"
CPU_BACKED_PREFIX = 16
run_metadata = c2.lib.run_metadata


def load_model(cfg):
    loader_bytes = (LOADER_PATH / "axis_cglm_r33.py").read_bytes().replace(b"\r\n", b"\n")
    git_blob = f"blob {len(loader_bytes)}\0".encode() + loader_bytes
    if hashlib.sha1(git_blob).hexdigest() != LOADER_BLOB:
        raise ValueError("the RTX 5060 loader differs from the verified Git blob")
    if cfg["dtype"] != "bfloat16" or cfg["model_id"] != "Qwen/Qwen3-4B":
        raise ValueError("the RTX 5060 loader is configured for Qwen3-4B in BF16")
    sys.path.append(str(LOADER_PATH))
    from axis_cglm_r33 import load_frozen_model

    snapshot = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots" / cfg["revision"]
    return load_frozen_model(snapshot, cpu_backed_prefix=CPU_BACKED_PREFIX)


def replica_metadata(cfg):
    return {
        **run_metadata(cfg),
        "result_role": "replica",
        "os": platform.platform(),
        "torch_cuda": torch.version.cuda,
        "accelerate": accelerate.__version__,
        "model_compute": "cuda",
        "quantization": None,
        "attention_implementation": "sdpa",
        "cpu_backed_prefix": CPU_BACKED_PREFIX,
        "loader_git_blob": LOADER_BLOB,
    }


def check_loader():
    cfg = c2.lib.load_config(c2.lib.ROOT / "configs/c2_qwen3_4b_within_n.yaml")
    tok, model = load_model(cfg)
    if model.dtype != torch.bfloat16 or model.get_input_embeddings().weight.device.type != "cuda":
        raise ValueError("unexpected dtype or embedding device")
    for index, block in enumerate(model.model.layers):
        if index < CPU_BACKED_PREFIX:
            for module in block.modules():
                parameters = list(module.named_parameters(recurse=False))
                if not parameters:
                    continue
                hook = module._hf_hook
                if not hook.offload or torch.device(hook.execution_device).type != "cuda":
                    raise ValueError(f"offloaded block {index} must execute on CUDA")
                if any(hook.weights_map[name].device.type != "cpu" for name, _ in parameters):
                    raise ValueError(f"offloaded block {index} must keep its source weights in RAM")
        elif any(parameter.device.type != "cuda" for parameter in block.parameters()):
            raise ValueError(f"resident block {index} is not on CUDA")
    opening, closing = c2.tag_ids(tok, cfg)
    print(f"loader check: {len(model.model.layers)} blocks, {CPU_BACKED_PREFIX} offloaded, "
          f"all CUDA BF16, opening {opening}, closing {closing}, "
          f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-loader"]:
        check_loader()
    else:
        c2.lib.run_metadata = replica_metadata
        c2.main(load_model=load_model)
