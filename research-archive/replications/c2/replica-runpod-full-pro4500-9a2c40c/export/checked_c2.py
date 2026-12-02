import json
import os
from pathlib import Path
import sys

local_cache = Path(__file__).parent / 'hf'
if (local_cache / '.ready').is_file():
    os.environ['HF_HOME'] = str(local_cache)

import torch

sys.path.insert(0, str(Path(__file__).parent / 'repo' / 'scripts'))
import c2_generate
import tc_lib


def checked_load(config):
    tokenizer, model = tc_lib.load_model(config)
    parameter_devices = sorted({str(value.device) for value in model.parameters()})
    float_dtypes = sorted({str(value.dtype) for value in model.parameters() if value.is_floating_point()})
    buffer_devices = sorted({str(value.device) for value in model.buffers()})
    quantized = bool(getattr(model, 'is_quantized', False))
    runtime = {
        'gpu': torch.cuda.get_device_name(0),
        'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
        'cuda': torch.version.cuda,
        'parameter_devices': parameter_devices,
        'parameter_float_dtypes': float_dtypes,
        'buffer_devices': buffer_devices,
        'quantized': quantized,
    }
    if parameter_devices != ['cuda:0'] or float_dtypes != ['torch.bfloat16'] or set(buffer_devices) - {'cuda:0'} or quantized:
        raise RuntimeError(f'Unexpected model placement or precision: {runtime}')
    print('MODEL_PLACEMENT ' + json.dumps(runtime, sort_keys=True), flush=True)
    return tokenizer, model


if __name__ == '__main__':
    c2_generate.main(load_model=checked_load)
