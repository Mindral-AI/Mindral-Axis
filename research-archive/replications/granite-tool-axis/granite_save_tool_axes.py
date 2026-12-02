from pathlib import Path
import hashlib
import json

import torch
from safetensors.torch import save_file

from granite_probe import GraniteProbe, make_pairs, unit
from granite_transport import Edit, forward


def main():
    root=Path(".")
    source=json.loads((root/"checkpoint.json").read_text())
    reference=json.loads((root/"results/results.json").read_text())
    expected=json.loads((root/"results/transport_30_40.json").read_text())
    endpoint=json.loads((root/"results/transport_endpoint.json").read_text())
    assert source["revision"]==reference["revision"]==expected["revision"]==endpoint.get("revision",source["revision"])
    assert reference["selected_internal_before_last_10"]==29 and reference["selected_global"]==39
    torch.manual_seed(1128)
    probe=GraniteProbe(source["path"])
    fit=make_pairs("fit")
    traces={side:probe.forward(probe.render(fit,side),capture=True)["hidden"] for side in ("call","answer")}
    directions=(traces["call"]-traces["answer"]).mean(0)
    fit_norm_checks={}
    preserved={}
    for index in (29,39):
        delta=directions[index]
        norm=float(delta.norm())
        target=reference["scan_calibration"][index]["norm"]
        fit_norm_checks[str(index+1)]={"reconstructed":norm,"original_run":target,"absolute_difference":abs(norm-target)}
        if abs(norm-target)>.002:
            raise RuntimeError(f"Native direction norm differs for block {index+1}: {norm} versus {target}")
        preserved[f"native_block_{index+1:02d}_mean_delta"]=delta.contiguous()
        preserved[f"native_block_{index+1:02d}_unit"]=unit(delta).contiguous()
    calibration=make_pairs("selection")
    text=probe.render(calibration,"answer")
    blocks=tuple(range(29,40))
    _,unaltered=forward(probe,text,capture=blocks)
    _,affected=forward(probe,text,(Edit(29,"add",directions[29]),),capture=blocks)
    transport=[]
    for index in blocks:
        delta=(affected[index]-unaltered[index]).mean(0)
        axis=unit(delta)
        cosine_source=float(axis @ unit(directions[29]))
        cosine_native=float(axis @ unit(directions[index]))
        orig_c=expected["trajectory"][index-29]["cosine_with_source_axis"]
        orig_n=endpoint["cosine_by_block"][index-29]["cosine_with_independent_natural_call_answer_axis"]
        if max(abs(cosine_source-orig_c),abs(cosine_native-orig_n))>.004:
            raise RuntimeError(f"Transport check failed at block {index+1}")
        preserved[f"from_30_at_block_{index+1:02d}_mean_delta"]=delta.contiguous()
        preserved[f"from_30_at_block_{index+1:02d}_unit"]=axis.contiguous()
        transport.append(dict(block=index+1,cosine_with_block_30=cosine_source,
                              cosine_with_local_native_axis=cosine_native))
    artifact=root/"results/granite_native_transport_axes.safetensors"
    save_file(preserved,str(artifact),metadata={"model":source["model"],"revision":source["revision"],
              "sites":"layer outputs at the final prompt token","numbering":"blocks are one-based",
              "native_fit":"granite_probe.make_pairs(fit), 24 paired prompts",
              "transport_calibration":"granite_probe.make_pairs(selection), 24 direct prompts",
              "model_precision":"BF16, CUDA, no quantization","tensor_dtype":"float32"})
    out={"checkpoint":source["revision"],"model":source["model"],"byte_hash_sha256":hashlib.sha256(artifact.read_bytes()).hexdigest(),
         "tensor_count":len(preserved),"device":torch.cuda.get_device_name(0),
         "fit_norm_checks":fit_norm_checks,"trajectory_checks":transport,
         "methods":{"native":"Mean residual of call versus direct answer on 24 fit pairs.",
                    "transport":"Mean paired effect of adding the native block-30 direction at dose 1 on 24 calibration prompts."}}
    (root/"results/granite_native_transport_manifest.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("verified archive",out["tensor_count"],out["byte_hash_sha256"],flush=True)


if __name__=="__main__":
    main()

