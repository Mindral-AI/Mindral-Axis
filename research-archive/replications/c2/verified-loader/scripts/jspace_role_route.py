"""Test whether later tokens can bypass the pre-question record-selection state."""

import argparse
import json
import subprocess
from pathlib import Path

import torch

from axis_cglm_r33 import load_frozen_model
from jspace_pilot import single_token_ids, unit_rows
from jspace_role_transfer import LABELS, axes, batches, forward, make_pairs, native_counts, prepared, read, summary
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


CONDITIONS = (("open", 3), ("open", 5), ("restricted", 1), ("restricted", 3), ("restricted", 5))


def route(args, batch, stop, window, dtype, condition):
    mask = args["attention_mask"]
    width = mask.shape[-1]
    cue = []
    for a, b in zip(batch[::2], batch[1::2], strict=True):
        changes = [i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True)) if x != y]
        if len(changes) != 1:
            raise ValueError("paired cue must differ at exactly one token")
        cue.extend([changes[0]+width-len(a["ids"])]*2)
    cue = torch.tensor(cue,device=mask.device)
    if condition == "cue":
        return args, (torch.arange(len(batch), device=mask.device), cue)
    start = stop-window+1
    if (cue >= start).any().item():
        raise ValueError("the retained window must follow the selection word")
    offsets = torch.arange(window,device=mask.device)
    coordinates = (torch.arange(len(batch),device=mask.device).repeat_interleave(window),
                   (start[:,None]+offsets).flatten())
    if condition != "restricted":
        return args,coordinates
    key = torch.arange(width,device=mask.device)[None,None,:]
    query = key.transpose(1,2)
    forbid = (query > stop[:,None,None]) & (key >= cue[:,None,None]) & (key < start[:,None,None])
    valid = (key <= query) & mask[:,None,:].bool() & ~forbid
    additive = torch.zeros((len(batch),1,width,width),dtype=dtype,device=mask.device)
    additive.masked_fill_(~valid[:,None],torch.finfo(dtype).min)
    return {**args,"attention_mask":additive},coordinates


@torch.inference_mode()
def measure(model,tokenizer,prior,conditions):
    cfg=prior["config"]
    mode=prior["format"]
    rows=prior["causal_test"]
    cal=prepared(tokenizer,make_pairs(cfg["fit_pairs"],cfg["seed"]+71,"train",mode),mode=mode)
    sites=((14,"early"),(21,"early"))
    directions=axes(model,tokenizer,cal,sites,cfg)
    ids=list(single_token_ids(tokenizer,LABELS))
    reports=[]
    for condition,window in conditions:
        base=[]
        arms={key:{arm:[] for arm in ("axis","random","full","sham")} for key in sites}
        rng=torch.Generator(device=model.device).manual_seed(cfg["seed"]+window)
        for batch,original,indices in batches(model,tokenizer,rows,cfg["batch_size"]):
            args,coords=route(original,batch,indices["early"][1],window,model.dtype,condition)
            changed_indices={**indices,"early":coords}
            logits, states=forward(model,args,changed_indices,capture=sites)
            base.extend(read(logits,ids,batch))
            for key in sites:
                raw=states[key]
                h=raw.reshape(len(batch),window,-1)
                counterpart=h[torch.arange(len(batch),device=model.device)^1]
                delta=(counterpart-h).reshape_as(raw)
                axis=directions[key][0]
                component=(delta@axis)[:,None]*axis
                random=torch.randn(component.shape,device=model.device,generator=rng)
                random=unit_rows(random-(random@axis)[:,None]*axis)*component.norm(dim=1,keepdim=True)
                for arm,change in {"axis":component,"random":random,"full":delta,"sham":torch.zeros_like(delta)}.items():
                    logits,_=forward(model,args,changed_indices,edit=(key,change))
                    arms[key][arm].extend(read(logits,ids,batch))
        for edits in arms.values():
            if edits["sham"]!=base:
                raise RuntimeError("null intervention did not reproduce the matching baseline")
        native=native_counts(rows,base)
        print(condition,window,{k:native[k] for k in ("colour","number","seal")},flush=True)
        reports.append({"condition":condition,"retained_tokens":window,"native":native,"baseline":base,
                        "effects":[{"layer":k[0],"arms":v,"summary":{m:summary(rows,base,x) for m,x in v.items()}}
                                   for k,v in arms.items()]})
    return {"cases":rows,"conditions":reports}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--prior",type=Path,default=Path("results/jspace-role-transfer-qualified.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cue-only",action="store_true",help="patch the actual selection word with native attention")
    args=p.parse_args()
    prior=json.loads(args.prior.read_text(encoding="utf-8"))
    if args.out.exists() or args.model_dir.name!=LARGER_REVISION or prior["revision"]!=LARGER_REVISION:
        p.error("use the same checkpoint, source report and a new output path")
    torch.set_num_threads(2)
    tokenizer,model=load_frozen_model(args.model_dir)
    conditions = (("cue", 1),) if args.cue_only else CONDITIONS
    result=measure(model,tokenizer,prior,conditions)
    write_report(args.out,{"model":prior["model"],"revision":LARGER_REVISION,**execution_metadata(model),
                           "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                           "prior_commit":prior["git_commit"],**result})


if __name__=="__main__":
    main()
