from pathlib import Path
import hashlib
import json
import time

import torch
from safetensors.torch import load_file

from granite_panl import Edit, assess, auc, dataset, drafts, errors, model_and_root, run, sequences
from granite_panl_causal import Design, add_probe, apply, bootstrap_delta, content_accuracy, evaluate_condition, features, pred, reread


def prepare(probe, rows, pair, frame, layers):
    tokens, pos=sequences(probe,rows,pair,frame)
    output=run(probe,tokens,pos,pair,capture=layers)
    raw=features(rows,reread(probe,rows,pair,frame))
    return tokens,pos,output,raw


def main():
    start=time.monotonic()
    root,checkpoint,probe=model_and_root()
    previous=json.loads((root/"results/panl_policy.json").read_text())
    causal=json.loads((root/"results/panl_causal.json").read_text())
    source,dest=causal["selected_error_block"]-1,causal["rescue_block"]-1
    pair,frame=(previous["selected_policy"][key] for key in ("pair","frame"))
    saved=json.loads((root/"results/panl_rows.json").read_text())
    fit=drafts(probe,dataset("fit"))
    test=saved["test"]
    _,_,fit_result,raw_fit=prepare(probe,fit,pair,frame,(source,dest))
    txt,pos,baseline,raw_test=prepare(probe,test,pair,frame,(source,dest))
    model=Design(raw_fit)
    xf,xt=(model.transform(x) for x in (raw_fit,raw_test))
    axes=load_file(str(root/"results/panl_axes.safetensors"))
    q,r=axes["error_axis"],axes["rescue_error_axis"]
    h=fit_result["hidden"]
    a,b=(model.fit(h[layer]) for layer in (source,dest))
    cx=apply(a,xt,q)
    cy=apply(b,xt,r)
    fx=h[source]@q-apply(a,xf,q)
    fz=h[dest]@r-apply(b,xf,r)
    latent=baseline["hidden"][source]@q-cx
    slope=float((fx@fz)/fx.square().sum().clamp_min(1e-8))
    ablate=Edit(source,cx,"clamp",q)
    recover=Edit(dest,cy+slope*latent,"clamp",r)
    ratings=pred(xt,latent,add_probe(xf,fx,errors(fit)))
    ground=errors(test)
    hard_baselines={"certainty_margin_only":-raw_test[:,-3].float(),
                    "text_and_draft_confidence":xt@model.fit(errors(fit))}
    compare={}
    for key,v in hard_baselines.items():
        compare[key]={"baseline_auc":round(auc(v,ground),6),
                      "baseline_plus_activation_auc":round(auc(ratings,ground),6),
                      "additional_auc":round(auc(ratings,ground)-auc(v,ground),6),
                      "paired_ci":bootstrap_delta(v,ratings,ground,16281)["auc_delta_ci95"]}
    stored={}
    for grouping in ("memo","protocol"):
        mask=torch.tensor([r["format"]==grouping for r in test])
        stored[grouping]={"baseline_margin_only_auc":round(auc(hard_baselines["certainty_margin_only"][mask],ground[mask]),6),
                          "plus_activation_auc":round(auc(ratings[mask],ground[mask]),6)}
    alternatives={}
    for name in ("standard","new_formats"):
        sample=[dict(row,format="standard") for row in test] if name=="standard" else test
        seq,positions=sequences(probe,sample,pair,frame)
        original=run(probe,seq,positions,pair)
        removed=run(probe,seq,positions,pair,edits=(ablate,))
        repaired=run(probe,seq,positions,pair,edits=(ablate,recover))
        blocked_access=run(probe,seq,positions,pair,mask_offset=0)
        alternatives[name]={"original":assess(original,ground),
                            "error_direction_removal":evaluate_condition(original,removed,ground),
                            "rescue_from_removal":evaluate_condition(removed,repaired,ground),
                            "mask_newline_access":evaluate_condition(original,blocked_access,ground),
                            "identical_id_sha256":hashlib.sha256(json.dumps(seq,separators=(",",":")).encode()).hexdigest()}
        print("format",name,alternatives[name]["original"],flush=True)
    result={"checkpoint":checkpoint["revision"],"n":len(test),"independent_logits_comparison":compare,
            "comparison_split_by_format":stored,"causal_comparison_by_prompt_wording":alternatives,
            "draft_letter_mask_readability":content_accuracy(probe,test[::2],pair,frame,-1),
            "seconds":round(time.monotonic()-start,2)}
    (root/"results/panl_format_followup.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("complete",result["seconds"],flush=True)


if __name__=="__main__":
    main()

