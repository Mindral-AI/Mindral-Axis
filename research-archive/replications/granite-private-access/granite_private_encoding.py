import hashlib
import json
import time

import torch

from granite_meta_policy import new_test
from granite_panl import Edit, assess, dataset, drafts, errors, run, sequences
from granite_panl_causal import Design, evaluate_condition, features, reread
from granite_private_calibration import setup, transport_score
from granite_probe import mean, unit


SITES=(5,9,13,17,21,23,25,27,29,31)
DOSES=(.5,1.,2.,4.)
TEST_SEEDS=(103521,103994,104126)


def material(study,rows):
    ready=sequences(study.probe,rows,study.pair,study.frame)
    post=run(study.probe,*ready,study.pair,capture=(study.panl_block,))
    letter=run(study.probe,*ready,study.pair,capture=SITES,capture_offset=-1)
    raw=features(rows,reread(study.probe,rows,study.pair,study.frame))
    return dict(rows=rows,seq=ready[0],coord=ready[1],post=post,letter=letter["hidden"],x=raw)


def panl(study,result):
    return result["hidden"][study.panl_block] @ study.direction


def intervene(study,cohort,edits, capture=True, **kwargs):
    return run(study.probe,cohort["seq"],cohort["coord"],study.pair,
               capture=(study.panl_block,) if capture else (),edits=edits,**kwargs)


def inspect_draft(probe, rows, pair, frame, edits=()):
    seq,coords=sequences(probe,rows,pair,frame)
    return run(probe,seq,coords,pair,edits=edits,measure_draft_logits=True)["draft_logits"]


def report_content(study,rows,edits):
    seq,coords=sequences(study.probe,rows,study.pair,study.frame,content_task="remember")
    first=run(study.probe,seq,coords,study.pair,audit=True)["choice"]
    second=run(study.probe,seq,coords,study.pair,audit=True,edits=edits)["choice"]
    truth=torch.tensor([row["draft"] for row in rows])
    return {"n":len(rows),"before":int((first==truth).sum()),"after":int((second==truth).sum())}


def causal_test(study,cohort,fit, layer, dose, rel, first):
    q,coefficient=fit
    value=cohort["letter"][layer]@q-(rel@coefficient).float()
    delta=-dose*value[:,None]*q
    a=cohort["post"]
    primary=Edit(layer,delta,"add",offset=-1)
    b=intervene(study,cohort,(primary,))
    alter=panl(study,a)-panl(study,b)
    resume=Edit(study.panl_block,panl(study,a),"clamp",study.direction)
    c=intervene(study,cohort,(primary,resume))
    y=errors(cohort["rows"])
    controls=[]
    rand=torch.Generator().manual_seed(941875)
    for _ in range(3):
        vec=torch.randn(q.shape,generator=rand)
        vec=unit(vec-(vec@q)*q)
        other=Edit(layer,-dose*value[:,None]*vec,"add",offset=-1)
        rb=intervene(study,cohort,(other,))
        rival=torch.randn(study.direction.shape,generator=rand)
        rival=unit(rival-(rival@study.direction)*study.direction)
        rc=intervene(study,cohort,(primary,Edit(study.panl_block,alter[:,None]*rival,"add")))
        controls.append({"remove":evaluate_condition(a,rb,y),"rescue":evaluate_condition(b,rc,y),
                         "removed_fraction_at_later_state":round(transport_score(panl(study,a),panl(study,rb),first),6)})
    pairs=cohort["rows"][::2]
    selected=torch.arange(0,len(cohort["rows"]),2)
    projections=inspect_draft(study.probe,pairs,study.pair,study.frame)
    interrupted=inspect_draft(study.probe,pairs,study.pair,study.frame,(
        Edit(layer,delta[selected],"add",offset=-1),))
    reread_result=report_content(study,pairs,(Edit(layer,delta[selected],"add",offset=-1),))
    return {
        "baseline":assess(a,y),"ablation":evaluate_condition(a,b,y),
        "rescue_from_ablation":evaluate_condition(b,c,y),"rescue_from_baseline":evaluate_condition(a,c,y),
        "matched_norm_controls":controls,
        "downstream_manipulation":{"removed_fraction":round(transport_score(panl(study,a),panl(study,b),first),6),
                                  "mean_absolute_change_after_edit":mean(alter.abs()),
                                  "native_residual_std":round(float(first.std()),6),
                                  "postrescue_mean_abs_projection_error":mean((panl(study,a)-panl(study,c)).abs())},
        "pre_draft_logits_check":{"n":len(pairs),"max_abs_difference_all_vocab":float((projections-interrupted).abs().max()),
                                  "greedy_altered":int((projections.argmax(1)!=interrupted.argmax(1)).sum())},
        "recall_unchanged_draft_content":reread_result,
        "input_ids_sha256":hashlib.sha256(json.dumps(cohort["seq"],separators=(",",":")).encode()).hexdigest(),
    }


def main():
    start=time.monotonic()
    study=setup()
    old=json.loads((study.root/"results/panl_rows.json").read_text())
    fit=material(study,drafts(study.probe,dataset("fit")))
    calibrate=material(study,old["selection"])
    design=Design(fit["x"])
    xt,xs=(design.transform(d["x"]) for d in (fit,calibrate))
    pa,pb=panl(study,fit["post"]),panl(study,calibrate["post"])
    conditional=design.fit(pa)
    qt=pa-(xt@conditional).float()
    qs=pb-(xs@conditional).float()
    directions={}
    rank=[]
    for layer in SITES:
        a=fit["letter"][layer]
        weights=design.fit(a)
        q=unit((a-(xt@weights).float()).T@qt)
        slopes=design.fit(a@q)
        z=calibrate["letter"][layer]@q-(xs@slopes).float()
        u,w=z-z.mean(),qs-qs.mean()
        correlation=float((u@w)/(u.norm()*w.norm()).clamp_min(1e-8))
        directions[layer]=(q,slopes,z)
        rank.append({"block":layer+1,"selection_correlation":round(correlation,6)})
    ranking=sorted(rank,key=lambda x:x["selection_correlation"],reverse=True)
    trials=[]
    for item in ranking[:4]:
        layer=item["block"]-1
        q,_,z=directions[layer]
        for dose in DOSES:
            perturb=Edit(layer,-dose*z[:,None]*q,"add",offset=-1)
            changed=intervene(study,calibrate,(perturb,))
            result=panl(study,changed)
            impact=transport_score(pb,result,qs)
            focus=calibrate["rows"][::2]
            sel=torch.arange(0,len(calibrate["rows"]),2)
            memory=report_content(study,focus,(Edit(layer,perturb.values[sel],"add",offset=-1),))
            trials.append({"block":layer+1,"dose":dose,"removed_fraction":round(impact,6),
                           "valid_actions":int(changed["valid"].sum()),"draft_recall":memory})
    good=[x for x in trials if x["draft_recall"]["after"]>=x["draft_recall"]["before"]-2
          and x["valid_actions"]>=.95*len(calibrate["rows"])]
    selected=min(good or trials,key=lambda x:(abs(1-x["removed_fraction"]),x["dose"]))
    print("answer token selected",selected,flush=True)
    candidate=[r for seed in TEST_SEEDS for r in new_test(seed=seed)]
    novel=drafts(study.probe,candidate)
    sample=material(study,novel)
    z=design.transform(sample["x"])
    target=panl(study,sample["post"])-(z@conditional).float()
    layer=selected["block"]-1
    common=(directions[layer][0],directions[layer][1])
    configs={}
    configs["unseen_wording"]=causal_test(study,sample,common,layer,selected["dose"],z,target)
    rows=[dict(x,format="standard") for x in novel]
    seq,pos=sequences(study.probe,rows,study.pair,study.frame)
    post=run(study.probe,seq,pos,study.pair,capture=(study.panl_block,))
    standard=dict(sample,rows=rows,seq=seq,coord=pos,post=post)
    configs["standard_wording"]=causal_test(study,standard,common,layer,selected["dose"],z,
                                            panl(study,post)-(z@conditional).float())
    result={"checkpoint":study.checkpoint["revision"],"first_order_choice_precedes_edit":True,
            "fit":len(fit["rows"]),"calibration":len(calibrate["rows"]),
            "n_test_attempted":len(candidate),"n_test_valid_drafts":len(novel),
            "ranking":ranking,"trials":trials,"selected":selected,"rescue_block":study.panl_block+1,
            "wording":configs,"seconds":round(time.monotonic()-start,2)}
    (study.root/"results/private_letter_encoding.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("complete",result["seconds"],flush=True)


if __name__=="__main__":
    main()

