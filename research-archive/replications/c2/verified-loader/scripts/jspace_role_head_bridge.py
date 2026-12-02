"""Find the distributed receivers in L15 and the later write to the final token."""

import argparse
import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import torch

from axis_cglm_r33 import load_frozen_model
from jspace_pilot import single_token_ids
from jspace_role_bridge import FIRST, LAST, average_gap, eligible, items, modules, summarize
from jspace_role_heads import Heads, head_patch, kv, label_positions, masks_for, refs
from jspace_role_transfer import LABELS, batches, native_counts, read
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


LATER = (16, 17, 18, 19, 20)


def span(masks, tags):
    result = torch.zeros_like(masks["query"])
    for key in tags:
        if key in masks:
            result |= masks[key]
    return result


def score_candidates(rows, record, direction):
    idx = eligible(rows, record)
    start = "cue_14" if direction == "block" else "reader15_blocked"
    sign = -1 if direction == "block" else 1
    return sorted([{"candidate":k,"effect":sign*average_gap(v,record[start],idx)}
                   for k,v in record.items() if k not in ("native","cue_14","reader15_blocked")],
                  key=lambda v:v["effect"],reverse=True)


@torch.inference_mode()
def scan(model, tokenizer, rows, cfg, plan, stage):
    heads = Heads(model)
    network = modules(model)
    labels = list(single_token_ids(tokenizer,LABELS))
    all_heads = tuple(range(heads.heads))
    receiver = plan["reader"]
    record, energy = defaultdict(list), defaultdict(list)
    for i,(batch,args,indices) in enumerate(batches(model,tokenizer,rows,cfg["batch_size"])):
        masks=masks_for(batch,args,indices,plan["tokens"],cfg["seed"]+i)
        native,states,seed,_=refs(heads,args,network,masks,batch,receiver)
        get = LATER if stage=="late_layer" else ((plan["late_layer"],) if stage=="late_heads" else (receiver,))
        changed,_,active=heads.run(args,network,masks,edits=seed,get=get)
        interrupt = kv(states,receiver,"selected_tokens")
        blocked,_,stopped=heads.run(args,network,masks,edits=[*seed,*interrupt],get=get)
        for name,logits in (("native",native),("cue_14",changed),("reader15_blocked",blocked)):
            record[name].extend(read(logits,labels,batch))
        candidates={}
        block_mode = stage in ("receiving_heads","receiving_tokens")
        follow=seed if block_mode else [*seed,*interrupt]
        if stage=="receiving_heads":
            area=masks["query"] | masks["last"]
            candidates={str(i):head_patch(receiver,area,(i,),stopped[receiver]) for i in all_heads}
        elif stage=="receiving_tokens":
            selected=plan["receiving_heads"]
            delta=active[receiver][:,:,selected].float()-stopped[receiver][:,:,selected].float()
            for name,mask in masks.items():
                if name.startswith(("question_","format_","option_","tail_")) or name=="last":
                    energy[name].extend(delta[mask].square().sum(dim=(-1,-2)).tolist())
            candidates={s:head_patch(receiver,span(masks,(s,)),selected,stopped[receiver])
                        for s in plan.get("receiving_candidates",())}
        elif stage=="late_layer":
            candidates={str(l):head_patch(l,masks["last"],all_heads,active[l]) for l in LATER}
        else:
            l=plan["late_layer"]
            candidates={str(h):head_patch(l,masks["last"],(h,),active[l]) for h in all_heads}
        for name,patch in candidates.items():
            out,_,_=heads.run(args,network,masks,edits=follow,patches=[patch])
            record[name].extend(read(out,labels,batch))
    return dict(record),energy


def select(model,tokenizer,rows,cfg,plan):
    a,_=scan(model,tokenizer,rows,cfg,plan,"receiving_heads")
    heads=score_candidates(rows,a,"block")
    plan["receiving_heads"]=[int(x["candidate"]) for x in heads[:3]]
    _,energy=scan(model,tokenizer,rows,cfg,plan,"receiving_tokens")
    plan["receiving_candidates"]=sorted(energy,key=lambda x:sum(energy[x])/len(energy[x]),reverse=True)[:14]
    b,_=scan(model,tokenizer,rows,cfg,plan,"receiving_tokens")
    tokens=score_candidates(rows,b,"block")
    plan["receiving_slots"]=[x["candidate"] for x in tokens[:4]]
    c,_=scan(model,tokenizer,rows,cfg,plan,"late_layer")
    layers=score_candidates(rows,c,"restore")
    plan["late_layer"]=int(layers[0]["candidate"])
    d,_=scan(model,tokenizer,rows,cfg,plan,"late_heads")
    late=score_candidates(rows,d,"restore")
    plan["late_heads"]=[int(x["candidate"]) for x in late[:3]]
    return plan,{"receiving_heads":heads,"receiving_slots":tokens,"late_layers":layers,"late_heads":late}


@torch.inference_mode()
def confirm(model,tokenizer,rows,cfg,plan):
    heads=Heads(model)
    net=modules(model)
    labels=list(single_token_ids(tokenizer,LABELS))
    all_heads=tuple(range(heads.heads))
    reader,late=plan["reader"],plan["late_layer"]
    recv_heads=plan["receiving_heads"]
    last_heads=plan["late_heads"]
    point=(LAST,"resid")
    record,endpoint=defaultdict(list),defaultdict(list)
    for i,(batch,args,indices) in enumerate(batches(model,tokenizer,rows,cfg["batch_size"])):
        masks=masks_for(batch,args,indices,plan["tokens"],cfg["seed"]+i)
        masks["both_values"]=torch.zeros_like(masks["query"])
        masks["irrelevant_values"]=torch.zeros_like(masks["query"])
        for j,row in enumerate(batch):
            relevant=(f"option_{row['expected']}_02",f"option_{row['donor']}_02")
            m=span(masks,relevant)
            masks["both_values"][j]=m[j]
            masks["irrelevant_values"][j]=masks["selected_tokens"][j] & ~m[j]
        native,states,seed,_=refs(heads,args,net,masks,batch,reader,endpoint=True)
        shifted,sh,active=heads.run(args,net,masks,edits=seed,get=(reader,late),capture=(point,))
        cut=kv(states,reader,"selected_tokens")
        off,cs,stopped=heads.run(args,net,masks,edits=[*seed,*cut],get=(reader,late),capture=(point,))
        window=masks["query"] | masks["last"]
        selected=span(masks,plan["receiving_slots"])
        recover=head_patch(reader,selected,recv_heads,active[reader])
        fix,fs,mid=heads.run(args,net,masks,edits=[*seed,*cut],patches=[recover],get=(late,),capture=(point,))
        record_branch={"native":(native,states),"cue_14":(shifted,sh),"reader15_blocked":(off,cs),
                       "reader15_intersection_restored":(fix,fs)}
        candidates={
            "only_relevant_values_blocked":(seed+kv(states,reader,"both_values"),[]),
            "only_irrelevant_values_blocked":(seed+kv(states,reader,"irrelevant_values"),[]),
            "reader15_heads_removed":(seed,[head_patch(reader,window,recv_heads,stopped[reader])]),
            "reader15_heads_restored":([*seed,*cut],[head_patch(reader,window,recv_heads,active[reader])]),
            "reader15_tokens_removed":(seed,[head_patch(reader,selected,all_heads,stopped[reader])]),
            "reader15_tokens_restored":([*seed,*cut],[head_patch(reader,selected,all_heads,active[reader])]),
            "reader15_intersection_removed":(seed,[head_patch(reader,selected,recv_heads,stopped[reader])]),
            "reader15_noise":([*seed,*cut],[head_patch(reader,selected,recv_heads,active[reader],"noise")]),
            "reader15_all":([*seed,*cut],[head_patch(reader,masks["all"],all_heads,active[reader])]),
            "late_whole_last":([*seed,*cut],[head_patch(late,masks["last"],all_heads,active[late])]),
            "late_heads_removed":(seed,[head_patch(late,masks["last"],last_heads,stopped[late])]),
            "late_heads_restored":([*seed,*cut],[head_patch(late,masks["last"],last_heads,active[late])]),
            "late_heads_noise":([*seed,*cut],[head_patch(late,masks["last"],last_heads,active[late],"noise")]),
            "series_late_cut":([*seed,*cut],[recover,head_patch(late,masks["last"],last_heads,stopped[late])]),
            "series_late_restore":([*seed,*cut],[recover,head_patch(late,masks["last"],last_heads,mid[late])]),
        }
        for name,(edits,patches) in candidates.items():
            q,h,_=heads.run(args,net,masks,edits=edits,patches=patches,capture=(point,),seed=cfg["seed"]+i)
            record_branch[name]=(q,h)
        use=masks["last"]
        origin=states[point][use].float()
        route=sh[point][use].float()-origin
        denom=route.square().sum(-1).clamp_min(1e-8)
        for name,(q,h) in record_branch.items():
            record[name].extend(read(q,labels,batch))
            delta=h[point][use].float()-origin
            endpoint[name].extend(((delta*route).sum(-1)/denom).tolist())
    if record["reader15_all"]!=record["cue_14"] or record["series_late_restore"]!=record["reader15_intersection_restored"]:
        raise ValueError("restoration does not reproduce its complete reference")
    picks=eligible(rows,record)
    stats,_=summarize(rows,record,(),cfg)
    return {"baseline":native_counts(rows,record["native"]),"summary":stats,
            "fraction_of_21_effect":{k:statistics.mean(v[i] for i in picks) for k,v in endpoint.items()},
            "branches":dict(record)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prior",type=Path,default=Path("results/jspace-role-heads.json"))
    args=p.parse_args()
    prior=json.loads(args.prior.read_text(encoding="utf-8"))
    if args.out.exists() or args.model_dir.name!=LARGER_REVISION or prior["revision"]!=LARGER_REVISION or prior["plan"]["reader"]!=15:
        p.error("use the pinned checkpoint, original source plan report and a new output path")
    torch.set_num_threads(2)
    tokenizer,model=load_frozen_model(args.model_dir)
    cfg=prior["config"]
    dev,_=label_positions(tokenizer,items(tokenizer,cfg,"validation"))
    alternative={**cfg,"seed":10098}
    rows,words=label_positions(tokenizer,items(tokenizer,alternative,"test"))
    old={tuple(x["ids"]) for x in prior["test"]+dev}
    if any(tuple(x["ids"]) in old for x in rows):
        raise ValueError("new test prompts overlap prior data")
    plan,discovery=select(model,tokenizer,dev,cfg,dict(prior["plan"]))
    print(f"Selected the intermediate and late sites on development only: {plan}",flush=True)
    result=confirm(model,tokenizer,rows,alternative,plan)
    write_report(args.out,{"model":prior["model"],"revision":LARGER_REVISION,**execution_metadata(model),
                           "config":alternative,"plan":plan,"discovery":discovery,"test":rows,"tokens":words,
                           "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),**result})


if __name__=="__main__":
    main()
