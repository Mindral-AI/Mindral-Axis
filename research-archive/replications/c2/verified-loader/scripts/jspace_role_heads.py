"""Screen and intervene on attention head x token slices in the record-choice route."""

import argparse
import json
import random
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
import yaml

from axis_cglm_r33 import load_frozen_model
from jspace_pilot import single_token_ids, unit_rows
from jspace_role_bridge import FIRST, LAST, average_gap, batch_regions, eligible, forward, items, modules, summarize
from jspace_role_transfer import LABELS, batches, native_counts, read
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


DOWNSTREAM = (15, 16, 17, 18, 19, 20)


def label_positions(tokenizer, rows):
    result, lexicon = [], defaultdict(Counter)
    for row in rows:
        raw = tokenizer.decode(row["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        encoded = tokenizer(raw, add_special_tokens=False, return_offsets_mapping=True)
        if encoded.input_ids != row["ids"]:
            raise ValueError("decoded prompt does not round-trip")
        start = raw.index("End.") + len("End.")
        q_end = raw.index("?", start) + 1
        options = list(re.finditer(r"(?m)^[1-4]\. [^\n<]+", raw[q_end:]))
        if len(options) != 4:
            raise ValueError("expected four numbered option lines")
        intervals = [(start, q_end, "question"), (q_end, q_end+options[0].start(), "format")]
        for i, match in enumerate(options, 1):
            lo = q_end + match.start()
            hi = q_end + (options[i].start() if i < 4 else match.end())
            intervals.append((lo, hi, f"option_{i}"))
        intervals.append((intervals[-1][1], len(raw), "tail"))
        assigned = {}
        for first, stop, label in intervals:
            index = 0
            for k in range(row["positions"][0]+1, len(row["ids"])-1):
                left, right = encoded.offset_mapping[k]
                if left < stop and right > first and k not in assigned:
                    name = f"{label}_{index:02d}"
                    assigned[k] = name
                    lexicon[name][tokenizer.decode([row["ids"][k]])] += 1
                    index += 1
        if len(assigned) != len(row["ids"])-2-row["positions"][0]:
            raise ValueError("every query token must have exactly one tag")
        result.append({**row, "token_slots": assigned})
    return result, {k: dict(v) for k,v in lexicon.items()}


def masks_for(batch, args, indices, tags, seed):
    regions = batch_regions(batch, args, indices)
    width = args["input_ids"].shape[1]
    masks = {}
    for row_index, row in enumerate(batch):
        pad = width - len(row["ids"])
        for location, tag in row["token_slots"].items():
            if tag not in masks:
                masks[tag] = torch.zeros_like(regions["query"])
            masks[tag][row_index, pad+location] = True
    wanted = torch.zeros_like(regions["query"])
    for t in tags:
        if t in masks:
            wanted |= masks[t]
    control = torch.zeros_like(wanted)
    rng = random.Random(seed)
    for i in range(len(batch)):
        cells = (regions["query"][i] & ~wanted[i]).nonzero().flatten().tolist()
        for p in rng.sample(cells, min(int(wanted[i].sum()), len(cells))):
            control[i,p] = True
    return {**regions, **masks, "selected_tokens": wanted, "other_tokens": control}


class Heads:
    def __init__(self, model):
        self.model = model
        self.heads = model.config.num_attention_heads
        self.width = model.model.layers[FIRST].self_attn.head_dim

    def run(self, args, core, masks, *, capture=(), get=(), edits=(), patches=(), seed=0):
        cache = {}
        rng = torch.Generator(device=self.model.device).manual_seed(seed)
        with ExitStack() as hooks:
            for layer, where, members, target, mode in patches:
                if not where.any().item():
                    continue
                selector = torch.zeros(self.heads, device=self.model.device,dtype=torch.bool)
                selector[list(members)] = True
                loc = where[:,:,None] & selector[None,None,:]

                def patch(_module, parts, loc=loc, target=target, mode=mode):
                    raw = parts[0].reshape(*parts[0].shape[:2],self.heads,self.width)
                    x = raw.clone()
                    edits = target[loc]
                    if mode == "noise":
                        original = raw[loc].float()
                        delta = edits.float()-original
                        point = unit_rows(delta)
                        randoms = torch.randn(delta.shape,generator=rng,device=delta.device)
                        perpendicular = unit_rows(randoms-(randoms*point).sum(-1,keepdim=True)*point)
                        edits = (original+perpendicular*delta.norm(dim=-1,keepdim=True)).to(raw.dtype)
                    x[loc] = edits
                    return (x.reshape_as(parts[0]),*parts[1:])

                component = self.model.model.layers[layer].self_attn.o_proj
                hooks.callback(component.register_forward_pre_hook(patch).remove)
            for layer in get:
                def save(_module,parts,key=layer):
                    v=parts[0]
                    cache[key]=v.reshape(*v.shape[:2],self.heads,self.width).clone()
                component = self.model.model.layers[layer].self_attn.o_proj
                hooks.callback(component.register_forward_pre_hook(save).remove)
            scores, states = forward(self.model,args,core,masks,capture=capture,edits=edits,seed=seed)
        return scores, states, cache


def refs(probe, args, net, mask, batch, reader=None, *, endpoint=False):
    taps = [(FIRST, "resid"), (FIRST, "k"), (FIRST, "v")]
    layers = DOWNSTREAM if reader == "scan" else (() if reader is None else (reader,))
    taps += [(l,p) for l in layers for p in ("k","v")]
    if endpoint:
        taps.append((LAST, "resid"))
    native, states, _ = probe.run(args,net,mask,capture=taps)
    mirror=torch.arange(len(batch),device=probe.model.device)^1
    cue=((FIRST,"resid"),"cue",states[FIRST,"resid"][mirror],"replace")
    stop=[((FIRST,p),"cue",states[FIRST,p],"replace") for p in ("k","v")]
    return native,states,[cue],stop


def kv(states,layer,zone):
    return [((layer,p),zone,states[layer,p],"replace") for p in ("k","v")]


def head_patch(layer, mask, heads, source, mode="replace"):
    return (layer,mask,heads,source,mode)


def screen(answers, rows, ante="cue", candidates=None):
    correct=eligible(rows,answers)
    ranking=[{"candidate":k,"suppression":average_gap(answers[ante],answers[k],correct)}
             for k in candidates]
    return sorted(ranking,key=lambda x:x["suppression"],reverse=True)


@torch.inference_mode()
def discovery(model,tokenizer,rows,cfg,stage,plan):
    probe=Heads(model)
    network=modules(model)
    labels=list(single_token_ids(tokenizer,LABELS))
    all_heads=tuple(range(probe.heads))
    results=defaultdict(list)
    energies=defaultdict(list)
    for i,(batch,args,indices) in enumerate(batches(model,tokenizer,rows,cfg["batch_size"])):
        masks=masks_for(batch,args,indices,plan.get("tokens",()),cfg["seed"]+i)
        reader="scan" if stage=="reader_layer" else plan.get("reader")
        native,states,seed,stop=refs(probe,args,network,masks,batch,reader)
        source,_,on=probe.run(args,network,masks,get=(FIRST,) if stage in ("writer_heads","writer_tokens") else
                              ((reader,) if stage=="reader_heads" else ()),edits=seed)
        results["native"].extend(read(native,labels,batch))
        results["cue"].extend(read(source,labels,batch))
        targets={}
        dest=seed
        if stage in ("writer_heads","writer_tokens"):
            _,_,off=probe.run(args,network,masks,get=(FIRST,),edits=[*seed,*stop])
            if stage=="writer_heads":
                targets={str(h):[head_patch(FIRST,masks["query"],(h,),off[FIRST])] for h in all_heads}
            else:
                candidates=[k for k in masks if k not in ("cue","between","query","last","all","selected_tokens","other_tokens")]
                w=plan["writer_heads"]
                delta=on[FIRST][:,:,list(w)].float()-off[FIRST][:,:,list(w)].float()
                for k in candidates:
                    energies[k].extend(delta[masks[k]].square().sum(dim=(-1,-2)).tolist())
                targets={tag:[head_patch(FIRST,masks[tag],w,off[FIRST])]
                         for tag in plan.get("token_candidates",()) if tag in masks}
                for tag in set(plan.get("token_candidates",())) - set(targets):
                    targets[tag]=[]
        elif stage=="reader_heads":
            down=kv(states,reader,"selected_tokens")
            _,_,off=probe.run(args,network,masks,get=(reader,),edits=[*seed,*down])
            targets={str(h):[head_patch(reader,masks["last"],(h,),off[reader])] for h in all_heads}
        if stage=="reader_layer":
            for l in DOWNSTREAM:
                out,_,_=probe.run(args,network,masks,edits=[*seed,*kv(states,l,"selected_tokens")])
                results[str(l)].extend(read(out,labels,batch))
        else:
            for name,patches in targets.items():
                out,_,_=probe.run(args,network,masks,edits=dest,patches=patches)
                results[name].extend(read(out,labels,batch))
    return dict(results),energies


def choose_plan(model,tokenizer,rows,cfg):
    plan={}
    r,_=discovery(model,tokenizer,rows,cfg,"writer_heads",plan)
    writers=screen(r,rows,candidates=[k for k in r if k not in ("native","cue")])
    plan["writer_heads"]=[int(x["candidate"]) for x in writers[:cfg["head_count"]]]
    _,energy=discovery(model,tokenizer,rows,cfg,"writer_tokens",plan)
    ordered=sorted(energy,key=lambda x:sum(energy[x])/len(energy[x]),reverse=True)
    plan["token_candidates"]=ordered[:cfg["screen_tokens"]]
    r,_=discovery(model,tokenizer,rows,cfg,"writer_tokens",plan)
    positions=screen(r,rows,candidates=plan["token_candidates"])
    plan["tokens"]=[x["candidate"] for x in positions[:cfg["token_count"]]]
    r,_=discovery(model,tokenizer,rows,cfg,"reader_layer",plan)
    readers=screen(r,rows,candidates=[str(x) for x in DOWNSTREAM])
    plan["reader"]=int(readers[0]["candidate"])
    r,_=discovery(model,tokenizer,rows,cfg,"reader_heads",plan)
    receiving=screen(r,rows,candidates=[k for k in r if k not in ("native","cue")])
    plan["reader_heads"]=[int(x["candidate"]) for x in receiving[:cfg["head_count"]]]
    return plan,{"writer_heads":writers,"positions":positions,"reader_layers":readers,"reader_heads":receiving}


@torch.inference_mode()
def confirm(model,tokenizer,rows,cfg,plan):
    probe=Heads(model)
    network=modules(model)
    labels=list(single_token_ids(tokenizer,LABELS))
    layer=plan["reader"]
    writers=tuple(plan["writer_heads"])
    readers=tuple(plan["reader_heads"])
    all_heads=tuple(range(probe.heads))
    endpoint=((LAST,"resid"),)
    results=defaultdict(list)
    recovered=defaultdict(list)
    for j,(batch,args,indices) in enumerate(batches(model,tokenizer,rows,cfg["batch_size"])):
        masks=masks_for(batch,args,indices,plan["tokens"],cfg["seed"]+j)
        wanted=masks["selected_tokens"]
        native,states,seed,src_stop=refs(probe,args,network,masks,batch,layer,endpoint=True)
        altered,x,live=probe.run(args,network,masks,get=(FIRST,layer),capture=endpoint,edits=seed)
        stopped,stopstate,off=probe.run(args,network,masks,get=(FIRST,),capture=endpoint,edits=[*seed,*src_stop])
        downstream=kv(states,layer,"selected_tokens")
        blocked,z,dropped=probe.run(args,network,masks,get=(layer,),capture=endpoint,edits=[*seed,*downstream])
        cross=head_patch(FIRST,wanted,writers,live[FIRST])
        chain,st,relay=probe.run(args,network,masks,get=(layer,),capture=endpoint,edits=[*seed,*src_stop],patches=[cross])
        baselines={"native":(native,states),"cue_14":(altered,x),"source_blocked":(stopped,stopstate),
                   "reader_kv_blocked":(blocked,z),"chain_writer_restored":(chain,st)}
        branches={
            "writer_heads_blocked":(seed,[head_patch(FIRST,masks["query"],writers,off[FIRST])]),
            "writer_heads_restored":([*seed,*src_stop],[head_patch(FIRST,masks["query"],writers,live[FIRST])]),
            "writer_tokens_blocked":(seed,[head_patch(FIRST,wanted,all_heads,off[FIRST])]),
            "writer_tokens_restored":([*seed,*src_stop],[head_patch(FIRST,wanted,all_heads,live[FIRST])]),
            "writer_intersection_blocked":(seed,[head_patch(FIRST,wanted,writers,off[FIRST])]),
            "writer_noise":([*seed,*src_stop],[head_patch(FIRST,wanted,writers,live[FIRST],"noise")]),
            "writer_whole_control":([*seed,*src_stop],[head_patch(FIRST,masks["all"],all_heads,live[FIRST])]),
            "reader_other_tokens":([*seed,*kv(states,layer,"other_tokens")],[]),
            "reader_query_all":([*seed,*kv(states,layer,"query")],[]),
            "reader_heads_blocked":(seed,[head_patch(layer,masks["last"],readers,dropped[layer])]),
            "reader_heads_restored":([*seed,*downstream],[head_patch(layer,masks["last"],readers,live[layer])]),
            "reader_noise":([*seed,*downstream],[head_patch(layer,masks["last"],readers,live[layer],"noise")]),
            "chain_reader_blocked":([*seed,*src_stop,*downstream],[cross]),
            "chain_reader_restored":([*seed,*src_stop,*downstream],
                                    [cross,head_patch(layer,masks["last"],readers,relay[layer])]),
        }
        zmask=masks["last"]
        n=states[endpoint[0]][zmask].float()
        d=x[endpoint[0]][zmask].float()-n
        denom=d.square().sum(-1).clamp_min(1e-8)
        for name,(edits,patches) in branches.items():
            q,h,_=probe.run(args,network,masks,capture=endpoint,edits=edits,patches=patches,seed=cfg["seed"]+j)
            baselines[name]=(q,h)
        for name,(logits,h) in baselines.items():
            results[name].extend(read(logits,labels,batch))
            dz=h[endpoint[0]][zmask].float()-n
            recovered[name].extend(((dz*d).sum(-1)/denom).tolist())
    if results["writer_whole_control"]!=results["cue_14"]:
        raise ValueError("whole-head restore does not reproduce the cue transplant")
    picks=eligible(rows,results)
    stats,_=summarize(rows,results,(),cfg)
    return {"baseline":native_counts(rows,results["native"]),"summary":stats,
            "fraction_of_21_effect":{k:statistics.mean(v[i] for i in picks) for k,v in recovered.items()},
            "branches":dict(results)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path("configs/jspace_role_heads.yaml"))
    args=p.parse_args()
    if args.out.exists() or args.model_dir.name!=LARGER_REVISION:
        p.error("use the frozen Qwen snapshot and a new result path")
    cfg=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    tokenizer,model=load_frozen_model(args.model_dir)
    dev,dev_words=label_positions(tokenizer,items(tokenizer,cfg,"validation"))
    holdout,words=label_positions(tokenizer,items(tokenizer,cfg,"test"))
    plan,ranking=choose_plan(model,tokenizer,dev,cfg)
    print(f"Frozen discovery plan: {plan}",flush=True)
    results=confirm(model,tokenizer,holdout,cfg,plan)
    write_report(args.out,{"model":"Qwen/Qwen3-1.7B","revision":LARGER_REVISION,**execution_metadata(model),
                           "config":cfg,"plan":plan,"discovery":ranking,"development_tokens":dev_words,
                           "heldout_tokens":words,"test":holdout,**results,
                           "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


if __name__=="__main__":
    main()
