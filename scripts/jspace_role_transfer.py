"""J-lens and causal tests of a selected record before the output is specified."""

import argparse
import random
import statistics
import subprocess
from contextlib import ExitStack
from pathlib import Path

import torch
import yaml

from axis_cglm_r33 import load_frozen_model
from introspection_c01 import encode, tensors
from jspace_pilot import CALIBRATION, LAYERS, lens_rows, render as render_text, single_token_ids, sparse_projection, unit_rows
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata


FIELDS = ("animal", "colour", "number", "seal")
LABELS = "1234"
ARMS = ("axis", "random", "remainder", "full", "sham")
WORDS = (" first", " second", " upper", " lower", " left", " right", " earlier", " later",
         " record", " active", " choose", " select")
TRAIN = (
    ("Use the first record for the question.", "Use the second record for the question."),
    ("Treat the first record as active.", "Treat the second record as active."),
)
TEST = (
    ("The upper entry is the active record.", "The lower entry is the active record."),
    ("Take the information from the top record.", "Take the information from the bottom record."),
)
BANKS = (
    (("cat", "dog", "duck", "rabbit", "horse", "fox"), ("red", "blue", "green", "black", "pink", "gold"),
     ("one", "two", "three", "four", "five", "six"), ("circle", "square", "star", "triangle")),
    (("goat", "sheep", "tiger", "lion", "whale", "mouse"), ("white", "brown", "orange", "violet", "silver", "yellow"),
     ("seven", "eight", "nine", "ten", "eleven", "twelve"), ("diamond", "cross", "heart", "oval")),
)


def make_pairs(n, seed, split):
    rng = random.Random(seed)
    forms, banks = (TRAIN, BANKS[0]) if split == "train" else (TEST, BANKS[1])
    pairs = []
    for i in range(n):
        shuffled = [rng.sample(bank, 4) for bank in banks]
        records = [[values[j] for values in shuffled[:3]] for j in (0, 1)]
        tasks = []
        for field, values in zip(FIELDS, shuffled, strict=True):
            options = rng.sample(values, 4)
            tasks.append({"field": field, "options": options,
                          "answers": [LABELS[options.index(values[j if field != "seal" else 0])] for j in (0, 1)]})
        pairs.append({"id": i, "rule": forms[i % len(forms)], "records": records, "seal": shuffled[3][0], "tasks": tasks})
    return pairs


def prepared(tokenizer, pairs, *, early_only=False):
    output = []
    checks = {}
    for row in pairs:
        records = "\n".join(f"Record {i}: animal {items[0]}, colour {items[1]}, number {items[2]}."
                            for i, items in enumerate(row["records"], 1))
        tasks = row["tasks"][:1] if early_only else row["tasks"]
        for task in tasks:
            field = task["field"]
            question = "What is the shared seal?" if field == "seal" else f"What is the {field} of the active record?"
            options = "\n".join(f"{i}. {name}" for i, name in zip(LABELS, task["options"], strict=True))
            for role, instruction in enumerate(row["rule"]):
                prompt = (f"{instruction}\n{records}\nThe shared seal is {row['seal']}.\n"
                          "The records are ready. End.\n"
                          f"{question} Reply with just the option number.\n{options}")
                item = encode(tokenizer, prompt, "The option is ")
                prefix = item["ids"][:item["positions"][0]+1]
                key = row["id"], role
                if key in checks and prefix != checks[key]:
                    raise ValueError("the record marker contains information from the later question")
                checks[key] = prefix
                output.append({**item, "role": role, "task": field, "pair": row["id"],
                               "expected": task["answers"][role], "donor": task["answers"][1-role]})
            first, second = output[-2:]
            if (len(first["ids"]) != len(second["ids"]) or first["positions"] != second["positions"]
                    or sum(a != b for a, b in zip(first["ids"],second["ids"],strict=True)) != 1):
                raise ValueError("record-order counterfactuals must differ by exactly one aligned token")
    return output


def batches(model, tokenizer, rows, step):
    width = max(len(x["ids"]) for x in rows)
    for start in range(0,len(rows),step):
        batch = rows[start:start+step]
        args, early = tensors(model,batch,width,tokenizer.pad_token_id,[0]*len(batch))
        late = (early[0],torch.full_like(early[1], width-1))
        yield batch,args,{"early":early,"late":late}


def forward(model, args, indices, *, capture=(), edit=None):
    states={}
    with ExitStack() as stack:
        for layer,site in capture:
            def save(_module, parts, key=(layer,site)):
                states[key]=parts[0][indices[key[1]]].float().clone()
            stack.callback(model.model.layers[layer].register_forward_pre_hook(save).remove)
        if edit is not None:
            (layer,site), delta = edit

            def patch(_module, parts):
                values=parts[0].clone()
                at=indices[site]
                values[at]=(values[at].float()+delta).to(values.dtype)
                return (values,*parts[1:])

            stack.callback(model.model.layers[layer].register_forward_pre_hook(patch).remove)
        logits=model(**args).logits[:, -1, :].float()
    return logits,states


@torch.inference_mode()
def axes(model, tokenizer, rows, sites, config):
    examples={key:[] for key in sites}
    for _,args,indices in batches(model,tokenizer,rows,config["batch_size"]):
        _,states=forward(model,args,indices,capture=sites)
        for key,state in states.items():
            examples[key].append(state)
    res={}
    for key, values in examples.items():
        combined=torch.cat(values)
        direction=unit_rows((combined[1::2]-combined[::2]).mean(dim=0))
        res[key]=(direction,combined.mean(dim=0)@direction)
    return res


def project_axis(direction,basis):
    pos,_, pos_used=sparse_projection(direction.cpu(),basis)
    neg,_, neg_used=sparse_projection(-direction.cpu(),basis)
    approx=(pos-neg)/2
    explained=1-float((direction.cpu()-approx).square().sum())
    return {"explained":explained,"positive_atoms":pos_used,"negative_atoms":neg_used,
            "direction": unit_rows(approx).to(direction.device)}


def dictionaries(model,tokenizer,config, learned):
    word_ids=single_token_ids(tokenizer,WORDS)
    unembed=model.lm_head.weight[list(word_ids)].detach()
    samples=[]
    with torch.enable_grad():
        for prompt in CALIBRATION[:config["jacobian_prompts"]]:
            ids=render_text(tokenizer,prompt).to(model.device)
            rows=lens_rows(model,ids,unembed)[LAYERS.index(14)].float().cpu()
            samples.append(rows)
    jacob=torch.stack(samples).mean(dim=0)
    base=unembed.float().cpu()
    rng=torch.Generator().manual_seed(config["seed"])
    result={}
    for key in ((14,"early"),(14,"late")):
        axis=learned[key][0]
        projects={k:project_axis(axis,d) for k,d in (("j_lens",jacob),("unembedding",base))}
        nulls=[project_axis(axis,torch.randn(base.shape,generator=rng))["explained"] for _ in range(16)]
        result[key]={"projects":projects,"random_reconstruction":nulls}
    return result


def read(logits, ids, rows):
    labels=logits[:,ids]
    out=[]
    for i, row in enumerate(rows):
        true=LABELS.index(row["expected"])
        donor=LABELS.index(row["donor"])
        out.append({"pick":LABELS[int(labels[i].argmax())],
                    "native":ids.index(int(logits[i].argmax())) if int(logits[i].argmax()) in ids else None,
                    "toward_donor":float(labels[i,donor]-labels[i,true]),"logits":labels[i].tolist()})
    return out


def summary(rows, baseline, edited):
    result={}
    for field in FIELDS:
        inds=[i for i,r in enumerate(rows) if r["task"]==field and baseline[i]["pick"]==r["expected"]]
        shifts=[edited[i]["toward_donor"]-baseline[i]["toward_donor"] for i in inds]
        result[field]={"n_native_correct":len(inds),
                       "kept":sum(edited[i]["pick"]==rows[i]["expected"] for i in inds),
                       "donor_wins":sum(edited[i]["pick"]==rows[i]["donor"] for i in inds) if field!="seal" else None,
                       "mean_margin_shift":statistics.mean(shifts) if shifts and field!="seal" else None}
    return result


@torch.inference_mode()
def collect_baseline(model,tokenizer,rows,sites,ids,config):
    out=[]
    cached=[]
    for batch,args,indices in batches(model,tokenizer,rows,config["batch_size"]):
        logits,states=forward(model,args,indices,capture=sites)
        out.extend(read(logits,ids,batch))
        cached.append(states)
    return out,cached


@torch.inference_mode()
def transfer(model, tokenizer, rows, baseline,cached,learned,js,ids,config):
    arms={key:{name:[] for name in (*ARMS,*js.get(key,{}).get("projects",{}))} for key in learned}
    rng=torch.Generator(device=model.device).manual_seed(config["seed"])
    native_probe={key:[] for key in learned}
    for (batch,args,indices),states in zip(batches(model,tokenizer,rows,config["batch_size"]),cached,strict=True):
        for key,(axis,center) in learned.items():
            h=states[key]
            native_probe[key].extend((h@axis-center).tolist())
            delta=h[torch.arange(len(h),device=model.device)^1]-h
            parallel=(delta@axis)[:,None]*axis
            amount=parallel.norm(dim=-1,keepdim=True)
            noise=torch.randn(parallel.shape,generator=rng,device=model.device)
            noise=unit_rows(noise-(noise@axis)[:,None]*axis)*amount
            edits={"axis":parallel,"random":noise,"remainder":delta-parallel,"full":delta,"sham":torch.zeros_like(delta)}
            for name,d in js.get(key,{}).get("projects",{}).items():
                vector=d["direction"]
                edits[name]=torch.sign(delta@vector)[:,None]*amount*vector
            for name,change in edits.items():
                logits,_=forward(model,args,indices,edit=(key,change))
                arms[key][name].extend(read(logits,ids,batch))
    out=[]
    for key,rs in arms.items():
        scores=native_probe[key]
        paired={field:sum(scores[i+1]>scores[i] for i in range(0,len(rows),2) if rows[i]["task"]==field)
                for field in FIELDS}
        out.append({"layer":key[0],"site":key[1],"probe_scores":scores,"probe_pair_wins":paired,
                    "probe_correct":sum((value>0)==bool(row["role"]) for value,row in zip(scores,rows,strict=True)),
                    "summary":{k:summary(rows,baseline,v) for k,v in rs.items()},"rows":rs})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path("configs/jspace_role_transfer.yaml"))
    args=p.parse_args()
    if args.out.exists() or args.model_dir.name!=LARGER_REVISION:
        p.error("use a new output path and the pinned Qwen checkpoint")
    config=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    tokenizer,model=load_frozen_model(args.model_dir)
    fit=prepared(tokenizer,make_pairs(config["fit_pairs"],config["seed"],"train"))
    heldout=prepared(tokenizer,make_pairs(config["test_pairs"],config["seed"]+1,"test"))
    sites=tuple((layer,site) for layer in config["layers"] for site in ("early","late"))
    ids=list(single_token_ids(tokenizer,LABELS))
    baseline,cache=collect_baseline(model,tokenizer,heldout,sites,ids,config)
    native={field:{"hits":sum(x["pick"]==r["expected"] for x,r in zip(baseline,heldout,strict=True) if r["task"]==field),
                   "n":sum(r["task"]==field for r in heldout),
                   "valid":sum(x["native"] is not None for x,r in zip(baseline,heldout,strict=True) if r["task"]==field)}
            for field in FIELDS}
    print(f"Held-out task competence: {native}",flush=True)
    result={"native":native,"baseline":baseline,"test":heldout,"effects":[],"jacobian":[]}
    if min(q["hits"]/q["n"] for q in native.values())>=config["competence_floor"]:
        learned=axes(model,tokenizer,fit,sites,config)
        js=dictionaries(model,tokenizer,config,learned)
        result["jacobian"]=[{"layer":key[0],"site":key[1],"tokens":WORDS,
                             "random_reconstruction":value["random_reconstruction"],
                             "projects":{name:{k:v for k,v in obj.items() if k!="direction"}
                                         for name,obj in value["projects"].items()}} for key,value in js.items()]
        print("J-lens dictionary estimated on separate neutral prompts",flush=True)
        result["effects"]=transfer(model,tokenizer,heldout,baseline,cache,learned,js,ids,config)
    write_report(args.out,{"model":"Qwen/Qwen3-1.7B","revision":LARGER_REVISION,**execution_metadata(model),"config":config,
                           "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),**result})


if __name__=="__main__":
    main()
