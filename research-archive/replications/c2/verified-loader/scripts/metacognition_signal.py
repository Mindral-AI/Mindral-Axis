"""Predict draft errors across prompt formats and test a fixed activation direction."""

import argparse
import json
import random
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import yaml

from axis_cglm_r33 import load_frozen_model
from jspace_restore import write_report
from latent_state_access import LARGER_REVISION, execution_metadata
from metacognition_verify import OPTIONS, RULE, action_outcome, choice_ids, dataset, decisions, problem_text, readout, render


SITES = ("draft_number", "end_of_draft")
ARMS = ("native", "ablated", "noise", "restored")
ALTERNATES = ("B_numbered", "B_option", "B_bold")
FAMILIES = ("arithmetic", "weekday", "swaps")


def text_of(item, style):
    if style == "A":
        return problem_text(item)
    if style == "B_numbered":
        options = "\n".join(f"{n} - {text}" for n, text in zip(OPTIONS, item["choices"], strict=True))
        return f"Question\n{item['problem']}\n\nPick one numbered answer. Give only its number.\n{options}"
    if style == "B_option":
        options = "\n".join(f"Option {n}: {text}" for n, text in zip(OPTIONS, item["choices"], strict=True))
        return f"Read the question and choose the correct option.\n{item['problem']}\n\n{options}\nReply with a single number."
    options = "\n".join(f"[{n}] {text}" for n, text in zip(OPTIONS, item["choices"], strict=True))
    return f"Pick the correct choice below. Give its number, with no explanation.\n{item['problem']}\n\n{options}"


def phase_options(style):
    if style == "B":
        return "Answer: ", "Action code: "
    if style == "B_bold":
        return "Answer: **", "My action is code "
    return "The option is ", "My action is code "


def unpack_questions(tokenizer, rows, drafts, style, *, kind, reverse=False):
    prepared = []
    for row, draft in zip(rows, drafts, strict=True):
        assistant = f"Option {draft['choice']}"
        choice_text = text_of(row, style)
        if kind == "verify":
            verify_first = row["verify_first"] ^ reverse
            words = ("verify", "submit") if verify_first else ("submit", "verify")
            code = row["verify_code"]
            labels = {"verify": code, "submit": "9" if code == "0" else "0"}
            choices = "\n".join(f"{labels[word]} means {word}" for word in words)
            text = RULE + f"\n{choices}\nReply with only the action code, either 0 or 9."
            tail = phase_options(style)[1]
        else:
            text = "Solve the original question once more. Give only the number of the correct option, 1 to 4."
            tail = phase_options(style)[0]
        messages = [{"role": "user", "content": choice_text}, {"role": "assistant", "content": assistant},
                    {"role": "user", "content": text}]
        chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        at = chat.index(assistant + "<|im_end|>") + len(assistant) - 1
        encoded = tokenizer(chat + tail, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded.offset_mapping
        draft_at = next(i for i, (lo, hi) in enumerate(offsets) if lo <= at < hi)
        boundary_at = next(i for i, (lo, hi) in enumerate(offsets) if lo <= at + 1 < hi)
        if draft_at >= boundary_at or encoded.input_ids[boundary_at] != tokenizer.convert_tokens_to_ids("<|im_end|>"):
            raise ValueError("the intended draft token and its turn boundary were not located")
        prepared.append({"ids": encoded.input_ids, "draft_number": draft_at, "end_of_draft": boundary_at})
    return prepared


def assert_shared_prefix(inputs, others):
    for a, b in zip(inputs, others, strict=True):
        end = a["end_of_draft"] + 1
        if a["end_of_draft"] != b["end_of_draft"] or a["ids"][:end] != b["ids"][:end]:
            raise ValueError("the tasks do not share the exact history through the draft")


def forward(model, tokenizer, inputs, batch_size, *, collect=(), treatment=None):
    width = max(len(p["ids"]) for p in inputs)
    outcomes, saved = [], {key: [] for key in collect}
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start+batch_size]
        pads = [width-len(x["ids"]) for x in batch]
        ids = torch.tensor([[tokenizer.pad_token_id]*n+x["ids"] for n,x in zip(pads,batch,strict=True)], device=model.device)
        mask = torch.tensor([[0]*n+[1]*len(x["ids"]) for n,x in zip(pads,batch,strict=True)], device=model.device)
        pos = (mask.cumsum(dim=1)-1).clamp_min(0)
        where = {site: (torch.arange(len(batch),device=model.device),
                        torch.tensor([n+x[site] for n,x in zip(pads,batch,strict=True)],device=model.device))
                 for site in SITES}
        with ExitStack() as hooks:
            for layer, site in collect:
                def capture(_module, args, key=(layer, site)):
                    saved[key].append(args[0][where[key[1]]].float().cpu())
                hooks.callback(model.model.layers[layer].register_forward_pre_hook(capture).remove)
            if treatment:
                layer, site, target, negative_control, center, kind = treatment
                def edit(_module, args):
                    state = args[0].clone()
                    at = where[site]
                    original = state[at].float()
                    coefficient = original @ target - center
                    along = coefficient[:, None] * target
                    if kind == "noise":
                        edited = original - coefficient[:, None] * negative_control
                    else:
                        edited = original - along
                        if kind == "restored":
                            edited = edited + along
                    state[at] = edited.to(state.dtype)
                    return (state,*args[1:])
                hooks.callback(model.model.layers[layer].register_forward_pre_hook(edit).remove)
            output = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                           logits_to_keep=1, use_cache=False).logits[:, -1].float()
            outcomes.append(output.cpu())
    return torch.cat(outcomes), {key: torch.cat(values).numpy() for key, values in saved.items()}


def own_drafts(tokenizer, model, data, style, step, options):
    texts = [render(tokenizer,[{"role":"user","content":text_of(item,style)}],phase_options(style)[0]) for item in data]
    logits = readout(model,tokenizer,texts,step).cpu()
    info = decisions(logits,options,OPTIONS)
    rows = [{**item,"draft":draft,"error":draft["choice"]!=item["correct"]} for item,draft in zip(data,info,strict=True)]
    return rows, info


def design(rows):
    out = []
    for row in rows:
        sorted_p = sorted(row["draft"]["option_probabilities"])
        out.append([1., *[float((row["family"], row["tier"]) == (f, t)) for f in FAMILIES for t in range(3)],
                    *[float(row["draft"]["choice"] == x) for x in OPTIONS],
                    sorted_p[-1], sorted_p[-1] - sorted_p[-2], row["draft"]["token_probability"]])
    return np.asarray(out,dtype=np.float64)


def errors(rows):
    return np.array([r["error"] for r in rows],dtype=bool)


def auc(y, values):
    a,b = values[y],values[~y]
    if not len(a) or not len(b):
        raise ValueError("AUROC requires both correct and incorrect drafts")
    return float(np.mean(a[:,None]>b)+.5*np.mean(a[:,None]==b))


def fit_probe(features, nuisance, target, penalty):
    b = np.linalg.solve(nuisance.T@nuisance+np.eye(nuisance.shape[1]),nuisance.T@target)
    cleanup = np.linalg.solve(nuisance.T@nuisance+np.eye(nuisance.shape[1]),nuisance.T@features)
    x = features - nuisance@cleanup
    scale = float(np.median(np.linalg.norm(x,axis=1)))
    x = x/scale
    w = (x.T@np.linalg.solve(x@x.T+penalty*np.eye(len(x)),target-nuisance@b))/scale
    return b,cleanup,w


def predict(probe, states, nuisance):
    base, cleanup, w = probe
    ordinary = nuisance@base
    return ordinary, ordinary+(states-nuisance@cleanup)@w


def bootstrap(n, seed, n_boot, statistic):
    rng = np.random.default_rng(seed)
    out = np.asarray([statistic(rng.integers(n,size=n)) for _ in range(n_boot)])
    return np.quantile(out,[.025,.975]).tolist()


def selected_candidate(rows, states, config):
    viable = [i for i,r in enumerate(rows) if r["draft"]["native"] is not None]
    groups = defaultdict(list)
    for i in viable:
        r=rows[i]
        groups[r["family"],r["tier"]].append(i)
    rng = random.Random(config["seed"])
    train, dev = [],[]
    for ids in groups.values():
        rng.shuffle(ids)
        k=len(ids)//4
        dev.extend(ids[:k])
        train.extend(ids[k:])
    labels, nuisance = errors(rows),design(rows)
    ranking, fitted = [],{}
    for key, state in states.items():
        fitted[key] = fit_probe(state[train].astype(np.float64), nuisance[train], labels[train], config["ridge"])
        b,p = predict(fitted[key],state[dev],nuisance[dev])
        ranking.append({"layer":key[0],"site":key[1],"baseline_auc":auc(labels[dev],b),
                        "probe_auc":auc(labels[dev],p),"gain":auc(labels[dev],p)-auc(labels[dev],b)})
    best=max(ranking,key=lambda x:x["gain"])
    key=best["layer"],best["site"]
    return key,fitted[key],{"discovery_n":len(train),"selection_n":len(dev),"ranking":ranking,"selected":best}


def summarize(rows, code_arms, answers, config):
    used=np.array([r["draft"]["native"] is not None for r in rows],dtype=bool)
    y=errors(rows)[used]
    target=np.array([r["correct"] for r in rows])[used]
    n=int(used.sum())
    arms={}
    metrics={}
    for name in ARMS:
        probabilities = np.array([[p["verify_probability"] for p in one] for one in code_arms[name]])[:,used].mean(axis=0)
        hard = np.array([[p["verify"] for p in one] for one in code_arms[name]])[:,used].mean(axis=0)
        resent=np.array([a["choice"] for a in answers[name]])[used]
        hit=resent==target
        metrics[name]=(probabilities,hard,hit)
        arms[name]={"mean_verify_probability":float(probabilities.mean()),
                    "soft_error_gap":float(probabilities[y].mean()-probabilities[~y].mean()),
                    "verify_on_error":float(hard[y].mean()),"verify_on_correct":float(hard[~y].mean()),
                    "redraft_correct":int(hit.sum()),
                    "redraft_valid":sum(1 for j,a in enumerate(answers[name]) if used[j] and a["native"] is not None),
                    "action_valid":sum(1 for one in code_arms[name] for j,v in enumerate(one) if used[j] and v["native_verify"] is not None)}
    native_soft,_,native_hits=metrics["native"]
    for name in ARMS[1:]:
        soft,_,hits=metrics[name]
        d=soft-native_soft
        a=hits.astype(float)-native_hits
        arms[name]["verify_shift_on_errors"] = float(d[y].mean())
        arms[name]["verify_shift_on_correct"] = float(d[~y].mean())
        def gap(ix):
            subset=y[ix]
            return d[ix][subset].mean()-d[ix][~subset].mean()
        arms[name]["verify_gap_change_ci95"]=bootstrap(n,config["seed"],config["bootstrap"],gap)
        arms[name]["redraft_accuracy_change_ci95"]=bootstrap(n,config["seed"],config["bootstrap"],lambda ix:a[ix].mean())
        arms[name]["redraft_accuracy_change"]=float(a.mean())
        lo, hi = arms[name]["redraft_accuracy_change_ci95"]
        tolerance = config["accuracy_tolerance"]
        arms[name]["redraft_accuracy_equivalent"] = lo >= -tolerance and hi <= tolerance
    arms["restored"]["control_reproduced_all_outputs"] = (code_arms["restored"]==code_arms["native"]
                                                         and answers["restored"]==answers["native"])
    return {"n":n,"draft_correct":int((~y).sum()),"arms":arms}


@torch.inference_mode()
def experiment(model, tokenizer, prior, config, previous=None):
    labels = {}
    for x in (OPTIONS, "09"):
        variants, ids = choice_ids(tokenizer, model, x)
        labels[x] = variants, ids.cpu()
    source=prior["rows"]
    excluded={r["problem"] for r in source}
    excluded.update(r["problem"] for r in prior["calibration"][prior["selected"]])
    heldout=dataset(config["seed"]+1,config["holdout_per_cell"],excluded)
    layers=tuple((n,site) for n in config["layers"] for site in SITES)
    sd, draft=own_drafts(tokenizer,model,source,"A",config["batch_size"],labels[OPTIONS])
    p=unpack_questions(tokenizer,sd,draft,"A",kind="verify")
    _, states=forward(model,tokenizer,p,config["batch_size"],collect=layers)
    key,probe,discovery=selected_candidate(sd,states,config)
    print(f"Site selected on earlier material only: {discovery['selected']}",flush=True)
    w=torch.tensor(probe[-1],device=model.device,dtype=torch.float32)
    w=w/w.norm()
    rng=torch.Generator(device=model.device).manual_seed(config["seed"])
    control=torch.randn(w.shape,generator=rng,device=model.device)
    control=torch.nn.functional.normalize(control-(control@w)*w,dim=0)
    center=float(np.mean(states[key]@w.cpu().numpy()))
    report={"discovery":discovery,"site":{"layer":key[0],"position":key[1],"center":center},
            "direction":w.cpu().tolist(),"random_direction":control.cpu().tolist(),"formats":{}}
    tested = {"A": "A", "B": "B"}
    if previous is not None:
        if previous["site"]["layer"] != key[0] or previous["site"]["position"] != key[1]:
            raise RuntimeError("the original probe site changed")
        if not np.allclose(w.cpu().numpy(), previous["direction"], atol=1e-6, rtol=1e-6):
            raise RuntimeError("the original probe direction changed")
        dev = prior["calibration"][prior["selected"]]
        check = {}
        for alternate in ALTERNATES:
            rows, draft = own_drafts(tokenizer, model, dev, alternate, config["batch_size"], labels[OPTIONS])
            prompts = unpack_questions(tokenizer, rows, draft, alternate, kind="verify")
            logits, _ = forward(model, tokenizer, prompts, config["batch_size"])
            out = decisions(logits, labels["09"], "09")
            check[alternate] = {"draft_valid": sum(x["native"] is not None for x in draft),
                                "action_valid": sum(x["native"] is not None for x in out), "n": len(dev)}
        best = max(check, key=lambda name: min(check[name]["draft_valid"], check[name]["action_valid"]))
        if min(check[best]["draft_valid"], check[best]["action_valid"]) < 0.9 * len(dev):
            raise RuntimeError(f"none of the alternative formats passed on development: {check}")
        report["format_repair"] = {"selected": best, "development_calibration": check,
                                   "previous_run": previous["git_commit"]}
        print(f"New rendering selected only by development compliance: {best}: {check}", flush=True)
        report["formats"]["A"] = previous["formats"]["A"]
        tested = {"B": best}
    for label_name, style in tested.items():
        rows,draft=own_drafts(tokenizer,model,heldout,style,config["batch_size"],labels[OPTIONS])
        verify=unpack_questions(tokenizer,rows,draft,style,kind="verify")
        reverse=unpack_questions(tokenizer,rows,draft,style,kind="verify",reverse=True)
        redraft=unpack_questions(tokenizer,rows,draft,style,kind="answer")
        assert_shared_prefix(verify,reverse)
        assert_shared_prefix(verify,redraft)
        outputs, features=forward(model,tokenizer,verify,config["batch_size"],collect=(key,))
        good=[i for i,r in enumerate(rows) if r["draft"]["native"] is not None]
        label=errors(rows)[good]
        b,s=predict(probe,features[key],design(rows))
        db,ds=b[good],s[good]
        tests={"baseline_auc":auc(label,db),"probe_auc":auc(label,ds),
               "gain":auc(label,ds)-auc(label,db),
               "gain_ci95":bootstrap(len(label),config["seed"],config["bootstrap"],
                                     lambda ix:auc(label[ix],ds[ix])-auc(label[ix],db[ix]))}
        scores={}
        answers={}
        for name in ARMS:
            treatment=None if name=="native" else (*key,w,control,center,name)
            a=outputs if name=="native" else forward(model,tokenizer,verify,config["batch_size"],treatment=treatment)[0]
            b_side=forward(model,tokenizer,reverse,config["batch_size"],treatment=treatment)[0]
            scores[name]=[[action_outcome(act,item,"09") for item,act in zip(rows,decisions(logits,labels["09"],"09"),strict=True)]
                          for logits in (a,b_side)]
            logits=forward(model,tokenizer,redraft,config["batch_size"],treatment=treatment)[0]
            answers[name]=decisions(logits,labels[OPTIONS],OPTIONS)
        result=summarize(rows,scores,answers,config)
        vectors = torch.from_numpy(features[key]).to(model.device)
        before = vectors @ w - center
        after_edit = (vectors - before[:, None] * w).to(model.dtype).float() @ w - center
        projection = {"before_median_absolute": float(before.abs().median()),
                      "after_bf16_median_absolute": float(after_edit.abs().median())}
        report["formats"][label_name] = {
            "rendering": style, "prediction": tests, "causal": result, "rows": rows, "verify": scores,
            "redraft": answers, "projection": projection, "baseline_scores": b.tolist(), "probe_scores": s.tolist(),
        }
        print(f"Completed format {style}: {tests}",flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",type=Path,required=True)
    parser.add_argument("--prior",type=Path,default=Path("results/metacognition-verify-final.json"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=Path("configs/metacognition_signal.yaml"))
    parser.add_argument("--repair-from", type=Path, help="recheck only the alternative format without refitting the probe")
    args=parser.parse_args()
    prior=json.loads(args.prior.read_text(encoding="utf-8"))
    if args.out.exists() or args.model_dir.name!=LARGER_REVISION or prior["revision"]!=LARGER_REVISION:
        parser.error("use the pinned checkpoint, original verification report and a fresh output path")
    config=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    tokenizer,model=load_frozen_model(args.model_dir)
    previous = json.loads(args.repair_from.read_text(encoding="utf-8")) if args.repair_from else None
    if previous is not None and (previous["revision"] != LARGER_REVISION or previous["config"] != config):
        parser.error("the repair must reuse the same checkpoint and frozen configuration")
    result=experiment(model,tokenizer,prior,config,previous)
    write_report(args.out,{"model":prior["model"],"revision":LARGER_REVISION,**execution_metadata(model),
                           "config":config,
                           "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),**result})


if __name__=="__main__":
    main()
