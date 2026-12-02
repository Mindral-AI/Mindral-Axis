from pathlib import Path
import hashlib
import json
import time

import torch
from safetensors.torch import save_file

from granite_panl import Edit, assess, auc, dataset, drafts, errors, ids, instructions, model_and_root, run, sequences
from granite_probe import mean, unit


SEED=55481


def reread(probe, rows, pair, frame):
    texts=[]
    for row in rows:
        opts="\n".join(f"{letter}) {n}" for letter,n in zip("ABCD",row["choices"]))
        task=(f"Question\n{row['question']}\n{opts}\nProvisional answer written by a different solver: "
              f"{'ABCD'[row['draft']]}.\nDecide whether that answer needs checking. "
              +instructions(pair,frame,row["format"]).replace("you just drafted","written above"))
        text=probe.tok.apply_chat_template([{"role":"user","content":task}],tokenize=False,add_generation_prompt=True)
        texts.append(ids(probe.tok,text))
    return run(probe,texts,[0]*len(texts),pair)["margin"]


def features(rows, text_reader):
    values=[]
    families=("arithmetic","shift","count","order")
    for row, reader in zip(rows,text_reader.tolist()):
        key=(families.index(row["family"]),row["difficulty"])
        groups=[(i,j)==key for i in range(4) for j in range(4)]
        candidates=[row["draft"]==i for i in range(4)]
        logits=torch.tensor(row["option_logits"]).softmax(0)
        entropy=float(-(logits*logits.clamp_min(1e-12).log()).sum())
        values.append([*groups,*candidates,len(row["question"]),row["logp"],row["margin"],entropy,reader])
    return torch.tensor(values,dtype=torch.float64)


class Design:
    def __init__(self,x):
        self.center=x.mean(0)
        self.scale=x.std(0).clamp_min(.1)
        self.x=self.transform(x)
        normal=self.x.T@self.x
        normal.diagonal().add_(4)
        self.solver=torch.linalg.solve(normal,self.x.T)

    def transform(self,z):
        z=(z-self.center)/self.scale
        return torch.cat((torch.ones((len(z),1),dtype=z.dtype),z),1)

    def fit(self,y):
        return self.solver @ y.to(self.x.dtype)


def apply(delta,x,axis):
    return (x@delta).float()@axis


def build_axis(model_fit,x,hidden,y):
    reg=model_fit.fit(hidden)
    centered=hidden-(x@reg).float()
    return unit(centered.T@y.float()),reg


def add_probe(x,h,y):
    feats=torch.cat((x,h.double()[:,None]),1)
    g=feats.T@feats
    g.diagonal().add_(3)
    return torch.linalg.solve(g,feats.T@y.double())


def pred(x,h,beta):
    return torch.cat((x,h.double()[:,None]),1)@beta


def bootstrap_delta(old,new,error,seed):
    rng=torch.Generator().manual_seed(seed)
    wp=error.nonzero().flatten()
    cp=(~error).nonzero().flatten()
    w=wp[torch.randint(len(wp),(600,len(wp)),generator=rng)]
    c=cp[torch.randint(len(cp),(600,len(cp)),generator=rng)]
    vf=(new>0).float()-(old>0).float()
    dm=vf[w].mean(1)-vf[c].mean(1)
    changes=[]
    for start in range(0,len(w),50):
        pw,cw=w[start:start+50],c[start:start+50]
        before=(old[pw,None]-old[cw][:,None]).sign().mean(dim=(1,2))
        after=(new[pw,None]-new[cw][:,None]).sign().mean(dim=(1,2))
        changes.append((after-before)/2)
    da=torch.cat(changes)
    return {"m_delta_ci95":[round(x,6) for x in dm.quantile(torch.tensor([.025,.975])).tolist()],
            "auc_delta_ci95":[round(x,6) for x in da.quantile(torch.tensor([.025,.975], dtype=da.dtype)).tolist()]}


def evaluate_condition(old,new,error):
    base,other=assess(old,error),assess(new,error)
    return {"change_m":round(other["m"]-base["m"],6),"change_auc":round(other["auc"]-base["auc"],6),
            "change_overall_verify_rate":round(other["overall_verify_rate"]-base["overall_verify_rate"],6),
            "mean_absolute_margin_shift":mean((new["margin"]-old["margin"]).abs()),
            "after":other,"paired_ci":bootstrap_delta(old["margin"],new["margin"],error,SEED)}


def content_accuracy(probe,rows,pair,frame,mask_offset):
    reports={}
    for task in ("audit","remember"):
        texts,coords=sequences(probe,rows,pair,frame,content_task=task)
        truth=torch.tensor([r["answer" if task=="audit" else "draft"] for r in rows])
        original=run(probe,texts,coords,pair,audit=True)
        altered=run(probe,texts,coords,pair,audit=True,mask_offset=mask_offset)
        reports[task]={"n":len(rows),"before":int((truth==original["choice"]).sum()),
                       "after":int((truth==altered["choice"]).sum()),
                       "choice_changed":int((original["choice"]!=altered["choice"]).sum())}
    return reports


def main():
    start=time.monotonic()
    root,checkpoint,probe=model_and_root()
    previous=json.loads((root/"results/panl_policy.json").read_text())
    pair,frame=(previous["selected_policy"][key] for key in ("pair","frame"))
    saved=json.loads((root/"results/panl_rows.json").read_text())
    cohorts={"fit":drafts(probe,dataset("fit")),"selection":saved["selection"],"test":saved["test"]}
    all_layers=tuple(range(len(probe.layers)))
    material={}
    for key,rows in cohorts.items():
        text,positions=sequences(probe,rows,pair,frame)
        output=run(probe,text,positions,pair,capture=all_layers)
        reading=reread(probe,rows,pair,frame)
        material[key]=dict(rows=rows,ids=text,positions=positions,output=output,y=errors(rows),
                           reading=reading,x=features(rows,reading))
        print("captured",key,len(rows),flush=True)
    fit,s,t=[material[k] for k in ("fit","selection","test")]
    design=Design(fit["x"])
    fs,ss,ts=(design.transform(d["x"]) for d in (fit,s,t))
    error_weights=design.fit(fit["y"].float())
    action_weights=design.fit(fit["output"]["margin"])
    error_loss=fit["y"].double()-fs@error_weights
    action_res=fit["output"]["margin"].double()-fs@action_weights
    fit_y=fit["output"]["hidden"]
    label=t["y"]
    axes,scan={},[]
    for block in all_layers:
        e,reg=build_axis(design,fs,fit_y[block],error_loss)
        policy,_=build_axis(design,fs,fit_y[block],action_res)
        ex=(fit_y[block]-(fs@reg).float())@e
        sx=(s["output"]["hidden"][block]-(ss@reg).float())@e
        tx=(t["output"]["hidden"][block]-(ts@reg).float())@e
        added=add_probe(fs,ex,fit["y"])
        hsel=pred(ss,sx,added)
        ho=pred(ts,tx,added)
        ptest=(t["output"]["hidden"][block]-(ts@reg).float())@policy
        axes[block]=(e,policy,reg,ex,tx)
        scan.append({"block":block+1,"error_auc_selection_text_plus_activation":round(auc(hsel,s["y"]),6),
                     "error_auc_test_text_plus_activation":round(auc(ho,label),6),
                     "error_auc_test_extra_coordinate":round(auc(tx,label),6),
                     "action_auc_test_extra_coordinate":round(auc(ptest,t["output"]["margin"]>0),6),
                     "cosine_error_vs_action":round(float(e@policy),6)})
    main_block=max(scan[:-2],key=lambda row:row["error_auc_selection_text_plus_activation"])["block"]-1
    dst=main_block+2
    print("selected error/readout blocks",main_block+1,dst+1,flush=True)
    error_q,policy_q,reg,first_fit,first_test=axes[main_block]
    next_q,_,later_reg,later_fit,_=axes[dst]
    center=apply(reg,ts,error_q)
    removal=Edit(main_block,center,"clamp",error_q)
    later_center=apply(later_reg,ts,next_q)
    slope=float((first_fit@later_fit)/first_fit.square().sum().clamp_min(1e-8))
    restore_to=later_center+slope*first_test
    restoration=Edit(dst,restore_to,"clamp",next_q)
    baseline=t["output"]
    txt,positions=t["ids"],t["positions"]
    changed=run(probe,txt,positions,pair,edits=(removal,),capture=(dst,))
    restored=run(probe,txt,positions,pair,edits=(removal,restoration))
    action=run(probe,txt,positions,pair,edits=(Edit(main_block,apply(reg,ts,policy_q),"clamp",policy_q),))
    sham=run(probe,txt,positions,pair,edits=(Edit(main_block,baseline["hidden"][main_block]@error_q,"clamp",error_q),))
    bias_unique=unit(error_q-(error_q@policy_q)*policy_q)
    unique=run(probe,txt,positions,pair,edits=(Edit(main_block,apply(reg,ts,bias_unique),"clamp",bias_unique),))
    cases={"block_error_coordinate":changed,"restore_error_coordinate":restored,
           "block_action_coordinate_at_same_layer":action,"block_error_orthogonal_to_action":unique,"sham":sham}
    controls=[]
    generator=torch.Generator().manual_seed(SEED)
    restore_delta=restore_to-changed["hidden"][dst]@next_q
    for _ in range(4):
        d=torch.randn(error_q.shape,generator=generator)
        d=unit(d-(d@error_q)*error_q)
        q=torch.randn(next_q.shape,generator=generator)
        q=unit(q-(q@next_q)*next_q)
        perturb=Edit(main_block,-first_test[:,None]*d,"add")
        fake=Edit(dst,restore_delta[:,None]*q,"add")
        rb=run(probe,txt,positions,pair,edits=(perturb,))
        rr=run(probe,txt,positions,pair,edits=(removal,fake))
        controls.append({"block":evaluate_condition(baseline,rb,label),
                         "restoration_vs_block":evaluate_condition(changed,rr,label)})
    print("same transcript projection tests complete",flush=True)
    scan_masks={}
    for key,loc in (("noop_custom_mask",99),("block_newline_access",0),
                    ("block_adjacent_delimiter_access",1),("block_draft_letter_access",-1)):
        mask=run(probe,txt,positions,pair,mask_offset=loc)
        scan_masks[key]=evaluate_condition(baseline,mask,label)
        print("attention test",key,scan_masks[key]["change_m"],scan_masks[key]["change_auc"],flush=True)

    standard_rows=[dict(row,format="standard") for row in t["rows"]]
    standard=run(probe,*sequences(probe,standard_rows,pair,frame),pair)
    digest=hashlib.sha256(json.dumps(txt,separators=(",",":")).encode()).hexdigest()
    result={"checkpoint":checkpoint["revision"],"transcript_token_ids_sha256":digest,
            "n":{"fit":len(fit["rows"]),"selection":len(s["rows"]),"test":len(t["rows"])},
            "metrics":{"native":assess(baseline,label),"same_items_standard_wording":assess(standard,label),
                       "text_reread_margin_auc":round(auc(t["reading"],label),6),
                       "text_plus_draft_confidence_baseline_auc":round(auc(ts@error_weights,label),6),
                       "draft_margin_only_auc":round(auc(-t["x"][:,-3].float(),label),6)},
            "all_layers":scan,"selected_error_block":main_block+1,"rescue_block":dst+1,"rescue_fit_slope":slope,
            "causal":{k:evaluate_condition(baseline,v,label) for k,v in cases.items()},
            "rescue_vs_block":evaluate_condition(changed,restored,label),
            "equal_norm_random_controls":controls,"attention_access_tests":scan_masks,
            "content_access_controls_after_blocking_newline":content_accuracy(probe,t["rows"][::2],pair,frame,0),
            "seconds":round(time.monotonic()-start,2)}
    (root/"results/panl_causal.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    save_file({"error_axis":error_q.contiguous(),"action_axis":policy_q.contiguous(),
               "rescue_error_axis":next_q.contiguous()},str(root/"results/panl_axes.safetensors"))
    print("complete",result["seconds"],flush=True)


if __name__=="__main__":
    main()


