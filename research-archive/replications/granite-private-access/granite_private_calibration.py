from dataclasses import dataclass
import json
import time

import torch
from safetensors.torch import load_file, save_file

from granite_panl import Edit, batch_inputs, dataset, drafts, ids, model_and_root, run, sequences
from granite_panl_causal import Design, features, reread
from granite_probe import batches, unit


SITES=(7,11,15,19,23,27,29,31)
DOSES=(.5,1.,1.5)
RELATIVE_LOGIT_TOLERANCE=.20
ANSWER_LOGP_TOLERANCE=.10
SEEDS=(101652,101871,102035,102401)


@dataclass
class Study:
    root: object
    probe: object
    checkpoint: dict
    pair: list
    frame: str
    panl_block: int
    direction: torch.Tensor


def setup():
    root,checkpoint,probe=model_and_root()
    previous=json.loads((root/"results/panl_policy.json").read_text())
    causal=json.loads((root/"results/panl_causal.json").read_text())
    axes=load_file(str(root/"results/panl_axes.safetensors"))
    pair,frame=(previous["selected_policy"][key] for key in ("pair","frame"))
    probe.model.requires_grad_(False)
    return Study(root,probe,checkpoint,pair,frame,causal["selected_error_block"]-1,axes["error_axis"])


def option_state(logits, winner, option_ids):
    row=torch.arange(len(winner),device=logits.device)
    options=logits[:,option_ids]
    base=options[row,winner]
    relative=options-base[:,None]
    return (relative,logits.log_softmax(1)[row,option_ids[winner]],logits.argmax(1))


@torch.inference_mode()
def draft_pass(study, rows, capture=(), edit_layer=None, delta=None):
    probe=study.probe
    option_ids=torch.tensor([ids(probe.tok,c)[0] for c in "ABCD"],device="cuda")
    columns=[]
    for part in batches(len(rows)):
        subset=rows[part]
        inp,_=batch_inputs([x["prompt_ids"] for x in subset],probe.tok.pad_token_id)
        chosen=torch.tensor([x["draft"] for x in subset],device="cuda")
        state,handles={},[]
        if delta is not None:
            def patch(_m,_a,h):
                altered=h.clone()
                altered[:,-1]=(h[:,-1].float()+delta[part].to(h.device)).to(h.dtype)
                return altered
            handles.append(probe.layers[edit_layer].register_forward_hook(patch))
        for layer in capture:
            def observe(_m,_a,h,layer=layer):
                state[layer]=h[:,-1].float().cpu()
            handles.append(probe.layers[layer].register_forward_hook(observe))
        try:
            logits=probe.model(**inp,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            columns.append((state,*[x.cpu() for x in option_state(logits,chosen,option_ids)]))
        finally:
            for handle in handles:
                handle.remove()
    return dict(hidden={layer:torch.cat([x[0][layer] for x in columns]) for layer in capture},
                **{name:torch.cat([x[i+1] for x in columns]) for i,name in enumerate(("relative","logp","greedy"))})


def gradients(study, rows, layer):
    probe=study.probe
    option_ids=torch.tensor([ids(probe.tok,c)[0] for c in "ABCD"],device="cuda")
    all_groups=[]
    for part in batches(len(rows)):
        subset=rows[part]
        inp,_=batch_inputs([x["prompt_ids"] for x in subset],probe.tok.pad_token_id)
        chosen=torch.tensor([x["draft"] for x in subset],device="cuda")
        other=(torch.arange(4,device="cuda")[None,:].expand(len(subset),4)!=chosen[:,None]).nonzero()[:,1].view(-1,3)
        variables=[]
        def differentiate(_m,_a,h):
            x=h[:,-1].float().detach().requires_grad_()
            replacement=h.detach().clone()
            replacement[:,-1]=x.to(h.dtype)
            variables.append(x)
            return replacement
        hook=probe.layers[layer].register_forward_hook(differentiate)
        try:
            logits=probe.model(**inp,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            relative,logp,_=option_state(logits,chosen,option_ids)
            functions=torch.cat((relative.gather(1,other),logp[:,None]),1)
            back=[torch.autograd.grad(functions[:,j].sum(),variables[0],retain_graph=j<3)[0].detach().cpu()
                  for j in range(4)]
            all_groups.append(torch.stack(back,dim=1))
        finally:
            hook.remove()
    return torch.cat(all_groups)


def null_projection(gradient, vector):
    g=torch.nn.functional.normalize(gradient,dim=-1)
    if vector.ndim==1:
        vector=vector.expand(len(g),-1)
    gram=g@g.transpose(1,2)
    weight=torch.linalg.solve(gram+.0001*torch.eye(gram.shape[-1]),(g@vector[:,:,None]))
    projected=vector-(g.transpose(1,2)@weight).squeeze(-1)
    return projected


def keep(study,rows,before,after):
    winner=torch.tensor([r["draft_token"] for r in rows])
    within=((after["relative"]-before["relative"]).abs().amax(1)<=RELATIVE_LOGIT_TOLERANCE)
    near=((after["logp"]-before["logp"]).abs()<=ANSWER_LOGP_TOLERANCE)
    return within & near & (after["greedy"]==winner) & (before["greedy"]==winner)


def collect(study,rows,sites):
    seq,pos=sequences(study.probe,rows,study.pair,study.frame)
    post=run(study.probe,seq,pos,study.pair,capture=(study.panl_block,))
    pre=draft_pass(study,rows,capture=sites)
    reading=reread(study.probe,rows,study.pair,study.frame)
    return dict(rows=rows,seq=seq,pos=pos,post=post,pre=pre,x=features(rows,reading))


def corr(x,y):
    x,y=x-x.mean(),y-y.mean()
    return float((x@y)/(x.norm()*y.norm()).clamp_min(1e-8))


def transport_score(before,after,natural):
    return float(((before-after) @ natural)/natural.square().sum().clamp_min(1e-8))


def removal(q,gradient,coordinate,dose):
    moved=null_projection(gradient,q)
    capacity=moved@q
    delta=-dose*coordinate[:,None]*moved/capacity.clamp_min(.20)[:,None]
    return delta,capacity


def shifted_post(study,stage,layer,delta):
    return run(study.probe,stage["seq"],stage["pos"],study.pair,
               capture=(study.panl_block,),edits=(Edit(layer,delta,"add",offset=-2),))


def main():
    start=time.monotonic()
    study=setup()
    fit=drafts(study.probe,dataset("fit"))
    previous=json.loads((study.root/"results/panl_rows.json").read_text())
    a=collect(study,fit,SITES)
    b=collect(study,previous["selection"],SITES)
    model=Design(a["x"])
    fa,sb=(model.transform(x["x"]) for x in (a,b))
    a_panl=a["post"]["hidden"][study.panl_block] @ study.direction
    b_panl=b["post"]["hidden"][study.panl_block] @ study.direction
    post_read=model.fit(a_panl)
    a_target=a_panl-(fa@post_read).float()
    b_target=b_panl-(sb@post_read).float()
    fits,ranking={},[]
    for layer in SITES:
        source=a["pre"]["hidden"][layer]
        reg=model.fit(source)
        cleaned=source-(fa@reg).float()
        direction=unit(cleaned.T@a_target)
        center=model.fit(source@direction)
        sa=b["pre"]["hidden"][layer]@direction-(sb@center).float()
        fits[layer]=(direction,center,sa)
        ranking.append({"block":layer+1,"selection_correlation_with_postanswer_coordinate":corr(sa,b_target)})
    best=sorted(ranking,key=lambda row:row["selection_correlation_with_postanswer_coordinate"],reverse=True)[:3]
    scans=[]
    for item in best:
        layer=item["block"]-1
        q,_,sa=fits[layer]
        g=gradients(study,b["rows"],layer)
        print("calibration gradients",layer+1,len(g),flush=True)
        for dose in DOSES:
            delta,capacity=removal(q,g,sa,dose)
            read=draft_pass(study,b["rows"],edit_layer=layer,delta=delta)
            match=keep(study,b["rows"],b["pre"],read) & (capacity>.20)
            altered=shifted_post(study,b,layer,delta)
            change=altered["hidden"][study.panl_block]@study.direction
            share=transport_score(b_panl[match],change[match],b_target[match])
            scans.append({"block":layer+1,"dose":dose,"matches":int(match.sum()),
                          "transport_removed_fraction":round(share,6)})
    selected=max(scans,key=lambda row:(row["matches"]>=.7*len(b["rows"]),row["transport_removed_fraction"],row["matches"]))
    layer=selected["block"]-1
    print("selected",selected,flush=True)
    q,center,_=fits[layer]
    out={"checkpoint":study.checkpoint["revision"],"fit":len(fit),"selection":len(b["rows"]),
         "ranking":ranking,"intervention_scan":scans,"selected":selected,
         "postanswer_readout_block":study.panl_block+1,"logp_tolerance":ANSWER_LOGP_TOLERANCE,
         "option_relative_logit_tolerance":RELATIVE_LOGIT_TOLERANCE,"new_test_seeds":SEEDS,
         "seconds":round(time.monotonic()-start,2)}
    (study.root/"results/private_calibration.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    save_file({"upstream_axis":q.contiguous(),"upstream_center":center.contiguous(),
               "postanswer_center":post_read.contiguous(),"x_mean":model.center.contiguous(),
               "x_scale":model.scale.contiguous()},str(study.root/"results/private_calibration_axes.safetensors"))
    print("complete",out["seconds"],flush=True)


if __name__=="__main__":
    main()

