import hashlib
import json
import time

import torch
from safetensors.torch import load_file

from granite_meta_policy import new_test
from granite_panl import Edit, assess, auc, dataset, drafts, errors, run, sequences
from granite_panl_causal import add_probe, bootstrap_delta, evaluate_condition, pred
from granite_private_calibration import SEEDS, collect, draft_pass, gradients, keep, null_projection, removal, setup, transport_score
from granite_probe import mean, unit


def transform(raw, axes):
    scaled=(raw-axes["x_mean"])/axes["x_scale"]
    return torch.cat((torch.ones((len(scaled),1),dtype=scaled.dtype),scaled),1)


def subset(values,mask):
    return {key:value[mask] for key,value in values.items() if isinstance(value,torch.Tensor)}


def coordinate(values, study):
    return values["hidden"][study.panl_block] @ study.direction


def experiment(study, cohort, layer, doses, mask, target):
    base=cohort["post"]
    label=errors(cohort["rows"])
    seq,pos=cohort["seq"],cohort["pos"]
    q=study.direction
    first=Edit(layer,doses[0],"add",offset=-2)
    decrease=run(study.probe,seq,pos,study.pair,edits=(first,),capture=(study.panl_block,))
    amount=coordinate(base,study)-coordinate(decrease,study)
    recovered=run(study.probe,seq,pos,study.pair,edits=(
        first,Edit(study.panl_block,coordinate(base,study),"clamp",q)),capture=(study.panl_block,))
    a,b=subset(base,mask),subset(decrease,mask)
    c=subset(recovered,mask)
    random=[]
    rng=torch.Generator().manual_seed(330811)
    for dose in doses[1:]:
        control=run(study.probe,seq,pos,study.pair,edits=(Edit(layer,dose,"add",offset=-2),),
                    capture=(study.panl_block,))
        random_rescue=torch.randn(q.shape,generator=rng)
        random_rescue=unit(random_rescue-(random_rescue@q)*q)
        fake=run(study.probe,seq,pos,study.pair,edits=(
            first,Edit(study.panl_block,amount[:,None]*random_rescue,"add")),
            capture=(study.panl_block,))
        random.append({"removal":evaluate_condition(a,subset(control,mask),label[mask]),
                       "rescue":evaluate_condition(b,subset(fake,mask),label[mask]),
                       "removed_fraction_at_later_state":round(transport_score(
                           coordinate(base,study)[mask],coordinate(control,study)[mask],target[mask]),6)})
    out={
        "n":int(mask.sum()),"n_wrong":int(label[mask].sum()),"baseline":assess(a,label[mask]),
        "remove":evaluate_condition(a,b,label[mask]),"rescue_vs_remove":evaluate_condition(b,c,label[mask]),
        "rescue_vs_baseline":evaluate_condition(a,c,label[mask]),
        "random_equal_norm_controls":random,
        "downstream_manipulation":{
            "removed_fraction":round(transport_score(
                coordinate(base,study)[mask],coordinate(decrease,study)[mask],target[mask]),6),
            "restored_residual_mean_abs_error":mean(
                (coordinate(base,study)-coordinate(recovered,study))[mask].abs()),
            "mean_absolute_change_after_early_edit":mean(amount[mask].abs()),
            "native_conditional_coordinate_std":round(float(target[mask].std()),6),
        },
        "input_ids_sha256":hashlib.sha256(json.dumps(seq,separators=(",",":")).encode()).hexdigest(),
    }
    return out


def main():
    start=time.monotonic()
    study=setup()
    prior=json.loads((study.root/"results/private_calibration.json").read_text())
    axes=load_file(str(study.root/"results/private_calibration_axes.safetensors"))
    source=prior["selected"]["block"]-1
    dose=prior["selected"]["dose"]
    candidates=[raw for seed in SEEDS for raw in new_test(seed=seed)]
    rows=drafts(study.probe,candidates)
    test=collect(study, rows,(source,))
    design=transform(test["x"],axes)
    q=axes["upstream_axis"]
    latent=test["pre"]["hidden"][source]@q-(design@axes["upstream_center"]).float()
    gradients_at_draft=gradients(study,rows,source)
    print("test gradients",source+1,len(rows),flush=True)
    actual,leverage=removal(q,gradients_at_draft,latent,dose)
    magnitude=actual.norm(dim=1,keepdim=True)
    seed=torch.Generator().manual_seed(381920)
    random_inputs=[]
    augmented=torch.cat((gradients_at_draft,q.expand(len(rows),1,-1)),1)
    for _ in range(3):
        direction=torch.randn(actual.shape,generator=seed)
        direction=null_projection(augmented,direction)
        random_inputs.append(torch.nn.functional.normalize(direction,dim=1)*magnitude)
    unit_conditions=[actual,*random_inputs]
    chosen=torch.zeros(len(rows))
    pre=test["pre"]
    zero_check=draft_pass(study,rows,edit_layer=source,delta=torch.zeros_like(actual))
    noop_stable=keep(study,rows,pre,zero_check)
    attempts=[]
    for factor in (1.,.5,.25,.125,.0625,.03125,.015625):
        trial=torch.where(chosen>0,chosen,torch.full_like(chosen,factor))
        stays=[]
        drifts=[]
        conditions=[direction*trial[:,None] for direction in unit_conditions]
        for step in conditions:
            p=draft_pass(study,rows,edit_layer=source,delta=step)
            stays.append(keep(study,rows,pre,p))
            drifts.append({"relative":(p["relative"]-pre["relative"]).abs().amax(1),
                           "logp":(p["logp"]-pre["logp"]).abs()})
        matched_now=torch.stack(stays).all(0) & (leverage>.20)
        chosen=torch.where(matched_now,trial,chosen)
        attempts.append({"trial_dose_fraction":factor,"per_arm_matches":[int(x.sum()) for x in stays],
                         "accumulated_matches":int((chosen>0).sum())})
        print("dose adjustment",attempts[-1],flush=True)
        if int((chosen>0).sum())>=int(noop_stable.sum()):
            break
    matched=(chosen>0) & matched_now
    if matched.sum()<10 or errors(rows)[matched].all() or (~errors(rows)[matched]).all():
        raise RuntimeError(f"Too few confidence-matched heldout cases: {int(matched.sum())}")
    print("confidence matched",int(matched.sum()),"/",len(rows),flush=True)

    target=coordinate(test["post"],study)-(design@axes["postanswer_center"]).float()
    fmt={}
    fmt["unseen_wording"]=experiment(study,test,source,conditions,matched,target)
    print("finished unseen wording",fmt["unseen_wording"]["downstream_manipulation"],flush=True)
    standard_rows=[dict(row,format="standard") for row in rows]
    ctx,pos=sequences(study.probe,standard_rows,study.pair,study.frame)
    standard_states=run(study.probe,ctx,pos,study.pair,capture=(study.panl_block,))
    standard=dict(test,rows=standard_rows,seq=ctx,pos=pos,post=standard_states)
    same_center=(design@axes["postanswer_center"]).float()
    standard_target=coordinate(standard_states,study)-same_center
    fmt["standard_wording"]=experiment(study,standard,source,conditions,matched,standard_target)
    print("finished standard wording",fmt["standard_wording"]["downstream_manipulation"],flush=True)

    fit_rows=drafts(study.probe,dataset("fit"))
    fit=collect(study,fit_rows,())
    calibration_x=transform(fit["x"],axes)
    readout=coordinate(fit["post"],study)-(calibration_x@axes["postanswer_center"]).float()
    coeff=add_probe(calibration_x,readout,errors(fit_rows))
    enhanced=pred(design,target,coeff)
    margin_only=-test["x"][:,-3].float()
    y=errors(rows)
    heldout_predictor={"all_valid_drafts":{"draft_margin_auc":round(auc(margin_only,y),6),
                                            "text_and_postanswer_state_auc":round(auc(enhanced,y),6),
                                            "additional_paired_auc_ci95":bootstrap_delta(
                                                margin_only,enhanced,y,39615)["auc_delta_ci95"]},
                       "confidence_matched_drafts":{"draft_margin_auc":round(auc(margin_only[matched],y[matched]),6),
                                                   "text_and_postanswer_state_auc":round(auc(enhanced[matched],y[matched]),6),
                                                   "additional_paired_auc_ci95":bootstrap_delta(
                                                       margin_only[matched],enhanced[matched],y[matched],39615)["auc_delta_ci95"]}}
    result={"checkpoint":study.checkpoint["revision"],"first_order_preanswer_block":source+1,
            "restoration_postanswer_block":study.panl_block+1,"selected_dose":dose,
            "n_test_attempted":len(candidates),"n_native_valid_drafts":len(rows),
            "test_seeds":SEEDS,"confidence_matching":{
                "matched":int(matched.sum()),"by_treatment_before_intersection":[int(x.sum()) for x in stays],
                "zero_dose_matching":int(noop_stable.sum()),"adaptive_dose_trials":attempts,
                "median_relative_dose":float(chosen[matched].median()),
                "mean_relative_dose":mean(chosen[matched]),
                "mean_absolute_max_relative_logit_difference":mean(drifts[0]["relative"][matched]),
                "mean_absolute_answer_logp_difference":mean(drifts[0]["logp"][matched]),
                "max_relative_logit_difference":float(drifts[0]["relative"][matched].max()),
                "max_answer_logp_difference":float(drifts[0]["logp"][matched].max()),
                "accuracy_necessarily_identical":True},
            "wording":fmt,"heldout_error_predictor":heldout_predictor,
            "seconds":round(time.monotonic()-start,2)}
    (study.root/"results/private_access.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("complete",result["seconds"],flush=True)


if __name__=="__main__":
    main()

