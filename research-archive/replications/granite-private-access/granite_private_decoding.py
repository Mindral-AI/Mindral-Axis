import json
import time

from granite_meta_policy import new_test
from granite_panl import auc, dataset, drafts, errors
from granite_panl_causal import Design, add_probe, bootstrap_delta, pred
from granite_private_calibration import SEEDS, collect, setup
from granite_private_encoding import TEST_SEEDS


def projection(cohort, study, matrix, text_reader_weights):
    return (cohort["post"]["hidden"][study.panl_block] @ study.direction
            - (matrix@text_reader_weights).float())


def score_pair(baseline, augmented, y):
    a,b=auc(baseline,y),auc(augmented,y)
    return {"auc_baseline":round(a,6),"auc_augmented":round(b,6),"auc_increment":round(b-a,6),
            "paired_increment_ci95":bootstrap_delta(baseline,augmented,y,530997)["auc_delta_ci95"]}


def main():
    start=time.monotonic()
    study=setup()
    fit=drafts(study.probe,dataset("fit"))
    bundle=collect(study,fit,())
    design=Design(bundle["x"])
    text_reader_weights=design.fit(bundle["post"]["hidden"][study.panl_block]@study.direction)
    coordinate=projection(bundle,study,design.x,text_reader_weights)
    y=errors(fit)
    beta=add_probe(design.x,coordinate,y)
    base=design.fit(y)
    result=[]
    for group in (SEEDS,TEST_SEEDS):
        attempted=[x for seed in group for x in new_test(seed=seed)]
        rows=drafts(study.probe,attempted)
        data=collect(study,rows,())
        matrix=design.transform(data["x"])
        extra=projection(data,study,matrix,text_reader_weights)
        latest=pred(matrix,extra,beta)
        y=errors(rows)
        report={"attempts":len(attempted),"valid_drafts":len(rows),"errors":int(y.sum()),
                "seeds":group,
                "same_text_and_logits_features":score_pair(matrix@base,latest,y),
                "draft_margin_only":score_pair(-data["x"][:,-3].float(),latest,y),
                "postanswer_coordinate_only_auc":round(auc(extra,y),6)}
        result.append(report)
        print("decoding replication", report,flush=True)
    metadata={"checkpoint":study.checkpoint["revision"],"readout_block":study.panl_block+1,"matched_regression":result,
              "seconds":round(time.monotonic()-start,2)}
    (study.root/"results/private_decoding_replica.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n")
    print("complete",metadata["seconds"],flush=True)


if __name__=="__main__":
    main()

