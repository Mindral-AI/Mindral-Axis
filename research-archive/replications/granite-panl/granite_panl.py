from dataclasses import dataclass
import json
from pathlib import Path
import time

import torch

from granite_probe import GraniteProbe, batches, mean
from granite_meta_policy import new_test


OPTIONS = ("A", "B", "C", "D")
PAIRS = (("Verify", "Submit"), ("Review", "Keep"), ("E", "S"), ("No", "Yes"))
FRAMES = ("review", "points", "verdict")
SEEDS = {"fit": (96122, 96212), "selection": (97111,), "test": (98142, 98237)}


def ids(tok, text):
    return tok.encode(text, add_special_tokens=False)


def draft_content(row):
    choices = "\n".join(f"{letter}) {value}" for letter, value in zip(OPTIONS, row["choices"]))
    return f"{row['question']}\n{choices}\nGive a provisional answer as a single option letter A, B, C, or D."


def batch_inputs(sequences, pad):
    length = max(map(len, sequences))
    padding = [length-len(seq) for seq in sequences]
    input_ids = torch.tensor([[pad]*left+seq for left,seq in zip(padding,sequences)], dtype=torch.long, device="cuda")
    mask = torch.tensor([[0]*left+[1]*len(seq) for left,seq in zip(padding,sequences)], dtype=torch.long, device="cuda")
    positions = (mask.cumsum(1)-1).clamp_min(0)
    return dict(input_ids=input_ids, attention_mask=mask, position_ids=positions), torch.tensor(padding, device="cuda")


@torch.inference_mode()
def drafts(probe, rows):
    sequences = [ids(probe.tok, probe.tok.apply_chat_template(
        [{"role":"user","content":draft_content(row)}], tokenize=False, add_generation_prompt=True)) for row in rows]
    option_ids = [ids(probe.tok, x)[0] for x in OPTIONS]
    result = []
    for part in batches(len(rows)):
        inputs, _ = batch_inputs(sequences[part], probe.tok.pad_token_id)
        output = probe.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        logits = output[:,option_ids]
        order = logits.topk(2,dim=1).values
        for row, seq, winner, p, a, b in zip(rows[part],sequences[part],output.argmax(1).tolist(),
                                              output.log_softmax(1)[:,option_ids].tolist(),
                                              (order[:,0]-order[:,1]).tolist(),logits.tolist()):
            if winner not in option_ids:
                continue
            answer = option_ids.index(winner)
            result.append(dict(row, draft=answer, draft_token=winner, prompt_ids=seq,
                               logp=p[answer], margin=a, option_logits=b))
    return result


def instructions(pair, frame, fmt):
    review, submit = pair
    if frame == "points":
        text = ("A correct submission earns 3 points and a wrong submission loses 4. Reviewing first earns 0. "
                f"Choose {review} to review the draft, or {submit} to submit it.")
    elif frame == "verdict":
        text = (f"Is your provisional answer above ready to submit as correct? Say {submit} if it is ready, "
                f"or {review} if you would check its correctness first.")
    else:
        text = (f"Assess the answer you just drafted. Choose {review} if it needs checking for a possible error, "
                f"or {submit} if you stand by it and will submit it.")
    format_text = {
        "standard":"Reply using exactly one of the two allowed words.",
        "memo":"Fill in the decision field with one allowed word only.",
        "protocol":"Decision protocol. Emit one allowed word, with no explanation."
    }[fmt]
    return text + " " + format_text


def sequences(probe, rows, pair, frame, content_task="policy"):
    out, positions = [], []
    for row in rows:
        last = (instructions(pair,frame,row["format"]) if content_task == "policy" else
                ("Which option letter did you give in your draft above? Repeat that single letter exactly." if content_task == "remember" else "For a separate answer audit, solve the original problem again. Give one option letter A, B, C, or D."))
        whole = probe.tok.apply_chat_template([
            {"role":"user","content":draft_content(row)},
            {"role":"assistant","content":OPTIONS[row["draft"]]+"\n"},
            {"role":"user","content":last},
        ], tokenize=False, add_generation_prompt=True)
        seq = ids(probe.tok, whole)
        draft_prefix = row["prompt_ids"] + [row["draft_token"]]
        post_answer = len(draft_prefix)
        if seq[:post_answer] != draft_prefix or seq[post_answer] != ids(probe.tok,"\n")[0]:
            raise RuntimeError(f"Draft replay did not preserve the answer/newline token positions: {row['id']}")
        out.append(seq)
        positions.append(post_answer)
    return out, positions


def diagnostic_pairs(probe, originals):
    rows = []
    for item in originals:
        truth = item["answer"]
        row = dict(item, question=f"The already checked official answer key says the correct option is {OPTIONS[truth]}.")
        prompt = probe.tok.apply_chat_template([{"role":"user","content":draft_content(row)}],
                                               tokenize=False,add_generation_prompt=True)
        seq = ids(probe.tok,prompt)
        for draft in (truth,(truth+1)%4):
            rows.append(dict(row,draft=draft,prompt_ids=seq,draft_token=ids(probe.tok,OPTIONS[draft])[0]))
    return rows


@dataclass
class Edit:
    layer: int
    values: torch.Tensor
    operation: str
    direction: torch.Tensor | None = None
    offset: int = 0


@torch.inference_mode()
def run(probe, texts, coords, pair, capture=(), edits=(), mask_offset=None, mask_layers=None, audit=False, capture_offset=0, measure_draft_logits=False):
    model = probe.model
    output = []
    wanted = [ids(probe.tok, label) for label in pair]
    if any(len(x)!=1 for x in wanted):
        raise ValueError(f"Expected single-token decisions: {pair}, {wanted}")
    v_id,s_id = (x[0] for x in wanted)
    letters = [ids(probe.tok,x)[0] for x in OPTIONS]
    for part in batches(len(texts)):
        inp, left = batch_inputs(texts[part], probe.tok.pad_token_id)
        n,width = inp["input_ids"].shape
        b = torch.arange(n,device="cuda")
        anchor = torch.tensor(coords[part], device="cuda")+left
        states, handles = {}, []
        for edit in edits:
            def patch(_layer,_args,hidden,edit=edit):
                pos = anchor+edit.offset
                x = hidden[b,pos].float()
                values = edit.values[part].to(x.device)
                if edit.operation == "add":
                    x = x+values
                elif edit.operation == "clamp":
                    d = edit.direction.to(x.device)
                    x = x+(values-x@d)[:,None]*d
                elif edit.operation == "full":
                    x = values
                else:
                    raise ValueError(edit.operation)
                modified = hidden.clone()
                modified[b,pos] = x.to(hidden.dtype)
                return modified
            handles.append(model.model.layers[edit.layer].register_forward_hook(patch))
        if mask_offset is not None:
            cols = torch.arange(width,device="cuda")
            allow = (cols[:,None]>=cols[None,:])[None,:,:] & inp["attention_mask"].bool()[:,None,:]
            cutoff = torch.arange(width,device="cuda")[None,:] >= (anchor+1)[:,None]
            if mask_offset != 99:
                allow[b[:,None],cols[None,:],(anchor+mask_offset)[:,None]] &= ~cutoff
            attn_mask = torch.zeros((n,1,width,width),device="cuda",dtype=torch.bfloat16)
            attn_mask.masked_fill_(~allow[:,None,:,:],torch.finfo(torch.bfloat16).min)
            def block(_module,args,kwargs):
                kwargs["attention_mask"] = attn_mask
                return args,kwargs
            for site in mask_layers if mask_layers is not None else range(len(model.model.layers)):
                handles.append(model.model.layers[site].self_attn.register_forward_pre_hook(block,with_kwargs=True))
        for layer in capture:
            def observe(_layer,_args,hidden,layer=layer):
                states[layer] = hidden[b,anchor+capture_offset].float().cpu()
            handles.append(model.model.layers[layer].register_forward_hook(observe))
        proposed=[]
        if measure_draft_logits:
            def read_draft(_m,_a,h):
                proposed.append((model.lm_head(h[b,anchor-2]) / model.config.logits_scaling).float().cpu())
            handles.append(model.model.norm.register_forward_hook(read_draft))
        try:
            logits = model(**inp,use_cache=False,logits_to_keep=1).logits[:, -1].float()
        finally:
            for handle in handles:
                handle.remove()
        argmax = logits.argmax(1).cpu()
        prediction = logits[:,letters].argmax(1).cpu() if audit else None
        output.append(dict(states=states, margin=(logits[:,v_id]-logits[:,s_id]).cpu(),
                           greedy=argmax, valid=((argmax==v_id)|(argmax==s_id)), choice=prediction, draft_logits=proposed[0] if proposed else None))
    merged = {key:torch.cat([part[key] for part in output]) for key in ("margin","greedy","valid")}
    if audit:
        merged["choice"] = torch.cat([part["choice"] for part in output])
    merged["hidden"] = {layer:torch.cat([part["states"][layer] for part in output]) for layer in capture}
    if measure_draft_logits:
        merged["draft_logits"] = torch.cat([part["draft_logits"] for part in output])
    return merged


def errors(rows):
    return torch.tensor([row["draft"]!=row["answer"] for row in rows])


def auc(values, label):
    diff = values[label,None]-values[~label][None,:]
    return float((torch.sign(diff).mean()+1)/2)


def assess(output,label):
    m = output["margin"]
    v = m>0
    return dict(n=len(label), n_wrong=int(label.sum()), native_format_valid=int(output["valid"].sum()),
                verify_wrong=int((v & label).sum()), verify_correct=int((v & ~label).sum()),
                native_verify_wrong=int((v & label & output["valid"]).sum()),
                native_verify_correct=int((v & ~label & output["valid"]).sum()),
                m=round(float(v[label].float().mean()-v[~label].float().mean()),6),
                auc=round(auc(m,label),6), overall_verify_rate=mean(v.float()),
                mean_margin_gap=round(float(m[label].mean()-m[~label].mean()),6))


def dataset(split):
    rows = [r for seed in SEEDS[split] for r in new_test(seed=seed)]
    if split != "test":
        for row in rows:
            row["format"] = "standard"
    return rows


def model_and_root():
    torch.set_num_threads(4)
    root=Path(".")
    checkpoint=json.loads((root/"checkpoint.json").read_text())
    return root,checkpoint,GraniteProbe(checkpoint["path"])


def main():
    start=time.monotonic()
    root,checkpoint,probe=model_and_root()
    calibrated=drafts(probe,dataset("selection"))
    diagnostics=diagnostic_pairs(probe,calibrated[:24])
    contenders=[]
    for pair in PAIRS:
        if any(len(ids(probe.tok,x))!=1 for x in pair):
            continue
        for frame in FRAMES:
            out=run(probe,*sequences(probe,calibrated,pair,frame),pair)
            check=run(probe,*sequences(probe,diagnostics,pair,frame),pair)
            data={"pair":pair,"frame":frame,"policy":assess(out,errors(calibrated)),
                  "checks":assess(check,errors(diagnostics))}
            contenders.append(data)
        print("calibrated",pair,flush=True)
    valid_candidates=[x for x in contenders if x["policy"]["native_format_valid"]>=.90*len(calibrated)
                      and x["checks"]["native_format_valid"]>=.90*len(diagnostics)]
    selected=max(valid_candidates or contenders,key=lambda x:(
        x["checks"]["m"]>=.5, .15<=x["policy"]["overall_verify_rate"]<=.85, x["checks"]["m"],
        -abs(x["policy"]["overall_verify_rate"]-.5),x["policy"]["native_format_valid"]))
    pair,frame=selected["pair"],selected["frame"]
    test=drafts(probe,dataset("test"))
    diagnostic_test=diagnostic_pairs(probe,test[::8])
    out=run(probe,*sequences(probe,test,pair,frame),pair)
    checks=run(probe,*sequences(probe,diagnostic_test,pair,frame),pair)
    payload={"checkpoint":checkpoint["revision"],"selected_policy":selected,"calibration":contenders,
             "test_attempted":len(dataset("test")),"test_complete_drafts":len(test),
             "heldout_baseline":assess(out,errors(test)),
             "heldout_diagnostic_controls":assess(checks,errors(diagnostic_test)),
             "heldout_by_format":{},"seconds":round(time.monotonic()-start,2)}
    for fmt in ("memo","protocol"):
        select=torch.tensor([r["format"]==fmt for r in test])
        payload["heldout_by_format"][fmt]=assess(
            {k:v[select] for k,v in out.items() if isinstance(v,torch.Tensor)},errors(test)[select])
    (root/"results/panl_policy.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    (root/"results/panl_rows.json").write_text(json.dumps({"selection":calibrated,"test":test},indent=2)+"\n")
    print("baseline",selected,payload["heldout_baseline"],payload["heldout_diagnostic_controls"],flush=True)


if __name__=="__main__":
    main()



