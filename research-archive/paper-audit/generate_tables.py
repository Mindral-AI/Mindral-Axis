from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
a = json.loads((root / "evidence/independent_audit.json").read_text(encoding="utf-8"))
e = json.loads((root / "evidence/e6_granite41_summary.json").read_text(encoding="utf-8"))
c = json.loads((root / "evidence/c1_workstation_summary.json").read_text(encoding="utf-8"))
set_labels = {"verb_free": "Verb-free","tqa": "TruthfulQA","pairs": "Pairs","arith": "Arithmetic","multi": "Multi-tool"}


def name_tex(s):
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def f(x):
    return f"{x:.3f}"


def line(*parts):
    return " & ".join(parts) + r"\\"


def long_table(title, cols, head, body, label=None):
    caption = r"\caption{" + title + "}" + (r"\label{" + label + "}" if label else "") + r"\\"
    return "\n".join([r"\begingroup\small\setlength{\tabcolsep}{6pt}",
                     r"\begin{longtable}{" + cols + "}", caption,
                     r"\toprule", head, r"\midrule", r"\endfirsthead",
                     r"\toprule", head, r"\midrule", r"\endhead",
                     r"\bottomrule", r"\endfoot", *body,
                     r"\end{longtable}", r"\endgroup"])


sections = [
    r"\section{Audited decision and prediction tables}",
    r"\subsection{C1: all 35 cells at the primary dose}",
    ("Point estimates retain the frozen E5 direction definitions and the official C1 workstation outcome. "
     "Prediction columns come from fitting-set (global and set) or held-out per-request (prompt) gradients. "
     "The last column reports the lower endpoint of the paired 95\\% interval for the gradient minus the same-dose contrast."),
]
q = []
for cohort, observed in c["e5_margin_shift"]["0.25"].items():
    for direction, value in observed.items():
        prediction = [f(c["predictions"][kind]["0.25"][cohort][direction]) for kind in ("global","set","prompt")]
        lower = c["bootstrap_decisions"]["steepest"][cohort][direction]["ci95"][0]
        q.append(line(set_labels[cohort],name_tex(direction),f(value),*prediction,f(lower)))
sections.append(long_table(
    "Official C1 workstation estimates at $0.25$ of the paired-vector norm, in logits.",
    "@{}llrrrrr@{}", line("Set","Direction","Observed",r"$P_{\rm global}$",r"$P_{\rm set}$",r"$P_{\rm prompt}$","Lower diff."),q,
    "tab:c1-complete-cells"))
sections += [
    r"\subsection{C3: probability denominators and prefill pairing}",
    ("The same realized data feed both ratios. For each intervention, the eligible-request population is all baseline-matched "
     "requests in the main arm. The schema rate among call openers and the per-request joint rate answer distinct questions. "
     "Prefill exactness is compared only on requests with an induced immediate call."),
]
q = []
for name, data in a["c2_c3"]["sets"].items():
    for cond, row in data["prefill"].items():
        q.append(line(set_labels[name],name_tex(cond),f"{row['open']}/{data['main_n']}",
                      f"{row['valid']}/{row['open']}",f"{row['valid']}/{data['main_n']}",
                      f"{row['identical_to_prefill']}/{row['open']}",str(row["paired_validity_disagreements"])))
sections.append(long_table(
    "Independent reconstruction of C3 openers, structural validity and exact sequence agreement.",
    "@{}llrrrrr@{}",line("Set","Direction","Opens","Valid/open","Valid/eligible","Exact prefill","Discord."),q,
    "tab:c3-full-denominators"))
sections += [
    r"\subsection{E6: decision changes by starting margin}",
    ("The following counts are exploratory. Each cell gives the number of first-token decisions changed by the norm-2 gradient, divided "
     "by the number of eligible test requests in the stratum. Empty cells have no requests."),
]
q = []
for name in ("verb_free","pairs","tqa"):
    for arm in ("induction","removal"):
        strata = a["e6"]["baseline_margin_strata"][f"{name}/{arm}"]
        q.append(line(set_labels[name],arm.capitalize(),*(f"{s['flips']['g_hat']}/{s['n']}" if s["n"] else "---" for s in strata)))
sections.append(long_table(
    "E6 flip counts for post hoc strata of the absolute no-op margin.",
    "@{}llrrrr@{}",line("Set","Arm","[0,1)","[1,3)","[3,6)","6 and up"),q,
    "tab:margin-strata"))
sections += [
    r"\section{E6 complete intervention summary}",
    ("Each table reports the 73 conditions in the named cohort. The full gradient and two contrast directions share the same dose "
     "with each of the 20 seeded isotropic random directions. Projections and residuals at the primary dose retain their original norm. "
     "Removal gains and predictions are displayed with the oriented sign, so a positive value moves the output toward suppression. "
     "The low-count TruthfulQA induction cohort remains descriptive. Intervals are pointwise paired-request resampling estimates "
     "and are not simultaneous across this appendix."),
]
for name in ("verb_free","tqa","pairs"):
    for arm in ("induction","removal"):
        variants = e["effects"][name][arm]
        title = f"{set_labels[name]} {arm}, {variants['primary']['n']} stable requests"
        parts = []
        for dose, label in (("primary","2.000"),("small","1.000"),("quarter","4.495")):
            for k, item in variants[dose]["conditions"].items():
                lo,hi = [f(x) for x in item["ci95"]]
                predicted = item["prediction"]
                parts.append(line(label,name_tex(k),f(item["margin_gain"]),f"[{lo}, {hi}]",str(item["flips"]),
                                  *(f(predicted[n]) for n in ("global","set","prompt"))))
        sections.append(long_table(
            title + ". Shift and predictions in logits. Dose labels for projection and residual rows refer to their parent direction.",
            "@{}llrrrrrr@{}",line("Dose","Condition","Mean","95\\% interval","Flips",
                                 r"$P_{\rm global}$",r"$P_{\rm set}$",r"$P_{\rm prompt}$"),parts))
(root/"paper/complete_tables.tex").write_text("\n\n".join(sections)+"\n", encoding="utf-8")
