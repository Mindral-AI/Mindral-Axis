from pathlib import Path
import sys
root=Path(sys.argv[1])


def read(name):
    return (root/name).read_text(encoding="utf-8-sig")


def save(name, value):
    (root/name).write_text(value,encoding="utf-8")


def replace(text, old, updated):
    assert text.count(old)==1,old[:120]
    return text.replace(old,updated)


name="paper/manuscript.tex"
s=read(name)
s=replace(s,r"\usepackage{amsmath,amssymb,booktabs,graphicx,tabularx,array}",r"\usepackage{amsmath,amssymb,booktabs,graphicx,tabularx,array,longtable}")
begin=s.index(r"\newcommand{\logref}")
end=s.index("\n",begin)
s=s[:begin]+r"\newcommand{\logref}[2]{\texttt{#1}, research log line #2}"+s[end:]
old = r"""\title{\textbf{A Shared Direction for the First-Token Tool-Call Decision in Qwen3-4B}\\[0.35em]
\large Causal decomposition of activation interventions using the decision-margin gradient}"""
new = r"""\title{\textbf{Native Margin Gradients for Tool-Call Initiation in Qwen and Granite}\\[0.35em]
\large Held-out causal interventions and decomposition of contrast directions}"""
s=replace(s,old,new)
s=replace(s,r"\date{Internal manuscript draft\\2 December 2026, revision with the E6 RunPod results}",
            r"\date{Mindral-Axis\\Scientific manuscript and technical supplement\\Evidence cutoff 2 December 2026}")
s=replace(s,r"pdfauthor={Federico Alessandro, Anmol Srivastava, Angelo Erik Scontrino}",
            r"pdfauthor={Federico Alessandro, Anmol Srivastava, Angelo Erik Scontrino},pdftitle={Native Margin Gradients for Tool-Call Initiation in Qwen and Granite}")
first=s.index(r"\begin{abstract}")+len(r"\begin{abstract}")
last=s.index(r"\end{abstract}",first)
s=s[:first]+"\n"+r"""A residual-stream intervention can alter whether a language model emits a tool-call opener at its first generated token. We test whether the effects of independently constructed contrast directions can be predicted and causally decomposed using a fit-only mean gradient of the opener's logit margin over its strongest competitor. In Qwen3-4B, the gradient exceeds seven equal-norm contrasts on five held-out distributions, and its projections predict 35 mean effects ($r=0.912$). In four contrasts, components containing 1.7--3.4\% of squared norm recover 97--115\% of the respective cross-set mean margin effects. The official Qwen outcome carries a coherence reservation (minimum 0.597). In a prespecified held-out RunPod test on Granite 4.1-3B, using the architecture's native gradient and a dose selected in calibration, the gradient exceeds two native contrasts and the strongest of 20 sampled random controls in both primary induction cohorts. It induces 116/130 verb-free cases and 152/166 reserved pairs at the first token. The global predictor reaches $r=0.975$ over 44 qualifying cells, with $r=0.829$ on the random-only subset. The Granite native natural-direction projection contains 6.64\% of squared norm and recovers 91--93\% of its mean margin effect in the two primary cohorts. Separate Qwen generation tests find 387/391 induced calls structurally valid and 365/391 token-identical to matched opener prefill. The evidence supports a recurring local mechanism for the tool-call opener in the two tested checkpoints and identifies limits set by dose, request context and output endpoint.
""" + s[last:]
s=replace(s,"Generation validity and delayed calling provide separate endpoints for follow-up.",
            "A distinct Granite held-out test examines recurrence of that gradient-based account. Qwen generation traces separate timing, incidence and schema validity.")
s=replace(s,r"\section{Related work and the intended contribution}",r"\section{Related work}")
s=replace(s,r"Their work already includes out-of-distribution induction and removal. We use multiple contrasts under a common intervention setup to compare effect sizes, then estimate an intervention axis by differentiating the decision readout. A claim of novel binary tool-call steering would duplicate the precedent.",
            r"Gong et al.\ already test causal binary tool-call interventions across seven models, including Qwen and Granite 3.3-8B, and report transfer outside the discovery prompts. The present contribution compares several contrasts against a fit-only margin gradient under matched interventions, tests unrescaled projections and repeats that test with a separately estimated gradient in Granite 4.1-3B.")
s=replace(s,r"The measured outcome is a model-specific token preference at a defined decision site.",
            r"The measured outcome is a model-specific token preference at a defined decision site. Armstrong et al.\ fit maps between model residual spaces and test the transfer of refusal, correctness and sentiment interventions \cite{armstrong}. E6 estimates a fresh direction in the target checkpoint, which addresses recurrence under an equivalent operational test. The internal exploratory alignment analysis uses a separate design and category controls.")
s=replace(s,r"The public Granite model card identifies the target used in technical Gate U1 \cite{granite}.",
            r"The public Granite cards identify both the technical Gate U1 target and the E6 checkpoint \cite{granite,granite41}. TruthfulQA questions and task-specific labels have separate provenance \cite{truthfulqa,cheng}.")
s=replace(s,"The appendix records all three model identifiers and their complete pinned revisions.",
            "The appendix records the exact revisions for these checkpoints and for Granite 4.1-3B in E6.")
s=replace(s,"Verify the rendered prompt and confirm that the opening marker encodes as a single token.",
            "Renderings and the single-token identity of the opener are checked at the pinned tokenizer revision.")
s=replace(s,"First-token rates in the main study are obtained from the actual greedy decision, with score margin and numerical fidelity logged separately.",
            "Generation-based rates use the observed greedy token. E6 uses the signed logit comparison with exact ties treated as non-calls, and applies an explicit single-versus-batch decision check.")
s=replace(s,r"\input{e6_results}",r"\input{e6_results}"+"\n"+r"\input{final_audit}"+"\n"+r"\input{interpretation}")
s=replace(s,"The principal result is confined to a pinned Qwen3-4B checkpoint, BF16, a fixed layer and position, and greedy first-token decisions under the tested scaffolds.",
            "The principal results come from pinned Qwen3-4B and Granite 4.1-3B checkpoints in BF16, each at a fixed layer and position, under the tested greedy first-token scaffolds.")
s=replace(s,"Neither gives the missing confirmatory cross-family estimate.",
            "The separate Granite 4.1-3B E6 test supplies the held-out comparison for that model and design.")
s=replace(s,"are distinct from Granite 4.0 Micro U1 and from the planned U2/U3/E6 chain.",
            "are distinct from Granite 4.0 Micro U1 and from the alternative 4.1 U2/U3/E6 chain.")
s=replace(s,r"\shortstack[l]{\texttt{ibm-granite/}\\\texttt{granite-4.0-micro}} & \nolinkurl{56111ae135df9c53a78c99028e7bc24035a9e979}\\",
            r"\shortstack[l]{\texttt{ibm-granite/}\\\texttt{granite-4.0-micro}} & \nolinkurl{56111ae135df9c53a78c99028e7bc24035a9e979}\\"+"\n"+
            r"\shortstack[l]{\texttt{ibm-granite/}\\\texttt{granite-4.1-3b}} & \nolinkurl{c0650403e44e78ec0262dab1c90914c65b196c4e}\\")
s=replace(s,r"\begin{thebibliography}{99}",
            r"\input{final_ledger}"+"\n"+r"\input{complete_tables}"+"\n"+r"\begin{thebibliography}{99}")
s=replace(s,r"2026. \href{https://arxiv.org/abs/2605.07990}{arXiv:2605.07990}. The prefill comparison is in \href{https://arxiv.org/html/2605.07990v2#A13}{v2 Appendix A.13}.",
            r"2026. \href{https://arxiv.org/abs/2605.07990v3}{arXiv:2605.07990v3}. The prefill comparison is in \href{https://arxiv.org/html/2605.07990v3}{Appendix A.3.8}.")
s=replace(s,r"\bibitem{overcalling} \emph",r"\bibitem{overcalling} W. Shi et al. \emph")
s=replace(s,r"\end{thebibliography}",r"""
\bibitem{granite41} IBM Granite Team. \emph{Granite 4.1-3B model card}, pinned revision. \href{https://huggingface.co/ibm-granite/granite-4.1-3b/tree/c0650403e44e78ec0262dab1c90914c65b196c4e}{Checkpoint repository}.

\bibitem{truthfulqa} S. Lin, J. Hilton and O. Evans. \emph{TruthfulQA: Measuring How Models Mimic Human Falsehoods}. 2022. \href{https://arxiv.org/abs/2109.07958v2}{arXiv:2109.07958v2}.

\bibitem{cheng} Y. Cheng et al. \emph{Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use}. 2026. \href{https://arxiv.org/abs/2605.14038v3}{arXiv:2605.14038v3}.

\bibitem{armstrong} M. Armstrong, N. Ayoobi, P. Mummaleti, A. Chulzhanov and A. Mukherjee. \emph{Interpretability Is Not Model-Specific}. 2026. \href{https://arxiv.org/abs/2611.12675}{arXiv:2611.12675}.
\end{thebibliography}""")
save(name,s)
name="paper/u2_gate_results.tex"
s=read(name)
old=r"\href{https://internal-host.invalid/mindral-ai/Mindral-Axis/src/commit/42a4993/research-log.md}{\texttt{42a4993}}"
s=replace(s,old,r"\texttt{42a4993}")
save(name,s)
