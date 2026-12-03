# Mindral-Axis

**What makes a language model start a tool call?** Mindral-Axis measures how interventions on an internal activation change the first generated token in Qwen3-4B and Granite 4.1-3B. The study also measures what happens later in generation, including whether the resulting call has valid structure.

[Read the paper](publications/paper/Mindral-Axis-Paper-arXiv.pdf) · [Download the LaTeX submission bundle](publications/paper/Mindral-Axis-arXiv-LaTeX.zip) · [Browse the evidence](research-archive/paper-evidence/)

## Method and findings

For each request, the **call margin** is the logit of the tool-call opener minus the highest logit of any competing token. We estimate a mean gradient of that margin on fitting requests, then compare it with independently constructed directions at matched doses on held-out requests. Each checkpoint has its own fitted direction.

| Experiment | Result | What to keep in view |
| --- | --- | --- |
| [C1 · Qwen3-4B](research-archive/paper-evidence/c1_workstation_summary.json) | At the matched 0.25 dose, the gradient outperformed seven comparison directions across five held-out sets. The global predictor reached Pearson **r = 0.912** over 35 direction-by-set mean effects. | The minimum cosine between set mean directions was **0.597**. The aggregate direction leaves room for context-specific effects. |
| [E6 · Granite 4.1-3B](research-archive/paper-evidence/e6_granite41_summary.json) | At norm 2, the native gradient induced the opener in **116/130** verb-free requests and **152/166** held-out pairs. The global predictor reached **r = 0.975** over 44 qualifying cells. | The random-only correlation was **r = 0.829**. These correlations describe intervention-by-cohort means. |
| [C2 · Call timing](research-archive/paper-evidence/c2_runpod_summary.json) | Saved Qwen generations show when the first opener appears, from token **1** to a horizon of **400** tokens. | At the token limit, unfinished responses can leave later call incidence unresolved. |
| [C3 · Call structure](research-archive/paper-evidence/c3_runpod_summary.json) | At full dose, **387/391** induced calls were structurally valid and **365/391** were token-identical to matched opener prefill. | The automated check measures structure. Semantic grounding requires separate review. |

![Qwen C1: matched-dose margin changes across five held-out sets and the effect recovered by four unrescaled projections](publications/paper/latex/figures/c1-overview.png)

*Qwen C1. Left: the gradient at dose 0.25 and the strongest E5 comparison in each set. Right: four projected components with 1.7–3.4% of the original squared norm recover 97–115% of the mean margin effect.*

## Reproduce the C2 and C3 reports

Run these commands from the repository root in an environment with PyTorch, PyYAML, and safetensors. The report scripts read [archived generation records](research-archive/replications/c2/replica-runpod-full-pro4500-9a2c40c/export/replica/) on CPU without loading a model.

```bash
run=research-archive/replications/c2/replica-runpod-full-pro4500-9a2c40c/export/replica
python scripts/c2_report.py "$run" --out c2-recomputed.json
python scripts/c3_report.py "$run" --out c3-recomputed.json
```

Use new output filenames for repeated runs. The archived C3 report also contains annotations from the separate tokenizer-based grounding check.

For model runs, see the [experiment configurations](configs/), [research log](research-log.md), and environment pins for [CUDA](requirements-lock.txt) and [macOS](requirements-lock.mac.txt). The [audit sources](research-archive/paper-audit/) document the checks behind the manuscript. Full provenance verification requires the original workstation handoff and source run archives.

## Manuscript, book, and archive

| Material | Files |
| --- | --- |
| **Scientific manuscript** | [Paper PDF](publications/paper/Mindral-Axis-Paper-arXiv.pdf), [editable LaTeX](publications/paper/latex/), [submission metadata](publications/paper/Mindral-Axis-arXiv-metadati.txt), [Lulu cover](publications/paper/covers/Mindral-Axis-Copertina-Paper-Lulu-623.32x315.98mm.pdf) |
| **Dentro le decisioni di un modello** | [406-page print interior](publications/book/print/Mindral-Axis-Dentro-le-decisioni-Interno-Lulu-6x9-caratteri-ingranditi.pdf), [Lulu dust jacket](publications/book/print/Mindral-Axis-Dentro-le-decisioni-Sovraccoperta-Lulu.pdf), [chapter sources](publications/book/chapters/) |
| **Research archive** | [Scientific dossier](publications/paper/internal-dossier/Mindral-Axis-Dossier-Scientifico-Interno.pdf), [replication runs](research-archive/replications/), [parameter map](research-archive/local-results/parameter-map.zip), [SHA-256 manifest](research-archive/SHA256SUMS.txt) |

The archive also preserves [exploratory experiments](publications/paper/internal-dossier/) on activation transport and error monitoring, as well as the [R33 comparison with CGLM](research-archive/local-results/axis-cglm-r33.json). The original handoff bundles and large activation caches are held in research storage.

## Authors

Federico Alessandro · [Anmol Srivastava (@anmolsrivastavadev-pixel)](https://github.com/anmolsrivastavadev-pixel) · Angelo Erik Scontrino

*Native Margin Gradients for Tool-Call Initiation in Qwen and Granite*. Mindral-Axis manuscript. Evidence cutoff 2 December 2026.
