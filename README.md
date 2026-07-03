# Evidence Sufficiency Probes

* December 2025*

Can **activation probes** on an LLM detect when there is enough evidence to answer a question — and do so faster than a dedicated text classifier?

This repo compares five approaches on a binary **evidence sufficiency** task: given a question and a bag of sentences, predict whether the evidence is **sufficient** to answer or **insufficient** (the model should abstain with N/A).

## Motivation

This work was carried out as part of a group project developing a RAG pipeline for answering HotpotQA questions. Within that broader pipeline, I ran a focused experiment on whether activation probes can detect when a model has enough evidence to answer.

Although the experiment was motivated by HotpotQA-style multi-hop QA, the broader problem of evidence sufficiency is more general. Reliable sufficiency detection could help decide when a model should ask the user for more information, retrieve additional documents, search the web, defer to a stronger classifier, or abstain rather than give an under-supported answer.

## Task & dataset

We use [HotpotQA](https://hotpotqa.github.io/) (distractor setting). For each source question we synthesize examples by sampling gold and distractor sentences into an evidence bag:

- **Sufficient** — all gold supporting sentences are present (plus optional distractors).
- **Insufficient** — only a strict subset of gold sentences is present.

The LLM sees a fixed prompt: answer in few words if sufficient, otherwise output `N/A`. Labels come from the synthetic construction, not from model behaviour.

**Test set:** 14,734 examples.

**Models:**

| Role | Model |
|------|--------|
| Generation + probe backbone | [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) |
| Text classifier (Method 2) | [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) |

## Methods

| # | Method | Idea |
|---|--------|------|
| 1 | **Llama N/A** | Run Llama on the prompt; treat `N/A` output as insufficient. |
| 2 | **Classifier** | ModernBERT over question + evidence. |
| 3 | **Probes** | Linear probe on Llama hidden states (one per layer; best layer by test AUROC). |
| 4 | **Probe stack** | Linear stack over all 32 layer probe logits. |
| 5 | **Cascade** | Route with the best single probe: low score → N/A, high score → sufficient, middle band → classifier. Six threshold configs span a latency–quality tradeoff. |

## Results (test set)

**Method 1 (Llama N/A)** — high recall (≈0.97) but low precision (≈0.50); F1 ≈ **0.66**, AUROC ≈ **0.49**. Latency ≈ **137 ms**/example (full generation). Unreliable as a sufficiency signal; excluded from the plots below.

**Methods 2–5** — detection methods comparable on accuracy–latency:

- **Classifier (Method 2):** best F1 ≈ **0.92**, AUROC ≈ **0.97**, ≈**6.9 ms**/example — strong but slowest detector.
- **Best single probe, layer 15 (Method 3):** AUROC ≈ **0.95**, F1 ≈ **0.89**, ≈**1.1 ms**/example — ≈**6× faster** than the classifier with a modest F1 drop.
- **Probe stack (Method 4):** AUROC ≈ **0.95**, best F1 ≈ **0.89** — similar to one good layer; stacking adds little here.
- **Cascade (Method 5):** nearly matches classifier F1 at lower cost — e.g. F1 ≈ **0.921** at ≈**2.7 ms** (23% of examples sent to the classifier), up to F1 ≈ **0.924** at ≈**4.4 ms** for the highest-quality config.

Full numbers: [`figures/summary_metrics_test.json`](figures/summary_metrics_test.json).

### F1 vs latency (Methods 2–5)

![F1 vs latency on test set](figures/metric_vs_latency_test.png)

*Method 1 omitted (F1 ≈ 0.66, ≈137 ms — measures end-to-end generation, not a lightweight detector). Brown diamonds: Method 5 cascade configs; faint line shows the latency–quality tradeoff.*

### Precision–recall (Methods 2–5, zoomed)

![Precision–recall tradeoff on test set](figures/pr_scatter_test.png)

*Axes zoomed to 0.75–1.0. Method 1 sits at ≈(0.97 recall, 0.50 precision) and is omitted. Orange squares: classifier threshold sweep; green triangles: per-layer probes; purple ▼: probe stack sweep; brown ◆: cascade configs.*

## Takeaway

Self-reported N/A from the LLM is a weak sufficiency signal. A **single mid-network probe** (layer 15) captures most of what a classifier knows (AUROC 0.95 vs 0.97), at a fraction of the latency. A **probe-gated cascade** recovers most classifier F1 while routing only a small share of examples to the heavier model — a practical pattern for RAG systems that need fast abstention or routing.

## Reproducing results

Requires a GPU, Hugging Face access (Llama 3.1), and PyTorch. Large artifacts (activations, checkpoints, eval logs) are gitignored; regenerate locally:

```bash
pip install torch  # match your CUDA version
pip install -r requirements.txt

# 1. Dataset
python scripts/build_dataset.py

# 2. Train classifier & probes (needs activations — step 3 can run in parallel after dataset)
python scripts/train_classifier.py
python scripts/extract_activations.py
python scripts/train_probes.py
python scripts/train_probe_stack.py

# 3. Eval (methods 1–3) + method 4/5 scoring
python eval/eval_methods.py --split test
python eval/score_probe_stack.py --split test
python eval/score_method5_cascade.py --split test

# 4. Plots
python scripts/plot_results.py --split test --readme-figures
```

Published README figures are written to `figures/`; full-range plots go to `outputs/eval/plots/`.

## Repository layout

```
data/           HotpotQA → synthetic dataset builders
methods/        Shared training, eval, and plotting logic
scripts/        Dataset build, training, activation extraction, plotting
eval/           Eval orchestration (methods 1–3) and method 4/5 scoring
figures/        Published plots and summary metrics (for README)
analysis/       Exploratory notebooks/scripts (z2, z3)
```
