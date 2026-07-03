---

name: Plotting pipeline
overview: Add a CPU-only plotting pipeline that reads outputs/eval/test/*.jsonl, derives scores and metrics at plot time, and writes figures to outputs/eval/plots/. No model inference; no README in this pass.
todos:

- id: parsing-metrics
content: "Step 1: Add methods/parsing.py and methods/metrics.py; add matplotlib to requirements.txt"
status: pending
  - id: plot-data
    content: "Step 2: Add methods/plot_data.py — load eval JSONL, merge on id, derive scores"
    status: completed
- id: pr-scatter
content: "Step 3: Add scripts/plot_results.py with PR scatter plot (hero figure)"
status: completed
- id: secondary-plots
content: "Step 4: Add probe-by-layer line plot, efficiency scatter, and summary_metrics JSON to plot_results.py"
status: completed
- id: smoke-test
content: "Step 5: Smoke-run plot_results.py on outputs/eval/test; verify artifacts and parsing checks"
status: completed
isProject: false

---



# Plotting Pipeline Plan



## Goal

After `[scripts/eval_methods.py](scripts/eval_methods.py)` has run, regenerate all analysis figures from saved logs — **no metrics in eval, no model inference in plotting**.

```bash
python scripts/plot_results.py \
  --eval-dir outputs/eval \
  --split test \
  --output-dir outputs/eval/plots
```



## Prerequisites

- Completed eval run: `[outputs/eval/test/](outputs/eval/)` with `examples.jsonl`, `method1.jsonl`, `classifier.jsonl`, `probes.jsonl`
- `[outputs/eval/timing.json](outputs/eval/timing.json)` for efficiency plot



## Architecture

```mermaid
flowchart LR
    evalLogs[outputs/eval/test/*.jsonl]
    plotData[methods/plot_data.py]
    metrics[methods/metrics.py]
    parsing[methods/parsing.py]
    plotScript[scripts/plot_results.py]
    figures[outputs/eval/plots/]

    evalLogs --> plotData
    plotData --> plotScript
    metrics --> plotScript
    parsing --> plotScript
    plotScript --> figures
```





## New files


| File                                                 | Role                                         |
| ---------------------------------------------------- | -------------------------------------------- |
| `[methods/parsing.py](methods/parsing.py)`           | Method 1 N/A parsing from `raw_response`     |
| `[methods/metrics.py](methods/metrics.py)`           | PR sweeps, AUROC, F1, best-threshold helpers |
| `[methods/plot_data.py](methods/plot_data.py)`       | Load/merge eval JSONL; return aligned scores |
| `[scripts/plot_results.py](scripts/plot_results.py)` | CLI + matplotlib figures                     |


Reuse `[methods/eval_io.py](methods/eval_io.py)` path helpers. Port logic from `[z2_method_comparison.py](z2_method_comparison.py)` and `binary_auroc` from `[scripts/train_probes.py](scripts/train_probes.py)`.

## Output layout

```
outputs/eval/plots/
  pr_scatter_test.png
  probe_metrics_by_layer_test.png
  metric_vs_latency_test.png
  summary_metrics_test.json
```



## Score derivation (plot time only)

```python
# Method 1 — hard parse
score = 0.0 if parse_is_na(raw_response) else 1.0

# Method 2 — softmax
prob_sufficient = softmax([logit_0, logit_1])[1]

# Method 3 — per layer
prob_sufficient = sigmoid(logit)   # shape (32, n_examples)
```

Constants:

```python
THRESHOLDS = np.linspace(0.05, 0.95, 19)
PROBE_THRESHOLD = 0.5
```

Positive class = **sufficient** (`y_true == 1`).

## Figures



### 1. `pr_scatter_{split}.png` (hero)


| Series               | Points                     | Marker | Color     |
| -------------------- | -------------------------- | ------ | --------- |
| Method 1: Llama N/A  | 1                          | `o`    | `#1f77b4` |
| Method 2: Classifier | 19 (threshold sweep)       | `s`    | `#ff7f0e` |
| Method 3: Probes     | 32 (one per layer @ t=0.5) | `^`    | `#2ca02c` |


Same color + marker within each method. Method 1 point slightly larger (`s=120`). Axes: Recall (sufficient) vs Precision (sufficient).

### 2. `probe_metrics_by_layer_{split}.png`

Line plot: AUROC per layer (primary); F1 @ t=0.5 per layer (dashed).

### 3. `metric_vs_latency_{split}.png`

3 points — F1 vs per-example latency from `timing.json` at canonical operating points (Method 1: hard parse; Method 2: best-F1 threshold; Method 3: best-AUROC layer @ t=0.5). Note: probe latency is scoring-only (cached activations).

### 4. `summary_metrics_{split}.json`

Structured metrics table for later README — not a plot.

---



## What we explicitly do NOT do

- No README or `docs/figures/` (later pass)
- No changes to `[scripts/eval_methods.py](scripts/eval_methods.py)`
- No re-running inference
- No stratified plots, confusion matrices, or coalition probes

---



## Implementation steps (one prompt each)



### Step 1 — `methods/parsing.py` + `methods/metrics.py`

**Prompt:** *"Implement plotting plan Step 1."*

- Add `[methods/parsing.py](methods/parsing.py)`:
  - `parse_is_na(raw: str) -> bool` — port regex from `[z2_method_comparison.py](z2_method_comparison.py)`
  - `parse_sufficiency_from_answer(raw: str) -> str`
  - `check_parse_examples()` with the same test cases as `z2_method_comparison.py`
- Add `[methods/metrics.py](methods/metrics.py)`:
  - `THRESHOLDS`, `PROBE_THRESHOLD` constants
  - `precision_recall_at_threshold`, `precision_recall_over_thresholds`
  - `binary_auroc` (port from `[scripts/train_probes.py](scripts/train_probes.py)`, no sklearn)
  - `f1_at_threshold`, `best_f1_threshold`
- Add `matplotlib>=3.8` to `[requirements.txt](requirements.txt)`

**Done when:** `python -c "from methods.parsing import check_parse_examples; check_parse_examples()"` passes.

---



### Step 2 — `methods/plot_data.py`

**Prompt:** *"Implement plotting plan Step 2."*

- Add `[methods/plot_data.py](methods/plot_data.py)`:
  - `load_eval_split(eval_dir, split) -> EvalScores` dataclass or typed dict with:
    - `ids: list[str]` (canonical order from `examples.jsonl`)
    - `y_true: np.ndarray`
    - `method1_scores: np.ndarray` (0/1 hard scores)
    - `classifier_scores: np.ndarray` (P(sufficient) per example)
    - `probe_scores: np.ndarray` shape `(NUM_LLAMA_LAYERS, n_examples)` (sigmoid logits)
    - `timing: dict | None` from `timing.json`
  - Use path helpers from `[methods/eval_io.py](methods/eval_io.py)`
  - Validate: equal `id` sets across examples / method1 / classifier; `len(probes) == n * 32`
  - Pivot probes long format (`id`, `layer`, `logit`) to per-layer arrays aligned to example order

**Done when:** `load_eval_split(Path("outputs/eval"), "test")` returns aligned arrays without error (on machine with eval output).

---



### Step 3 — `scripts/plot_results.py` (PR scatter only)

**Prompt:** *"Implement plotting plan Step 3."*

- Add `[scripts/plot_results.py](scripts/plot_results.py)` skeleton:
  - CLI: `--eval-dir`, `--split`, `--output-dir`
  - Call `load_eval_split`, print sanity stats (`n_examples`, Method 1 N/A rate)
- Implement `plot_pr_scatter(scores, output_path)`:
  - Method 1: 1 point via `precision_recall_at_threshold` at t=0.5 on 0/1 scores
  - Method 2: 19 points via threshold sweep on classifier probs
  - Method 3: 32 points — one per layer at `PROBE_THRESHOLD`
  - Styling per figure spec above; `dpi=200`, `matplotlib.use("Agg")`
- Write `pr_scatter_{split}.png`

**Done when:** `python scripts/plot_results.py` produces `outputs/eval/plots/pr_scatter_test.png`.

---



### Step 4 — Secondary plots + summary JSON

**Prompt:** *"Implement plotting plan Step 4."*

Extend `[scripts/plot_results.py](scripts/plot_results.py)`:

- `plot_probe_metrics_by_layer` → `probe_metrics_by_layer_{split}.png`
- `plot_metric_vs_latency` → `metric_vs_latency_{split}.png` (skip missing methods gracefully)
- `write_summary_metrics` → `summary_metrics_{split}.json`
- Add `--plots` flag: `all` (default), or comma-separated `pr_scatter,probe_layers,efficiency,summary`

**Done when:** all four artifacts generate from one CLI invocation.

---



### Step 5 — Smoke test

**Prompt:** *"Implement plotting plan Step 5."*

- Run `python scripts/plot_results.py --eval-dir outputs/eval --split test`
- Verify:
  - 4 files under `outputs/eval/plots/`
  - `summary_metrics_test.json` has keys for method1/2/3
  - PR scatter has 52 points total (1 + 19 + 32)
  - `check_parse_examples()` still passes
- Print row counts and file paths to stdout

**Done when:** smoke test passes on full test eval output.