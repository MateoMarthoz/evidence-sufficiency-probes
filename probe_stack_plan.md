---
name: Probe stack method 4
overview: "Add Method 4 (linear stack over 32 per-layer probe logits): train on train activations in scripts/, score test via a new eval/score_probe_stack.py that writes probe_stack.jsonl without touching methods 1–3, then extend plotting with a purple diamond PR series (19 thresholds)."
todos:
  - id: probe-stack-module
    content: "Step 1: Add methods/probe_stack.py (logits matrix, train, apply, save/load)"
    status: completed
  - id: train-script
    content: "Step 2: Add scripts/train_probe_stack.py → outputs/probes/stack/"
    status: completed
  - id: eval-score
    content: "Step 3: Move eval_methods.py to eval/; add eval/score_probe_stack.py + probe_stack_path in eval_io"
    status: completed
  - id: plot-integration
    content: "Step 4: Extend plot_data.py and plot_results.py (purple diamonds, 19 thresholds, summary)"
    status: completed
  - id: smoke-test
    content: "Step 5: E2E smoke test without modifying methods 1–3 eval files"
    status: completed
isProject: false
---

# Probe Stack (Method 4) Plan

## Goal

Train a linear stacker `Linear(32, 1)` on per-layer probe **logits** (probes trained on train, unchanged). Score test by reading frozen [`outputs/eval/test/probes.jsonl`](outputs/eval/test/probes.jsonl) — **no re-run of methods 1–3**.

```mermaid
flowchart LR
    trainAct[activations/train]
    layerProbes[outputs/probes/layer_*.pt]
    trainScript[scripts/train_probe_stack.py]
    stackPt[outputs/probes/stack/stack.pt]

  trainAct --> trainScript
  layerProbes --> trainScript
  trainScript --> stackPt

    probesJsonl[outputs/eval/test/probes.jsonl]
    scoreScript[eval/score_probe_stack.py]
    stackJsonl[outputs/eval/test/probe_stack.jsonl]

  stackPt --> scoreScript
  probesJsonl --> scoreScript
  scoreScript --> stackJsonl

    plotScript[scripts/plot_results.py]
  stackJsonl --> plotScript
```

## Directory layout (after implementation)

```
scripts/
  train_probe_stack.py          # NEW — training only

eval/
  eval_methods.py               # MOVED from scripts/ (methods 1–3, unchanged behavior)
  score_probe_stack.py          # NEW — method 4 scoring only

methods/
  probe_stack.py                # NEW — shared train/apply/logits helpers
  eval_io.py                    # add probe_stack_path()

outputs/
  probes/stack/
    stack.pt                    # state_dict of Linear(32,1)
    metrics.json                # train/val AUROC, best epoch
  eval/test/
    probes.jsonl                # existing — untouched
    probe_stack.jsonl           # NEW — one row per example
```

Run from repo root (same `sys.path` pattern as existing scripts).

---

## Method 4 definition

**Input features (per example):** vector of 32 raw probe logits `[ℓ₀, …, ℓ₃₁]` from existing per-layer probes.

**Model:** `score = σ(w · logits + b)` — `nn.Linear(32, 1)`.

**Training data:** **train** split activations + existing [`outputs/probes/layer_*.pt`](outputs/probes/). Build logits by running each layer probe on cached activations (same logic as [`methods/method3_probe.py`](methods/method3_probe.py), but batched into `(n, 32)` matrix).

**Model selection:** best checkpoint by **val AUROC** (mirror [`scripts/train_probes.py`](scripts/train_probes.py): BCEWithLogitsLoss, Adam, default 10 epochs, batch 256, lr 1e-3).

**Test scoring:** read `probes.jsonl`, pivot to `(n, 32)` logits, apply saved stack, write `probe_stack.jsonl`.

---

## Output contract: `probe_stack.jsonl`

One row per example, aligned on `id` with [`examples.jsonl`](methods/eval_io.py):

```json
{"id": "...", "logit": 1.23, "score_time_sec": 0.0}
```

- `logit` — raw stack output (plot derives `σ(logit)` and sweeps [`THRESHOLDS`](methods/metrics.py) = `linspace(0.05, 0.95, 19)`)
- No softmax probs stored (same philosophy as per-layer probes)

---

## Plot changes

Extend [`scripts/plot_results.py`](scripts/plot_results.py) PR scatter:

| Series | Points | Color | Marker |
|--------|--------|-------|--------|
| Method 4: Probe stack | **19** (threshold sweep) | `#9467bd` purple | `D` diamond |

- Same `alpha`, size 60 as classifier
- **Optional file:** if `probe_stack.jsonl` missing, skip series (methods 1–3 plots unchanged)
- Update `EXPECTED_PR_SCATTER_POINTS` when stack present: `1 + 19 + 32 + 19 = 71`
- [`write_summary_metrics`](scripts/plot_results.py): add `method4_probe_stack` block (AUROC, best-F1 threshold, beats-classifier flags)
- Efficiency plot: optional 4th point at same probe latency as method 3 (stack is negligible extra CPU)

---

## What we do NOT change

- No method 5 / cascade
- [`eval/eval_methods.py`](scripts/eval_methods.py) behavior for methods 1–3 unchanged (only moved path)
- Do not rewrite `method1.jsonl`, `classifier.jsonl`, `probes.jsonl`, or `timing.json` from `score_probe_stack.py`
- Do not add method 4 inside `eval_methods.py` orchestrator (separate script = incremental eval)

---

## Implementation steps (one prompt each)

### Step 1 — `methods/probe_stack.py`

**Prompt:** *"Implement probe stack plan Step 1."*

Add [`methods/probe_stack.py`](methods/probe_stack.py):

- `build_layer_logits_matrix(rows, probes_dir, activations_dir, split)` → `(n, 32)` numpy logits + labels
  - Reuse probe loading from [`methods/method3_probe.py`](methods/method3_probe.py) (`load_probes`, activation indexing)
- `ProbeStack` / train loop: `nn.Linear(NUM_LLAMA_LAYERS, 1)`, BCE, best-by-val-AUROC
- `apply_stack(logits_matrix, stack)` → raw logits `(n,)`
- `save_stack(output_dir)` / `load_stack(path)` helpers

Port `binary_auroc` usage from [`methods/metrics.py`](methods/metrics.py) (don't duplicate).

**Done when:** unit smoke `build_layer_logits_matrix` + `apply_stack` import cleanly.

---

### Step 2 — `scripts/train_probe_stack.py`

**Prompt:** *"Implement probe stack plan Step 2."*

CLI (mirror `train_probes.py` flags where sensible):

```bash
python scripts/train_probe_stack.py \
  --activations-dir outputs/activations \
  --probes-dir outputs/probes \
  --output-dir outputs/probes/stack \
  --epochs 10 --batch-size 256 --learning-rate 1e-3
```

- Train on **train** logits, validate on **val** logits
- Write `stack.pt` + `metrics.json` (val AUROC, best epoch, hyperparams)

**Done when:** `outputs/probes/stack/stack.pt` exists after run on machine with activations.

---

### Step 3 — `eval/` directory + `score_probe_stack.py`

**Prompt:** *"Implement probe stack plan Step 3."*

- Move [`scripts/eval_methods.py`](scripts/eval_methods.py) → [`eval/eval_methods.py`](eval/eval_methods.py) (fix `ROOT` path insert if needed)
- Add [`eval/score_probe_stack.py`](eval/score_probe_stack.py):

```bash
python eval/score_probe_stack.py \
  --eval-dir outputs/eval \
  --split test \
  --stack-path outputs/probes/stack/stack.pt
```

- Add `probe_stack_path()` to [`methods/eval_io.py`](methods/eval_io.py)
- Load `examples.jsonl` (canonical `id` order) + `probes.jsonl`
- Validate id sets match; pivot 32 logits per id
- Apply stack; write **only** `probe_stack.jsonl`
- Print row count + val AUROC from `metrics.json` for reference

**Done when:** `outputs/eval/test/probe_stack.jsonl` exists with `n` rows matching examples, methods 1–3 files untouched.

---

### Step 4 — Plot integration

**Prompt:** *"Implement probe stack plan Step 4."*

- [`methods/plot_data.py`](methods/plot_data.py): add optional `probe_stack_scores: np.ndarray | None`; load from `probe_stack.jsonl` if present (`sigmoid(logit)`)
- [`scripts/plot_results.py`](scripts/plot_results.py):
  - PR scatter: Method 4 series (purple diamonds, 19 threshold points)
  - Summary JSON: `method4_probe_stack` section
  - Smoke check: 71 PR points when stack file present
  - Skip method 4 gracefully when file absent

**Done when:** `python scripts/plot_results.py` produces updated PR plot with purple series.

---

### Step 5 — End-to-end smoke test

**Prompt:** *"Implement probe stack plan Step 5."*

On machine with existing eval artifacts:

```bash
python scripts/train_probe_stack.py
python eval/score_probe_stack.py --eval-dir outputs/eval --split test
python scripts/plot_results.py --eval-dir outputs/eval --split test
```

Verify:

- Methods 1–3 JSONL unchanged (mtime or diff)
- `probe_stack.jsonl` row count = examples count
- PR plot has 71 points; purple series visible
- `summary_metrics_test.json` includes `method4_probe_stack`

---

## Run order (reference)

```bash
# one-time training (needs activations train + val)
python scripts/train_probe_stack.py

# score test only (needs existing probes.jsonl + stack.pt)
python eval/score_probe_stack.py

# replot all methods
python scripts/plot_results.py
```
