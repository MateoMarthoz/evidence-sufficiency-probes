---
name: Eval logging pipeline
overview: Add a test-split evaluation runner that scores all three methods and writes comprehensive raw logs to outputs/eval/ — no metrics, no plots. All analysis derived later from saved artifacts.
todos:
  - id: eval-io
    content: "Step 1: Add methods/eval_io.py and outputs/eval/ gitignore entry"
    status: completed
  - id: method2-3-scoring
    content: "Step 2: Add methods/method2_classify.py and methods/method3_probe.py (raw logits only)"
    status: completed
  - id: method1-generate
    content: "Step 3: Add methods/method1_generate.py (raw LLM completions + timing)"
    status: completed
  - id: eval-orchestrator
    content: "Step 4: Add scripts/eval_methods.py orchestrating all logging to outputs/eval/test/"
    status: completed
  - id: smoke-test
    content: "Step 5: Smoke test with --max-samples 50 and verify aligned ids across all JSONL files"
    status: completed
isProject: false
---

# Evaluation Logging Plan

## Goal

Run inference for methods 1–3 on **test** split only. Save every raw artifact needed for later analysis (PR curves, threshold sweeps, layer comparisons, efficiency, stratified breakdowns). **Do not compute metrics or generate plots.**

## Prerequisites (before eval)

- Rebuilt dataset ([`data/processed/test.jsonl`](data/processed/test.jsonl)) with current [`data/generate.py`](data/generate.py) (distractor cap)
- Trained artifacts:
  - [`outputs/classifier/checkpoint-best/`](outputs/classifier/checkpoint-best/)
  - [`outputs/probes/layer_*.pt`](outputs/probes/)
- Cached activations: [`outputs/activations/test/`](outputs/activations/test/) (from [`scripts/extract_activations.py`](scripts/extract_activations.py))
- HF auth for Llama (`meta-llama/Meta-Llama-3.1-8B-Instruct`)

## Architecture

```mermaid
flowchart LR
    testJsonl[data/processed/test.jsonl]
    evalScript[scripts/eval_methods.py]
    scoresDir[outputs/eval/]

    testJsonl --> evalScript
    evalScript --> scoresDir

    subgraph methods [Inference per method]
        m1[Method1_Llama_generate]
        m2[Method2_Classifier_forward]
        m3[Method3_Probe_logits_all_layers]
    end

    evalScript --> m1
    evalScript --> m2
    evalScript --> m3
```

## Output layout

```
outputs/eval/
  run_manifest.json          # run config, paths, model IDs, timestamps, env
  timing.json                # aggregate wall-clock per method + phase
  test/
    examples.jsonl           # ground truth + dataset metadata per row
    prompts.jsonl            # exact prompt string fed to each method per row
    method1.jsonl            # LLM raw generations
    classifier.jsonl         # classifier raw logits
    probes.jsonl             # probe raw logits, all 32 layers per row
```

Add `outputs/eval/` to [`.gitignore`](.gitignore).

## Row alignment

Every file keyed by `id` (synthetic row id, e.g. `5ae2b77e..._insufficient`). Same row order not required; merge on `id` later.

`examples.jsonl` is the canonical index — one row per test example with everything from the dataset plus derived fields.

---

## What to log per file

### `run_manifest.json` (once per run)

- `timestamp`, `split` (= test)
- Model IDs: Llama, ModernBERT
- Checkpoint paths: classifier, probes dir, activations dir
- Generation config: `max_new_tokens`, `temperature`, `do_sample`
- Tokenizer IDs used (Llama + ModernBERT)
- `MAX_TOKENS`, truncation policy reference
- CLI args, batch sizes
- `torch.cuda.get_device_name()` if available
- Row count

### `test/examples.jsonl` (one row per test example)

Copy from dataset JSONL plus normalized fields:

- `id`, `source_id`, `question`, `answer`, `label` (string), `y_true` (int 0/1)
- `evidence` (full sentence list as in dataset)
- `num_gold_in_evidence`, `num_distractors_in_evidence`, `num_gold_total`
- `type`, `level`

### `test/prompts.jsonl` (one row per example)

Exact text passed to models after truncation — **same string for all three methods**:

- `id`
- `prompt` (full string from `example_to_prompt(row, tokenizer, MAX_TOKENS)` using **Llama tokenizer** for truncation; log both if classifier tokenization differs)
- `llama_input_token_count`
- `classifier_input_token_count` (may differ due to tokenizer)
- `num_evidence_sentences_used` (after truncation)
- `was_truncated` (bool: fewer sentences than in dataset row)
- `prompt_char_length`

**Note:** Classifier and Llama may tokenize differently. Log separate token counts; use Llama-tokenizer prompt for method 1, ModernBERT prompt for method 2 (both built via same sentence list + [`methods/truncation.py`](methods/truncation.py), different tokenizers).

### `test/method1.jsonl` (LLM generation)

- `id`
- `raw_response` (full decoded completion after `Answer:`)
- `raw_response_stripped` (strip whitespace — convenience, not a metric)
- `output_token_count`
- `generation_time_sec` (per example)
- `finish_reason` if available from generate()
- `max_new_tokens` used

Do **not** parse N/A here — save raw text only; parsing logic comes later.

Optional flag `--method1-save-logprobs`: also log first-token logprobs for top-k tokens (enables future score sweeps without re-run). Off by default.

### `test/classifier.jsonl` (ModernBERT forward)

- `id`
- `logit_0`, `logit_1` (raw logits)
- `forward_time_sec` (per example, amortized from batch)

Do not save softmax probs — trivial to recompute from logits later.

### `test/probes.jsonl` (all layers)

**Long format** (one row per `id` × layer):

- `id`
- `layer` (0–31)
- `logit` (raw probe output before sigmoid)
- `probe_forward_time_sec` (per-example amortized; same for all layers if scored in one pass)

Score all 32 layers in one pass per example from cached activations in [`outputs/activations/test/layer_*.pt`](outputs/activations/test/).

### `timing.json` (aggregate)

- `method1_total_sec`, `method1_per_example_sec`
- `classifier_total_sec`, `classifier_per_example_sec`
- `probes_total_sec`, `probes_per_example_sec`
- `total_eval_sec`
- `num_examples`
- Per-phase start/end timestamps

Per-example times also live in the per-method JSONL files for finer analysis.

---

## Code structure

### New files

| File | Role |
|------|------|
| [`methods/eval_io.py`](methods/eval_io.py) | `write_jsonl`, `append_jsonl`, `write_manifest`, path helpers |
| [`methods/method1_generate.py`](methods/method1_generate.py) | Llama load, batched generation, per-row logging fields |
| [`methods/method2_classify.py`](methods/method2_classify.py) | Load classifier checkpoint, forward, return logits |
| [`methods/method3_probe.py`](methods/method3_probe.py) | Load probe weights + cached activations, score all layers |
| [`scripts/eval_methods.py`](scripts/eval_methods.py) | CLI orchestrator |

Reuse existing:
- [`methods/dataset.py`](methods/dataset.py) — `load_jsonl`, `example_to_prompt`, `example_to_label`
- [`methods/constants.py`](methods/constants.py)
- [`methods/prompt.py`](methods/prompt.py)

### `scripts/eval_methods.py` CLI

```
python scripts/eval_methods.py \
  --split test \
  --data-path data/processed/test.jsonl \
  --output-dir outputs/eval \
  --classifier-checkpoint outputs/classifier/checkpoint-best \
  --probes-dir outputs/probes \
  --activations-dir outputs/activations \
  --batch-size-llm 8 \
  --batch-size-classifier 8 \
  --max-new-tokens 32 \
  --max-samples None
```

Runs sequentially: write `examples.jsonl` → prompts → method1 → classifier → probes → manifest + timing.

Each method section is skippable via flags (`--skip-method1`, etc.) for partial re-runs.

---

## Method-specific notes

**Method 1:** Use same prompt as activation extraction ([`scripts/extract_activations.py`](scripts/extract_activations.py)) — raw prompt, no chat template. Greedy decode (`do_sample=False`). Low `max_new_tokens` (e.g. 32).

**Method 2:** Load from `checkpoint-best`. Use ModernBERT tokenizer for truncation + forward. No training.

**Method 3:** Requires pre-extracted `outputs/activations/test/`. Load `layer_XX.pt` + probe `state_dict` per layer. If activations missing, fail with clear error (do not re-extract inside eval script).

**Efficiency logging:** Wall-clock around each method's full loop. Log batch size and per-example amortized time. For probes, note in manifest that scoring uses **cached activations** (no Llama forward) — important for later efficiency comparisons.

---

## What we explicitly do NOT do

- No precision/recall/AUROC/F1 computation
- No threshold sweeps
- No N/A parsing (save raw response only)
- No plots
- No val split (test only per your choice)

---

## Implementation steps (one prompt each)

### Step 1 — `methods/eval_io.py`
Path helpers, JSONL writers, manifest/timing writers, `.gitignore` update.

### Step 2 — `methods/method2_classify.py` + `methods/method3_probe.py`
Classifier and probe scoring functions returning per-row dicts (logits only).

### Step 3 — `methods/method1_generate.py`
Llama generation with per-row timing and token counts.

### Step 4 — `scripts/eval_methods.py`
Orchestrate all methods, write all JSONL files + manifest + timing. Support `--skip-method*` and `--max-samples`.

### Step 5 — Smoke test
Run on `--max-samples 50`, verify all output files exist, row counts match, `id` sets align across files.