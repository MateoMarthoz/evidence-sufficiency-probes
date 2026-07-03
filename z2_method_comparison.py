# %%
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from methods.constants import (
    CLASSIFIER_MODEL_ID,
    ID_TO_LABEL,
    LABEL_TO_ID,
    LLAMA_HIDDEN_DIM,
    LLAMA_MODEL_ID,
    MAX_TOKENS,
    NUM_LLAMA_LAYERS,
)
from methods.dataset import JsonlClassificationDataset, example_to_prompt, load_jsonl

ROOT = Path(__file__).resolve().parent
TEST_PATH = ROOT / "data/processed/test.jsonl"
ACTIVATIONS_DIR = ROOT / "outputs/activations"
PROBES_DIR = ROOT / "outputs/probes"
CLASSIFIER_DIR = ROOT / "outputs/classifier/checkpoint-best"
METHOD1_CACHE = ROOT / "outputs/method1_test_answers.jsonl"
PLOT_PATH = ROOT / "outputs/method_comparison_pr.png"

POSITIVE_LABEL = LABEL_TO_ID["sufficient"]
PROBE_THRESHOLD = 0.5
CLASSIFIER_THRESHOLDS = np.linspace(0.05, 0.95, 19)

# Method 1: Llama answers the prompt; we treat N/A as "insufficient".
_NA_ANSWER = re.compile(r"^n\s*/\s*a(?:\b|[.\s—–-])", re.IGNORECASE)


def parse_is_na(raw: str) -> bool:
    text = raw.strip()
    if not text:
        return True
    first_line = text.splitlines()[0].strip()
    return bool(_NA_ANSWER.match(first_line))


def parse_sufficiency_from_answer(raw: str) -> str:
    return "insufficient" if parse_is_na(raw) else "sufficient"


def labels_from_rows(rows: list[dict]) -> np.ndarray:
    return np.array([LABEL_TO_ID[row["label"]] for row in rows], dtype=np.int64)


def precision_recall_at_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    preds = scores >= threshold
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def precision_recall_over_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    precisions = []
    recalls = []
    for threshold in thresholds:
        p, r = precision_recall_at_threshold(y_true, scores, threshold)
        precisions.append(p)
        recalls.append(r)
    return np.array(precisions), np.array(recalls)


# %%
def score_probes_on_test() -> tuple[np.ndarray, list[np.ndarray]]:
    split_dir = ACTIVATIONS_DIR / "test"
    labels = torch.load(split_dir / "labels.pt", map_location="cpu").numpy().astype(np.int64)

    layer_scores: list[np.ndarray] = []
    for layer_idx in tqdm(range(NUM_LLAMA_LAYERS), desc="probe layers"):
        features = torch.load(split_dir / f"layer_{layer_idx:02d}.pt", map_location="cpu").float()
        probe = nn.Linear(LLAMA_HIDDEN_DIM, 1)
        probe.load_state_dict(torch.load(PROBES_DIR / f"layer_{layer_idx:02d}.pt", map_location="cpu"))
        probe.eval()
        with torch.no_grad():
            logits = probe(features).squeeze(-1)
            scores = torch.sigmoid(logits).numpy()
        layer_scores.append(scores)

    return labels, layer_scores


# %%
def score_classifier_on_test(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    dataset = JsonlClassificationDataset(TEST_PATH, tokenizer, max_tokens=MAX_TOKENS)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collator)

    all_labels: list[int] = []
    all_scores: list[float] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="classifier"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1)[:, POSITIVE_LABEL].cpu().numpy()

            all_labels.extend(labels.tolist())
            all_scores.extend(probs.tolist())

    return np.array(all_labels, dtype=np.int64), np.array(all_scores, dtype=np.float64)


# %%
def _load_method1_cache() -> dict[str, str]:
    if not METHOD1_CACHE.exists():
        return {}
    cached: dict[str, str] = {}
    with METHOD1_CACHE.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                cached[row["id"]] = row["raw_answer"]
    return cached


def _append_method1_cache(row_id: str, raw_answer: str) -> None:
    METHOD1_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with METHOD1_CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": row_id, "raw_answer": raw_answer}, ensure_ascii=False) + "\n")


@torch.inference_mode()
def generate_method1_answers(rows: list[dict], batch_size: int = 8, max_new_tokens: int = 32) -> list[str]:
    cached = _load_method1_cache()
    pending = [row for row in rows if row["id"] not in cached]

    if pending:
        tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_ID)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        model.eval()

        for start in tqdm(range(0, len(pending), batch_size), desc="llama generate"):
            batch_rows = pending[start : start + batch_size]
            prompts = [example_to_prompt(row, tokenizer, MAX_TOKENS) for row in batch_rows]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
            )
            encoded = {k: v.to(model.device) for k, v in encoded.items()}

            outputs = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

            input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
            for row, output_ids, input_len in zip(batch_rows, outputs, input_lengths):
                completion = tokenizer.decode(output_ids[input_len:], skip_special_tokens=True)
                cached[row["id"]] = completion
                _append_method1_cache(row["id"], completion)

    return [cached[row["id"]] for row in rows]


def load_method1_answers(rows: list[dict]) -> list[str]:
    cached = _load_method1_cache()
    missing = [row["id"] for row in rows if row["id"] not in cached]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} method-1 answers in {METHOD1_CACHE}. "
            "Run generate_method1_answers first."
        )
    return [cached[row["id"]] for row in rows]


def score_method1_from_cache(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    raw_answers = load_method1_answers(rows)
    y_true = labels_from_rows(rows)
    scores = np.array(
        [0.0 if parse_is_na(answer) else 1.0 for answer in raw_answers],
        dtype=np.float64,
    )
    return y_true, scores


def score_method1_on_test(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    raw_answers = generate_method1_answers(rows)
    y_true = labels_from_rows(rows)
    scores = np.array(
        [0.0 if parse_is_na(answer) else 1.0 for answer in raw_answers],
        dtype=np.float64,
    )
    return y_true, scores


# %%
def plot_precision_recall(
    method_points: dict[str, tuple[np.ndarray, np.ndarray, str, str]],
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))

    for method_name, (precisions, recalls, color, marker) in method_points.items():
        ax.scatter(
            recalls,
            precisions,
            c=color,
            marker=marker,
            s=60,
            alpha=0.85,
            label=method_name,
        )

    ax.set_xlabel("Recall (sufficient)")
    ax.set_ylabel("Precision (sufficient)")
    ax.set_title("Precision–Recall tradeoff on test set")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"Wrote plot to {PLOT_PATH}")


def _check_parse_examples() -> None:
    examples = [
        ("N/A", "insufficient"),
        ("n/a.", "insufficient"),
        ("N/A — if there is not enough information in the evidence.", "insufficient"),
        ("yes", "sufficient"),
        ("Chief of Protocol", "sufficient"),
        ("Scott Derrickson\nExtra explanation we ignore.", "sufficient"),
        ("", "insufficient"),
    ]

    for raw, expected in examples:
        got = parse_sufficiency_from_answer(raw)
        assert got == expected, f"{raw!r} -> {got}, expected {expected}"

    print("parse_sufficiency_from_answer checks passed")


def plot_comparison(rows: list[dict] | None = None, *, use_cache: bool = True) -> None:
    rows = load_jsonl(TEST_PATH) if rows is None else rows
    y_true = labels_from_rows(rows)

    probe_labels, layer_scores = score_probes_on_test()
    assert np.array_equal(probe_labels, y_true)

    classifier_labels, classifier_scores = score_classifier_on_test(rows)
    assert np.array_equal(classifier_labels, y_true)

    if use_cache:
        method1_labels, method1_scores = score_method1_from_cache(rows)
    else:
        method1_labels, method1_scores = score_method1_on_test(rows)
    assert np.array_equal(method1_labels, y_true)

    probe_precisions = []
    probe_recalls = []
    for scores in layer_scores:
        p, r = precision_recall_at_threshold(y_true, scores, PROBE_THRESHOLD)
        probe_precisions.append(p)
        probe_recalls.append(r)

    classifier_precisions, classifier_recalls = precision_recall_over_thresholds(
        y_true,
        classifier_scores,
        CLASSIFIER_THRESHOLDS,
    )

    method1_precisions, method1_recalls = precision_recall_over_thresholds(
        y_true,
        method1_scores,
        np.array([0.5]),
    )

    plot_precision_recall(
        {
            "Method 1: Llama N/A": (
                np.array(method1_precisions),
                np.array(method1_recalls),
                "#1f77b4",
                "o",
            ),
            "Method 2: Classifier": (
                classifier_precisions,
                classifier_recalls,
                "#ff7f0e",
                "s",
            ),
            "Method 3: Probes": (
                np.array(probe_precisions),
                np.array(probe_recalls),
                "#2ca02c",
                "^",
            ),
        }
    )


def main() -> None:
    _check_parse_examples()
    plot_comparison(use_cache=False)


# %%
# Regenerate the plot from cache (no Llama generation). ~2 min for classifier + probes.
if __name__ == "__main__":
    plot_comparison()
