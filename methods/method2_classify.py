"""ModernBERT classifier scoring for evaluation logging."""

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from methods.constants import MAX_TOKENS
from methods.dataset import example_to_prompt


class _ClassifierScoringDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_tokens: int = MAX_TOKENS):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        text = example_to_prompt(row, self.tokenizer, self.max_tokens)
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_tokens,
            padding=False,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "id": row["id"],
        }


def _collate_classifier_batch(batch: list[dict], collator: DataCollatorWithPadding) -> dict:
    model_batch = collator(
        [{"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]} for item in batch]
    )
    model_batch["id"] = [item["id"] for item in batch]
    return model_batch


def load_classifier(
    checkpoint_dir: Path | str,
    device: torch.device | None = None,
) -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    checkpoint_dir = Path(checkpoint_dir)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.to(device)
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def score_classifier(
    rows: list[dict],
    checkpoint_dir: Path | str,
    batch_size: int = 8,
    device: torch.device | None = None,
    max_tokens: int = MAX_TOKENS,
) -> list[dict]:
    """Score rows with the fine-tuned classifier; return raw logits per row."""
    if not rows:
        return []

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer, model = load_classifier(checkpoint_dir, device=device)
    dataset = _ClassifierScoringDataset(rows, tokenizer, max_tokens=max_tokens)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: _collate_classifier_batch(batch, collator),
    )

    results: list[dict] = []
    start = time.perf_counter()

    for batch in tqdm(loader, desc="classifier", unit="batch"):
        batch_start = time.perf_counter()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu()
        batch_elapsed = time.perf_counter() - batch_start
        per_example_time = batch_elapsed / len(batch["id"])

        for row_id, row_logits in zip(batch["id"], logits):
            results.append(
                {
                    "id": row_id,
                    "logit_0": float(row_logits[0]),
                    "logit_1": float(row_logits[1]),
                    "forward_time_sec": per_example_time,
                }
            )

    _ = time.perf_counter() - start
    return results
