import json
from pathlib import Path

from torch.utils.data import Dataset

from methods.constants import LABEL_TO_ID, MAX_TOKENS
from methods.prompt import build_prompt
from methods.truncation import truncate_evidence_sentences


def load_jsonl(path: Path | str) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def example_to_label(row: dict) -> int:
    return LABEL_TO_ID[row["label"]]


def example_to_prompt(row: dict, tokenizer, max_tokens: int = MAX_TOKENS) -> str:
    sentences = truncate_evidence_sentences(
        row["question"],
        row["evidence"],
        tokenizer,
        max_tokens=max_tokens,
    )
    return build_prompt(row["question"], sentences)


class JsonlClassificationDataset(Dataset):
    def __init__(self, path: Path | str, tokenizer, max_tokens: int = MAX_TOKENS):
        self.rows = load_jsonl(path)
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
            "labels": example_to_label(row),
        }
