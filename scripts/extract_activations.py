import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.constants import (
    LABEL_TO_ID,
    LLAMA_HIDDEN_DIM,
    LLAMA_MODEL_ID,
    MAX_TOKENS,
    NUM_LLAMA_LAYERS,
)
from methods.dataset import example_to_label, example_to_prompt, load_jsonl
from methods.truncation import truncate_evidence_sentences

SPLIT_TO_PATH = {
    "train": "data/processed/train.jsonl",
    "val": "data/processed/val.jsonl",
    "test": "data/processed/test.jsonl",
}


class PromptDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], tokenizer):
        self.rows = rows
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        text = example_to_prompt(row, self.tokenizer, MAX_TOKENS)
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_TOKENS,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "label": example_to_label(row),
            "id": row["id"],
        }


def collate_batch(batch: list[dict], pad_token_id: int) -> dict:
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    labels = []
    ids = []

    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
        attention_mask.append(item["attention_mask"] + [0] * pad_len)
        labels.append(item["label"])
        ids.append(item["id"])

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "ids": ids,
    }


@torch.inference_mode()
def extract_activations(
    split: str,
    batch_size: int,
    max_samples: int | None,
    output_dir: Path,
) -> None:
    if split not in SPLIT_TO_PATH:
        raise ValueError(f"Unknown split {split!r}; expected one of {list(SPLIT_TO_PATH)}")

    rows = load_jsonl(ROOT / SPLIT_TO_PATH[split])
    if max_samples is not None:
        rows = rows[:max_samples]

    num_examples = len(rows)
    if num_examples == 0:
        raise ValueError(f"No examples found for split {split!r}")

    tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = next(model.parameters()).device

    truncation_count = sum(
        len(truncate_evidence_sentences(row["question"], row["evidence"], tokenizer, MAX_TOKENS))
        < len(row["evidence"])
        for row in rows
    )

    dataset = PromptDataset(rows, tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
    )

    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    layer_buffers = {
        layer_idx: torch.zeros(num_examples, LLAMA_HIDDEN_DIM, dtype=torch.float16)
        for layer_idx in range(NUM_LLAMA_LAYERS)
    }
    labels_buffer = torch.zeros(num_examples, dtype=torch.long)
    all_ids: list[str] = []

    offset = 0
    for batch in tqdm(dataloader, desc=f"extract {split}"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        batch_size_actual = input_ids.shape[0]

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        last_token_indices = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(batch_size_actual, device=device)

        for layer_idx in range(NUM_LLAMA_LAYERS):
            hidden = outputs.hidden_states[layer_idx + 1]
            final_token_hidden = hidden[batch_indices, last_token_indices, :]
            layer_buffers[layer_idx][offset : offset + batch_size_actual] = (
                final_token_hidden.detach().cpu().to(torch.float16)
            )

        labels_buffer[offset : offset + batch_size_actual] = batch["labels"]
        all_ids.extend(batch["ids"])
        offset += batch_size_actual

    for layer_idx in range(NUM_LLAMA_LAYERS):
        torch.save(layer_buffers[layer_idx], split_dir / f"layer_{layer_idx:02d}.pt")

    torch.save(labels_buffer, split_dir / "labels.pt")
    with (split_dir / "ids.json").open("w", encoding="utf-8") as f:
        json.dump(all_ids, f, indent=2)
        f.write("\n")

    meta = {
        "split": split,
        "model_id": LLAMA_MODEL_ID,
        "max_tokens": MAX_TOKENS,
        "num_examples": num_examples,
        "batch_size": batch_size,
        "num_layers": NUM_LLAMA_LAYERS,
        "hidden_dim": LLAMA_HIDDEN_DIM,
        "truncation_count": truncation_count,
        "label_to_id": LABEL_TO_ID,
    }
    with (split_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"Wrote activations to {split_dir}")
    print(f"  examples: {num_examples}")
    print(f"  truncated: {truncation_count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Llama final-token activations")
    parser.add_argument("--split", choices=list(SPLIT_TO_PATH), required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/activations"))
    args = parser.parse_args()

    extract_activations(
        split=args.split,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
