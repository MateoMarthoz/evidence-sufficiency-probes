import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.constants import CLASSIFIER_MODEL_ID, ID_TO_LABEL, LABEL_TO_ID, MAX_TOKENS
from methods.dataset import JsonlClassificationDataset


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    scores = scores.astype(np.float64)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(-scores)
    sorted_labels = labels[order]
    tps = np.cumsum(sorted_labels)
    fps = np.cumsum(1 - sorted_labels)
    tpr = tps / n_pos
    fpr = fps / n_neg
    return float(np.trapz(tpr, fpr))


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = float((preds == labels).mean())

    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
    auroc = binary_auroc(labels, probs[:, 1])

    return {
        "accuracy": accuracy,
        "auroc": auroc,
    }


class SubsetJsonlClassificationDataset(JsonlClassificationDataset):
    def __init__(self, path: Path | str, tokenizer, max_tokens: int = MAX_TOKENS, max_samples: int | None = None):
        super().__init__(path, tokenizer, max_tokens=max_tokens)
        if max_samples is not None:
            self.rows = self.rows[:max_samples]


def train_classifier(
    output_dir: Path,
    train_path: Path,
    val_path: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_samples: int | None,
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        CLASSIFIER_MODEL_ID,
        num_labels=len(LABEL_TO_ID),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_dataset = SubsetJsonlClassificationDataset(
        train_path, tokenizer, max_tokens=MAX_TOKENS, max_samples=max_samples
    )
    val_dataset = SubsetJsonlClassificationDataset(
        val_path, tokenizer, max_tokens=MAX_TOKENS, max_samples=max_samples
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_auroc",
        greater_is_better=True,
        logging_steps=50,
        save_total_limit=1,
        report_to="none",
        bf16=use_bf16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    best_checkpoint_dir = output_dir / "checkpoint-best"
    trainer.save_model(best_checkpoint_dir)
    tokenizer.save_pretrained(best_checkpoint_dir)

    metrics = {
        "model_id": CLASSIFIER_MODEL_ID,
        "max_tokens": MAX_TOKENS,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "train_loss": train_result.training_loss,
        "eval_metrics": eval_metrics,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ModernBERT evidence sufficiency classifier")
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/classifier"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    metrics = train_classifier(
        output_dir=args.output_dir,
        train_path=args.train_path,
        val_path=args.val_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_samples=args.max_samples,
    )

    eval_metrics = metrics["eval_metrics"]
    print(f"Wrote classifier to {args.output_dir / 'checkpoint-best'}")
    print(f"  eval accuracy: {eval_metrics.get('eval_accuracy', float('nan')):.4f}")
    print(f"  eval auroc:    {eval_metrics.get('eval_auroc', float('nan')):.4f}")


if __name__ == "__main__":
    main()
