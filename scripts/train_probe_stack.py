import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.method3_probe import load_activation_ids
from methods.probe_stack import build_layer_logits_matrix, save_stack, train_probe_stack


def train_probe_stack_from_activations(
    activations_dir: Path,
    probes_dir: Path,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> dict:
    train_rows = [{"id": row_id} for row_id in load_activation_ids(activations_dir, "train")]
    val_rows = [{"id": row_id} for row_id in load_activation_ids(activations_dir, "val")]

    print(f"Building train logits matrix ({len(train_rows)} examples)...")
    train_logits, train_labels = build_layer_logits_matrix(
        train_rows,
        probes_dir=probes_dir,
        activations_dir=activations_dir,
        split="train",
        device=device,
    )

    print(f"Building val logits matrix ({len(val_rows)} examples)...")
    val_logits, val_labels = build_layer_logits_matrix(
        val_rows,
        probes_dir=probes_dir,
        activations_dir=activations_dir,
        split="val",
        device=device,
    )

    print("Training probe stack...")
    stack, results = train_probe_stack(
        train_logits=train_logits,
        train_labels=train_labels,
        val_logits=val_logits,
        val_labels=val_labels,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stack_path = save_stack(stack, output_dir)

    metrics = {
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "best_epoch": results["best_epoch"],
        "val_loss": results["val_loss"],
        "val_accuracy": results["val_accuracy"],
        "val_auroc": results["val_auroc"],
        "epochs": results["epochs"],
        "batch_size": results["batch_size"],
        "learning_rate": results["learning_rate"],
        "stack_path": str(stack_path),
        "history": results["history"],
    }

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train linear stack over per-layer probe logits"
    )
    parser.add_argument("--activations-dir", type=Path, default=Path("outputs/activations"))
    parser.add_argument("--probes-dir", type=Path, default=Path("outputs/probes"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/probes/stack"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    metrics = train_probe_stack_from_activations(
        activations_dir=args.activations_dir,
        probes_dir=args.probes_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=torch.device(args.device),
    )

    print(f"Wrote stack to {args.output_dir / 'stack.pt'}")
    print(f"  val AUROC: {metrics['val_auroc']:.4f} (epoch {metrics['best_epoch']})")


if __name__ == "__main__":
    main()
