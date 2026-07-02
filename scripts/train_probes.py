import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.constants import LLAMA_HIDDEN_DIM, NUM_LLAMA_LAYERS


def load_split_activations(activations_dir: Path, split: str) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    split_dir = activations_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing activation split directory: {split_dir}")

    layers = {
        layer_idx: torch.load(split_dir / f"layer_{layer_idx:02d}.pt", map_location="cpu")
        for layer_idx in range(NUM_LLAMA_LAYERS)
    }
    labels = torch.load(split_dir / "labels.pt", map_location="cpu")
    return layers, labels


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


@torch.no_grad()
def evaluate_probe(
    probe: nn.Linear,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    probe.eval()
    total_loss = 0.0
    total_examples = 0
    all_probs: list[float] = []
    all_labels: list[int] = []

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        logits = probe(features).squeeze(-1)
        loss = criterion(logits, labels)
        total_loss += loss.item() * features.shape[0]
        total_examples += features.shape[0]

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().astype(int).tolist())

    preds = (np.array(all_probs) >= 0.5).astype(int)
    labels_arr = np.array(all_labels)
    accuracy = float((preds == labels_arr).mean())
    auroc = binary_auroc(labels_arr, np.array(all_probs))

    return {
        "loss": total_loss / total_examples,
        "accuracy": accuracy,
        "auroc": auroc,
    }


def train_layer_probe(
    layer_idx: int,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> tuple[nn.Linear, dict]:
    train_dataset = TensorDataset(train_features.float(), train_labels.float())
    val_dataset = TensorDataset(val_features.float(), val_labels.float())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    probe = nn.Linear(LLAMA_HIDDEN_DIM, 1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(probe.parameters(), lr=learning_rate)

    best_metrics: dict | None = None
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        probe.train()
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = probe(features).squeeze(-1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate_probe(probe, val_loader, criterion, device)
        val_metrics["epoch"] = epoch
        history.append(val_metrics)

        if best_metrics is None or val_metrics["auroc"] > best_metrics["auroc"]:
            best_metrics = val_metrics.copy()
            best_state = {k: v.cpu().clone() for k, v in probe.state_dict().items()}

    assert best_state is not None and best_metrics is not None
    probe.load_state_dict(best_state)

    results = {
        "layer": layer_idx,
        "best_epoch": best_metrics["epoch"],
        "val_loss": best_metrics["loss"],
        "val_accuracy": best_metrics["accuracy"],
        "val_auroc": best_metrics["auroc"],
        "history": history,
    }
    return probe, results


def train_probes(
    activations_dir: Path,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> dict:
    train_layers, train_labels = load_split_activations(activations_dir, "train")
    val_layers, val_labels = load_split_activations(activations_dir, "val")

    train_targets = train_labels.float()
    val_targets = val_labels.float()

    output_dir.mkdir(parents=True, exist_ok=True)
    layer_metrics: dict[str, dict] = {}

    for layer_idx in tqdm(range(NUM_LLAMA_LAYERS), desc="train probes"):
        probe, results = train_layer_probe(
            layer_idx=layer_idx,
            train_features=train_layers[layer_idx],
            train_labels=train_targets,
            val_features=val_layers[layer_idx],
            val_labels=val_targets,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )

        torch.save(probe.state_dict(), output_dir / f"layer_{layer_idx:02d}.pt")
        layer_metrics[str(layer_idx)] = {
            "best_epoch": results["best_epoch"],
            "val_loss": results["val_loss"],
            "val_accuracy": results["val_accuracy"],
            "val_auroc": results["val_auroc"],
        }

    best_layer = max(
        layer_metrics,
        key=lambda layer: layer_metrics[layer]["val_auroc"],
    )
    metrics = {
        "layers": layer_metrics,
        "best_layer": int(best_layer),
        "best_val_auroc": layer_metrics[best_layer]["val_auroc"],
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train per-layer linear probes on cached activations")
    parser.add_argument("--activations-dir", type=Path, default=Path("outputs/activations"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/probes"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    metrics = train_probes(
        activations_dir=args.activations_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=torch.device(args.device),
    )

    print(f"Wrote probes to {args.output_dir}")
    print(f"  best layer: {metrics['best_layer']} (val AUROC={metrics['best_val_auroc']:.4f})")


if __name__ == "__main__":
    main()
