"""Linear stack over per-layer probe logits (Method 4)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from methods.constants import NUM_LLAMA_LAYERS
from methods.metrics import binary_auroc
from methods.method3_probe import (
    _activations_split_dir,
    _row_indices,
    load_activation_ids,
    load_probes,
)

STACK_FILENAME = "stack.pt"


class ProbeStack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(NUM_LLAMA_LAYERS, 1)

    def forward(self, layer_logits: torch.Tensor) -> torch.Tensor:
        return self.linear(layer_logits).squeeze(-1)


@torch.inference_mode()
def build_layer_logits_matrix(
    rows: list[dict],
    probes_dir: Path | str,
    activations_dir: Path | str,
    split: str,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (n, 32) raw probe logits and aligned float labels for the given rows."""
    if not rows:
        return np.zeros((0, NUM_LLAMA_LAYERS), dtype=np.float64), np.zeros(0, dtype=np.float64)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_dir = _activations_split_dir(activations_dir, split)
    activation_ids = load_activation_ids(activations_dir, split)
    indices = _row_indices(rows, activation_ids)
    index_tensor = torch.tensor(indices, dtype=torch.long)

    labels_tensor = torch.load(split_dir / "labels.pt", map_location="cpu")
    labels = labels_tensor.index_select(0, index_tensor).numpy().astype(np.float64)

    probes = load_probes(probes_dir, device=device)
    n_examples = len(rows)
    logits_matrix = np.zeros((n_examples, NUM_LLAMA_LAYERS), dtype=np.float64)

    for layer_idx in range(NUM_LLAMA_LAYERS):
        features_path = split_dir / f"layer_{layer_idx:02d}.pt"
        if not features_path.exists():
            raise FileNotFoundError(f"Missing activation tensor: {features_path}")

        features = torch.load(features_path, map_location="cpu").float()
        subset = features.index_select(0, index_tensor).to(device)
        layer_logits = probes[layer_idx](subset).squeeze(-1).cpu().numpy()
        logits_matrix[:, layer_idx] = layer_logits

    return logits_matrix, labels


@torch.inference_mode()
def apply_stack(
    logits_matrix: np.ndarray,
    stack: ProbeStack | nn.Module,
    device: torch.device | None = None,
) -> np.ndarray:
    """Apply a trained stack to a (n, 32) logits matrix; return raw logits (n,)."""
    if logits_matrix.size == 0:
        return np.zeros(0, dtype=np.float64)

    if device is None:
        device = next(stack.parameters()).device

    stack.eval()
    features = torch.tensor(logits_matrix, dtype=torch.float32, device=device)
    return stack(features).cpu().numpy().astype(np.float64)


@torch.no_grad()
def _evaluate_stack(
    stack: ProbeStack,
    logits: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    stack.eval()
    dataset = TensorDataset(
        torch.tensor(logits, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_examples = 0
    all_probs: list[float] = []
    all_labels: list[float] = []

    for features, batch_labels in loader:
        features = features.to(device)
        batch_labels = batch_labels.to(device)

        batch_logits = stack(features)
        loss = criterion(batch_logits, batch_labels)
        total_loss += loss.item() * features.shape[0]
        total_examples += features.shape[0]

        probs = torch.sigmoid(batch_logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(batch_labels.cpu().numpy().astype(float).tolist())

    labels_arr = np.array(all_labels, dtype=np.float64)
    probs_arr = np.array(all_probs, dtype=np.float64)
    preds = (probs_arr >= 0.5).astype(int)
    accuracy = float((preds == labels_arr.astype(int)).mean())

    return {
        "loss": total_loss / total_examples,
        "accuracy": accuracy,
        "auroc": binary_auroc(labels_arr.astype(np.int64), probs_arr),
    }


def train_probe_stack(
    train_logits: np.ndarray,
    train_labels: np.ndarray,
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    device: torch.device | None = None,
) -> tuple[ProbeStack, dict]:
    """Train Linear(32, 1) on layer logits; select best checkpoint by val AUROC."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = TensorDataset(
        torch.tensor(train_logits, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(val_logits, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    stack = ProbeStack().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(stack.parameters(), lr=learning_rate)

    best_metrics: dict | None = None
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        stack.train()
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = stack(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        val_metrics = _evaluate_stack(stack, val_logits, val_labels, device, batch_size)
        val_metrics["epoch"] = epoch
        history.append(val_metrics)

        if best_metrics is None or val_metrics["auroc"] > best_metrics["auroc"]:
            best_metrics = val_metrics.copy()
            best_state = {key: value.cpu().clone() for key, value in stack.state_dict().items()}

    assert best_state is not None and best_metrics is not None
    stack.load_state_dict(best_state)

    results = {
        "best_epoch": best_metrics["epoch"],
        "val_loss": best_metrics["loss"],
        "val_accuracy": best_metrics["accuracy"],
        "val_auroc": best_metrics["auroc"],
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "history": history,
    }
    return stack, results


def save_stack(stack: ProbeStack, output_dir: Path | str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / STACK_FILENAME
    torch.save(stack.state_dict(), path)
    return path


def load_stack(path: Path | str, device: torch.device | None = None) -> ProbeStack:
    if device is None:
        device = torch.device("cpu")

    stack = ProbeStack()
    stack.load_state_dict(torch.load(path, map_location=device))
    stack.to(device)
    stack.eval()
    return stack
