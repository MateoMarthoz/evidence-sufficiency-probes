"""Per-layer linear probe scoring on cached activations."""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from methods.constants import LLAMA_HIDDEN_DIM, NUM_LLAMA_LAYERS


def _activations_split_dir(activations_dir: Path | str, split: str) -> Path:
    split_dir = Path(activations_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Missing cached activations for split {split!r}: {split_dir}. "
            "Run scripts/extract_activations.py first."
        )
    return split_dir


def load_activation_ids(activations_dir: Path | str, split: str) -> list[str]:
    split_dir = _activations_split_dir(activations_dir, split)
    ids_path = split_dir / "ids.json"
    if not ids_path.exists():
        raise FileNotFoundError(f"Missing activation ids file: {ids_path}")
    with ids_path.open(encoding="utf-8") as f:
        return json.load(f)


def load_probes(
    probes_dir: Path | str,
    device: torch.device,
) -> dict[int, nn.Linear]:
    probes_dir = Path(probes_dir)
    probes: dict[int, nn.Linear] = {}
    for layer_idx in range(NUM_LLAMA_LAYERS):
        weights_path = probes_dir / f"layer_{layer_idx:02d}.pt"
        if not weights_path.exists():
            raise FileNotFoundError(f"Missing probe weights: {weights_path}")
        probe = nn.Linear(LLAMA_HIDDEN_DIM, 1)
        probe.load_state_dict(torch.load(weights_path, map_location=device))
        probe.to(device)
        probe.eval()
        probes[layer_idx] = probe
    return probes


def _row_indices(rows: list[dict], activation_ids: list[str]) -> list[int]:
    id_to_index = {row_id: idx for idx, row_id in enumerate(activation_ids)}
    indices: list[int] = []
    for row in rows:
        row_id = row["id"]
        if row_id not in id_to_index:
            raise KeyError(
                f"Example id {row_id!r} not found in cached activations "
                f"({len(activation_ids)} rows). Re-extract activations for this split."
            )
        indices.append(id_to_index[row_id])
    return indices


@torch.inference_mode()
def score_probes(
    rows: list[dict],
    probes_dir: Path | str,
    activations_dir: Path | str,
    split: str,
    device: torch.device | None = None,
) -> list[dict]:
    """Score all probe layers for each row; return long-format raw logits."""
    if not rows:
        return []

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_dir = _activations_split_dir(activations_dir, split)
    activation_ids = load_activation_ids(activations_dir, split)
    indices = _row_indices(rows, activation_ids)
    index_tensor = torch.tensor(indices, dtype=torch.long)

    probes = load_probes(probes_dir, device=device)
    results: list[dict] = []

    start = time.perf_counter()
    for layer_idx in tqdm(range(NUM_LLAMA_LAYERS), desc="probes", unit="layer"):
        features_path = split_dir / f"layer_{layer_idx:02d}.pt"
        if not features_path.exists():
            raise FileNotFoundError(f"Missing activation tensor: {features_path}")

        features = torch.load(features_path, map_location="cpu").float()
        subset = features.index_select(0, index_tensor).to(device)
        logits = probes[layer_idx](subset).squeeze(-1).cpu()

        for row, logit in zip(rows, logits):
            results.append(
                {
                    "id": row["id"],
                    "layer": layer_idx,
                    "logit": float(logit),
                }
            )

    elapsed = time.perf_counter() - start
    per_example_time = elapsed / len(rows)
    for record in results:
        record["probe_forward_time_sec"] = per_example_time

    return results
