import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.constants import NUM_LLAMA_LAYERS
from methods.dataset import load_jsonl
from methods.eval_io import examples_path, probe_stack_path, probes_path, write_jsonl
from methods.probe_stack import apply_stack, load_stack


def pivot_probe_logits(probe_rows: list[dict], canonical_ids: list[str]) -> np.ndarray:
    canonical_set = set(canonical_ids)
    probe_ids = {row["id"] for row in probe_rows}
    if probe_ids != canonical_set:
        missing = canonical_set - probe_ids
        extra = probe_ids - canonical_set
        raise ValueError(
            f"probe id mismatch with examples: missing {len(missing)}, extra {len(extra)}"
        )

    expected_rows = len(canonical_ids) * NUM_LLAMA_LAYERS
    if len(probe_rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} probe rows "
            f"({len(canonical_ids)} examples x {NUM_LLAMA_LAYERS} layers), "
            f"got {len(probe_rows)}"
        )

    id_to_logits = {row_id: np.zeros(NUM_LLAMA_LAYERS, dtype=np.float64) for row_id in canonical_ids}
    for row in probe_rows:
        layer_idx = int(row["layer"])
        if layer_idx < 0 or layer_idx >= NUM_LLAMA_LAYERS:
            raise ValueError(f"Invalid probe layer {layer_idx} for id {row['id']!r}")
        id_to_logits[row["id"]][layer_idx] = float(row["logit"])

    return np.stack([id_to_logits[row_id] for row_id in canonical_ids])


def score_probe_stack_split(
    eval_dir: Path,
    split: str,
    stack_path: Path,
    device: torch.device,
) -> list[dict]:
    examples = load_jsonl(examples_path(eval_dir, split))
    probe_rows = load_jsonl(probes_path(eval_dir, split))
    canonical_ids = [row["id"] for row in examples]

    logits_matrix = pivot_probe_logits(probe_rows, canonical_ids)
    stack = load_stack(stack_path, device=device)

    start = time.perf_counter()
    stack_logits = apply_stack(logits_matrix, stack, device=device)
    elapsed = time.perf_counter() - start
    per_example_time = elapsed / len(canonical_ids) if canonical_ids else 0.0

    return [
        {
            "id": row_id,
            "logit": float(logit),
            "score_time_sec": per_example_time,
        }
        for row_id, logit in zip(canonical_ids, stack_logits)
    ]


def load_stack_val_auroc(stack_path: Path) -> float | None:
    metrics_path = stack_path.parent / "metrics.json"
    if not metrics_path.exists():
        return None
    with metrics_path.open(encoding="utf-8") as f:
        metrics = json.load(f)
    return metrics.get("val_auroc")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score probe stack on saved eval probe logits")
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--stack-path", type=Path, default=Path("outputs/probes/stack/stack.pt"))
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    records = score_probe_stack_split(
        eval_dir=args.eval_dir,
        split=args.split,
        stack_path=args.stack_path,
        device=torch.device(args.device),
    )

    output_path = probe_stack_path(args.eval_dir, args.split)
    write_jsonl(output_path, records)

    val_auroc = load_stack_val_auroc(args.stack_path)
    print(f"Wrote {len(records)} rows to {output_path}")
    if val_auroc is not None:
        print(f"  stack val AUROC (from {args.stack_path.parent / 'metrics.json'}): {val_auroc:.4f}")


if __name__ == "__main__":
    main()
