import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets import load_dataset

from data.filters import filter_dataset
from data.generate import generate_examples
from data.splits import split_train_val


def generate_split(examples: list) -> list[dict]:
    rows = []
    for example in examples:
        rows.extend(generate_examples(example))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_stats(
    filter_drops: dict[str, Counter],
    source_splits: dict[str, list],
    synthetic_splits: dict[str, list[dict]],
) -> dict:
    stats = {
        "filter_drops": {
            split: dict(counter) for split, counter in filter_drops.items()
        },
        "source_counts": {name: len(examples) for name, examples in source_splits.items()},
        "synthetic_counts": {name: len(rows) for name, rows in synthetic_splits.items()},
        "label_counts": {},
        "insufficient_k_distribution": {},
    }

    for name, rows in synthetic_splits.items():
        label_counter = Counter(row["label"] for row in rows)
        stats["label_counts"][name] = dict(label_counter)

        k_counter = Counter(
            row["num_gold_in_evidence"]
            for row in rows
            if row["label"] == "insufficient"
        )
        stats["insufficient_k_distribution"][name] = {
            str(k): count for k, count in sorted(k_counter.items())
        }

    return stats


def build(output_dir: Path, val_fraction: float, seed: int) -> dict:
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor")

    filtered_train, train_drops = filter_dataset(dataset["train"])
    filtered_hf_val, val_drops = filter_dataset(dataset["validation"])

    train, val = split_train_val(filtered_train, val_fraction=val_fraction, seed=seed)
    source_splits = {
        "train": train,
        "val": val,
        "test": filtered_hf_val,
    }

    synthetic_splits = {
        name: generate_split(examples)
        for name, examples in source_splits.items()
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, rows in synthetic_splits.items():
        write_jsonl(output_dir / f"{name}.jsonl", rows)

    stats = build_stats(
        filter_drops={"train": train_drops, "validation": val_drops},
        source_splits=source_splits,
        synthetic_splits=synthetic_splits,
    )
    stats["config"] = {
        "val_fraction": val_fraction,
        "seed": seed,
    }

    with (output_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic evidence-sufficiency dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build(
        output_dir=args.output_dir,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    print(f"Wrote dataset to {args.output_dir}/")
    print(f"  source counts:   {stats['source_counts']}")
    print(f"  synthetic counts: {stats['synthetic_counts']}")


if __name__ == "__main__":
    main()
