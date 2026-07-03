"""I/O helpers for evaluation logging under outputs/eval/."""

import json
from datetime import datetime, timezone
from pathlib import Path

from methods.dataset import example_to_label


def eval_root(output_dir: Path | str) -> Path:
    return Path(output_dir)


def eval_split_dir(output_dir: Path | str, split: str) -> Path:
    return eval_root(output_dir) / split


def manifest_path(output_dir: Path | str) -> Path:
    return eval_root(output_dir) / "run_manifest.json"


def timing_path(output_dir: Path | str) -> Path:
    return eval_root(output_dir) / "timing.json"


def examples_path(output_dir: Path | str, split: str) -> Path:
    return eval_split_dir(output_dir, split) / "examples.jsonl"


def prompts_path(output_dir: Path | str, split: str) -> Path:
    return eval_split_dir(output_dir, split) / "prompts.jsonl"


def method1_path(output_dir: Path | str, split: str) -> Path:
    return eval_split_dir(output_dir, split) / "method1.jsonl"


def classifier_path(output_dir: Path | str, split: str) -> Path:
    return eval_split_dir(output_dir, split) / "classifier.jsonl"


def probes_path(output_dir: Path | str, split: str) -> Path:
    return eval_split_dir(output_dir, split) / "probes.jsonl"


def probe_stack_path(output_dir: Path | str, split: str) -> Path:
    return eval_split_dir(output_dir, split) / "probe_stack.jsonl"


def method5_cascade_path(output_dir: Path | str, split: str) -> Path:
    return eval_split_dir(output_dir, split) / "method5_cascade.json"


def ensure_eval_dirs(output_dir: Path | str, split: str) -> Path:
    split_dir = eval_split_dir(output_dir, split)
    split_dir.mkdir(parents=True, exist_ok=True)
    return split_dir


def write_jsonl(path: Path | str, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path | str, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path | str, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def write_manifest(path: Path | str, manifest: dict) -> None:
    write_json(path, manifest)


def write_timing(path: Path | str, timing: dict) -> None:
    write_json(path, timing)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def example_to_eval_record(row: dict) -> dict:
    return {
        "id": row["id"],
        "source_id": row["source_id"],
        "question": row["question"],
        "answer": row["answer"],
        "label": row["label"],
        "y_true": example_to_label(row),
        "evidence": row["evidence"],
        "num_gold_in_evidence": row["num_gold_in_evidence"],
        "num_distractors_in_evidence": row["num_distractors_in_evidence"],
        "num_gold_total": row["num_gold_total"],
        "type": row["type"],
        "level": row["level"],
    }
