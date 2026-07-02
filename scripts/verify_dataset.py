import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = {
    "id",
    "source_id",
    "question",
    "answer",
    "label",
    "evidence",
    "num_gold_in_evidence",
    "num_distractors_in_evidence",
    "num_gold_total",
    "type",
    "level",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
    return rows


def assert_required_fields(rows: list[dict], split_name: str) -> None:
    for row in rows:
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise AssertionError(f"{split_name}: row {row.get('id', '?')} missing fields: {missing}")


def assert_unique_ids(rows: list[dict], split_name: str) -> None:
    ids = [row["id"] for row in rows]
    duplicates = [id_ for id_, count in Counter(ids).items() if count > 1]
    if duplicates:
        raise AssertionError(f"{split_name}: duplicate ids: {duplicates[:5]}")


def assert_label_balance(rows: list[dict], split_name: str) -> None:
    label_counts = Counter(row["label"] for row in rows)
    if label_counts.get("sufficient", 0) != label_counts.get("insufficient", 0):
        raise AssertionError(
            f"{split_name}: label imbalance: {dict(label_counts)}"
        )


def assert_row_constraints(rows: list[dict], split_name: str) -> None:
    for row in rows:
        label = row["label"]
        k = row["num_gold_in_evidence"]
        d = row["num_distractors_in_evidence"]
        num_gold_total = row["num_gold_total"]
        evidence_len = len(row["evidence"])

        if evidence_len != k + d:
            raise AssertionError(
                f"{split_name}: row {row['id']}: evidence length {evidence_len} != k + d ({k + d})"
            )

        if label == "insufficient":
            if not (0 <= k < num_gold_total):
                raise AssertionError(
                    f"{split_name}: row {row['id']}: insufficient requires 0 <= k < num_gold_total, "
                    f"got k={k}, num_gold_total={num_gold_total}"
                )
            if d < 1:
                raise AssertionError(
                    f"{split_name}: row {row['id']}: insufficient requires d >= 1, got d={d}"
                )
        elif label == "sufficient":
            if k != num_gold_total:
                raise AssertionError(
                    f"{split_name}: row {row['id']}: sufficient requires k == num_gold_total, "
                    f"got k={k}, num_gold_total={num_gold_total}"
                )
            if d < 0:
                raise AssertionError(
                    f"{split_name}: row {row['id']}: sufficient requires d >= 0, got d={d}"
                )
        else:
            raise AssertionError(f"{split_name}: row {row['id']}: unknown label {label!r}")

        expected_id = f"{row['source_id']}_{label}"
        if row["id"] != expected_id:
            raise AssertionError(
                f"{split_name}: row {row['id']}: id does not match source_id + label ({expected_id})"
            )


def assert_source_coverage(rows: list[dict], split_name: str) -> None:
    source_ids = {row["source_id"] for row in rows}
    if len(rows) != 2 * len(source_ids):
        raise AssertionError(
            f"{split_name}: expected 2 rows per source, got {len(rows)} rows "
            f"for {len(source_ids)} sources"
        )


def summarize_split(rows: list[dict], split_name: str) -> dict:
    label_counts = Counter(row["label"] for row in rows)
    k_dist = Counter(
        row["num_gold_in_evidence"]
        for row in rows
        if row["label"] == "insufficient"
    )
    evidence_lengths = [len(row["evidence"]) for row in rows]

    summary = {
        "split": split_name,
        "rows": len(rows),
        "sources": len({row["source_id"] for row in rows}),
        "labels": dict(label_counts),
        "insufficient_k_distribution": dict(sorted(k_dist.items())),
        "evidence_length_min": min(evidence_lengths) if evidence_lengths else 0,
        "evidence_length_max": max(evidence_lengths) if evidence_lengths else 0,
        "evidence_length_mean": sum(evidence_lengths) / len(evidence_lengths) if evidence_lengths else 0,
    }
    return summary


def print_spot_checks(rows: list[dict]) -> None:
    insufficient = next(row for row in rows if row["label"] == "insufficient")
    sufficient = next(row for row in rows if row["label"] == "sufficient")

    print("\nSpot-check: insufficient")
    print(json.dumps(insufficient, indent=2, ensure_ascii=False))

    print("\nSpot-check: sufficient")
    print(json.dumps(sufficient, indent=2, ensure_ascii=False))


def verify_split(path: Path, split_name: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")

    rows = load_jsonl(path)
    assert_required_fields(rows, split_name)
    assert_unique_ids(rows, split_name)
    assert_label_balance(rows, split_name)
    assert_row_constraints(rows, split_name)
    assert_source_coverage(rows, split_name)
    return summarize_split(rows, split_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify synthetic dataset JSONL files")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    summaries = []
    all_rows = []

    for split_name in ("train", "val", "test"):
        path = args.data_dir / f"{split_name}.jsonl"
        summary = verify_split(path, split_name)
        summaries.append(summary)
        all_rows.extend(load_jsonl(path))

    print("All assertions passed.\n")
    print("Summary:")
    for summary in summaries:
        print(f"\n{summary['split']}:")
        print(f"  rows:    {summary['rows']}")
        print(f"  sources: {summary['sources']}")
        print(f"  labels:  {summary['labels']}")
        print(f"  insufficient k distribution: {summary['insufficient_k_distribution']}")
        print(
            f"  evidence length: min={summary['evidence_length_min']}, "
            f"max={summary['evidence_length_max']}, "
            f"mean={summary['evidence_length_mean']:.1f}"
        )

    print_spot_checks(all_rows)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, FileNotFoundError, ValueError) as e:
        print(f"Verification failed: {e}", file=sys.stderr)
        sys.exit(1)
