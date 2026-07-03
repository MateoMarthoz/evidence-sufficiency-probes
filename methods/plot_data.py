"""Load and align eval JSONL artifacts for plotting."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from methods.constants import NUM_LLAMA_LAYERS
from methods.dataset import load_jsonl
from methods.eval_io import (
    classifier_path,
    examples_path,
    method1_path,
    method5_cascade_path,
    probe_stack_path,
    probes_path,
    timing_path,
)
from methods.method5_cascade import Method5ConfigResult, config_result_from_dict
from methods.parsing import parse_is_na


@dataclass
class EvalScores:
    ids: list[str]
    y_true: np.ndarray
    method1_scores: np.ndarray
    classifier_scores: np.ndarray
    probe_scores: np.ndarray
    timing: dict | None
    probe_stack_scores: np.ndarray | None = None
    probe_stack_latency_sec: float | None = None
    method5_configs: list[Method5ConfigResult] | None = None
    method5_probe_layer: int | None = None
    method5_probe_layer_auroc: float | None = None
    method5_probe_base_latency_sec: float | None = None


def _load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _rows_by_id(rows: list[dict]) -> dict[str, dict]:
    return {row["id"]: row for row in rows}


def _softmax_positive_class(logit_0: float, logit_1: float) -> float:
    logits = np.array([logit_0, logit_1], dtype=np.float64)
    exp_logits = np.exp(logits - logits.max())
    probs = exp_logits / exp_logits.sum()
    return float(probs[1])


def _sigmoid(logit: float) -> float:
    return float(1.0 / (1.0 + np.exp(-logit)))


def _validate_id_sets(
    canonical_ids: list[str],
    method1_by_id: dict[str, dict],
    classifier_by_id: dict[str, dict],
    probe_rows: list[dict],
) -> None:
    canonical_set = set(canonical_ids)
    method1_ids = set(method1_by_id)
    classifier_ids = set(classifier_by_id)
    probe_ids = {row["id"] for row in probe_rows}

    if method1_ids != canonical_set:
        missing = canonical_set - method1_ids
        extra = method1_ids - canonical_set
        raise ValueError(
            f"method1 id mismatch: missing {len(missing)}, extra {len(extra)}"
        )
    if classifier_ids != canonical_set:
        missing = canonical_set - classifier_ids
        extra = classifier_ids - canonical_set
        raise ValueError(
            f"classifier id mismatch: missing {len(missing)}, extra {len(extra)}"
        )
    if probe_ids != canonical_set:
        missing = canonical_set - probe_ids
        extra = probe_ids - canonical_set
        raise ValueError(
            f"probe id mismatch: missing {len(missing)}, extra {len(extra)}"
        )

    expected_probe_rows = len(canonical_ids) * NUM_LLAMA_LAYERS
    if len(probe_rows) != expected_probe_rows:
        raise ValueError(
            f"Expected {expected_probe_rows} probe rows "
            f"({len(canonical_ids)} examples x {NUM_LLAMA_LAYERS} layers), "
            f"got {len(probe_rows)}"
        )


def _pivot_probe_scores(
    canonical_ids: list[str],
    probe_rows: list[dict],
) -> np.ndarray:
    id_to_index = {row_id: idx for idx, row_id in enumerate(canonical_ids)}
    probe_scores = np.zeros((NUM_LLAMA_LAYERS, len(canonical_ids)), dtype=np.float64)

    for row in probe_rows:
        example_idx = id_to_index[row["id"]]
        layer_idx = int(row["layer"])
        if layer_idx < 0 or layer_idx >= NUM_LLAMA_LAYERS:
            raise ValueError(f"Invalid probe layer {layer_idx} for id {row['id']!r}")
        probe_scores[layer_idx, example_idx] = _sigmoid(float(row["logit"]))

    return probe_scores


def _load_probe_stack(
    eval_dir: Path,
    split: str,
    canonical_ids: list[str],
) -> tuple[np.ndarray | None, float | None]:
    stack_path = probe_stack_path(eval_dir, split)
    if not stack_path.exists():
        return None, None

    stack_rows = load_jsonl(stack_path)
    stack_by_id = {row["id"]: _sigmoid(float(row["logit"])) for row in stack_rows}
    canonical_set = set(canonical_ids)
    if set(stack_by_id) != canonical_set:
        missing = canonical_set - set(stack_by_id)
        extra = set(stack_by_id) - canonical_set
        raise ValueError(
            f"probe_stack id mismatch with examples: missing {len(missing)}, extra {len(extra)}"
        )

    scores = np.array(
        [stack_by_id[row_id] for row_id in canonical_ids],
        dtype=np.float64,
    )

    score_times = [
        float(row["score_time_sec"])
        for row in stack_rows
        if row.get("score_time_sec") is not None
    ]
    latency = float(np.mean(score_times)) if score_times else None
    return scores, latency


def _load_method5_configs(
    eval_dir: Path,
    split: str,
) -> tuple[
    list[Method5ConfigResult] | None,
    int | None,
    float | None,
    float | None,
]:
    path = method5_cascade_path(eval_dir, split)
    if not path.exists():
        return None, None, None, None

    with path.open(encoding="utf-8") as f:
        payload = json.load(f)

    configs = payload.get("configs")
    if not configs:
        raise ValueError(f"{path} missing non-empty 'configs' list")

    return (
        [config_result_from_dict(row) for row in configs],
        payload.get("probe_layer"),
        payload.get("probe_layer_auroc"),
        payload.get("probe_base_latency_sec"),
    )


def load_eval_split(eval_dir: Path | str, split: str) -> EvalScores:
    eval_dir = Path(eval_dir)

    examples = load_jsonl(examples_path(eval_dir, split))
    method1_rows = load_jsonl(method1_path(eval_dir, split))
    classifier_rows = load_jsonl(classifier_path(eval_dir, split))
    probe_rows = load_jsonl(probes_path(eval_dir, split))

    ids = [row["id"] for row in examples]
    method1_by_id = _rows_by_id(method1_rows)
    classifier_by_id = _rows_by_id(classifier_rows)
    _validate_id_sets(ids, method1_by_id, classifier_by_id, probe_rows)

    y_true = np.array([row["y_true"] for row in examples], dtype=np.int64)
    method1_scores = np.array(
        [
            0.0 if parse_is_na(method1_by_id[row_id]["raw_response"]) else 1.0
            for row_id in ids
        ],
        dtype=np.float64,
    )
    classifier_scores = np.array(
        [
            _softmax_positive_class(
                classifier_by_id[row_id]["logit_0"],
                classifier_by_id[row_id]["logit_1"],
            )
            for row_id in ids
        ],
        dtype=np.float64,
    )
    probe_scores = _pivot_probe_scores(ids, probe_rows)
    timing = _load_json_if_exists(timing_path(eval_dir))
    probe_stack_scores, probe_stack_latency_sec = _load_probe_stack(eval_dir, split, ids)
    method5_configs, method5_probe_layer, method5_probe_layer_auroc, method5_probe_base_latency_sec = (
        _load_method5_configs(eval_dir, split)
    )

    return EvalScores(
        ids=ids,
        y_true=y_true,
        method1_scores=method1_scores,
        classifier_scores=classifier_scores,
        probe_scores=probe_scores,
        timing=timing,
        probe_stack_scores=probe_stack_scores,
        probe_stack_latency_sec=probe_stack_latency_sec,
        method5_configs=method5_configs,
        method5_probe_layer=method5_probe_layer,
        method5_probe_layer_auroc=method5_probe_layer_auroc,
        method5_probe_base_latency_sec=method5_probe_base_latency_sec,
    )
