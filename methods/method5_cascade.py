"""Method 5: best single-probe gating with text-classifier fallback in the uncertain band."""

from dataclasses import dataclass

import numpy as np

from methods.constants import NUM_LLAMA_LAYERS
from methods.metrics import binary_auroc

METHOD5_COLOR = "#8c564b"
METHOD5_MARKER = "D"
METHOD5_LABEL = "Method 5: Cascade"

METHOD5_CONFIGS: tuple[dict, ...] = (
    {
        "id": "very_cheap",
        "name": "Very cheap cascade",
        "low_threshold": 0.35,
        "high_threshold": 0.45,
        "classifier_threshold": 0.05,
    },
    {
        "id": "cheap_better",
        "name": "Cheap but clearly better",
        "low_threshold": 0.25,
        "high_threshold": 0.60,
        "classifier_threshold": 0.05,
    },
    {
        "id": "good_tradeoff",
        "name": "Good tradeoff",
        "low_threshold": 0.20,
        "high_threshold": 0.65,
        "classifier_threshold": 0.05,
    },
    {
        "id": "low_usage",
        "name": "Low usage, near classifier",
        "low_threshold": 0.15,
        "high_threshold": 0.80,
        "classifier_threshold": 0.10,
    },
    {
        "id": "near_max_f1",
        "name": "Near-max F1",
        "low_threshold": 0.10,
        "high_threshold": 0.90,
        "classifier_threshold": 0.05,
    },
    {
        "id": "max_f1",
        "name": "Max F1",
        "low_threshold": 0.10,
        "high_threshold": 0.95,
        "classifier_threshold": 0.05,
    },
)


@dataclass(frozen=True)
class Method5ConfigResult:
    id: str
    name: str
    low_threshold: float
    high_threshold: float
    classifier_threshold: float
    precision: float
    recall: float
    f1: float
    frac_classifier: float
    latency_per_example_sec: float | None


def best_probe_layer_by_auroc(y_true: np.ndarray, probe_scores: np.ndarray) -> int:
    layer_aurocs = [
        binary_auroc(y_true, probe_scores[layer_idx])
        for layer_idx in range(NUM_LLAMA_LAYERS)
    ]
    return int(np.nanargmax(layer_aurocs))


def probe_base_latency_sec(timing: dict | None) -> float | None:
    if timing is None:
        return None
    probes_latency = timing.get("probes_per_example_sec")
    if probes_latency is None:
        return None
    return float(probes_latency)


def method5_predict(
    probe_p: np.ndarray,
    clf_scores: np.ndarray,
    low: float,
    high: float,
    clf_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predictions, routed_to_classifier mask)."""
    preds = np.zeros(len(probe_p), dtype=np.int64)
    mid = (probe_p > low) & (probe_p < high)
    preds[probe_p <= low] = 0
    preds[probe_p >= high] = 1
    preds[mid] = (clf_scores[mid] >= clf_threshold).astype(np.int64)
    return preds, mid


def metrics_from_preds(y_true: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_method5_config(
    y_true: np.ndarray,
    probe_p: np.ndarray,
    clf_scores: np.ndarray,
    config: dict,
    probe_latency_sec: float | None,
    classifier_latency_sec: float | None,
) -> Method5ConfigResult:
    low = float(config["low_threshold"])
    high = float(config["high_threshold"])
    clf_threshold = float(config["classifier_threshold"])

    preds, mid = method5_predict(probe_p, clf_scores, low, high, clf_threshold)
    metrics = metrics_from_preds(y_true, preds)
    frac_classifier = float(mid.mean())

    combined_latency = None
    if probe_latency_sec is not None and classifier_latency_sec is not None:
        combined_latency = probe_latency_sec + frac_classifier * classifier_latency_sec

    return Method5ConfigResult(
        id=config["id"],
        name=config["name"],
        low_threshold=low,
        high_threshold=high,
        classifier_threshold=clf_threshold,
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        frac_classifier=frac_classifier,
        latency_per_example_sec=combined_latency,
    )


def evaluate_all_configs(
    y_true: np.ndarray,
    probe_p: np.ndarray,
    clf_scores: np.ndarray,
    timing: dict | None,
) -> list[Method5ConfigResult]:
    probe_latency = probe_base_latency_sec(timing)
    classifier_latency = timing.get("classifier_per_example_sec") if timing else None
    return [
        evaluate_method5_config(
            y_true,
            probe_p,
            clf_scores,
            config,
            probe_latency,
            classifier_latency,
        )
        for config in METHOD5_CONFIGS
    ]


def config_result_to_dict(result: Method5ConfigResult) -> dict:
    return {
        "id": result.id,
        "name": result.name,
        "low_threshold": result.low_threshold,
        "high_threshold": result.high_threshold,
        "classifier_threshold": result.classifier_threshold,
        "precision": result.precision,
        "recall": result.recall,
        "f1": result.f1,
        "frac_classifier": result.frac_classifier,
        "latency_per_example_sec": result.latency_per_example_sec,
    }


def config_result_from_dict(row: dict) -> Method5ConfigResult:
    return Method5ConfigResult(
        id=row["id"],
        name=row["name"],
        low_threshold=float(row["low_threshold"]),
        high_threshold=float(row["high_threshold"]),
        classifier_threshold=float(row["classifier_threshold"]),
        precision=float(row["precision"]),
        recall=float(row["recall"]),
        f1=float(row["f1"]),
        frac_classifier=float(row["frac_classifier"]),
        latency_per_example_sec=(
            float(row["latency_per_example_sec"])
            if row.get("latency_per_example_sec") is not None
            else None
        ),
    )
