"""Metric helpers for plotting and analysis."""

import numpy as np

THRESHOLDS = np.linspace(0.05, 0.95, 19)
PROBE_THRESHOLD = 0.5


def precision_recall_at_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    preds = scores >= threshold
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def precision_recall_over_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    precisions = []
    recalls = []
    for threshold in thresholds:
        precision, recall = precision_recall_at_threshold(y_true, scores, threshold)
        precisions.append(precision)
        recalls.append(recall)
    return np.array(precisions), np.array(recalls)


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


def f1_at_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> float:
    precision, recall = precision_recall_at_threshold(y_true, scores, threshold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def best_f1_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    if thresholds is None:
        thresholds = THRESHOLDS

    best_threshold = float(thresholds[0])
    best_f1 = -1.0
    for threshold in thresholds:
        f1 = f1_at_threshold(y_true, scores, float(threshold))
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, best_f1
