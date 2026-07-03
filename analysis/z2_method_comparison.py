# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.constants import NUM_LLAMA_LAYERS
from methods.metrics import (
    PROBE_THRESHOLD,
    THRESHOLDS,
    best_f1_threshold,
    precision_recall_at_threshold,
    precision_recall_over_thresholds,
)
from methods.plot_data import load_eval_split

EVAL_DIR = ROOT / "outputs/eval"
SPLIT = "test"
HIGHLIGHT_COLOR = "#d62728"

# %%
scores = load_eval_split(EVAL_DIR, SPLIT)
y_true = scores.y_true

method1_precision, method1_recall = precision_recall_at_threshold(
    y_true, scores.method1_scores, threshold=0.5
)
classifier_precisions, classifier_recalls = precision_recall_over_thresholds(
    y_true, scores.classifier_scores, THRESHOLDS
)

probe_precisions, probe_recalls, probe_best_f1s = [], [], []
probe_best_pr: list[tuple[float, float]] = []
for layer_idx in range(NUM_LLAMA_LAYERS):
    layer_scores = scores.probe_scores[layer_idx]
    p, r = precision_recall_at_threshold(y_true, layer_scores, PROBE_THRESHOLD)
    probe_precisions.append(p)
    probe_recalls.append(r)
    best_th, best_f1 = best_f1_threshold(y_true, layer_scores)
    probe_best_f1s.append(best_f1)
    probe_best_pr.append(
        precision_recall_at_threshold(y_true, layer_scores, best_th)
    )

method1_best_th, method1_best_f1 = best_f1_threshold(y_true, scores.method1_scores)
method1_best_p, method1_best_r = precision_recall_at_threshold(
    y_true, scores.method1_scores, method1_best_th
)

stack_precisions = stack_recalls = None
stack_best_f1 = None
stack_best_pr: tuple[float, float] | None = None
if scores.probe_stack_scores is not None:
    stack_precisions, stack_recalls = precision_recall_over_thresholds(
        y_true, scores.probe_stack_scores, THRESHOLDS
    )
    stack_best_th, stack_best_f1 = best_f1_threshold(y_true, scores.probe_stack_scores)
    stack_best_pr = precision_recall_at_threshold(
        y_true, scores.probe_stack_scores, stack_best_th
    )

# Best F1 among non-text-classifier methods (exclude Method 2).
candidates: list[tuple[str, float, float, float, str]] = [
    (
        "Method 1: Llama N/A",
        method1_best_f1,
        method1_best_r,
        method1_best_p,
        "method1",
    ),
]
best_layer = int(np.argmax(probe_best_f1s))
best_layer_p, best_layer_r = probe_best_pr[best_layer]
candidates.append(
    (
        f"Method 3: Probes (layer {best_layer})",
        probe_best_f1s[best_layer],
        best_layer_r,
        best_layer_p,
        "method3",
    )
)
if stack_best_f1 is not None:
    stack_p, stack_r = stack_best_pr
    candidates.append(
        (
            "Method 4: Probe stack",
            stack_best_f1,
            stack_r,
            stack_p,
            "method4",
        )
    )

best_name, best_f1, best_recall, best_precision, _ = max(candidates, key=lambda x: x[1])
print(f"Best non-classifier F1: {best_name} ({best_f1:.4f})")

# %%
fig, ax = plt.subplots(figsize=(8, 6))

ax.scatter(
    [method1_recall],
    [method1_precision],
    c="#1f77b4",
    marker="o",
    s=120,
    alpha=0.85,
    label="Method 1: Llama N/A",
)
ax.scatter(
    classifier_recalls,
    classifier_precisions,
    c="#ff7f0e",
    marker="s",
    s=60,
    alpha=0.85,
    label="Method 2: Classifier",
)
ax.scatter(
    probe_recalls,
    probe_precisions,
    c="#2ca02c",
    marker="^",
    s=60,
    alpha=0.85,
    label="Method 3: Probes",
)
if stack_precisions is not None:
    ax.scatter(
        stack_recalls,
        stack_precisions,
        c="#9467bd",
        marker="v",
        s=60,
        alpha=0.85,
        label="Method 4: Probe stack",
    )

ax.scatter(
    [best_recall],
    [best_precision],
    c=HIGHLIGHT_COLOR,
    marker="*",
    s=280,
    edgecolors="black",
    linewidths=0.8,
    zorder=5,
    label=f"Best non-classifier ({best_name})",
)

ax.set_xlabel("Recall (sufficient)")
ax.set_ylabel("Precision (sufficient)")
ax.set_title(f"Precision–Recall tradeoff on {SPLIT} set")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.grid(True, alpha=0.3)
ax.legend(loc="best")
fig.tight_layout()
plt.show()

# %%
