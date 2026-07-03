import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.constants import NUM_LLAMA_LAYERS
from methods.metrics import (
    PROBE_THRESHOLD,
    THRESHOLDS,
    best_f1_threshold,
    binary_auroc,
    f1_at_threshold,
    precision_recall_at_threshold,
    precision_recall_over_thresholds,
)
from methods.method5_cascade import (
    METHOD5_COLOR,
    METHOD5_LABEL,
    METHOD5_MARKER,
)
from methods.plot_data import EvalScores, load_eval_split
from methods.parsing import check_parse_examples

PLOT_CHOICES = frozenset({"pr_scatter", "probe_layers", "efficiency", "summary"})
EXPECTED_ARTIFACT_COUNT = 4
EXPECTED_PR_SCATTER_POINTS_BASE = 1 + 19 + 32
EXPECTED_PR_SCATTER_POINTS_WITH_STACK = EXPECTED_PR_SCATTER_POINTS_BASE + 19
METHOD5_CONFIG_COUNT = 6
EXPECTED_PR_SCATTER_POINTS_WITH_METHOD5 = EXPECTED_PR_SCATTER_POINTS_WITH_STACK + METHOD5_CONFIG_COUNT
EXPECTED_EFFICIENCY_POINTS_BASE = 3
EXPECTED_EFFICIENCY_POINTS_WITH_STACK = 4
EXPECTED_EFFICIENCY_POINTS_WITH_METHOD5 = EXPECTED_EFFICIENCY_POINTS_WITH_STACK + METHOD5_CONFIG_COUNT
METHOD4_COLOR = "#9467bd"
METHOD4_MARKER = "v"
METHOD1_LABEL = "Method 1: Llama N/A"
README_PR_AXIS_MIN = 0.75
README_PR_AXIS_MAX = 1.0


def combined_probe_stack_latency(scores: EvalScores) -> float | None:
    timing = scores.timing or {}
    probes_latency = timing.get("probes_per_example_sec")
    if probes_latency is None:
        return None
    stack_score = scores.probe_stack_latency_sec or 0.0
    return float(probes_latency) + float(stack_score)


def print_sanity_stats(scores: EvalScores, split: str) -> None:
    n_examples = len(scores.ids)
    na_rate = float(np.mean(scores.method1_scores == 0.0))
    print(f"split: {split}")
    print(f"n_examples: {n_examples}")
    print(f"method1_na_rate: {na_rate:.4f}")
    if scores.probe_stack_scores is not None:
        print(f"probe_stack: loaded ({len(scores.probe_stack_scores)} scores)")
        if scores.probe_stack_latency_sec is not None:
            print(f"probe_stack_score_latency_sec: {scores.probe_stack_latency_sec:.6f}")
    else:
        print("probe_stack: not found (skipping method 4)")
    if scores.method5_configs is not None:
        print(f"method5_cascade: loaded ({len(scores.method5_configs)} configs)")
        if scores.method5_probe_layer is not None:
            print(
                f"  probe layer {scores.method5_probe_layer} "
                f"(AUROC={scores.method5_probe_layer_auroc:.4f})"
            )
    else:
        print("method5_cascade: not found (skipping method 5)")


def _build_pr_scatter_series(scores: EvalScores) -> list[tuple[str, np.ndarray, np.ndarray, str, str, int]]:
    y_true = scores.y_true

    method1_precision, method1_recall = precision_recall_at_threshold(
        y_true,
        scores.method1_scores,
        threshold=0.5,
    )
    classifier_precisions, classifier_recalls = precision_recall_over_thresholds(
        y_true,
        scores.classifier_scores,
        THRESHOLDS,
    )

    probe_precisions = []
    probe_recalls = []
    for layer_idx in range(NUM_LLAMA_LAYERS):
        precision, recall = precision_recall_at_threshold(
            y_true,
            scores.probe_scores[layer_idx],
            PROBE_THRESHOLD,
        )
        probe_precisions.append(precision)
        probe_recalls.append(recall)

    series: list[tuple[str, np.ndarray, np.ndarray, str, str, int]] = [
        (
            METHOD1_LABEL,
            np.array([method1_precision]),
            np.array([method1_recall]),
            "#1f77b4",
            "o",
            120,
        ),
        (
            "Method 2: Classifier",
            classifier_precisions,
            classifier_recalls,
            "#ff7f0e",
            "s",
            60,
        ),
        (
            "Method 3: Probes",
            np.array(probe_precisions),
            np.array(probe_recalls),
            "#2ca02c",
            "^",
            60,
        ),
    ]

    if scores.probe_stack_scores is not None:
        stack_precisions, stack_recalls = precision_recall_over_thresholds(
            y_true,
            scores.probe_stack_scores,
            THRESHOLDS,
        )
        series.append(
            (
                "Method 4: Probe stack",
                stack_precisions,
                stack_recalls,
                METHOD4_COLOR,
                METHOD4_MARKER,
                60,
            )
        )

    if scores.method5_configs is not None:
        series.append(
            (
                METHOD5_LABEL,
                np.array([cfg.precision for cfg in scores.method5_configs]),
                np.array([cfg.recall for cfg in scores.method5_configs]),
                METHOD5_COLOR,
                METHOD5_MARKER,
                80,
            )
        )

    return series


def plot_pr_scatter(
    scores: EvalScores,
    output_path: Path,
    split: str,
    *,
    include_method1: bool = True,
    axis_min: float = -0.02,
    axis_max: float = 1.02,
) -> None:
    series = _build_pr_scatter_series(scores)
    if not include_method1:
        series = [entry for entry in series if entry[0] != METHOD1_LABEL]

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, precisions, recalls, color, marker, size in series:
        ax.scatter(
            recalls,
            precisions,
            c=color,
            marker=marker,
            s=size,
            alpha=0.85,
            label=name,
        )

    ax.set_xlabel("Recall (sufficient)")
    ax.set_ylabel("Precision (sufficient)")
    title = f"Precision–Recall tradeoff on {split} set"
    if not include_method1:
        title += " (Methods 2–5)"
    ax.set_title(title)
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_probe_metrics_by_layer(scores: EvalScores, output_path: Path, split: str) -> None:
    y_true = scores.y_true
    layers = np.arange(NUM_LLAMA_LAYERS)
    aurocs = [
        binary_auroc(y_true, scores.probe_scores[layer_idx])
        for layer_idx in range(NUM_LLAMA_LAYERS)
    ]
    f1_scores = [
        f1_at_threshold(y_true, scores.probe_scores[layer_idx], PROBE_THRESHOLD)
        for layer_idx in range(NUM_LLAMA_LAYERS)
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(layers, aurocs, color="#2ca02c", label="AUROC")
    ax.plot(
        layers,
        f1_scores,
        color="#2ca02c",
        linestyle="--",
        label=f"F1 @ t={PROBE_THRESHOLD}",
    )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Metric")
    ax.set_title(f"Probe metrics by layer ({split})")
    ax.set_xticks(layers[::4])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _efficiency_points(
    scores: EvalScores,
    *,
    include_method1: bool = True,
) -> list[tuple[str, float, float, str]]:
    timing = scores.timing or {}
    points: list[tuple[str, float, float, str]] = []

    if include_method1:
        method1_latency = timing.get("method1_per_example_sec")
        if method1_latency is not None:
            points.append(
                (
                    METHOD1_LABEL,
                    float(method1_latency),
                    f1_at_threshold(scores.y_true, scores.method1_scores, 0.5),
                    "#1f77b4",
                )
            )

    classifier_latency = timing.get("classifier_per_example_sec")
    if classifier_latency is not None:
        _, best_f1 = best_f1_threshold(scores.y_true, scores.classifier_scores)
        points.append(
            (
                "Method 2: Classifier",
                float(classifier_latency),
                best_f1,
                "#ff7f0e",
            )
        )

    probes_latency = timing.get("probes_per_example_sec")
    if probes_latency is not None:
        layer_aurocs = [
            binary_auroc(scores.y_true, scores.probe_scores[layer_idx])
            for layer_idx in range(NUM_LLAMA_LAYERS)
        ]
        best_layer = int(np.nanargmax(layer_aurocs))
        points.append(
            (
                f"Method 3: Probes (layer {best_layer})",
                float(probes_latency),
                f1_at_threshold(
                    scores.y_true,
                    scores.probe_scores[best_layer],
                    PROBE_THRESHOLD,
                ),
                "#2ca02c",
            )
        )

    if scores.probe_stack_scores is not None:
        stack_latency = combined_probe_stack_latency(scores)
        if stack_latency is not None:
            _, stack_best_f1 = best_f1_threshold(scores.y_true, scores.probe_stack_scores)
            points.append(
                (
                    "Method 4: Probe stack",
                    stack_latency,
                    stack_best_f1,
                    METHOD4_COLOR,
                )
            )

    if scores.method5_configs is not None:
        for cfg in scores.method5_configs:
            if cfg.latency_per_example_sec is not None:
                points.append(
                    (
                        METHOD5_LABEL,
                        cfg.latency_per_example_sec,
                        cfg.f1,
                        METHOD5_COLOR,
                    )
                )

    return points


def plot_metric_vs_latency(
    scores: EvalScores,
    output_path: Path,
    split: str,
    *,
    include_method1: bool = True,
) -> bool:
    points = _efficiency_points(scores, include_method1=include_method1)
    if not points:
        print("Skipping efficiency plot: no per-method latency data in timing.json")
        return False

    fig, ax = plt.subplots(figsize=(8, 5))
    method5_points = [p for p in points if p[0] == METHOD5_LABEL]
    other_points = [p for p in points if p[0] != METHOD5_LABEL]

    for label, latency, f1, color in other_points:
        ax.scatter(latency, f1, c=color, s=80, alpha=0.85, label=label)

    if method5_points:
        m5_lats = [p[1] for p in method5_points]
        m5_f1s = [p[2] for p in method5_points]
        ax.scatter(
            m5_lats,
            m5_f1s,
            c=METHOD5_COLOR,
            marker=METHOD5_MARKER,
            s=90,
            alpha=0.85,
            label=METHOD5_LABEL,
        )
        if len(method5_points) >= 2:
            sorted_pairs = sorted(zip(m5_lats, m5_f1s), key=lambda pair: pair[0])
            ax.plot(
                [p[0] for p in sorted_pairs],
                [p[1] for p in sorted_pairs],
                color=METHOD5_COLOR,
                alpha=0.35,
                linewidth=1.5,
                zorder=1,
            )

    ax.set_xlabel("Per-example latency (sec)")
    ax.set_ylabel("F1 (sufficient)")
    title = f"F1 vs latency ({split})"
    if not include_method1:
        title += " (Methods 2–5)"
    ax.set_title(title)

    if not include_method1:
        max_latency = max(p[1] for p in points)
        ax.set_xlim(-0.0002, max_latency * 1.12)
        f1_values = [p[2] for p in points]
        ax.set_ylim(min(f1_values) - 0.015, max(f1_values) + 0.008)

    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return True


def write_summary_metrics(scores: EvalScores, output_path: Path, split: str) -> None:
    y_true = scores.y_true
    timing = scores.timing or {}

    method1_precision, method1_recall = precision_recall_at_threshold(
        y_true,
        scores.method1_scores,
        threshold=0.5,
    )
    classifier_auroc = binary_auroc(y_true, scores.classifier_scores)
    classifier_best_threshold, classifier_best_f1 = best_f1_threshold(
        y_true,
        scores.classifier_scores,
    )
    classifier_precision, classifier_recall = precision_recall_at_threshold(
        y_true,
        scores.classifier_scores,
        classifier_best_threshold,
    )

    per_layer = []
    best_layer = 0
    best_layer_auroc = float("-inf")
    for layer_idx in range(NUM_LLAMA_LAYERS):
        layer_scores = scores.probe_scores[layer_idx]
        layer_auroc = binary_auroc(y_true, layer_scores)
        layer_f1 = f1_at_threshold(y_true, layer_scores, PROBE_THRESHOLD)
        per_layer.append(
            {
                "layer": layer_idx,
                "auroc": layer_auroc,
                "f1_at_probe_threshold": layer_f1,
            }
        )
        if layer_auroc > best_layer_auroc:
            best_layer_auroc = layer_auroc
            best_layer = layer_idx

    summary = {
        "split": split,
        "n_examples": len(scores.ids),
        "method1": {
            "na_rate": float(np.mean(scores.method1_scores == 0.0)),
            "threshold": 0.5,
            "precision": method1_precision,
            "recall": method1_recall,
            "f1": f1_at_threshold(y_true, scores.method1_scores, 0.5),
            "auroc": binary_auroc(y_true, scores.method1_scores),
            "latency_per_example_sec": timing.get("method1_per_example_sec"),
        },
        "method2": {
            "auroc": classifier_auroc,
            "best_threshold": classifier_best_threshold,
            "best_f1": classifier_best_f1,
            "precision_at_best_f1": classifier_precision,
            "recall_at_best_f1": classifier_recall,
            "latency_per_example_sec": timing.get("classifier_per_example_sec"),
        },
        "method3": {
            "probe_threshold": PROBE_THRESHOLD,
            "best_layer_by_auroc": best_layer,
            "best_auroc": best_layer_auroc,
            "f1_at_best_layer": f1_at_threshold(
                y_true,
                scores.probe_scores[best_layer],
                PROBE_THRESHOLD,
            ),
            "latency_per_example_sec": timing.get("probes_per_example_sec"),
            "per_layer": per_layer,
        },
    }

    if scores.probe_stack_scores is not None:
        stack_auroc = binary_auroc(y_true, scores.probe_stack_scores)
        stack_best_threshold, stack_best_f1 = best_f1_threshold(
            y_true,
            scores.probe_stack_scores,
        )
        stack_precision, stack_recall = precision_recall_at_threshold(
            y_true,
            scores.probe_stack_scores,
            stack_best_threshold,
        )
        summary["method4_probe_stack"] = {
            "auroc": stack_auroc,
            "best_threshold": stack_best_threshold,
            "best_f1": stack_best_f1,
            "precision_at_best_f1": stack_precision,
            "recall_at_best_f1": stack_recall,
            "beats_classifier_auroc": stack_auroc > classifier_auroc,
            "beats_classifier_best_f1": stack_best_f1 > classifier_best_f1,
            "latency_per_example_sec": combined_probe_stack_latency(scores),
            "probes_latency_per_example_sec": timing.get("probes_per_example_sec"),
            "stack_score_latency_per_example_sec": scores.probe_stack_latency_sec,
        }

    if scores.method5_configs is not None:
        summary["method5_cascade"] = {
            "n_configs": len(scores.method5_configs),
            "probe_layer": scores.method5_probe_layer,
            "probe_layer_auroc": scores.method5_probe_layer_auroc,
            "probe_base_latency_sec": scores.method5_probe_base_latency_sec,
            "classifier_latency_sec": timing.get("classifier_per_example_sec"),
            "configs": [
                {
                    "id": cfg.id,
                    "name": cfg.name,
                    "low_threshold": cfg.low_threshold,
                    "high_threshold": cfg.high_threshold,
                    "classifier_threshold": cfg.classifier_threshold,
                    "precision": cfg.precision,
                    "recall": cfg.recall,
                    "f1": cfg.f1,
                    "frac_classifier": cfg.frac_classifier,
                    "latency_per_example_sec": cfg.latency_per_example_sec,
                }
                for cfg in scores.method5_configs
            ],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")


def parse_plot_selection(plots_arg: str) -> set[str]:
    if plots_arg == "all":
        return set(PLOT_CHOICES)
    selected = {part.strip() for part in plots_arg.split(",") if part.strip()}
    unknown = selected - PLOT_CHOICES
    if unknown:
        raise ValueError(f"Unknown plot(s): {sorted(unknown)}; expected {sorted(PLOT_CHOICES)} or 'all'")
    if not selected:
        raise ValueError("No plots selected")
    return selected


def artifact_paths(output_dir: Path, split: str) -> dict[str, Path]:
    return {
        "pr_scatter": output_dir / f"pr_scatter_{split}.png",
        "probe_metrics_by_layer": output_dir / f"probe_metrics_by_layer_{split}.png",
        "metric_vs_latency": output_dir / f"metric_vs_latency_{split}.png",
        "summary_metrics": output_dir / f"summary_metrics_{split}.json",
    }


def pr_scatter_point_count(scores: EvalScores) -> int:
    count = EXPECTED_PR_SCATTER_POINTS_BASE
    if scores.probe_stack_scores is not None:
        count += len(THRESHOLDS)
    if scores.method5_configs is not None:
        count += len(scores.method5_configs)
    return count


def expected_pr_scatter_points(scores: EvalScores) -> int:
    if scores.method5_configs is not None:
        return EXPECTED_PR_SCATTER_POINTS_WITH_METHOD5
    if scores.probe_stack_scores is not None:
        return EXPECTED_PR_SCATTER_POINTS_WITH_STACK
    return EXPECTED_PR_SCATTER_POINTS_BASE


def efficiency_point_count(scores: EvalScores) -> int:
    return len(_efficiency_points(scores))


def expected_efficiency_points(scores: EvalScores) -> int:
    if scores.method5_configs is not None:
        return EXPECTED_EFFICIENCY_POINTS_WITH_METHOD5
    if scores.probe_stack_scores is not None:
        return EXPECTED_EFFICIENCY_POINTS_WITH_STACK
    return EXPECTED_EFFICIENCY_POINTS_BASE


def run_smoke_checks(scores: EvalScores, output_dir: Path, split: str) -> None:
    paths = artifact_paths(output_dir, split)
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing plot artifacts: {missing}")

    if len(paths) != EXPECTED_ARTIFACT_COUNT:
        raise ValueError(f"Expected {EXPECTED_ARTIFACT_COUNT} artifacts, found {len(paths)}")

    summary = json.loads(paths["summary_metrics"].read_text(encoding="utf-8"))
    for key in ("method1", "method2", "method3"):
        if key not in summary:
            raise KeyError(f"summary_metrics missing key: {key}")

    if scores.probe_stack_scores is not None:
        if "method4_probe_stack" not in summary:
            raise KeyError("summary_metrics missing key: method4_probe_stack")

    if scores.method5_configs is not None:
        if "method5_cascade" not in summary:
            raise KeyError("summary_metrics missing key: method5_cascade")
        if summary["method5_cascade"]["n_configs"] != len(scores.method5_configs):
            raise ValueError("method5_cascade config count mismatch in summary")

    pr_points = pr_scatter_point_count(scores)
    expected_points = expected_pr_scatter_points(scores)
    if pr_points != expected_points:
        raise ValueError(f"Expected {expected_points} PR scatter points, got {pr_points}")

    efficiency_points = efficiency_point_count(scores)
    expected_efficiency = expected_efficiency_points(scores)
    if efficiency_points != expected_efficiency:
        raise ValueError(
            f"Expected {expected_efficiency} efficiency points, got {efficiency_points}"
        )

    check_parse_examples()

    print("row_counts:")
    print(f"  examples: {len(scores.ids)}")
    print(f"  y_true: {len(scores.y_true)}")
    print(f"  method1_scores: {len(scores.method1_scores)}")
    print(f"  classifier_scores: {len(scores.classifier_scores)}")
    print(f"  probe_scores: {tuple(scores.probe_scores.shape)}")
    if scores.probe_stack_scores is not None:
        print(f"  probe_stack_scores: {len(scores.probe_stack_scores)}")
    if scores.method5_configs is not None:
        print(f"  method5_configs: {len(scores.method5_configs)}")
    print(f"pr_scatter_points: {pr_points}")
    print(f"efficiency_points: {efficiency_points}")
    print("artifacts:")
    for path in paths.values():
        print(f"  {path}")
    print("smoke test passed")


def write_readme_figures(scores: EvalScores, output_dir: Path, split: str) -> None:
    """Publication-style plots for README: exclude Method 1, zoom PR axes."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_metric_vs_latency(
        scores,
        output_dir / f"metric_vs_latency_{split}.png",
        split,
        include_method1=False,
    )
    plot_pr_scatter(
        scores,
        output_dir / f"pr_scatter_{split}.png",
        split,
        include_method1=False,
        axis_min=README_PR_AXIS_MIN,
        axis_max=README_PR_AXIS_MAX,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot evaluation results from saved eval logs")
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval/plots"))
    parser.add_argument(
        "--plots",
        default="all",
        help="Comma-separated plot keys: pr_scatter,probe_layers,efficiency,summary (default: all)",
    )
    parser.add_argument(
        "--readme-figures",
        action="store_true",
        help="Also write trimmed PR + latency plots to figures/ for README",
    )
    args = parser.parse_args()

    selected_plots = parse_plot_selection(args.plots)
    scores = load_eval_split(args.eval_dir, args.split)
    print_sanity_stats(scores, args.split)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.readme_figures:
        readme_dir = ROOT / "figures"
        write_readme_figures(scores, readme_dir, args.split)
        print(f"Wrote {readme_dir / f'metric_vs_latency_{args.split}.png'}")
        print(f"Wrote {readme_dir / f'pr_scatter_{args.split}.png'}")

    if "pr_scatter" in selected_plots:
        output_path = args.output_dir / f"pr_scatter_{args.split}.png"
        plot_pr_scatter(scores, output_path, args.split)
        print(f"Wrote {output_path}")

    if "probe_layers" in selected_plots:
        output_path = args.output_dir / f"probe_metrics_by_layer_{args.split}.png"
        plot_probe_metrics_by_layer(scores, output_path, args.split)
        print(f"Wrote {output_path}")

    if "efficiency" in selected_plots:
        output_path = args.output_dir / f"metric_vs_latency_{args.split}.png"
        if plot_metric_vs_latency(scores, output_path, args.split):
            print(f"Wrote {output_path}")

    if "summary" in selected_plots:
        output_path = args.output_dir / f"summary_metrics_{args.split}.json"
        write_summary_metrics(scores, output_path, args.split)
        print(f"Wrote {output_path}")

    if selected_plots == PLOT_CHOICES:
        run_smoke_checks(scores, args.output_dir, args.split)


if __name__ == "__main__":
    main()
