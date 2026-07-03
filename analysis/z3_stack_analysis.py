# %%
"""Method 5 threshold analysis: probe-stack gating + classifier fallback.

Method 5 routing (stack score p):
  p <= low_threshold           -> predict N/A (0)
  p >= high_threshold          -> predict sufficient (1)
  low_threshold < p < high     -> text classifier at clf_threshold

Writes JSON + plots under outputs/eval/analysis/.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.metrics import (
    THRESHOLDS,
    best_f1_threshold,
    f1_at_threshold,
    precision_recall_at_threshold,
)
from methods.plot_data import load_eval_split

EVAL_DIR = ROOT / "outputs/eval"
SPLIT = "test"
OUTPUT_DIR = EVAL_DIR / "analysis"
PLOT_DIR = EVAL_DIR / "plots"

# Grid for (low, high) band edges; classifier uses THRESHOLDS from metrics.py.
BAND_THRESHOLDS = THRESHOLDS
MIN_BAND_WIDTH = 0.05  # require high - low >= this to avoid degenerate bands


def stack_base_latency_sec(scores) -> float | None:
    timing = scores.timing or {}
    probes_latency = timing.get("probes_per_example_sec")
    if probes_latency is None:
        return None
    stack_score = scores.probe_stack_latency_sec or 0.0
    return float(probes_latency) + float(stack_score)


def method5_predict(
    stack_p: np.ndarray,
    clf_scores: np.ndarray,
    low: float,
    high: float,
    clf_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predictions, routed_to_classifier mask)."""
    preds = np.zeros(len(stack_p), dtype=np.int64)
    mid = (stack_p > low) & (stack_p < high)
    preds[stack_p <= low] = 0
    preds[stack_p >= high] = 1
    preds[mid] = (clf_scores[mid] >= clf_threshold).astype(np.int64)
    return preds, mid


def confusion_from_preds(y_true: np.ndarray, preds: np.ndarray) -> dict:
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def band_error_rates(
    y_true: np.ndarray,
    stack_p: np.ndarray,
    low: float,
    high: float,
) -> dict:
    """Errors if we auto-route without classifier (useful for picking band edges)."""
    low_mask = stack_p <= low
    high_mask = stack_p >= high
    mid_mask = (stack_p > low) & (stack_p < high)

    low_n = int(low_mask.sum())
    high_n = int(high_mask.sum())
    mid_n = int(mid_mask.sum())

    low_fn = int((low_mask & (y_true == 1)).sum())  # missed sufficient
    high_fp = int((high_mask & (y_true == 0)).sum())  # false sufficient

    return {
        "n_low": low_n,
        "n_high": high_n,
        "n_mid": mid_n,
        "frac_low": low_n / len(y_true),
        "frac_high": high_n / len(y_true),
        "frac_mid": mid_n / len(y_true),
        "low_band_fn_rate": low_fn / low_n if low_n else 0.0,
        "high_band_fp_rate": high_fp / high_n if high_n else 0.0,
        "low_band_fn": low_fn,
        "high_band_fp": high_fp,
    }


def evaluate_config(
    y_true: np.ndarray,
    stack_p: np.ndarray,
    clf_scores: np.ndarray,
    low: float,
    high: float,
    clf_threshold: float,
    stack_latency_sec: float | None,
    classifier_latency_sec: float | None,
) -> dict:
    preds, mid = method5_predict(stack_p, clf_scores, low, high, clf_threshold)
    metrics = confusion_from_preds(y_true, preds)
    bands = band_error_rates(y_true, stack_p, low, high)

    frac_classifier = float(mid.mean())
    combined_latency = None
    if stack_latency_sec is not None and classifier_latency_sec is not None:
        combined_latency = stack_latency_sec + frac_classifier * classifier_latency_sec

    return {
        "low_threshold": float(low),
        "high_threshold": float(high),
        "classifier_threshold": float(clf_threshold),
        "band_width": float(high - low),
        **metrics,
        **bands,
        "frac_classifier": frac_classifier,
        "latency_per_example_sec": combined_latency,
    }


def pareto_frontier(configs: list[dict], x_key: str, y_key: str) -> list[dict]:
    """Non-dominated configs: higher y, lower x is better."""
    sorted_configs = sorted(configs, key=lambda c: (c[x_key], -c[y_key]))
    frontier: list[dict] = []
    best_y = -1.0
    for cfg in sorted_configs:
        y = cfg[y_key]
        if y > best_y:
            frontier.append(cfg)
            best_y = y
    return frontier


def percentile_table(scores: np.ndarray, y_true: np.ndarray) -> dict:
    out = {}
    for label, name in [(0, "insufficient"), (1, "sufficient")]:
        subset = scores[y_true == label]
        out[name] = {
            "n": int(len(subset)),
            "mean": float(subset.mean()),
            "std": float(subset.std()),
            "percentiles": {
                str(p): float(np.percentile(subset, p))
                for p in [5, 10, 25, 50, 75, 90, 95]
            },
        }
    return out


scores = load_eval_split(EVAL_DIR, SPLIT)
if scores.probe_stack_scores is None:
    raise SystemExit("probe_stack.jsonl required; run eval/score_probe_stack.py first.")

y_true = scores.y_true
stack_p = scores.probe_stack_scores
clf_scores = scores.classifier_scores
timing = scores.timing or {}

stack_latency = stack_base_latency_sec(scores)
classifier_latency = timing.get("classifier_per_example_sec")
method4_best_th, method4_best_f1 = best_f1_threshold(y_true, stack_p)
clf_best_th, clf_best_f1 = best_f1_threshold(y_true, clf_scores)

n = len(y_true)
pos_rate = float(y_true.mean())

print("=" * 72)
print("METHOD 5 THRESHOLD ANALYSIS")
print("=" * 72)
print(f"split: {SPLIT}, n_examples: {n}, positive_rate (sufficient): {pos_rate:.4f}")
print()
print("Reference anchors (for tradeoff comparison):")
print(f"  Method 2 classifier alone: best_f1={clf_best_f1:.4f} @ th={clf_best_th:.2f}, "
      f"latency={classifier_latency:.6f}s" if classifier_latency else "  Method 2: no timing")
print(f"  Method 4 probe stack alone: best_f1={method4_best_f1:.4f} @ th={method4_best_th:.2f}, "
      f"latency={stack_latency:.6f}s" if stack_latency else "  Method 4: no timing")
if stack_latency and classifier_latency:
    print(f"  Latency delta (classifier - stack): {classifier_latency - stack_latency:.6f}s per example")
print()

print("Stack score distribution by label (pick low/high band edges):")
dist = percentile_table(stack_p, y_true)
for label_name, stats in dist.items():
    p = stats["percentiles"]
    print(
        f"  {label_name:12s} n={stats['n']:5d}  "
        f"mean={stats['mean']:.3f}  "
        f"p25={p['25']:.3f}  p50={p['50']:.3f}  p75={p['75']:.3f}  "
        f"p10={p['10']:.3f}  p90={p['90']:.3f}"
    )
print()
print("Separation gap (sufficient p10 - insufficient p90): "
      f"{dist['sufficient']['percentiles']['10'] - dist['insufficient']['percentiles']['90']:.3f}")
print()

print("Auto-route error rates at candidate band edges (no classifier in middle band):")
print(f"{'low':>6} {'high':>6} {'width':>6} {'frac_low':>9} {'frac_high':>10} "
      f"{'frac_mid':>9} {'low_FN%':>8} {'high_FP%':>9}")
edge_rows = []
for low in BAND_THRESHOLDS:
    for high in BAND_THRESHOLDS:
        if high - low < MIN_BAND_WIDTH:
            continue
        bands = band_error_rates(y_true, stack_p, float(low), float(high))
        edge_rows.append({"low": float(low), "high": float(high), **bands})
        if float(low) in {0.15, 0.25, 0.35} and float(high) in {0.65, 0.75, 0.85}:
            print(
                f"{low:6.2f} {high:6.2f} {high - low:6.2f} "
                f"{bands['frac_low']:9.3f} {bands['frac_high']:10.3f} "
                f"{bands['frac_mid']:9.3f} "
                f"{100 * bands['low_band_fn_rate']:7.1f}% "
                f"{100 * bands['high_band_fp_rate']:8.1f}%"
            )
print("  (subset shown; full edge_rows in JSON output)")
print()

print("Middle-band classifier quality (if we only classify uncertain examples):")
mid_rows = []
for low in BAND_THRESHOLDS:
    for high in BAND_THRESHOLDS:
        if high - low < MIN_BAND_WIDTH:
            continue
        mid = (stack_p > low) & (stack_p < high)
        if mid.sum() == 0:
            continue
        mid_y = y_true[mid]
        mid_clf = clf_scores[mid]
        best_th, best_f1 = best_f1_threshold(mid_y, mid_clf)
        p, r = precision_recall_at_threshold(mid_y, mid_clf, best_th)
        mid_rows.append({
            "low": float(low),
            "high": float(high),
            "n_mid": int(mid.sum()),
            "frac_mid": float(mid.mean()),
            "mid_pos_rate": float(mid_y.mean()),
            "best_clf_threshold_on_mid": best_th,
            "best_f1_on_mid": best_f1,
            "precision_on_mid": p,
            "recall_on_mid": r,
        })

mid_rows.sort(key=lambda r: -r["best_f1_on_mid"])
print("Top 10 (low, high) bands by classifier F1 on middle band only:")
for row in mid_rows[:10]:
    print(
        f"  low={row['low']:.2f} high={row['high']:.2f} "
        f"mid_frac={row['frac_mid']:.3f} mid_n={row['n_mid']} "
        f"clf_best_f1={row['best_f1_on_mid']:.4f} @ clf_th={row['best_clf_threshold_on_mid']:.2f}"
    )
print()

print("Full Method 5 grid search (low, high, classifier_threshold)...")
configs: list[dict] = []
for low in BAND_THRESHOLDS:
    for high in BAND_THRESHOLDS:
        if high - low < MIN_BAND_WIDTH:
            continue
        for clf_th in THRESHOLDS:
            cfg = evaluate_config(
                y_true,
                stack_p,
                clf_scores,
                float(low),
                float(high),
                float(clf_th),
                stack_latency,
                classifier_latency,
            )
            configs.append(cfg)

configs.sort(key=lambda c: -c["f1"])
print(f"  evaluated {len(configs)} configs")
print()
print("Top 15 configs by F1:")
print(f"{'low':>6} {'high':>6} {'clf_th':>7} {'F1':>7} {'prec':>7} {'rec':>7} "
      f"{'frac_clf':>9} {'latency':>10}")
for cfg in configs[:15]:
    lat = cfg["latency_per_example_sec"]
    lat_str = f"{lat:.6f}" if lat is not None else "n/a"
    print(
        f"{cfg['low_threshold']:6.2f} {cfg['high_threshold']:6.2f} "
        f"{cfg['classifier_threshold']:7.2f} "
        f"{cfg['f1']:7.4f} {cfg['precision']:7.4f} {cfg['recall']:7.4f} "
        f"{cfg['frac_classifier']:9.3f} {lat_str:>10}"
    )
print()

valid_latency = [c for c in configs if c["latency_per_example_sec"] is not None]
f1_pareto = pareto_frontier(valid_latency, "frac_classifier", "f1")
lat_pareto = pareto_frontier(valid_latency, "latency_per_example_sec", "f1")

print("Pareto frontier: best F1 for each classifier fraction (non-dominated):")
print(f"{'frac_clf':>9} {'F1':>7} {'low':>6} {'high':>6} {'clf_th':>7} {'latency':>10}")
for cfg in sorted(f1_pareto, key=lambda c: c["frac_classifier"])[:20]:
    print(
        f"{cfg['frac_classifier']:9.3f} {cfg['f1']:7.4f} "
        f"{cfg['low_threshold']:6.2f} {cfg['high_threshold']:6.2f} "
        f"{cfg['classifier_threshold']:7.2f} "
        f"{cfg['latency_per_example_sec']:10.6f}"
    )
print()

print("Pareto frontier: best F1 for each latency (non-dominated):")
print(f"{'latency':>10} {'F1':>7} {'frac_clf':>9} {'low':>6} {'high':>6} {'clf_th':>7}")
for cfg in sorted(lat_pareto, key=lambda c: c["latency_per_example_sec"])[:20]:
    print(
        f"{cfg['latency_per_example_sec']:10.6f} {cfg['f1']:7.4f} "
        f"{cfg['frac_classifier']:9.3f} "
        f"{cfg['low_threshold']:6.2f} {cfg['high_threshold']:6.2f} "
        f"{cfg['classifier_threshold']:7.2f}"
    )
print()

# Configs that beat or match method 4 F1 with less classifier usage
beats_m4 = [c for c in configs if c["f1"] >= method4_best_f1 - 1e-9]
beats_m4.sort(key=lambda c: c["frac_classifier"])
print(f"Configs with F1 >= Method 4 ({method4_best_f1:.4f}): {len(beats_m4)}")
if beats_m4:
    best_eff = beats_m4[0]
    print(
        "  Most efficient among them (min frac_classifier): "
        f"low={best_eff['low_threshold']:.2f} high={best_eff['high_threshold']:.2f} "
        f"clf_th={best_eff['classifier_threshold']:.2f} "
        f"F1={best_eff['f1']:.4f} frac_clf={best_eff['frac_classifier']:.3f}"
    )
    if stack_latency and classifier_latency:
        full_clf_lat = stack_latency + classifier_latency
        m5_lat = best_eff["latency_per_example_sec"]
        print(f"  Method 5 latency: {m5_lat:.6f}s vs full classifier cascade: {full_clf_lat:.6f}s")
print()

# Best F1 per (low, high) after optimizing classifier threshold — heatmap input
band_best: list[dict] = []
for low in BAND_THRESHOLDS:
    for high in BAND_THRESHOLDS:
        if high - low < MIN_BAND_WIDTH:
            continue
        subset = [
            c for c in configs
            if c["low_threshold"] == float(low) and c["high_threshold"] == float(high)
        ]
        best = max(subset, key=lambda c: c["f1"])
        band_best.append({
            "low": float(low),
            "high": float(high),
            "best_f1": best["f1"],
            "best_clf_threshold": best["classifier_threshold"],
            "frac_classifier": best["frac_classifier"],
            "latency_per_example_sec": best["latency_per_example_sec"],
        })

best_overall = configs[0]
print("Recommended starting points for Method 5 implementation:")
print(f"  1. Max F1: low={best_overall['low_threshold']:.2f} "
      f"high={best_overall['high_threshold']:.2f} "
      f"clf_th={best_overall['classifier_threshold']:.2f} "
      f"-> F1={best_overall['f1']:.4f}, frac_clf={best_overall['frac_classifier']:.3f}")
if beats_m4:
    print(f"  2. Min classifier @ F1>={method4_best_f1:.4f}: "
          f"low={best_eff['low_threshold']:.2f} high={best_eff['high_threshold']:.2f} "
          f"clf_th={best_eff['classifier_threshold']:.2f}")
if valid_latency:
    # Best F1 with frac_classifier <= 0.25
    low_usage = [c for c in valid_latency if c["frac_classifier"] <= 0.25]
    if low_usage:
        cfg25 = max(low_usage, key=lambda c: c["f1"])
        print(f"  3. Low usage (frac_clf<=0.25): low={cfg25['low_threshold']:.2f} "
              f"high={cfg25['high_threshold']:.2f} clf_th={cfg25['classifier_threshold']:.2f} "
              f"-> F1={cfg25['f1']:.4f}, frac_clf={cfg25['frac_classifier']:.3f}")
print()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

payload = {
    "split": SPLIT,
    "n_examples": n,
    "positive_rate": pos_rate,
    "reference_methods": {
        "method2_classifier": {
            "best_threshold": clf_best_th,
            "best_f1": clf_best_f1,
            "latency_per_example_sec": classifier_latency,
        },
        "method4_probe_stack": {
            "best_threshold": method4_best_th,
            "best_f1": method4_best_f1,
            "latency_per_example_sec": stack_latency,
        },
    },
    "stack_score_distribution": dist,
    "band_edge_candidates": edge_rows,
    "middle_band_classifier_quality": mid_rows,
    "grid_search": {
        "band_thresholds": BAND_THRESHOLDS.tolist(),
        "classifier_thresholds": THRESHOLDS.tolist(),
        "min_band_width": MIN_BAND_WIDTH,
        "n_configs": len(configs),
        "top_by_f1": configs[:50],
        "pareto_f1_vs_frac_classifier": f1_pareto,
        "pareto_f1_vs_latency": lat_pareto,
        "best_per_band_pair": band_best,
        "best_overall": best_overall,
        "beats_method4_f1": beats_m4[:20],
    },
}
json_path = OUTPUT_DIR / f"method5_threshold_analysis_{SPLIT}.json"
with json_path.open("w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
print(f"Wrote {json_path}")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Stack score histogram by label
ax = axes[0, 0]
ax.hist(stack_p[y_true == 0], bins=40, alpha=0.6, label="insufficient", density=True)
ax.hist(stack_p[y_true == 1], bins=40, alpha=0.6, label="sufficient", density=True)
ax.set_xlabel("Probe stack score p")
ax.set_ylabel("Density")
ax.set_title("Stack score distribution (band edge guide)")
ax.legend()
ax.grid(True, alpha=0.3)

# F1 vs classifier fraction
ax = axes[0, 1]
fracs = [c["frac_classifier"] for c in valid_latency]
f1s = [c["f1"] for c in valid_latency]
ax.scatter(fracs, f1s, c="#8c564b", s=8, alpha=0.35)
pareto_fracs = [c["frac_classifier"] for c in f1_pareto]
pareto_f1s = [c["f1"] for c in f1_pareto]
ax.plot(pareto_fracs, pareto_f1s, "r-o", markersize=4, label="Pareto frontier")
ax.axhline(method4_best_f1, color="#9467bd", ls="--", label=f"Method 4 F1={method4_best_f1:.3f}")
ax.axhline(clf_best_f1, color="#ff7f0e", ls="--", label=f"Method 2 F1={clf_best_f1:.3f}")
ax.set_xlabel("Fraction sent to classifier")
ax.set_ylabel("Method 5 F1")
ax.set_title("Effectiveness vs classifier usage")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# F1 vs latency
ax = axes[1, 0]
lats = [c["latency_per_example_sec"] for c in valid_latency]
ax.scatter(lats, f1s, c="#8c564b", s=8, alpha=0.35)
pareto_lats = [c["latency_per_example_sec"] for c in lat_pareto]
pareto_lat_f1s = [c["f1"] for c in lat_pareto]
ax.plot(pareto_lats, pareto_lat_f1s, "r-o", markersize=4, label="Pareto frontier")
if stack_latency:
    ax.axvline(stack_latency, color="#9467bd", ls="--", label="Method 4 latency")
if classifier_latency and stack_latency:
    ax.axvline(stack_latency + classifier_latency, color="#ff7f0e", ls="--", label="Stack+full clf")
ax.set_xlabel("Per-example latency (sec)")
ax.set_ylabel("Method 5 F1")
ax.set_title("Effectiveness vs latency")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# Heatmap: best F1 per (low, high)
ax = axes[1, 1]
lows = sorted(set(b["low"] for b in band_best))
highs = sorted(set(b["high"] for b in band_best))
heatmap = np.full((len(lows), len(highs)), np.nan)
for entry in band_best:
    i = lows.index(entry["low"])
    j = highs.index(entry["high"])
    heatmap[i, j] = entry["best_f1"]
im = ax.imshow(heatmap, aspect="auto", origin="lower", cmap="viridis")
ax.set_xticks(range(len(highs)))
ax.set_xticklabels([f"{h:.2f}" for h in highs], rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(len(lows)))
ax.set_yticklabels([f"{l:.2f}" for l in lows], fontsize=7)
ax.set_xlabel("high_threshold")
ax.set_ylabel("low_threshold")
ax.set_title("Best F1 (clf threshold optimized per cell)")
fig.colorbar(im, ax=ax, fraction=0.046)

fig.suptitle(f"Method 5 threshold tradeoffs ({SPLIT}, n={n})", fontsize=12)
fig.tight_layout()
plot_path = PLOT_DIR / f"method5_threshold_analysis_{SPLIT}.png"
fig.savefig(plot_path, dpi=150)
print(f"Wrote {plot_path}")
plt.show()


# %%
