import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.eval_io import method5_cascade_path, write_json
from methods.method5_cascade import (
    best_probe_layer_by_auroc,
    config_result_to_dict,
    evaluate_all_configs,
    probe_base_latency_sec,
)
from methods.metrics import binary_auroc
from methods.plot_data import load_eval_split


def score_method5_cascade_split(eval_dir: Path, split: str) -> dict:
    scores = load_eval_split(eval_dir, split)

    timing = scores.timing or {}
    probe_layer = best_probe_layer_by_auroc(scores.y_true, scores.probe_scores)
    probe_p = scores.probe_scores[probe_layer]
    layer_auroc = binary_auroc(scores.y_true, probe_p)
    probe_latency = probe_base_latency_sec(timing)
    classifier_latency = timing.get("classifier_per_example_sec")

    results = evaluate_all_configs(
        scores.y_true,
        probe_p,
        scores.classifier_scores,
        scores.timing,
    )

    return {
        "split": split,
        "n_examples": len(scores.ids),
        "probe_layer": probe_layer,
        "probe_layer_auroc": layer_auroc,
        "probe_base_latency_sec": probe_latency,
        "classifier_latency_sec": classifier_latency,
        "configs": [config_result_to_dict(result) for result in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score Method 5 cascade configs from best single probe + classifier scores"
    )
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    payload = score_method5_cascade_split(args.eval_dir, args.split)
    output_path = method5_cascade_path(args.eval_dir, args.split)
    write_json(output_path, payload)

    print(
        f"Wrote {len(payload['configs'])} configs to {output_path} "
        f"(probe layer {payload['probe_layer']}, AUROC={payload['probe_layer_auroc']:.4f})"
    )
    for cfg in payload["configs"]:
        lat = cfg["latency_per_example_sec"]
        lat_str = f"{lat:.6f}s" if lat is not None else "n/a"
        print(
            f"  {cfg['name']}: F1={cfg['f1']:.4f}, "
            f"frac_clf={cfg['frac_classifier']:.3f}, latency={lat_str}"
        )


if __name__ == "__main__":
    main()
