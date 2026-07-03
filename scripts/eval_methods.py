import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from methods.constants import CLASSIFIER_MODEL_ID, LLAMA_MODEL_ID, MAX_TOKENS, NUM_LLAMA_LAYERS
from methods.dataset import example_to_prompt, load_jsonl
from methods.eval_io import (
    classifier_path,
    ensure_eval_dirs,
    example_to_eval_record,
    examples_path,
    manifest_path,
    method1_path,
    probes_path,
    prompts_path,
    timing_path,
    utc_timestamp,
    write_jsonl,
    write_manifest,
    write_timing,
)
from methods.method1_generate import generate_method1, load_llama
from methods.method2_classify import score_classifier
from methods.method3_probe import score_probes
from methods.truncation import truncate_evidence_sentences


def build_prompt_records(
    rows: list[dict],
    llama_tokenizer,
    classifier_tokenizer,
    max_tokens: int = MAX_TOKENS,
) -> list[dict]:
    records: list[dict] = []
    for row in rows:
        llama_prompt = example_to_prompt(row, llama_tokenizer, max_tokens)
        classifier_prompt = example_to_prompt(row, classifier_tokenizer, max_tokens)
        llama_sentences = truncate_evidence_sentences(
            row["question"],
            row["evidence"],
            llama_tokenizer,
            max_tokens,
        )
        llama_encoded = llama_tokenizer(
            llama_prompt,
            truncation=True,
            max_length=max_tokens,
            add_special_tokens=True,
        )
        classifier_encoded = classifier_tokenizer(
            classifier_prompt,
            truncation=True,
            max_length=max_tokens,
            add_special_tokens=True,
        )
        records.append(
            {
                "id": row["id"],
                "prompt": llama_prompt,
                "llama_input_token_count": len(llama_encoded["input_ids"]),
                "classifier_input_token_count": len(classifier_encoded["input_ids"]),
                "num_evidence_sentences_used": len(llama_sentences),
                "was_truncated": len(llama_sentences) < len(row["evidence"]),
                "prompt_char_length": len(llama_prompt),
            }
        )
    return records


def _record_phase(phase_times: dict, name: str, start_mono: float, start_iso: str) -> None:
    phase_times[name] = {
        "start": start_iso,
        "end": utc_timestamp(),
        "elapsed_sec": time.perf_counter() - start_mono,
    }


def run_eval(args: argparse.Namespace) -> None:
    total_start = time.perf_counter()
    total_start_iso = utc_timestamp()
    phase_times: dict[str, dict] = {}

    rows = load_jsonl(args.data_path)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if not rows:
        raise ValueError(f"No examples loaded from {args.data_path}")

    ensure_eval_dirs(args.output_dir, args.split)
    num_examples = len(rows)

    phase_start = time.perf_counter()
    phase_start_iso = utc_timestamp()
    example_records = [example_to_eval_record(row) for row in rows]
    write_jsonl(examples_path(args.output_dir, args.split), example_records)
    _record_phase(phase_times, "examples", phase_start, phase_start_iso)

    phase_start = time.perf_counter()
    phase_start_iso = utc_timestamp()
    llama_tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_ID)
    classifier_tokenizer = AutoTokenizer.from_pretrained(args.classifier_checkpoint)
    prompt_records = build_prompt_records(rows, llama_tokenizer, classifier_tokenizer)
    write_jsonl(prompts_path(args.output_dir, args.split), prompt_records)
    _record_phase(phase_times, "prompts", phase_start, phase_start_iso)

    method1_total_sec = None
    method1_per_example_sec = None
    if not args.skip_method1:
        phase_start = time.perf_counter()
        phase_start_iso = utc_timestamp()
        llama_tokenizer, llama_model = load_llama()
        method1_records = generate_method1(
            rows,
            batch_size=args.batch_size_llm,
            max_new_tokens=args.max_new_tokens,
            max_tokens=MAX_TOKENS,
            save_logprobs=args.method1_save_logprobs,
            logprobs_top_k=args.method1_logprobs_top_k,
            tokenizer=llama_tokenizer,
            model=llama_model,
        )
        write_jsonl(method1_path(args.output_dir, args.split), method1_records)
        method1_total_sec = time.perf_counter() - phase_start
        method1_per_example_sec = method1_total_sec / num_examples
        _record_phase(phase_times, "method1", phase_start, phase_start_iso)

    classifier_total_sec = None
    classifier_per_example_sec = None
    if not args.skip_method2:
        phase_start = time.perf_counter()
        phase_start_iso = utc_timestamp()
        classifier_records = score_classifier(
            rows,
            checkpoint_dir=args.classifier_checkpoint,
            batch_size=args.batch_size_classifier,
            max_tokens=MAX_TOKENS,
        )
        write_jsonl(classifier_path(args.output_dir, args.split), classifier_records)
        classifier_total_sec = time.perf_counter() - phase_start
        classifier_per_example_sec = classifier_total_sec / num_examples
        _record_phase(phase_times, "method2_classifier", phase_start, phase_start_iso)

    probes_total_sec = None
    probes_per_example_sec = None
    if not args.skip_method3:
        phase_start = time.perf_counter()
        phase_start_iso = utc_timestamp()
        probe_records = score_probes(
            rows,
            probes_dir=args.probes_dir,
            activations_dir=args.activations_dir,
            split=args.split,
        )
        write_jsonl(probes_path(args.output_dir, args.split), probe_records)
        probes_total_sec = time.perf_counter() - phase_start
        probes_per_example_sec = probes_total_sec / num_examples
        _record_phase(phase_times, "method3_probes", phase_start, phase_start_iso)

    total_eval_sec = time.perf_counter() - total_start

    timing = {
        "num_examples": num_examples,
        "run_start": total_start_iso,
        "run_end": utc_timestamp(),
        "method1_total_sec": method1_total_sec,
        "method1_per_example_sec": method1_per_example_sec,
        "classifier_total_sec": classifier_total_sec,
        "classifier_per_example_sec": classifier_per_example_sec,
        "probes_total_sec": probes_total_sec,
        "probes_per_example_sec": probes_per_example_sec,
        "total_eval_sec": total_eval_sec,
        "phases": phase_times,
    }
    write_timing(timing_path(args.output_dir), timing)

    cli_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    manifest = {
        "timestamp": utc_timestamp(),
        "split": args.split,
        "model_ids": {
            "llama": LLAMA_MODEL_ID,
            "classifier": CLASSIFIER_MODEL_ID,
        },
        "tokenizer_ids": {
            "llama": LLAMA_MODEL_ID,
            "classifier": CLASSIFIER_MODEL_ID,
        },
        "checkpoint_paths": {
            "classifier": str(args.classifier_checkpoint),
            "probes_dir": str(args.probes_dir),
            "activations_dir": str(args.activations_dir),
        },
        "generation_config": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": 0.0,
            "do_sample": False,
        },
        "max_tokens": MAX_TOKENS,
        "truncation_policy": "methods/truncation.py:truncate_evidence_sentences",
        "batch_sizes": {
            "llm": args.batch_size_llm,
            "classifier": args.batch_size_classifier,
        },
        "num_llama_layers": NUM_LLAMA_LAYERS,
        "probes_use_cached_activations": True,
        "skipped_methods": {
            "method1": args.skip_method1,
            "method2_classifier": args.skip_method2,
            "method3_probes": args.skip_method3,
        },
        "method1_save_logprobs": args.method1_save_logprobs,
        "row_count": num_examples,
        "data_path": str(args.data_path),
        "output_dir": str(args.output_dir),
        "cli_args": cli_args,
        "device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    write_manifest(manifest_path(args.output_dir), manifest)

    print(f"Wrote eval artifacts to {args.output_dir / args.split}")
    print(f"  examples: {num_examples}")
    print(f"  total wall time: {total_eval_sec:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation logging for methods 1–3")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=Path("outputs/classifier/checkpoint-best"),
    )
    parser.add_argument("--probes-dir", type=Path, default=Path("outputs/probes"))
    parser.add_argument("--activations-dir", type=Path, default=Path("outputs/activations"))
    parser.add_argument("--batch-size-llm", type=int, default=8)
    parser.add_argument("--batch-size-classifier", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-method1", action="store_true")
    parser.add_argument("--skip-method2", action="store_true")
    parser.add_argument("--skip-method3", action="store_true")
    parser.add_argument("--method1-save-logprobs", action="store_true")
    parser.add_argument("--method1-logprobs-top-k", type=int, default=5)
    args = parser.parse_args()

    run_eval(args)


if __name__ == "__main__":
    main()
