"""Llama generation for evaluation logging."""

import time

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from methods.constants import LLAMA_MODEL_ID, MAX_TOKENS
from methods.dataset import example_to_prompt


def load_llama(
    model_id: str = LLAMA_MODEL_ID,
    device_map: str | dict = "auto",
) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )
    model.eval()
    return tokenizer, model


def _finish_reason(
    generated_ids: torch.Tensor,
    input_len: int,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> str:
    new_token_ids = generated_ids[input_len:].tolist()
    if len(new_token_ids) >= max_new_tokens:
        return "length"
    if eos_token_id is not None and new_token_ids and new_token_ids[-1] == eos_token_id:
        return "stop"
    return "stop"


def _first_token_logprobs(
    step_logits: torch.Tensor,
    tokenizer: AutoTokenizer,
    top_k: int,
) -> list[dict]:
    log_probs = torch.log_softmax(step_logits, dim=-1)
    values, indices = torch.topk(log_probs, k=top_k)
    entries: list[dict] = []
    for logprob, token_id in zip(values.tolist(), indices.tolist()):
        entries.append(
            {
                "token_id": token_id,
                "token": tokenizer.decode([token_id]),
                "logprob": float(logprob),
            }
        )
    return entries


@torch.inference_mode()
def generate_method1(
    rows: list[dict],
    batch_size: int = 8,
    max_new_tokens: int = 32,
    max_tokens: int = MAX_TOKENS,
    save_logprobs: bool = False,
    logprobs_top_k: int = 5,
    tokenizer: AutoTokenizer | None = None,
    model: AutoModelForCausalLM | None = None,
    model_id: str = LLAMA_MODEL_ID,
) -> list[dict]:
    """Generate Llama completions for each row; return raw text and timing metadata."""
    if not rows:
        return []

    if tokenizer is None or model is None:
        tokenizer, model = load_llama(model_id=model_id)

    results: list[dict] = []

    for start in tqdm(range(0, len(rows), batch_size), desc="method1", unit="batch"):
        batch_rows = rows[start : start + batch_size]
        prompts = [example_to_prompt(row, tokenizer, max_tokens) for row in batch_rows]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_tokens,
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}

        generate_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if save_logprobs:
            generate_kwargs["return_dict_in_generate"] = True
            generate_kwargs["output_scores"] = True

        batch_start = time.perf_counter()
        outputs = model.generate(**encoded, **generate_kwargs)
        batch_elapsed = time.perf_counter() - batch_start
        per_example_time = batch_elapsed / len(batch_rows)

        if save_logprobs:
            sequences = outputs.sequences
            first_step_logits = outputs.scores[0] if outputs.scores else None
        else:
            sequences = outputs
            first_step_logits = None

        input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        for batch_idx, (row, output_ids, input_len) in enumerate(
            zip(batch_rows, sequences, input_lengths)
        ):
            completion_ids = output_ids[input_len:]
            raw_response = tokenizer.decode(completion_ids, skip_special_tokens=True)

            record = {
                "id": row["id"],
                "raw_response": raw_response,
                "raw_response_stripped": raw_response.strip(),
                "output_token_count": int(completion_ids.shape[0]),
                "generation_time_sec": per_example_time,
                "finish_reason": _finish_reason(
                    output_ids,
                    input_len,
                    max_new_tokens,
                    tokenizer.eos_token_id,
                ),
                "max_new_tokens": max_new_tokens,
            }

            if save_logprobs and first_step_logits is not None:
                record["first_token_logprobs"] = _first_token_logprobs(
                    first_step_logits[batch_idx],
                    tokenizer,
                    top_k=logprobs_top_k,
                )

            results.append(record)

    return results
