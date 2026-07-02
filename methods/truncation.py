from methods.prompt import build_prompt


def _token_count(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def truncate_evidence_sentences(
    question: str,
    sentences: list[str],
    tokenizer,
    max_tokens: int,
) -> list[str]:
    kept = list(sentences)

    while True:
        prompt = build_prompt(question, kept)
        if _token_count(prompt, tokenizer) <= max_tokens:
            return kept
        if not kept:
            raise ValueError("Prompt exceeds max_tokens even with no evidence sentences")
        kept = kept[:-1]


if __name__ == "__main__":
    import json
    from pathlib import Path

    from transformers import AutoTokenizer

    from methods.constants import CLASSIFIER_MODEL_ID, MAX_TOKENS

    data_path = Path("data/processed/train.jsonl")
    longest = max(
        (json.loads(line) for line in data_path.open(encoding="utf-8")),
        key=lambda row: len(row["evidence"]),
    )

    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL_ID)
    question = longest["question"]
    sentences = longest["evidence"]

    full_prompt = build_prompt(question, sentences)
    full_tokens = _token_count(full_prompt, tokenizer)
    print(f"Longest example: {len(sentences)} evidence sentences, {full_tokens} tokens")

    truncated = truncate_evidence_sentences(question, sentences, tokenizer, max_tokens=512)
    truncated_prompt = build_prompt(question, truncated)
    truncated_tokens = _token_count(truncated_prompt, tokenizer)

    assert truncated_tokens <= 512
    assert len(truncated) < len(sentences)
    print(f"Truncated to {len(truncated)} sentences, {truncated_tokens} tokens")

    fits_at_max = truncate_evidence_sentences(
        question, sentences, tokenizer, max_tokens=MAX_TOKENS
    )
    fits_prompt = build_prompt(question, fits_at_max)
    fits_tokens = _token_count(fits_prompt, tokenizer)
    assert fits_tokens <= MAX_TOKENS
    print(f"At MAX_TOKENS={MAX_TOKENS}: kept {len(fits_at_max)}/{len(sentences)} sentences, {fits_tokens} tokens")
    print("OK")
