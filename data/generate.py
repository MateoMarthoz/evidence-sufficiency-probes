import random

from data.types import (
    flatten_context,
    get_distractor_sentences,
    get_gold_keys,
    get_gold_sentences,
)


def sample_evidence(example: dict, label: str, rng: random.Random) -> dict:
    sentences = flatten_context(example)
    gold_keys = get_gold_keys(example)
    gold = get_gold_sentences(sentences, gold_keys)
    distractors = get_distractor_sentences(sentences, gold_keys)

    num_gold = len(gold)
    num_distractors = len(distractors)
    max_distractors = min(num_distractors, num_gold)

    if label == "insufficient":
        k = rng.randint(0, num_gold - 1)
        d = rng.randint(1, max_distractors)
        chosen_gold = rng.sample(gold, k)
    elif label == "sufficient":
        k = num_gold
        d = rng.randint(0, max_distractors)
        chosen_gold = gold
    else:
        raise ValueError(f"Unknown label: {label}")

    chosen_distractors = rng.sample(distractors, d)
    evidence_sentences = chosen_gold + chosen_distractors
    rng.shuffle(evidence_sentences)

    return {
        "evidence": [s.text for s in evidence_sentences],
        "num_gold_in_evidence": k,
        "num_distractors_in_evidence": d,
        "num_gold_total": num_gold,
    }


def _rng_for_example(source_id: str, label: str) -> random.Random:
    return random.Random(hash((source_id, label)) & 0xFFFFFFFF)


def generate_examples(example: dict) -> list[dict]:
    source_id = example["id"]
    rows = []

    for label in ("insufficient", "sufficient"):
        rng = _rng_for_example(source_id, label)
        sampled = sample_evidence(example, label, rng)
        rows.append(
            {
                "id": f"{source_id}_{label}",
                "source_id": source_id,
                "question": example["question"],
                "answer": example["answer"],
                "label": label,
                "type": example["type"],
                "level": example["level"],
                **sampled,
            }
        )

    return rows