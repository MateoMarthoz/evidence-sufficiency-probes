from collections import Counter

from data.types import (
    flatten_context,
    get_distractor_sentences,
    get_gold_keys,
    get_gold_sentences,
)


def gold_missing(example: dict) -> bool:
    ctx_titles = example["context"]["title"]
    ctx_sents = example["context"]["sentences"]
    for title, sent_id in zip(
        example["supporting_facts"]["title"],
        example["supporting_facts"]["sent_id"],
    ):
        if title not in ctx_titles:
            return True
        title_idx = ctx_titles.index(title)
        if sent_id >= len(ctx_sents[title_idx]):
            return True
    return False


def no_distractors(gold_sentences: list, sentences: list) -> bool:
    return len(sentences) == len(gold_sentences)


def gold_text_in_distractor(gold_sentences: list, distractor_sentences: list) -> bool:
    gold_texts = {s.text for s in gold_sentences}
    distractor_texts = {s.text for s in distractor_sentences}
    return bool(gold_texts & distractor_texts)


def duplicate_gold_text(gold_sentences: list) -> bool:
    texts = [s.text for s in gold_sentences]
    return len(texts) != len(set(texts))


def should_drop(example: dict) -> tuple[bool, str | None]:
    if gold_missing(example):
        return True, "gold_missing"

    sentences = flatten_context(example)
    gold_keys = get_gold_keys(example)
    gold_sentences = get_gold_sentences(sentences, gold_keys)
    distractor_sentences = get_distractor_sentences(sentences, gold_keys)

    if no_distractors(gold_sentences, sentences):
        return True, "no_distractors"
    if gold_text_in_distractor(gold_sentences, distractor_sentences):
        return True, "gold_text_in_distractor"
    if duplicate_gold_text(gold_sentences):
        return True, "duplicate_gold_text"

    return False, None


def filter_dataset(examples) -> tuple[list, Counter]:
    kept = []
    dropped = Counter()
    for example in examples:
        drop, reason = should_drop(example)
        if drop:
            dropped[reason] += 1
        else:
            kept.append(example)
    return kept, dropped


if __name__ == "__main__":
    from datasets import load_dataset

    dataset = load_dataset("hotpot_qa", "distractor")

    for split_name in ("train", "validation"):
        examples = dataset[split_name]
        kept, dropped = filter_dataset(examples)
        total_dropped = sum(dropped.values())
        print(f"\n{split_name}:")
        print(f"  input:  {len(examples)}")
        print(f"  kept:   {len(kept)}")
        print(f"  dropped: {total_dropped}")
        for reason, count in sorted(dropped.items()):
            print(f"    {reason}: {count}")
