from dataclasses import dataclass


@dataclass(frozen=True)
class Sentence:
    title: str
    sent_idx: int
    text: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.title, self.sent_idx)


def flatten_context(example: dict) -> list[Sentence]:
    sentences = []
    for title, doc_sents in zip(example["context"]["title"], example["context"]["sentences"]):
        for sent_idx, text in enumerate(doc_sents):
            if text.strip():
                sentences.append(Sentence(title=title, sent_idx=sent_idx, text=text))
    return sentences


def get_gold_keys(example: dict) -> set[tuple[str, int]]:
    return set(zip(example["supporting_facts"]["title"], example["supporting_facts"]["sent_id"]))


def get_gold_sentences(sentences: list[Sentence], gold_keys: set[tuple[str, int]]) -> list[Sentence]:
    return [s for s in sentences if s.key in gold_keys]


def get_distractor_sentences(sentences: list[Sentence], gold_keys: set[tuple[str, int]]) -> list[Sentence]:
    return [s for s in sentences if s.key not in gold_keys]
