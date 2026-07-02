# %%
PROMPT_TEMPLATE = """
Context:
{evidence}

Answer the question below using only the information in the list of sentences above.
Output exactly one of the following, with nothing else:
- N/A — if there is not enough information in the evidence.
- The shortest possible answer (a name, date, yes/no, number, etc.) — if all information needed to answer is present.

Do not write a full sentence or add any explanation.

Question: {question}
Answer:
"""

# %%
def format_evidence(sentences: list[str]) -> str:
    return "\n".join(f"{i}. {s.strip()}" for i, s in enumerate(sentences, start=1))


def build_prompt(question: str, sentences: list[str]) -> str:
    return PROMPT_TEMPLATE.format(
        question=question.strip(),
        evidence=format_evidence(sentences),
    )

# %%
import json
from pathlib import Path

example = json.loads((Path("data/processed/train.jsonl").read_text().splitlines()[0]))
print(build_prompt(example["question"], example["evidence"]))

# %%
