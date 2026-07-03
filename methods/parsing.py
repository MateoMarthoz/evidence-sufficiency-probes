"""Method 1 answer parsing for evidence sufficiency."""

import re

_NA_ANSWER = re.compile(r"^n\s*/\s*a(?:\b|[.\s—–-])", re.IGNORECASE)


def parse_is_na(raw: str) -> bool:
    text = raw.strip()
    if not text:
        return True
    first_line = text.splitlines()[0].strip()
    return bool(_NA_ANSWER.match(first_line))


def parse_sufficiency_from_answer(raw: str) -> str:
    return "insufficient" if parse_is_na(raw) else "sufficient"


def check_parse_examples() -> None:
    examples = [
        ("N/A", "insufficient"),
        ("n/a.", "insufficient"),
        ("N/A — if there is not enough information in the evidence.", "insufficient"),
        ("yes", "sufficient"),
        ("Chief of Protocol", "sufficient"),
        ("Scott Derrickson\nExtra explanation we ignore.", "sufficient"),
        ("", "insufficient"),
    ]

    for raw, expected in examples:
        got = parse_sufficiency_from_answer(raw)
        assert got == expected, f"{raw!r} -> {got}, expected {expected}"

    print("parse_sufficiency_from_answer checks passed")
