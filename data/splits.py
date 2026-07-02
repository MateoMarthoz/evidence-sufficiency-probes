import random


def split_train_val(examples: list, val_fraction: float = 0.1, seed: int = 42) -> tuple[list, list]:
    sorted_examples = sorted(examples, key=lambda ex: ex["id"])
    rng = random.Random(seed)
    shuffled = sorted_examples.copy()
    rng.shuffle(shuffled)

    val_size = int(len(shuffled) * val_fraction)
    val = shuffled[:val_size]
    train = shuffled[val_size:]
    return train, val


def assign_splits(filtered_train: list, filtered_hf_val: list) -> dict[str, list]:
    train, val = split_train_val(filtered_train)
    return {
        "train": train,
        "val": val,
        "test": filtered_hf_val,
    }
