from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

from datasets import load_dataset


@dataclass
class Example:
    question: str
    answer: str
    metadata: Dict


def _first_present(row: dict, keys: Sequence[str]) -> str:
    for key in keys:
        if key in row and row[key] is not None:
            return str(row[key])
    raise KeyError(f"None of the expected keys {keys} were present in row keys {list(row.keys())}")


def _as_examples(
    rows: Iterable[dict],
    question_keys: Sequence[str],
    answer_keys: Sequence[str],
    dataset_name: str,
) -> List[Example]:
    out = []
    for idx, row in enumerate(rows):
        out.append(
            Example(
                question=_first_present(row, question_keys),
                answer=_first_present(row, answer_keys),
                metadata={"dataset": dataset_name, "row_index": idx},
            )
        )
    return out


def take_subset(examples: List[Example], subset_size: int | None, seed: int) -> List[Example]:
    if subset_size is None or subset_size <= 0 or subset_size >= len(examples):
        return examples
    rng = random.Random(seed)
    indices = list(range(len(examples)))
    rng.shuffle(indices)
    return [examples[i] for i in indices[:subset_size]]


def load_math_train() -> List[Example]:
    ds = load_dataset("hendrycks/competition_math", split="train")
    return _as_examples(ds, ["problem"], ["solution"], "math_train")


def load_eval_dataset(name: str) -> List[Example]:
    # Checkpoint-selection dataset.
    if name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return _as_examples(ds, ["problem"], ["answer", "solution"], "math500")

    # Medium OOD monitoring datasets.
    if name == "amc":
        ds = load_dataset("math-ai/amc", split="test")
        return _as_examples(ds, ["problem", "question"], ["answer", "final_answer"], "amc")
    if name == "gaokao-math":
        ds = load_dataset("FrankieYao/GaoKaoMath", split="train")
        return _as_examples(ds, ["problem", "question"], ["answer", "final_answer"], "gaokao-math")
    if name == "svamp":
        ds = load_dataset("ChilleD/SVAMP", split="test")
        return _as_examples(ds, ["Body", "Question", "question"], ["Answer", "answer"], "svamp")
    if name == "asdiv":
        ds = load_dataset("EleutherAI/asdiv", split="validation")
        return _as_examples(ds, ["question", "body"], ["answer"], "asdiv")

    # Hard OOD final datasets.
    if name == "aime2024":
        ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        return _as_examples(ds, ["problem", "question"], ["answer", "final_answer"], "aime2024")
    if name == "minerva":
        ds = load_dataset("AI-MO/Minerva_Math", split="test")
        return _as_examples(ds, ["problem", "question"], ["answer", "final_answer"], "minerva")
    if name == "olympiadbench":
        ds = load_dataset("Hothan/OlympiadBench", split="test")
        return _as_examples(ds, ["question", "problem"], ["final_answer", "answer"], "olympiadbench")

    raise ValueError(f"Unknown eval dataset: {name}")


def build_math_train_subset(train_size: int, seed: int) -> List[Example]:
    train = load_math_train()
    return take_subset(train, train_size, seed)
