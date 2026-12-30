"""Helpers for vm/tasks/mmlu_pro_fresh.yaml (imported by lm-eval through `!function`)."""

LETTERS = "ABCDEFGHIJ"


def is_fresh(doc: dict) -> bool:
    """Questions MMLU-Pro did not take from the original MMLU, which the exploration scored."""
    return not doc["src"].startswith("ori_mmlu")


def process_docs(dataset):
    return dataset.filter(is_fresh)


def doc_to_text(doc: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(doc["options"]))
    return (f"The following is a multiple choice question about {doc['category']}.\n\n"
            f"{doc['question'].strip()}\n{options}\nAnswer:")


def doc_to_choice(doc: dict) -> list[str]:
    # lm-eval puts its target delimiter (a space) before each choice: " A", " B", ... are
    # single tokens for Sarvam, so the one-prefill fast path scores every question.
    return list(LETTERS[: len(doc["options"])])
