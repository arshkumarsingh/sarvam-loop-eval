"""Helpers for the thinking-mode ARC tasks (vm/tasks/arc_challenge_thinking*.yaml)."""

import re

LETTERS = "ABCDE"
_ANSWER = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*\**\(?\s*([A-E])\s*\)?\**(?![A-Za-z])", re.IGNORECASE)
_LONE = re.compile(r"(?<![A-Za-z])\(?([A-E])\)?(?![A-Za-z])")


def doc_to_text(doc: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(doc["choices"]["text"]))
    return (f"{doc['question'].strip()}\n\n{options}\n\n"
            "Choose the correct option. End your reply with 'Answer: X', where X is the letter.")


def doc_to_target(doc: dict) -> str:
    return LETTERS[doc["choices"]["label"].index(doc["answerKey"])]


def extract(text: str) -> tuple[str | None, bool]:
    """(answer letter or None, finished thinking). Reads only what follows the last </think>;
    a reply that never closes its thinking ran out of tokens and scores as wrong."""
    if "</think>" not in text:
        return None, False
    final = text.rsplit("</think>", 1)[1]
    hits = _ANSWER.findall(final)
    if hits:
        return hits[-1].upper(), True
    lone = _LONE.findall(final.strip()[-40:])  # e.g. a bare "B" or "(B)" at the end
    return (lone[-1].upper() if lone else None), True


def process_results(doc: dict, results: list[str]) -> dict:
    letter, finished = extract(results[0])
    return {"exact_match": float(letter == doc_to_target(doc)), "finished": float(finished),
            "answered": float(letter is not None)}


# ---------------------------------------------------------------- GPQA-Diamond (thinking)
# Kept in this module because lm-eval imports each `!function` file on its own.
import hashlib  # noqa: E402
import random  # noqa: E402


def _gpqa_clean(text: str) -> str:
    return " ".join(str(text).replace(" [title]", ". ").split())


def gpqa_process_docs(dataset):
    """Four options in an order fixed by the question text, so every run and arm sees the same
    order, with the letter of the correct one."""
    def build(doc):
        options = [doc["Correct Answer"], doc["Incorrect Answer 1"], doc["Incorrect Answer 2"],
                   doc["Incorrect Answer 3"]]
        order = list(range(4))
        seed = int(hashlib.sha256(doc["Question"].encode("utf-8")).hexdigest()[:8], 16)
        random.Random(seed).shuffle(order)
        return {"question_text": _gpqa_clean(doc["Question"]),
                "options": [_gpqa_clean(options[i]) for i in order],
                "gold": LETTERS[order.index(0)]}
    return dataset.map(build)


def gpqa_doc_to_text(doc: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(doc["options"]))
    return (f"{doc['question_text']}\n\n{options}\n\n"
            "Choose the correct option. End your reply with 'Answer: X', where X is the letter.")


def gpqa_doc_to_target(doc: dict) -> str:
    return doc["gold"]


def gpqa_process_results(doc: dict, results: list[str]) -> dict:
    letter, finished = extract(results[0])
    return {"exact_match": float(letter == doc["gold"]), "finished": float(finished),
            "answered": float(letter is not None)}
