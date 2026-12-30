"""Chat-format multiple choice (PREREGISTRATION.md, amendment 8): the model reads the question
and lettered options through its chat template (thinking off) and answers with a letter, as an
instruct model is usually tested. Used by vm/tasks/*_chat.yaml."""

import hashlib
import random
import re

LETTERS = "ABCDE"
_ANSWER = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*\**\(?\s*([A-E])\s*\)?\**(?![A-Za-z])", re.IGNORECASE)
_LEAD = re.compile(r"^\W*\(?([A-E])\)?(?![A-Za-z])")
_LONE = re.compile(r"(?<![A-Za-z])\(?([A-E])\)?(?![A-Za-z])")
INSTRUCTION = "Reply with only the letter of the correct option."


def _prompt(question: str, options: list[str]) -> str:
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"{question.strip()}\n\n{lines}\n\n{INSTRUCTION}"


def extract(text: str) -> str | None:
    """The answer letter: a leading letter ("B", "(B)", "B."), else "Answer: B", else the first
    standalone capital A-E."""
    text = text.split("</think>")[-1].strip()
    for pat in (_LEAD, _ANSWER, _LONE):
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


def _results(letter_gold: str, results: list[str]) -> dict:
    got = extract(results[0])
    return {"exact_match": float(got == letter_gold), "answered": float(got is not None)}


# ARC: options in the dataset's order (its answer positions already vary).
def arc_doc_to_text(doc: dict) -> str:
    return _prompt(doc["question"], doc["choices"]["text"])


def arc_doc_to_target(doc: dict) -> str:
    return LETTERS[doc["choices"]["label"].index(doc["answerKey"])]


def arc_process_results(doc: dict, results: list[str]) -> dict:
    return _results(arc_doc_to_target(doc), results)


# SciQ: the dataset lists the correct answer last, so the options are shuffled in an order fixed by
# the question text (the same for every run and arm).
def sciq_process_docs(dataset):
    def build(doc):
        options = [doc["distractor1"], doc["distractor2"], doc["distractor3"], doc["correct_answer"]]
        order = list(range(4))
        random.Random(int(hashlib.sha256(doc["question"].encode("utf-8")).hexdigest()[:8], 16)).shuffle(order)
        return {"options": [options[i] for i in order], "gold": LETTERS[order.index(3)]}
    return dataset.map(build)


def sciq_doc_to_text(doc: dict) -> str:
    return _prompt(doc["question"], doc["options"])


def sciq_doc_to_target(doc: dict) -> str:
    return doc["gold"]


def sciq_process_results(doc: dict, results: list[str]) -> dict:
    return _results(doc["gold"], results)
