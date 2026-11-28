#!/usr/bin/env python3
"""Fake News Classification — experiment with NLP models to classify
potentially misleading news text.

Architecture
------------
This module is the **service layer**: pure functions that own the
data and the rules (a multinomial Naive Bayes classifier over a
small built-in labelled set of real and fake-style headlines, with
Laplace smoothing). They raise :class:`NewsError` on bad input
instead of printing or exiting, so the command-line app and the
Flask web app (``app.py``) can both use them.

The ``cmd_*`` functions at the bottom are thin command-line wrappers.
``app.py`` does the same for HTTP requests.

User-labelled examples are stored in ``examples.json`` next to this
file and are added to the training set. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import date

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "examples.json")

LABELS = ("real", "fake")

STOPWORDS = frozenset("""
a an the and or but if then else when while of at by for with about into
through after over between out against during without before under around
among is am are was were be been being have has had do does did will would
shall should can could may might must i you he she it we they this that
these those there here what which who whom whose how why where when as in
on to from up down so than too very just also not no yes per via etc
""".split())

WORD_RE = re.compile(r"[a-z][a-z\-']*")

# Built-in labelled training set: (text, label).
TRAINING_SET: list[tuple[str, str]] = [
    ("City council approves budget for new public library", "real"),
    ("Local school wins national science competition", "real"),
    ("Health ministry reports decline in flu cases this winter", "real"),
    ("University opens new engineering research centre", "real"),
    ("Rain expected across northern regions this weekend", "real"),
    ("Government launches scholarship program for students", "real"),
    ("Scientists publish study on renewable energy storage", "real"),
    ("Police arrest suspect in downtown robbery investigation", "real"),
    ("Central bank keeps interest rates unchanged", "real"),
    ("Farmers receive subsidies for wheat crop this season", "real"),
    ("Hospital opens new emergency ward with 50 beds", "real"),
    ("Court dismisses case after evidence review", "real"),
    ("New train service connects two major cities", "real"),
    ("Education department announces exam schedule", "real"),
    ("Company reports quarterly profits rise by eight percent", "real"),
    ("SHOCKING: Scientists hide cure that doctors do not want you to know", "fake"),
    ("You will not believe what this celebrity did last night", "fake"),
    ("Secret miracle drink cures all diseases overnight, doctors hate it", "fake"),
    ("BREAKING: Government bans all phones starting tomorrow, share before deleted", "fake"),
    ("Aliens spotted in village, officials confirm cover-up", "fake"),
    ("This one simple trick will make you rich in one week", "fake"),
    ("Vaccines contain secret chips, leaked documents prove it", "fake"),
    ("Celebrity dies in shocking accident, click to see video", "fake"),
    ("Free money for everyone, government giving away cash today only", "fake"),
    ("Ancient secret discovered, scientists baffled by miracle stone", "fake"),
    ("World ending next month, NASA hiding the truth", "fake"),
    ("Miracle weight loss pill burns fat while you sleep", "fake"),
    ("Politician caught in scandal, media refuses to report it", "fake"),
    ("5G towers spread disease, experts warn but are silenced", "fake"),
    ("Lottery winner secret revealed, win every time guaranteed", "fake"),
]


class NewsError(ValueError):
    """Raised when a news operation is invalid (bad input, missing id)."""


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def load_examples() -> list[dict]:
    """Load user-labelled examples; empty list when missing/corrupted."""
    if not os.path.exists(DATA_FILE):
        return []
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        print(f"Warning: {DATA_FILE} is corrupted; starting with an "
              "empty list.", file=sys.stderr)
        return []
    return data if isinstance(data, list) else []


def save_examples(items: list[dict]) -> None:
    """Persist ``items`` to :data:`DATA_FILE` as indented JSON."""
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def next_id(items: list[dict]) -> int:
    """Return the next free example id."""
    return max((e["id"] for e in items), default=0) + 1


# ---------------------------------------------------------------------------
# Pure model (no I/O)
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stopwords removed."""
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS]


def require_text(text: str) -> str:
    """Strip ``text``; raise :class:`NewsError` when blank or tiny."""
    text = (text or "").strip()
    if len(text) < 10:
        raise NewsError("Text is required (at least 10 characters).")
    return text


def training_data(examples: list[dict] | None = None) -> list[tuple[str, str]]:
    """Return the full training set: built-in plus user examples."""
    data = list(TRAINING_SET)
    for ex in examples or []:
        data.append((ex["text"], ex["label"]))
    return data


def train_model(examples: list[dict] | None = None) -> dict:
    """Train a Naive Bayes model; return its parameters.

    Returns ``{"priors", "word_counts", "totals", "vocab_size",
    "labels"}``. Laplace smoothing (alpha=1) is applied.
    """
    data = training_data(examples)
    priors: dict[str, float] = {}
    word_counts: dict[str, dict[str, int]] = {label: {} for label in LABELS}
    totals: dict[str, int] = {label: 0 for label in LABELS}
    vocab: set[str] = set()
    for text, label in data:
        priors[label] = priors.get(label, 0) + 1
        for word in tokenize(text):
            vocab.add(word)
            word_counts[label][word] = word_counts[label].get(word, 0) + 1
            totals[label] += 1
    total_docs = len(data)
    priors = {label: count / total_docs for label, count in priors.items()}
    return {"priors": priors, "word_counts": word_counts,
            "totals": totals, "vocab_size": len(vocab), "labels": LABELS}


def classify(text: str, examples: list[dict] | None = None) -> dict:
    """Classify ``text`` and return a result dict.

    Result keys: ``label`` (``real`` / ``fake``), ``confidence``
    (0–1, softmax of the log scores), ``probabilities``
    (``{label: probability}``) and ``top_words`` (the words that
    most pushed the decision, with their log-likelihood ratios).
    Raises :class:`NewsError` on blank/tiny text.
    """
    text = require_text(text)
    model = train_model(examples)
    tokens = tokenize(text)
    if not tokens:
        raise NewsError("The text has no meaningful words to classify — "
                        "try a longer headline or article snippet.")
    vocab_size = model["vocab_size"]
    log_scores: dict[str, float] = {}
    contributions: dict[str, float] = {}
    for label in LABELS:
        score = math.log(model["priors"][label])
        counts = model["word_counts"][label]
        total = model["totals"][label]
        for word in tokens:
            prob = (counts.get(word, 0) + 1) / (total + vocab_size)
            score += math.log(prob)
            if label == "fake":
                real_prob = (model["word_counts"]["real"].get(word, 0) + 1) / (
                    model["totals"]["real"] + vocab_size)
                contributions[word] = contributions.get(word, 0.0) + (
                    math.log(prob) - math.log(real_prob))
        log_scores[label] = score
    best = max(log_scores, key=lambda label: log_scores[label])
    # Softmax over the two log scores for a readable confidence.
    top = log_scores[best]
    other = log_scores["fake" if best == "real" else "real"]
    confidence = round(1 / (1 + math.exp(other - top)), 3)
    probs = {label: round(1 / (1 + math.exp(log_scores[other_label] - log_scores[label])), 3)
             for label, other_label in (("real", "fake"), ("fake", "real"))}
    top_words = sorted(contributions.items(),
                       key=lambda item: abs(item[1]), reverse=True)[:6]
    return {"label": best, "confidence": confidence,
            "probabilities": probs,
            "top_words": [{"word": w, "weight": round(v, 2)}
                          for w, v in top_words if abs(v) > 0.05]}


def evaluate(examples: list[dict] | None = None) -> dict:
    """Evaluate the model on its own training set (resubstitution).

    Returns ``{"correct", "total", "accuracy", "per_label",
    "mistakes"}``. This is an optimistic in-sample score — the point
    is to show how the model behaves, not to claim real-world
    accuracy.
    """
    data = training_data(examples)
    correct = 0
    per_label: dict[str, dict[str, int]] = {
        label: {"correct": 0, "total": 0} for label in LABELS}
    mistakes: list[dict] = []
    for text, expected in data:
        predicted = classify(text, examples)["label"]
        per_label[expected]["total"] += 1
        if predicted == expected:
            correct += 1
            per_label[expected]["correct"] += 1
        else:
            mistakes.append({"text": text, "expected": expected,
                             "predicted": predicted})
    return {"correct": correct, "total": len(data),
            "accuracy": round(correct / len(data), 3) if data else 0.0,
            "per_label": per_label, "mistakes": mistakes}


def label_badge(label: str) -> str:
    """Return the CSS badge class for a ``label``."""
    return {"real": "green", "fake": "red"}.get(label, "gray")


# ---------------------------------------------------------------------------
# Service operations (user examples)
# ---------------------------------------------------------------------------

def add_example(text: str, label: str) -> dict:
    """Add a user-labelled example; return it."""
    text = require_text(text)
    if label not in LABELS:
        raise NewsError(f"Invalid label {label!r}: expected real or fake.")
    items = load_examples()
    example = {"id": next_id(items), "text": text, "label": label,
               "created": date.today().isoformat()}
    items.append(example)
    save_examples(items)
    return example


def list_examples() -> list[dict]:
    """Return all user examples, newest first."""
    return sorted(load_examples(), key=lambda e: e["id"], reverse=True)


def delete_example(example_id: int) -> dict:
    """Delete a user example and return it; raises when missing."""
    items = load_examples()
    for item in items:
        if item["id"] == example_id:
            items.remove(item)
            save_examples(items)
            return item
    raise NewsError(f"No example with id {example_id}.")


def model_stats() -> dict[str, int | float]:
    """Return ``{"builtin", "user_examples", "accuracy", "vocab"}``."""
    examples = load_examples()
    result = evaluate(examples)
    model = train_model(examples)
    return {"builtin": len(TRAINING_SET), "user_examples": len(examples),
            "accuracy": result["accuracy"],
            "vocab": model["vocab_size"]}


# ---------------------------------------------------------------------------
# Command-line wrappers
# ---------------------------------------------------------------------------

def cmd_classify(args: argparse.Namespace) -> int:
    """Classify text from the CLI (no save)."""
    try:
        result = classify(args.text, load_examples())
    except NewsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Classification: {result['label']} "
          f"(confidence {result['confidence']})")
    print(f"Probabilities: real {result['probabilities']['real']}, "
          f"fake {result['probabilities']['fake']}")
    for w in result["top_words"]:
        direction = "fake" if w["weight"] > 0 else "real"
        print(f"  {w['word']!r} leans {direction} ({w['weight']:+})")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Add a labelled example from the CLI."""
    try:
        example = add_example(args.text, args.label)
    except NewsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved example [{example['id']}] labelled {example['label']}.")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate the model from the CLI."""
    result = evaluate(load_examples())
    print(f"Training-set accuracy: {result['correct']}/{result['total']} "
          f"({result['accuracy']:.0%})")
    for label, counts in result["per_label"].items():
        print(f"  {label}: {counts['correct']}/{counts['total']}")
    for m in result["mistakes"]:
        print(f"  Mistake: {m['text'][:60]!r} — expected {m['expected']}, "
              f"got {m['predicted']}")
    return 0


def cmd_examples(args: argparse.Namespace) -> int:
    """List user examples from the CLI."""
    items = list_examples()
    if not items:
        print("No user examples yet.")
        return 0
    for ex in items:
        print(f"[{ex['id']}] {ex['label']}: {ex['text']}")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    """Delete a user example from the CLI."""
    try:
        item = delete_example(args.id)
    except NewsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Deleted example [{item['id']}] labelled {item['label']}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="fakenews.py",
        description="Fake News Classification — Naive Bayes over a "
                    "built-in labelled set of real and fake-style news.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cls = sub.add_parser("classify", help="Classify text (no save).")
    p_cls.add_argument("text", help="Headline or article snippet.")
    p_cls.set_defaults(func=cmd_classify)

    p_train = sub.add_parser("train", help="Add a labelled example.")
    p_train.add_argument("text", help="Headline or article snippet.")
    p_train.add_argument("--label", choices=LABELS, required=True,
                         help="real or fake.")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate on the training set.")
    p_eval.set_defaults(func=cmd_evaluate)

    p_ex = sub.add_parser("examples", help="List user examples.")
    p_ex.set_defaults(func=cmd_examples)

    p_del = sub.add_parser("delete", help="Delete a user example.")
    p_del.add_argument("id", type=int, help="Example id.")
    p_del.set_defaults(func=cmd_delete)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the command-line app."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
