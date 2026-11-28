#!/usr/bin/env python3
"""Fake News Classification — web UI (Flask).

Thin routes only: each handler parses and validates its HTTP input,
calls one service function from :mod:`fakenews`, then renders a page
or redirects. All rules (Naive Bayes, evaluation, storage) live in
``fakenews.py``; nothing about news is decided here.

Run it with:

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.
The command-line app still works: python3 fakenews.py --help
"""

from __future__ import annotations

import os
import sys

from flask import Flask, flash, redirect, render_template, request, url_for

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fakenews

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-key")

APP_NAME = "Fake News Classification"
APP_TAGLINE = "Experiment with NLP models to classify misleading news text"


@app.context_processor
def inject_globals() -> dict:
    """Make the app name and tagline available to every template."""
    return {"app_name": APP_NAME, "app_tagline": APP_TAGLINE}


@app.route("/")
def index() -> str:
    """Dashboard: stats, classify form, evaluation, user examples."""
    stats = fakenews.model_stats()
    evaluation = fakenews.evaluate(fakenews.load_examples())
    examples = fakenews.list_examples()
    return render_template("index.html", stats=stats,
                           evaluation=evaluation, examples=examples,
                           result=None, text="", labels=fakenews.LABELS)


@app.route("/classify", methods=["POST"])
def classify() -> str:
    """Classify pasted text and show the result with evidence."""
    try:
        text = request.form.get("text", "")
        result = fakenews.classify(text, fakenews.load_examples())
    except fakenews.NewsError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    stats = fakenews.model_stats()
    evaluation = fakenews.evaluate(fakenews.load_examples())
    examples = fakenews.list_examples()
    return render_template("index.html", stats=stats,
                           evaluation=evaluation, examples=examples,
                           result={"text": text, **result}, text=text,
                           labels=fakenews.LABELS)


@app.route("/train", methods=["POST"])
def train() -> str:
    """Add a user-labelled example, then go back."""
    try:
        example = fakenews.add_example(request.form.get("text", ""),
                                       request.form.get("label", ""))
    except fakenews.NewsError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Saved example [{example['id']}] labelled "
          f"{example['label']}.", "success")
    return redirect(url_for("index"))


@app.route("/delete/<int:example_id>", methods=["POST"])
def delete(example_id: int) -> str:
    """Delete a user example, then go back."""
    try:
        item = fakenews.delete_example(example_id)
    except fakenews.NewsError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Deleted example [{item['id']}] labelled {item['label']}.",
          "success")
    return redirect(url_for("index"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port)
