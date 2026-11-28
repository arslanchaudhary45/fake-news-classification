"""Unit tests for the Fake News Classification service (fakenews.py).

Run from the project folder with:

    pip install -r requirements-dev.txt
    pytest
"""

from __future__ import annotations

import pytest

import fakenews


@pytest.fixture(autouse=True)
def isolated_data_file(tmp_path, monkeypatch):
    """Point the service at a fresh temporary data file per test."""
    monkeypatch.setattr(fakenews, "DATA_FILE",
                        str(tmp_path / "examples.json"))


def test_classify_real_headline():
    """A plain civic headline is classified real."""
    result = fakenews.classify(
        "City council approves budget for new public library")
    assert result["label"] == "real"
    assert result["confidence"] > 0.5


def test_classify_fake_headline():
    """A sensational miracle-cure headline is classified fake."""
    result = fakenews.classify(
        "Secret miracle drink cures all diseases overnight, doctors hate it")
    assert result["label"] == "fake"
    assert result["confidence"] > 0.5


def test_classify_probabilities_sum():
    """The two probabilities are complementary."""
    result = fakenews.classify("New train service connects two major cities")
    total = (result["probabilities"]["real"]
             + result["probabilities"]["fake"])
    assert abs(total - 1.0) < 0.02


def test_classify_rejects_short_text():
    """Very short text is refused."""
    with pytest.raises(fakenews.NewsError, match="at least 10 characters"):
        fakenews.classify("Hi")


def test_classify_rejects_no_meaningful_words():
    """Text made only of stopwords is refused."""
    with pytest.raises(fakenews.NewsError, match="no meaningful words"):
        fakenews.classify("the and of the and of the and")


def test_training_data_includes_user_examples():
    """User examples join the training set."""
    fakenews.add_example("Local team wins regional cricket final", "real")
    data = fakenews.training_data(fakenews.load_examples())
    assert len(data) == len(fakenews.TRAINING_SET) + 1


def test_add_example_rejects_bad_label():
    """A label outside real/fake is refused."""
    with pytest.raises(fakenews.NewsError, match="Invalid label"):
        fakenews.add_example("Some headline here", "maybe")


def test_user_example_changes_classification():
    """A user-labelled example can flip a borderline verdict."""
    text = "Miracle study drink boosts memory overnight"
    before = fakenews.classify(text)
    fakenews.add_example(text, "real")
    fakenews.add_example("Miracle study drink boosts memory overnight, "
                         "students love it", "real")
    after = fakenews.classify(text, fakenews.load_examples())
    assert after["probabilities"]["real"] > before["probabilities"]["real"]


def test_evaluate_accuracy():
    """In-sample accuracy on the built-in set is high."""
    result = fakenews.evaluate()
    assert result["total"] == len(fakenews.TRAINING_SET)
    assert result["accuracy"] >= 0.8


def test_delete_example():
    """Deleting removes the user example."""
    fakenews.add_example("Some headline to delete here", "real")
    deleted = fakenews.delete_example(1)
    assert deleted["label"] == "real"
    assert fakenews.list_examples() == []


def test_delete_missing_example():
    """Deleting a missing id raises a clear error."""
    with pytest.raises(fakenews.NewsError, match="No example with id 9"):
        fakenews.delete_example(9)


def test_model_stats():
    """Stats count built-in examples and vocabulary."""
    stats = fakenews.model_stats()
    assert stats["builtin"] == len(fakenews.TRAINING_SET)
    assert stats["user_examples"] == 0
    assert stats["vocab"] > 50


def test_corrupt_data_file_falls_back_empty():
    """A corrupted examples.json loads as an empty list."""
    with open(fakenews.DATA_FILE, "w", encoding="utf-8") as f:
        f.write("broken")
    assert fakenews.load_examples() == []
