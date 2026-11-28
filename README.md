# Fake News Classification

Experiment with NLP models to classify potentially misleading news
text. A multinomial Naive Bayes classifier (pure Python, Laplace
smoothing) is trained on a small built-in labelled set of 30
headlines — plain civic news labelled real, sensational clickbait
labelled fake. Paste any headline or snippet to get a real/fake
verdict with confidence, probabilities and the words that pushed
the decision. Add your own labelled examples to retrain the model
instantly and watch its accuracy change. Standard library only.

> This is a small teaching model trained on 30 short examples. Its
> verdict is an experiment, not proof — always check the source.

## Web app

```bash
cd fake-news-classification
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser. The web app covers
everything the CLI does: classify text, train with labelled
examples, view evaluation and delete examples. Set the `PORT`
environment variable to run on a different port.

## Setup

```bash
cd fake-news-classification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Requirements

- Python 3.12+
- Flask (for the web app only; see `requirements.txt`)

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests in `tests/` cover the service layer in `fakenews.py`:
real/fake classification, probability sums, validation errors,
user examples joining the training set, retraining effects,
evaluation accuracy and corrupted data files.

## Architecture

- `fakenews.py` — the service layer: built-in labelled set, Naive
  Bayes training and classification, in-sample evaluation and
  user-example storage (typed functions, `NewsError` on bad input).
  The `cmd_*` functions at the bottom are thin command-line
  wrappers around it.
- `app.py` — the Flask web UI: thin routes that validate HTTP input
  and call the service. No model rules live in the routes.
- `templates/` + `static/` — the web pages and the shared design
  system (same layout, colors and components as the other projects).
- `examples.json` — the data file (created on first use).

## Command line

```bash
cd fake-news-classification
python3 fakenews.py --help
```

## Commands

### Classify text (no save)

```bash
python3 fakenews.py classify "City council approves budget for new public library"
python3 fakenews.py classify "Secret miracle drink cures all diseases overnight, doctors hate it"
```

### Train with a labelled example

```bash
python3 fakenews.py train "New hospital wing opens in Islamabad" --label real
python3 fakenews.py train "Free money for everyone, click now" --label fake
```

### Evaluate and manage examples

```bash
python3 fakenews.py evaluate
python3 fakenews.py examples
python3 fakenews.py delete 1
```

## Data

User-labelled examples are saved in `examples.json` in this folder.
The 30 built-in training headlines live in `fakenews.py` itself.
