# Find the Function: our entry

Ranks the 1000 anonymised Python functions in each query's pool. See `CHALLENGE_README.md` for the task, `METHOD.md` for what we tried, and `docs/data_card.md` for data quirks.

## Setup

Python 3.12 via [uv](https://docs.astral.sh/uv/) (dependencies pinned in `uv.lock` and `requirements.txt`):

```bash
uv sync                      # or: python3.12 -m venv .venv && pip install -r requirements.txt pytest
```

`requirements.txt` holds only what prediction needs; dev tools (pytest, mypy, notebook) are pinned in `uv.lock`.

## Predict

One command regenerates both submissions from `data/`, validates them, and prints dev MRR@100 / R@1 / R@10 overall and per pool:

```bash
uv run python -m codesearch.pipeline                 # dev + test -> submissions/submission_{dev,test}.csv
uv run python -m codesearch.pipeline --split dev --k1 1.5 --b 0.6
```

Score matrices are cached in `cache/<ranker>/<split>/pool_<p>.npz`; pass `--no-cache` to recompute.

Independent checks with the organisers' scripts:

```bash
uv run python evaluate.py data/dev_answers.csv submissions/submission_dev.csv data/dev_candidates.jsonl
uv run python validate_submission.py submissions/submission_test.csv data/test_queries.jsonl data/test_candidates.jsonl
```

## Prepare training data

```bash
uv run python -m codesearch.prepare_train            # -> cache/train_prepared.jsonl.gz (+ .report.json), seed 0
uv run python -m codesearch.prepare_train --show 5   # also print anonymised train vs dev side by side
```

## Test

```bash
uv run pytest
uv run mypy codesearch tests --ignore-missing-imports
```

## Layout

- `codesearch/data.py`: loads a split grouped by pool
- `codesearch/anonymise.py`: turns a training function into anonymised code like dev/test
- `codesearch/prepare_train.py`: anonymised, identifier-split, shuffled training set
- `codesearch/text.py`: identifier splitting shared by queries and code
- `codesearch/scores.py`: the score-matrix interface every ranker returns, plus its disk cache
- `codesearch/bm25.py`: BM25 ranker on sparse matrices
- `codesearch/submission.py`: top-100 ranking and a rule-checking submission writer
- `codesearch/pipeline.py`: the CLI entry point
