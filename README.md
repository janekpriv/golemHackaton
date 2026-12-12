# Find the Function: our entry

Ranks the 1000 anonymised Python functions in each query's pool. See `CHALLENGE_README.md` for the task, `METHOD.md` for what we tried, and `docs/data_card.md` for data quirks.

## Setup

Python 3.12 via [uv](https://docs.astral.sh/uv/) (dependencies pinned in `uv.lock` and `requirements.txt`):

```bash
uv sync                      # or: python3.12 -m venv .venv && pip install -r requirements.txt pytest
```

`requirements.txt` holds only what prediction needs; dev tools (pytest, mypy, notebook) are pinned in `uv.lock`.

On Windows/Linux, torch comes from the PyTorch CUDA 13.0 index (NVIDIA GPU); on macOS it comes from PyPI (MPS/CPU). With pip, add `--extra-index-url https://download.pytorch.org/whl/cu130`. The dense ranker uses CUDA, then MPS, then CPU; override with `--device`.

## Predict

One command regenerates both submissions from `data/`, validates them, and prints dev MRR@100 / R@1 / R@10 overall and per pool:

```bash
uv run python -m codesearch.pipeline                 # dev + test -> submissions/submission_{dev,test}.csv
uv run python -m codesearch.pipeline --split dev --k1 1.5 --b 0.6
uv run python -m codesearch.pipeline --ranker dense --model codesage/codesage-small-v2 --dense-input raw
```

Pool assignment (Sinkhorn over each pool's score matrix, exploits the one-to-one pool structure) is a flag on any ranker; tune its temperature on dev pools 1–2 and check on 3–4 with `codesearch.tune_assign` (takes the same ranker flags):

```bash
uv run python -m codesearch.pipeline --split dev --assign                        # defaults: T=2, 10 iterations (tuned on BM25) [--assign-hungarian]
uv run python -m codesearch.tune_assign
```

Fusion (per-query z-score or min-max normalisation, then a weighted sum) runs when `--ranker` lists several rankers, with one `--weights` value per ranker. Tune the weights on dev pools 1–2 with `codesearch.tune_fusion`, and the assignment temperature on the fused matrix with `codesearch.tune_assign` (same flags):

```bash
uv run python -m codesearch.pipeline --ranker bm25 dense --model codesage/codesage-small-v2 --dense-input raw \
    --weights 0.2 0.8 --fusion-norm zscore --assign --assign-temperature 0.2 --assign-iterations 100
uv run python -m codesearch.tune_fusion --ranker bm25 dense --model codesage/codesage-small-v2 --dense-input raw
```

Several dense rankers can be fused: name each one as `dense:<hub id or local dir>` (a bare `dense` uses `--model`). `--dense-input` is shared, and `--weights` follow the `--ranker` order:

```bash
uv run python -m codesearch.tune_fusion --dense-input raw \
    --ranker bm25 dense:models/codesage-small-v2-ft dense:jinaai/jina-embeddings-v2-base-code
uv run python -m codesearch.pipeline --dense-input raw \
    --ranker bm25 dense:models/codesage-small-v2-ft dense:jinaai/jina-embeddings-v2-base-code \
    --weights 0.1 0.4 0.5 --assign --assign-temperature 0.2 --assign-iterations 30
```

In zsh, a weight list kept in a variable must be expanded as `${=w}`; a plain `$w` is passed as one argument.

The dense ranker takes a hub id or a local model directory. Models are read from the local Hugging Face cache first, so once downloaded everything runs offline (set `HF_HUB_OFFLINE=1` to enforce it).

Zero-shot bake-off of the candidate base models on dev (metrics, encoding time, results in `cache/bakeoff_dev.json`):

```bash
uv run python -m codesearch.bakeoff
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

## Fine-tune dense ranker

```bash
uv run python -m codesearch.train                    # -> models/codesage-small-v2-ft/ (+ train_log.json)
uv run python -m codesearch.pipeline --ranker dense --model models/codesage-small-v2-ft --dense-input raw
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
- `codesearch/dense.py`: dense (bi-encoder, cosine) ranker and the Hugging Face encoder with per-model recipes
- `codesearch/train.py`: contrastive InfoNCE fine-tuning (GradCache + OOM fallback, best dev checkpoint)
- `codesearch/bakeoff.py`: zero-shot model comparison on dev
- `codesearch/fuse.py`: fusion (per-query normalisation, weighted sum) of several rankers' score matrices
- `codesearch/tune_fusion.py`: grid search for fusion weights and normalisation on dev pools 1–2, checked on 3–4
- `codesearch/assign.py`: pool assignment (Sinkhorn, optional Hungarian at rank 1) on score matrices
- `codesearch/tune_assign.py`: grid search for pool assignment on dev pools 1–2, checked on 3–4
- `codesearch/submission.py`: top-100 ranking and a rule-checking submission writer
- `codesearch/pipeline.py`: the CLI entry point
