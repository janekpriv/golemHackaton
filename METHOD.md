# METHOD

Log of every experiment. All scores are on dev (5 pools × 1000 queries) using the provided `evaluate.py` `score()`.

## Experiments

| # | Change | Dev MRR@100 | R@1 | R@10 | Kept |
|---|---|---|---|---|---|
| 0 | Notebook shared-words baseline (reference only) | 0.2187 | 0.1536 | 0.3470 | — |
| 1 | BM25 (k1=1.2, b=0.75) over identifier-split tokens, `Func`/`arg_N` dropped, index per pool | 0.4478 | 0.3734 | 0.5926 | superseded by 1b |
| 1b | Also drop `Func`/`arg_N` behind an underscore (`self._Func(`: 170 hits in dev+test) | 0.4480 | 0.3736 | 0.5936 | ✅ first test submission |

### 1. BM25 tracer bullet (issue #2)

- **Tokenisation** (`codesearch/text.py`): drop `Func` and `arg_N` placeholders, then split camelCase, snake_case and digit runs into lowercase words. Queries and code go through the same function. No stop-words and no stemming yet.
- **BM25** (`codesearch/bm25.py`): our own implementation on scipy sparse matrices, with the vocabulary and IDF built from the 1000 candidates of each pool. Query term counts are used as weights.
- **Per pool (MRR / R@1 / R@10):** 0: 0.4695 / 0.394 / 0.609 · 1: 0.4453 / 0.369 / 0.588 · 2: 0.4441 / 0.373 / 0.589 · 3: 0.4317 / 0.353 / 0.589 · 4: 0.4486 / 0.378 / 0.588. The spread is small, so no pool is an outlier.
- **Sanity check on the jump from the baseline (0.22 → 0.45):** nothing in the ranking path reads `dev_answers.csv`, which is used only for scoring after the file is written. The gain is consistent with IDF weighting and length normalisation, which the shared-words count lacks. We are treating it as real.
- k1 and b are untuned (textbook defaults). Tuning them on pools 1–2 and checking on 3–4 is a cheap follow-up.

## AI-agent use

- **#2, implemented by Claude Code (`/implement`, TDD).** The agent tested only at the seams agreed in the spec (#1): the end-to-end pipeline on a synthetic split, `tokenize()` examples, and the score-matrix cache.
  - When the first synthetic smoke test scored MRR 0.925 instead of 1.0, the agent printed the per-query scores before changing anything. The cause was a fixture pair with no shared word ("Plot the histogram" vs `plt.hist`). It fixed the fixture, not the ranker.
  - The cache code was written before its test. To make sure the test could still fail, the agent disabled the cache and watched the test go red before trusting it.
  - The agent compared BM25 against the notebook baseline on the same scorer before accepting the dev score, as a leak check.
- **Code review (two sub-agents, standards + spec) on the #2 commit.** What we accepted:
  - `\bFunc\b` missed `self._Func(`. We checked the data before acting on this: there are 170 such occurrences. Fixed, which is entry 1b.
  - The score-matrix cache could serve stale scores after a tokeniser edit, which would quietly break "measure every change". The cache key now includes a hash of `bm25.py` and `text.py`.
  - We removed the dead `load_gold`, renamed "doc" to "candidate" in BM25 to match the glossary, and made `requirements.txt` prediction-only (no Jupyter).

  What we declined, and why:
  - Pinning torch, transformers and sentence-transformers now. They belong to the dense-ranker ticket.
  - Making `run()` take a `Ranker`. We will do that once a second ranker exists, rather than speculatively.
  - Moving all the CSV header knowledge into `data.py`. That is a small duplication, and the headers are fixed by the organisers.
