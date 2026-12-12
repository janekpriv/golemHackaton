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

### 2. Anonymised training set (issue #3)

No dev score: this prepares training data for the dense ranker (#7), it does not change the submission.

- **Command:** `uv run python -m codesearch.prepare_train [--show N]` writes `cache/train_prepared.jsonl.gz` (+ `.report.json`). The rows are shuffled with seed 0, so the first N rows are a fixed random subset. The gzip header has mtime 0, so reruns are byte-identical (checked by SHA-1). Each row holds `id`, `query`, `code` (anonymised), and `query_text` / `code_text` (identifier-split with `tokenize()`, which is what every ranker sees).
- **Rules read off dev/test, not assumed** (`codesearch/anonymise.py`):
  - **Renamed to `arg_N`,** in order of first appearance and at token level: parameters (including nested defs), assignment / augmented / annotated / for-loop targets, and every plain name in a parameter list. That includes globals used in defaults and annotations (`x=enums.A` → `arg_0=arg_1.A`), which explains why 8% of dev functions have "unbound" `arg_N` names.
  - **Never renamed:** names after a dot (0 occurrences of `.arg_` in dev+test), strings, `with … as`, `except … as`, comprehension variables, lambda parameters and imports.
  - **`Func` is a raw substring replace,** done after the args: `loaded` → `Funced`, `'load'` → `'Func'`, and `wait` → `aFunc` inside `await`. Dev shows the same artefacts (`Funcing`, `Funcs`, `Func_0` from a function named `arg`). A parameter with the function's own name stays `Func` but still uses up its number, as in dev (`def Func(arg_0, Func, arg_2=…)`).
  - Whitespace and indentation are kept byte for byte.
- **Python 2 fallback:** when `ast.parse` fails, the same rules are applied from `tokenize` tokens (logical lines, `def` headers, `for` targets, top-level `=`, and the `if x: y = 1` one-liner).
- **Results:** 250,653 pairs. 250,605 converted (2,062 through the Python 2 fallback) and **48 skipped (0.019%)**: 44 mix tabs and spaces, and 4 have unterminated strings or bad indentation. Of the outputs, 99.99% start `def Func(`, 99.16% still parse (the rest are Python 2 or broken by `aFunc` substrings, as in dev's 0.66%), and 99.998% of parsed headers have only `arg_N` / `Func` parameters.
- **Consistency with dev/test** (20k train rows vs all candidates):

  | | `Func` > 1× | `.Func(` | `Func` inside a word | `.arg_` |
  |---|---|---|---|---|
  | dev | 13.7% | 6.7% | 4.1% | 0 |
  | test | 13.2% | 6.5% | 3.5% | 0 |
  | train (prepared) | 14.4% | 7.1% | 3.3% | 0 |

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
- **#3, implemented by Claude Code (`/implement`, TDD), anonymisation seam only.** Ten input→output examples go through `anonymise()`: a plain function, recursion and `.name(`, nested defs, Python 2 `print x`, header globals, a parameter with the function's own name, and the substring rule.
  - **Rules inferred from data instead of from the ticket wording.** Before writing code, the agent tallied which kinds of binding appear as `arg_N` in dev (for example, `with … as f` stays `f` in 235 of 242 cases). Later it found that `Func` is a raw substring replace (`Funced`, `"Func(): Disconnecting"`), which the ticket's "everywhere" did not make clear. That raised train's `Func` > 1× rate from 10.2% to 14.4%, against 13.7% in dev.
  - **Two independent paths as a cross-check.** The agent ran the token fallback on all 248k parseable functions and diffed it against the AST path. That found two real bugs: the AST path treated `obj.index[id] = …` as binding `id`, and the fallback read `if x is True:` as an assignment target. Each got a failing test before the fix. The remaining disagreement (0.2%) is Python 3-only syntax (annotated assignments and `[a] = …`), which the fallback never sees because it only runs on code `ast` rejects.
  - **Review (two sub-agents, standards + spec).** What we accepted:
    - `load_train` crashed on a blank line. Fixed.
    - Renamed `_SIGNIFICANT_SKIP` to `_IGNORED_TOKENS`.

    What we checked and kept:
    - The spec reviewer flagged that the raw substring `Func` replace corrupts keywords when the own name is very short (`None` → `NFunc`). We checked dev before acting: it does the same (`retFuncrn`, from a function named `u`). Tokens that are a keyword with `Func` swapped in appear in 0.69% of dev+test candidates and 0.59% of prepared train, so the replace stays, because it is faithful to test.
    - Some real local names stay visible (`with`/`except`/comprehension/lambda variables, nested def names). Dev keeps them too (for example, 224 of 5000 dev candidates keep a nested def name).

    What we declined, for now:
    - Splitting `prepare()` into a writer and a QA report.
    - Typed rows instead of dicts.
    - Deduplicating the parameter-list walk.
    These are judgement-call smells in a one-shot data script.
  - **Not done:** matching dev's exact `arg_N` numbering gaps (dev also uses up numbers on attribute names in headers). `tokenize()` drops `arg_N` placeholders, so numbering cannot change what any ranker sees.

