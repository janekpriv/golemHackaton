# METHOD

Log of every experiment. All scores are on dev (5 pools × 1000 queries) using the provided `evaluate.py` `score()`.

## Experiments

| # | Change | Dev MRR@100 | R@1 | R@10 | Kept |
|---|---|---|---|---|---|
| 0 | Notebook shared-words baseline (reference only) | 0.2187 | 0.1536 | 0.3470 | — |
| 1 | BM25 (k1=1.2, b=0.75) over identifier-split tokens, `Func`/`arg_N` dropped, index per pool | 0.4478 | 0.3734 | 0.5926 | superseded by 1b |
| 1b | Also drop `Func`/`arg_N` behind an underscore (`self._Func(`: 170 hits in dev+test) | 0.4480 | 0.3736 | 0.5936 | superseded by 2h |
| 2a | Zero-shot `microsoft/unixcoder-base` (`split`, q128/c256, CUDA) | 0.5535 | 0.4704 | 0.7030 | bake-off |
| 2b | Zero-shot `Salesforce/codet5p-110m-embedding` (`split`, q128/c256, CUDA) | 0.6227 | 0.5344 | 0.7898 | bake-off |
| 2c | Zero-shot `jinaai/jina-embeddings-v2-base-code` (`split`, q128/c256, CUDA) | 0.6512 | 0.5570 | 0.8240 | bake-off |
| 2d | Zero-shot `codesage/codesage-small-v2` (`split`, q128/c256, CUDA) | 0.6782 | 0.6106 | 0.7936 | bake-off |
| 2e | Zero-shot `microsoft/unixcoder-base` (`raw`, q128/c256, CUDA) | 0.6245 | 0.5378 | 0.7832 | bake-off |
| 2f | Zero-shot `Salesforce/codet5p-110m-embedding` (`raw`, q128/c256, CUDA) | 0.6879 | 0.5998 | 0.8448 | bake-off |
| 2g | Zero-shot `jinaai/jina-embeddings-v2-base-code` (`raw`, q128/c256, CUDA) | 0.7331 | 0.6530 | 0.8796 | bake-off |
| 2h | Zero-shot `codesage/codesage-small-v2` (`raw`, q128/c256, CUDA) | 0.7800 | 0.7262 | 0.8678 | ✅ current test submission |

### 1. BM25 tracer bullet (issue #2)

- **Tokenisation** (`codesearch/text.py`): drop `Func` and `arg_N` placeholders, then split camelCase, snake_case and digit runs into lowercase words. Queries and code go through the same function. No stop-words and no stemming yet.
- **BM25** (`codesearch/bm25.py`): our own implementation on scipy sparse matrices, with the vocabulary and IDF built from the 1000 candidates of each pool. Query term counts are used as weights.
- **Per pool (MRR / R@1 / R@10):** 0: 0.4695 / 0.394 / 0.609 · 1: 0.4453 / 0.369 / 0.588 · 2: 0.4441 / 0.373 / 0.589 · 3: 0.4317 / 0.353 / 0.589 · 4: 0.4486 / 0.378 / 0.588. The spread is small, so no pool is an outlier.
- **Sanity check on the jump from the baseline (0.22 → 0.45):** nothing in the ranking path reads `dev_answers.csv`, which is used only for scoring after the file is written. The gain is consistent with IDF weighting and length normalisation, which the shared-words count lacks. We are treating it as real.
- k1 and b are untuned (textbook defaults). Tuning them on pools 1–2 and checking on 3–4 is a cheap follow-up.

### 2. Dense ranker + zero-shot bake-off on dev (issue #5)

- **Dense ranker** (`codesearch/dense.py`): bi-encoder behind the `Ranker` protocol, L2-normalised cosine similarity, automatic device order `cuda` → `mps` → `cpu` (fp16 autocast on CUDA), query truncation 128 tokens, code truncation 256 tokens, length-sorted batching (batch size 64). Pluggable into `codesearch.pipeline` via `--ranker dense --model <hub-id-or-local-path> --dense-input {split,raw}`. Loads from the local Hugging Face cache first (`local_files_only=True`) and verified end-to-end with `HF_HUB_OFFLINE=1`.
- **Hardware deviation from spec:** issue #5 mentions encoding time on an M4 (MPS); we ran on a local **NVIDIA GeForce RTX 3070 Laptop GPU (8 GB, CUDA 13.0, torch 2.14.1+cu130)** at the user's request. `pick_device()` still falls back to MPS on macOS and CPU elsewhere.
- **Full bake-off table (5000 dev queries + 5000 dev candidates, RTX 3070 CUDA, load time excluded):**

| Model | Params | Input | Dev MRR@100 | R@1 | R@10 | Encode s | Per-pool MRR (0 / 1 / 2 / 3 / 4) |
|---|---:|---|---:|---:|---:|---:|---|
| `codesage/codesage-small-v2` | 128M | raw | **0.7800** | **0.7262** | 0.8678 | 23.0 | 0.7907 / 0.7798 / 0.7954 / 0.7656 / 0.7686 |
| `jinaai/jina-embeddings-v2-base-code` | 161M | raw | 0.7331 | 0.6530 | **0.8796** | 21.9 | 0.7518 / 0.7240 / 0.7289 / 0.7256 / 0.7354 |
| `Salesforce/codet5p-110m-embedding` | 110M | raw | 0.6879 | 0.5998 | 0.8448 | 19.3 | 0.6947 / 0.6947 / 0.6720 / 0.6869 / 0.6912 |
| `codesage/codesage-small-v2` | 128M | split | 0.6782 | 0.6106 | 0.7936 | 13.1 | 0.6785 / 0.6832 / 0.6939 / 0.6700 / 0.6656 |
| `jinaai/jina-embeddings-v2-base-code` | 161M | split | 0.6512 | 0.5570 | 0.8240 | 11.4 | 0.6728 / 0.6550 / 0.6413 / 0.6450 / 0.6422 |
| `microsoft/unixcoder-base` | 126M | raw | 0.6245 | 0.5378 | 0.7832 | 13.0 | 0.6336 / 0.6355 / 0.6244 / 0.6184 / 0.6108 |
| `Salesforce/codet5p-110m-embedding` | 110M | split | 0.6227 | 0.5344 | 0.7898 | 9.9 | 0.6338 / 0.6507 / 0.6090 / 0.6146 / 0.6052 |
| `microsoft/unixcoder-base` | 126M | split | 0.5535 | 0.4704 | 0.7030 | 7.5 | 0.5661 / 0.5654 / 0.5482 / 0.5465 / 0.5412 |

- **Key empirical finding — `raw` beats `identifier_split` by +0.065 to +0.102 MRR on every model:** `--dense-input split` stays the default on `DenseRanker` to match the spec, but keeping raw Python syntax (`--dense-input raw`) improves every single bi-encoder substantially because BPE tokenisers already split `camelCase`/`snake_case` while preserving syntax, indentation, operators, and punctuation that `tokenize()` discards.
- **Sanity check on the jump (0.4480 → 0.7800):** `codesearch/dense.py` never reads `dev_answers.csv`; scores are independently confirmed by `evaluate.py` (`MRR@100=0.7800`, `Recall@1=0.7262`, `Recall@10=0.8678`) and `validate_submission.py` (`VALID: 500000 rows`). Why is CodeSage-small-v2 0.7800 here vs 47.28 reported on CodeXGLUE AdvTest? Our pools have 1,000 candidates per pool rather than AdvTest's single 19,210-candidate pool (~19× fewer distractors). Notice also that CodeSage leads sharply in R@1 (0.7262 vs Jina's 0.6530) while Jina edges it in R@10 (0.8796 vs 0.8678) — consistent with CodeSage's deobfuscation pretraining on The Stack v2 (renamed identifiers), and possibly overlap with public GitHub source repos.
- **Base model chosen for fine-tuning:** **`codesage/codesage-small-v2`** (with `--dense-input raw`), with **`jinaai/jina-embeddings-v2-base-code`** as secondary / ensemble candidate.
  - *Why CodeSage:* highest dev MRR@100 on both `split` (0.6782) and `raw` (0.7800, +4.7 points over #2), compact (128M params, ~512 MB, well within the 2 GB limit), and fast enough to fine-tune comfortably on our RTX 3070 (23 s to encode all 10k dev texts).
  - *Provenance caveats (checked before downloading, user accepted risk to include all four):* none of the four released checkpoints are fine-tuned on AdvTest labels. However: (a) `codesage/codesage-small-v2` was pretrained on The Stack v2 (public GitHub, not decontaminated against CSN) and its model card reports zero-shot AdvTest evaluation; (b) `microsoft/unixcoder-base` was pretrained on 2.3M CSN pairs (likely including CSN test); (c) `jinaai/jina-embeddings-v2-base-code`'s 150M training pairs are undisclosed; (d) `Salesforce/codet5p-110m-embedding` explicitly decontaminated stage 1 against CSN repos and is the most conservative fallback if organisers flag benchmark-reported models.
- **Zero-shot submission produced:** `submissions/submission_test.csv` regenerated offline (`HF_HUB_OFFLINE=1`) from `codesage/codesage-small-v2` (`--dense-input raw`), validated by `validate_submission.py`.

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
- **#5, implemented with Antigravity (`/implement`, TDD + provenance check).**
  - *Model provenance guardrail:* Before downloading any model weights, the agent spawned a read-only research sub-agent to audit model cards and papers for AdvTest/CSN-test contamination. It surfaced the risks (UniXcoder's 2.3M CSN pairs, CodeSage's model-card AdvTest eval, Jina's undisclosed pairs) and paused to ask the user before downloading; the user explicitly approved benchmarking all four and recording the caveats.
  - *Model-specific recipes caught before running:* Reading the model cards caught three silent-failure traps: UniXcoder requires `<encoder-only>` added as a special token so it isn't split into `['<', 'encoder', '-', 'only', '>']` (verified directly with the tokeniser before running); CodeT5+ returns the projected embedding directly rather than hidden states; CodeSage needs `add_eos_token=True` and `pad_token = eos_token`.
  - *Compatibility issues resolved cleanly:* `transformers` 5.x broke all three `trust_remote_code` models (removed `Conv1D` / `find_pruneable_heads_and_indices` / `is_decoder`), so we pinned `transformers>=4.45,<5` (`4.57.6`). Two remaining issues in `4.57.6` were diagnosed from tracebacks: `_from_pretrained` now catches `AttributeError` alongside `OSError` on uncached remote-code models, and `modeling_utils.Conv1D` is aliased from `pytorch_utils.Conv1D` for CodeSage.
  - *Questioning the spec with data (`split` vs `raw`):* After running the spec-mandated `identifier_split` bake-off, the agent tested `--dense-input raw` offline as a controlled ablation. Every model gained +0.065 to +0.102 MRR on `raw`, overturning the assumption that identifier-splitting helps dense code encoders. We kept `split` as the `DenseRanker` default for spec fidelity while using `raw` for the submission and fine-tuning recommendation.
  - *Local checkpoint seam:* Noticed that passing a local fine-tuned model directory (`--model models/...`) would miss model-specific recipes (`trust_remote_code`, `add_eos_token`, pooling), so added `_resolve_recipe()` from `config.json`.
- **Code review (two sub-agents, standards + spec) on the #5 commit.** What we accepted:
  - `self.device == "cuda"` disabled fp16 autocast when `--device cuda:0` was passed; changed to `self.device.startswith("cuda")`.
  - Removed unused `pooling="cls"` branch and unused `recipe` override parameter in `HFEncoder` (speculative generality).
  - Extracted shared `source_hash()` into `codesearch/scores.py` and derived `bakeoff.MODELS` from `dense.RECIPES` to remove duplication.
  - Rewrote the two new tests in `tests/test_dense.py` so they assert at Seam 1 / Seam 2 (`ScoreMatrix` outputs and public `Ranker.name` cache keys) instead of inspecting private encoder attributes or spying on internal `encode()` calls.

  What we declined, and why:
  - Removing `--dense-input raw` / reverting the `raw` submission as scope creep. Measuring `raw` yielded +0.065 to +0.102 MRR across all four models (+0.1018 on CodeSage); we keep `split` as the `DenseRanker` default while keeping the better submission.
  - Pinning Hugging Face Hub commit revisions: models run from the local cache (`HF_HUB_OFFLINE=1`), and fine-tuning will save a local checkpoint directory.
  - Extracting `encode_seconds` out of `DenseRanker` into a wrapper: one float attribute is simpler than a timing proxy.
