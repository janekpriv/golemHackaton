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
| 2h | Zero-shot `codesage/codesage-small-v2` (`raw`, q128/c256, CUDA) | 0.7800 | 0.7262 | 0.8678 | ✅ dense ranker in 5a–5c |
| 4a | BM25 (1b) + pool assignment: Sinkhorn T=2.0, 10 iterations ⚠️ dataset structure | 0.5288 | 0.4530 | 0.6748 | ✅ apply to the final ranker |
| 4b | BM25 (1b) + pool assignment: Sinkhorn T=2.0, 3 iterations, Hungarian at rank 1 ⚠️ dataset structure | 0.5233 | 0.4410 | 0.6760 | ✗ (4a better on pools 1–2 and 3–4) |
| 5a | Fusion: BM25 (1b) 0.2 + CodeSage (2h) 0.8, per-query z-score | 0.7857 | 0.7280 | 0.8806 | ✅ |
| 5b | CodeSage (2h) + pool assignment: Sinkhorn T=0.01, 100 iterations (re-tuned for cosine) ⚠️ dataset structure | 0.8338 | 0.7948 | 0.9054 | ✗ (5c better on pools 1–2 and 3–4) |
| 5c | Fusion (5a) + pool assignment: Sinkhorn T=0.2, 100 iterations ⚠️ dataset structure | 0.8524 | 0.8126 | 0.9190 | superseded by 6 |
| 6 | Fine-tuned `codesage/codesage-small-v2` (`raw`, 60k pairs, 2 ep, InfoNCE bs=64 GradCache, best ckpt step 1500) | **0.8641** | **0.8078** | **0.9590** | ✅ current test submission |
| 7a | Fusion BM25 0.05 + CodeSage 0.5 + Jina 0.45 (both zero-shot, `raw`), z-score, + pool assignment T=0.3, 30 iterations ⚠️ dataset structure · preliminary | 0.8929 | 0.8542 | 0.9578 | ⏳ redo with fine-tuned CodeSage (#7) and Jina |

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

### 3. Dense ranker + zero-shot bake-off on dev (issue #5)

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

### 4. Pool assignment on BM25 (issue #4) ⚠️ exploits dataset structure, not semantics

- **What:** `codesearch/assign.py` `assign_pool()` takes any pool `ScoreMatrix` and returns one with the same shape and ids. It runs Sinkhorn on exp(score / T) in log space (alternating row and column `logsumexp` normalisation), and candidates are ordered by the normalised score. `hungarian_top1` also moves each query's `linear_sum_assignment` match to rank 1 and keeps the rest of the Sinkhorn order. Pipeline flags: `--assign --assign-temperature T --assign-iterations N [--assign-hungarian]`.
- **Why it works:** every candidate is the gold of exactly one query in its pool. When two queries both put the same candidate first, the one that claims it more strongly keeps it, and the other one's runner-up moves up. This uses how the dataset was built, not query–code understanding, so we report it separately from ranker gains.
- **Tuning** (`uv run python -m codesearch.tune_assign`): grid T ∈ {0.01 … 5} × iterations ∈ {1, 3, 10, 30, 100} × Hungarian on/off, scored on pools 1–2 only. The grid scores come from numpy over the gold mapping, and they match `evaluate.py` on the no-assignment baseline to 4 decimals (pools 1–2: 0.4450, pools 3–4: 0.4402). The temperature depends on the score scale (BM25 scores are 0–~50), so re-tune it for dense or fused scores.

  | Setting (chosen on pools 1–2) | Pools 1–2 MRR | Pools 3–4 MRR (check) | Pools 3–4 R@1 |
  |---|---:|---:|---:|
  | none | 0.4450 | 0.4402 | 0.3655 |
  | Sinkhorn T=2.0, 10 it | 0.5191 | 0.5227 | 0.4505 |
  | Sinkhorn T=2.0, 3 it + Hungarian | 0.5167 | 0.5136 | 0.4310 |

- **Official dev results** (`evaluate.py`, all 5 pools). Without: 0.4480 / 0.3736 / 0.5936. **With: 0.5288 / 0.4530 / 0.6748** (+0.081 MRR). Per pool (MRR): 0: 0.4697→0.5605 · 1: 0.4454→0.5234 · 2: 0.4445→0.5148 · 3: 0.4319→0.5279 · 4: 0.4486→0.5175. Pool 0 was used for neither tuning nor checking and gains the most, so the gain is not overfit to the tuning pools.
- **Sanity check on the jump (+0.08):** `assign_pool` sees only the score matrix and ids. Nothing in it or in the pipeline reads `dev_answers.csv` before scoring. A gain of this size is expected, because BM25's top-1 is shared by several queries for many candidates, and those collisions are exactly what Sinkhorn resolves.
- **Hungarian at rank 1 is worse:** it helps at very low iteration counts, but a hard assignment turns every wrong match into a confident wrong rank 1. Well-converged Sinkhorn already orders by the soft assignment. Kept as an option, off by default.
- **Submission:** `submissions/submission_test_bm25_assign.csv` (validated, local only because `submissions/` is gitignored except `submission_test.csv`). Regenerate with `uv run python -m codesearch.pipeline --split test --assign --out-dir <dir>` (the defaults are now the tuned T=2, 10 iterations; pass a scratch `--out-dir` so the committed `submission_test.csv` is not overwritten). The committed `submission_test.csv` stays the zero-shot CodeSage one (dev 0.7800), because BM25 + assignment (0.5288) is weaker. The next step is to re-tune T on the dense and fused matrices and apply assignment to the final ranker.

### 5. Fusion of BM25 and dense (issue #6)

- **What:** `codesearch/fuse.py` `fuse(matrices, weights, norm)` normalises each ranker's pool matrix per query (row z-score, or row min-max), then takes the weighted sum. The output has the same shape and ids, and fusion refuses matrices whose query or candidate ids differ. Pipeline flags: `--ranker bm25 dense --weights W_BM25 W_DENSE --fusion-norm {zscore,minmax}`. With a single ranker there is no fusion, and the raw scores pass through unchanged, so the BM25 and dense assignment temperatures from #4 still hold. Fusion runs before pool assignment, and `tune_assign` takes the same flags, so T can be tuned on the fused matrix.
- **Dense scores on this machine:** CodeSage-small-v2 (`raw`) re-encoded on an Apple M-series GPU (MPS) gives 0.7800 / 0.7262 / 0.8676, against 0.7800 / 0.7262 / 0.8678 on the RTX 3070 in #5. One query moves by a few ranks around R@10, from fp16 on CUDA versus fp32 on MPS.
- **Tuning** (`uv run python -m codesearch.tune_fusion ...`): BM25 weight 0 to 1 in steps of 0.05 (dense = 1 − w) × {z-score, min-max}, scored on pools 1–2 only. The numpy metrics reproduce the single-ranker baselines from #4 and #5 to 4 decimals.

  | Setting (chosen on pools 1–2) | Pools 1–2 MRR | Pools 3–4 MRR (check) | Pools 3–4 R@1 |
  |---|---:|---:|---:|
  | dense alone | 0.7876 | 0.7672 | 0.7100 |
  | **z-score, w = 0.2 / 0.8** | **0.7915** | 0.7751 | 0.7140 |
  | min-max, w = 0.15 / 0.85 | 0.7905 | 0.7773 | 0.7180 |

  Z-score wins on the tuning pools, so we keep it. Min-max is 0.002 better on the check pools, which is inside the noise. Both fall off quickly above w = 0.3 (z-score w = 0.45: 0.7410), because BM25 is 0.34 MRR weaker.
- **Fusion + pool assignment:** with the fusion fixed, T and iterations were re-tuned on the fused pools 1–2 matrix (T ∈ {0.01 … 5} × {1 … 100} iterations × Hungarian). Best: **T=0.2, 100 iterations, no Hungarian** (pools 1–2: 0.8599, pools 3–4: 0.8433). Two checks before keeping it:
  - *Does assignment want different fusion weights?* We swept w_BM25 ∈ {0, 0.1, 0.2, 0.3, 0.4} at T=0.2: tune MRR 0.8444 / 0.8562 / **0.8599** / 0.8549 / 0.8431. 0.2 stays best, so we tuned the two steps one after the other rather than jointly.
  - *Is the fusion gain more than a better temperature?* Dense alone with its own tuned assignment (T=0.01, 100 iterations; cosine scores are on a much smaller scale) gives pools 1–2: 0.8459, pools 3–4: 0.8226. Fusion + assignment is above it on both, by 0.014 and 0.021.
  - *Are the chosen settings at the edge of the grid?* (raised in review) T=0.01 for dense and 100 iterations were grid edges. Extending them: dense T=0.005 → 0.8428 and T=0.002 → 0.8406 (both worse); 300 iterations moves dense to 0.8461 on pools 1–2 (0.8222 on 3–4) and leaves fusion at 0.8599. Both optima are inside the grid, and the gap stays.
- **Official dev results** (`evaluate.py`, all 5 pools):

  | | MRR@100 | R@1 | R@10 | Pool MRR 0 / 1 / 2 / 3 / 4 |
  |---|---:|---:|---:|---|
  | dense (2h) | 0.7800 | 0.7262 | 0.8676 | 0.7905 / 0.7798 / 0.7954 / 0.7656 / 0.7687 |
  | fusion (5a) | 0.7857 | 0.7280 | 0.8806 | 0.7953 / 0.7889 / 0.7941 / 0.7743 / 0.7759 |
  | dense + assignment (5b) ⚠️ | 0.8338 | 0.7948 | 0.9054 | 0.8321 / 0.8347 / 0.8570 / 0.8245 / 0.8207 |
  | fusion + assignment (5c) ⚠️ | **0.8524** | **0.8126** | **0.9190** | 0.8558 / 0.8543 / 0.8655 / 0.8507 / 0.8360 |

  Fusion alone is a small semantic gain (+0.006 MRR, mostly R@10: +0.013). BM25 recovers gold candidates the dense ranker puts low, and it rarely changes rank 1. Pool assignment adds much more on top of the fused matrix (+0.067) than fusion does alone, because the better R@10 gives Sinkhorn more correct runner-ups to promote. Pool 0, which was in neither the tuning nor the check pools, gains like the rest (0.7905 → 0.8558).
- **Sanity check on the jump (0.7800 → 0.8524):** `fuse` and `assign_pool` see only score matrices and ids. Nothing reads `dev_answers.csv` before the submission is written. Most of the gain is assignment, which is the same size as on BM25 in #4 (+0.08). Every number in the table above comes from `evaluate.py`, and the test file passes `validate_submission.py` (500,000 rows).
- **Submission:** `submissions/submission_test.csv` was updated to 5c (dev 0.8524), then superseded by §6 (dev 0.8641). Next step: re-tune fusion weights and assignment T on the fine-tuned dense ranker's matrices.

### 6. Fine-tuned dense ranker on CUDA GPU (issue #7)

- **Command:** `HF_HUB_OFFLINE=1 uv run python -m codesearch.train --base-model codesage/codesage-small-v2 --dense-input raw --max-pairs 60000 --epochs 2 --batch-size 64 --micro-batch-size 8 --lr 2e-5 --eval-every 500 --max-minutes 60 --seed 0 --out-dir models/codesage-small-v2-ft`
- **Hardware & input choice:** ran on the local **NVIDIA GeForce RTX 3070 Laptop GPU (8 GB VRAM, CUDA 13.0, fp16 autocast)** instead of M4 MPS per user request; base model `codesage/codesage-small-v2` with `--dense-input raw` selected from `benchmark.md` (zero-shot `0.7800` vs `0.6782` on `split`). Trained strictly on the first 60,000 rows of `cache/train_prepared.jsonl.gz` (already anonymised like dev/test and shuffled with seed 0); dev is evaluation-only.
- **Training recipe (`codesearch/train.py`):** symmetric in-batch-negatives InfoNCE (`temperature=0.05`) over L2-normalised mean-pooled embeddings, AdamW (`lr=2e-5`, `weight_decay=0.01`, 5% linear warmup + cosine decay, grad clip 1.0), `query_max_len=128`, `code_max_len=256`, 60-minute wall-clock cap. Because `CodeSageModel` does not implement gradient checkpointing and naive `bs=64` OOMs on 8 GB VRAM (while naive `bs=32` spills into Windows shared memory at 2.65 s/step), we use **GradCache** (`micro_batch_size=8` with saved CPU/CUDA RNG state per chunk and within-batch length sorting): mathematically exact 64-pair InfoNCE gradients in ~3.6 GB VRAM at ~1.16 s/step, plus automatic batch-size halving on `torch.OutOfMemoryError`.
- **Full-dev learning curve** (`models/codesage-small-v2-ft/train_log.json`, 39m 25s total, 0 OOMs):

  | Step | Epoch | Elapsed (s) | Dev MRR@100 | R@1 | R@10 | Kept |
  |---:|---:|---:|---:|---:|---:|---|
  | 0 | 0 | 28.6 | 0.7800 | 0.7262 | 0.8678 | zero-shot baseline |
  | 500 | 1 | 637.3 | 0.8482 | 0.7898 | 0.9514 | intermediate best |
  | 938 | 1 | 1182.1 | 0.8596 | 0.8038 | 0.9554 | intermediate best |
  | 1000 | 2 | 1279.1 | 0.8570 | 0.8018 | 0.9538 | — |
  | **1500** | **2** | **1893.1** | **0.8641** | **0.8078** | **0.9590** | **✅ best checkpoint** |
  | 1876 | 2 | 2364.7 | 0.8640 | 0.8076 | 0.9592 | plateaued |

- **Official dev & test verification (`HF_HUB_OFFLINE=1`):** `codesearch.pipeline --split dev test --ranker dense --model models/codesage-small-v2-ft --dense-input raw`, independently confirmed by `evaluate.py` (`MRR@100=0.8641`, `Recall@1=0.8078`, `Recall@10=0.9590`, matching `train_log.json` to 4 decimals) and `validate_submission.py` (`VALID: 500000 rows; 5000 of 5000 queries covered`). Per-pool MRR@100: 0: `0.8649` · 1: `0.8621` · 2: `0.8761` · 3: `0.8626` · 4: `0.8549` (+0.074 to +0.097 on every pool). Checkpoint directory size: **489.8 MB** (under the 2 GB limit; weights gitignored until the single LFS commit at code freeze, `train_log.json` tracked).
- **Sanity check on the jump (`0.7800 → 0.8641`, +0.0841 MRR, R@10 `0.8678 → 0.9590`):** training reads only `cache/train_prepared.jsonl.gz` (derived solely from `data/train.jsonl.gz`, disjoint repositories per `docs/data_card.md`); `dev_answers.csv` is loaded only inside `evaluate_dev()` under `model.eval()` / `torch.inference_mode()`. Gains are uniform across all 5 dev pools and smooth across epochs, consistent with adapting CodeSage from natural code to AdvTest `Func`/`arg_N` anonymised functions and CSN docstring style.

### 7. A second dense ranker in fusion (issue #12)

- **What:** `--ranker` now takes `dense:<hub id or local dir>`, so several dense rankers can be fused (`--ranker bm25 dense:A dense:B --weights …`). A bare `dense` still means `--model`. Duplicates are checked after that substitution, so `dense dense:<same model>` is rejected. `fuse()` and `tune_fusion` already handled N rankers, so only argument parsing changed. The ranker names, and with them the cache keys, are unchanged.
- **Byte-identical check:** 5c run with the `origin/main` code (bare `dense`) and with the new code (`dense:codesage/codesage-small-v2`, empty cache): `cmp` identical, both 0.8524.
- **Why Jina:** in the zero-shot bake-off (§3), CodeSage leads in R@1 (0.726 vs 0.653) and Jina in R@10 (0.880 vs 0.868). Different errors are what fusion and pool assignment gain from. Provenance was checked in §3. CodeSage (~0.5 GB) and Jina (~0.65 GB) together fit the 2 GB limit.
- **Preliminary, both zero-shot** (the fine-tuned CodeSage weights are not on this machine, see #8). Zero-shot Jina alone reproduces the bake-off (0.7331).
  - *Fusion only* (`tune_fusion`, 3D simplex, step 0.05): best z-score (0.05, 0.5, 0.45) gives pools 1–2: 0.8132, pools 3–4: 0.8086. The 2-way (0.2, 0.8, 0) gives 0.7915 on pools 1–2.
  - *With pool assignment* at (0.05, 0.5, 0.45): best T=0.3, 30 iterations, no Hungarian. Pools 1–2: 0.8993, pools 3–4: **0.8843**, against 0.8433 for 5c (and 0.8474 for 5c's weights at T=0.3). That is +0.04, far above the +0.005 keep threshold.
  - *The weights move under assignment.* A sweep at T=0.3 shows that more Jina helps once assignment runs: (0.05, 0.4, 0.55) gives 0.9024 / 0.8886, and (0.1, 0.45, 0.45) gives 0.9015 / 0.8906. In #5 the order fusion → assignment was safe; here weights and T have to be tuned jointly. A joint grid (BM25 0–0.15 × Jina 0.4–0.7 × T {0.2, 0.3, 0.5} × iterations {30, 100}, selected on pools 1–2) is running; the best so far is (0.1, 0.4, 0.5), T=0.2, 30 iterations: 0.9037 / 0.8916.
  - *Leak check:* nothing in the dense, fusion or assignment code reads `dev_answers.csv`. Official `evaluate.py` on all 5 pools: **0.8929 / 0.8542 / 0.9578**. Pool 0, used neither for tuning nor for checking, gives 0.8972, in line with the rest (0.8798–0.9079).
- **Next:** repeat with `dense:models/codesage-small-v2-ft` and the fine-tuned Jina. Keep the 3-way only if, after assignment, it beats the best 2-way by > 0.005 MRR on pools 3–4. The test submission stays on 6 until then.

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
- **#4, implemented by Claude Code (`/implement`, TDD at Seam 2 + Seam 1).**
  - The tests are the hand-built matrices the spec agreed on. One is a shared top-1 that Sinkhorn has to break. One checks that shape and id order are preserved and the input is not mutated. One checks that the Hungarian option puts the assigned candidate first and keeps the rest in Sinkhorn order. A pipeline test checks that the flags still produce a valid submission that scores 1.0.
  - The first Hungarian test failed in its *precondition*, not in the feature: even one Sinkhorn iteration already fixed the hand-built conflict. The agent changed the baseline to zero iterations instead of loosening the assertion, so the test still isolates the Hungarian option. It also caught that its first pipeline test reran the pipeline without assignment and overwrote the file it was about to score, and rewrote the test to score `main()`'s own output.
  - Leak check before trusting +0.08: the numpy tuning metrics were compared with `evaluate.py` on the baseline, and the untouched pool 0 was looked at separately.
  - The agent did not overwrite the committed test submission with BM25 + assignment, because it would replace a dev-0.78 submission with a dev-0.53 one. It wrote the new submission next to it.
- **Code review (two sub-agents, standards + spec) on the #4 commit.** What we accepted:
  - The `--assign` defaults (T=0.05, 20 iterations) were untuned, so plain `--assign` gave 0.4906 instead of 0.5288. The defaults are now the tuned T=2, 10 iterations, and the help text says to re-tune T for other score scales. Rerun: plain `--assign` → 0.5288.
  - Glossary wording: "matching" → "assignment" in the docstring and help text. `tune_assign.evaluate` was renamed to `pool_metrics` so it doesn't shadow the organisers' `evaluate.py`.

  What we declined, and why:
  - Scoring the tuning grid with `evaluate.py`. It would write 90 CSVs. The numpy metric is cross-checked against `evaluate.py` on the baseline, and every reported number comes from `evaluate.py`.
  - Bundling the three assignment parameters into a config type. They travel through one `partial` and one grid, so a type would be speculative before fusion exists.
  - Committing `submission_test_bm25_assign.csv`. It is weaker than the committed dense submission, and it can be regenerated with one command.
- **#6, implemented by Claude Code (`/implement`, TDD at Seam 2 + Seam 1).**
  - The tests are the cases agreed in #1. On hand-built matrices: all the weight on one ranker reproduces its ordering (z-score and min-max), shape and id order are kept and the inputs are not changed, equal min-max weights give an order worked out by hand that differs from both inputs, and matrices with different candidate order are refused. Through the pipeline: fusing BM25 (weight 1) with a fake dense ranker (weight 0) writes a byte-identical file to BM25 alone, and the CLI rejects a weight count that does not match the ranker count.
  - Three Seam 2 tests passed on their first run, because the minimal `fuse` already covered them. To make sure they could still fail, the agent checked that the equal-weights test's expected order differs from both inputs' orders.
  - **Questioning the order of tuning.** The spec tunes fusion and then assignment. The agent checked whether assignment would prefer a different BM25 weight (it does not: 0.2 is still best), and compared against dense + assignment with *its own* tuned T. Without that, the fusion gain under assignment would have been mixed up with a better temperature.
  - **A failed run was caught, not reported.** The first official run of fusion printed nothing because the agent kept the flags in a shell variable, and zsh does not word-split it. It reran with the flags spelled out instead of reporting partial numbers.
  - The agent replaced the committed `submission_test.csv` (dense, 0.7800) only after the replacement validated and scored higher on dev with `evaluate.py`.
- **Code review (two sub-agents, standards + spec) on the #6 change.** What we accepted:
  - Glossary: "blend" is an _Avoid_ term for fusion. It was renamed in a test name and in METHOD.md, and "dense model" became "dense ranker".
  - In `pipeline.py`, the `fuse` parameter shadowed the imported `fuse()`. It is now `fusion: Fusion`. `run(ranker=…)` became `rankers=`, because it takes one ranker or several.
  - `tune_fusion` duplicated `tune_assign`'s dev-loading and metric code. Both now use `tune_assign.load_dev()` and `pool_metrics()`, and `tune_fusion` goes through `pipeline.score_split()`. A rerun picks the same setting with the same numbers.
  - The spec reviewer pointed out that T=0.01 (dense) and 100 iterations were grid edges, so the fusion gain under assignment could be overstated. We extended both grids (§5). The optima are inside, and the gain stays.
  - Row 5b had no kept/not verdict. It now has one.

  What we declined, and why:
  - A config type for `(weights, norm)` next to the assignment triple. The pair travels through one `partial` and one grid, as the three assignment parameters did in #4.
  - Moving the fusion pipeline tests from `tests/test_dense.py` to `tests/test_pipeline.py`. They need the fake `WordCountEncoder` that lives there.
  - Dropping the CLI test that calls `build_rankers` / `build_fusion` directly. It follows the existing `build_ranker` test, and the flags are an acceptance criterion. The behaviour check is the Seam 1 test (byte-identical to BM25 alone).
  - Requiring `--weights` when several rankers are given. Equal weights are a reasonable default, and the README and METHOD.md give the tuned command.
  - Validating weights (negative or all zero) and generalising `simplex` down to two rankers. These are harmless either way.
  - Bit-exact reproducibility across machines. Dense scores differ by one query between CUDA fp16 and MPS fp32 (§5). Pinning that down is out of scope for #6.
- **#7, implemented with Antigravity (`/implement`, TDD on CUDA GPU, branch `finetune-dense-7`).**
  - *Hardware probe before coding:* Probed `codesage/codesage-small-v2` on the 8 GB RTX 3070 before writing the trainer. Caught two traps up front: `CodeSageModel.supports_gradient_checkpointing` is `False`, so naive `bs=64` OOMs (14.3 GiB) and even naive `bs=32` spills into Windows shared memory (8.59 GB, 2.65 s/step). Switched to GradCache (`micro_batch_size=8` with per-chunk RNG state save/restore and within-batch length sorting), cutting peak VRAM to 3.58 GB and step time to ~1.16 s while keeping exact 64-pair InfoNCE gradients. Also verified `save_pretrained()` copies `*_codesage.py` so `HFEncoder` reloads fine-tuned checkpoints offline (`HF_HUB_OFFLINE=1`).
  - *Seam-level TDD without internal mocks:* Tested `train()` at Seam 1 & Seam 2 using a tiny 1-layer local `BertModel` fixture (`0.14s` on CPU, no downloads) that flows through real `HFEncoder`, `DenseRanker`, `pipeline.run`, and `evaluate.score`, plus a boundary-level `torch.OutOfMemoryError` test on `BertModel.forward` to verify batch-size halving, a wall-clock cap test, and a fixed-seed determinism test.
  - *Post-run log inspection:* Noticed in `train_log.json` that `train_loss` at `eval_every=500` steps logged only the last single batch (`0.0443`) because `loss_window.clear()` ran at `step % 50 == 0` right before `eval_every`. Fixed `codesearch/train.py` to pass the 50-step rolling average to `maybe_eval` before clearing.
- **Code review (two sub-agents, standards + spec) on the #7 commit.** What we accepted:
  - *OOM floor & LR schedule bug:* Enforced `MIN_BATCH_SIZE = 2` (InfoNCE requires at least one in-batch negative; added a boundary test confirming OOM re-raises below `(bs=2, micro=1)`) and switched warmup + cosine decay from step-count to `pairs_seen / total_pairs` so OOM batch-size halving never decays LR to 0 early.
  - *Encapsulation & deduplication:* Added `HFEncoder.embed_batch()` in `codesearch/dense.py` so `codesearch/train.py` no longer reaches into `encoder._pool` and `encoder.recipe.text_prefix`; extracted `_gradcache_forward_side` / `_gradcache_backward_side` to remove duplicated query/code chunk loops; derived `parse_args()` defaults from `TrainConfig()`.
  - *Portable log paths & seam-only tests:* Logged repo-relative paths instead of machine-specific absolute Windows paths in `train_log.json`; replaced the direct `load_prepared_pairs()` unit test with `input_mode="split"` + `max_pairs` coverage through `train()`, and extracted a shared `train_env` pytest fixture.

  What we declined, and why:
  - Changing `pipeline.py`'s default `--model` / `--dense-input` to the local fine-tuned checkpoint now: `models/` weights stay gitignored until the single Git LFS commit at code freeze (1 GB monthly quota), and `tests/test_dense.py` asserts distinct `split` vs `raw` cache keys.
  - Dropping GradCache or reverting `--eval-every 500`: GradCache is required to fit `bs=64` on 8 GB VRAM without spilling to Windows shared memory, and 500-step evals cost only ~2.3 min total while catching the exact step-1500 peak (`0.8641`).
  - Re-running 40 min of training solely to replace the diagnostic `train_loss` float in `train_log.json`, or reshuffling `train_prepared.jsonl.gz` per `--seed` (`prepare_train.py` pre-shuffles with seed 0 specifically so the first `N` rows are a reproducible subset).
- **Second dense ranker (#12).**
  - *Grilling before coding.* The user asked whether a second fine-tuned dense ranker belongs in the fusion. The agent first settled ambiguous terms: "weights" meant fusion weights, not checkpoint weights, and "pooling" meant pool assignment, not embedding pooling. The latter is now an _Avoid_ term in the glossary. It proposed a different base model (Jina) rather than a second CodeSage, because fusing two checkpoints of one model tends to add little, and it set a keep threshold (+0.005 MRR on pools 3–4 after assignment) before any number was seen.
  - *Treating a jump as suspect.* The +0.04 gain is far above the earlier fusion gain (+0.006), so before trusting it the agent checked the hold-out pool 0 and that no ranking code reads the answers.
  - *Questioning its own procedure.* The weight sweep around the optimum showed that, unlike in #5, assignment prefers different fusion weights, so the agent switched to a joint grid instead of reporting the sequentially tuned setting.
  - *The zsh trap again.* The first sweep printed nothing because `--weights $w` is one argument in zsh (the same mistake as in #5). It was caught because the output was empty, rerun with `${=w}`, and the trap is now noted in the README.

