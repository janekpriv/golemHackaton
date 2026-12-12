"""BM25 ranker on sparse matrices, indexed per pool."""
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from codesearch.data import Pool
from codesearch.scores import ScoreMatrix
from codesearch.text import tokenize


def _count_matrix(token_lists: list[list[str]], vocab: dict[str, int]) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    for i, toks in enumerate(token_lists):
        for tok, n in Counter(t for t in toks if t in vocab).items():
            rows.append(i)
            cols.append(vocab[tok])
            vals.append(n)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(token_lists), len(vocab)), dtype=np.float64)


# Score-matrix cache key includes the scoring code, so editing tokenisation or BM25 invalidates it.
_SOURCE_HASH = hashlib.sha1(b"".join(
    (Path(__file__).parent / f).read_bytes() for f in ("bm25.py", "text.py"))).hexdigest()[:8]


class BM25Ranker:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.name = f"bm25_k1={k1}_b={b}_{_SOURCE_HASH}"

    def score_pool(self, pool: Pool) -> ScoreMatrix:
        cand_tokens = [tokenize(c) for c in pool.codes]
        vocab = {t: i for i, t in enumerate(sorted({t for toks in cand_tokens for t in toks}))}
        tf = _count_matrix(cand_tokens, vocab).tocoo()  # candidates x terms

        n_cands = len(cand_tokens)
        df = np.bincount(tf.col, minlength=len(vocab))
        idf = np.log1p((n_cands - df + 0.5) / (df + 0.5))
        cand_len = np.array([len(t) for t in cand_tokens], dtype=np.float64)
        norm = self.k1 * (1 - self.b + self.b * cand_len / max(cand_len.mean(), 1e-9))

        weights = idf[tf.col] * tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        cand_term = sparse.csr_matrix((weights, (tf.row, tf.col)), shape=tf.shape)

        query_term = _count_matrix([tokenize(q) for q in pool.queries], vocab)
        scores = (query_term @ cand_term.T).toarray()
        return ScoreMatrix(scores, list(pool.query_ids), list(pool.candidate_ids))
