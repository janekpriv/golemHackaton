"""Pool assignment: rescore a pool's matrix using its one-to-one structure.

Every candidate in a pool is the gold of exactly one query, so the true query x candidate
matrix is a permutation. Sinkhorn normalisation of exp(score / temperature) pushes the
matrix towards a doubly stochastic one: a candidate that another query claims more
strongly loses mass, and the runner-ups of the losing query rise. This exploits dataset
structure, not semantics; report it separately from ranker gains.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from codesearch.scores import ScoreMatrix


def assign_pool(m: ScoreMatrix, temperature: float = 2.0, iterations: int = 10,
                hungarian_top1: bool = False) -> ScoreMatrix:
    """Same ids and shape as `m`; scores are log Sinkhorn-normalised probabilities.
    Defaults are tuned for BM25 on dev pools 1-2 (METHOD.md §4); re-tune T for other score scales.

    `hungarian_top1` moves each query's candidate in the best one-to-one assignment
    (`linear_sum_assignment` on the Sinkhorn scores) to rank 1 and keeps the rest in order.
    """
    log_p = m.scores.astype(np.float64) / temperature
    for _ in range(iterations):
        log_p = log_p - logsumexp(log_p, axis=1, keepdims=True)  # each query sums to 1
        log_p = log_p - logsumexp(log_p, axis=0, keepdims=True)  # each candidate sums to 1
    if hungarian_top1:
        rows, cols = linear_sum_assignment(log_p, maximize=True)
        log_p[rows, cols] = log_p.max(axis=1)[rows] + 1.0
    return ScoreMatrix(log_p, list(m.query_ids), list(m.candidate_ids))
