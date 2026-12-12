"""Fusion: combine several rankers' score matrices for one pool into one.

Each ranker's scores are normalised per query (row), so a BM25 score of 0..~50 and a cosine of
-1..1 become comparable, then summed with weights. Per-query normalisation is monotone, so a
ranker with all the weight keeps its exact ordering.
"""
from typing import Literal, Sequence

import numpy as np

from codesearch.scores import ScoreMatrix

Norm = Literal["zscore", "minmax"]
NORMS: tuple[Norm, ...] = ("zscore", "minmax")


def normalise(scores: np.ndarray, norm: Norm) -> np.ndarray:
    """Per-row normalisation; a constant row becomes all zeros."""
    s = scores.astype(np.float64)
    if norm == "zscore":
        centred = s - s.mean(axis=1, keepdims=True)
        return centred / np.maximum(s.std(axis=1, keepdims=True), 1e-12)
    if norm == "minmax":
        lo = s.min(axis=1, keepdims=True)
        return (s - lo) / np.maximum(s.max(axis=1, keepdims=True) - lo, 1e-12)
    raise ValueError(f"unknown normalisation {norm!r}, expected one of {NORMS}")


def fuse(matrices: Sequence[ScoreMatrix], weights: Sequence[float], norm: Norm = "zscore") -> ScoreMatrix:
    """Weighted sum of per-query normalised scores. All matrices must share query and candidate ids."""
    if not matrices or len(matrices) != len(weights):
        raise ValueError(f"need one weight per matrix, got {len(matrices)} matrices and {len(weights)} weights")
    first = matrices[0]
    for m in matrices[1:]:
        if m.query_ids != first.query_ids or m.candidate_ids != first.candidate_ids:
            raise ValueError("matrices to fuse must have the same query and candidate ids in the same order")
    total = sum(w * normalise(m.scores, norm) for m, w in zip(matrices, weights))
    return ScoreMatrix(np.asarray(total, dtype=np.float64), list(first.query_ids), list(first.candidate_ids))
