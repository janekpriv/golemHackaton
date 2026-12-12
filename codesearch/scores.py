"""The score-matrix interface: the hand-off point between rankers, fusion and pool assignment.

A ranker is any object with a `name` (unique per configuration, used as cache key) and
`score_pool(pool) -> ScoreMatrix`. Rows are queries, columns are candidates, higher is better.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from codesearch.data import Pool, Split


@dataclass(frozen=True)
class ScoreMatrix:
    scores: np.ndarray  # float, shape (len(query_ids), len(candidate_ids))
    query_ids: list[str]
    candidate_ids: list[str]

    def __post_init__(self):
        if self.scores.shape != (len(self.query_ids), len(self.candidate_ids)):
            raise ValueError(f"score shape {self.scores.shape} does not match ids "
                             f"({len(self.query_ids)}, {len(self.candidate_ids)})")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, scores=self.scores, query_ids=np.array(self.query_ids),
                 candidate_ids=np.array(self.candidate_ids))

    @classmethod
    def load(cls, path: Path) -> "ScoreMatrix":
        with np.load(path) as z:
            return cls(z["scores"], z["query_ids"].tolist(), z["candidate_ids"].tolist())


def source_hash(*filenames: str) -> str:
    """Short fingerprint of source files in this package, so cache keys invalidate on code edits."""
    pkg = Path(__file__).parent
    return hashlib.sha1(b"".join((pkg / f).read_bytes() for f in filenames)).hexdigest()[:8]


class Ranker(Protocol):
    name: str

    def score_pool(self, pool: Pool) -> ScoreMatrix: ...


def cached_scores(ranker: Ranker, split: Split, cache_dir: Path | None,
                  refresh: bool = False) -> dict[int, ScoreMatrix]:
    """Score every pool of a split, reusing `cache_dir/<ranker>/<split>/pool_<p>.npz` when present
    and its ids still match the split. `refresh` rescores and overwrites the cache."""
    out = {}
    for p, pool in split.pools.items():
        path = Path(cache_dir) / ranker.name / split.name / f"pool_{p}.npz" if cache_dir else None
        m = ScoreMatrix.load(path) if path and path.exists() and not refresh else None
        if m is None or m.query_ids != pool.query_ids or m.candidate_ids != pool.candidate_ids:
            m = ranker.score_pool(pool)
            if path:
                m.save(path)
        out[p] = m
    return out
