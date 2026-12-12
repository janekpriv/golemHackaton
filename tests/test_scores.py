"""Seam 2: the score-matrix interface and its per-ranker, per-split cache."""
import numpy as np

from codesearch.bm25 import BM25Ranker
from codesearch.data import Pool, Split
from codesearch.scores import ScoreMatrix, cached_scores

POOL = Pool(pool=0, query_ids=["qa", "qb"], queries=["open file", "close socket"],
            candidate_ids=["c2", "c1", "c3"],
            codes=["def Func(arg_0):\n    arg_0.socket.close()",
                   "def Func(arg_0):\n    return open(arg_0).file",
                   "def Func():\n    pass"])


def split(name):
    return Split(name, {0: POOL}, answers_path=None, candidates_path=None)


class CountingRanker:
    def __init__(self, name):
        self.name, self.calls = name, 0

    def score_pool(self, pool):
        self.calls += 1
        return ScoreMatrix(np.full((len(pool.query_ids), len(pool.candidate_ids)), float(self.calls)),
                           pool.query_ids, pool.candidate_ids)


def test_bm25_matrix_keeps_shape_and_id_order():
    m = BM25Ranker().score_pool(POOL)
    assert m.scores.shape == (2, 3)
    assert m.query_ids == ["qa", "qb"] and m.candidate_ids == ["c2", "c1", "c3"]
    assert m.scores[0].argmax() == 1 and m.scores[1].argmax() == 0


def test_second_run_reads_the_cache_instead_of_rescoring(tmp_path):
    ranker = CountingRanker("fake")
    first = cached_scores(ranker, split("dev"), tmp_path)
    second = cached_scores(ranker, split("dev"), tmp_path)
    assert ranker.calls == 1
    np.testing.assert_array_equal(first[0].scores, second[0].scores)
    assert second[0].candidate_ids == POOL.candidate_ids


def test_cache_is_separate_per_ranker_and_split(tmp_path):
    a, b = CountingRanker("a"), CountingRanker("b")
    cached_scores(a, split("dev"), tmp_path)
    cached_scores(a, split("test"), tmp_path)
    cached_scores(b, split("dev"), tmp_path)
    assert (a.calls, b.calls) == (2, 1)
