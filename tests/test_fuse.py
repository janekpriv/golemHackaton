"""Seam 2: fusion on hand-built score matrices."""
import numpy as np
import pytest

from codesearch.fuse import fuse
from codesearch.scores import ScoreMatrix

QIDS, CIDS = ["q9", "q2", "q7"], ["c5", "c0", "c8", "c3"]

# Lexical-like scale (0..~20) and a cosine-like scale (-1..1) that disagree on every query.
LEXICAL = ScoreMatrix(np.array([[12.0, 3.0, 0.0, 7.0],
                                [0.0, 18.0, 4.0, 4.5],
                                [2.0, 1.0, 9.0, 0.5]]), QIDS, CIDS)
COSINE = ScoreMatrix(np.array([[0.10, 0.80, 0.30, -0.20],
                               [0.70, 0.20, 0.10, 0.90],
                               [0.40, 0.60, -0.10, 0.20]]), QIDS, CIDS)


def order(m: ScoreMatrix) -> list[list[str]]:
    return [[m.candidate_ids[j] for j in np.argsort(-row, kind="stable")] for row in m.scores]


@pytest.mark.parametrize("norm", ["zscore", "minmax"])
def test_full_weight_on_one_ranker_reproduces_its_ordering(norm):
    assert order(fuse([LEXICAL, COSINE], [1.0, 0.0], norm)) == order(LEXICAL)
    assert order(fuse([LEXICAL, COSINE], [0.0, 1.0], norm)) == order(COSINE)


def test_shape_and_id_order_are_preserved_and_inputs_are_untouched():
    before = LEXICAL.scores.copy(), COSINE.scores.copy()

    out = fuse([LEXICAL, COSINE], [0.3, 0.7], "zscore")

    assert out.scores.shape == (3, 4)
    assert out.query_ids == QIDS and out.candidate_ids == CIDS
    np.testing.assert_array_equal(LEXICAL.scores, before[0])
    np.testing.assert_array_equal(COSINE.scores, before[1])


def test_equal_minmax_weights_give_an_order_neither_ranker_has():
    # q9 by hand: lexical min-max [1, .25, 0, .583], cosine min-max [.3, 1, .4, 0]
    # -> 0.5 each: c5 .65, c0 .625, c3 .292, c8 .2
    out = fuse([LEXICAL, COSINE], [0.5, 0.5], "minmax")

    assert order(out)[0] == ["c5", "c0", "c3", "c8"]
    assert order(LEXICAL)[0] == ["c5", "c3", "c0", "c8"] and order(COSINE)[0] == ["c0", "c8", "c5", "c3"]


def test_matrices_with_different_candidate_order_are_rejected():
    shuffled = ScoreMatrix(COSINE.scores, QIDS, ["c0", "c5", "c8", "c3"])
    with pytest.raises(ValueError, match="same query and candidate ids"):
        fuse([LEXICAL, shuffled], [0.5, 0.5])
