"""Seam 2: pool assignment on hand-built score matrices."""
import numpy as np

from codesearch.assign import assign_pool
from codesearch.scores import ScoreMatrix


def top1(m: ScoreMatrix) -> dict[str, str]:
    return {q: m.candidate_ids[j] for q, j in zip(m.query_ids, m.scores.argmax(axis=1))}


# qa and qb both prefer ca. qa is sure of it; qb has a close runner-up, cb.
SHARED_TOP1 = ScoreMatrix(
    np.array([[0.90, 0.10, 0.00],
              [0.80, 0.75, 0.00],
              [0.00, 0.10, 0.90]]),
    query_ids=["qa", "qb", "qc"], candidate_ids=["ca", "cb", "cc"])


def test_sinkhorn_moves_the_query_with_a_clear_runner_up_off_the_shared_top1():
    assert top1(SHARED_TOP1) == {"qa": "ca", "qb": "ca", "qc": "cc"}

    out = assign_pool(SHARED_TOP1, temperature=0.1, iterations=50)

    assert top1(out) == {"qa": "ca", "qb": "cb", "qc": "cc"}


def test_shape_and_id_order_are_preserved_and_input_is_untouched():
    m = ScoreMatrix(np.array([[3.0, 1.0, 2.0, 0.0],
                              [0.0, 2.0, 1.0, 3.0],
                              [1.0, 0.0, 3.0, 2.0],
                              [2.0, 3.0, 0.0, 1.0]]),
                    query_ids=["q9", "q2", "q7", "q1"], candidate_ids=["c5", "c0", "c8", "c3"])
    before = m.scores.copy()

    out = assign_pool(m, temperature=0.5, iterations=10)

    assert out.scores.shape == (4, 4)
    assert out.query_ids == ["q9", "q2", "q7", "q1"]
    assert out.candidate_ids == ["c5", "c0", "c8", "c3"]
    np.testing.assert_array_equal(m.scores, before)
    # A matrix that is already a clean permutation keeps every query's top-1.
    assert top1(out) == top1(m)


# The best one-to-one matching is qa-cb, qb-ca, qc-cc (total 2.5), but with no Sinkhorn
# iterations qa and qb still share ca as their top-1.
HUNGARIAN_CASE = ScoreMatrix(
    np.array([[0.90, 0.80, 0.00],
              [0.85, 0.20, 0.00],
              [0.00, 0.00, 0.80]]),
    query_ids=["qa", "qb", "qc"], candidate_ids=["ca", "cb", "cc"])


def test_hungarian_option_puts_the_assigned_candidate_at_rank_1():
    plain = assign_pool(HUNGARIAN_CASE, temperature=1.0, iterations=0)
    assert top1(plain)["qa"] == "ca"

    out = assign_pool(HUNGARIAN_CASE, temperature=1.0, iterations=0, hungarian_top1=True)

    assert top1(out) == {"qa": "cb", "qb": "ca", "qc": "cc"}
    # Below rank 1 the Sinkhorn order is kept.
    for i in range(3):
        rest = [j for j in np.argsort(-plain.scores[i]) if plain.candidate_ids[j] != top1(out)[out.query_ids[i]]]
        assert list(np.argsort(-out.scores[i])[1:]) == rest
