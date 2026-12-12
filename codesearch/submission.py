"""Turn per-pool score matrices into a submission CSV, validating the rules before writing."""
import csv
from pathlib import Path

import numpy as np

from codesearch.data import Split
from codesearch.scores import ScoreMatrix

TOP_K = 100


class InvalidSubmission(ValueError):
    pass


def rank_top_k(matrices: dict[int, ScoreMatrix], k: int = TOP_K) -> dict[str, list[str]]:
    """query_id -> candidate ids, best first. Ties keep candidate file order."""
    ranking = {}
    for m in matrices.values():
        order = np.argsort(-m.scores, axis=1, kind="stable")[:, :k]
        for qid, row in zip(m.query_ids, order):
            ranking[qid] = [m.candidate_ids[j] for j in row]
    return ranking


def validate(ranking: dict[str, list[str]], split: Split) -> None:
    pool_of_query, pool_of_cand = split.pool_of_query, split.pool_of_candidate
    missing = set(pool_of_query) - set(ranking)
    if missing:
        raise InvalidSubmission(f"{len(missing)} queries have no ranking, e.g. {sorted(missing)[:5]}")
    for qid, cids in ranking.items():
        if qid not in pool_of_query:
            raise InvalidSubmission(f"unknown query {qid}")
        if not 1 <= len(cids) <= TOP_K:
            raise InvalidSubmission(f"query {qid} has {len(cids)} rows, need 1..{TOP_K}")
        if len(set(cids)) != len(cids):
            raise InvalidSubmission(f"query {qid} lists a candidate twice")
        foreign = [c for c in cids if pool_of_cand.get(c) != pool_of_query[qid]]
        if foreign:
            raise InvalidSubmission(f"query {qid} ranks candidates outside its pool: {foreign[:5]}")


def write_submission(ranking: dict[str, list[str]], split: Split, path: Path) -> None:
    validate(ranking, split)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "candidate_id", "rank"])
        for qid in split.pool_of_query:  # stable, file order
            for r, cid in enumerate(ranking[qid], start=1):
                w.writerow([qid, cid, r])
