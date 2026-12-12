"""Tune pool assignment on dev pools 1-2 and check the choice on pools 3-4.

    uv run python -m codesearch.tune_assign                    # BM25 (default k1/b)
    uv run python -m codesearch.tune_assign --ranker dense --model codesage/codesage-small-v2 --dense-input raw
    uv run python -m codesearch.tune_assign --ranker bm25 dense --dense-input raw --weights 0.3 0.7   # fused

Grid metrics are computed in numpy from the gold mapping for speed; rerun the chosen setting
through `codesearch.pipeline --split dev --assign ...` to get the official `evaluate.py` scores.
"""
import argparse
import csv
import itertools
import json

import numpy as np

from codesearch.assign import assign_pool
from codesearch.data import Split, load_split
from codesearch.pipeline import build_fusion, build_rankers, parse_args as pipeline_args, score_split
from codesearch.scores import ScoreMatrix

TUNE_POOLS, CHECK_POOLS = (1, 2), (3, 4)


def load_dev(pipeline_argv: list[str]) -> tuple[argparse.Namespace, Split, dict[str, str]]:
    """Pipeline flags (forced to the dev split), the dev split, and its gold mapping query -> candidate."""
    args = pipeline_args(pipeline_argv + ["--split", "dev"])
    split = load_split(args.data_dir, "dev")
    assert split.answers_path is not None
    with open(split.answers_path, newline="") as f:
        gold = {r["query_id"]: r["candidate_id"] for r in csv.DictReader(f)}
    return args, split, gold


def gold_ranks(m: ScoreMatrix, gold: dict[str, str]) -> np.ndarray:
    """1-based rank of each query's gold candidate, ties broken by candidate order like `rank_top_k`."""
    col = {c: j for j, c in enumerate(m.candidate_ids)}
    g = np.array([col[gold[q]] for q in m.query_ids])
    gs = m.scores[np.arange(len(g)), g][:, None]
    j = np.arange(m.scores.shape[1])[None, :]
    return 1 + ((m.scores > gs) | ((m.scores == gs) & (j < g[:, None]))).sum(axis=1)


def metrics(ranks: np.ndarray) -> dict[str, float]:
    return {"MRR@100": float(np.where(ranks <= 100, 1.0 / ranks, 0.0).mean()),
            "Recall@1": float((ranks == 1).mean()), "Recall@10": float((ranks <= 10).mean())}


def pool_metrics(matrices: dict[int, ScoreMatrix], gold: dict[str, str], pools, **kw) -> dict[str, float]:
    """Metrics over `pools`; with no keyword arguments, the ranker's scores without assignment."""
    assigned = bool(kw)
    ranks = [gold_ranks(assign_pool(matrices[p], **kw) if assigned else matrices[p], gold) for p in pools]
    return metrics(np.concatenate(ranks))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temperatures", type=float, nargs="+",
                    default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    ap.add_argument("--iterations", type=int, nargs="+", default=[1, 3, 10, 30, 100])
    own, rest = ap.parse_known_args(argv)
    args, split, gold = load_dev(rest)
    rankers = build_rankers(args)
    matrices = score_split(split, rankers, None if args.no_cache else args.cache_dir, fusion=build_fusion(args))

    base = {name: pool_metrics(matrices, gold, pools) for name, pools in (("tune", TUNE_POOLS), ("check", CHECK_POOLS))}
    print(f"{'+'.join(r.name for r in rankers)}  no assignment: tune {base['tune']}  check {base['check']}")
    results = []
    for t, it, hung in itertools.product(own.temperatures, own.iterations, (False, True)):
        r = pool_metrics(matrices, gold, TUNE_POOLS, temperature=t, iterations=it, hungarian_top1=hung)
        results.append(({"temperature": t, "iterations": it, "hungarian_top1": hung}, r))
        print(f"T={t:<6} it={it:<4} hung={hung!s:<5}  tune MRR {r['MRR@100']:.4f}  R@1 {r['Recall@1']:.4f}")
    for hung in (False, True):
        best, r = max((x for x in results if x[0]["hungarian_top1"] == hung), key=lambda x: x[1]["MRR@100"])
        check = pool_metrics(matrices, gold, CHECK_POOLS, **best)
        print(json.dumps({"best": best, "tune": r, "check": check, "check_baseline": base["check"]}))


if __name__ == "__main__":
    main()
