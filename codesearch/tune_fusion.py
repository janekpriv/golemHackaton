"""Tune fusion weights and normalisation on dev pools 1-2 and check the choice on pools 3-4.

    uv run python -m codesearch.tune_fusion --ranker bm25 dense --model codesage/codesage-small-v2 --dense-input raw

Weights sweep the simplex in `--step` increments (they sum to 1; only ratios matter after
normalisation). Grid metrics come from numpy over the gold mapping, like `tune_assign`; rerun the
chosen setting through `codesearch.pipeline --split dev ...` for the official `evaluate.py` scores.
"""
import argparse
import itertools
import json
from functools import partial

from codesearch.fuse import NORMS, fuse
from codesearch.pipeline import build_rankers, score_split
from codesearch.tune_assign import CHECK_POOLS, TUNE_POOLS, load_dev, pool_metrics


def simplex(n: int, step: float) -> list[tuple[float, ...]]:
    """All weight vectors of length n with entries in multiples of `step` that sum to 1."""
    k = round(1 / step)
    return [tuple(i / k for i in c) for c in itertools.product(range(k + 1), repeat=n) if sum(c) == k]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=float, default=0.05)
    own, rest = ap.parse_known_args(argv)
    args, split, gold = load_dev(rest)
    if len(args.ranker) < 2:
        ap.error("fusion needs at least two --ranker values")
    rankers = build_rankers(args)
    cache_dir = None if args.no_cache else args.cache_dir

    def fused_metrics(pools, weights, norm):
        matrices = score_split(split, rankers, cache_dir, fusion=partial(fuse, weights=weights, norm=norm))
        return pool_metrics(matrices, gold, pools)

    for ranker in rankers:
        alone = score_split(split, [ranker], cache_dir)
        print(f"{ranker.name} alone: tune {pool_metrics(alone, gold, TUNE_POOLS)}  "
              f"check {pool_metrics(alone, gold, CHECK_POOLS)}")
    results = []
    for norm, weights in itertools.product(NORMS, simplex(len(rankers), own.step)):
        tune = fused_metrics(TUNE_POOLS, weights, norm)
        results.append(({"weights": list(weights), "norm": norm}, tune))
        print(f"{norm:<7} w={weights}  tune MRR {tune['MRR@100']:.4f}  R@1 {tune['Recall@1']:.4f}")
    for norm in NORMS:
        best, tune = max((x for x in results if x[0]["norm"] == norm), key=lambda x: x[1]["MRR@100"])
        print(json.dumps({"best": best, "tune": tune, "check": fused_metrics(CHECK_POOLS, best["weights"], norm)}))


if __name__ == "__main__":
    main()
