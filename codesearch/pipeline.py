"""One command from `data/` to a validated submission, with dev metrics.

    uv run python -m codesearch.pipeline              # dev + test
    uv run python -m codesearch.pipeline --split dev
    uv run python -m codesearch.pipeline --ranker dense --model microsoft/unixcoder-base
    uv run python -m codesearch.pipeline --split dev --assign    # Sinkhorn, tuned on BM25: T=2, 10 iterations
"""
import argparse
import csv
import tempfile
from functools import partial
from pathlib import Path
from typing import Callable

from codesearch.assign import assign_pool
from codesearch.bm25 import BM25Ranker
from codesearch.data import Split, load_split
from codesearch.scores import Ranker, ScoreMatrix, cached_scores
from codesearch.submission import rank_top_k, write_submission
from evaluate import score

REPO = Path(__file__).resolve().parents[1]


def evaluate_per_pool(split: Split, submission_path: Path) -> dict[str | int, dict]:
    """Overall and per-pool metrics, all computed by the provided `evaluate.score()`."""
    assert split.answers_path is not None, f"{split.name} has no answers"
    metrics: dict[str | int, dict] = {"overall": score(str(split.answers_path), str(submission_path), str(split.candidates_path))}
    with open(split.answers_path, newline="") as f:
        answers = list(csv.DictReader(f))
    with open(submission_path, newline="") as f:
        sub = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as tmp:
        for p, pool in split.pools.items():
            qids = set(pool.query_ids)
            a_path, s_path = Path(tmp) / f"answers_{p}.csv", Path(tmp) / f"sub_{p}.csv"
            for path, rows, fields in ((a_path, answers, ["query_id", "candidate_id", "pool"]),
                                       (s_path, sub, ["query_id", "candidate_id", "rank"])):
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(r for r in rows if r["query_id"] in qids)
            metrics[p] = score(str(a_path), str(s_path), str(split.candidates_path))
    return metrics


def run(split_name: str, data_dir: Path, out_path: Path, cache_dir: Path | None,
        ranker: Ranker | None = None, refresh: bool = False,
        rescore: Callable[[ScoreMatrix], ScoreMatrix] | None = None) -> dict[str | int, dict] | None:
    """Rank a split (BM25 by default), optionally rescore each pool (e.g. pool assignment),
    write a validated submission, and return metrics if gold is available."""
    split = load_split(data_dir, split_name)
    matrices = cached_scores(ranker or BM25Ranker(), split, cache_dir, refresh=refresh)
    if rescore:
        matrices = {p: rescore(m) for p, m in matrices.items()}
    write_submission(rank_top_k(matrices), split, out_path)
    return evaluate_per_pool(split, out_path) if split.answers_path else None


def build_ranker(args: argparse.Namespace) -> Ranker:
    if args.ranker == "bm25":
        return BM25Ranker(k1=args.k1, b=args.b)
    from codesearch.dense import DenseRanker, HFEncoder  # torch is only imported when needed
    return DenseRanker(HFEncoder(args.model, device=args.device, batch_size=args.batch_size),
                       input_mode=args.dense_input)


def build_rescore(args: argparse.Namespace) -> Callable[[ScoreMatrix], ScoreMatrix] | None:
    if not args.assign:
        return None
    return partial(assign_pool, temperature=args.assign_temperature,
                   iterations=args.assign_iterations, hungarian_top1=args.assign_hungarian)


def format_metrics(metrics: dict) -> str:
    lines = [f"{'pool':>8}  {'MRR@100':>8}  {'R@1':>7}  {'R@10':>7}  queries"]
    for key, m in metrics.items():
        lines.append(f"{key!s:>8}  {m['MRR@100']:8.4f}  {m['Recall@1']:7.4f}  {m['Recall@10']:7.4f}  {m['queries']}")
    return "\n".join(lines)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", choices=["dev", "test"], default=["dev", "test"])
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--out-dir", type=Path, default=REPO / "submissions")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "cache")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--ranker", choices=["bm25", "dense"], default="bm25")
    ap.add_argument("--k1", type=float, default=1.2, help="BM25")
    ap.add_argument("--b", type=float, default=0.75, help="BM25")
    ap.add_argument("--model", default="codesage/codesage-small-v2", help="dense: hub id or local path")
    ap.add_argument("--device", default=None, help="dense: cuda / mps / cpu (default: best available)")
    ap.add_argument("--batch-size", type=int, default=64, help="dense")
    ap.add_argument("--dense-input", choices=["split", "raw"], default="split",
                    help="dense: identifier-split text (default) or the raw text")
    ap.add_argument("--assign", action="store_true",
                    help="pool assignment: Sinkhorn-normalise each pool's score matrix")
    ap.add_argument("--assign-temperature", type=float, default=2.0,
                    help="pool assignment (tuned for BM25; re-tune for other rankers)")
    ap.add_argument("--assign-iterations", type=int, default=10, help="pool assignment")
    ap.add_argument("--assign-hungarian", action="store_true",
                    help="pool assignment: put the Hungarian-assigned candidate at rank 1")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ranker, rescore = build_ranker(args), build_rescore(args)
    for split in args.split:
        out = args.out_dir / f"submission_{split}.csv"
        metrics = run(split, args.data_dir, out, None if args.no_cache else args.cache_dir, ranker,
                      rescore=rescore)
        print(f"[{split}] wrote {out}")
        if metrics:
            print(format_metrics(metrics))


if __name__ == "__main__":
    main()
