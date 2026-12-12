"""Zero-shot bake-off: score pretrained code-embedding models on dev with the dense ranker.

    uv run python -m codesearch.bakeoff                       # the default model list
    uv run python -m codesearch.bakeoff --models microsoft/unixcoder-base --dense-input raw

For each model: dev MRR@100 / R@1 / R@10 (provided `evaluate.score()`), encoding time for the
5000 queries + 5000 candidates (model load excluded), device and parameter count. Each model's
dev submission goes to `submissions/submission_dev_<model>.csv`, its score matrices to the cache,
and the table to `cache/bakeoff_dev.json`.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

from codesearch.dense import DenseRanker, HFEncoder
from codesearch.pipeline import REPO, run

MODELS = [
    "microsoft/unixcoder-base",
    "Salesforce/codet5p-110m-embedding",
    "jinaai/jina-embeddings-v2-base-code",
    "codesage/codesage-small-v2",
]


def bake(model: str, args: argparse.Namespace) -> dict:
    encoder = HFEncoder(model, device=args.device, batch_size=args.batch_size)
    t0 = time.perf_counter()
    _, net = encoder.load()
    load_s = time.perf_counter() - t0
    ranker = DenseRanker(encoder, input_mode=args.dense_input)
    out = args.out_dir / f"submission_dev_{encoder.name}_{args.dense_input}.csv"
    metrics = run("dev", args.data_dir, out, args.cache_dir, ranker, refresh=True)
    assert metrics is not None
    m = metrics["overall"]
    return {"model": model, "input": args.dense_input, "MRR@100": m["MRR@100"], "R@1": m["Recall@1"],
            "R@10": m["Recall@10"], "encode_s": round(ranker.encode_seconds, 1), "load_s": round(load_s, 1),
            "device": encoder.device, "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6),
            "per_pool_MRR": {str(p): round(v["MRR@100"], 4) for p, v in metrics.items() if p != "overall"}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--out-dir", type=Path, default=REPO / "submissions")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "cache")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dense-input", choices=["split", "raw"], default="split")
    args = ap.parse_args(argv)

    results_path = args.cache_dir / "bakeoff_dev.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for model in args.models:
        print(f"== {model} ({args.dense_input})", flush=True)
        try:
            r = bake(model, args)
        except Exception:  # one broken model must not sink the whole bake-off
            traceback.print_exc()
            continue
        print(json.dumps(r), flush=True)
        results[f"{model}|{args.dense_input}"] = r
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2))

    print(f"\n| Model | Input | Dev MRR@100 | R@1 | R@10 | Encode s | Device | Params M |\n|---|---|---|---|---|---|---|---|")
    for r in sorted(results.values(), key=lambda r: -r["MRR@100"]):
        print(f"| {r['model']} | {r['input']} | {r['MRR@100']:.4f} | {r['R@1']:.4f} | {r['R@10']:.4f} "
              f"| {r['encode_s']} | {r['device']} | {r['params_M']} |")


if __name__ == "__main__":
    main()
