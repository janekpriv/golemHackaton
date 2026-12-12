"""Prepared training set: every training pair anonymised like dev/test and identifier-split.

    uv run python -m codesearch.prepare_train                 # -> cache/train_prepared.jsonl.gz
    uv run python -m codesearch.prepare_train --show 5        # also print train vs dev side by side

Rows are shuffled with a fixed seed, so the first N rows are a reproducible random subset.
Each row: `id`, `query`, `code` (anonymised), `query_text` and `code_text` (identifier-split, as every ranker sees them).
"""
import argparse
import ast
import gzip
import json
import random
import re
import warnings
from pathlib import Path

from codesearch.anonymise import UnreadableCode, anonymise
from codesearch.data import load_split, load_train
from codesearch.text import tokenize

REPO = Path(__file__).resolve().parents[1]
_PARAM = re.compile(r"arg_\d+|Func\w*")  # a parameter named like the function stays `Func`, as in dev
_HEADER = re.compile(r"\s*(async\s+)?def\s+Func\s*\(")


def _parse(code: str) -> ast.Module | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # invalid escapes in old code
        try:
            return ast.parse(code)
        except SyntaxError:
            return None


def prepare(train_path: Path, out_path: Path, seed: int = 0) -> dict:
    """Write the prepared set and return a report (counts, skip rate, consistency checks)."""
    rows, skipped, fallback, header_ok, params_ok, out_parses = [], [], 0, 0, 0, 0
    for pair in load_train(train_path):
        try:
            code = anonymise(pair.code)
        except UnreadableCode as e:
            skipped.append({"id": pair.id, "error": str(e)[:120]})
            continue
        fallback += _parse(pair.code) is None
        header_ok += bool(_HEADER.match(code))
        out = _parse(code)  # None when the substring `Func` broke the code (`wait` -> `aFunc`), as in dev
        if out is not None:
            out_parses += 1
            a = out.body[0].args  # type: ignore[attr-defined]
            params = [p.arg for p in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if p]
            params_ok += all(_PARAM.fullmatch(p) for p in params)
        rows.append({"id": pair.id, "query": pair.query, "code": code,
                     "query_text": " ".join(tokenize(pair.query)), "code_text": " ".join(tokenize(code))})
    random.Random(seed).shuffle(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:  # mtime=0: byte-identical reruns
        for r in rows:
            gz.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    total = len(rows) + len(skipped)
    return {
        "total": total,
        "converted": len(rows),
        "via_fallback": fallback,
        "skipped": len(skipped),
        "skip_rate": len(skipped) / total,
        "header_is_def_Func": header_ok / len(rows),
        "output_parses": out_parses / len(rows),
        "all_params_arg_N": params_ok / out_parses,
        "seed": seed,
        "skipped_examples": skipped[:10],
    }


def side_by_side(out_path: Path, data_dir: Path, n: int, seed: int = 0) -> str:
    """n prepared training functions next to n random dev candidates, for eyeballing consistency."""
    with gzip.open(out_path, "rt", encoding="utf-8") as f:
        train = [json.loads(next(f))["code"] for _ in range(n)]
    dev = [c for p in load_split(data_dir, "dev").pools.values() for c in p.codes]
    dev = random.Random(seed).sample(dev, n)
    bar = "-" * 60
    return "\n".join(f"{bar}\nTRAIN\n{t}\n{bar}\nDEV\n{d}\n" for t, d in zip(train, dev))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, default=REPO / "cache" / "train_prepared.jsonl.gz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=0, help="print N train vs dev functions side by side")
    args = ap.parse_args(argv)
    report = prepare(args.data_dir / "train.jsonl.gz", args.out, args.seed)
    args.out.with_suffix("").with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "skipped_examples"}, indent=2))
    print(f"wrote {args.out}")
    if args.show:
        print(side_by_side(args.out, args.data_dir, args.show, args.seed))


if __name__ == "__main__":
    main()
