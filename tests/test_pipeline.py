"""Seam 1: the whole pipeline on a tiny synthetic split (BM25 only, no model download)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from codesearch.pipeline import run

REPO = Path(__file__).resolve().parents[1]

# pool -> list of (query, gold candidate code). Each pair shares a few distinctive words.
POOLS = {
    0: [
        ("Download a video from the given url.", "def Func(arg_0):\n    return fetch_video(arg_0, download=True)"),
        ("Parse the XML config file.", "def Func(arg_0):\n    return xml.parse(open(arg_0)).config"),
        ("Compute the mean of a list of numbers.", "def Func(arg_0):\n    return sum(arg_0) / len(arg_0)  # mean"),
        ("Send an email message to the user.", "def Func(arg_0, arg_1):\n    smtp.sendEmail(arg_0.user, arg_1)"),
        ("Resize the image to a thumbnail.", "def Func(arg_0):\n    return arg_0.resizeImage(THUMBNAIL_SIZE)"),
    ],
    1: [
        ("Open a database connection.", "def Func(arg_0):\n    return Database(arg_0).openConnection()"),
        ("Plot the histogram.", "def Func(arg_0):\n    plotHistogram(arg_0)\n    plt.Func()"),
        ("Return the file size in bytes.", "def Func(arg_0):\n    return os.path.getsize(arg_0)  # file size bytes"),
        ("Tokenize the sentence into words.", "def Func(arg_0):\n    return arg_0.split_words(tokenize=True)"),
        ("Close the network socket.", "def Func(arg_0):\n    arg_0.socket.close()"),
    ],
}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_split(data_dir: Path, split: str, with_answers: bool):
    """Write a synthetic split; candidate order is reversed so gold is never at index == query index by luck."""
    queries, candidates, answers = [], [], []
    n = 0
    for pool, pairs in POOLS.items():
        ids = list(range(n, n + len(pairs)))
        for i, (q, code) in zip(ids, pairs):
            queries.append({"query_id": f"q{i}", "pool": pool, "query": q})
            answers.append({"query_id": f"q{i}", "candidate_id": f"c{i}", "pool": pool})
        for i, (_, code) in reversed(list(zip(ids, pairs))):
            candidates.append({"candidate_id": f"c{i}", "pool": pool, "code": code})
        n += len(pairs)
    _write_jsonl(data_dir / f"{split}_queries.jsonl", queries)
    _write_jsonl(data_dir / f"{split}_candidates.jsonl", candidates)
    if with_answers:
        with open(data_dir / f"{split}_answers.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["query_id", "candidate_id", "pool"])
            w.writeheader()
            w.writerows(answers)
    return queries, candidates


def read_submission(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return d


def test_test_split_submission_is_accepted_by_the_validator(data_dir, tmp_path):
    queries, candidates = make_split(data_dir, "test", with_answers=False)
    out = tmp_path / "submission_test.csv"

    run("test", data_dir=data_dir, out_path=out, cache_dir=tmp_path / "cache")

    result = subprocess.run(
        [sys.executable, str(REPO / "validate_submission.py"), str(out),
         str(data_dir / "test_queries.jsonl"), str(data_dir / "test_candidates.jsonl")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("VALID")

    rows = read_submission(out)
    pool_of_query = {q["query_id"]: q["pool"] for q in queries}
    pool_of_cand = {c["candidate_id"]: c["pool"] for c in candidates}
    assert {r["query_id"] for r in rows} == set(pool_of_query)
    assert all(pool_of_cand[r["candidate_id"]] == pool_of_query[r["query_id"]] for r in rows)
    per_query = {}
    for r in rows:
        per_query[r["query_id"]] = per_query.get(r["query_id"], 0) + 1
    assert max(per_query.values()) <= 100


def test_obvious_match_lands_at_rank_1(data_dir, tmp_path):
    make_split(data_dir, "test", with_answers=False)
    out = tmp_path / "submission_test.csv"

    run("test", data_dir=data_dir, out_path=out, cache_dir=tmp_path / "cache")

    top1 = {r["query_id"]: r["candidate_id"] for r in read_submission(out) if r["rank"] == "1"}
    assert top1["q0"] == "c0"  # "Download a video from the given url." -> fetch_video(..., download=True)


def test_dev_run_reports_overall_and_per_pool_metrics(data_dir, tmp_path):
    make_split(data_dir, "dev", with_answers=True)

    metrics = run("dev", data_dir=data_dir, out_path=tmp_path / "submission_dev.csv",
                  cache_dir=tmp_path / "cache")

    assert set(metrics) == {"overall", 0, 1}
    for m in metrics.values():
        assert set(m) >= {"MRR@100", "Recall@1", "Recall@10"}
    assert metrics["overall"]["MRR@100"] == pytest.approx(1.0)
    assert metrics[1]["queries"] == 5


def test_pool_assignment_flag_runs_end_to_end(data_dir, tmp_path):
    make_split(data_dir, "dev", with_answers=True)
    out = tmp_path / "submission_dev.csv"

    from codesearch.pipeline import main
    main(["--split", "dev", "--data-dir", str(data_dir), "--out-dir", str(tmp_path),
          "--cache-dir", str(tmp_path / "cache"),
          "--assign", "--assign-temperature", "0.5", "--assign-iterations", "10", "--assign-hungarian"])

    from evaluate import score
    rows = read_submission(out)
    assert {r["query_id"] for r in rows} == {f"q{i}" for i in range(10)}
    metrics = score(str(data_dir / "dev_answers.csv"), str(out), str(data_dir / "dev_candidates.jsonl"))
    assert metrics["MRR@100"] == pytest.approx(1.0)
