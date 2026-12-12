"""Dense ranker at Seam 2 (score matrix) and Seam 1 (pipeline), with a fake encoder so no model is downloaded."""
import json
import numpy as np
import pytest

from codesearch.data import Pool
from codesearch.dense import DenseRanker
from codesearch.pipeline import build_ranker, parse_args, run
from test_pipeline import make_split

# Each word is one axis, so the fake embedding is a word-count vector.
AXES = ["socket", "file", "video", "url", "xml", "mean", "email", "image", "database",
        "histogram", "size", "words", "close", "open", "download", "parse", "config", "plot"]


class WordCountEncoder:
    """Stands in for a transformer: list of texts -> one (unnormalised) vector per text."""
    name = "wordcount"

    def encode(self, texts: list[str], max_length: int) -> np.ndarray:
        return np.array([[float(t.lower().count(w)) for w in AXES] for t in texts]) + 1e-3


POOL = Pool(pool=0, query_ids=["qa", "qb"], queries=["open file", "close socket"],
            candidate_ids=["c2", "c1", "c3"],
            codes=["def Func(arg_0):\n    arg_0.socket.close()",
                   "def Func(arg_0):\n    return openFile(arg_0)",
                   "def Func():\n    pass"])


def test_dense_matrix_keeps_shape_and_id_order():
    m = DenseRanker(WordCountEncoder()).score_pool(POOL)
    assert m.scores.shape == (2, 3)
    assert m.query_ids == ["qa", "qb"] and m.candidate_ids == ["c2", "c1", "c3"]
    assert m.scores[0].argmax() == 1 and m.scores[1].argmax() == 0


def test_dense_scores_are_cosine_not_dot_product():
    # c2 repeats "socket" many times: a raw dot product would prefer it for "socket file"; cosine prefers c1.
    pool = Pool(pool=0, query_ids=["q"], queries=["socket file"], candidate_ids=["c1", "c2"],
                codes=["socket_file()", "socket socket socket socket socket"])
    m = DenseRanker(WordCountEncoder()).score_pool(pool)
    assert m.scores[0].argmax() == 0
    assert m.scores.max() <= 1.0 + 1e-6


def test_dense_ranker_plugs_into_the_pipeline(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_split(data_dir, "dev", with_answers=True)

    metrics = run("dev", data_dir=data_dir, out_path=tmp_path / "submission_dev.csv",
                  cache_dir=tmp_path / "cache", rankers=DenseRanker(WordCountEncoder()))

    assert metrics is not None
    assert metrics["overall"]["MRR@100"] == pytest.approx(1.0)


def test_split_mode_matches_camel_case_while_raw_keeps_unsplit_tokens():
    class ExactTokenEncoder:
        """Counts whitespace-separated tokens, so camelCase only matches after identifier splitting."""
        name = "exact"

        def encode(self, texts: list[str], max_length: int) -> np.ndarray:
            vocab = ["http", "response", "open", "file", "HTTPResponse"]
            return np.array([[float(t.split().count(w)) for w in vocab] for t in texts]) + 1e-3

    pool = Pool(pool=0, query_ids=["q"], queries=["http response"],
                candidate_ids=["c_camel", "c_other"],
                codes=["def Func(arg_0):\n    return HTTPResponse", "def Func(arg_0):\n    return open file"])
    m_split = DenseRanker(ExactTokenEncoder(), input_mode="split").score_pool(pool)
    m_raw = DenseRanker(ExactTokenEncoder(), input_mode="raw").score_pool(pool)
    assert m_split.scores[0].argmax() == 0  # HTTPResponse -> "http response"
    assert m_raw.scores[0, 0] < m_split.scores[0, 0]  # raw keeps "HTTPResponse" unsplit


def test_cli_flags_select_dense_ranker_with_distinct_cache_keys(tmp_path):
    ckpt = tmp_path / "finetuned_model"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"_name_or_path": "codesage/codesage-small-v2"}))

    bm25 = build_ranker(parse_args([]))
    dense_split = build_ranker(parse_args(["--ranker", "dense", "--model", str(ckpt)]))
    dense_raw = build_ranker(parse_args(["--ranker", "dense", "--model", str(ckpt), "--dense-input", "raw"]))
    assert isinstance(dense_split, DenseRanker)
    assert len({bm25.name, dense_split.name, dense_raw.name}) == 3
    assert "finetuned_model" in dense_split.name


def test_fusing_bm25_with_full_weight_reproduces_the_bm25_submission(tmp_path):
    from functools import partial
    from codesearch.bm25 import BM25Ranker
    from codesearch.fuse import fuse
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_split(data_dir, "dev", with_answers=True)
    alone, fused = tmp_path / "alone.csv", tmp_path / "fused.csv"

    run("dev", data_dir=data_dir, out_path=alone, cache_dir=tmp_path / "cache", rankers=BM25Ranker())
    metrics = run("dev", data_dir=data_dir, out_path=fused, cache_dir=tmp_path / "cache",
                  rankers=[BM25Ranker(), DenseRanker(WordCountEncoder())],
                  fusion=partial(fuse, weights=[1.0, 0.0], norm="zscore"))

    assert fused.read_text() == alone.read_text()
    assert metrics is not None and metrics["overall"]["MRR@100"] == pytest.approx(1.0)


def test_cli_flags_select_the_rankers_to_fuse_and_their_weights(tmp_path):
    from codesearch.bm25 import BM25Ranker
    from codesearch.pipeline import build_fusion, build_rankers
    from codesearch.scores import ScoreMatrix
    args = parse_args(["--ranker", "bm25", "dense", "--weights", "1", "0", "--fusion-norm", "minmax"])

    rankers = build_rankers(args)
    assert [type(r) for r in rankers] == [BM25Ranker, DenseRanker]
    a = ScoreMatrix(np.array([[2.0, 1.0, 0.0]]), ["q"], ["x", "y", "z"])
    b = ScoreMatrix(np.array([[0.0, 1.0, 2.0]]), ["q"], ["x", "y", "z"])
    fusion = build_fusion(args)
    assert fusion is not None and fusion([a, b]).scores.argmax() == 0  # all weight on the first ranker
    assert build_fusion(parse_args([])) is None  # one ranker: its raw scores, no fusion

    with pytest.raises(SystemExit):
        parse_args(["--ranker", "bm25", "dense", "--weights", "1"])  # one weight per ranker


def test_ranker_spec_names_a_model_per_dense_ranker(tmp_path):
    from codesearch.pipeline import build_rankers
    a, b = tmp_path / "model_a", tmp_path / "model_b"
    for ckpt in (a, b):
        ckpt.mkdir()
        (ckpt / "config.json").write_text(json.dumps({"_name_or_path": "codesage/codesage-small-v2"}))

    args = parse_args(["--ranker", "bm25", f"dense:{a}", f"dense:{b}", "--weights", "0.2", "0.4", "0.4"])

    bm25, dense_a, dense_b = build_rankers(args)
    assert "model_a" in dense_a.name and "model_b" in dense_b.name


def test_bare_dense_ranker_uses_the_model_flag():
    args = parse_args(["--ranker", "bm25", "dense", "dense:other/model", "--model", "some/model"])
    assert args.ranker == ["bm25", "dense:some/model", "dense:other/model"]
    assert parse_args(["--ranker", "dense"]).ranker == ["dense:codesage/codesage-small-v2"]


@pytest.mark.parametrize("rankers", [
    ["dense:x/y", "dense:x/y"],
    ["dense", "dense:codesage/codesage-small-v2"],  # the same model, once through --model
    ["bm25", "bm25"],
])
def test_the_same_ranker_twice_is_rejected(rankers):
    with pytest.raises(SystemExit):
        parse_args(["--ranker", *rankers])


@pytest.mark.parametrize("spec", ["bm25:x", "dense:", "sparse"])
def test_malformed_ranker_specs_are_rejected(spec):
    with pytest.raises(SystemExit):
        parse_args(["--ranker", spec])
