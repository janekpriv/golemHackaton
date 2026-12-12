"""Dense ranker at Seam 2 (score matrix) and Seam 1 (pipeline), with a fake encoder so no model is downloaded."""
import json
import numpy as np
import pytest

from codesearch.data import Pool
from codesearch.dense import DenseRanker, HFEncoder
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
                  cache_dir=tmp_path / "cache", ranker=DenseRanker(WordCountEncoder()))

    assert metrics is not None
    assert metrics["overall"]["MRR@100"] == pytest.approx(1.0)


def test_raw_input_mode_passes_unsplit_text_while_split_drops_placeholders():
    seen: list[str] = []

    class RecordingEncoder:
        name = "rec"

        def encode(self, texts: list[str], max_length: int) -> np.ndarray:
            seen.extend(texts)
            return np.ones((len(texts), 2))

    pool = Pool(pool=0, query_ids=["q"], queries=["Read HTTPResponse"],
                candidate_ids=["c"], codes=["def Func(arg_0):\n    return arg_0.read()"])
    DenseRanker(RecordingEncoder(), input_mode="split").score_pool(pool)
    assert seen == ["read http response", "def return read"]

    seen.clear()
    DenseRanker(RecordingEncoder(), input_mode="raw").score_pool(pool)
    assert seen == ["Read HTTPResponse", "def Func(arg_0):\n    return arg_0.read()"]


def test_cli_flags_build_dense_ranker_for_local_model_path(tmp_path):
    ckpt = tmp_path / "finetuned_codesage"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({
        "_name_or_path": "codesage/codesage-small-v2",
        "auto_map": {"AutoModel": "modeling_codesage.CodeSageModel"},
    }))
    args = parse_args(["--ranker", "dense", "--model", str(ckpt), "--dense-input", "raw"])
    ranker = build_ranker(args)
    assert isinstance(ranker, DenseRanker)
    assert ranker.input_mode == "raw"
    assert isinstance(ranker.encoder, HFEncoder)
    assert ranker.encoder.model_name == str(ckpt)
    assert ranker.encoder.recipe.trust_remote_code is True
    assert ranker.encoder.recipe.add_eos_token is True

