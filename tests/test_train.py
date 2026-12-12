"""Seam 1 & Seam 2 tests for dense ranker fine-tuning using a tiny local Hugging Face model (no download)."""
import gzip
import json
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from codesearch.dense import DenseRanker, HFEncoder
from codesearch.pipeline import run
from codesearch.train import TrainConfig, train
from test_pipeline import POOLS, make_split


def make_tiny_model(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "download", "video", "url", "xml", "config", "file", "mean", "numbers",
        "email", "user", "resize", "image", "thumbnail", "database", "connection",
        "plot", "histogram", "size", "bytes", "tokenize", "words", "close", "socket",
        "def", "func", "arg", "return", "open", "fetch", "parse", "sum", "len",
    ]
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizer(str(path / "vocab.txt")).save_pretrained(path)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32)
    BertModel(cfg).save_pretrained(path)
    return path


def make_prepared_train(path: Path) -> Path:
    rows = []
    idx = 0
    for pairs in POOLS.values():
        for query, code in pairs:
            rows.append({
                "id": str(idx),
                "query": query,
                "code": code,
                "query_text": query.lower(),
                "code_text": code.lower(),
            })
            idx += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


@pytest.fixture
def train_env(tmp_path):
    base = make_tiny_model(tmp_path / "base")
    train_path = make_prepared_train(tmp_path / "train_prepared.jsonl.gz")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_split(data_dir, "dev", with_answers=True)
    make_split(data_dir, "test", with_answers=False)
    return base, train_path, data_dir


def test_train_produces_checkpoint_that_plugs_into_pipeline(tmp_path, train_env):
    base, train_path, data_dir = train_env
    out_dir = tmp_path / "finetuned"

    log = train(TrainConfig(
        base_model=str(base),
        train_path=train_path,
        data_dir=data_dir,
        out_dir=out_dir,
        input_mode="raw",
        max_pairs=10,
        epochs=1,
        batch_size=4,
        micro_batch_size=2,
        eval_every=2,
        seed=0,
        device="cpu",
    ))

    assert (out_dir / "config.json").is_file()
    log_path = out_dir / "train_log.json"
    assert log_path.is_file()
    saved_log = json.loads(log_path.read_text(encoding="utf-8"))
    assert saved_log["hyperparameters"]["seed"] == 0
    assert saved_log["hyperparameters"]["batch_size"] == 4
    assert saved_log["hyperparameters"]["num_train_pairs"] == 10
    assert len(saved_log["evals"]) >= 2  # step 0 baseline + at least one post-training eval
    assert saved_log["best"]["MRR@100"] == max(e["MRR@100"] for e in saved_log["evals"])
    assert log["best"]["MRR@100"] == saved_log["best"]["MRR@100"]

    # Seam 1: saved checkpoint plugs into DenseRanker + pipeline for both dev and test.
    ranker = DenseRanker(HFEncoder(str(out_dir), device="cpu", batch_size=4), input_mode="raw")
    dev_metrics = run("dev", data_dir=data_dir, out_path=tmp_path / "submission_dev.csv",
                      cache_dir=tmp_path / "cache", rankers=ranker)
    assert dev_metrics is not None
    assert dev_metrics["overall"]["MRR@100"] >= 0.0
    run("test", data_dir=data_dir, out_path=tmp_path / "submission_test.csv",
        cache_dir=tmp_path / "cache", rankers=ranker)
    assert (tmp_path / "submission_test.csv").is_file()


def test_train_falls_back_batch_size_on_oom(tmp_path, train_env, monkeypatch):
    base, train_path, data_dir = train_env

    # Simulate GPU OOM at the model boundary whenever a forward batch exceeds 2 items during training.
    orig_forward = BertModel.forward

    def oom_on_large_train_batch(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if self.training and input_ids is not None and input_ids.shape[0] > 2:
            raise torch.OutOfMemoryError("simulated OOM")
        return orig_forward(self, *args, **kwargs)

    monkeypatch.setattr(BertModel, "forward", oom_on_large_train_batch)

    log = train(TrainConfig(
        base_model=str(base),
        train_path=train_path,
        data_dir=data_dir,
        out_dir=tmp_path / "oom_out",
        max_pairs=8,
        epochs=1,
        batch_size=4,
        micro_batch_size=4,
        eval_every=10,
        seed=0,
        device="cpu",
    ))

    assert log["oom_fallbacks"]
    assert log["oom_fallbacks"][0]["old_batch_size"] == 4
    assert log["oom_fallbacks"][0]["new_batch_size"] == 2
    assert log["total_steps"] == 4  # 8 pairs / batch size 2


def test_train_reraises_oom_below_min_batch_size(tmp_path, train_env, monkeypatch):
    base, train_path, data_dir = train_env
    orig_forward = BertModel.forward

    def always_oom_in_train(self, *args, **kwargs):
        if self.training:
            raise torch.OutOfMemoryError("persistent OOM")
        return orig_forward(self, *args, **kwargs)

    monkeypatch.setattr(BertModel, "forward", always_oom_in_train)

    with pytest.raises(torch.OutOfMemoryError):
        train(TrainConfig(
            base_model=str(base), train_path=train_path, data_dir=data_dir,
            out_dir=tmp_path / "oom_fail", max_pairs=4, epochs=1,
            batch_size=2, micro_batch_size=1, seed=0, device="cpu",
        ))


def test_train_respects_wall_clock_cap_and_fixed_seed(tmp_path, train_env):
    base, train_path, data_dir = train_env

    capped = train(TrainConfig(
        base_model=str(base), train_path=train_path, data_dir=data_dir,
        out_dir=tmp_path / "capped", max_pairs=8, epochs=2, batch_size=4,
        micro_batch_size=2, max_minutes=0.0, seed=0, device="cpu",
    ))
    assert capped["stopped_early_wall_clock"] is True
    assert capped["total_steps"] == 0
    assert (tmp_path / "capped" / "config.json").is_file()

    # Same seed + split mode produces identical dev MRR trajectory and respects max_pairs.
    cfg_a = TrainConfig(base_model=str(base), train_path=train_path, data_dir=data_dir,
                        out_dir=tmp_path / "run_a", input_mode="split", max_pairs=6, epochs=1,
                        batch_size=2, micro_batch_size=2, eval_every=3, seed=7, device="cpu")
    cfg_b = TrainConfig(base_model=str(base), train_path=train_path, data_dir=data_dir,
                        out_dir=tmp_path / "run_b", input_mode="split", max_pairs=6, epochs=1,
                        batch_size=2, micro_batch_size=2, eval_every=3, seed=7, device="cpu")
    log_a, log_b = train(cfg_a), train(cfg_b)
    assert log_a["hyperparameters"]["num_train_pairs"] == 6
    assert [e["MRR@100"] for e in log_a["evals"]] == [e["MRR@100"] for e in log_b["evals"]]
