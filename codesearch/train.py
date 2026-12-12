"""Fine-tune a dense bi-encoder ranker with contrastive InfoNCE and in-batch negatives.

    uv run python -m codesearch.train
    uv run python -m codesearch.train --base-model codesage/codesage-small-v2 --dense-input raw

Reads the prepared anonymised training set (`cache/train_prepared.jsonl.gz`), never trains on dev,
evaluates periodically on the full dev split, keeps the checkpoint with the best dev MRR@100, and
writes `train_log.json` alongside the saved weights.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from codesearch.data import Split, load_split
from codesearch.dense import CODE_MAX_LEN, QUERY_MAX_LEN, DenseRanker, HFEncoder, InputMode
from codesearch.pipeline import REPO
from codesearch.tune_assign import gold_ranks, metrics as rank_metrics

MIN_BATCH_SIZE = 2  # InfoNCE needs at least one in-batch negative


@dataclass
class TrainConfig:
    base_model: str = "codesage/codesage-small-v2"
    train_path: Path = REPO / "cache" / "train_prepared.jsonl.gz"
    data_dir: Path = REPO / "data"
    out_dir: Path = REPO / "models" / "codesage-small-v2-ft"
    input_mode: InputMode = "raw"
    max_pairs: int = 60_000
    epochs: int = 2
    batch_size: int = 64
    micro_batch_size: int = 8  # GradCache chunk size: exact in-batch negatives over batch_size in <4 GB VRAM
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    temperature: float = 0.05
    query_max_len: int = QUERY_MAX_LEN
    code_max_len: int = CODE_MAX_LEN
    eval_every: int = 500
    eval_batch_size: int = 64
    max_minutes: float = 60.0
    seed: int = 0
    device: str | None = None


def load_prepared_pairs(path: Path, max_pairs: int | None, input_mode: InputMode) -> list[tuple[str, str]]:
    """Read up to `max_pairs` (query, code) pairs from `train_prepared.jsonl.gz`.

    The prepared file is pre-shuffled with seed 0, so its first N rows form a reproducible subset.
    """
    q_key, c_key = ("query", "code") if input_mode == "raw" else ("query_text", "code_text")
    pairs: list[tuple[str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pairs.append((row[q_key], row[c_key]))
            if max_pairs is not None and len(pairs) >= max_pairs:
                break
    if len(pairs) < MIN_BATCH_SIZE:
        raise ValueError(f"need at least {MIN_BATCH_SIZE} training pairs in {path}, found {len(pairs)}")
    return pairs


def infonce_loss(q_emb: torch.Tensor, c_emb: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """Symmetric in-batch-negatives InfoNCE over L2-normalised query and code embeddings."""
    q = F.normalize(q_emb.float(), dim=-1)
    c = F.normalize(c_emb.float(), dim=-1)
    logits = (q @ c.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_gold(split: Split) -> dict[str, str]:
    assert split.answers_path is not None, f"{split.name} split has no answers file"
    with open(split.answers_path, newline="", encoding="utf-8") as f:
        return {r["query_id"]: r["candidate_id"] for r in csv.DictReader(f)}


def _portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def evaluate_dev(encoder: HFEncoder, dev_split: Split, gold: dict[str, str], config: TrainConfig) -> dict[str, Any]:
    """Full-dev MRR@100 / R@1 / R@10 overall and per pool, using the live in-memory model."""
    _, model = encoder.load()
    was_training = model.training
    model.eval()
    try:
        ranker = DenseRanker(encoder, query_max_len=config.query_max_len,
                             code_max_len=config.code_max_len, input_mode=config.input_mode)
        per_pool: dict[str, dict[str, float]] = {}
        all_ranks: list[np.ndarray] = []
        for p, pool in dev_split.pools.items():
            ranks = gold_ranks(ranker.score_pool(pool), gold)
            per_pool[str(p)] = {k: round(v, 4) for k, v in rank_metrics(ranks).items()}
            all_ranks.append(ranks)
        overall = rank_metrics(np.concatenate(all_ranks))
        return {
            "MRR@100": round(overall["MRR@100"], 4),
            "Recall@1": round(overall["Recall@1"], 4),
            "Recall@10": round(overall["Recall@10"], 4),
            "per_pool_MRR": {p: m["MRR@100"] for p, m in per_pool.items()},
            "eval_seconds": round(ranker.encode_seconds, 1),
        }
    finally:
        if was_training:
            model.train()


def _empty_device_cache(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


RngState = tuple[torch.Tensor, torch.Tensor | None]


def _capture_rng(device: str) -> RngState:
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.startswith("cuda") else None)


def _restore_rng(state: RngState, device: str) -> None:
    torch.set_rng_state(state[0])
    if state[1] is not None and device.startswith("cuda"):
        torch.cuda.set_rng_state(state[1], device)


def _gradcache_forward_side(
    encoder: HFEncoder, texts: list[str], max_len: int, chunk_size: int, use_amp: bool,
) -> tuple[torch.Tensor, list[tuple[list[str], RngState]]]:
    """Encode one side (queries or codes) in no-grad chunks, saving RNG state per chunk for exact replay."""
    embs: list[torch.Tensor] = []
    chunks: list[tuple[list[str], RngState]] = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for i in range(0, len(texts), chunk_size):
            slice_texts = texts[i:i + chunk_size]
            chunks.append((slice_texts, _capture_rng(encoder.device)))
            embs.append(encoder.embed_batch(slice_texts, max_len))
    return torch.cat(embs, dim=0).detach().requires_grad_(True), chunks


def _gradcache_backward_side(
    encoder: HFEncoder,
    chunks: list[tuple[list[str], RngState]],
    grad: torch.Tensor,
    max_len: int,
    use_amp: bool,
    scaler: torch.amp.GradScaler,
) -> None:
    """Replay each chunk with grad and accumulate `dL/dtheta` using the cached embedding gradients."""
    offset = 0
    for slice_texts, rng in chunks:
        _restore_rng(rng, encoder.device)
        end = offset + len(slice_texts)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            emb = encoder.embed_batch(slice_texts, max_len)
            surrogate = (emb * grad[offset:end]).sum()
        scaler.scale(surrogate).backward()
        offset = end


def _train_step_gradcache(
    encoder: HFEncoder,
    batch: list[tuple[str, str]],
    chunk_size: int,
    config: TrainConfig,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> float:
    """One exact InfoNCE step over `batch`, using GradCache chunks when `chunk_size < len(batch)`."""
    _, model = encoder.load()
    use_amp = encoder.device.startswith("cuda")

    # Sort pairs by code length so each chunk has minimal padding waste; diagonal alignment is preserved.
    ordered = sorted(batch, key=lambda pair: len(pair[1]))
    queries = [q for q, _ in ordered]
    codes = [c for _, c in ordered]
    step_chunk = max(1, min(chunk_size, len(ordered)))

    optimizer.zero_grad(set_to_none=True)

    if step_chunk >= len(ordered):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            q_emb = encoder.embed_batch(queries, config.query_max_len)
            c_emb = encoder.embed_batch(codes, config.code_max_len)
            loss = infonce_loss(q_emb, c_emb, config.temperature)
        scaler.scale(loss).backward()
    else:
        q_all, q_chunks = _gradcache_forward_side(encoder, queries, config.query_max_len, step_chunk, use_amp)
        c_all, c_chunks = _gradcache_forward_side(encoder, codes, config.code_max_len, step_chunk, use_amp)
        loss = infonce_loss(q_all, c_all, config.temperature)
        loss.backward()
        assert q_all.grad is not None and c_all.grad is not None
        _gradcache_backward_side(encoder, q_chunks, q_all.grad.detach(), config.query_max_len, use_amp, scaler)
        _gradcache_backward_side(encoder, c_chunks, c_all.grad.detach(), config.code_max_len, use_amp, scaler)

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach().cpu().item())


def _save_checkpoint(encoder: HFEncoder, out_dir: Path) -> None:
    tokenizer, model = encoder.load()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


def _write_log(log: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


def _cosine_lr(base_lr: float, pairs_seen: int, total_pairs: int, warmup_ratio: float) -> float:
    """Pair-count-based linear warmup + cosine decay, invariant to mid-run OOM batch-size halving."""
    warmup_pairs = int(total_pairs * warmup_ratio)
    if warmup_pairs > 0 and pairs_seen < warmup_pairs:
        return base_lr * float(pairs_seen) / float(warmup_pairs)
    progress = min(1.0, (pairs_seen - warmup_pairs) / max(1, total_pairs - warmup_pairs))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(config: TrainConfig) -> dict[str, Any]:
    """Fine-tune the base dense encoder on prepared training pairs and save the best dev checkpoint."""
    _set_seed(config.seed)
    t_start = time.monotonic()
    deadline = t_start + config.max_minutes * 60.0

    pairs = load_prepared_pairs(config.train_path, config.max_pairs, config.input_mode)
    dev_split = load_split(config.data_dir, "dev")
    gold = _load_gold(dev_split)

    encoder = HFEncoder(config.base_model, device=config.device, batch_size=config.eval_batch_size)
    _, model = encoder.load()
    device = encoder.device

    batch_size = max(MIN_BATCH_SIZE, config.batch_size)
    micro_batch_size = max(1, min(config.micro_batch_size, batch_size))
    total_pairs = max(1, len(pairs) * config.epochs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    hp = asdict(config)
    hp["train_path"] = _portable_path(config.train_path)
    hp["data_dir"] = _portable_path(config.data_dir)
    hp["out_dir"] = _portable_path(config.out_dir)
    hp["device"] = device
    hp["num_train_pairs"] = len(pairs)

    log: dict[str, Any] = {
        "hyperparameters": hp,
        "oom_fallbacks": [],
        "evals": [],
        "best": None,
        "stopped_early_wall_clock": False,
        "total_steps": 0,
        "elapsed_seconds": 0.0,
    }

    best_mrr = -1.0
    last_eval_step = -1

    def maybe_eval(step: int, epoch: int, avg_loss: float | None = None) -> None:
        nonlocal best_mrr, last_eval_step
        if step == last_eval_step:
            return
        last_eval_step = step
        ev = evaluate_dev(encoder, dev_split, gold, config)
        ev["step"] = step
        ev["epoch"] = epoch
        ev["elapsed_seconds"] = round(time.monotonic() - t_start, 1)
        if avg_loss is not None:
            ev["train_loss"] = round(avg_loss, 4)
        log["evals"].append(ev)
        improved = ev["MRR@100"] > best_mrr
        if improved:
            best_mrr = ev["MRR@100"]
            log["best"] = dict(ev)
            _save_checkpoint(encoder, config.out_dir)
        _write_log(log, config.out_dir)
        marker = " *BEST*" if improved else ""
        print(f"[eval step={step} epoch={epoch}] dev MRR@100={ev['MRR@100']:.4f} "
              f"R@1={ev['Recall@1']:.4f} R@10={ev['Recall@10']:.4f} "
              f"({ev['elapsed_seconds']}s){marker}", flush=True)

    # Step 0 zero-shot baseline on dev
    maybe_eval(step=0, epoch=0)

    model.train()
    global_step = 0
    pairs_seen = 0
    loss_window: list[float] = []
    stopped = False

    for epoch in range(1, config.epochs + 1):
        rng = random.Random(config.seed + epoch)
        order = list(range(len(pairs)))
        rng.shuffle(order)

        pos = 0
        while pos < len(order):
            if time.monotonic() >= deadline:
                stopped = True
                log["stopped_early_wall_clock"] = True
                print(f"[stop] reached {config.max_minutes} min wall-clock cap at step {global_step}", flush=True)
                break

            batch_idx = order[pos:pos + batch_size]
            if len(batch_idx) < MIN_BATCH_SIZE:
                break  # skip trailing singleton batch (no in-batch negatives)
            batch = [pairs[i] for i in batch_idx]

            lr_now = _cosine_lr(config.lr, pairs_seen + len(batch), total_pairs, config.warmup_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr_now

            try:
                loss_val = _train_step_gradcache(encoder, batch, micro_batch_size, config, optimizer, scaler)
            except torch.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                _empty_device_cache(device)
                new_bs = max(MIN_BATCH_SIZE, batch_size // 2)
                new_micro = max(1, min(micro_batch_size // 2 if micro_batch_size > 1 else 1, new_bs))
                if new_bs < batch_size or new_micro < micro_batch_size:
                    event = {"step": global_step, "old_batch_size": batch_size, "new_batch_size": new_bs,
                             "old_micro_batch_size": micro_batch_size, "new_micro_batch_size": new_micro}
                    log["oom_fallbacks"].append(event)
                    print(f"[oom] step={global_step}: batch_size {batch_size}->{new_bs} "
                          f"(micro {micro_batch_size}->{new_micro})", flush=True)
                    batch_size, micro_batch_size = new_bs, new_micro
                    continue
                raise

            global_step += 1
            pos += len(batch_idx)
            pairs_seen += len(batch_idx)
            loss_window.append(loss_val)

            last_avg = sum(loss_window) / len(loss_window)
            if global_step % 50 == 0:
                elapsed = time.monotonic() - t_start
                print(f"[train step={global_step} epoch={epoch}] loss={last_avg:.4f} lr={lr_now:.2e} "
                      f"bs={batch_size} ({elapsed:.0f}s)", flush=True)
                loss_window.clear()

            if config.eval_every > 0 and global_step % config.eval_every == 0:
                maybe_eval(step=global_step, epoch=epoch, avg_loss=last_avg)

        epoch_avg: float | None = sum(loss_window) / len(loss_window) if loss_window else None
        maybe_eval(step=global_step, epoch=epoch, avg_loss=epoch_avg)
        if stopped:
            break

    log["total_steps"] = global_step
    log["elapsed_seconds"] = round(time.monotonic() - t_start, 1)
    _write_log(log, config.out_dir)
    return log


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    d = TrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default=d.base_model)
    ap.add_argument("--train-path", type=Path, default=d.train_path)
    ap.add_argument("--data-dir", type=Path, default=d.data_dir)
    ap.add_argument("--out-dir", type=Path, default=d.out_dir)
    ap.add_argument("--dense-input", dest="input_mode", choices=["raw", "split"], default=d.input_mode)
    ap.add_argument("--max-pairs", type=int, default=d.max_pairs)
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--micro-batch-size", type=int, default=d.micro_batch_size)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--warmup-ratio", type=float, default=d.warmup_ratio)
    ap.add_argument("--temperature", type=float, default=d.temperature)
    ap.add_argument("--query-max-len", type=int, default=d.query_max_len)
    ap.add_argument("--code-max-len", type=int, default=d.code_max_len)
    ap.add_argument("--eval-every", type=int, default=d.eval_every)
    ap.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    ap.add_argument("--max-minutes", type=float, default=d.max_minutes)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--device", default=d.device)
    ns = ap.parse_args(argv)
    return TrainConfig(**vars(ns))


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    log = train(cfg)
    print(f"[done] best={log['best']} total_steps={log['total_steps']} elapsed={log['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
