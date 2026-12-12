"""Dense ranker: a bi-encoder embeds queries and candidates, and scores are cosine similarities.

The encoder is pluggable: `HFEncoder` wraps a Hugging Face model (hub id or local path), runs on
CUDA when available (then MPS, then CPU), and loads from the local cache first so runs are offline
once a model has been downloaded.
"""
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from codesearch.data import Pool
from codesearch.scores import ScoreMatrix, source_hash
from codesearch.text import tokenize

QUERY_MAX_LEN = 128
CODE_MAX_LEN = 256

InputMode = Literal["split", "raw"]


class Encoder(Protocol):
    name: str

    def encode(self, texts: list[str], max_length: int) -> np.ndarray: ...


def identifier_split(text: str) -> str:
    """The text every ranker sees: identifiers split into lowercase words, placeholders dropped."""
    return " ".join(tokenize(text))


_SOURCE_HASH = source_hash("dense.py", "text.py")


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class DenseRanker:
    def __init__(self, encoder: Encoder, query_max_len: int = QUERY_MAX_LEN,
                 code_max_len: int = CODE_MAX_LEN, input_mode: InputMode = "split"):
        self.encoder, self.input_mode = encoder, input_mode
        self.query_max_len, self.code_max_len = query_max_len, code_max_len
        self.name = f"dense_{encoder.name}_{input_mode}_q{query_max_len}_c{code_max_len}_{_SOURCE_HASH}"
        self.encode_seconds = 0.0  # wall-clock time spent encoding, for the bake-off

    def _prep(self, texts: list[str]) -> list[str]:
        return [identifier_split(t) for t in texts] if self.input_mode == "split" else list(texts)

    def score_pool(self, pool: Pool) -> ScoreMatrix:
        start = time.perf_counter()
        q = self.encoder.encode(self._prep(pool.queries), self.query_max_len)
        c = self.encoder.encode(self._prep(pool.codes), self.code_max_len)
        self.encode_seconds += time.perf_counter() - start
        scores = _l2_normalise(np.asarray(q, dtype=np.float64)) @ _l2_normalise(np.asarray(c, dtype=np.float64)).T
        return ScoreMatrix(scores, list(pool.query_ids), list(pool.candidate_ids))


# --- Hugging Face encoder -------------------------------------------------------------------------

@dataclass(frozen=True)
class Recipe:
    pooling: Literal["mean", "model"] = "mean"  # "model": the forward pass returns the embedding
    trust_remote_code: bool = False
    text_prefix: str = ""  # prepended to every text before tokenising (special tokens are recognised)
    add_eos_token: bool = False
    special_tokens: tuple[str, ...] = ()  # in-vocab tokens the tokenizer must not split


# Embedding recipes from each model card. Unknown ids and local paths (fine-tuned copies) use mean pooling.
RECIPES: dict[str, Recipe] = {
    # UniXcoder's encoder-only mode: <s><encoder-only></s> text </s>
    "microsoft/unixcoder-base": Recipe(pooling="mean", text_prefix="<encoder-only></s>",
                                        special_tokens=("<encoder-only>",)),
    "Salesforce/codet5p-110m-embedding": Recipe(pooling="model", trust_remote_code=True),
    "jinaai/jina-embeddings-v2-base-code": Recipe(pooling="mean", trust_remote_code=True),
    "codesage/codesage-small-v2": Recipe(pooling="mean", trust_remote_code=True, add_eos_token=True),
}


def pick_device(preferred: str | None = None) -> str:
    import torch
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _model_tag(model: str) -> str:
    """Cache-safe name; for a local directory, also fingerprint its files so retraining invalidates the cache."""
    tag = model.replace("\\", "/").rstrip("/").replace("/", "__").replace(":", "")
    path = Path(model)
    if path.is_dir():
        stats = sorted((p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in path.iterdir() if p.is_file())
        tag = f"{path.name}_{hashlib.sha1(repr(stats).encode()).hexdigest()[:8]}"
    return tag


def _from_pretrained(cls, model: str, **kwargs):
    """Local cache first (offline), then the hub."""
    try:
        return cls.from_pretrained(model, local_files_only=True, **kwargs)
    except (OSError, AttributeError):  # transformers 4.57 raises AttributeError on uncached remote-code models
        return cls.from_pretrained(model, **kwargs)


def _resolve_recipe(model: str) -> Recipe:
    """Look up a hub id's recipe, or infer it from `config.json` for a local fine-tuned checkpoint."""
    if model in RECIPES:
        return RECIPES[model]
    cfg_path = Path(model) / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base = cfg.get("_name_or_path", "")
        if base in RECIPES:
            return RECIPES[base]
        archs = cfg.get("architectures") or []
        if "CodeT5pEmbeddingModel" in archs:
            return RECIPES["Salesforce/codet5p-110m-embedding"]
        if "CodeSageModel" in archs:
            return RECIPES["codesage/codesage-small-v2"]
        if cfg.get("auto_map"):
            return Recipe(trust_remote_code=True)
    return Recipe()


class HFEncoder:
    def __init__(self, model: str, device: str | None = None, batch_size: int = 64):
        self.model_name = model
        self.recipe = _resolve_recipe(model)
        self.device_pref, self.batch_size = device, batch_size
        self.name = _model_tag(model)
        self._model = self._tokenizer = None
        self.device = ""

    def load(self):
        """Load tokenizer and model once (also called lazily by `encode`)."""
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer, modeling_utils, pytorch_utils
            if not hasattr(modeling_utils, "Conv1D") and hasattr(pytorch_utils, "Conv1D"):
                modeling_utils.Conv1D = pytorch_utils.Conv1D  # needed by codesage remote code on transformers >=4.50
            trust = self.recipe.trust_remote_code
            self.device = pick_device(self.device_pref)
            tok_kwargs = {"add_eos_token": True} if self.recipe.add_eos_token else {}
            self._tokenizer = _from_pretrained(AutoTokenizer, self.model_name, trust_remote_code=trust, **tok_kwargs)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            if self.recipe.special_tokens:
                vocab_size = len(self._tokenizer)
                self._tokenizer.add_tokens(list(self.recipe.special_tokens), special_tokens=True)
                assert len(self._tokenizer) == vocab_size, "special tokens must already be in the vocab"
            self._model = _from_pretrained(AutoModel, self.model_name, trust_remote_code=trust).to(self.device).eval()
        return self._tokenizer, self._model

    def embed_batch(self, texts: list[str], max_length: int):
        """Tokenise, forward and pool one batch as a float32 tensor on `self.device` (differentiable)."""
        tokenizer, model = self.load()
        enc = tokenizer([self.recipe.text_prefix + t for t in texts], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt").to(self.device)
        return self._pool(model(**enc), enc["attention_mask"]).float()

    def encode(self, texts: list[str], max_length: int) -> np.ndarray:
        import torch
        self.load()
        order = np.argsort([-len(t) for t in texts], kind="stable")  # similar lengths share a batch
        out: list[np.ndarray] = [np.empty(0)] * len(texts)
        use_amp = self.device.startswith("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            for start in range(0, len(texts), self.batch_size):
                idx = order[start:start + self.batch_size]
                emb = self.embed_batch([texts[i] for i in idx], max_length).cpu().numpy()
                for i, e in zip(idx, emb):
                    out[i] = e
        return np.stack(out)

    def _pool(self, output, mask):
        if self.recipe.pooling == "model":
            return output if not isinstance(output, tuple) else output[0]
        hidden = output[0]
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
