"""The single place that knows the data file formats."""
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pool:
    pool: int
    query_ids: list[str]
    queries: list[str]
    candidate_ids: list[str]
    codes: list[str]


@dataclass(frozen=True)
class Split:
    name: str
    pools: dict[int, Pool]
    answers_path: Path | None  # None when gold is hidden (test)
    candidates_path: Path

    @property
    def pool_of_query(self) -> dict[str, int]:
        return {q: p.pool for p in self.pools.values() for q in p.query_ids}

    @property
    def pool_of_candidate(self) -> dict[str, int]:
        return {c: p.pool for p in self.pools.values() for c in p.candidate_ids}


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(data_dir: Path, split: str) -> Split:
    """Load `{split}_queries.jsonl` and `{split}_candidates.jsonl`, grouped by pool in file order."""
    data_dir = Path(data_dir)
    queries = defaultdict(list)
    for r in _read_jsonl(data_dir / f"{split}_queries.jsonl"):
        queries[r["pool"]].append(r)
    cands = defaultdict(list)
    cand_path = data_dir / f"{split}_candidates.jsonl"
    for r in _read_jsonl(cand_path):
        cands[r["pool"]].append(r)
    pools = {
        p: Pool(
            pool=p,
            query_ids=[r["query_id"] for r in queries[p]],
            queries=[r["query"] for r in queries[p]],
            candidate_ids=[r["candidate_id"] for r in cands[p]],
            codes=[r["code"] for r in cands[p]],
        )
        for p in sorted(set(queries) | set(cands))
    }
    answers = data_dir / f"{split}_answers.csv"
    return Split(split, pools, answers if answers.exists() else None, cand_path)


@dataclass(frozen=True)
class TrainingPair:
    id: str
    query: str
    code: str


def load_train(path: Path) -> list[TrainingPair]:
    """Training pairs from `train.jsonl.gz`, in file order, real names intact."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [TrainingPair(str(r["id"]), r["query"], r["code"]) for r in rows]
