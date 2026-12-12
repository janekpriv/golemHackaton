# Find the Function

Code search: given an English description, rank Python functions so the one it describes comes first.

## Data

**Query**:
The original docstring of one function, used as a natural-language search request.
_Avoid_: question, prompt, description

**Candidate**:
One Python function with docstring and comments removed, competing to match queries in its pool.
_Avoid_: document, snippet, code sample

**Pool**:
A closed set of 1000 queries and 1000 candidates in which every query has exactly one gold candidate, and every candidate is the gold of exactly one query.
_Avoid_: batch, split, shard

**Gold candidate**:
The single candidate whose docstring a query originally was.
_Avoid_: answer, label, target, positive

**Anonymised code**:
Code in the form used in dev and test: parameters, assigned and loop variables, and plain names in a parameter list renamed `arg_0`, `arg_1`, … (never after a dot; `with`/`except`/comprehension names kept), then the function's own name replaced by `Func` as a raw substring, also inside other words and strings (`loaded` → `Funced`). Exact rules in `METHOD.md` §2.
_Avoid_: obfuscated, masked

**Training pair**:
A query and its function from `train`, with real names intact.

## Ranking

**Ranker**:
A component that assigns every candidate in a pool a relevance score for one query.
_Avoid_: model, retriever, scorer

**Fusion**:
Combining the scores or rankings of several rankers into one ranking per query.
_Avoid_: ensemble, blending

**Pool assignment**:
Rescoring that uses the one-to-one structure of a pool, judging all queries of the pool jointly instead of each in isolation.
_Avoid_: matching, Hungarian trick, pooling (in dense rankers that means turning token embeddings into one vector)

**Submission**:
A CSV with up to 100 ranked candidates per query, from the query's own pool.
