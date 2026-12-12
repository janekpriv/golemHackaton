"""Text normalisation shared by queries and candidates, for every ranker."""
import re

# Anonymisation placeholders carry no meaning, so they are dropped before splitting.
# Underscore counts as a separator, so `self._Func(` and `_arg_1` are caught too.
_PLACEHOLDER = re.compile(r"(?<![A-Za-z0-9])(?:Func|arg_\d+)(?![A-Za-z0-9])")
# Acronym before a capitalised word, capitalised/lowercase word, trailing acronym, digit run.
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Split identifiers (camelCase, snake_case, digits) into lowercase words."""
    return [w.lower() for w in _WORD.findall(_PLACEHOLDER.sub(" ", text))]
