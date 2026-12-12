"""Turn a training function into anonymised code, the form dev and test candidates come in.

Rules, read off dev/test candidates rather than guessed:
- the function's own name becomes `Func` by raw substring replacement after the args are renamed,
  so also after a dot (`plt.Func(`), inside other identifiers (`loaded` -> `Funced`) and inside strings;
- parameters (also of nested defs), any other plain name in a parameter list (`x=enums.A`, `y: Type`)
  and assignment / for-loop targets become `arg_0`, `arg_1`, … numbered by first appearance, at every occurrence except after a dot (attributes keep their name);
- other bindings (`with … as f`, `except … as e`, comprehension variables, imports) keep their name.
Args are renamed on tokens, so strings, comments and whitespace keep them.
"""
import ast
import io
import keyword
import tokenize
import warnings

FUNC = "Func"


def _bindings(tree: ast.Module) -> tuple[str, set[str]]:
    """Own name and the set of names to rename, from a parsed function."""
    fn = tree.body[0]
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    names: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            names.update(p.arg for p in a.posonlyargs + a.args + a.kwonlyargs)
            names.update(p.arg for p in (a.vararg, a.kwarg) if p)
            # Dev renames every plain identifier in the parameter list, globals in defaults and annotations too.
            names.update(n.id for n in ast.walk(a) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    return fn.name, names


def _rename(code: str, own: str, names: set[str]) -> str:
    """Replace NAME tokens in place, numbering `names` by first appearance."""
    lines = code.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    numbering: dict[str, str] = {}
    edits = []  # (start, end, replacement)
    prev = None
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.NAME:
            after_dot = prev is not None and prev.type == tokenize.OP and prev.string == "."
            after_def = prev is not None and prev.string == "def"
            new = None
            if tok.string in names and not after_dot and not after_def:
                new = numbering.setdefault(tok.string, f"arg_{len(numbering)}")
            if tok.string == own:  # wins over a parameter of the same name, which still uses up its number
                new = FUNC
            if new:
                (r0, c0), (r1, c1) = tok.start, tok.end
                edits.append((offsets[r0 - 1] + c0, offsets[r1 - 1] + c1, new))
        if tok.type not in (tokenize.NL, tokenize.COMMENT):
            prev = tok
    out = code
    for start, end, new in reversed(edits):
        out = out[:start] + new + out[end:]
    # Dev then replaces the own name as a raw substring, after the args: `loaded` -> `Funced`,
    # inside strings too, and a function named `arg` ends up with `Func_0` parameters.
    return out.replace(own, FUNC)


_IGNORED_TOKENS = {tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT}
_ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", ">>=", "<<=", "&=", "|=", "^=", "@="}


def _bindings_without_ast(code: str) -> tuple[str, set[str]]:
    """Fallback for code `ast.parse` rejects (almost always Python 2): the same rules from tokens."""
    own = None
    names: set[str] = set()
    toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type not in _IGNORED_TOKENS]
    logical: list[list[tokenize.TokenInfo]] = [[]]
    for t in toks:
        if t.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            logical.append([])
        else:
            logical[-1].append(t)
    for line in filter(None, logical):
        s = [t.string for t in line]
        if "def" in s[:2]:
            i = s.index("def")
            own = own or s[i + 1]
            names.update(_params(line[i + 2:]))
        elif s[0] == "for" and "in" in s:
            names.update(_target_names(line[1:s.index("in")]))
        else:
            depth, start, last = 0, 0, None
            for i, t in enumerate(line):
                if t.string in ("(", "[", "{"):
                    depth += 1
                elif t.string in (")", "]", "}"):
                    depth -= 1
                elif depth == 0 and t.string == ":" and last is None:
                    start = i + 1  # one-line compound statement: `if x: y = 1`
                elif depth == 0 and t.type == tokenize.OP and t.string in _ASSIGN_OPS:
                    last = i
            if last is not None:
                names.update(_target_names(line[start:last]))
    if own is None:
        raise UnreadableCode("no def found")
    return own, names


def _params(header: list[tokenize.TokenInfo]) -> set[str]:
    """Every plain identifier in the parameter list (names, defaults), from the tokens after `def name`."""
    out, depth, prev = set(), 0, None
    for t in header:
        if t.string in ("(", "[", "{"):
            depth += 1
        elif t.string in (")", "]", "}"):
            depth -= 1
            if depth == 0:
                break
        elif t.type == tokenize.NAME and depth >= 1 and prev != "." and not keyword.iskeyword(t.string):
            out.add(t.string)
        prev = t.string
    return out


def _target_names(target: list[tokenize.TokenInfo]) -> set[str]:
    """Bare names bound by an assignment or for target (`a, (b, c)`), not attributes or subscripts."""
    out, square = set(), 0
    for i, t in enumerate(target):
        if t.string == "[":
            square += 1
        elif t.string == "]":
            square -= 1
        elif t.type == tokenize.NAME and square == 0:
            before = target[i - 1].string if i else None
            after = target[i + 1].string if i + 1 < len(target) else None
            if before != "." and after not in (".", "[", "(") and not keyword.iskeyword(t.string):
                out.add(t.string)
    return out


class UnreadableCode(ValueError):
    """Neither `ast` nor the tokenizer can read the function (e.g. mixed tabs and spaces)."""


def anonymise(code: str) -> str:
    """Anonymised code for one training function. Raises UnreadableCode if neither path can read it."""
    try:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)  # invalid escapes in old code
                tree = ast.parse(code)
            own, names = _bindings(tree)
        except SyntaxError:
            own, names = _bindings_without_ast(code)
        return _rename(code, own, names)
    except (SyntaxError, tokenize.TokenError) as e:
        raise UnreadableCode(f"{type(e).__name__}: {e}") from e
