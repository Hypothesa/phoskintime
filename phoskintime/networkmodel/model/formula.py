"""The formula language of the mechanism files and of the SBML model (owner decision Q3, 2026-12-19).

One recursive-descent parser reads both the templates of a mechanism file (rate laws, ``[[assignments]]``) and the
formulas the plan writes into the SBML model. It builds an exact syntax tree (``Node``); from the tree come

- ``to_text``: the order-preserving printer. Every operation keeps its operands, their order and its kind
  (``a - b`` stays a subtraction, ``a / b`` a division, a number keeps its literal), so the printed text means to
  libsbml exactly what the source meant: the same MathML, the same floating-point operations. The SBML model is
  written from this text; an emitted rate law is never simplified;
- ``to_sympy``: SymPy objects built with ``evaluate=False`` (no reordering, no folding), for analysis only
  (derivatives, positivity). SymPy has no subtraction or division node (``a - b`` is ``a + (-1)·b``), which is why the
  printer works from the tree and not from SymPy.

Nothing goes through ``sympify``, ``parse_expr`` or Python's ``eval``.

Grammar (precedence from low to high)::

    expr    := compare
    compare := add (("<" | "<=" | ">" | ">=" | "==" | "!=") add)?
    add     := mul (("+" | "-") mul)*
    mul     := unary (("*" | "/") unary)*
    unary   := ("-" | "+") unary | power
    power   := atom ("^" unary)?                 (right-associative: a^b^c = a^(b^c), -a^b = -(a^b))
    atom    := number [unit] | name | {placeholder} | name "(" args ")" | "(" expr ")"
    args    := arg ("," arg)*                    (sum/prod: set ["[" compare "]"] "," expr)

Functions: ``abs exp ln log10 sqrt pow min max piecewise lt leq gt geq eq neq and or not`` and the symbol ``time``;
in templates also ``sum``/``prod`` over an edge set and ``if_protein``. Named functions: the built-in
``hill(x, K, n) = x^n / (K^n + x^n)``, ``rep_hill(x, K, n) = K^n / (K^n + x^n)``, ``mm(x, K) = x / (K + x)``, and a
mechanism file's own ``[[functions]]`` (``id``, ``args``, ``formula``, ``doc``), each of which may call the built-in
ones and the functions above it (so no recursion) and read only its arguments. A named function a formula calls is
written into the SBML model as a ``functionDefinition`` (``lambda``); SymPy expands it. ``log`` is refused: SBML's ``log(x)`` is base
10 and the bound rules' ``log`` is natural, so the language has only ``ln`` and ``log10``.

Errors (``FormulaError``) give the position: the column and a caret under the formula.

Entry points: ``parse``, ``to_text``, ``to_sympy``, ``check`` (parse and print, for the SBML writer), ``same_math``,
``builtins`` / ``parse_functions`` / ``needed`` / ``lambda_text`` (the named functions).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

#: function -> (min arity, max arity or None)
FUNCTIONS = {"abs": (1, 1), "exp": (1, 1), "ln": (1, 1), "log10": (1, 1), "sqrt": (1, 1), "pow": (2, 2),
             "min": (1, None), "max": (1, None), "piecewise": (1, None), "lt": (2, 2), "leq": (2, 2), "gt": (2, 2),
             "geq": (2, 2), "eq": (2, 2), "neq": (2, 2), "and": (1, None), "or": (1, None), "not": (1, 1)}
#: functions of the templates only (expanded before the SBML model is written)
TEMPLATE_FUNCTIONS = {"if_protein": (2, 2)}
AGGREGATES = ("sum", "prod")
_REFUSED = {"log": "use ln (natural logarithm) or log10: SBML's log(x) is base 10, the bound rules' log natural"}
COMPARE = ("<=", ">=", "==", "!=", "<", ">")

_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<placeholder>\{[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?\})
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)
  | (?P<op><=|>=|==|!=|[-+*/^(),<>\[\]])
""", re.VERBOSE)


class FormulaError(ValueError):
    """A formula the language does not accept (the message gives the position)."""

    def __init__(self, message: str, text: str, pos: int, where: str = ""):
        self.text, self.pos, self.where = text, pos, where
        head = f"{where}: " if where else ""
        super().__init__(f"{head}{message} at column {pos + 1}\n    {text}\n    {' ' * pos}^")


# ---- the tree -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Num:
    text: str                       # the literal as written (libsbml keeps integer / real / e-notation apart)
    unit: str = ""                  # an SBML L3 unit after the number ("0.1 per_min"); not read by SymPy


@dataclass(frozen=True)
class Name:
    id: str
    placeholder: bool = False       # {name}: a template's placeholder


@dataclass(frozen=True)
class Unary:
    op: str                         # "-" or "+"
    arg: object


@dataclass(frozen=True)
class Binary:
    op: str                         # + - * / ^ and the comparisons
    left: object
    right: object


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple


@dataclass(frozen=True)
class Aggregate:
    kind: str                       # sum | prod
    set: str
    filter: object                  # a comparison, or None
    body: object


Node = Num | Name | Unary | Binary | Call | Aggregate


# ---- the parser -----------------------------------------------------------------------------------------------------
def _tokens(text: str, where: str):
    out, pos = [], 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            raise FormulaError(f"unexpected character {text[pos]!r}", text, pos, where)
        kind = m.lastgroup
        if kind != "ws":
            out.append((kind, m.group(), pos))
        pos = m.end()
    out.append(("end", "", len(text)))
    return out


class _Parser:
    def __init__(self, text: str, *, template: bool, names, where: str, functions=None, allow_time: bool = True):
        self.text, self.template, self.names, self.where = text, template, names, where
        self.functions = builtins() if functions is None else functions
        self.allow_time = allow_time
        self.toks, self.i = _tokens(text, where), 0

    def error(self, message: str, pos: int | None = None):
        raise FormulaError(message, self.text, self.toks[self.i][2] if pos is None else pos, self.where)

    def peek(self, value=None):
        kind, val, _ = self.toks[self.i]
        return val == value if value is not None else (kind, val)

    def take(self, value=None):
        tok = self.toks[self.i]
        if value is not None and tok[1] != value:
            self.error(f"expected {value!r}, found {tok[1]!r}" if tok[0] != "end" else f"expected {value!r} at the end")
        self.i += 1
        return tok

    def parse(self):
        if self.peek()[0] == "end":
            self.error("empty formula")
        node = self.compare()
        if self.peek()[0] != "end":
            self.error(f"unexpected {self.peek()[1]!r}")
        return node

    def compare(self):
        left = self.add()
        if self.peek()[1] in COMPARE and self.peek()[0] == "op":
            op = self.take()[1]
            right = self.add()
            if self.peek()[1] in COMPARE and self.peek()[0] == "op":
                self.error("comparisons do not chain; use and(...)")
            return Binary(op, left, right)
        return left

    def add(self):
        node = self.mul()
        while self.peek()[0] == "op" and self.peek()[1] in ("+", "-"):
            node = Binary(self.take()[1], node, self.mul())
        return node

    def mul(self):
        node = self.unary()
        while self.peek()[0] == "op" and self.peek()[1] in ("*", "/"):
            node = Binary(self.take()[1], node, self.unary())
        return node

    def unary(self):
        if self.peek()[0] == "op" and self.peek()[1] in ("-", "+"):
            op = self.take()[1]
            return Unary(op, self.unary())
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek()[0] == "op" and self.peek()[1] == "^":
            self.take()
            return Binary("^", base, self.unary())
        return base

    def atom(self):
        kind, val, pos = self.toks[self.i]
        if kind == "number":
            self.i += 1
            nxt = self.toks[self.i]
            if nxt[0] == "name" and not self.toks[self.i + 1][1] == "(" and "." not in nxt[1]:
                self.i += 1  # L3: a number followed by a name carries that unit (no implicit product)
                return Num(val, nxt[1])
            return Num(val)
        if kind == "placeholder":
            if not self.template:
                self.error(f"placeholder {val} outside a template")
            self.i += 1
            return Name(val[1:-1], placeholder=True)
        if kind == "name":
            self.i += 1
            if self.peek("("):
                return self.call(val, pos)
            if val in FUNCTIONS or val in TEMPLATE_FUNCTIONS or val in AGGREGATES or val in self.functions:
                self.error(f"{val} is a function: {val}(...)", pos)
            if self.names is not None and val not in self.names and not (val == "time" and self.allow_time):
                self.error(f"unknown name {val!r}" + ("" if self.allow_time or val != "time" else
                                                       " (a function reads only its arguments)"), pos)
            return Name(val)
        if val == "(":
            self.take("(")
            node = self.compare()
            self.take(")")
            return node
        if kind == "end":
            self.error("unexpected end of the formula")
        self.error(f"unexpected {val!r}")

    def call(self, name, pos):
        if name in _REFUSED:
            self.error(f"{name}(...) is not in the language: {_REFUSED[name]}", pos)
        if name in AGGREGATES:
            if not self.template:
                self.error(f"{name}(...) over an edge set exists only in templates", pos)
            self.take("(")
            kind, sset, spos = self.take()
            if kind != "name":
                self.error(f"{name}(...) needs an edge set first, found {sset!r}", spos)
            filt = None
            if self.peek("["):
                self.take("[")
                filt = self.compare()
                if not isinstance(filt, Binary) or filt.op not in COMPARE:
                    self.error("a set filter is a comparison, e.g. [w > 0]")
                self.take("]")
            self.take(",")
            body = self.compare()
            self.take(")")
            return Aggregate(name, sset, filt, body)
        named = {k: (len(f.args), len(f.args)) for k, f in self.functions.items()}
        table = {**FUNCTIONS, **named, **(TEMPLATE_FUNCTIONS if self.template else {})}
        if name not in table:
            hint = " (a template function)" if name in TEMPLATE_FUNCTIONS else ""
            self.error(f"unknown function {name!r}{hint}; the language has {sorted(table)}", pos)
        self.take("(")
        args = []
        if not self.peek(")"):
            args.append(self.compare())
            while self.peek(","):
                self.take(",")
                args.append(self.compare())
        self.take(")")
        lo, hi = table[name]
        if len(args) < lo or (hi is not None and len(args) > hi):
            want = str(lo) if lo == hi else f"at least {lo}" if hi is None else f"{lo} to {hi}"
            self.error(f"{name} takes {want} argument(s), got {len(args)}", pos)
        return Call(name, tuple(args))


def parse(text: str, *, template: bool = False, names=None, where: str = "", functions=None) -> Node:
    """The tree of a formula.

    Args:
        text: The formula.
        template: A mechanism file's template ({placeholders}, sum/prod over edge sets, if_protein).
        names: The names a formula may read (None: any; ``time`` always).
        where: What the formula is, for the error message.
        functions: The named functions it may call, id -> FunctionDef (None: the built-in ones).

    Raises:
        FormulaError: With the position.
    """
    if not isinstance(text, str):
        raise FormulaError(f"a formula is a string, got {type(text).__name__}", str(text), 0, where)
    return _Parser(text, template=template, names=None if names is None else set(names), where=where,
                   functions=functions).parse()


# ---- the printer ----------------------------------------------------------------------------------------------------
_PREC = {"cmp": 1, "+": 2, "-": 2, "*": 3, "/": 3, "unary": 4, "^": 5}


def _prec(node) -> int:
    if isinstance(node, Binary):
        return _PREC["cmp"] if node.op in COMPARE else _PREC[node.op]
    if isinstance(node, Unary):
        return _PREC["unary"]
    return 9


def _wrap(node, need: bool) -> str:
    s = to_text(node)
    return f"({s})" if need else s


def to_text(node) -> str:
    """The order-preserving infix text of a tree (parenthesised where the grouping needs it, and around every power
    operand that is not an atom, so the text reads the same in every parser)."""
    if isinstance(node, Num):
        return f"{node.text} {node.unit}" if node.unit else node.text
    if isinstance(node, Name):
        return "{" + node.id + "}" if node.placeholder else node.id
    if isinstance(node, Unary):
        # an operand that is itself unary or a power is parenthesised: -(-a), -(a^b) read alike everywhere
        return f"{node.op}{_wrap(node.arg, _prec(node.arg) <= _PREC['^'])}"
    if isinstance(node, Binary):
        p = _prec(node)
        if node.op == "^":
            return f"{_wrap(node.left, _prec(node.left) <= p)}^{_wrap(node.right, _prec(node.right) <= p)}"
        # left-associative: the left operand needs parentheses below this level, the right one at it too
        left = _wrap(node.left, _prec(node.left) < p or (p == _PREC["cmp"] and _prec(node.left) == p))
        right = _wrap(node.right, _prec(node.right) <= p)
        return f"{left} {node.op} {right}"
    if isinstance(node, Call):
        return f"{node.name}({', '.join(to_text(a) for a in node.args)})"
    if isinstance(node, Aggregate):
        filt = f"[{to_text(node.filter)}]" if node.filter is not None else ""
        return f"{node.kind}({node.set}{filt}, {to_text(node.body)})"
    raise TypeError(f"not a formula node: {node!r}")


def names_of(node) -> set[str]:
    """The names a tree reads (placeholders as ``{id}``; ``time`` included)."""
    out = set()

    def walk(n):
        if isinstance(n, Name):
            out.add("{" + n.id + "}" if n.placeholder else n.id)
        elif isinstance(n, Unary):
            walk(n.arg)
        elif isinstance(n, Binary):
            walk(n.left), walk(n.right)
        elif isinstance(n, Call):
            for a in n.args:
                walk(a)
        elif isinstance(n, Aggregate):
            if n.filter is not None:
                walk(n.filter)
            walk(n.body)

    walk(node)
    return out


def calls_of(node) -> set[str]:
    """The functions a tree calls (by name)."""
    out = set()

    def walk(n):
        if isinstance(n, Call):
            out.add(n.name)
            for a in n.args:
                walk(a)
        elif isinstance(n, Unary):
            walk(n.arg)
        elif isinstance(n, Binary):
            walk(n.left), walk(n.right)
        elif isinstance(n, Aggregate):
            if n.filter is not None:
                walk(n.filter)
            walk(n.body)

    walk(node)
    return out


def check(text: str, *, names=None, where: str = "", functions=None, used: set | None = None) -> str:
    """Parse an SBML formula (not a template) and return its order-preserving text (the SBML writer's input).
    ``used`` collects the named functions it calls."""
    tree = parse(text, names=names, where=where, functions=functions)
    if used is not None:
        used.update(calls_of(tree) & set(builtins() if functions is None else functions))
    return to_text(tree)


# ---- named functions ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FunctionDef:
    """A named function: built-in or a file's ``[[functions]]`` entry."""

    id: str
    args: tuple
    body: object
    doc: str = ""
    builtin: bool = False


_BUILTINS = {"hill": (("x", "K", "n"), "x^n / (K^n + x^n)", "Hill activation x^n / (K^n + x^n)"),
             "rep_hill": (("x", "K", "n"), "K^n / (K^n + x^n)", "Hill repression K^n / (K^n + x^n)"),
             "mm": (("x", "K"), "x / (K + x)", "Michaelis-Menten saturation x / (K + x)")}
_BUILTIN_CACHE: dict = {}


def builtins() -> dict:
    """The built-in named functions, id -> FunctionDef."""
    if not _BUILTIN_CACHE:
        for fid, (args, body, doc) in _BUILTINS.items():
            tree = _Parser(body, template=False, names=set(args), where=fid, functions={}, allow_time=False).parse()
            _BUILTIN_CACHE[fid] = FunctionDef(fid, args, tree, doc, builtin=True)
    return dict(_BUILTIN_CACHE)


_FUNCTION_KEYS = {"id", "args", "formula", "doc"}
_RESERVED = set(FUNCTIONS) | set(TEMPLATE_FUNCTIONS) | set(AGGREGATES) | set(_REFUSED) | {"time", "lambda"}


def parse_functions(entries, where: str) -> dict:
    """A file's ``[[functions]]`` as id -> FunctionDef, in file order (raises FormulaError or ValueError naming the
    entry)."""
    if not isinstance(entries, list):
        raise ValueError(f"{where}: [[functions]] must be an array of tables")
    known, out = builtins(), {}
    for n, e in enumerate(entries, start=1):
        what = f"{where}: [[functions]] #{n} ({e.get('id', '?') if isinstance(e, dict) else '?'})"
        if not isinstance(e, dict):
            raise ValueError(f"{what}: must be a table")
        extra = sorted(set(e) - _FUNCTION_KEYS)
        if extra:
            raise ValueError(f"{what}: unknown key(s) {extra}; allowed {sorted(_FUNCTION_KEYS)}")
        fid, args, body = e.get("id"), e.get("args"), e.get("formula")
        if not isinstance(fid, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", fid):
            raise ValueError(f"{what}: id must be an identifier, got {fid!r}")
        if fid in _RESERVED or fid in known or fid in out:
            raise ValueError(f"{what}: {fid!r} is already a function of the language or of the file")
        if (not isinstance(args, list) or not args or len(set(args)) != len(args)
                or not all(isinstance(a, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", a) for a in args)):
            raise ValueError(f"{what}: args must be a non-empty list of distinct identifiers, got {args!r}")
        if not isinstance(body, str) or not body.strip():
            raise ValueError(f"{what}: formula must be a non-empty string")
        tree = _Parser(body, template=False, names=set(args), where=f"{what}: formula", functions={**known, **out},
                       allow_time=False).parse()
        out[fid] = FunctionDef(fid, tuple(args), tree, str(e.get("doc", "")))
    return out


def needed(used, functions: dict) -> list:
    """The FunctionDefs ``used`` needs, with the ones they call, in definition order (built-ins first)."""
    want, todo = set(), list(used)
    while todo:
        f = todo.pop()
        if f in functions and f not in want:
            want.add(f)
            todo.extend(calls_of(functions[f].body))
    return [functions[f] for f in functions if f in want]


def lambda_text(f: FunctionDef) -> str:
    """The SBML ``lambda`` of a named function."""
    return f"lambda({', '.join(f.args)}, {to_text(f.body)})"


# ---- SymPy (analysis only) ------------------------------------------------------------------------------------------
def to_sympy(node, symbols: dict | None = None, *, positive: bool = False, functions: dict | None = None):
    """SymPy objects of a tree, built with ``evaluate=False`` (no reordering, no folding; analysis only).

    Args:
        node: A tree of ``parse`` (not a template: sum/prod and placeholders are expanded first).
        symbols: name -> sympy.Symbol to use (others are created).
        positive: Create the symbols as positive (positivity checks).
        functions: The named functions, id -> FunctionDef (None: the built-in ones); a call is expanded.
    """
    import sympy as sp

    fdefs = builtins() if functions is None else functions

    symbols = {} if symbols is None else symbols
    t = sp.Symbol("time", nonnegative=True)

    def sym(name):
        if name in symbols:
            return symbols[name]
        if name == "time":
            return t
        if name not in symbols:
            symbols[name] = sp.Symbol(name, positive=True) if positive else sp.Symbol(name)
        return symbols[name]

    def num(text):
        return sp.Integer(int(text)) if re.fullmatch(r"\d+", text) else sp.Float(text, 17)

    rel = {"<": sp.StrictLessThan, "<=": sp.LessThan, ">": sp.StrictGreaterThan, ">=": sp.GreaterThan,
           "==": sp.Eq, "!=": sp.Ne, "lt": sp.StrictLessThan, "leq": sp.LessThan, "gt": sp.StrictGreaterThan,
           "geq": sp.GreaterThan, "eq": sp.Eq, "neq": sp.Ne}

    def go(n):
        if isinstance(n, Num):
            return num(n.text)
        if isinstance(n, Name):
            if n.placeholder:
                raise ValueError(f"placeholder {{{n.id}}}: expand the template first")
            return sym(n.id)
        if isinstance(n, Unary):
            a = go(n.arg)
            return a if n.op == "+" else sp.Mul(sp.Integer(-1), a, evaluate=False)
        if isinstance(n, Binary):
            a, b = go(n.left), go(n.right)
            if n.op == "+":
                return sp.Add(a, b, evaluate=False)
            if n.op == "-":
                return sp.Add(a, sp.Mul(sp.Integer(-1), b, evaluate=False), evaluate=False)
            if n.op == "*":
                return sp.Mul(a, b, evaluate=False)
            if n.op == "/":
                return sp.Mul(a, sp.Pow(b, sp.Integer(-1), evaluate=False), evaluate=False)
            if n.op == "^":
                return sp.Pow(a, b, evaluate=False)
            return rel[n.op](a, b, evaluate=False)
        if isinstance(n, Call):
            args = [go(a) for a in n.args]
            f = n.name
            if f == "abs":
                return sp.Abs(args[0], evaluate=False)
            if f == "exp":
                return sp.exp(args[0], evaluate=False)
            if f == "ln":
                return sp.log(args[0], evaluate=False)
            if f == "log10":
                return sp.Mul(sp.log(args[0], evaluate=False),
                              sp.Pow(sp.log(sp.Integer(10), evaluate=False), sp.Integer(-1), evaluate=False),
                              evaluate=False)
            if f == "sqrt":
                return sp.Pow(args[0], sp.Rational(1, 2), evaluate=False)
            if f == "pow":
                return sp.Pow(args[0], args[1], evaluate=False)
            if f in ("min", "max"):
                return (sp.Min if f == "min" else sp.Max)(*args, evaluate=False)
            if f in rel:
                return rel[f](*args, evaluate=False)
            if f in ("and", "or"):
                return (sp.And if f == "and" else sp.Or)(*args, evaluate=False)
            if f == "not":
                return sp.Not(args[0], evaluate=False)
            if f == "piecewise":
                pairs = [(args[k], args[k + 1]) for k in range(0, len(args) - 1, 2)]
                if len(args) % 2:
                    pairs.append((args[-1], sp.true))
                from sympy.functions.elementary.piecewise import ExprCondPair

                # built as is: Piecewise folds its arguments even with evaluate=False (piecewise_fold)
                return sp.Basic.__new__(sp.Piecewise, *(sp.Basic.__new__(ExprCondPair, e, c) for e, c in pairs))
            if f in fdefs:  # a named function: its body with the arguments in place
                fd = fdefs[f]
                return to_sympy(fd.body, dict(zip(fd.args, args)), positive=positive, functions=fdefs)
            raise ValueError(f"{f}(...): a template function; expand the template first")
        raise ValueError(f"{type(n).__name__}: expand the template first")

    return go(node)


# ---- libsbml round trip ---------------------------------------------------------------------------------------------
def same_math(a: str, b: str) -> bool:
    """Whether libsbml reads two L3 formulas as the same math (``ASTNode.exactlyEqual``)."""
    import libsbml

    x, y = libsbml.parseL3Formula(a), libsbml.parseL3Formula(b)
    if x is None or y is None:
        raise ValueError(f"libsbml cannot parse {a if x is None else b!r}: {libsbml.getLastParseL3Error()}")
    return bool(x.exactlyEqual(y))
