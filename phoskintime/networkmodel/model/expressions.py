"""The expression language of mechanism files (format ``phoskintime-mechanism/2``): parsed, checked, never executed.

An expression is infix arithmetic as in SBML Level 3 (``+ - * / ^`` -- ``**`` is accepted as ``^`` -- unary minus,
parentheses, numbers), comparisons (``< <= > >= == !=``), names, references to another quantity's attribute
(``B_i.lower``, ``tf_scale.upper``) and calls of a fixed set of functions. It is read with Python's ``ast`` parser
and then walked node by node against a whitelist: an attribute of anything but a name, a subscript, a lambda, a
comprehension, a call of an unknown function or any other node is an error. Nothing is passed to ``eval``.

Functions:
- ``min(a, b, ...)``, ``max(a, b, ...)``, ``clip(x, lo, hi)``, ``abs(x)``, ``exp(x)``, ``log(x)``, ``sqrt(x)``;
- ``if_else(condition, a, b)``: ``a`` if the condition holds, else ``b``; only the branch taken is evaluated, so
  ``if_else(v <= 0, 15, 0.1 / v)`` does not divide by zero;
- reductions of a named array of the evaluation context: ``var(x)``, ``mean(x)``, ``amin(x)``, ``amax(x)``,
  ``count(x)``.

``parse`` checks an expression once and returns an ``Expression``; ``Expression.names`` lists the names and
attribute references it reads (for dependency order and cycle checks); ``Expression.evaluate(context)`` computes its
value from ``context`` (name -> float, array or a dict of attributes). Arithmetic is Python float arithmetic in the
order written, left to right, so a rule written as the code it replaces gives the same bits.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass

import numpy as np


class ExpressionError(ValueError):
    """An expression that is not in the language, or that cannot be evaluated (the message names it)."""


_SCALAR = {
    "abs": (1, 1, lambda a: abs(a)),
    "exp": (1, 1, lambda a: math.exp(a)),
    "log": (1, 1, lambda a: math.log(a)),
    "sqrt": (1, 1, lambda a: math.sqrt(a)),
    "min": (2, None, lambda *a: min(a)),
    "max": (2, None, lambda *a: max(a)),
    "clip": (3, 3, lambda x, lo, hi: float(np.clip(x, lo, hi))),
}
_REDUCE = {
    "var": lambda a: float(np.var(a)),
    "mean": lambda a: float(np.mean(a)),
    "amin": lambda a: float(np.min(a)),
    "amax": lambda a: float(np.max(a)),
    "count": lambda a: float(np.size(a)),
}
FUNCTIONS = frozenset(_SCALAR) | frozenset(_REDUCE) | {"if_else"}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}
_CMP = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def _ref(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    return f"{node.value.id}.{node.attr}"


def _check(node, text: str, names: set, arrays: set) -> None:
    """Walk the tree against the whitelist; collect the names it reads."""
    bad = f"{text!r}: not allowed in an expression: "
    if isinstance(node, ast.Expression):
        return _check(node.body, text, names, arrays)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError(bad + f"the constant {node.value!r}")
        return None
    if isinstance(node, ast.Name):
        if node.id in FUNCTIONS:
            raise ExpressionError(bad + f"the function name {node.id!r} without a call")
        names.add(node.id)
        return None
    if isinstance(node, ast.Attribute):
        if not isinstance(node.value, ast.Name):
            raise ExpressionError(bad + "an attribute of anything but a name")
        names.add(_ref(node))
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _check(node.operand, text, names, arrays)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        _check(node.left, text, names, arrays)
        return _check(node.right, text, names, arrays)
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _CMP:
            raise ExpressionError(bad + "a chained or unknown comparison")
        _check(node.left, text, names, arrays)
        return _check(node.comparators[0], text, names, arrays)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise ExpressionError(bad + f"a call of {ast.unparse(node.func)!r}; functions: {sorted(FUNCTIONS)}")
        if node.keywords:
            raise ExpressionError(bad + "keyword arguments")
        fn, n = node.func.id, len(node.args)
        if fn == "if_else":
            if n != 3:
                raise ExpressionError(f"{text!r}: if_else takes 3 arguments, got {n}")
        elif fn in _REDUCE:
            if n != 1 or not isinstance(node.args[0], ast.Name):
                raise ExpressionError(f"{text!r}: {fn}() takes the name of one array")
            arrays.add(node.args[0].id)
            names.add(node.args[0].id)
            return None
        else:
            lo, hi, _ = _SCALAR[fn]
            if n < lo or (hi is not None and n > hi):
                raise ExpressionError(f"{text!r}: {fn}() takes {lo}{'' if hi == lo else '+' if hi is None else f'-{hi}'}"
                                      f" arguments, got {n}")
        for a in node.args:
            _check(a, text, names, arrays)
        return None
    raise ExpressionError(bad + type(node).__name__)


@dataclass(frozen=True)
class Expression:
    """A checked expression (see the module docstring)."""

    text: str
    tree: ast.Expression
    names: frozenset
    arrays: frozenset

    def evaluate(self, context: dict):
        """The value under ``context`` (name -> number or array; ``a.b`` references read ``context['a']['b']``).

        Raises:
            ExpressionError: A name the context lacks, or an arithmetic error (division by zero, log of a non-positive
                number), with the expression named.
        """
        try:
            return self._eval(self.tree.body, context)
        except ExpressionError:
            raise
        except (ArithmeticError, ValueError) as e:
            raise ExpressionError(f"{self.text!r}: {e}") from None

    def _eval(self, node, ctx):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in ctx:
                raise ExpressionError(f"{self.text!r}: unknown name {node.id!r}")
            return ctx[node.id]
        if isinstance(node, ast.Attribute):
            base = ctx.get(node.value.id)
            if not isinstance(base, dict) or node.attr not in base:
                raise ExpressionError(f"{self.text!r}: unknown reference {_ref(node)!r}")
            return base[node.attr]
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, ctx)
            return -v if isinstance(node.op, ast.USub) else +v
        if isinstance(node, ast.BinOp):
            return _BIN[type(node.op)](self._eval(node.left, ctx), self._eval(node.right, ctx))
        if isinstance(node, ast.Compare):
            return _CMP[type(node.ops[0])](self._eval(node.left, ctx), self._eval(node.comparators[0], ctx))
        if isinstance(node, ast.Call):
            fn = node.func.id
            if fn == "if_else":
                cond = self._eval(node.args[0], ctx)
                return self._eval(node.args[1] if cond else node.args[2], ctx)
            if fn in _REDUCE:
                name = node.args[0].id
                if name not in ctx:
                    raise ExpressionError(f"{self.text!r}: unknown array {name!r}")
                return _REDUCE[fn](np.asarray(ctx[name], dtype=float))
            return _SCALAR[fn][2](*(self._eval(a, ctx) for a in node.args))
        raise ExpressionError(f"{self.text!r}: cannot evaluate {type(node).__name__}")  # unreachable after _check


def parse(text) -> Expression:
    """Check ``text`` (a string, or a number) and return it as an ``Expression``.

    Raises:
        ExpressionError: If it is not in the language.
    """
    if isinstance(text, bool):
        raise ExpressionError(f"{text!r}: a boolean is not an expression")
    if isinstance(text, (int, float)):
        text = repr(float(text))
    if not isinstance(text, str) or not text.strip():
        raise ExpressionError(f"{text!r}: an expression must be a non-empty string or a number")
    src = text.strip().replace("^", "**")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"{text!r}: syntax error ({e.msg})") from None
    names, arrays = set(), set()
    _check(tree, text, names, arrays)
    return Expression(text=text.strip(), tree=tree, names=frozenset(names), arrays=frozenset(arrays))
