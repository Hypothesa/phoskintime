"""The tutorial notebooks show every table through the one table helper, ``show_table``
(``phoskintime.common.utils.display``): a Markdown table, rounded, with the columns asked for and the rows capped.

A static check of the cells' source (no notebook is executed):

- a cell's last statement, when it is an expression (IPython shows its value), is a call that shows no raw table:
  ``show_table``, ``print``, ``display``, ``Image``, ``Markdown``, a plot's ``show``/``tight_layout``, a builtin
  that returns a list or a number, or a function of the notebook that returns nothing; or a literal (a dict, list,
  set or string);
- ``display(...)`` shows only ``show_table(...)``, ``Markdown(...)`` or ``Image(...)``;
- no cell renders a table another way: ``.to_html``, ``.to_markdown``, ``.to_string``, ``.style``, ``HTML(``.

The helper itself is tested here too.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.common.utils.display import markdown_table, show_table

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))

nbformat = pytest.importorskip("nbformat")

#: calls a cell may end with: they show no table (or show one through the helper)
SHOWS_NO_TABLE = {"show_table", "print", "display", "Image", "Markdown", "sorted", "len", "list", "tuple", "set",
                  "dict", "str", "repr", "int", "float", "bool", "round", "min", "max", "sum"}
#: method calls a cell may end with (plots)
METHODS = {"show", "tight_layout", "savefig"}
#: what display() may show
DISPLAYABLE = {"show_table", "Markdown", "Image"}
#: other ways to render a table
FORBIDDEN = re.compile(r"\.to_html\(|\.to_markdown\(|\.to_string\(|\.style\b|\bHTML\(")


def _code_cells(path: Path):
    nb = nbformat.read(path, as_version=4)
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            # IPython magics (%matplotlib, !cmd) as comments of the same length, so the cell parses
            yield i, cell.source, ast.parse(re.sub(r"(?m)^(\s*)[%!]", r"\1#", cell.source))


def _returns_nothing(path: Path) -> set:
    """The functions defined in a notebook that return no value (``show_settings``, ``write_data``, ...)."""
    def returns_value(fn) -> bool:  # its own return statements, not those of functions nested in it
        todo = list(fn.body)
        while todo:
            node = todo.pop()
            if isinstance(node, ast.Return) and node.value is not None:
                return True
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                todo += list(ast.iter_child_nodes(node))
        return False

    out = set()
    for _, _, tree in _code_cells(path):
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and not returns_value(node):
                out.add(node.name)
    return out


def _shows_no_table(node, local: set) -> bool:
    if isinstance(node, (ast.Dict, ast.List, ast.Set, ast.Tuple, ast.ListComp, ast.DictComp, ast.SetComp,
                         ast.Constant, ast.JoinedStr)):
        return True
    if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.List, ast.ListComp)):
        return True  # a slice of a list
    if isinstance(node, ast.Call):
        f = node.func
        if isinstance(f, ast.Name):
            return f.id in SHOWS_NO_TABLE or f.id in local
        if isinstance(f, ast.Attribute):
            return f.attr in METHODS
    return False


def _problems(path: Path) -> list:
    local = _returns_nothing(path)
    out = []
    for i, source, tree in _code_cells(path):
        where = f"{path.name} cell {i}"
        for m in FORBIDDEN.finditer(source):
            out.append(f"{where}: {m.group(0)!r} renders a table without show_table")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "display":
                for arg in node.args:
                    ok = isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id in DISPLAYABLE
                    if not ok:
                        out.append(f"{where}: display({ast.unparse(arg)[:60]}) shows a raw object; "
                                   f"use display(show_table(...))")
        last = tree.body[-1] if tree.body else None
        if isinstance(last, ast.Expr) and not _shows_no_table(last.value, local):
            out.append(f"{where}: the cell ends with {ast.unparse(last.value)[:60]!r}, which IPython shows as it is; "
                       f"use show_table(...) or print(...)")
    return out


def test_the_tutorials_are_found():
    assert len(NOTEBOOKS) >= 15


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_a_notebook_shows_its_tables_through_show_table(path):
    problems = _problems(path)
    assert not problems, "\n".join(problems)


def test_the_check_catches_a_raw_table(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell("import pandas as pd\ndf = pd.DataFrame({'a': [1]})\ndf"),
                nbformat.v4.new_code_cell("display(df.head())"),
                nbformat.v4.new_code_cell("print(df.to_string())"),
                nbformat.v4.new_code_cell("df.style"),
                nbformat.v4.new_code_cell("def f():\n    return df\n\nf()"),
                nbformat.v4.new_code_cell("show_table(df, ['a'], max_rows=3)"),
                nbformat.v4.new_code_cell("def g():\n    print(1)\n\ng()"),
                nbformat.v4.new_code_cell("display(show_table(df))\nprint('ok')"),
                nbformat.v4.new_code_cell("%matplotlib inline\n{'a': 1}")]
    path = tmp_path / "99_check.ipynb"
    nbformat.write(nb, path)
    problems = _problems(path)
    cells = sorted({int(re.search(r"cell (\d+)", p).group(1)) for p in problems})
    assert cells == [0, 1, 2, 3, 4], problems


# --- the helper ---------------------------------------------------------------------------------------------------

def test_numbers_are_rounded_to_significant_digits():
    df = pd.DataFrame({"x": [1.23456789, 0.000123456, 12345.678], "n": [1, 20, 300]})
    text = markdown_table(df)
    assert "| 1.235 | 1 |" in text and "| 0.0001235 | 20 |" in text and "| 1.235e+04 | 300 |" in text
    assert "| 1.2 |" in markdown_table(df, digits=2)
    assert "1.23456789" in markdown_table(df, digits=None)
    assert text.splitlines()[1] == "|---:|---:|"  # numeric columns right-aligned


def test_columns_select_and_order():
    df = pd.DataFrame({"a": [1], "b": ["x"], "c": [2.5]})
    assert markdown_table(df, ["c", "a"]).splitlines()[0] == "| c | a |"
    with pytest.raises(KeyError, match="zzz"):
        markdown_table(df, ["a", "zzz"])


def test_rows_are_capped_with_a_note():
    df = pd.DataFrame({"a": range(50)})
    text = markdown_table(df, max_rows=7)
    assert text.count("\n| ") == 7 and text.endswith("*showing 7 of 50 rows*")
    assert "showing" not in markdown_table(df, max_rows=None)
    assert "showing 20 of 50 rows" in markdown_table(df)  # the default cap


def test_rows_series_and_index():
    assert markdown_table([{"p": 1}, {"p": 2, "q": "z"}]).splitlines()[:2] == ["| p | q |", "|---:|---|"]
    assert markdown_table([(1, "a")], ["n", "s"]).splitlines()[0] == "| n | s |"
    with pytest.raises(ValueError):
        markdown_table([(1, 2)])
    text = markdown_table(pd.Series({"x": 1.5}, name="value"))
    assert text.splitlines()[0] == "|  | value |" and "| x | 1.5 |" in text
    named = pd.DataFrame({"v": [1.0]}, index=pd.Index(["A"], name="protein"))
    assert markdown_table(named).splitlines()[0] == "| protein | v |"
    assert markdown_table(named, index=False).splitlines()[0] == "| v |"
    wide = pd.concat({"λ = 0": pd.DataFrame({"a": [1]})}, axis=1)
    assert markdown_table(wide).splitlines()[0] == "| λ = 0 / a |"


def test_cells_are_escaped_and_missing_values_empty():
    df = pd.DataFrame({"t": ["a|b", "<work>/x", "`<code>`", "two\nlines"], "v": [np.nan, None, 1.0, np.inf]})
    text = markdown_table(df)
    assert "a\\|b" in text and "&lt;work&gt;/x" in text and "`<code>`" in text and "two lines" in text
    assert "| a\\|b |  |" in text and "| two lines | inf |" in text
    assert markdown_table(df, na="NaN").count("NaN") == 2
    assert markdown_table(df.iloc[:0]).endswith("*no rows*")


def test_show_table_is_markdown():
    from IPython.display import Markdown

    out = show_table(pd.DataFrame({"a": [1.0]}))
    assert isinstance(out, Markdown) and out.data.startswith("| a |")


def test_raw_columns_are_written_as_they_are():
    rows = [{"term": "a|b", "where": "[Page](page.md)", "v": 1.23456}]
    text = markdown_table(rows, raw=("where",))
    assert text.splitlines()[-1] == "| a\\|b | [Page](page.md) | 1.235 |"
