"""Display helpers: durations for the log formatter, and the one table helper of the tutorials and the docs.

``markdown_table`` renders a table (a pandas DataFrame or Series, or rows) as a Markdown table: numbers rounded to
significant digits, only the columns asked for, the rows capped with a note "showing N of M rows". ``show_table``
wraps it in IPython's ``Markdown`` for a notebook. The tutorial notebooks show every table through ``show_table``
(``tests/test_notebook_tables.py``), and the tutorials overview and the A–Z page are written with ``markdown_table``.
"""
from __future__ import annotations

import math
import numbers
import re

#: significant digits of a number in a table
DEFAULT_DIGITS = 4
#: rows shown before the table is cut (with a note "showing N of M rows")
DEFAULT_MAX_ROWS = 20


def format_duration(seconds):
    """
    Format a duration in seconds into a human-readable string.

    Args:
        seconds (float): Duration in seconds.
    Returns:
        str: Formatted duration string.
    """
    if seconds < 60:
        return f"{seconds:.2f} sec"
    elif seconds < 3600:
        return f"{seconds / 60:.2f} min"
    else:
        return f"{seconds / 3600:.2f} hr"


def _is_missing(x) -> bool:
    if x is None:
        return True
    try:
        import pandas as pd

        return x is pd.NA or x is pd.NaT
    except ImportError:  # pragma: no cover - pandas is a dependency
        return False


def format_value(x, digits: int | None = DEFAULT_DIGITS, na: str = "") -> str:
    """One cell's text: a float to ``digits`` significant digits (``None``: as it is), an integer or a boolean as it
    is, a missing value (None, NaN, ``pd.NA``) as ``na``, anything else as ``str``."""
    if _is_missing(x):
        return na
    if isinstance(x, bool) or type(x).__name__ == "bool_":
        return str(bool(x))
    if isinstance(x, numbers.Integral):
        return str(int(x))
    if isinstance(x, numbers.Real):
        x = float(x)
        if math.isnan(x):
            return na
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return repr(x) if digits is None else f"{x:.{int(digits)}g}"
    return str(x)


_CODE = re.compile(r"(`+)(.+?)\1", re.S)


def escape_cell(text: str) -> str:
    """A text as one Markdown table cell: ``|`` escaped, line breaks as spaces, ``<`` and ``>`` outside code spans as
    entities (so ``<work>`` is shown, not read as an HTML tag)."""
    text = str(text).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")
    out, last = [], 0
    for m in _CODE.finditer(text):
        out.append(text[last:m.start()].replace("<", "&lt;").replace(">", "&gt;"))
        out.append(m.group(0))
        last = m.end()
    out.append(text[last:].replace("<", "&lt;").replace(">", "&gt;"))
    return "".join(out)


def _frame(data, columns):
    """``(DataFrame, columns)``: a DataFrame or Series as it is, rows (dicts, or sequences with ``columns`` as their
    headers) as a DataFrame."""
    import pandas as pd

    if isinstance(data, pd.Series):
        return data.to_frame(data.name if data.name is not None else "value"), columns
    if isinstance(data, pd.DataFrame):
        return data, columns
    rows = list(data)
    if rows and not isinstance(rows[0], dict):
        if columns is None:
            raise ValueError("rows that are not dicts need columns= (their headers)")
        return pd.DataFrame(rows, columns=list(columns)), None
    return pd.DataFrame(rows), columns


def _header(col) -> str:
    if isinstance(col, tuple):
        return " / ".join(str(c) for c in col if str(c) != "")
    return str(col)


def markdown_table(data, columns=None, *, digits: int | None = DEFAULT_DIGITS, max_rows: int | None = DEFAULT_MAX_ROWS,
                   index: bool | None = None, na: str = "", raw=()) -> str:
    """A table as Markdown.

    Args:
        data: A pandas DataFrame or Series, or rows: dicts (one per row), or sequences with ``columns`` as headers.
        columns: The columns to show, in this order (default: all). A missing name raises ``KeyError``. For rows
            that are sequences: their headers.
        digits: Significant digits of a floating-point number (``None``: not rounded). Integers are shown as they are.
        max_rows: Show at most this many rows, then the note "showing N of M rows" (``None``: every row).
        index: Show the DataFrame's index as the first column(s); default: when it is not the plain 0, 1, 2, ...
        na: The text of a missing value.
        raw: Columns whose cells are Markdown or HTML already (a link, inline code with line breaks): written as
            they are, not escaped or rounded.

    Returns:
        str: The table (header, separator, rows; numeric columns right-aligned), and the note when rows were cut.
    """
    import pandas as pd

    df, columns = _frame(data, columns)
    if columns is not None:
        columns = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"columns not in the table: {missing}")
        df = df[columns]
    plain = isinstance(df.index, pd.RangeIndex) and df.index.start == 0 and df.index.step == 1 \
        and df.index.name is None
    if index is None:
        index = not plain
    total = len(df)
    shown = df if max_rows is None or total <= max_rows else df.iloc[:max_rows]
    shown = shown.set_axis([f"__column_{j}" for j in range(shown.shape[1])], axis=1)  # flat, unique names
    if index:
        names = [n if n is not None else "" for n in shown.index.names]
        shown = shown.reset_index(names=[f"__index_{i}" for i in range(len(names))])
    else:
        names = []
    headers = names + [_header(c) for c in df.columns]
    as_is = {len(names) + j for j, c in enumerate(df.columns) if c in set(raw)}
    numeric = [pd.api.types.is_numeric_dtype(shown.iloc[:, j]) and not pd.api.types.is_bool_dtype(shown.iloc[:, j])
               for j in range(shown.shape[1])]
    lines = ["| " + " | ".join(escape_cell(h) for h in headers) + " |",
             "|" + "|".join("---:" if n else "---" for n in numeric) + "|"]
    for row in shown.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) if j in as_is else escape_cell(format_value(v, digits, na))
                                       for j, v in enumerate(row)) + " |")
    text = "\n".join(lines)
    if max_rows is not None and total > max_rows:
        text += f"\n\n*showing {max_rows} of {total} rows*"
    elif total == 0:
        text += "\n\n*no rows*"
    return text


def show_table(data, columns=None, *, digits: int | None = DEFAULT_DIGITS, max_rows: int | None = DEFAULT_MAX_ROWS,
               index: bool | None = None, na: str = ""):
    """``markdown_table`` as an IPython ``Markdown`` object: a notebook cell that ends with it shows the table as
    Markdown (``display(show_table(...))`` in the middle of a cell). The arguments are ``markdown_table``'s."""
    from IPython.display import Markdown

    return Markdown(markdown_table(data, columns, digits=digits, max_rows=max_rows, index=index, na=na))
