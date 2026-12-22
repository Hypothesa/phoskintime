"""Named time columns of the wide observation files (KNOWN_ISSUES N37, owner decision 2026-12-21).

The MS file (input1) and the RNA file (input3) hold one column per measured time, and each such column is named by
its time: ``0``, ``0.5``, ``4``, ``960``. A header is a time column when it reads as a finite number; the numbers are
in the unit of the run option ``time_unit`` (``min`` by default, ``h`` or ``s``) and are converted to minutes, the
model's unit. Each time column must fall on the time grid of its layer (``[networkmodel.timepoints]``, minutes,
compared numerically with a relative tolerance of 1e-9): the grid stays the declaration of what the model simulates
and fits, the headers say which column is which time. A grid time without a column is a warning (validation rule
``time_columns_below_grid``); a column whose time is not on the grid, two columns of one time, or a file without a
column for the grid's first time under a fold-change scaling are errors.

Columns named ``x1``, ``x2``, ... (the positional layout up to v0.7.2: column i was the i-th time of the grid) are
refused with an error that names the conversion command, ``phoskintime convert-times`` (``convert_file``). The only
exception is the rebuild of a run made with v0.7.1 or earlier (``input_strictness = "legacy"``, a value no new run can
select), which reads its original files as it did.
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

#: Units a time header may be written in, and their length in minutes (the model's unit).
TIME_UNITS: dict[str, float] = {"min": 1.0, "h": 60.0, "s": 1.0 / 60.0}
#: Relative tolerance of the match between a header time (in minutes) and a grid point.
MATCH_RTOL = 1e-9
#: A positional time column of the layout with v0.7.1 or earlier: x1, x2, ... (optionally with a suffix, e.g. x3_std).
X_COLUMN = re.compile(r"^x(\d+)(_.*)?$", re.IGNORECASE)
#: The command that converts a positional file (``phoskintime.config.cli``).
CONVERT_COMMAND = "phoskintime convert-times"


class InputError(ValueError):
    """An input file that cannot be read as specified (the message names the file and the problem).

    Also importable as ``phoskintime.networkmodel.data.io.InputError`` (the same class).
    """


def parse_time_header(name) -> float | None:
    """The time a column header names, or None when the header is not a finite number.

    Args:
        name: A column header.

    Returns:
        float | None: The number (in the header's unit), or None.
    """
    s = str(name).strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def format_time(t: float) -> str:
    """A time as a column header: an integer without a decimal point (``4``), otherwise the shortest text that reads
    back as the same float (``0.5``, ``0.3333333333333333``).

    Args:
        t (float): The time.

    Returns:
        str: The header.
    """
    t = float(t)
    if t.is_integer():
        return str(int(t))
    return repr(t)


def format_times(times: Iterable[float]) -> str:
    """Times joined by commas, as ``--times`` takes them."""
    return ",".join(format_time(t) for t in times)


def unit_factor(time_unit: str) -> float:
    """Minutes per unit of ``time_unit``.

    Raises:
        InputError: An unknown unit.
    """
    try:
        return TIME_UNITS[str(time_unit).strip()]
    except KeyError:
        raise InputError(f"time_unit must be one of {tuple(TIME_UNITS)}, got {time_unit!r}") from None


def positional_columns(columns: Iterable) -> list[str]:
    """The columns named x1, x2, ... (without a suffix), in numeric order."""
    cols = [c for c in columns if (m := X_COLUMN.match(str(c).strip())) and not m.group(2)]
    return sorted(cols, key=lambda c: int(X_COLUMN.match(str(c).strip()).group(1)))


def header_cells(path) -> list[str]:
    """The cells of the first line of a CSV file, as written (pandas renames a repeated header, e.g. ``4`` and
    ``4.1``; this reads the line itself)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return next(csv.reader(fh), [])


def _conversion_hint(path, n: int, grid: Sequence[float]) -> str:
    """The command that converts a positional file of ``n`` time columns onto ``grid`` (minutes)."""
    p = Path(str(path))
    out = p.with_name(f"{p.stem}_times{p.suffix or '.csv'}")
    times = format_times(list(grid)[:n]) if n <= len(grid) else "<one time per x column>"
    return f"{CONVERT_COMMAND} {p} --times {times} --out {out}"


def time_columns(columns: Sequence, grid: Sequence[float], *, time_unit: str = "min", what: str = "input",
                 path=None, scale_method: str | None = None, positional_ok: bool = False,
                 header: Sequence[str] | None = None) -> dict:
    """{column: grid time in minutes} of the time columns of a wide observation table, in the order of the grid.

    Args:
        columns (Sequence): The table's column labels.
        grid (Sequence[float]): The layer's time grid, minutes.
        time_unit (str): The unit of the headers ("min", "h" or "s").
        what (str): The file's name in messages ("MS", "RNA").
        path: The file, for messages.
        scale_method (str | None): The scaling; "fc_start" and "robust_fc" divide by the value at the grid's first
            time, so that time must have a column.
        positional_ok (bool): Accept x1, x2, ... mapped by position (the rebuild of a run made with v0.7.1 or earlier only).
        header (Sequence[str] | None): The file's header line as written, to find repeated time headers.

    Returns:
        dict: {column label: grid time}; empty when the table has no time column.

    Raises:
        InputError: x1.. columns (unless ``positional_ok``), a time column off the grid, two columns of one time, an
            unknown unit, or no column for the first grid time under a fold-change scaling.
    """
    grid = [float(t) for t in grid]
    where = f"{what} file {path}" if path is not None else f"{what} table"
    xcols = positional_columns(columns)
    named = [(c, v) for c in columns if (v := parse_time_header(c)) is not None]
    if xcols:
        if positional_ok and not named:
            if len(xcols) > len(grid):
                raise InputError(f"{where}: {len(xcols)} time columns (x1..x{len(xcols)}) but the {what} time grid "
                                 f"has {len(grid)} points.")
            return {c: grid[i] for i, c in enumerate(xcols)}
        raise InputError(
            f"{where}: the time columns are named {xcols[0]}..{xcols[-1]} (by position). After v0.7.2 a time "
            f"column is named by its time, in the unit of time_unit (default min), e.g. 0, 0.5, 4, 960 (KNOWN_ISSUES "
            f"N37). Convert the file once with: {_conversion_hint(path, len(xcols), grid)} -- the times are the "
            f"{what} grid of the config ([networkmodel.timepoints]) that the x columns were mapped onto, in order; "
            "check them against how the data were measured -- then point the config at the new file.")
    if not named:
        return {}
    factor = unit_factor(time_unit)
    if header is not None:  # a header repeated in the file (pandas renames the copy, e.g. 4 -> 4.1)
        seen: dict[float, str] = {}
        for cell in header:
            v = parse_time_header(cell)
            if v is None:
                continue
            if v in seen:
                raise InputError(f"{where}: two columns of time {format_time(v)} {time_unit} ({seen[v]!r} and "
                                 f"{cell!r}); each time has one column.")
            seen[v] = cell
    g = np.asarray(grid, dtype=float)
    out: dict = {}
    off = []
    taken: dict[int, str] = {}
    for c, v in named:
        minutes = v * factor
        hit = np.flatnonzero(np.isclose(g, minutes, rtol=MATCH_RTOL, atol=1e-12))
        if not hit.size:
            off.append(str(c))
            continue
        i = int(hit[0])
        if i in taken:
            raise InputError(f"{where}: columns {taken[i]!r} and {c!r} are the same time ({format_time(grid[i])} "
                             "min); each time has one column.")
        taken[i] = str(c)
        out[c] = grid[i]
    if off:
        raise InputError(f"{where}: {len(off)} time column(s) not on the {what} time grid: {off[:10]} (headers in "
                         f"{time_unit}; the grid in [networkmodel.timepoints], minutes: {format_times(grid)}). Add "
                         "the times to the grid, remove the columns, or set time_unit to the headers' unit.")
    order = sorted(out, key=lambda c: out[c])
    if scale_method in ("fc_start", "robust_fc") and grid and out and out[order[0]] != grid[0]:
        raise InputError(f"{where}: no column for the first time of the {what} grid ({format_time(grid[0])} min), "
                         f"the baseline of scaling_method = {scale_method!r}.")
    return {c: out[c] for c in order}


def convert_frame(df, times: Sequence[float]):
    """A copy of ``df`` with its x1, x2, ... columns (and x<i>_<suffix>, e.g. x3_std) renamed to the times.

    Column i (x<i>) becomes ``format_time(times[i - 1])``; with more times than columns the first ones are used, as
    the positional reader did. Values and every other column are unchanged.

    Args:
        df (pd.DataFrame): The table (read with ``dtype=str`` to copy values as written).
        times (Sequence[float]): The time of each x column, in order, in the unit the config's ``time_unit`` will
            declare.

    Returns:
        pd.DataFrame: The renamed table.

    Raises:
        InputError: No x columns, x columns that are not x1..xN without a gap, fewer times than columns, repeated
            times, or a renamed header that clashes with an existing column.
    """
    times = [float(t) for t in times]
    if len(set(times)) != len(times):
        raise InputError(f"the time list repeats a time: {format_times(times)}")
    idx = {}
    for c in df.columns:
        m = X_COLUMN.match(str(c).strip())
        if m:
            idx[c] = (int(m.group(1)), m.group(2) or "")
    plain = sorted({i for i, suffix in idx.values() if not suffix})
    if not plain:
        raise InputError("no time columns named x1, x2, ... to convert")
    if plain != list(range(1, len(plain) + 1)):
        raise InputError(f"the x columns are not x1..x{len(plain)} without a gap: {['x%d' % i for i in plain]}")
    if len(times) < len(plain):
        raise InputError(f"{len(plain)} x columns but {len(times)} times: give one time per column, in order")
    rename = {c: format_time(times[i - 1]) + suffix for c, (i, suffix) in idx.items() if i <= len(times)}
    clash = set(rename.values()) & {str(c) for c in df.columns if c not in rename}
    if clash:
        raise InputError(f"the new headers {sorted(clash)} already name other columns")
    return df.rename(columns=rename)


def convert_file(src, times: Sequence[float], out=None, *, overwrite: bool = False) -> Path:
    """Convert a positional wide file (x1, x2, ...) into one with named time columns (``phoskintime convert-times``).

    The values are copied as written (the file is read as text); only the x headers change.

    Args:
        src (str | Path): The old file.
        times (Sequence[float]): The time of each x column, in order.
        out (str | Path | None): The new file; None writes ``<stem>_times<suffix>`` next to ``src``.
        overwrite (bool): Replace ``out`` if it exists.

    Returns:
        Path: The new file.

    Raises:
        InputError: See ``convert_frame``.
        FileExistsError: ``out`` exists and ``overwrite`` is False.
    """
    import pandas as pd

    src = Path(src)
    out = Path(out) if out is not None else src.with_name(f"{src.stem}_times{src.suffix or '.csv'}")
    new = convert_frame(pd.read_csv(src, dtype=str, keep_default_na=False), times)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists (pass --overwrite to replace it)")
    new.to_csv(out, index=False)
    return out


def check_conversion(src, times: Sequence[float]) -> dict:
    """A dry run of ``convert_file`` (``phoskintime convert-times --check``): nothing is written.

    The file is converted in memory, written to a buffer as ``convert_file`` would write it and read back. Checked:
    the same rows and the same other columns; for every x column, its values in the new column are identical as
    text and as numbers (NaN where both are empty or not numbers); every new time header reads back as its time.

    Args:
        src (str | Path): The old file.
        times (Sequence[float]): The time of each x column, in order.

    Returns:
        dict: ``identical`` (bool), ``rows``, ``columns`` ({old: new}), ``values_compared`` (cells),
        ``differences`` (one line each, at most 20).

    Raises:
        InputError: See ``convert_frame``.
    """
    import io

    import numpy as np
    import pandas as pd

    old = pd.read_csv(Path(src), dtype=str, keep_default_na=False)
    new = convert_frame(old, times)
    buffer = io.StringIO()
    new.to_csv(buffer, index=False)
    back = pd.read_csv(io.StringIO(buffer.getvalue()), dtype=str, keep_default_na=False)
    renamed = {o: n for o, n in zip(old.columns, new.columns) if o != n}
    diffs, compared = [], 0
    if back.shape != old.shape:
        diffs.append(f"shape {old.shape} -> {back.shape}")
    for o, n in zip(old.columns, back.columns):
        if o not in renamed and o != n:
            diffs.append(f"column {o!r} became {n!r}")
    for o, n in renamed.items():
        m = X_COLUMN.match(str(o).strip())
        want = float(times[int(m.group(1)) - 1])
        if not m.group(2) and parse_time_header(n) != want:
            diffs.append(f"{o} -> {n!r} reads back as {parse_time_header(n)!r}, not {format_time(want)}")
        if n not in back.columns:
            diffs.append(f"{o} -> {n!r} missing after the round trip")
            continue
        a, b = old[o].astype(str), back[n].astype(str)
        compared += len(a)
        text = a.to_numpy() != b.to_numpy()
        x, y = pd.to_numeric(a, errors="coerce").to_numpy(float), pd.to_numeric(b, errors="coerce").to_numpy(float)
        num = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        for k in np.flatnonzero(text | num)[:20 - len(diffs) if len(diffs) < 20 else 0]:
            diffs.append(f"row {k + 2}, {o} -> {n}: {a.iloc[k]!r} -> {b.iloc[k]!r}")
    return {"identical": not diffs, "rows": int(len(old)), "columns": {str(k): str(v) for k, v in renamed.items()},
            "values_compared": int(compared), "differences": diffs[:20]}


def parse_times(text: str) -> list[float]:
    """A comma-separated time list (``"0,0.5,4"``) as floats.

    Raises:
        InputError: A value that is not a finite number.
    """
    vals = []
    for part in str(text).replace(";", ",").split(","):
        if not part.strip():
            continue
        v = parse_time_header(part)
        if v is None:
            raise InputError(f"not a time: {part.strip()!r}")
        vals.append(v)
    return vals


def grid_times(grid: Mapping[str, Sequence[float]], layer: str) -> list[float]:
    """The time list of one layer of a ``[networkmodel.timepoints]`` table ("protein", "phospho_protein", "rna")."""
    if layer not in grid:
        raise InputError(f"[networkmodel.timepoints] has no list {layer!r} (has {sorted(grid)})")
    return [float(t) for t in grid[layer]]
