"""Canonical ids of a study's entities from ``ptmweave map`` (ptmweave >= 0.2.0; owner decision 2026-12-22).

Gene symbols are display only, so no symbol has to be an id. ``phoskintime study map <folder>`` collects every entity
of the study's xlsx sheets (``protein``/``gene``, and for sites ``residue``, ``position``, ``ptm``) into
``ids_input.csv``, and runs ``ptmweave map ids_input.csv -o ids.csv``. PhosKinTime does not import ptmweave: it runs
its command (``[study] ptmweave``, ``$PTMWEAVE`` or ``ptmweave`` on the path). Both files stay in the study folder,
so a run's record holds their sha256s.

When the study is loaded, a row with a ``ptm_id`` takes it. Any other row takes the ``id`` that ``ids.csv`` gives its
entity. A row whose entity ptmweave could not map (status other than ``ok``) is left out and listed with
ptmweave's status and reason (``unmapped`` in the study's record). An ``ids_input.csv`` that does not list exactly
the data's entities is an error, which says to run ``study map`` again.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pandas as pd

IDS_INPUT, IDS = "ids_input.csv", "ids.csv"
INPUT_COLUMNS = ["protein", "gene", "residue", "position", "ptm"]
#: ``ptmweave map``'s statuses (ptmweave 0.2.0 and 0.2.1, ``ptmweave.idmap.STATUSES``). Another status is a change of
#: the contract (docs/ecosystem/CONTRACTS.md) and is refused until it is added here, with what it means for a row.
STATUSES = ("ok", "unknown", "isoform", "ambiguous_gene", "residue_mismatch")


class MappingError(ValueError):
    """An id table that is missing, stale or not ptmweave's."""


def check_statuses(statuses, where: str) -> None:
    """Refuse a ``status`` that ``STATUSES`` does not list (a newer ptmweave's contract change).

    Raises:
        MappingError: The first unknown status, with ``where``.
    """
    unknown = sorted({str(x) for x in statuses} - set(STATUSES))
    if unknown:
        raise MappingError(f"{where}: ptmweave status {unknown[0]!r} is not part of the id contract (known: "
                           f"{', '.join(STATUSES)}); a new status is a contract change (docs/ecosystem/CONTRACTS.md), "
                           "refused until PhosKinTime adds it")


def key(rec: dict, *, site: bool) -> tuple:
    """The entity of a row, as ``ids_input.csv`` lists it: (protein, gene, residue, position, ptm), strings."""
    from phoskintime.study.sources import _clean

    vals = [_clean(rec.get("protein")), _clean(rec.get("gene"))]
    if site:
        pos = _clean(rec.get("position"))
        try:
            pos = str(int(float(pos))) if pos else ""
        except ValueError:
            pass
        vals += [_clean(rec.get("residue")).upper(), pos, _clean(rec.get("ptm"))]
    else:
        vals += ["", "", ""]
    return tuple(vals)


def write_input(root: Path, entities: list[tuple]) -> Path:
    """``ids_input.csv``: one row per entity, sorted (ptmweave map's input; ``input_row`` joins its output back)."""
    df = pd.DataFrame(sorted(set(entities)), columns=INPUT_COLUMNS)
    path = root / IDS_INPUT
    df.to_csv(path, index=False)
    return path


def run_ptmweave(root: Path, *, command: str | None = None, mapping: str | None = None, offline: bool = False) -> Path:
    """Run ``ptmweave map`` on ``ids_input.csv``; returns ``ids.csv``.

    Raises:
        MappingError: The command is not found or fails.
    """
    cmd = shlex.split(command or os.environ.get("PTMWEAVE") or "ptmweave")
    args = [*cmd, "map", str(root / IDS_INPUT), "-o", str(root / IDS)]
    if mapping:
        args += ["--mapping", str(mapping)]
    if offline:
        args.append("--offline")
    try:
        res = subprocess.run(args, capture_output=True, text=True)
    except FileNotFoundError:
        raise MappingError(f"ptmweave not found ({cmd[0]!r}); install ptmweave >= 0.2.0, or name its command in "
                           "[study] ptmweave or $PTMWEAVE") from None
    if res.returncode != 0:
        raise MappingError(f"ptmweave map failed ({res.returncode}): {res.stderr.strip()[-800:]}")
    return root / IDS


def read(root: Path, entities: list[tuple]) -> dict | None:
    """``{entity key: {id, status, reason}}`` from ``ids.csv``, or None when the study has no id table.

    Raises:
        MappingError: ``ids_input.csv`` without ``ids.csv`` (or the other way round), ids_input.csv that does not
            list exactly ``entities``, or an ids.csv that is not ptmweave map's output for it.
    """
    inp, out = root / IDS_INPUT, root / IDS
    if not inp.is_file() and not out.is_file():
        return None
    if not (inp.is_file() and out.is_file()):
        raise MappingError(f"{root}: {IDS_INPUT} and {IDS} go together; run phoskintime study map {root}")
    given = pd.read_csv(inp, dtype=str, keep_default_na=False)
    if list(given.columns) != INPUT_COLUMNS:
        raise MappingError(f"{inp}: columns {list(given.columns)}, expected {INPUT_COLUMNS}")
    listed = [tuple(r) for r in given.itertuples(index=False, name=None)]
    want = sorted(set(entities))
    if listed != want:
        extra, missing = sorted(set(listed) - set(want)), sorted(set(want) - set(listed))
        raise MappingError(f"{inp} does not list the data's entities ({len(missing)} new, {len(extra)} gone, e.g. "
                           f"{(missing or extra)[0]}); run phoskintime study map {root}")
    ids = pd.read_csv(out, dtype=str, keep_default_na=False)
    need = {"input_row", "id", "status", "reason"}
    if need - set(ids.columns) or len(ids) != len(listed):
        raise MappingError(f"{out}: not ptmweave map's output for {IDS_INPUT} (columns {list(ids.columns)}, "
                           f"{len(ids)} rows for {len(listed)})")
    check_statuses(ids["status"], str(out))
    rows = ids.assign(input_row=pd.to_numeric(ids["input_row"])).sort_values("input_row")
    first = int(rows["input_row"].iloc[0]) if len(rows) else 0
    if list(rows["input_row"] - first) != list(range(len(listed))):
        raise MappingError(f"{out}: input_row does not number {IDS_INPUT}'s rows")
    return {k: {"id": r.id or None, "status": r.status, "reason": r.reason or None}
            for k, r in zip(listed, rows.itertuples(index=False))}
