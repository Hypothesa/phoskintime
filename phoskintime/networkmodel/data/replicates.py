"""Replicates in the observation tables (study inputs; owner decision 2026-12-21).

An observation table may carry a ``replicate`` column: then every replicate is an observation of its own, and the
loss sums over all of them. Everything derived from the data -- the initial state, the kinase and TF drives, the
bounds, the baselines -- needs one value per (entity, site, time, condition) and takes the **replicate mean**.

So a run on replicate data does two things, both here:

1. ``means(df)``: the table with one row per key, ``fc`` the mean over its replicates. The run's whole data pipeline
   (filters, drives, initial state, bounds) works on these, exactly as on data without replicates.
2. ``restore(kept, full)``: at the end, the loss gets the full replicate rows back, for the keys the pipeline kept.

A table without a ``replicate`` column passes through both unchanged (the same object for ``means``), so runs
without replicates are bit for bit what they were.
"""
from __future__ import annotations

import pandas as pd

#: the column that names a replicate
COLUMN = "replicate"
#: columns that are values, not keys
_VALUES = ("fc", "w")


def has(df) -> bool:
    """Whether ``df`` carries replicates."""
    return df is not None and COLUMN in getattr(df, "columns", ())


def keys(df) -> list[str]:
    """The key columns of an observation table without its replicate (entity, site, time, condition, state)."""
    return [c for c in df.columns if c not in (*_VALUES, COLUMN)]


def means(df):
    """The table with one row per key and ``fc`` the mean of its replicates; ``df`` itself without replicates.

    Args:
        df (pd.DataFrame | None): An observation table.

    Returns:
        pd.DataFrame | None: The replicate means, in the order of the keys' first appearance.
    """
    if not has(df):
        return df
    k = keys(df)
    out = df.groupby(k, sort=False, dropna=False, as_index=False)["fc"].mean()
    return out[[c for c in df.columns if c in out.columns]].reset_index(drop=True)


def restore(kept, full):
    """The rows of ``full`` (with replicates) whose key is in ``kept`` (replicate means that survived the pipeline).

    ``kept`` may have gained columns (``w``) and changed values (a normalisation is applied to ``full`` by the caller
    as well); the key columns decide. Without replicates in ``full`` it returns ``kept``.

    Args:
        kept (pd.DataFrame): The table after the pipeline (one row per key).
        full (pd.DataFrame | None): The same layer with its replicate rows.

    Returns:
        pd.DataFrame: The replicate rows of the kept keys, with ``kept``'s extra columns.
    """
    if not has(full) or kept is None:
        return kept
    k = [c for c in keys(full) if c in kept.columns]
    extra = [c for c in kept.columns if c not in full.columns]
    sel = kept[k + extra].drop_duplicates(subset=k)
    for c in k:  # one dtype on both sides of the join
        if full[c].dtype != sel[c].dtype:
            sel = sel.assign(**{c: sel[c].astype(full[c].dtype)})
    out = full.merge(sel, on=k, how="inner", sort=False)
    return out.reset_index(drop=True)


def counts(df) -> dict:
    """``{"rows", "keys", "replicates"}`` of a table, for the run's records."""
    if not has(df):
        n = 0 if df is None else int(len(df))
        return {"rows": n, "keys": n, "replicates": []}
    return {"rows": int(len(df)), "keys": int(len(df[keys(df)].drop_duplicates())),
            "replicates": sorted(map(str, pd.unique(df[COLUMN])))}
