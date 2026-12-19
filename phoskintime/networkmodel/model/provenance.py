"""Where a parameter's value comes from (owner decision Q7, 2026-12-19): one label per parameter, every parameter of
every run and of every model without data, with the label's fields.

=============  ==================================================  =================================================
label          meaning                                             required fields
=============  ==================================================  =================================================
fitted         estimated in this run                               (none)
from_tool      KinOpt's or TFOpt's result workbook                 tool, sha256 (of the workbook), sheet
from_run       taken from another fitted run                       source_run, source_bundle_sha256, source_parameter
literature     from a publication                                  reference (DOI or PMID); note when converted
estimate       a considered judgement of the model's author        (reason optional)
placeholder    a stand-in with no meaning                          (none); viewers and registries flag it
prior_draw     drawn from the declared prior                       seed, prior, draw_index
derived        computed by a rule (initial = "..." at t0)          rule
=============  ==================================================  =================================================

There is no default label: a value without one is an error, a value of the mechanism file included
(``[[parameters]] value_source``). ``user`` is not a label (``estimate`` or ``placeholder``). ``fitted``,
``prior_draw`` and ``derived`` are set by PhosKinTime only: ``prior_draw`` by ``phoskintime build
--draw-from-prior``, which records the seed, the prior and the draw index. A fitted run labels a parameter it does not
estimate by why: held at its start value (no influence on the data, read by no formula) is ``placeholder``, a
``[[bounds]]`` fix is ``estimate`` with its reason, a held group of the mechanism file has its ``value_source`` or,
from KinOpt's β, ``from_tool``.

A literature reference is checked for its syntax only (``doi:10.NNNN/...`` or ``10.NNNN/...``, ``pmid:NNNN`` or
digits), never resolved online.

The rows are the bundle's table ``parameter_provenance`` (``COLUMNS``); the manifest has the counts per label.

Entry points: ``entry`` (one label with its fields, checked), ``row``, ``frame``, ``counts``.
"""
from __future__ import annotations

import re

#: the file a run (and a model without data) writes the table to, beside parameter_status.csv
FILE = "parameter_provenance.csv"
LABELS = ("fitted", "from_tool", "from_run", "literature", "estimate", "placeholder", "prior_draw", "derived")
#: the labels a file can give (the others PhosKinTime sets itself)
GIVEN = ("from_tool", "from_run", "literature", "estimate", "placeholder")
REQUIRED = {"from_tool": ("tool", "sha256", "sheet"),
            "from_run": ("source_run", "source_bundle_sha256", "source_parameter"),
            "literature": ("reference",), "prior_draw": ("seed", "prior", "draw_index"), "derived": ("rule",)}
FIELDS = ("reference", "note", "reason", "rule", "tool", "sha256", "sheet", "source_run", "source_bundle_sha256",
          "source_parameter", "seed", "prior", "draw_index")
#: the columns of the bundle table parameter_provenance
COLUMNS = ("parameter", "group", "provenance", *FIELDS)
_DOI = re.compile(r"^(doi:)?10\.\d{4,9}/\S+$", re.IGNORECASE)
_PMID = re.compile(r"^(pmid:)?\d{1,9}$", re.IGNORECASE)
_SHA = re.compile(r"^[0-9a-f]{64}$")


class ProvenanceError(ValueError):
    """A label that is missing, unknown or without its required fields."""


def entry(value, what: str, *, given: bool = True) -> dict:
    """One label with its fields, checked: ``value`` is a label or a table ``{label = ..., <field> = ...}``.

    Args:
        value: The label (str) or the table (dict).
        what (str): The parameter or group, for the messages.
        given (bool): A label from a file (``GIVEN`` only) or one PhosKinTime sets (every label).

    Returns:
        dict: ``{"provenance": label, <field>: value, ...}``.

    Raises:
        ProvenanceError: A missing or unknown label, a label a file cannot give, an unknown field, a missing
            required field, or a reference that is neither a DOI nor a PMID.
    """
    if value is None:
        raise ProvenanceError(f"{what}: no provenance label (there is no default; one of {list(GIVEN)})")
    fields = dict(value) if isinstance(value, dict) else {"label": value}
    label = fields.pop("label", None)
    if label == "user":
        raise ProvenanceError(f"{what}: 'user' is not a label; say 'estimate' (a considered judgement, optional "
                              "reason) or 'placeholder' (a stand-in with no meaning)")
    if label not in LABELS:
        raise ProvenanceError(f"{what}: provenance must be one of {list(GIVEN if given else LABELS)}, got {label!r}")
    if given and label not in GIVEN:
        how = "phoskintime build --draw-from-prior" if label == "prior_draw" else "PhosKinTime"
        raise ProvenanceError(f"{what}: {label!r} is set by {how}, not by a file")
    unknown = sorted(set(fields) - set(FIELDS))
    if unknown:
        raise ProvenanceError(f"{what}: unknown field(s) {unknown}; the fields are {list(FIELDS)}")
    missing = [f for f in REQUIRED.get(label, ()) if fields.get(f) in (None, "")]
    if missing:
        raise ProvenanceError(f"{what}: {label} needs {missing}")
    ref = fields.get("reference")
    if ref is not None and not (_DOI.match(str(ref)) or _PMID.match(str(ref))):
        raise ProvenanceError(f"{what}: reference {ref!r} is neither a DOI (10.NNNN/...) nor a PMID (digits)")
    for key in ("sha256", "source_bundle_sha256"):
        if fields.get(key) is not None and not _SHA.match(str(fields[key])):
            raise ProvenanceError(f"{what}: {key} must be 64 lowercase hex digits, got {fields[key]!r}")
    return {"provenance": label, **fields}


def row(parameter: str, group, e: dict) -> dict:
    """One row of the table (``COLUMNS``): the parameter, its group and its label's fields.

    Args:
        parameter (str): The parameter name (``group[entity]``).
        group (str | None): Its group.
        e (dict): Its provenance entry (`entry`: ``provenance`` and the label's fields).

    Returns:
        dict: The row; ``source_parameter = "same"`` is written as the parameter's own name.
    """
    out = {"parameter": parameter, "group": group, "provenance": e["provenance"]}
    for f in FIELDS:
        v = e.get(f)
        out[f] = parameter if f == "source_parameter" and v == "same" else v
    return out


def frame(rows):
    """The rows as the table (pandas), with every column of ``COLUMNS``; seed and draw_index as nullable ints.

    Args:
        rows (Iterable[dict]): Rows from `row`.

    Returns:
        pandas.DataFrame: The table ``parameter_provenance.csv`` holds (strings or None, two Int64 columns).
    """
    import pandas as pd

    df = pd.DataFrame(list(rows), columns=list(COLUMNS))
    for c in ("seed", "draw_index"):
        df[c] = pd.array(df[c], dtype="Int64")
    for c in COLUMNS:
        if c not in ("seed", "draw_index"):
            df[c] = df[c].astype(object).where(df[c].notna(), None)
            df[c] = [None if v is None else str(v) for v in df[c]]
    return df


def counts(rows) -> dict:
    """Label -> number of parameters, in ``LABELS`` order (labels without a parameter left out).

    Args:
        rows (Iterable[dict]): Rows with ``provenance``.

    Returns:
        dict[str, int]: The counts (the manifest's ``value_provenance``).
    """
    n = {}
    for r in rows:
        n[r["provenance"]] = n.get(r["provenance"], 0) + 1
    return {k: n[k] for k in LABELS if k in n}
