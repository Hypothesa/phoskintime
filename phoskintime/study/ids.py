"""Entity identifiers of a study (owner decision 2026-12-21).

The canonical key across the ecosystem is ptmweave's id:

- a protein is its accession (``P04637``);
- a site is ``PROTEIN-RESIDUE-POSITION-PTM`` (``P04637-S-15-phospho``).

PhosKinTime joins data and network **only** on this id. Gene names are display only: they are kept in the study's
entity table (``entities.csv``) and never matched.

Inside the engine a protein is the accession and a site is ``RESIDUE_POSITION`` (``S_15``), PhosKinTime's own site
name; ``to_engine`` and ``from_engine`` convert. The PTM type of a site is its sheet's ``ptm`` column (any type
works; the mechanism's ``[[observables]] where`` selects which type feeds a layer).

A data row names its entity by readable columns (``protein``, ``residue``, ``position``, ``ptm``, optionally
``gene``) and, optionally, by ``ptm_id``. If ``ptm_id`` is present it wins; a row whose readable columns disagree
with its ``ptm_id`` is an error.
"""
from __future__ import annotations

import re

#: ptmweave's PTM names (``ptmweave.ids.PTM_ALIASES``) and the spellings accepted for them, lower-cased
PTM_ALIASES = {
    "phospho": ("phospho", "phosphorylation", "p", "ph", "phosphorylated"),
    "acetyl": ("acetyl", "acetylation", "ac"),
    "ubiquitin": ("ubiquitin", "ubiquitination", "ubiquitylation", "ub", "ubi"),
    "sumo": ("sumo", "sumoylation"),
    "methyl": ("methyl", "methylation", "me"),
    "glcnac": ("glcnac", "o-glcnac", "o-glcnac glycosylation", "o-linked glycosylation"),
    "nglyco": ("nglyco", "n-linked glycosylation"),
    "nitrosyl": ("nitrosyl", "nitrosylation", "s-nitrosylation"),
    "palmitoyl": ("palmitoyl", "palmitoylation", "s-palmitoylation"),
    "hydroxyl": ("hydroxyl", "hydroxylation"),
    "succinyl": ("succinyl", "succinylation"),
    "sulfation": ("sulfation", "sulfo", "sulfonation"),
    "crotonyl": ("crotonyl", "crotonylation"),
    "malonyl": ("malonyl", "malonylation"),
    "neddyl": ("neddyl", "neddylation"),
    "citrullin": ("citrullin", "citrullination"),
    "adpribosyl": ("adpribosyl", "adp-ribosylation"),
    "carbonyl": ("carbonyl", "carbonylation"),
    "cleavage": ("cleavage", "proteolytic cleavage"),
}
_PTM = {alias: name for name, aliases in PTM_ALIASES.items() for alias in aliases}
RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")
_SITE = re.compile(r"^(?P<protein>[^-\s]+)-(?P<residue>[A-Z])-(?P<position>[1-9][0-9]*)-(?P<ptm>[a-z]+)$")
_ENGINE_SITE = re.compile(r"^(?P<residue>[A-Z])_(?P<position>[1-9][0-9]*)$")


class IdError(ValueError):
    """An identifier that is not canonical, or readable columns that contradict a ``ptm_id``."""


def ptm_name(text) -> str:
    """The canonical PTM name of a spelling.

    Raises:
        IdError: An unknown spelling.
    """
    name = _PTM.get(str(text).strip().lower())
    if name is None:
        raise IdError(f"unknown PTM type {text!r}; known: {sorted(PTM_ALIASES)}")
    return name


def site_id(protein: str, residue: str, position, ptm: str) -> str:
    """The canonical site id ``PROTEIN-RESIDUE-POSITION-PTM``.

    Raises:
        IdError: A residue that is not one letter, a position that is not a positive integer, an unknown PTM, or a
            protein with a ``-`` or blank (it would not split back).
    """
    protein, residue = str(protein).strip(), str(residue).strip().upper()
    if not protein or "-" in protein or "_" in protein or any(c.isspace() for c in protein):
        raise IdError(f"protein {protein!r}: an accession without '-', '_' or blanks is needed")
    if residue not in RESIDUES:
        raise IdError(f"residue {residue!r} of {protein}: one amino-acid letter is needed")
    try:
        pos = int(float(position))
    except (TypeError, ValueError):
        raise IdError(f"position {position!r} of {protein}: an integer is needed") from None
    if pos < 1 or float(position) != pos:
        raise IdError(f"position {position!r} of {protein}: a positive integer is needed")
    return f"{protein}-{residue}-{pos}-{ptm_name(ptm)}"


def parse(node_id: str) -> dict:
    """The parts of a canonical id: ``{kind, protein, residue, position, ptm}`` (protein ids: kind "protein").

    Raises:
        IdError: Not a canonical id.
    """
    text = str(node_id).strip()
    m = _SITE.match(text)
    if m:
        if m["ptm"] not in PTM_ALIASES:
            raise IdError(f"{node_id!r}: unknown PTM type {m['ptm']!r}")
        return {"kind": "site", "protein": m["protein"], "residue": m["residue"], "position": int(m["position"]),
                "ptm": m["ptm"]}
    if text and "-" not in text and "_" not in text and not any(c.isspace() for c in text):
        return {"kind": "protein", "protein": text, "residue": None, "position": None, "ptm": None}
    raise IdError(f"not a canonical id: {node_id!r} (a protein accession without '-', '_' or blanks, or "
                  "PROTEIN-RESIDUE-POSITION-PTM)")


def to_engine(node_id: str) -> tuple[str, str]:
    """``(protein, psite)`` of the engine for a canonical id; psite ``""`` for a protein."""
    p = parse(node_id)
    return (p["protein"], "") if p["kind"] == "protein" else (p["protein"], f"{p['residue']}_{p['position']}")


def from_engine(protein: str, psite: str = "", ptm: str = "phospho") -> str:
    """The canonical id of an engine ``(protein, psite)``."""
    if not psite:
        return str(protein)
    m = _ENGINE_SITE.match(str(psite))
    if not m:
        raise IdError(f"site {psite!r} of {protein}: not RESIDUE_POSITION")
    return site_id(protein, m["residue"], m["position"], ptm)


def row_id(row: dict, *, site: bool, where: str) -> str:
    """The canonical id of one data row from its readable columns and optional ``ptm_id``.

    Args:
        row (dict): The row's ``protein`` and, for a site, ``residue``, ``position``, ``ptm``; optionally ``ptm_id``.
        site (bool): The row is a site (a PTM sheet).
        where (str): The row's place, for messages (``data.xlsx sheet phospho row 7``).

    Returns:
        str: The canonical id.

    Raises:
        IdError: No usable id, or readable columns that contradict ``ptm_id``.
    """
    given = row.get("ptm_id")
    given = None if given is None or str(given).strip() in ("", "nan", "None") else str(given).strip()
    readable = None
    protein = row.get("protein")
    has_protein = protein is not None and str(protein).strip() not in ("", "nan", "None")
    if has_protein:
        try:
            readable = site_id(protein, row.get("residue"), row.get("position"), row.get("ptm")) if site \
                else parse(str(protein).strip())["protein"]
        except IdError as err:
            if given is None:
                raise IdError(f"{where}: {err}") from None
            readable = None
            if any(str(row.get(c, "")).strip() not in ("", "nan", "None") for c in ("residue", "position", "ptm")):
                raise IdError(f"{where}: ptm_id {given!r} and readable columns that do not form an id ({err})") \
                    from None
    if given is not None:
        try:
            kind = parse(given)["kind"]
        except IdError as err:
            raise IdError(f"{where}: {err}") from None
        if (kind == "site") != site:
            raise IdError(f"{where}: ptm_id {given!r} is a {kind} id in a {'site' if site else 'protein'} sheet")
        if readable is not None and readable != given:
            raise IdError(f"{where}: ptm_id {given!r} and the readable columns ({readable!r}) disagree")
        return given
    if readable is None:
        raise IdError(f"{where}: no protein and no ptm_id")
    return readable
