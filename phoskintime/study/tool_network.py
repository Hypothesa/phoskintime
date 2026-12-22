"""Was a KinOpt or TFOpt result fitted on the study's network? (owner decision 2026-12-22).

A study may give PhosKinTime a KinOpt or TFOpt result (``[study] kinopt`` / ``tfopt``: a run bundle or a result
workbook). Its weights belong to the network the tool was fitted on, so a result fitted on another network is
refused. The comparison is on ``edges_sha256``, as both tools record it (KinOpt a80b965, TFOpt 00ef0ae; bundle
contract 1.1):

- ``edges_sha256`` is the sha256 of the bytes of the network's edge table that the tool read, and ``edges_file`` its
  name: ``edges.parquet`` if the network folder has it, else ``edges.csv``. A bundle records both in its manifest's
  ``network_provenance``; a workbook in its "Metadata" sheet as ``network_edges_sha256`` (and
  ``network_edges_file``, if written).
- The study's side is the sha256 of the same file of its network folder (``network_record.reference.files_sha256``:
  for a network stored by reference, the sha256 recorded in ``network_reference.json``, which the folder's files must
  match). Without ``edges_file`` the tools' own rule picks the file: ``edges.parquet`` if the study's network has it,
  else ``edges.csv``.
- ``input.sha256`` of the network's manifest is not compared: it covers only the entity list the network was built
  from, and two networks from one entity list may have different edges.

A result without a recorded ``edges_sha256`` (bundle contract 1.0, an older workbook) cannot be compared: it is used,
with the warning ``network_not_compared``. A study without a network has nothing to compare.
``[study] allow_network_mismatch = true`` (``study run --allow-network-mismatch``) uses a mismatched result anyway and
records it (``network_mismatch_allowed``) in the study record, its warnings and so in the run's metadata, log and
bundle.

Entry points: ``check``, ``bundle_warnings``.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

EDGE_FILES = ("edges.parquet", "edges.csv")
TOOLS = ("kinopt", "tfopt")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class NetworkMismatch(ValueError):
    """A KinOpt or TFOpt result fitted on another network than the study's."""


def tool_record(path: Path) -> dict | None:
    """``{"edges_sha256", "edges_file"}`` a KinOpt/TFOpt result records for its network, or None if it records none.

    Args:
        path: A run bundle (``*.zip`` with ``<root>/manifest.json``) or a result workbook (its "Metadata" sheet).

    Raises:
        ValueError: The result names an ``edges_sha256`` that is not a sha256, or an ``edges_file`` that is not an
            edge table of the network format.
    """
    path = Path(path)
    if path.suffix.lower() == ".zip":  # a run bundle (*.kinopt.zip, *.tfopt.zip); an xlsx is a zip too
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.count("/") == 1 and n.endswith("/manifest.json")]
            if len(names) != 1:
                raise ValueError(f"{path}: a run bundle has one <root>/manifest.json; found {len(names)}")
            manifest = json.loads(z.read(names[0]))
            _verify_members(path, z, names[0].split("/", 1)[0], manifest)
        prov = manifest.get("network_provenance") or {}
        sha, name = prov.get("edges_sha256"), prov.get("edges_file")
        where = "manifest.json network_provenance"
        copy = (manifest.get("_members") or {}).get(f"provenance/network/{name or ''}")
        if sha not in (None, "") and name and copy is not None and copy != str(sha).strip().lower():
            raise ValueError(f"{path}: the bundle's copy of the network, provenance/network/{name}, has sha256 {copy}, "
                             f"not the network_provenance.edges_sha256 {sha} it records: the bundle is inconsistent")
    else:
        import pandas as pd

        from phoskintime.common.external_results import _read_metadata_sheet

        with pd.ExcelFile(path) as xls:
            meta = _read_metadata_sheet(xls) or {}
        sha, name = meta.get("network_edges_sha256"), meta.get("network_edges_file")
        where = "Metadata sheet network_edges_sha256"
    if sha in (None, ""):
        return None
    sha = str(sha).strip().lower()
    if not _SHA.match(sha):
        raise ValueError(f"{path}: {where} is {sha!r}, not a sha256 (64 hex digits)")
    if name not in (None, "") and str(name) not in EDGE_FILES:
        raise ValueError(f"{path}: edges_file {name!r} is not an edge table of the network ({list(EDGE_FILES)})")
    return {"edges_sha256": sha, "edges_file": str(name) if name not in (None, "") else None}


def _verify_members(path: Path, z: zipfile.ZipFile, root: str, manifest: dict) -> None:
    """Every member the bundle's manifest lists (``files``: path, sha256) is present with that sha256, so a bundle
    whose enclosed network (or any other member) was changed after it was written is refused, not only the tables a
    run reads (``read_external_bundle``). Fills ``manifest["_members"]`` with {path: sha256} of the members read."""
    import hashlib

    present = set(z.namelist())
    seen = {}
    for entry in manifest.get("files") or []:
        rel, want = str(entry.get("path", "")), str(entry.get("sha256", "")).lower()
        member = f"{root}/{rel}"
        if member not in present:
            raise ValueError(f"{path}: the manifest lists {rel}, which the bundle does not hold")
        got = hashlib.sha256(z.read(member)).hexdigest()
        if got != want:
            raise ValueError(f"{path}: member {rel} has sha256 {got}, not the manifest's {want}: the bundle was "
                             "changed after it was written")
        seen[rel] = got
    loose = sorted(m[len(root) + 1:] for m in present if m.startswith(f"{root}/provenance/network/")
                   and not m.endswith("/") and m[len(root) + 1:] not in seen)
    if loose:
        raise ValueError(f"{path}: {loose} are in the bundle but not in its manifest's files (no sha256 to check)")
    manifest["_members"] = seen


def _study_edges(files_sha256: dict, edges_file: str | None) -> tuple[str, str | None]:
    """(name, sha256) of the study's edge table the comparison uses (None: the study's network has no such file)."""
    name = edges_file or next((n for n in EDGE_FILES if n in files_sha256), EDGE_FILES[0])
    return name, files_sha256.get(name)


def check(tools: dict, network_record: dict | None, *, allow_mismatch: bool = False) -> tuple[dict, list[str]]:
    """Compare each KinOpt/TFOpt result of a study with the study's network.

    Args:
        tools: ``Study.tools`` (``kinopt`` / ``tfopt``: paths; ``kinopt_run_dir`` is not a result and is skipped).
        network_record: The study's ``network_record`` (None or ``{"label": "no network"}`` without a network).
        allow_mismatch: Use a mismatched result anyway (``[study] allow_network_mismatch``).

    Returns:
        tuple: ``({tool: record}, warnings)``. A record has ``status`` (``match``, ``mismatch_allowed``,
        ``not_compared`` or ``no_network``), the tool's ``edges_sha256`` and ``edges_file``, and the study's
        ``study_edges_sha256`` and ``study_edges_file``.

    Raises:
        NetworkMismatch: A result's ``edges_sha256`` differs from the study's and ``allow_mismatch`` is false.
    """
    files = ((network_record or {}).get("reference") or {}).get("files_sha256")
    out, warnings = {}, []
    for tool in TOOLS:
        if tool not in tools:
            continue
        path = Path(tools[tool])
        rec = tool_record(path)
        if files is None:
            out[tool] = {"status": "no_network", **(rec or {})}
            continue
        if rec is None:
            out[tool] = {"status": "not_compared"}
            warnings.append(f"network_not_compared: {tool} result {path.name} records no network edges_sha256 "
                            "(bundle contract 1.0 or an older workbook); it is used without knowing whether it was "
                            "fitted on the study's network")
            continue
        name, mine = _study_edges(files, rec["edges_file"])
        entry = {**rec, "study_edges_file": name, "study_edges_sha256": mine}
        if mine == rec["edges_sha256"]:
            out[tool] = {"status": "match", **entry}
            continue
        what = (f"{tool} result {path.name} was fitted on another network: its edges_sha256 {rec['edges_sha256']} "
                f"(of {rec['edges_file'] or name}) differs from the study's network/{name} "
                f"({mine if mine else 'not in the network folder'})")
        if not allow_mismatch:
            raise NetworkMismatch(f"{what}. Refit {tool} on the study's network, or set [study] "
                                  "allow_network_mismatch = true (study run --allow-network-mismatch) to use it anyway "
                                  "(recorded in the run)")
        out[tool] = {"status": "mismatch_allowed", **entry}
        warnings.append(f"network_mismatch_allowed: {what}; used because allow_network_mismatch is set")
    return out, warnings


def bundle_warnings(study_record: dict) -> list[dict]:
    """The run bundle's warnings (``{code, message}``) for the KinOpt/TFOpt results of a study's record
    (``study.json`` ``tool_networks``): ``network_mismatch_allowed`` and ``network_not_compared``."""
    out = []
    for tool, t in sorted((study_record.get("tool_networks") or {}).items()):
        if t.get("status") == "mismatch_allowed":
            out.append({"code": "network_mismatch_allowed", "message": (
                f"the {tool} result was fitted on another network (edges_sha256 {t.get('edges_sha256')} vs the "
                f"study's {t.get('study_edges_file')} {t.get('study_edges_sha256')}); used because "
                "allow_network_mismatch is set")})
        elif t.get("status") == "not_compared":
            out.append({"code": "network_not_compared", "message": (
                f"the {tool} result records no network edges_sha256; not compared with the study's network")})
    return out
