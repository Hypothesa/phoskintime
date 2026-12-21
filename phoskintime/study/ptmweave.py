"""The ptmweave network of a study (``ptmweave-network/1``; INTEGRATION.md P-1, P-3).

A network folder holds ``nodes`` and ``edges`` (``.parquet``, or ``.csv`` for readers without pyarrow) and
``manifest.json``. The adapter turns it into the engine's two edge tables, joining on the canonical id only:

- ``enzyme->site`` edges with sign +1 to a phospho site become kinase -> site edges (``GeneID, Psite, Kinase``);
- ``tf->gene`` edges become TF -> target edges (``Source, Target``; a sign of -1 is recorded as the edge's sign);
- everything else is reported, not used: phosphatase edges (``enzyme->site``, sign -1), sites of other PTM types
  (no mechanism reads them as kinase edges yet), ``ptm<->ptm`` and ``protein-protein`` edges.

The record lists the network's entities the data do not have, and the data's entities the network does not have
(``unmatched``), the counts of every kind of edge left out, and the manifest's licence summary
(``network_provenance``), with the sha256 of every file. Each edge's ``source_db`` must have an entry in the
manifest's ``sources`` with its ``score_kind`` (``count``, ``none``, ...): a score means nothing without it. The
record lists, per source, its score_kind and score_range and how many of its edges were used; the score is not a
weight (every edge used has weight 1, P-1).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from phoskintime.study import ids

FORMAT = "ptmweave-network/1"


class NetworkError(ValueError):
    """A network folder that is not ptmweave format 1."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _table(folder: Path, name: str) -> tuple[pd.DataFrame, Path]:
    pq, csv = folder / f"{name}.parquet", folder / f"{name}.csv"
    if pq.is_file():
        return pd.read_parquet(pq), pq
    if csv.is_file():
        return pd.read_csv(csv, dtype=str, keep_default_na=False), csv
    raise NetworkError(f"network {folder}: no {name}.parquet or {name}.csv")


def read(folder: Path) -> dict:
    """The network's nodes, edges and manifest, with the files' sha256s."""
    folder = Path(folder)
    man_path = folder / "manifest.json"
    if not man_path.is_file():
        raise NetworkError(f"network {folder}: no manifest.json")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    fmt = str(manifest.get("format", ""))
    if fmt and fmt != FORMAT:
        raise NetworkError(f"network {folder}: format {fmt!r}; this version reads {FORMAT!r}")
    nodes, n_path = _table(folder, "nodes")
    edges, e_path = _table(folder, "edges")
    need = {"source_id", "target_id", "edge_type"}
    if need - set(edges.columns):
        raise NetworkError(f"network {folder}: edges lack {sorted(need - set(edges.columns))}")
    files = {p.name: _sha256(p) for p in (man_path, n_path, e_path)}
    return {"nodes": nodes, "edges": edges, "manifest": manifest, "files": files}


def _sign(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def adapt(net: dict, *, data_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The engine's kinase and TF edge tables of a network, and the adapter's record.

    Args:
        net (dict): ``read``'s result.
        data_ids (set[str]): The canonical ids of the study's data (proteins and sites).

    Returns:
        tuple: (kinase edges ``GeneID, Psite, Kinase``, TF edges ``Source, Target[, Sign]``, record).

    Raises:
        NetworkError: An edge whose ids are not canonical.
    """
    edges = net["edges"]
    sources = net["manifest"].get("sources") or {}
    by_source = {}  # source_db -> its manifest's score_kind / score_range and the edges of it used and left out
    if "score" in edges.columns and "source_db" not in edges.columns:
        raise NetworkError("network edges have a score but no source_db: the manifest's score_kind of each source "
                           "says what a score means")
    if "source_db" in edges.columns:
        for src in sorted(set(map(str, edges["source_db"]))):
            entry = sources.get(src)
            if not isinstance(entry, dict) or "score_kind" not in entry:
                raise NetworkError(f"network edges of source {src!r}: the manifest's sources.{src} gives no score_kind "
                                   "(a score is read with its kind, never from the score column alone)")
            by_source[src] = {"score_kind": entry["score_kind"], "score_range": entry.get("score_range"),
                              "licence": entry.get("licence"), "non_commercial": entry.get("non_commercial"),
                              "edges_used": 0, "edges_left_out": 0, "evidence_class": {}}
    kin_rows, tf_rows = [], []
    left = {"phosphatase": 0, "other_ptm": 0, "ptm<->ptm": 0, "protein-protein": 0, "unsigned_enzyme": 0,
            "other": 0}
    used_ids = set()
    for r in edges.itertuples(index=False):
        et, s, t = str(r.edge_type), str(r.source_id), str(r.target_id)
        n_before = len(kin_rows) + len(tf_rows)
        sign = _sign(getattr(r, "sign", 1))
        try:
            ps, pt = ids.parse(s), ids.parse(t)
        except ids.IdError as err:
            raise NetworkError(f"network edge {s} -> {t}: {err}") from None
        if et == "enzyme->site":
            if pt["kind"] != "site" or ps["kind"] != "protein":
                left["other"] += 1
            elif pt["ptm"] != "phospho":
                left["other_ptm"] += 1
            elif sign < 0:
                left["phosphatase"] += 1
            elif sign == 0:
                left["unsigned_enzyme"] += 1
            else:
                prot, psite = ids.to_engine(t)
                kin_rows.append({"GeneID": prot, "Psite": psite, "Kinase": ps["protein"]})
                used_ids.update({s, t, prot})
        elif et == "tf->gene":
            if ps["kind"] != "protein" or pt["kind"] != "protein":
                left["other"] += 1
                continue
            tf_rows.append({"Source": ps["protein"], "Target": pt["protein"], "Sign": sign})
            used_ids.update({s, t})
        elif et in left:
            left[et] += 1
        else:
            left["other"] += 1
        src = getattr(r, "source_db", None)
        if src is not None:
            rec_s = by_source[str(src)]
            rec_s["edges_used" if len(kin_rows) + len(tf_rows) > n_before else "edges_left_out"] += 1
            ev = str(getattr(r, "evidence_class", "") or "")
            rec_s["evidence_class"][ev] = rec_s["evidence_class"].get(ev, 0) + 1
    kin = pd.DataFrame(kin_rows, columns=["GeneID", "Psite", "Kinase"])
    if len(kin):  # input2: one row per site, its kinases as {K1, K2}
        kin = (kin.drop_duplicates().groupby(["GeneID", "Psite"], sort=True)["Kinase"]
               .agg(lambda k: "{" + ", ".join(sorted(set(k))) + "}").reset_index())
    tf = pd.DataFrame(tf_rows, columns=["Source", "Target", "Sign"]).drop_duplicates(subset=["Source", "Target"])
    net_ids = set(map(str, net["nodes"]["id"])) if "id" in net["nodes"].columns else used_ids
    data_sites = {i for i in data_ids if "-" in i}
    rec = {"format": FORMAT, "files_sha256": net["files"],
           "edges_used": {"kinase_site": int(len(kin_rows)), "tf_gene": int(len(tf))},
           "edges_left_out": left,
           # per source its score_kind and score_range from the manifest; the score is recorded, never a weight (P-1:
           # every edge used has weight 1)
           "edge_sources": by_source, "score_used_as_weight": False,
           "unmatched": {"network_only": sorted(net_ids - data_ids),
                         "data_only": sorted(data_ids - net_ids),
                         "data_sites_without_kinase_edge": sorted(data_sites - used_ids)},
           "network_provenance": {k: net["manifest"].get(k) for k in
                                  ("ptmweave_version", "created", "sources", "filters", "licences", "counts")
                                  if k in net["manifest"]}}
    return kin, tf.reset_index(drop=True), rec
