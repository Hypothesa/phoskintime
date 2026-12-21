"""A small synthetic study folder for the tests (invented curves, no measurements).

Proteins P10001 (sites S-5, T-9), P10002 (site Y-3), kinase K10001 (also a measured protein), TF T10001 -> P10002.
Two replicates; optionally two conditions; optionally a ptmweave network; optionally the phospho layer from a
ptmcurve bundle.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.study import init

TIMES = [0.0, 0.5, 1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 240.0]
RNA_TIMES = [0.0, 30.0, 60.0, 120.0, 240.0]


def _c(t, amp, tau):
    t = np.asarray(t, float)
    return 1.0 + amp * (t / tau) * np.exp(1.0 - t / tau)


def _rows(entities, times, reps, conds, *, log2=False):
    rows = []
    for ci, cond in enumerate(conds):
        for ri, rep in enumerate(reps):
            for k, (ent, amp, tau) in enumerate(entities):
                v = _c(times, amp * (1 + 0.2 * ci), tau) * (1 + 0.01 * (ri - 0.5) * (k + 1))
                v[0] = 1.0
                vals = np.log2(v) if log2 else v
                rows.append({**ent, **({"condition": cond} if len(conds) > 1 else {}), "replicate": rep,
                             **{f"{t:g}": float(x) for t, x in zip(times, vals)}})
    return pd.DataFrame(rows)


PROTEINS = [({"protein": "P10001", "gene": "GENEA"}, 0.3, 30.0), ({"protein": "P10002", "gene": "GENEB"}, -0.2, 60.0),
            ({"protein": "K10001", "gene": "KINA"}, 0.5, 15.0), ({"protein": "T10001", "gene": "TFA"}, 0.4, 20.0)]
SITES = [({"protein": "P10001", "gene": "GENEA", "residue": "S", "position": 5, "ptm": "phospho"}, 0.8, 15.0),
         ({"protein": "P10001", "gene": "GENEA", "residue": "T", "position": 9, "ptm": "phospho"}, 0.5, 30.0),
         ({"protein": "P10002", "gene": "GENEB", "residue": "Y", "position": 3, "ptm": "phospho"}, 0.6, 5.0)]


def write_network(folder: Path, *, csv: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    nodes = pd.DataFrame([
        {"id": "P10001", "kind": "protein"}, {"id": "P10002", "kind": "protein"}, {"id": "K10001", "kind": "protein"},
        {"id": "T10001", "kind": "protein"}, {"id": "P99999", "kind": "protein"},
        {"id": "P10001-S-5-phospho", "kind": "site"}, {"id": "P10001-T-9-phospho", "kind": "site"},
        {"id": "P10002-Y-3-phospho", "kind": "site"}, {"id": "P10002-K-7-acetyl", "kind": "site"}])
    edges = pd.DataFrame([
        {"source_id": "K10001", "target_id": "P10001-S-5-phospho", "edge_type": "enzyme->site", "sign": 1},
        {"source_id": "K10001", "target_id": "P10001-T-9-phospho", "edge_type": "enzyme->site", "sign": 1},
        {"source_id": "K10001", "target_id": "P10002-Y-3-phospho", "edge_type": "enzyme->site", "sign": 1},
        {"source_id": "P99999", "target_id": "P10002-Y-3-phospho", "edge_type": "enzyme->site", "sign": -1},
        {"source_id": "K10001", "target_id": "P10002-K-7-acetyl", "edge_type": "enzyme->site", "sign": 1},
        {"source_id": "T10001", "target_id": "P10002", "edge_type": "tf->gene", "sign": 1},
        {"source_id": "P10001", "target_id": "P10002", "edge_type": "protein-protein", "sign": 0}])
    if csv:
        nodes.to_csv(folder / "nodes.csv", index=False)
        edges.to_csv(folder / "edges.csv", index=False)
    else:
        nodes.to_parquet(folder / "nodes.parquet", index=False)
        edges.to_parquet(folder / "edges.parquet", index=False)
    (folder / "manifest.json").write_text(json.dumps({"format": "ptmweave-network/1", "ptmweave_version": "test",
                                                      "licences": {"synthetic": "CC0"}}), encoding="utf-8")
    return folder


def write_ptmcurve(folder: Path, reps=("r1", "r2"), conds=("default",), *, contrasts: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for cond in conds:
        for ri, rep in enumerate(reps):
            for ent, amp, tau in SITES:
                sid = f"{ent['protein']}-{ent['residue']}-{ent['position']}-phospho"
                v = _c(TIMES, amp, tau) * (1 + 0.01 * ri)
                v[0] = 1.0
                for t, x in zip(TIMES, v):
                    rows.append({"site_id": sid, "condition": cond, "replicate": rep, "time": t / 60.0,
                                 "value": float(np.log2(x) + 20.0), "sigma": "", "used": "true",
                                 "tech_replicate": ""})
    rows.append({**rows[0], "value": 99.0, "used": "false"})  # an outlier the bundle marks unused
    pd.DataFrame(rows).to_csv(folder / "observations.csv", index=False)
    series = sorted({(r["site_id"], r["condition"]) for r in rows})
    if contrasts:  # the reference time of the fold changes (ptmcurve statistics)
        pd.DataFrame([{"site_id": s, "condition": c, "time": t / 60.0, "ref_time": 0.0, "is_ref": t == 0.0,
                       "contrast_mean": 123.0} for s, c in series for t in TIMES]).to_csv(folder / "contrasts.csv",
                                                                                         index=False)
    # series.csv baseline is a decoy: PhosKinTime never reads it
    pd.DataFrame([{"site_id": s, "condition": c, "baseline": 1000.0} for s, c in series]).to_csv(
        folder / "series.csv", index=False)
    (folder / "metadata.json").write_text(json.dumps({"package": "ptmcurve", "version": "0.4.0", "format_version": 2,
                                                      "dataset": {"time_unit": "h", "value_type": "log2_intensity"}}),
                                          encoding="utf-8")
    return folder


def write_study(root, *, network: bool = True, conditions=("default",), reps=("r1", "r2"), ptmcurve: bool = False,
                log2_protein: bool = False) -> Path:
    """A synthetic study folder; returns its folder."""
    root = Path(root)
    init(root, network=network)
    conds = list(conditions)
    with pd.ExcelWriter(root / "data.xlsx") as xw:
        _rows([({"protein": "P10001", "gene": "GENEA"}, 0.2, 60.0), ({"protein": "P10002", "gene": "GENEB"}, 0.3, 30.0),
               ({"protein": "K10001", "gene": "KINA"}, 0.1, 30.0), ({"protein": "T10001", "gene": "TFA"}, 0.2, 30.0)],
              RNA_TIMES, reps, conds).to_excel(xw, sheet_name="mrna", index=False)
        _rows(PROTEINS, TIMES, reps, conds, log2=log2_protein).to_excel(xw, sheet_name="protein", index=False)
        if not ptmcurve:
            _rows(SITES, TIMES, reps, conds).to_excel(xw, sheet_name="phospho", index=False)
        meta = [("mrna", "min", "linear_fc"), ("protein", "min", "log2_fc" if log2_protein else "linear_fc")]
        if not ptmcurve:
            meta.append(("phospho", "min", "linear_fc"))
        pd.DataFrame(meta, columns=["sheet", "time_unit", "value_type"]).to_excel(xw, sheet_name="meta", index=False)
        if len(conds) > 1:
            pd.DataFrame({"condition": conds, "description": [f"condition {c}" for c in conds]}).to_excel(
                xw, sheet_name="conditions", index=False)
    if ptmcurve:
        write_ptmcurve(root / "ptmcurve" / "sites", reps=reps, conds=conds if len(conds) > 1 else ("default",))
        mech = root / "mechanism.toml"
        mech.write_text(mech.read_text(encoding="utf-8").replace('sheet = "phospho"', 'bundle = "ptmcurve/sites"', 1),
                        encoding="utf-8")
    if network:
        write_network(root / "network")
    cfg = root / "config.toml"
    text = cfg.read_text(encoding="utf-8")
    for k, v in (("n_starts", "1"), ("profile_likelihood", "false"), ("cores", "1")):
        import re
        text = re.sub(rf"(?m)^{k}\s*=.*$", f"{k} = {v}", text, count=1)
    cfg.write_text(text, encoding="utf-8")
    return root
