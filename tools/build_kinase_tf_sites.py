#!/usr/bin/env python
"""Kinase -> TF-phosphosite network from OmniPath enzyme-substrate data, and its time-series coverage.

Archived from the analysis behind the future-goal issue "Extend the kinase network with kinase -> TF phosphosite edges;
model TFs as substrates in networkmodel" (#87). Not part of the library and not run by any workflow. The output is
derived from third-party databases with their own licences (OmniPath's per-resource metadata is written next to it):
it goes to the git-ignored `networks/` folder and is never committed.

Needs `omnipath`, `pandas`, `requests`, `openpyxl` and `tabulate`, in an environment outside the project (the project
does not depend on them):
    python -m venv ~/.cache/netbuild && ~/.cache/netbuild/bin/pip install omnipath pandas openpyxl tabulate
    ~/.cache/netbuild/bin/python tools/build_kinase_tf_sites.py --tfopt <tfopt_results.xlsx>

Reads (never modifies) data/input1-4.csv and the TFOpt results workbook (read in place, not copied); writes only into
the output folder (default networks/kinase_tf_sites/). Source: omnipath.requests.Enzsub
(https://github.com/saezlab/omnipath, https://omnipath.readthedocs.io/en/latest/api.html).

See Also:
    - [OmniPath](https://github.com/saezlab/omnipath) ([Türei et al. 2016](https://doi.org/10.1038/nmeth.4077); [Türei et al. 2021](https://doi.org/10.15252/msb.20209923)):
      [docs](https://omnipath.readthedocs.io/en/latest/), [tutorial](https://omnipath.readthedocs.io/en/latest/api.html)
"""
import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

import omnipath
import pandas as pd
import requests
from omnipath.requests import Enzsub

from phoskintime.networkmodel.data.time_columns import parse_time_header  # time columns (N37)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "networks" / "kinase_tf_sites"
DATA = ROOT / "data"
TFOPT = None  # set from --tfopt: the TFs TFOpt used (sheets "Alpha Values", "Beta Values")
omnipath.options.timeout = 600.0

REQUEST = dict(organisms="human", genesymbols=True, modification="phosphorylation",
               fields=["sources", "references", "curation_effort"])


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kinase_set(text: str) -> list:
    return [k.strip() for k in re.sub(r"[{}\"]", "", str(text)).split(",") if k.strip()]


def fmt_set(kinases) -> str:
    return "{" + ",".join(sorted(set(kinases))) + "}"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().isoformat()
    i1 = pd.read_csv(DATA / "input1.csv")
    i2 = pd.read_csv(DATA / "input2.csv")
    i3 = pd.read_csv(DATA / "input3.csv")
    i4 = pd.read_csv(DATA / "input4.csv")
    for df, col in ((i1, "GeneID"), (i2, "GeneID"), (i3, "GeneID"), (i4, "Source"), (i4, "Target")):
        df[col] = df[col].astype(str).str.upper()
    tfs = sorted(set(i4.Source))
    t1 = [c for c in i1.columns if parse_time_header(c) is not None]
    t3 = [c for c in i3.columns if parse_time_header(c) is not None]

    # ---- 1. download -------------------------------------------------------------------------------------------
    raw = Enzsub.get(**REQUEST)
    raw.to_csv(OUT / "omnipath_enzsub_human_phosphorylation_raw.csv", index=False)
    raw_commercial = Enzsub.get(**REQUEST, license="commercial")
    res = requests.get("https://omnipathdb.org/resources?format=json", timeout=300).json()
    (OUT / "omnipath_resources.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    columns = list(raw.columns)

    # ---- 2. edges ----------------------------------------------------------------------------------------------
    e = raw.copy()
    e["substrate"] = e["substrate_genesymbol"].astype(str).str.upper()
    e["kinase"] = e["enzyme_genesymbol"].astype(str).str.upper()
    e = e[e["substrate"].isin(tfs) & e["kinase"].notna() & ~e["kinase"].isin(["", "NAN"])]
    e["Psite"] = e["residue_type"].astype(str) + "_" + e["residue_offset"].astype(int).astype(str)
    e["n_references"] = pd.to_numeric(e["n_references"], errors="coerce").fillna(0).astype(int)
    edges = (e.rename(columns={"sources": "sources"})
             .loc[:, ["substrate", "Psite", "kinase", "sources", "n_sources", "n_primary_sources", "references",
                      "n_references", "curation_effort"]]
             .drop_duplicates(["substrate", "Psite", "kinase"])
             .assign(_off=lambda d: d.Psite.str.split("_").str[1].astype(int))
             .sort_values(["substrate", "_off", "kinase"]).drop(columns="_off").reset_index(drop=True))
    edges.to_csv(OUT / "edges_all.csv", index=False)

    def to_input2(sel: pd.DataFrame) -> pd.DataFrame:
        g = sel.groupby(["substrate", "Psite"])["kinase"].apply(fmt_set).reset_index()
        g["_off"] = g.Psite.str.split("_").str[1].astype(int)
        g = g.sort_values(["substrate", "_off"]).drop(columns="_off")
        return g.rename(columns={"substrate": "GeneID", "kinase": "Kinase"})

    ge2 = to_input2(edges[edges.n_sources >= 2])
    ge1 = to_input2(edges[edges.n_sources >= 1])
    ge2.to_csv(OUT / "input2_tf_sites.csv", index=False)
    ge1.to_csv(OUT / "input2_tf_sites_any.csv", index=False)

    base = i2.copy()
    base["Kinase"] = base["Kinase"].map(lambda s: sorted(kinase_set(s)))
    add = ge2.copy()
    add["Kinase"] = add["Kinase"].map(kinase_set)
    ext = pd.concat([base, add]).groupby(["GeneID", "Psite"], sort=False)["Kinase"].apply(
        lambda s: fmt_set(k for ks in s for k in ks)).reset_index()
    ext = ext[["GeneID", "Psite", "Kinase"]]
    ext.to_csv(OUT / "input2_extended.csv", index=False)

    # ---- 3. coverage -------------------------------------------------------------------------------------------
    prot = i1[i1.Psite.isna()].set_index("GeneID")
    phos = i1[i1.Psite.notna()].set_index(["GeneID", "Psite"])
    mrna = i3.set_index("GeneID")

    def series_info(frame, key, cols):
        if key not in frame.index:
            return False, 0, 0
        row = frame.loc[key, cols]
        row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
        n = int(row.notna().sum())
        return True, n, int(len(cols) - n)

    cur_kinases = {k for s in i2.Kinase for k in kinase_set(s)}
    own_sites = set(phos.index.get_level_values(0))
    prot_genes = set(prot.index)
    mrna_genes = set(mrna.index)
    tf_targets = i4.groupby("Source")["Target"].apply(set).to_dict()

    rows = []
    for r in edges.itertuples(index=False):
        s_meas, s_n, s_miss = series_info(phos, (r.substrate, r.Psite), t1)
        k_prot = r.kinase in prot_genes
        _, kp_n, kp_miss = series_info(prot, r.kinase, t1) if k_prot else (False, 0, 0)
        tf = r.substrate
        tg = tf_targets.get(tf, set())
        rows.append(dict(
            substrate=r.substrate, Psite=r.Psite, kinase=r.kinase, n_sources=r.n_sources,
            n_primary_sources=r.n_primary_sources, n_references=r.n_references,
            ge2=r.n_sources >= 2, ge1=True,
            site_measured=s_meas, site_n_timepoints=s_n, site_n_missing=s_miss,
            kinase_protein_measured=k_prot, kinase_protein_n_timepoints=kp_n, kinase_protein_n_missing=kp_miss,
            kinase_has_own_phosphosites=r.kinase in own_sites, kinase_in_current_input2=r.kinase in cur_kinases,
            tf_mrna_measured=tf in mrna_genes, tf_protein_measured=tf in prot_genes,
            tf_n_targets=len(tg), tf_n_targets_with_mrna=len(tg & mrna_genes),
            fully_observed=bool(s_meas and k_prot),
            kinase_no_protein=not k_prot, kinase_no_data=(not k_prot) and (r.kinase not in own_sites),
        ))
    cov = pd.DataFrame(rows)
    cov.to_csv(OUT / "coverage.csv", index=False)

    # ---- 4. summary --------------------------------------------------------------------------------------------
    tf_sites = set(phos.index.get_level_values(0)) & set(tfs)  # TFs with measured sites (34)
    abl2_tfs = ["NKX3-1", "NR1H3", "TP53"]
    L = ["# Coverage of the kinase -> TF-site network by time series", "",
         f"Edges from OmniPath Enzsub (human, phosphorylation), substrates restricted to the {len(tfs)} TFs of data/input4.csv "
         f"(Source). Download {today}, omnipath {omnipath.__version__}. Time series: data/input1.csv "
         f"(protein rows: empty Psite; phospho rows: Psite; {len(t1)} time points x1..x{len(t1)}), data/input3.csv (mRNA, "
         f"{len(t3)} time points), data/input2.csv (current kinase-site network, {len(i2)} rows).", "",
         f"TFs in input4: {len(tfs)}; with measured phosphosites in input1: {len(tf_sites)}; with a protein series: "
         f"{len(set(tfs) & prot_genes)}; with an mRNA series in input3: {len(set(tfs) & mrna_genes)}. Missing values in the "
         f"input1 phospho and protein series: {int(i1[t1].isna().sum().sum())}; in input3: {int(i3[t3].isna().sum().sum())}.", ""]
    summary = []
    for label, sel in (("n_sources >= 2", cov[cov.ge2]), ("n_sources >= 1", cov)):
        tf_any = set(sel.substrate)
        tf_meas = set(sel[sel.site_measured].substrate)
        tf_meas_kprot = set(sel[sel.site_measured & sel.kinase_protein_measured].substrate)
        d = dict(threshold=label, edges=len(sel), tfs_with_edge=len(tf_any), kinases=sel.kinase.nunique(),
                 sites=sel[["substrate", "Psite"]].drop_duplicates().shape[0],
                 edges_on_measured_site=int(sel.site_measured.sum()),
                 tfs_edge_on_measured_site=len(tf_meas), of_34_measured=len(tf_sites), of_189=len(tfs),
                 edges_kinase_protein_measured=int(sel.kinase_protein_measured.sum()),
                 edges_fully_observed=int(sel.fully_observed.sum()),
                 tfs_fully_observed=len(tf_meas_kprot),
                 edges_kinase_no_protein=int(sel.kinase_no_protein.sum()),
                 edges_kinase_no_data=int(sel.kinase_no_data.sum()),
                 kinases_not_in_input2=sel[~sel.kinase_in_current_input2].kinase.nunique(),
                 edges_new_kinase=int((~sel.kinase_in_current_input2).sum()),
                 kinases_with_protein=sel[sel.kinase_protein_measured].kinase.nunique(),
                 kinases_no_protein=sel[sel.kinase_no_protein].kinase.nunique(),
                 tfs_with_mrna=len(tf_any & mrna_genes), tfs_with_protein=len(tf_any & prot_genes))
        summary.append(d)
    sm = pd.DataFrame(summary).set_index("threshold").T
    L += ["## Summary", "", sm.to_markdown() if hasattr(sm, "to_markdown") else sm.to_string(), "",
          "Definitions: *on measured site* = a phospho series for (TF, Psite) in input1; *fully observed* = measured site AND the "
          "kinase has a protein series in input1; *kinase no protein* = no protein series (PhosKinTime would give it a flat "
          "drive unless it has its own phosphosites); *kinase no data* = neither a protein series nor own phosphosites; "
          "*not in input2* = not a kinase of the current data/input2.csv.", ""]

    # TF-level table
    tfrow = []
    for tf in tfs:
        sel2 = cov[(cov.substrate == tf) & cov.ge2]
        sel1 = cov[cov.substrate == tf]
        tg = tf_targets.get(tf, set())
        tfrow.append(dict(TF=tf, measured_sites=len(phos.loc[tf]) if tf in tf_sites else 0, protein=tf in prot_genes,
                          mrna=tf in mrna_genes, targets=len(tg), targets_with_mrna=len(tg & mrna_genes),
                          edges_ge1=len(sel1), edges_ge2=len(sel2),
                          edges_ge2_on_measured_site=int(sel2.site_measured.sum()),
                          edges_ge2_fully_observed=int(sel2.fully_observed.sum())))
    tft = pd.DataFrame(tfrow)
    tft.to_csv(OUT / "coverage_by_tf.csv", index=False)
    L += ["## TFs (coverage_by_tf.csv)", "",
          f"TFs with at least one edge: >=2 sources {int((tft.edges_ge2 > 0).sum())}, >=1 source {int((tft.edges_ge1 > 0).sum())} "
          f"(of {len(tfs)}). TFs with measured sites and at least one edge on a measured site: "
          f">=2 {int((tft.edges_ge2_on_measured_site > 0).sum())}, >=1 "
          f"{len(set(cov[cov.site_measured].substrate))} (of {len(tf_sites)}).", "",
          f"mRNA of the TFs' targets (input4 has {i4.Target.nunique()} distinct targets): "
          f"{len(set(i4.Target) & mrna_genes)} have an mRNA series in input3.", ""]

    # ABL2 subnetwork TFs
    L += ["## ABL2 subnetwork TFs (NKX3-1, NR1H3, TP53)", ""]
    for tf in abl2_tfs:
        meas = sorted(phos.loc[tf].index.tolist()) if tf in tf_sites else []
        sub = cov[cov.substrate == tf]
        L.append(f"**{tf}**: measured phosphosites in input1: {meas if meas else 'none'}; protein series: "
                 f"{'yes' if tf in prot_genes else 'no'}; mRNA series: {'yes' if tf in mrna_genes else 'no'}; "
                 f"edges with n_sources >= 1: {len(sub)} (>= 2: {int(sub.ge2.sum())}); "
                 f"on a measured site: {int(sub.site_measured.sum())}; fully observed (site and kinase protein): "
                 f"{int(sub.fully_observed.sum())}.")
        if len(sub):
            show = sub[sub.site_measured | sub.ge2][["Psite", "kinase", "n_sources", "site_measured", "site_n_timepoints",
                                                     "kinase_protein_measured", "kinase_in_current_input2",
                                                     "fully_observed"]]
            L += ["", show.to_markdown(index=False) if len(show) else "(no edge on a measured site or with >= 2 sources)", ""]
        else:
            L.append("")
    (OUT / "COVERAGE.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- 5. licences and provenance --------------------------------------------------------------------------------
    used = sorted({s for text in edges.sources for s in str(text).split(";")})
    lic_rows = []
    for name in used:
        info = res.get(name, {})
        lic = info.get("license", {}) or {}
        lic_rows.append(dict(resource=name, license=lic.get("name", "(none in metadata)"),
                             full_name=lic.get("full_name", ""), purpose=lic.get("purpose", ""),
                             attribution=lic.get("attrib", ""), sharing=lic.get("sharing", ""), url=lic.get("url", ""),
                             n_edges=int(edges.sources.map(lambda t, n=name: n in str(t).split(";")).sum())))
    lic_df = pd.DataFrame(lic_rows)
    lic_df.to_csv(OUT / "resource_licenses.csv", index=False)
    (OUT / "_run_info.json").write_text(json.dumps(dict(
        date=today, omnipath_version=omnipath.__version__, python=sys.version.split()[0], pandas=pd.__version__,
        request=REQUEST, columns_returned=columns, n_raw_rows=len(raw), n_raw_rows_license_commercial=len(raw_commercial),
        n_edges_all=len(edges), n_edges_ge2=int((edges.n_sources >= 2).sum()), n_resources_in_edges=len(used),
        n_resources_in_service=len(res)), indent=1))
    # ---- 6. evidence quality, licence subsets, ABL2 TFs (appended to COVERAGE.md) -----------------------------------
    lic = lic_df.set_index("resource")
    unrestricted = {n for n in lic.index if lic.loc[n, "purpose"] == "commercial" and lic.loc[n, "sharing"] == "free"}
    permissive_or_alike = {n for n in lic.index if lic.loc[n, "purpose"] == "commercial"}
    restricted = set(lic.index) - permissive_or_alike
    srcs = edges.sources.map(lambda t: set(str(t).split(";")))
    n_free = srcs.map(lambda s: len(s & unrestricted))
    n_comm = srcs.map(lambda s: len(s & permissive_or_alike))
    n_restr = srcs.map(lambda s: len(s & restricted))
    cov2 = cov.merge(edges[["substrate", "Psite", "kinase"]].assign(n_free=n_free, n_comm=n_comm, n_restr=n_restr),
                     on=["substrate", "Psite", "kinase"])
    Q = ["", "## Evidence quality", "",
         "`n_sources` counts every resource OmniPath lists, including resources derived from others (`*_ProtMapper`, "
         "`*_MIMP`) and text-mining or prediction resources, so one primary observation can be counted several times. "
         "`n_primary_sources` (OmniPath) counts primary resources only.", "",
         "| edges with | all | on a measured site | fully observed | kinase has protein |", "|---|---|---|---|---|"]
    for lab, m in (("n_sources >= 1", cov2.n_sources >= 1), ("n_sources >= 2", cov2.n_sources >= 2),
                   ("n_sources >= 3", cov2.n_sources >= 3), ("n_primary_sources >= 2", cov2.n_primary_sources >= 2),
                   ("n_primary_sources >= 3", cov2.n_primary_sources >= 3), ("n_references >= 1", cov2.n_references >= 1),
                   ("n_references >= 2", cov2.n_references >= 2)):
        s = cov2[m]
        Q.append(f"| {lab} | {len(s)} | {int(s.site_measured.sum())} | {int(s.fully_observed.sum())} | "
                 f"{int(s.kinase_protein_measured.sum())} |")
    sp = cov2[cov2.site_measured]
    Q += ["", f"Edges on a measured TF site ({len(sp)}): n_sources distribution "
          f"{sp.n_sources.value_counts().sort_index().to_dict()}; n_primary_sources "
          f"{sp.n_primary_sources.value_counts().sort_index().to_dict()}.", ""]
    Q += ["## Licence subsets (from OmniPath's resource metadata, resource_licenses.csv)", "",
          f"Resources in the edges: {len(used)}. By metadata: purpose `commercial` and sharing `free`: "
          f"{sorted(unrestricted)}; purpose `commercial` with share-alike: {sorted(permissive_or_alike - unrestricted)}; "
          f"purpose `academic` / `non_profit` (non-commercial): {sorted(restricted)}.", "",
          f"Edges with at least one source from a non-commercial resource: {int((n_restr >= 1).sum())} of {len(edges)}; "
          f"edges supported only by non-commercial resources: {int(((n_restr >= 1) & (n_comm == 0)).sum())}. "
          f"A network built only from the commercially usable resources would keep {int((n_comm >= 1).sum())} edges "
          f"(>= 1 such source) or {int((n_comm >= 2).sum())} edges (>= 2 such sources); from the `free` ones alone "
          f"{int((n_free >= 1).sum())} and {int((n_free >= 2).sum())}. The client's `license='commercial'` request returns "
          f"{len(raw_commercial)} of {len(raw)} rows, identical to the default request and still listing academic-only "
          f"resources (PhosphoSite, HPRD): the option does not filter this endpoint, so the per-resource metadata above is "
          f"what this report relies on.", ""]
    Q += ["## ABL2 TFs: kinases with a protein series and kinases of the current input2", ""]
    for tf in abl2_tfs:
        s = cov2[cov2.substrate == tf]
        for lab, m in (("n_sources >= 2", s.n_sources >= 2), ("n_primary_sources >= 2", s.n_primary_sources >= 2)):
            t = s[m]
            Q.append(f"- {tf}, {lab}: {len(t)} edges on {t.Psite.nunique()} sites by {t.kinase.nunique()} kinases; kinase has a "
                     f"protein series: {int(t.kinase_protein_measured.sum())} edges ({t[t.kinase_protein_measured].kinase.nunique()} "
                     f"kinases); kinase in the current input2: {int(t.kinase_in_current_input2.sum())} edges "
                     f"({sorted(t[t.kinase_in_current_input2].kinase.unique())}); measured site: {int(t.site_measured.sum())}.")
    with open(OUT / "COVERAGE.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(Q) + "\n")

    tfopt_alpha = pd.read_excel(TFOPT, "Alpha Values")
    tfopt_beta = pd.read_excel(TFOPT, "Beta Values")
    tfopt_tfs = set(tfopt_alpha["TF"].astype(str).str.upper()) | set(tfopt_beta["TF"].astype(str).str.upper())
    # ---- 6b. matching of the network to the phospho data (phospho_matching.csv) ------------------------------------------
    # One row per phospho series of a TF in data/input1.csv: does the network have kinase edges for exactly this site?
    # input1_row is the 0-based data row of input1.csv (header excluded). Near-miss columns help to spot offset or isoform
    # differences: the closest edge site with the same residue type and its distance in residues.
    ph = i1[i1.Psite.notna() & i1.GeneID.isin(tfs)].copy()
    ph["input1_row"] = ph.index
    cur = {(r.GeneID, r.Psite): kinase_set(r.Kinase) for r in i2.itertuples(index=False)}
    by_site2 = edges[edges.n_sources >= 2].groupby(["substrate", "Psite"])["kinase"].apply(sorted).to_dict()
    by_site1 = edges.groupby(["substrate", "Psite"])["kinase"].apply(sorted).to_dict()
    by_site_p2 = edges[edges.n_primary_sources >= 2].groupby(["substrate", "Psite"])["kinase"].apply(sorted).to_dict()
    sites_of = edges.groupby("substrate")["Psite"].apply(lambda s: sorted(set(s))).to_dict()
    mrows = []
    for r in ph.itertuples(index=False):
        key = (r.GeneID, r.Psite)
        k2, k1, kp = by_site2.get(key, []), by_site1.get(key, []), by_site_p2.get(key, [])
        res, off = r.Psite.split("_")
        near = [(abs(int(p.split("_")[1]) - int(off)), p) for p in sites_of.get(r.GeneID, [])
                if p.split("_")[0] == res and p != r.Psite]
        near_site, near_d = min(near) if near else ("", "")
        mrows.append(dict(
            GeneID=r.GeneID, Psite=r.Psite, input1_row=r.input1_row,
            n_timepoints=int(pd.Series([getattr(r, c) for c in t1]).notna().sum()),
            tf_protein_measured=r.GeneID in prot_genes, tf_mrna_measured=r.GeneID in mrna_genes,
            matched_n_sources_ge2=bool(k2), matched_n_sources_ge1=bool(k1), matched_n_primary_sources_ge2=bool(kp),
            n_kinases_ge2=len(k2), n_kinases_ge1=len(k1), n_kinases_primary_ge2=len(kp),
            kinases_ge2="{" + ",".join(k2) + "}" if k2 else "", kinases_ge1="{" + ",".join(k1) + "}" if k1 else "",
            kinases_primary_ge2="{" + ",".join(kp) + "}" if kp else "",
            kinases_ge2_with_protein="{" + ",".join(k for k in k2 if k in prot_genes) + "}" if k2 else "",
            tf_in_tfopt=r.GeneID in tfopt_tfs, in_current_input2=key in cur,
            nearest_edge_site_same_residue=near_site if not k1 else "", nearest_distance=near_d if not k1 else ""))
    match = pd.DataFrame(mrows).sort_values(["GeneID", "Psite"]).reset_index(drop=True)
    match.to_csv(OUT / "phospho_matching.csv", index=False)
    mt = ["", "## Matching to the phospho data (phospho_matching.csv)", "",
          f"{len(match)} phospho series of {match.GeneID.nunique()} TFs in input1. Matched to a network edge: "
          f"n_sources >= 2: {int(match.matched_n_sources_ge2.sum())} sites ({match[match.matched_n_sources_ge2].GeneID.nunique()} TFs); "
          f"n_sources >= 1: {int(match.matched_n_sources_ge1.sum())} ({match[match.matched_n_sources_ge1].GeneID.nunique()} TFs); "
          f"n_primary_sources >= 2: {int(match.matched_n_primary_sources_ge2.sum())} "
          f"({match[match.matched_n_primary_sources_ge2].GeneID.nunique()} TFs). Already in the current input2: "
          f"{int(match.in_current_input2.sum())}. Unmatched sites with an edge site of the same residue type within 3 residues: "
          f"{int(((~match.matched_n_sources_ge1) & (pd.to_numeric(match.nearest_distance, errors='coerce') <= 3)).sum())}."]
    with open(OUT / "COVERAGE.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(mt) + "\n")

    # ---- 6c. curated edges with time series on every participant (input2-style files) ---------------------------------
    # The current data/input2.csv holds only edges whose site has a phospho series, whose kinase has a protein series and
    # whose substrate has a protein series (94 of 94 edges). The same rule is applied here to the curated TF edges.
    # Curated = at least one expert-curated database: PhosphoSite, SIGNOR, HPRD, phosphoELM, dbPTM, Li2012, NCI-PID and
    # Reactome (also as processed by ProtMapper). Text-mining (REACH, Sparser, RLIMS-P, BEL-Large-Corpus, the ProtMapper
    # aggregate) and predictions or compilations (MIMP and every *_MIMP, KEA, PhosphoNetworks) do not count.
    curated_db = {"PhosphoSite", "SIGNOR", "HPRD", "phosphoELM", "dbPTM", "Li2012", "NCI-PID", "Reactome"}

    def curated_of(text):
        names = {s.replace("_ProtMapper", "") if s.endswith("_ProtMapper") and s != "ProtMapper" else s
                 for s in str(text).split(";")}
        return sorted(n for n in names if n in curated_db)

    cur_edges = edges.assign(curated_databases=edges.sources.map(lambda t: ";".join(curated_of(t))))
    cur_edges["n_curated_databases"] = cur_edges.curated_databases.map(lambda t: len(t.split(";")) if t else 0)
    cur_edges["site_measured"] = [(s, p) in phos.index for s, p in zip(cur_edges.substrate, cur_edges.Psite)]
    cur_edges["kinase_protein_measured"] = cur_edges.kinase.isin(prot_genes)
    cur_edges["substrate_protein_measured"] = cur_edges.substrate.isin(prot_genes)
    cur_edges["kinase_has_own_phosphosites"] = cur_edges.kinase.isin(own_sites)
    cur_edges["tf_in_tfopt"] = cur_edges.substrate.isin(tfopt_tfs)
    cur_edges["observed"] = (cur_edges.site_measured & cur_edges.kinase_protein_measured
                             & cur_edges.substrate_protein_measured & cur_edges.tf_in_tfopt)
    cur_edges.to_csv(OUT / "edges_curated_annotated.csv", index=False)
    n_not_in_tfopt = int((cur_edges.site_measured & cur_edges.kinase_protein_measured & cur_edges.substrate_protein_measured
                          & ~cur_edges.tf_in_tfopt & (cur_edges.n_curated_databases >= 1)).sum())
    sel1 = cur_edges[cur_edges.observed & (cur_edges.n_curated_databases >= 1)]
    sel2 = cur_edges[cur_edges.observed & (cur_edges.n_curated_databases >= 2)]
    to_input2(sel1).to_csv(OUT / "input2_tf_curated_observed.csv", index=False)
    to_input2(sel2).to_csv(OUT / "input2_tf_curated_observed_2db.csv", index=False)
    add1 = to_input2(sel1)
    add1["Kinase"] = add1["Kinase"].map(kinase_set)
    ext1 = pd.concat([base, add1]).groupby(["GeneID", "Psite"], sort=False)["Kinase"].apply(
        lambda s: fmt_set(k for ks in s for k in ks)).reset_index()[["GeneID", "Psite", "Kinase"]]
    ext1.to_csv(OUT / "input2_extended_curated_observed.csv", index=False)
    # time series of the new edges, in the format of data/input1.csv (values copied from it): the TF's site rows, the TF
    # and kinase protein rows, and the kinases' own phosphosite rows (their activity uses them)
    want = set(zip(sel1.substrate, sel1.Psite)) | {(g, None) for g in set(sel1.substrate) | set(sel1.kinase)} \
        | {(g, p) for g, p in phos.index if g in set(sel1.kinase)}
    key = [(g, None if pd.isna(p) else p) for g, p in zip(i1.GeneID, i1.Psite)]
    sub = i1[[k in want for k in key]]
    sub.to_csv(OUT / "input1_tf_curated_observed.csv", index=False)
    k_new = sorted(set(sel1.kinase) - cur_kinases)
    assert set(sel1.substrate) <= tfopt_tfs and set(sel2.substrate) <= tfopt_tfs
    ct = ["", "## Curated edges with time series on every participant", "",
          f"Only TFs that TFOpt used are kept: the {len(tfopt_tfs)} TFs of the `Alpha Values` and `Beta Values` sheets of "
          f"`{TFOPT.parent.parent.name}/{TFOPT.parent.name}/{TFOPT.name}` (read in place); edges dropped by this filter: "
          f"{n_not_in_tfopt}. Every TF of both curated files is in TFOpt's results (checked by an assertion). Of the {len(tfs)} "
          f"TFs of input4, {len(set(tfs) & tfopt_tfs)} are in TFOpt's results; the other files (`input2_tf_sites*.csv`) keep "
          f"all {len(tfs)} TFs of input4.", "",
          "Rule of the current data/input2.csv (checked: 94 of 94 edges): the site has a phospho series, the kinase and the "
          "substrate have protein series. Same rule here, on edges with >= 1 curated database "
          f"({sorted(curated_db)}; text-mining, MIMP, KEA and PhosphoNetworks do not count).", "",
          "| file | edges | sites | TFs | kinases | new kinases (not in input2) |", "|---|---|---|---|---|---|"]
    for name, s in (("input2_tf_curated_observed.csv (>= 1 curated database)", sel1),
                    ("input2_tf_curated_observed_2db.csv (>= 2 curated databases)", sel2)):
        ct.append(f"| {name} | {len(s)} | {s[['substrate', 'Psite']].drop_duplicates().shape[0]} | {s.substrate.nunique()} | "
                  f"{s.kinase.nunique()} | {len(set(s.kinase) - cur_kinases)} |")
    ct += ["", f"Measured TF sites in input1: {len(phos.loc[[g for g in phos.index.get_level_values(0).unique() if g in set(tfs)]])}; "
           f"with a curated edge but the substrate has no protein series: "
           f"{int((cur_edges.site_measured & cur_edges.kinase_protein_measured & ~cur_edges.substrate_protein_measured & (cur_edges.n_curated_databases >= 1)).sum())} edges; "
           f"with a curated edge but the kinase has no protein series: "
           f"{int((cur_edges.site_measured & ~cur_edges.kinase_protein_measured & (cur_edges.n_curated_databases >= 1)).sum())} edges.",
           f"New kinases (>= 1 curated database): {k_new}.",
           f"`input2_extended_curated_observed.csv`: the current input2 plus these edges ({len(ext1)} rows). "
           f"`input1_tf_curated_observed.csv`: {len(sub)} series rows copied from data/input1.csv for these edges (a run on the "
           "extended network can also use the full input1.csv)."]
    with open(OUT / "COVERAGE.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(ct) + "\n")

    # ---- 7. provenance and checksums ---------------------------------------------------------------------------
    info = json.loads((OUT / "_run_info.json").read_text())
    P = ["# Provenance", "",
         "Kinase -> TF-phosphosite network for PhosKinTime, derived from OmniPath. Derived from third-party databases with "
         "their own licences: **not committed, not redistributed** (`networks/` is git-ignored).", "",
         "## Source", "",
         "- OmniPath, enzyme-substrate (PTM) interactions: <https://github.com/saezlab/omnipath> (Python client), "
         "API documentation <https://omnipath.readthedocs.io/en/latest/api.html>; web service <https://omnipathdb.org>.",
         f"- Client: `omnipath` {info['omnipath_version']} (Python {info['python']}, pandas {info['pandas']}), environment "
         "`~/.cache/netbuild` (outside the repository). Download date: " + info["date"] + ".",
         f"- Request: `omnipath.requests.Enzsub.get(**{json.dumps(REQUEST)})` (license option unset, i.e. the service default; "
         f"a second request with `license='commercial'` returned {info['n_raw_rows_license_commercial']} rows, identical to the "
         f"default, so that option did not filter). "
         f"Rows returned: {info['n_raw_rows']}.",
         f"- Columns returned: {', '.join(info['columns_returned'])}.",
         "- Resource and licence metadata: `https://omnipathdb.org/resources?format=json` (saved as omnipath_resources.json; "
         "the Python client has no class for it).", "",
         "## Filters", "",
         f"1. Substrate gene symbol (upper-cased) is one of the {len(tfs)} TFs in the `Source` column of data/input4.csv; "
         "human; modification = phosphorylation; all residue types (S, T, Y).",
         "2. Psite = residue type + `_` + residue offset (e.g. S_620); kinase = enzyme gene symbol upper-cased; one row per "
         "(substrate, Psite, kinase); evidence columns as returned (sources, n_sources, n_primary_sources, references, "
         "n_references, curation_effort).",
         f"3. Thresholds: `input2_tf_sites.csv` n_sources >= 2 ({info['n_edges_ge2']} edges); `input2_tf_sites_any.csv` "
         f"n_sources >= 1 ({info['n_edges_all']} edges); `input2_extended.csv` = data/input2.csv merged with "
         "`input2_tf_sites.csv` (kinase sets united, no duplicate GeneID/Psite).", "",
         "## Resource licences (OmniPath metadata)", "",
         lic_df[["resource", "license", "purpose", "attribution", "sharing", "url", "n_edges"]].to_markdown(index=False), "",
         "`purpose`: commercial = commercial use allowed, academic / non_profit = non-commercial only; `sharing`: free = no "
         "share-alike condition, alike = share-alike. This is OmniPath's own metadata, not legal advice: check each "
         "resource's licence before redistributing any derived file.", ""]
    inputs = [DATA / f"input{i}.csv" for i in (1, 2, 3, 4)] + [TFOPT]
    P += ["## SHA-256 of the input files read (unchanged)", ""] + [f"- `{'data/' + p.name if p.parent == DATA else str(p)}`: `{sha256(p)}`" for p in inputs] + [""]
    outs = sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in ("PROVENANCE.md", "SHA256SUMS"))
    P += ["## SHA-256 of the output files", ""] + [f"- `{p.name}`: `{sha256(p)}`" for p in outs] + [
        "", "`SHA256SUMS` lists every file of this folder, including this one (`sha256sum -c SHA256SUMS`).", ""]
    (OUT / "PROVENANCE.md").write_text("\n".join(P), encoding="utf-8")
    sums = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (OUT / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in sums))
    print("edges:", len(edges), " ge2:", int((edges.n_sources >= 2).sum()), " resources used:", len(used))
    return 0


def _arguments() -> None:
    """Set the folders from the command line."""
    global OUT, DATA, TFOPT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tfopt", required=True, type=Path, help="TFOpt results workbook (read in place).")
    ap.add_argument("--data", type=Path, default=DATA, help="Folder with input1-4.csv (default: data/).")
    ap.add_argument("--out", type=Path, default=OUT, help="Output folder (default: networks/kinase_tf_sites/).")
    a = ap.parse_args()
    OUT, DATA, TFOPT = a.out.resolve(), a.data.resolve(), a.tfopt.resolve()


if __name__ == "__main__":
    _arguments()
    sys.exit(main())
