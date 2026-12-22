"""The data sources of a study: sheets of the study xlsx and ptmcurve bundles (owner decision 2026-12-21).

Every source is read into one long table, ``LONG_COLUMNS``: the canonical ``id``, the engine's ``protein`` and
``psite``, the display ``gene``, the ``ptm`` type, ``condition``, ``replicate``, ``state``, ``time`` (the source's
unit) and ``value`` (the source's value type). ``study.convert`` then makes minutes and linear fold changes.

**xlsx sheet** (one per data layer; which sheet feeds a layer is the mechanism's ``[[observables]] sheet``):

- the entity: a ``protein`` column (or, without one, the first column), optionally ``gene`` (display only);
- a site sheet: ``residue`` and ``position`` (or ``site``: ``S15`` / ``S_15``) and ``ptm``; or a ``ptm_id`` column
  with the canonical id (it wins; readable columns that disagree are an error);
- optional ``condition``, ``replicate`` and ``state`` columns;
- every other column a time, named by its value in the sheet's ``time_unit`` (``0``, ``5``, ``30``).

The ``meta`` sheet (optional) declares per sheet ``time_unit``, ``value_type`` and ``baseline``; the ``conditions``
sheet (optional) holds the per-condition metadata (the engine's conditions table).

**ptmcurve bundle** (raw data only; ``format_version`` 2 or 3, ptmcurve 0.4.0–0.5.x): the rows of ``observations.csv``
with ``used = true``. Each row's canonical id comes from (``BUNDLE_IDS``):

- format 3: its ``ptm_id`` (a site layer) or ``protein`` (a protein or mRNA layer; else ``site_id``, if it is an
  accession). A row with an empty id is left out and listed (``ids.unmapped``, reason from the bundle's
  ``metadata.json`` ``identifiers.unresolved``); two ``site_id``s with one ``ptm_id`` are an error;
- format 2 (no ``ptm_id``): ``ids.csv`` in the bundle folder, ``ptmweave map --key site_id`` output (ptmweave >= 0.2.1)
  for an entity table with one row per ``site_id`` (``ptmcurve entities`` writes it); a status other than ``ok``
  leaves the row out, listed; every ``site_id`` exactly once;
- format 2 without ``ids.csv``: ``site_id`` itself, which must be a canonical id.

``metadata.json``'s ``dataset.time_unit`` and ``dataset.value_type`` declare the bundle. A technical
replicate becomes the replicate ``<replicate>.<tech_replicate>``. ``sigma`` is read and recorded, not used (the noise
weight from sigma is an opt-in of a later version). The smooth curves (``curves.csv``) are not read.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.data.time_columns import parse_time_header
from phoskintime.study import ids, mapping

LONG_COLUMNS = ["id", "protein", "psite", "gene", "ptm", "condition", "replicate", "state", "time", "value", "sd"]
#: reserved sheet names
META_SHEET, CONDITIONS_SHEET = "meta", "conditions"
_ID_COLUMNS = {"protein", "gene", "residue", "position", "site", "ptm", "ptm_id", "condition", "replicate", "state",
               "sd"}
_SITE_TEXT = re.compile(r"^(?P<residue>[A-Za-z])_?(?P<position>[0-9]+)$")
DEFAULT_CONDITION = "default"


class SourceError(ValueError):
    """A source that cannot be read as declared."""


def _clean(v) -> str:
    s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
    return "" if s in ("nan", "None", "NaN") else s


def _label(c) -> str:
    return str(c).strip().lower().replace(" ", "_")


def _where_mask(df: pd.DataFrame, where: dict | None, label: str) -> np.ndarray:
    """Rows that pass ``where`` (column -> value or list of values; PTM values by their canonical name)."""
    mask = np.ones(len(df), dtype=bool)
    for col, want in (where or {}).items():
        c = _label(col)
        if c not in df.columns:
            raise SourceError(f"{label}: where names the column {col!r}, which the source does not have")
        wanted = want if isinstance(want, (list, tuple)) else [want]
        if c == "ptm":
            wanted = [ids.ptm_name(w) for w in wanted]
            have = df[c].map(lambda v: ids.ptm_name(v) if _clean(v) else "")
        else:
            wanted = [str(w) for w in wanted]
            have = df[c].map(_clean)
        mask &= have.isin(wanted).to_numpy()
    return mask


def read_xlsx_sheet(path: Path, sheet: str, *, site: bool, where: dict | None = None, id_map: dict | None = None,
                    unmapped: list | None = None, entities: list | None = None) -> pd.DataFrame:
    """One observation sheet as a long table (times and values as written).

    Args:
        path (Path): The study xlsx.
        sheet (str): The sheet.
        site (bool): The sheet's layer is per site (phospho).
        where (dict | None): The observable's row filter.
        id_map (dict | None): ``study.mapping.read``'s table: a row without ``ptm_id`` takes the id of its entity
            there; an entity ptmweave did not map leaves its rows out (listed in ``unmapped``).
        unmapped (list | None): Filled with ``{entity, status, reason, sheet, rows}`` of the rows left out.
        entities (list | None): Filled with the entity keys of the rows without ``ptm_id`` (``study map``); no row
            is resolved then.

    Returns:
        pd.DataFrame: ``LONG_COLUMNS``.

    Raises:
        SourceError: A column that is neither an id column nor a time, no time column, or a bad id.
    """
    label = f"{path.name} sheet {sheet!r}"
    raw = pd.read_excel(path, sheet_name=sheet, dtype=object)
    raw.columns = [_label(c) if _label(c) in _ID_COLUMNS else str(c).strip() for c in raw.columns]
    if "protein" not in raw.columns and "ptm_id" not in raw.columns:
        if not len(raw.columns):
            raise SourceError(f"{label}: empty sheet")
        raw = raw.rename(columns={raw.columns[0]: "protein"})
    times, bad = {}, []
    for c in raw.columns:
        if c in _ID_COLUMNS:
            continue
        t = parse_time_header(c)
        (bad.append(c) if t is None else times.__setitem__(c, t))
    if bad:
        raise SourceError(f"{label}: column(s) {bad} are neither id columns ({sorted(_ID_COLUMNS)}) nor times")
    if not times:
        raise SourceError(f"{label}: no time columns")
    if "site" in raw.columns and ("residue" in raw.columns or "position" in raw.columns):
        raise SourceError(f"{label}: give a site either as 'site' or as 'residue' and 'position', not both")
    raw = raw.loc[_where_mask(raw, where, label)].reset_index(drop=True)
    rows, claimed = [], {}  # canonical id -> the entities (ids.csv) that map to it
    for i, r in raw.iterrows():
        rec = {c: r[c] for c in raw.columns if c in _ID_COLUMNS}
        if "site" in rec:
            m = _SITE_TEXT.match(_clean(rec.pop("site")))
            if m is None and site and "ptm_id" not in rec:
                raise SourceError(f"{label} row {i + 2}: site {r['site']!r} is not like S15 or S_15")
            if m is not None:
                rec["residue"], rec["position"] = m["residue"].upper(), int(m["position"])
        has_id = _clean(rec.get("ptm_id")) != ""
        if entities is not None:
            if not has_id:
                entities.append(mapping.key(rec, site=site))
            continue
        if id_map is not None and not has_id:
            k = mapping.key(rec, site=site)
            hit = id_map.get(k)
            if hit is None:
                raise SourceError(f"{label} row {i + 2}: entity {k} is not in {mapping.IDS}; run phoskintime study map")
            if hit["status"] != "ok" or not hit["id"]:
                if unmapped is not None:
                    unmapped.append({"entity": " ".join(x for x in k if x), "status": hit["status"],
                                     "reason": hit["reason"], "sheet": sheet, "row": i + 2})
                continue
            rec = {**rec, "ptm_id": hit["id"]}
            claimed.setdefault(hit["id"], set()).add(" ".join(x for x in k if x))
        try:
            cid = ids.row_id({**rec, **({"protein": None, "residue": None, "position": None, "ptm": None}
                                        if id_map is not None and not has_id else {})},
                             site=site, where=f"{label} row {i + 2}")
        except ids.IdError as err:
            raise SourceError(str(err)) from None
        protein, psite = ids.to_engine(cid)
        ptm = ids.parse(cid)["ptm"] or ""
        base = {"id": cid, "protein": protein, "psite": psite, "gene": _clean(rec.get("gene")), "ptm": ptm,
                "condition": _clean(rec.get("condition")) or DEFAULT_CONDITION,
                "replicate": _clean(rec.get("replicate")), "state": _clean(rec.get("state"))}
        sd = pd.to_numeric(pd.Series([rec.get("sd")]), errors="coerce").iloc[0]  # the row's noise sd (noise = "data")
        for c, t in times.items():
            rows.append({**base, "time": t, "value": r[c], "sd": sd})
    many = {i: sorted(e) for i, e in claimed.items() if len(e) > 1}
    if many:
        i, e = next(iter(sorted(many.items())))
        raise SourceError(f"{label}: {len(many)} canonical id(s) are reached by several entities, e.g. {i} by "
                          f"{', '.join(e)} (ids.csv); keep one row per id, or give them as replicates of one entity")
    out = pd.DataFrame(rows, columns=LONG_COLUMNS)
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out["sd"] = pd.to_numeric(out["sd"], errors="coerce")
    return out.dropna(subset=["value"]).reset_index(drop=True)


def read_meta(path: Path) -> dict:
    """``{sheet: {time_unit, value_type, baseline}}`` of the xlsx ``meta`` sheet; {} without one."""
    if META_SHEET not in pd.ExcelFile(path).sheet_names:
        return {}
    meta = pd.read_excel(path, sheet_name=META_SHEET, dtype=object)
    meta.columns = [_label(c) for c in meta.columns]
    if "sheet" not in meta.columns:
        raise SourceError(f"{path.name} sheet 'meta': needs a 'sheet' column")
    unknown = sorted(set(meta.columns) - {"sheet", "time_unit", "value_type", "baseline", "doc"})
    if unknown:
        raise SourceError(f"{path.name} sheet 'meta': unknown column(s) {unknown}")
    out = {}
    for _, r in meta.iterrows():
        name = _clean(r["sheet"])
        if not name:
            continue
        if name in out:
            raise SourceError(f"{path.name} sheet 'meta': sheet {name!r} is declared twice")
        out[name] = {k: r[k] for k in ("time_unit", "value_type", "baseline") if k in meta.columns
                     and _clean(r[k])}
    return out


def read_conditions(path: Path) -> pd.DataFrame | None:
    """The xlsx ``conditions`` sheet (the engine's conditions table), or None."""
    if CONDITIONS_SHEET not in pd.ExcelFile(path).sheet_names:
        return None
    df = pd.read_excel(path, sheet_name=CONDITIONS_SHEET, dtype=object)
    df.columns = [_label(c) for c in df.columns]
    if "condition" not in df.columns:
        raise SourceError(f"{path.name} sheet 'conditions': needs a 'condition' column")
    return df


def reference_time(bundle: Path, meta: dict):
    """The reference time of a ptmcurve bundle's fold changes, and where it was read: ``contrasts.csv`` (``ref_time``
    per series; one time for every series gives that time, else ``{(site_id, condition): time}``), else
    ``metadata.json`` ``statistics.ref_time`` (``null``: each series' earliest time, ``"first"``), else ``(None,
    None)``. ``series.csv`` ``baseline`` is never read: the fold change is the raw observations over the raw
    observation of the same replicate at the reference time (``study.convert``).

    Raises:
        SourceError: A series with several reference times in contrasts.csv.
    """
    con = bundle / "contrasts.csv"
    if con.is_file():
        c = pd.read_csv(con, usecols=["site_id", "condition", "ref_time"], dtype={"site_id": str, "condition": str},
                        keep_default_na=False)
        c["ref_time"] = pd.to_numeric(c["ref_time"], errors="coerce")
        per = c.groupby(["site_id", "condition"])["ref_time"].agg(["nunique", "first"])
        if (per["nunique"] > 1).any():
            raise SourceError(f"ptmcurve bundle {bundle.name}: contrasts.csv gives a series several ref_time values")
        times = set(per["first"].astype(float))
        if len(times) == 1:
            return float(times.pop()), "contrasts.csv"
        return {(str(k[0]), _clean(k[1]) or DEFAULT_CONDITION): float(v) for k, v in per["first"].items()}, \
            "contrasts.csv"
    stats = meta.get("statistics")
    if isinstance(stats, dict) and "ref_time" in stats:
        rt = stats["ref_time"]
        return ("first" if rt is None else float(rt)), "metadata.json statistics.ref_time"
    return None, None


#: ptmcurve bundle formats this reader knows (0.4.0 writes 2, 0.5.0 writes 3)
BUNDLE_FORMATS = (2, 3)
#: where a bundle row's canonical id was read (the record's ``ids_from``)
BUNDLE_IDS = ("ptm_id", "ids.csv", "site_id")


def _is_protein_id(text) -> bool:
    try:
        return ids.parse(text)["kind"] == "protein"
    except ids.IdError:
        return False


#: UniProt's accession pattern (https://www.uniprot.org/help/accession_numbers).
_UNIPROT = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")


def numbered_isoform(text) -> str | None:
    """The entity written as a numbered isoform ``ACC-n``, ``ACC-1`` included, or None. The text is the entity as the
    user wrote it (ptmweave ids.csv ``input``: its first word; ``sp|ACC-n|NAME`` and ``ACC-n|NAME_SPECIES`` too).

    ``-1`` need not be UniProt's canonical sequence (ptmweave W-4), so a site on any numbered isoform has no canonical
    id: owner decision 2026-12-22, as ptmcurve 0.5.0 (docs/ecosystem/CONTRACTS.md section 3)."""
    word = str(text or "").strip().split(" ")[0]
    parts = word.split("|")
    word = parts[1] if len(parts) == 3 and parts[0] in ("sp", "tr") else parts[0]
    acc, _, iso = word.rpartition("-")
    return word if acc and iso.isdigit() and _UNIPROT.match(acc) else None


def _bundle_ids(bundle: Path, obs: pd.DataFrame, meta: dict, *, site: bool, label: str):
    """``({site_id: canonical id or None}, {site_id: (status, reason)} for those without one, where read)``."""
    sids = list(pd.unique(obs["site_id"]))
    missing = {}
    if "ptm_id" in obs.columns:  # format 3
        col = "ptm_id" if site else "protein"
        per = obs.groupby("site_id", sort=False)[col].agg(lambda v: sorted({_clean(x) for x in v}))
        unresolved = (meta.get("identifiers") or {}).get("unresolved") or {}
        why = ", ".join(f"{k} {v}" for k, v in sorted(unresolved.items())) or "not stated"
        out = {}
        for sid in sids:
            vals = [v for v in per[sid] if v]
            if len(vals) > 1:
                raise SourceError(f"{label}: site_id {sid!r} has several {col} values {vals}")
            if not vals and not site and _is_protein_id(sid):
                vals = [sid]  # a protein layer keyed on its accession
            out[sid] = vals[0] if vals else None
            if out[sid] is None:
                missing[sid] = ("unresolved", f"no {col} in the bundle (metadata.json identifiers.unresolved: {why})")
        seen = {}
        for sid, cid in out.items():
            if cid is not None and cid in seen:
                raise SourceError(f"{label}: site_ids {seen[cid]!r} and {sid!r} share {col} {cid!r} (multiplicity "
                                  "variants); keep one of them in ptmcurve's input")
            seen.setdefault(cid, sid)
        return out, missing, "ptm_id"
    idf = bundle / mapping.IDS
    if idf.is_file():  # format 2 with ptmweave map --key site_id
        t = pd.read_csv(idf, dtype=str, keep_default_na=False)
        need = {"site_id", "id", "status", "reason"}
        if need - set(t.columns):
            raise SourceError(f"{label}: {mapping.IDS} lacks {sorted(need - set(t.columns))}; it is ptmweave map "
                              "--key site_id output (ptmweave >= 0.2.1)")
        try:
            mapping.check_statuses(t["status"], f"{label} {mapping.IDS}")
        except mapping.MappingError as err:
            raise SourceError(str(err)) from None
        dup = sorted(t.loc[t["site_id"].duplicated(), "site_id"])
        absent, extra = sorted(set(sids) - set(t["site_id"])), sorted(set(t["site_id"]) - set(sids))
        if dup or absent or extra:
            raise SourceError(f"{label}: {mapping.IDS} must list every site_id of observations.csv once "
                              f"({len(absent)} missing, {len(extra)} not in the data, {len(dup)} repeated; e.g. "
                              f"{(absent or extra or dup)[0]!r})")
        if site and "input" not in t.columns:
            raise SourceError(f"{label}: {mapping.IDS} lacks the column input (the entity as written), needed to "
                              "find sites on numbered isoforms; it is ptmweave map --key site_id output (ptmweave >= "
                              "0.2.1)")
        out = {}
        for r in t.itertuples(index=False):
            ok = r.status == "ok" and _clean(r.id)
            iso = numbered_isoform(getattr(r, "input", "")) if site and ok else None
            out[r.site_id] = _clean(r.id) if ok and not iso else None
            if iso:  # ptmweave 0.2.1 answers ok for ACC-1; ptmcurve 0.5.0 and PhosKinTime do not (owner, 2026-12-22)
                missing[r.site_id] = ("isoform", f"site on numbered isoform {iso}: -1 need not be the canonical "
                                                 "sequence, so it has no canonical id (as ptmcurve 0.5.0)")
            elif not ok:
                missing[r.site_id] = (r.status, _clean(r.reason) or None)
        return out, missing, "ids.csv"
    return {sid: sid for sid in sids}, missing, "site_id"


def _reference_by_id(ref: dict, id_of: dict, label: str) -> dict:
    """``{(site_id, condition): time}`` of contrasts.csv as ``{(canonical id, condition): time}``; series without an id
    are left out (they are not read). Two site_ids with one id and different times are an error."""
    out, src = {}, {}
    for (sid, cond), t in ref.items():
        cid = id_of.get(sid)
        if cid is None:
            continue
        key = (str(cid), cond)
        if key in out and out[key] != t:
            raise SourceError(f"{label}: contrasts.csv gives site_ids {src[key]!r} and {sid!r}, both {cid!r}, "
                              f"different ref_time values ({out[key]} and {t}) in condition {cond!r}")
        out[key], src[key] = t, sid
    return out


def read_ptmcurve(bundle: Path, *, site: bool, where: dict | None = None,
                  unmapped: list | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """The raw observations of a ptmcurve bundle (``used = true``) for one layer.

    Args:
        bundle (Path): The bundle folder (``observations.csv``, ``metadata.json``; ``ids.csv`` for format 2).
        site (bool): The layer is per site: rows whose id is a site id (else a protein id).
        where (dict | None): The observable's row filter (``ptm``, ``condition``).
        unmapped (list | None): Filled with the rows left out for want of an id (entity, status, reason, sheet,
            row), as ``read_xlsx_sheet`` fills it.

    Returns:
        tuple: (the long table, the bundle's declaration ``{time_unit, value_type}``, the record).

    Raises:
        SourceError: A missing file, or a ``site_id`` that is not canonical.
    """
    label = f"ptmcurve bundle {bundle.name}"
    obs_path, meta_path = bundle / "observations.csv", bundle / "metadata.json"
    for f in (obs_path, meta_path):
        if not f.is_file():
            raise SourceError(f"{label}: {f.name} not found")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format_version") not in BUNDLE_FORMATS:
        raise SourceError(f"{label}: format_version {meta.get('format_version')!r}; PhosKinTime reads ptmcurve bundle "
                          f"formats {', '.join(map(str, BUNDLE_FORMATS))} (ptmcurve 0.4.0–0.5.x)")
    ds = meta.get("dataset") or {}
    decl = {"time_unit": ds.get("time_unit"), "value_type": ds.get("value_type")}
    ref, ref_from = reference_time(bundle, meta)
    if ref is not None:
        decl["baseline"] = ref
    obs = pd.read_csv(obs_path, dtype={"site_id": str, "condition": str, "replicate": str, "tech_replicate": str},
                      keep_default_na=False)
    need = {"site_id", "condition", "replicate", "time", "value", "used"}
    if need - set(obs.columns):
        raise SourceError(f"{label}: observations.csv lacks {sorted(need - set(obs.columns))}")
    n_all = len(obs)
    used = obs["used"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    obs = obs.loc[used].reset_index(drop=True)
    id_of, missing, ids_from = _bundle_ids(bundle, obs, meta, site=site, label=label)
    gone = obs["site_id"].isin(list(missing)).to_numpy()
    if missing:
        if unmapped is not None:
            for i in np.flatnonzero(gone):
                st, why = missing[obs["site_id"].iat[i]]
                unmapped.append({"entity": str(obs["site_id"].iat[i]), "status": st, "reason": why,
                                 "sheet": f"bundle {bundle.name}", "row": int(i) + 2})
        obs = obs.loc[~gone].reset_index(drop=True)
    obs["site_id"] = obs["site_id"].map(id_of)
    if isinstance(decl.get("baseline"), dict):  # contrasts.csv is keyed by site_id; the conversion by canonical id
        decl["baseline"] = _reference_by_id(decl["baseline"], id_of, label)
    bad = []
    parsed = {}
    for sid in pd.unique(obs["site_id"]):
        try:
            parsed[sid] = ids.parse(sid)
        except ids.IdError:
            bad.append(sid)
    if bad:
        hint = {"site_id": "a format 2 bundle has no ptm_id: put ids.csv (ptmweave map --key site_id) in the bundle "
                           "folder, or smooth again with ptmcurve >= 0.5.0 (format 3)",
                "ids.csv": "fix ids.csv", "ptm_id": "fix the bundle's ptm_id"}[ids_from]
        raise SourceError(f"{label}: {len(bad)} id(s) from {ids_from} are not canonical ids (e.g. {bad[0]!r}); "
                          f"PhosKinTime joins only on PROTEIN-RESIDUE-POSITION-PTM; {hint} "
                          "(docs: decisions/study/ptmcurve_ids.md)")
    kind = obs["site_id"].map(lambda s: parsed[s]["kind"])
    other = sorted(set(obs.loc[kind.ne("site" if site else "protein").to_numpy(), "site_id"]))
    if other:  # a bundle feeds one layer: rows of the other kind would be lost without a word
        hint = ("; a format 2 bundle has no ptm_id: put ids.csv (ptmweave map --key site_id) in the bundle folder, "
                "or smooth again with ptmcurve >= 0.5.0 (format 3)") if ids_from == "site_id" else ""
        raise SourceError(f"{label}: {len(other)} {'protein ids' if site else 'site ids'} in a bundle of a "
                          f"{'site' if site else 'protein'} layer (e.g. {other[0]!r}); a bundle holds one kind{hint}")
    obs = obs.loc[kind.eq("site" if site else "protein").to_numpy()].reset_index(drop=True)
    obs["ptm"] = obs["site_id"].map(lambda s: parsed[s]["ptm"] or "")
    obs = obs.loc[_where_mask(obs, where, label)].reset_index(drop=True)
    tech = obs["tech_replicate"].map(_clean) if "tech_replicate" in obs.columns else pd.Series([""] * len(obs))
    rep = obs["replicate"].map(_clean)
    rep = [f"{r}.{t}" if t else r for r, t in zip(rep, tech)]
    eng = [ids.to_engine(s) for s in obs["site_id"]]
    out = pd.DataFrame({"id": obs["site_id"].astype(str), "protein": [p for p, _ in eng], "psite": [s for _, s in eng],
                        "gene": "", "ptm": obs["ptm"], "condition": obs["condition"].map(_clean).replace("", DEFAULT_CONDITION),
                        "replicate": rep, "state": "", "time": pd.to_numeric(obs["time"], errors="coerce"),
                        "value": pd.to_numeric(obs["value"], errors="coerce"),
                        "sd": pd.to_numeric(obs["noise_sd"], errors="coerce") if "noise_sd" in obs.columns
                        else np.nan}, columns=LONG_COLUMNS)
    out = out.dropna(subset=["value", "time"]).reset_index(drop=True)
    sigma = pd.to_numeric(obs.get("sigma", pd.Series(dtype=float)), errors="coerce")
    rec = {"bundle": bundle.name, "package_version": meta.get("version"), "format_version": meta.get("format_version"),
           "rows": int(n_all), "rows_used": int(used.sum()), "rows_layer": int(len(out)),
           "tech_replicates": bool(any(tech)), "sigma_present": bool(np.isfinite(sigma).any()),
           "sigma_used": False, "noise_sd_present": bool("noise_sd" in obs.columns), "curves_read": False, "series_baseline_read": False, "reference_time_from": ref_from,
           "ids_from": ids_from, "rows_without_id": int(gone.sum()), "site_ids_without_id": sorted(missing),
           "identifiers": meta.get("identifiers")}
    return out, decl, rec
