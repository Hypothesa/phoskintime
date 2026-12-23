"""networkmodel inputs: the one path from the input files to the tables the model is built from (final phase, A1).

Inputs (paths from ``[networkmodel]``, relative to the config file's folder, or from the command line, relative to
the working directory; N37):

==============  ==========================================================================================  =====================
input           file and columns                                                                            loader
==============  ==========================================================================================  =====================
kinase network  input2: GeneID, Psite, Kinase ("{K1, K2}" lists one edge per kinase)                         read_kinase_network
TF network      input4: Source, Target                                                                      read_tf_network
MS              input1: GeneID, Psite (empty = protein row), one column per time named by the time         read_ms
                (time_unit; each on `[networkmodel.timepoints]` protein)
RNA             input3: GeneID, one column per time named by the time (on `[networkmodel.timepoints]` rna)  read_rna
                (optional)
KinOpt          kinopt_results.xlsx: "Alpha Values" (edge α), "Beta Values" (kinase-level β: empty Psite)  read_kinopt
                (optional per-start ensemble: the KinOpt run folder, General/multistart_params.npz)
TFOpt           tfopt_results.xlsx: "Alpha Values" (edge α), "Beta Values" (TF-level β: empty PSite)       read_tfopt
CollecTRI       source_genesymbol, target_genesymbol, is_stimulation, is_inhibition (TF edge signs;        read_collectri_signs
                read only with tf_sign_source = "network")
conditions      condition, stimulus, perturbation, dose, description (optional; issue #82). Without it     read_conditions
                the observations form one implicit condition and every table is exactly as before.
==============  ==========================================================================================  =====================

One loader runs them: ``phoskintime.networkmodel.data.dataset.load_dataset(spec)`` (S7, GitHub issue #79), which also
builds the dataset manifest and the validation report. ``load_data(args)`` is a thin wrapper over it and returns, as
before, the seven tables the runner and the rebuild use:
(kinase edges ``[protein, psite, kinase, alpha]``, TF edges ``[tf, target, alpha (, sign)]``, protein observations
``[protein, time, fc]``, phospho observations ``[protein, psite, time, fc]``, RNA observations
``[protein, time, fc]``, kinase-level β {kinase: β}, TF-level β {tf: β}). Identifiers: genes, kinases and TFs
upper-cased and stripped; sites stripped.

Options (phoskintime.networkmodel.run.options; defaults = the behaviour before v0.7.0):
- missing_alpha_policy: an edge absent from the KinOpt/TFOpt "Alpha Values" sheet gets α = 1.0 ("one"), the mean α of
  its row's covered edges ("row_mean"; a site's kinase edges, a target's TF edges; a row with no covered edge keeps
  1.0, counted), or is removed ("drop").
- tf_sign_source: "beta" (the sign of the TF-level β; no sign column), "network" (CollecTRI sign per edge, column
  ``sign``), "none" (sign +1 for every edge). tf_sign_policy_missing: an edge without a CollecTRI sign is activating,
  dropped, or an error.
- kinopt_alpha_source: the workbook's α/β (the selected start), or the per-start KinOpt results (mean over the
  accepted starts within a relative objective window, or one member).

What is counted, never silently changed (KNOWN_ISSUES N37), goes to ``INPUT_REPORT`` (metadata.json "inputs_report"):
rows per file, edges exploded from kinase lists, duplicates removed, rows with an empty identifier (dropped),
non-finite values (dropped), time columns, edges without α and how the policy treated them, CollecTRI coverage. A
time column is named by its time (``time_columns``); one whose time is not on its grid is an error, and columns named
x1, x2, ... (by position, up to v0.7.2) are refused with the command that converts the file.

The removed ``phospho`` input key was never read: phosphosite rows come from the MS file.

See Also:
    - [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)):
      [docs](https://bibymaths.github.io/KinOpt/)
    - [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)):
      [docs](https://bibymaths.github.io/TFOpt/)
    - [CollecTRI](https://github.com/saezlab/CollecTRI) ([Müller-Dott et al. 2023](https://doi.org/10.1093/nar/gkad841)):
      [docs](https://github.com/saezlab/CollecTRI#readme)
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from phoskintime.common.external_results import (
    KINOPT,
    TFOPT,
    absent_provenance,
    bundle_contract_for,
    is_absent,
    read_external_bundle,
    read_external_results,
)
from phoskintime.common.results import file_sha256
from phoskintime.config.logconf import setup_logger
from phoskintime.networkmodel.data.time_columns import InputError, header_cells, time_columns
from phoskintime.networkmodel.utils import _find_col, _normcols, process_and_scale_raw_data

logger = setup_logger()

# Provenance of the external KinOpt/TFOpt result files used by the last load_data() call (metadata "external_results").
EXTERNAL_RESULTS_PROVENANCE: list[dict] = []
# Per-layer scaling report of the last load (scale method, baseline time, skipped series; N7).
SCALING_REPORT: dict[str, dict] = {}
# Counts of the last load (metadata "inputs_report"; N37).
INPUT_REPORT: dict[str, dict] = {}
#: KinOpt's site-level β, {(kinase, psite): β}: the "Beta Values" rows with a Psite (the kinase's own phosphosites),
#: filled by read_kinopt (a mechanism file's group with value = "kinopt_beta": T1's beta_site)
KINOPT_SITE_BETA: dict[tuple[str, str], float] = {}
#: filled by read_tfopt: (TF, psite) -> TFOpt's β of the TF's own phosphosite (a group with value = "tfopt_beta", #87)
TFOPT_SITE_BETA: dict[tuple[str, str], float] = {}
#: (protein, psite) of the sites in the KinOpt result's α table: the sites it fitted (tf_orphans.compare_kinopt_fallback)
KINOPT_FITTED_SITES: set[tuple[str, str]] = set()
#: (protein, psite, kinase) of the edges in the KinOpt result's α table (tf_orphans.declared_drive_sites)
KINOPT_FITTED_EDGES: set[tuple[str, str, str]] = set()
#: (target, tf) of the edges in the TFOpt result's α table: the edges it fitted (tf_orphans.compare_tfopt_edges)
TFOPT_FITTED_EDGES: set[tuple[str, str]] = set()
# The Dataset of the last load_data() call (S7; its manifest and validation report are written per run,
# phoskintime.networkmodel.data.dataset.write_input_records). The three reports above are kept as they were: they are
# read by the runner, the library (api.validate_inputs) and the notebooks, and the Dataset carries copies of them.
LAST_DATASET = None

_MISSING_INPUT_VALUES = {"", "none", "null", "na", "n/a", "nan", "-"}
ALPHA_POLICIES = ("one", "row_mean", "drop")
SIGN_SOURCES = ("beta", "network", "none")
SIGN_MISSING = ("activating", "drop", "error")




def _opt(args, key, default):
    """``getattr(args, key, default)``, or ``default`` when ``args`` is None."""
    return getattr(args, key, default) if args is not None else default


def _is_missing_input_path(path) -> bool:
    """True when an optional input path is intentionally absent."""
    return path is None or str(path).strip().lower() in _MISSING_INPUT_VALUES


def _empty_tidy_rna() -> pd.DataFrame:
    """An empty RNA observation table with the downstream-required columns."""
    return pd.DataFrame({"protein": pd.Series(dtype="object"), "time": pd.Series(dtype="float64"),
                         "fc": pd.Series(dtype="float64")})


def _blank(value) -> bool:
    """True for None, a float NaN or a value whose string form is empty after stripping."""
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == ""


# --------------------------------------------------------------------------------------------------------------------
# networks
# --------------------------------------------------------------------------------------------------------------------
def read_kinase_network(path, report: dict | None = None) -> pd.DataFrame:
    """Kinase→site edges ``[protein, psite, kinase]``, one row per kinase of a "{K1, K2}" cell, duplicates removed.

    Biology: a phosphosite is usually a substrate of several kinases, and a kinase phosphorylates many sites. Each listed
    kinase therefore becomes its own edge; how much each one contributes to a site's phosphorylation is KinOpt's α of
    that edge (merged later, ``merge_alpha``), so the site's inflow is the α-weighted sum of its kinases' activities.

    Rows with an empty gene, site or kinase cell are dropped and counted (they became "NAN" identifiers before).
    Proteins and kinases are upper-cased and stripped; sites are stripped.

    Args:
        path (str | Path): The kinase network CSV (columns GeneID, Psite, Kinase; matched case-insensitively, with
            the alternatives protein/gene, site and k).
        report (dict | None): Filled with the counts (rows, rows dropped, edges, duplicates removed).

    Returns:
        pd.DataFrame: The edges.

    Raises:
        InputError: If a required column is missing.
    """
    report = {} if report is None else report
    df = _normcols(pd.read_csv(path))
    pcol = _find_col(df, ["geneid", "protein", "gene"])
    scol = _find_col(df, ["psite", "site"])
    kcol = _find_col(df, ["kinase", "k"])
    if pcol is None or scol is None or kcol is None:
        raise InputError(f"kinase network {path}: needs columns GeneID, Psite, Kinase; found {list(df.columns)}")
    rows, empty = [], 0
    for p, s, kcell in zip(df[pcol], df[scol], df[kcol]):
        if _blank(p) or _blank(s) or _blank(kcell):
            empty += 1
            continue
        prot, site = str(p).strip().upper(), str(s).strip()
        for k in str(kcell).strip("{}").split(","):
            k = k.strip()
            if k:
                rows.append((prot, site, k.upper()))
    out = pd.DataFrame(rows, columns=["protein", "psite", "kinase"])
    n_exploded = len(out)
    out = out.drop_duplicates()
    report.update({"path": str(path), "rows": int(len(df)), "rows_with_empty_cell_dropped": int(empty),
                   "edges": int(n_exploded), "duplicate_edges_removed": int(n_exploded - len(out))})
    if empty:
        logger.warning("[Data] kinase network %s: %d rows with an empty GeneID/Psite/Kinase cell dropped", path, empty)
    return out


def read_tf_network(path, report: dict | None = None) -> pd.DataFrame:
    """TF→target edges ``[tf, target]``, duplicates removed; rows with an empty cell are dropped and counted.

    Biology: a target gene's transcription can be regulated by several transcription factors at once; each TF→target
    pair is one edge, weighted later by TFOpt's α (how much that TF explains the target's mRNA) and signed by
    activation or repression (``attach_tf_signs``).

    Identifiers are upper-cased and stripped.

    Args:
        path (str | Path): The TF network CSV (columns Source, Target; matched case-insensitively, with the
            alternatives tf and gene).
        report (dict | None): Filled with the counts (rows, rows dropped, duplicates removed).

    Returns:
        pd.DataFrame: The edges.

    Raises:
        InputError: If a required column is missing.
    """
    report = {} if report is None else report
    df = _normcols(pd.read_csv(path))
    scol = _find_col(df, ["source", "tf"])
    tcol = _find_col(df, ["target", "gene"])
    if scol is None or tcol is None:
        raise InputError(f"TF network {path}: needs columns Source, Target; found {list(df.columns)}")
    blank = (df[scol].map(_blank) | df[tcol].map(_blank)).to_numpy(bool)
    out = pd.DataFrame({"tf": df.loc[~blank, scol].astype(str).str.strip().str.upper(),
                        "target": df.loc[~blank, tcol].astype(str).str.strip().str.upper()})
    n = len(out)
    out = out.drop_duplicates()
    report.update({"path": str(path), "rows": int(len(df)), "rows_with_empty_cell_dropped": int(blank.sum()),
                   "duplicate_edges_removed": int(n - len(out))})
    if int(blank.sum()):
        logger.warning("[Data] TF network %s: %d rows with an empty Source/Target cell dropped", path, int(blank.sum()))
    return out


def merge_alpha(edges: pd.DataFrame, alpha: pd.DataFrame | None, keys: list[str], row_keys: list[str], *, policy: str,
                what: str, report: dict) -> pd.DataFrame:
    """``edges`` with an ``alpha`` column merged from ``alpha`` (on ``keys``); edges without one per ``policy``
    (missing_alpha_policy). ``row_keys``: the row an edge belongs to (row_mean). No workbook: α = 1.0 for every edge
    (priors: none), whatever the policy.

    Biology: α is the share of an edge in its row (a site's kinases, or a target's TFs), estimated by KinOpt/TFOpt from
    the same kind of data. An edge the curated network contains but the estimate does not cover still describes a known
    interaction; "one" keeps it at full strength (the network says the interaction exists), "row_mean" gives it a
    typical share of its row (no reason to think it is stronger or weaker than its neighbours) and "drop" trusts the
    estimate over the curated network (KNOWN_ISSUES N35).

    Args:
        edges (pd.DataFrame): The network edges.
        alpha (pd.DataFrame | None): The workbook's α table (columns ``keys`` and alpha), or None without a workbook.
        keys (list[str]): Columns identifying an edge.
        row_keys (list[str]): Columns identifying the row of an edge (for "row_mean").
        policy (str): "one" (α = 1.0), "row_mean" (mean α of the row's covered edges; 1.0 for a row without one) or
            "drop" (edge removed).
        what (str): Name of the network for the log.
        report (dict): Filled with the counts (edges, without_alpha, policy and the policy's own counts).

    Returns:
        pd.DataFrame: The edges with an ``alpha`` column.

    Raises:
        InputError: If ``policy`` is unknown.
    """
    if policy not in ALPHA_POLICIES:
        raise InputError(f"missing_alpha_policy must be one of {ALPHA_POLICIES}, got {policy!r}")
    if alpha is None:
        report.update({"edges": int(len(edges)), "without_alpha": int(len(edges)), "policy": "no workbook: 1.0"})
        out = edges.copy()
        out["alpha"] = 1.0
        return out
    out = edges.merge(alpha[keys + ["alpha"]], on=keys, how="left")
    missing = out["alpha"].isna().to_numpy(bool)
    n_missing = int(missing.sum())
    rec = {"edges": int(len(out)), "without_alpha": n_missing, "policy": policy}
    if policy == "one":
        out["alpha"] = out["alpha"].fillna(1.0)
    elif policy == "drop":
        out = out.loc[~missing].copy()
        rec["dropped"] = n_missing
    else:  # row_mean
        row = out[row_keys].astype(str).agg("|".join, axis=1)
        means = out.loc[~missing, "alpha"].groupby(row[~missing]).mean()
        filled = row[missing].map(means)
        no_cover = filled.isna().to_numpy(bool)
        rec["rows_without_covered_edge"] = int(row[missing][no_cover].nunique())
        rec["edges_kept_at_one"] = int(no_cover.sum())
        out.loc[missing, "alpha"] = filled.fillna(1.0).to_numpy(float)
    if n_missing:
        logger.warning("[Data] %s: %d of %d edges have no α in the workbook: %s", what, n_missing, rec["edges"],
                       {"one": "α = 1.0", "drop": "removed", "row_mean": "α = mean α of the row's covered edges"}[policy])
    report.update(rec)
    return out


# --------------------------------------------------------------------------------------------------------------------
# external result workbooks
# --------------------------------------------------------------------------------------------------------------------
def _norm_upper(s: pd.Series) -> pd.Series:
    """The series as strings, stripped and upper-cased."""
    return s.astype(str).str.strip().str.upper()


def _level_rows(df: pd.DataFrame, site_col: str) -> pd.Series:
    """Rows of the entity-level β (empty site cell)."""
    return df[site_col].isna() | (df[site_col].astype(str).str.strip() == "")


def _summary_sheet(path, names) -> dict | None:
    """The workbook's own summary sheet (KinOpt "Summary", TFOpt "Optimization Results"), for provenance only."""
    try:
        with pd.ExcelFile(path) as xls:
            name = next((n for n in names if n in xls.sheet_names), None)
            if name is None:
                return None
            df = pd.read_excel(xls, sheet_name=name)
    except Exception:  # provenance only: never stops a run
        return None
    if df.shape[1] < 2:
        return None
    return {str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for k, v in zip(df.iloc[:, 0], df.iloc[:, 1])}


def read_kinopt_starts(run_dir, n_alpha: int, n_beta: int, workbook_alpha: np.ndarray, workbook_beta: np.ndarray):
    """Per-start KinOpt results of a run folder: (params ``[n_starts, n_alpha + n_beta]``, summary in params order,
    record).

    The parameter order is the workbook's (the "Alpha Values" rows, then the "Beta Values" rows). The folder must belong
    to the workbook: its selected start (rank 1) must equal the workbook's α and β to 1e-12.

    Args:
        run_dir (str | Path): The KinOpt run folder (with ``General/multistart_params.npz`` and
            ``General/multistart_summary.csv``).
        n_alpha (int): Number of α rows of the workbook.
        n_beta (int): Number of β rows of the workbook.
        workbook_alpha (np.ndarray): The workbook's α values.
        workbook_beta (np.ndarray): The workbook's β values.

    Returns:
        tuple[np.ndarray, pd.DataFrame, dict]: The per-start parameters, the summary table (rows in the order of
        the parameters) and a provenance record (paths' SHA-256, number of starts, selected start, check value).

    Raises:
        InputError: If a file is missing, the parameter shape does not match the workbook, or the selected start
            differs from the workbook.
    """
    run_dir = Path(str(run_dir)).expanduser()
    npz, csv = run_dir / "General" / "multistart_params.npz", run_dir / "General" / "multistart_summary.csv"
    for f in (npz, csv):
        if not f.is_file():
            raise InputError(f"KinOpt run folder {run_dir}: {f.name} not found (expected General/{f.name}).")
    z = np.load(npz)
    params, start_id = np.asarray(z["params"], float), np.asarray(z["start_id"], int)
    if params.ndim != 2 or params.shape[1] != n_alpha + n_beta:
        raise InputError(f"{npz}: parameters of shape {params.shape}; the workbook has {n_alpha} α + {n_beta} β.")
    summary = pd.read_csv(csv).set_index("start_id").loc[start_id].reset_index()
    order = summary.sort_values("rank" if "rank" in summary else "fun", kind="stable")
    best = int(order.iloc[0]["start_id"])
    p_best = params[list(start_id).index(best)]
    err = max(float(np.max(np.abs(p_best[:n_alpha] - workbook_alpha))),
              float(np.max(np.abs(p_best[n_alpha:] - workbook_beta))))
    if not err <= 1e-12:
        raise InputError(f"KinOpt run folder {run_dir} does not belong to the workbook: its selected start {best} "
                         f"differs from the workbook's α/β by {err:.3g}.")
    rec = {"run_dir": str(run_dir), "params_sha256": file_sha256(npz), "summary_sha256": file_sha256(csv),
           "n_starts": int(len(start_id)), "selected_start": best, "check_vs_workbook_max_abs": err}
    return params, summary, rec


def kinopt_ensemble_members(summary: pd.DataFrame, tol: float) -> list[int]:
    """Start ids of the ensemble: accepted starts (column ``accepted``, else ``success``) whose objective is within
    the relative window fun <= best·(1 + tol) of the best accepted start, in start order.

    Args:
        summary (pd.DataFrame): The per-start summary (start_id, fun, accepted or success).
        tol (float): Relative objective window.

    Returns:
        list[int]: The member start ids.

    Raises:
        InputError: If no start is accepted.
    """
    acc = (summary["accepted"] if "accepted" in summary else summary["success"]).astype(bool).to_numpy()
    fun = summary["fun"].astype(float).to_numpy()
    if not acc.any():
        raise InputError("KinOpt per-start results: no accepted start.")
    best = float(fun[acc].min())
    return [int(s) for s, a, f in zip(summary["start_id"], acc, fun) if a and f <= best * (1.0 + float(tol))]


def _kinopt_ensemble(args, a_df, b_df):
    """(α column, β column, record) from the per-start KinOpt results (kinopt_alpha_source)."""
    mode = _opt(args, "kinopt_alpha_source", "workbook")
    params, summary, rec = read_kinopt_starts(_opt(args, "kinopt_run_dir", ""), len(a_df), len(b_df),
                                              a_df["Alpha"].to_numpy(float), b_df["Beta"].to_numpy(float))
    ids = [int(s) for s in summary["start_id"]]
    tol = float(_opt(args, "kinopt_ensemble_tol", 0.01))
    if mode == "ensemble_member":
        member = int(_opt(args, "kinopt_ensemble_member", -1))
        if member not in ids:
            raise InputError(f"kinopt_ensemble_member {member} is not a start of {rec['run_dir']}.")
        members = [member]
    elif mode == "ensemble_mean":
        members = kinopt_ensemble_members(summary, tol)
    else:
        raise InputError(f"kinopt_alpha_source {mode!r} is not a per-start mode")
    p = params[[ids.index(m) for m in members]]
    mean = p.mean(axis=0)
    na = len(a_df)
    rec.update({"mode": mode, "members": members, "n_members": len(members),
                "tol": tol if mode == "ensemble_mean" else None,
                "alpha_range_max": float(np.max(p[:, :na].max(0) - p[:, :na].min(0)))})
    logger.info("[Data] KinOpt α/β from the per-start results (%s): %d start(s) %s", mode, len(members), members[:20])
    return mean[:na], mean[na:], rec


def kinopt_start_alpha(path, run_dir, tol: float = 0.01):
    """KinOpt's α per start, for the data-driven λ (``weight_smoothing_kin_source = "data"``, N32): (edges, α of the
    ensemble's starts, record).

    The starts are the ensemble of ``kinopt_alpha_source = "ensemble_mean"`` (accepted starts within ``tol`` of the
    best, ``kinopt_ensemble_members``) of the run folder, which must belong to the workbook (``read_kinopt_starts``).

    Args:
        path (str | Path): The KinOpt result workbook or run bundle.
        run_dir (str | Path): The KinOpt run folder.
        tol (float): kinopt_ensemble_tol.

    Returns:
        tuple: (pd.DataFrame ``[protein, psite, kinase]`` in the workbook's α order, np.ndarray ``[n_members,
            n_alpha]``, dict {run_dir, members, n_members, tol}).

    Raises:
        InputError: No workbook, or the run folder does not belong to it.
    """
    if is_absent(path):
        raise InputError("weight_smoothing_kin_source = 'data' needs the KinOpt workbook (kinopt) and its run folder.")
    contract = bundle_contract_for(path)
    if contract is not None:
        a_df, b_df, _ = _sheets_from_bundle(path, contract, "kinase priors (networkmodel)", {})
    else:
        res = read_external_results(path, KINOPT, sheets=("Alpha Values", "Beta Values"))
        a_df, b_df = res.sheets["Alpha Values"].copy(), res.sheets["Beta Values"].copy()
    params, summary, rec = read_kinopt_starts(run_dir, len(a_df), len(b_df), a_df["Alpha"].to_numpy(float),
                                              b_df["Beta"].to_numpy(float))
    ids = [int(x) for x in summary["start_id"]]
    members = kinopt_ensemble_members(summary, tol)
    alpha = params[[ids.index(m) for m in members]][:, :len(a_df)]
    edges = pd.DataFrame({"protein": _norm_upper(a_df["Gene"]), "psite": a_df["Psite"].astype(str).str.strip(),
                          "kinase": _norm_upper(a_df["Kinase"])})
    return edges, alpha, {"run_dir": rec["run_dir"], "members": members, "n_members": len(members), "tol": float(tol)}


def _sheets_from_bundle(path, contract, role: str, report: dict):
    """(α sheet, β sheet, provenance) of a KinOpt/TFOpt **run bundle**, in the columns of the result workbook.

    The bundle's ``tables/edge_weights.parquet`` and ``tables/regulator_weights.parquet`` hold the same α and β as
    the workbook it carries (``provenance/*_results.xlsx``), in tidy form: the regulator-level row is the one whose
    ``component`` is null, as the workbook's is the row with an empty Psite. Reading them as the workbook's sheets
    keeps one mapping to the canonical tables for both forms (tests/test_external_bundles.py checks that the two
    readings of one bundle agree).

    Args:
        path (str | Path): The bundle (``*.kinopt.zip`` / ``*.tfopt.zip``).
        contract (BundleContract): KINOPT_BUNDLE or TFOPT_BUNDLE.
        role (str): What the run uses it for (provenance).
        report (dict): Filled with the bundle's identifiers and the tool's version.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, dict]: The two sheets and the provenance record.
    """
    res = read_external_bundle(path, contract, ("edge_weights", "regulator_weights"))
    ew, rw = res.tables["edge_weights"].copy(), res.tables["regulator_weights"].copy()
    if contract.tool == "KinOpt":
        a_df = ew.rename(columns={"protein": "Gene", "psite": "Psite", "kinase": "Kinase", "alpha": "Alpha"})
        b_df = rw.rename(columns={"kinase": "Kinase", "component": "Psite", "beta": "Beta"})
    else:
        a_df = ew.rename(columns={"mrna": "mRNA", "tf": "TF", "alpha": "Value"})
        b_df = rw.rename(columns={"tf": "TF", "component": "PSite", "beta": "Value", "source": "Source"})
    if contract.tool == "KinOpt" and "kinase_data" in res.manifest:  # tf_orphans.compare_kinopt_fallback
        report["kinase_data"] = res.manifest["kinase_data"]
    report.update({"form": "bundle", "bundle_id": res.manifest.get("bundle_id"),
                   "bundle_schema": res.manifest.get("bundle_schema"), "tool_version": res.version,
                   "selected_start": res.manifest.get("selected_start")})
    logger.info("[Data] %s α/β from the run bundle %s (%s %s)", contract.tool, res.path,
                res.manifest.get("bundle_id"), res.version)
    return a_df, b_df, res.provenance(role=role)


def read_kinopt(path, args=None, report: dict | None = None):
    """(α table ``[protein, psite, kinase, alpha]`` or None, kinase-level β {kinase: β}). Absent workbook: (None, {}).

    Kinase-level β are the "Beta Values" rows with an empty Psite. ``path`` may be the result workbook
    (``kinopt_results.xlsx``) or a KinOpt **run bundle** (``*.kinopt.zip``), whose ``edge_weights`` and
    ``regulator_weights`` tables carry the same α and β (``_sheets_from_bundle``). With an
    ``args.kinopt_alpha_source`` other than "workbook", α and β are replaced by the per-start ensemble
    (``_kinopt_ensemble``). The file's provenance is appended to ``EXTERNAL_RESULTS_PROVENANCE``.

    Args:
        path (str | Path | None): The KinOpt result workbook or run bundle.
        args (argparse.Namespace | None): Run options (kinopt_alpha_source, kinopt_run_dir, kinopt_ensemble_tol,
            kinopt_ensemble_member).
        report (dict | None): Filled with the counts.

    Returns:
        tuple[pd.DataFrame | None, dict]: The α table and the kinase-level β.

    See Also:
        - [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)):
          [docs](https://bibymaths.github.io/KinOpt/)
    """
    report = {} if report is None else report
    if is_absent(path):
        logger.warning(f"[Data] KinOpt results not found ({path!r}): using alpha = 1.0 for all kinase edges and no "
                       "kinase priors (priors: none). See the 'External tools' docs page.")
        EXTERNAL_RESULTS_PROVENANCE.append(absent_provenance(KINOPT, path, role="kinase priors (networkmodel)"))
        report["workbook"] = "absent"
        KINOPT_FITTED_SITES.clear()
        KINOPT_FITTED_EDGES.clear()
        return None, {}
    contract = bundle_contract_for(path)
    if contract is not None:
        a_df, b_df, prov = _sheets_from_bundle(path, contract, "kinase priors (networkmodel)", report)
        res = SimpleNamespace(path=Path(str(path)).expanduser(), sha256=prov["sha256"])
    else:
        res = read_external_results(path, KINOPT, sheets=("Alpha Values", "Beta Values"))
        prov = res.provenance(role="kinase priors (networkmodel)")
        prov["summary_sheet"] = _summary_sheet(res.path, ("Summary",))
        a_df, b_df = res.sheets["Alpha Values"].copy(), res.sheets["Beta Values"].copy()
    if _opt(args, "kinopt_alpha_source", "workbook") != "workbook":
        alpha, beta, prov["per_start"] = _kinopt_ensemble(args, a_df, b_df)
        a_df["Alpha"], b_df["Beta"] = alpha, beta
        report["per_start"] = prov["per_start"]
    EXTERNAL_RESULTS_PROVENANCE.append(prov)
    logger.info(f"[Data] Loading Kinase Alphas from: {res.path}")
    alpha = a_df.rename(columns={"Gene": "protein", "Psite": "psite", "Kinase": "kinase", "Alpha": "alpha"})
    alpha["protein"], alpha["kinase"] = _norm_upper(alpha["protein"]), _norm_upper(alpha["kinase"])
    alpha["psite"] = alpha["psite"].astype(str).str.strip()
    b = b_df.rename(columns={"Kinase": "kinase", "Beta": "beta", "Psite": "psite"})
    b["kinase"] = _norm_upper(b["kinase"])
    level = b[_level_rows(b, "psite")]
    beta = dict(zip(level["kinase"], level["beta"]))
    KINOPT_SITE_BETA.clear()
    KINOPT_FITTED_SITES.clear()
    KINOPT_FITTED_SITES.update(zip(alpha["protein"].astype(str), alpha["psite"].astype(str)))
    KINOPT_FITTED_EDGES.clear()
    KINOPT_FITTED_EDGES.update(zip(alpha["protein"].astype(str), alpha["psite"].astype(str),
                                   alpha["kinase"].astype(str)))
    sites = b[~_level_rows(b, "psite")]
    KINOPT_SITE_BETA.update({(str(k), str(s).strip()): float(v)
                             for k, s, v in zip(sites["kinase"], sites["psite"], sites["beta"])})
    report.update({"workbook": str(res.path), "sha256": res.sha256, "alpha_rows": int(len(alpha)),
                   "kinase_level_beta": len(beta), "site_level_beta_rows_not_used": int(len(b) - len(level))})
    logger.info(f"       Found {len(beta)} kinase priors.")
    return alpha, beta


def read_tfopt(path, report: dict | None = None):
    """(α table ``[target, tf, alpha]`` or None, TF-level β {tf: β}). Absent workbook: (None, {}).

    TFOpt 0.2.0 adds a ``Source`` column to "Beta Values" (protein | mrna | site): the TF-level row is still the one
    with an empty PSite; its Source (which TF-level series TFOpt used) is counted in the report. ``path`` may be the
    result workbook (``tfopt_results.xlsx``) or a TFOpt **run bundle** (``*.tfopt.zip``; ``_sheets_from_bundle``).

    Args:
        path (str | Path | None): The TFOpt result workbook or run bundle.
        report (dict | None): Filled with the counts.

    Returns:
        tuple[pd.DataFrame | None, dict]: The α table and the TF-level β.

    See Also:
        - [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)):
          [docs](https://bibymaths.github.io/TFOpt/)
    """
    report = {} if report is None else report
    if is_absent(path):
        logger.warning(f"[Data] TFOpt results not found ({path!r}): using alpha = 1.0 for all TF edges and no TF "
                       "priors (priors: none). See the 'External tools' docs page.")
        EXTERNAL_RESULTS_PROVENANCE.append(absent_provenance(TFOPT, path, role="TF priors (networkmodel)"))
        report["workbook"] = "absent"
        TFOPT_FITTED_EDGES.clear()
        TFOPT_SITE_BETA.clear()
        return None, {}
    contract = bundle_contract_for(path)
    if contract is not None:
        a_df, b_df, prov = _sheets_from_bundle(path, contract, "TF priors (networkmodel)", report)
        res = SimpleNamespace(path=Path(str(path)).expanduser(), sha256=prov["sha256"])
    else:
        res = read_external_results(path, TFOPT, sheets=("Alpha Values", "Beta Values"))
        prov = res.provenance(role="TF priors (networkmodel)")
        prov["summary_sheet"] = _summary_sheet(res.path, ("Optimization Results",))
        a_df, b_df = res.sheets["Alpha Values"], res.sheets["Beta Values"]
    EXTERNAL_RESULTS_PROVENANCE.append(prov)
    logger.info(f"[Data] Loading TF Alphas from: {res.path}")
    alpha = a_df.rename(columns={"mRNA": "target", "TF": "tf", "Value": "alpha"})
    alpha["target"], alpha["tf"] = _norm_upper(alpha["target"]), _norm_upper(alpha["tf"])
    TFOPT_FITTED_EDGES.clear()
    TFOPT_FITTED_EDGES.update(zip(alpha["target"].astype(str), alpha["tf"].astype(str)))
    b = b_df.rename(columns={"TF": "tf", "Value": "beta", "PSite": "psite"})
    b["tf"] = _norm_upper(b["tf"])
    level = b[_level_rows(b, "psite")]
    beta = dict(zip(level["tf"], level["beta"]))
    sites = b[~_level_rows(b, "psite")]
    TFOPT_SITE_BETA.clear()
    TFOPT_SITE_BETA.update({(str(t), str(s).strip()): float(v)
                            for t, s, v in zip(sites["tf"], sites["psite"], sites["beta"])})
    report.update({"workbook": str(res.path), "sha256": res.sha256, "alpha_rows": int(len(alpha)),
                   "tf_level_beta": len(beta), "site_level_beta_rows_not_used": int(len(b) - len(level)),
                   "negative_tf_level_beta": int(sum(float(v) < 0 for v in beta.values()))})
    if "Source" in b.columns:
        report["tf_level_beta_source"] = {str(k): int(v) for k, v in level["Source"].value_counts().items()}
    logger.info(f"       Found {len(beta)} TF priors.")
    return alpha, beta


def read_collectri_signs(path, report: dict | None = None) -> dict:
    """{(TF, target): +1 | −1} from a CollecTRI file (is_stimulation / is_inhibition, 0/1). A pair whose rows disagree,
    or whose rows have both or neither flag set, has no sign (left out, counted).

    Args:
        path (str | Path): The CollecTRI CSV.
        report (dict | None): Filled with the path, SHA-256 and counts.

    Returns:
        dict: {(TF, target): +1 or -1}, identifiers upper-cased.

    Raises:
        InputError: If the path is absent or not a file.

    See Also:
        - [CollecTRI](https://github.com/saezlab/CollecTRI) ([Müller-Dott et al. 2023](https://doi.org/10.1093/nar/gkad841)):
          [docs](https://github.com/saezlab/CollecTRI#readme)
    """
    report = {} if report is None else report
    if _is_missing_input_path(path) or not Path(str(path)).expanduser().is_file():
        raise InputError(f"tf_sign_source = 'network' needs the CollecTRI file; not found: {path!r} (config key "
                         "collectri).")
    df = pd.read_csv(path, usecols=["source_genesymbol", "target_genesymbol", "is_stimulation", "is_inhibition"])
    src, tgt = _norm_upper(df["source_genesymbol"]), _norm_upper(df["target_genesymbol"])
    stim = pd.to_numeric(df["is_stimulation"], errors="coerce").fillna(0).astype(int).to_numpy()
    inh = pd.to_numeric(df["is_inhibition"], errors="coerce").fillna(0).astype(int).to_numpy()
    sign = np.where((stim == 1) & (inh == 0), 1, np.where((inh == 1) & (stim == 0), -1, 0))
    frame = pd.DataFrame({"tf": src.to_numpy(), "target": tgt.to_numpy(), "sign": sign})
    agg = frame.groupby(["tf", "target"])["sign"].agg(["min", "max"])
    ok = (agg["min"] == agg["max"]) & (agg["min"] != 0)
    signs = {k: int(v) for k, v in agg.loc[ok, "min"].items()}
    report.update({"path": str(path), "sha256": file_sha256(path), "rows": int(len(df)), "pairs": int(len(agg)),
                   "pairs_with_sign": int(ok.sum()), "pairs_without_sign": int((~ok).sum())})
    return signs


def attach_tf_signs(df_tf: pd.DataFrame, *, source: str, missing: str, signs: dict | None,
                    report: dict) -> pd.DataFrame:
    """The TF edges with a ``sign`` column (tf_sign_source "network" / "none"); unchanged for "beta".

    "none" gives sign 1.0 on every edge; "network" takes the CollecTRI sign of each edge, and an edge without one is
    activating (sign 1.0), dropped or an error according to ``missing``.

    Biology: a transcription factor can activate one gene and repress another, so the sign belongs to the edge, not to
    the TF. "beta" infers one sign per TF from TFOpt's fit (a repressor overall or an activator overall); "network"
    uses CollecTRI's curated mode of regulation for each TF→target pair, which keeps a TF that activates some targets
    and represses others; "none" assumes every regulation is activating. Most curated edges are activating, which is why
    an edge without a curated sign defaults to activating.

    Args:
        df_tf (pd.DataFrame): The TF edges (columns tf, target, ...).
        source (str): "beta", "network" or "none".
        missing (str): "activating", "drop" or "error".
        signs (dict | None): {(TF, target): ±1} from ``read_collectri_signs`` (for "network").
        report (dict): Filled with the sign source and counts.

    Returns:
        pd.DataFrame: The edges, with a ``sign`` column unless ``source`` is "beta".

    Raises:
        InputError: If ``source`` or ``missing`` is unknown, or an edge has no sign under ``missing = "error"``.
    """
    if source not in SIGN_SOURCES:
        raise InputError(f"tf_sign_source must be one of {SIGN_SOURCES}, got {source!r}")
    if missing not in SIGN_MISSING:
        raise InputError(f"tf_sign_policy_missing must be one of {SIGN_MISSING}, got {missing!r}")
    report["tf_sign_source"] = source
    if source == "beta":
        return df_tf
    if source == "none":
        out = df_tf.copy()
        out["sign"] = 1.0
        return out
    s = [(signs or {}).get((t, g)) for t, g in zip(df_tf["tf"], df_tf["target"])]
    have = np.array([v is not None for v in s], dtype=bool)
    out = df_tf.copy()
    out["sign"] = [float(v) if v is not None else 1.0 for v in s]
    rec = {"edges": int(len(out)), "activating": int(sum(v == 1 for v in s)),
           "repressing": int(sum(v == -1 for v in s)), "without_sign": int((~have).sum()), "policy_missing": missing}
    if (~have).any():
        pairs = [f"{t}->{g}" for t, g, h in zip(out["tf"], out["target"], have) if not h]
        if missing == "error":
            raise InputError(f"tf_sign_source = 'network': {len(pairs)} TF edge(s) have no CollecTRI sign "
                             f"(tf_sign_policy_missing = 'error'): {pairs[:20]}")
        if missing == "drop":
            out = out.loc[have].copy()
            rec["dropped"] = len(pairs)
        logger.warning("[Data] %d TF edges have no CollecTRI sign: %s %s", len(pairs),
                       "dropped" if missing == "drop" else "activating", pairs[:20])
    report["tf_signs"] = rec
    return out


# --------------------------------------------------------------------------------------------------------------------
# conditions (issue #82)
# --------------------------------------------------------------------------------------------------------------------
#: The columns of the conditions table the model reads; every other column of the file is kept as given.
CONDITION_COLUMNS = ("condition", "stimulus", "perturbation", "dose", "description")
#: Column labels accepted for the condition identifier (case-insensitive, spaces as underscores).
CONDITION_ID_ALIASES = ("condition", "condition_id", "conditionid", "id")


def condition_column(df) -> str | None:
    """The condition column of a wide input file, by its own label, or None (issue #82).

    Args:
        df (pd.DataFrame): A wide input file as read (labels not normalised).

    Returns:
        str | None: The file's own label of the condition column.
    """
    for c in df.columns:
        if str(c).strip().lower().replace(" ", "_") in ("condition", "condition_id", "conditionid"):
            return c
    return None


def replicate_column(df) -> str | None:
    """The replicate column of a wide input file, by its own label, or None (study inputs, owner decision
    2026-12-21: every replicate is an observation of its own; a file without the column has one value per key).

    Args:
        df (pd.DataFrame): A wide input file as read (labels not normalised).

    Returns:
        str | None: The file's own label of the replicate column.
    """
    for c in df.columns:
        if str(c).strip().lower().replace(" ", "_") in ("replicate", "replicate_id", "replicateid"):
            return c
    return None


def read_conditions(path, report: dict | None = None) -> pd.DataFrame | None:
    """The conditions table ``[condition, stimulus, perturbation, dose, description, ...]``; an absent path ("",
    None, "NA", "-") gives None (one implicit condition, ``phoskintime.networkmodel.data.conditions.DEFAULT_CONDITION``).

    One row per condition of the experiment (issue #82). ``condition`` is the identifier the observation files refer
    to in their own ``Condition`` column; ``stimulus`` and ``description`` are free text; ``perturbation`` is the
    declared intervention in the vocabulary of ``phoskintime.networkmodel.sim.experiments`` (``inhibit``,
    ``knockout``, ``knockdown``, ``remove_edge``, ``set``, ``pulse``) -- see
    ``phoskintime.networkmodel.data.conditions.parse_perturbations`` for its two written forms -- and ``dose`` is the
    number it takes when the entry does not carry one. Any further column is kept unchanged (extensible columns).

    Identifiers are stripped and keep their case (as sites do); a row with an empty identifier is dropped and
    counted. Duplicate identifiers are kept and counted here (the rule ``duplicate_condition_id`` reports them).

    Args:
        path (str | Path | None): The conditions CSV/TSV, or an absent-path marker.
        report (dict | None): Filled with the counts (path, sha256, rows, conditions, duplicates, dropped).

    Returns:
        pd.DataFrame | None: The table, or None when no file is given.

    Raises:
        FileNotFoundError: If a non-absent path does not exist.
        InputError: If the file has no condition identifier column.
    """
    report = {} if report is None else report
    if _is_missing_input_path(path):
        return None  # nothing is recorded: the counts of an input set without conditions stay what they were
    p = Path(str(path).strip())
    if not p.is_file():
        raise FileNotFoundError(f"conditions file does not exist: {str(p)!r}. Use an empty string, None, 'NA' or '-' "
                                "when the data form one condition.")
    raw = _normcols(pd.read_csv(p, sep="\t" if p.suffix.lower() in (".tsv", ".tab") else ","))
    col = _find_col(raw, list(CONDITION_ID_ALIASES))
    if col is None:
        raise InputError(f"conditions file {p}: needs a condition identifier column (one of "
                         f"{', '.join(CONDITION_ID_ALIASES)}); found {list(raw.columns)}")
    out = raw.rename(columns={col: "condition"})
    blank = out["condition"].map(_blank).to_numpy(bool)
    out = out.loc[~blank].copy()
    out["condition"] = out["condition"].astype(str).str.strip()
    for name in ("stimulus", "perturbation", "description"):
        out[name] = out[name].fillna("").astype(str).str.strip() if name in out.columns else ""
    out["dose"] = pd.to_numeric(out["dose"], errors="coerce") if "dose" in out.columns else np.nan
    rest = [c for c in out.columns if c not in CONDITION_COLUMNS]
    out = out[[*CONDITION_COLUMNS, *rest]].reset_index(drop=True)
    report.update({"path": str(p), "resolved_path": str(p.resolve()), "sha256": file_sha256(p),
                   "rows": int(len(raw)), "conditions": int(out["condition"].nunique()),
                   "duplicate_ids": int(len(out) - out["condition"].nunique()),
                   "rows_with_empty_cell_dropped": int(blank.sum()),
                   "extra_columns": [str(c) for c in rest]})
    logger.info("[Data] Loaded %d condition(s): %s", out["condition"].nunique(),
                ", ".join(map(str, out["condition"].unique()[:10])))
    return out


# --------------------------------------------------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------------------------------------------------
def _n_missing(df, xcols) -> int:
    """Missing or non-numeric values in the time columns of an input file (dropped by the scaling step)."""
    return int(df[xcols].apply(pd.to_numeric, errors="coerce").isna().to_numpy().sum()) if xcols else 0


def _check_time_columns(df, grid, path, what, *, time_unit="min", scale_method=None, positional_ok=False,
                        header=None):
    """The time columns of ``df`` in grid order (``time_columns.time_columns``: named by their time, on the grid;
    x1, x2, ... refused with the conversion command; N37)."""
    return list(time_columns(list(df.columns), grid, time_unit=time_unit, what=what, path=path,
                             scale_method=scale_method, positional_ok=positional_ok, header=header))


def _state_column(raw: pd.DataFrame, path) -> pd.DataFrame:
    """The MS table with its optional ``State`` column (no-hardcoding phases 2 and 3; KNOWN_ISSUES V51).

    A ``State`` column names the state a row measures: ``me2`` (the row's site in state me2), ``K4:me2`` or
    ``S15:p+T18:p`` (every named site in its state; state names of the sites' PTM types, ``modified`` or
    ``unmodified``). Such a row is fitted against the sum of the forms of that pattern (``model.observables``); an
    empty State is the site's marginal, the only meaning before. A column without a value is dropped, so the rows are
    v0.7.1's bit for bit; otherwise it is kept as ``State`` (empty for the marginal rows).

    Raises:
        InputError: A row with a State and no Psite (a State is a site's), or a State that is not a pattern.
    """
    cols = [c for c in raw.columns if str(c).strip().lower() == "state"]
    if not cols:
        return raw
    col = cols[0]
    values = raw[col].fillna("").astype(str).str.strip().replace({"nan": "", "NaN": ""})
    filled = values.ne("")
    if not filled.any():
        return raw.drop(columns=[col])
    psite = next((c for c in raw.columns if str(c).strip().lower() in ("psite", "site")), None)
    no_site = filled & (raw[psite].fillna("").astype(str).str.strip().replace({"nan": ""}).eq("")
                        if psite is not None else True)
    if np.any(no_site):
        rows = [int(i) + 2 for i in raw.index[no_site][:5]]  # file lines (header = 1)
        raise InputError(f"MS file {path}: {int(np.sum(no_site))} row(s) with a State but no Psite (lines {rows}); a "
                         "State is the state of the row's site (its Psite)")
    bad = filled & ~values.str.fullmatch(_STATE_RE)
    if bad.any():
        rows = [int(i) + 2 for i in raw.index[bad][:5]]
        raise InputError(f"MS file {path}: {int(bad.sum())} State value(s) are not a pattern (lines {rows}, e.g. "
                         f"{values[bad].iloc[0]!r}); write a state (me2), site:state (K4:me2) or several joined by "
                         "'+' (S15:p+T18:p)")
    out = raw.drop(columns=[col])
    out["State"] = values
    return out


#: a State value: state, site:state, joined by "+"
_STATE_RE = r"(?:[A-Za-z0-9_]+:)?[A-Za-z_][A-Za-z0-9_]*(?:\+(?:[A-Za-z0-9_]+:)?[A-Za-z_][A-Za-z0-9_]*)*"


def read_ms(path, *, time_points, scaling_method, report: dict | None = None, time_unit: str = "min",
            positional_ok: bool = False):
    """(protein observations ``[protein, time, fc]``, phospho observations ``[protein, psite, time, fc]``) from the MS
    file, scaled by ``scaling_method`` (phoskintime.networkmodel.utils.process_and_scale_raw_data; fc_start = each series divided
    by its value at the first time). Rows with an empty Psite are protein rows.

    Values that are not finite after scaling are dropped and counted. The scaling report goes to
    ``SCALING_REPORT["ms"]``.

    Args:
        path (str | Path): The MS CSV (GeneID, Psite, optional State, one column per time named by the time;
            ``_state_column``). With a State, the phospho table has a ``state`` column ("" for a site's marginal).
        time_points (array-like): The protein time grid, minutes (every time column on it).
        scaling_method (str): Scaling method passed to ``process_and_scale_raw_data``.
        report (dict | None): Filled with the counts.
        time_unit (str): Unit of the time headers ("min", "h", "s").
        positional_ok (bool): Accept x1, x2, ... by position (the rebuild of a run made with v0.7.1 or earlier).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The protein and phospho observations.

    Raises:
        InputError: If a time column is named x1.. or is not on the grid, or there is no GeneID column.
    """
    report = {} if report is None else report
    raw = _state_column(pd.read_csv(path), path)
    with_state = "State" in raw.columns  # rows of one state (V51): their own series
    tcol = dict(time_unit=time_unit, positional_ok=positional_ok, header=header_cells(path))
    xcols = _check_time_columns(raw, time_points, path, "MS", scale_method=scaling_method, **tcol)
    cond_raw = condition_column(raw)  # issue #82: one row per (entity, site, condition) when the file declares one
    rep_raw = replicate_column(raw)  # study inputs: one row per replicate, each its own series
    SCALING_REPORT["ms"] = {}
    tidy = _normcols(process_and_scale_raw_data(raw, time_points=time_points,
                                                id_cols=["GeneID", "Psite", *( [cond_raw] if cond_raw else []),
                                                         *(["State"] if with_state else []),
                                                         *([rep_raw] if rep_raw else [])],
                                                scale_method=scaling_method, report=SCALING_REPORT["ms"],
                                                what="MS", path=path, **tcol))
    gcol, scol = _find_col(tidy, ["geneid", "protein"]), _find_col(tidy, ["psite", "site"])
    ccol = _find_col(tidy, ["condition", "condition_id", "conditionid"]) if cond_raw else None
    if gcol is None:
        raise InputError(f"MS file {path}: no GeneID column; found {list(raw.columns)}")
    if scol is None:
        tidy["psite"], scol = "", "psite"
    else:
        tidy[scol] = tidy[scol].fillna("").astype(str).str.strip().replace({"nan": "", "NaN": ""})
    stcol = _find_col(tidy, ["state"]) if with_state else None
    rcol = _find_col(tidy, ["replicate", "replicate_id", "replicateid"]) if rep_raw else None
    out = tidy[[gcol, scol, "time", "fc", *([ccol] if ccol else []), *([stcol] if stcol else []),
                *([rcol] if rcol else [])]].copy()
    out.columns = ["protein", "psite", "time", "fc", *(["condition"] if ccol else []), *(["state"] if stcol else []),
                   *(["replicate"] if rcol else [])]
    if rcol:
        out["replicate"] = out["replicate"].astype(str).str.strip()
    if stcol:
        out["state"] = out["state"].fillna("").astype(str).str.strip().replace({"nan": ""})
    out["protein"] = out["protein"].astype(str).str.strip().str.upper()
    out["fc"] = pd.to_numeric(out["fc"], errors="coerce")
    out["time"] = pd.to_numeric(out["time"], errors="coerce")
    if ccol:
        out["condition"] = out["condition"].astype(str).str.strip()
    n = len(out)
    out = out.dropna(subset=["fc", "time"])
    is_prot = out["psite"].str.len().eq(0)
    tail = ["condition"] if ccol else []
    rtail = ["replicate"] if rcol else []
    df_prot = out.loc[is_prot, ["protein", "time", "fc", *tail, *rtail]].reset_index(drop=True)
    df_pho = out.loc[~is_prot, ["protein", "psite", "time", "fc", *tail, *(["state"] if stcol else []), *rtail]
                     ].reset_index(drop=True)
    report.update({"path": str(path), "rows": int(len(raw)), "time_columns": len(xcols),
                   "missing_values_dropped": _n_missing(raw, xcols), "values_after_scaling": int(n),
                   "non_finite_after_scaling_dropped": int(n - len(out)),
                   "protein_values": int(len(df_prot)), "phospho_values": int(len(df_pho))})
    if ccol:
        report["conditions"] = sorted(set(out["condition"]))
    if rcol:
        report["replicates"] = sorted(set(out["replicate"]))
    return df_prot, df_pho


def read_rna(path, *, time_points, scaling_method, report: dict | None = None, time_unit: str = "min",
             positional_ok: bool = False) -> pd.DataFrame:
    """RNA observations ``[protein, time, fc]``; an absent path ("", None, "NA", "-") gives an empty table.

    Values that are not finite after scaling are dropped and counted. The scaling report goes to
    ``SCALING_REPORT["rna"]``.

    Args:
        path (str | Path | None): The RNA CSV (GeneID, one column per time named by the time), or an absent-path
            marker.
        time_points (array-like): The RNA time grid, minutes (every time column on it).
        scaling_method (str): Scaling method passed to ``process_and_scale_raw_data``.
        report (dict | None): Filled with the counts.
        time_unit (str): Unit of the time headers ("min", "h", "s").
        positional_ok (bool): Accept x1, x2, ... by position (the rebuild of a run made with v0.7.1 or earlier).

    Returns:
        pd.DataFrame: The RNA observations (empty when the path is absent).

    Raises:
        FileNotFoundError: If a non-absent path does not exist.
        ValueError: If there is no gene identifier column or the scaled table lacks protein, time or fc.
        InputError: If a time column is named x1.. or is not on the grid.
    """
    report = {} if report is None else report
    if _is_missing_input_path(path):
        logger.info("[Data] RNA input not provided; continuing with empty RNA modality.")
        report["path"] = None
        return _empty_tidy_rna()
    rna_path = str(path).strip()
    if not os.path.exists(rna_path):
        raise FileNotFoundError(f"RNA input path does not exist: {rna_path!r}. Use an empty string, None, 'NA', or '-' "
                                "only when RNA is intentionally absent.")
    raw = _normcols(pd.read_csv(rna_path))
    gcol = _find_col(raw, ["geneid", "mrna", "gene", "protein"])
    if gcol is None:
        raise ValueError(f"Could not find RNA gene identifier column in {rna_path!r}. Expected one of: geneid, mrna, "
                         f"gene, protein. Found columns: {list(raw.columns)}")
    tcol = dict(time_unit=time_unit, positional_ok=positional_ok, header=header_cells(rna_path))
    xcols = _check_time_columns(raw, time_points, rna_path, "RNA", scale_method=scaling_method, **tcol)
    raw = raw.rename(columns={gcol: "protein"})
    ccol = condition_column(raw)  # issue #82
    rep = replicate_column(raw)  # study inputs: one row per replicate
    SCALING_REPORT["rna"] = {}
    df = _normcols(process_and_scale_raw_data(raw, time_points=time_points,
                                              id_cols=["protein", *([ccol] if ccol else []), *([rep] if rep else [])],
                                              scale_method=scaling_method, report=SCALING_REPORT["rna"],
                                              what="RNA", path=rna_path, **tcol))
    missing = {"protein", "time", "fc"} - set(df.columns)
    if missing:
        raise ValueError(f"Processed RNA table is missing required columns: {missing}. Found columns: "
                         f"{list(df.columns)}")
    tail = ["condition"] if ccol else []
    if ccol:
        df = df.rename(columns={_find_col(df, ["condition", "condition_id", "conditionid"]): "condition"})
    if rep:
        df = df.rename(columns={_find_col(df, ["replicate", "replicate_id", "replicateid"]): "replicate"})
        tail = [*tail, "replicate"]
    df = df[["protein", "time", "fc", *tail]].copy()
    df["protein"] = df["protein"].astype(str).str.strip().str.upper()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["fc"] = pd.to_numeric(df["fc"], errors="coerce")
    if ccol:
        df["condition"] = df["condition"].astype(str).str.strip()
    n = len(df)
    df = df.dropna(subset=["protein", "time", "fc"]).reset_index(drop=True)
    report.update({"path": rna_path, "rows": int(len(raw)), "time_columns": len(xcols),
                   "missing_values_dropped": _n_missing(raw, xcols), "values_after_scaling": int(n),
                   "non_finite_after_scaling_dropped": int(n - len(df))})
    if ccol:
        report["conditions"] = sorted(set(df["condition"]))
    if rep:
        df["replicate"] = df["replicate"].astype(str).str.strip()
        report["replicates"] = sorted(set(df["replicate"]))
    logger.info(f"[Data] Loaded {len(df)} RNA points.")
    return df


# --------------------------------------------------------------------------------------------------------------------
# the one path
# --------------------------------------------------------------------------------------------------------------------
def load_data(args):
    """Load every networkmodel input (see the module docstring) and return the seven tables.

    A thin wrapper over ``phoskintime.networkmodel.data.dataset.load_dataset`` (S7, GitHub issue #79): it builds a
    ``DatasetSpec`` from ``args`` and returns the ``Dataset``'s seven tables. The readers, their order and the
    tables are unchanged (tests/test_networkmodel_io.py compares them with the golden snapshot in
    tests/fixtures/dataset_golden).

    ``args``: kinase_net, tf_net, ms, rna, kinopt, tfopt; optional time_points_protein / time_points_rna /
    scaling_method (default: the config's) and the options missing_alpha_policy, tf_sign_source,
    tf_sign_policy_missing, collectri, kinopt_alpha_source, kinopt_run_dir, kinopt_ensemble_tol,
    kinopt_ensemble_member (default: the behaviour before v0.7.0), input_strictness and dataset_manifest.

    Clears and refills ``EXTERNAL_RESULTS_PROVENANCE``, ``SCALING_REPORT``, ``INPUT_REPORT`` and ``LAST_DATASET``.

    Args:
        args (argparse.Namespace): Paths and options as above.

    Returns:
        tuple: (df_kin, df_tf, df_prot, df_pho, df_rna, kin_beta, tf_beta): kinase edges, TF edges, protein,
        phospho and RNA observations (DataFrames), kinase-level β and TF-level β (dicts).
    """
    global LAST_DATASET
    from phoskintime.networkmodel.data.dataset import DatasetSpec, load_dataset, spec_from_manifest

    manifest = _opt(args, "dataset_manifest", "") or ""
    if manifest:  # the input set comes from a manifest; the run records its hash (metadata.json "dataset")
        spec = spec_from_manifest(manifest, options={k: _opt(args, k, None) for k in
                                                     ("missing_alpha_policy", "tf_sign_source",
                                                      "tf_sign_policy_missing", "kinopt_alpha_source",
                                                      "kinopt_run_dir", "kinopt_ensemble_tol",
                                                      "kinopt_ensemble_member")
                                                     if _opt(args, k, None) is not None},
                                  strictness=str(_opt(args, "input_strictness", "strict") or "strict"))
        logger.info("[Data] Input set from the dataset manifest %s (sha256 %s)", manifest, spec.manifest_sha256)
    else:
        spec = DatasetSpec.from_args(args)
    LAST_DATASET = load_dataset(spec)
    return LAST_DATASET.as_tuple()
