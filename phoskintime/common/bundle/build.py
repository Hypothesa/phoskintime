"""Write the run bundle of a finished network-model run (``<run>.pkt/`` or ``<run>.pkt.zip``).

A bundle is the external, versioned form of a run for phoskintime-vis and other readers: ``manifest.json``,
``provenance/`` (the run's metadata, configuration, logs and, when small enough, copies of its inputs), ``tables/``
(Parquet, typed by ``tables.json``) and ``arrays/`` (``.npy``). The run folder is read, never modified. Every table of
the contract is present or listed in ``manifest.missing`` with the reason; ``null`` means missing, never 0.

Main entry points: ``make_bundle`` (write a bundle), ``build_tables`` (the tables and arrays only),
``default_output``, ``typed_table`` and ``split_parameter_name``.
"""
from __future__ import annotations

import builtins
import hashlib
import io
import json
import re
import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.common.bundle.contract import BUNDLE_SCHEMA, CONDITIONS_SCHEMA, DESCRIBED_FIELDS_SCHEMA, \
    LATEST_SCHEMA, PER_LAYER_SCHEMA, \
    load_contract, order_sha256

REPOSITORY = "https://github.com/bibymaths/phoskintime"
DOI = "10.5281/zenodo.15334702"  # all versions
WORKFLOW = "networkmodel"
#: model_trajectories.csv "type" -> contract layer id
LAYERS = {"RNA": "rna", "Protein": "protein", "Phosphorylation": "phospho"}
LAYER_LABELS = {"rna": "mRNA", "protein": "Protein", "phospho": "Phosphosite"}
#: Files of the run folder copied to provenance/ when present.
PROVENANCE_FILES = ("metadata.json", "command.txt", "console.log", "config_resolved.yaml", "priors_resolved.csv",
                    "priors_laplacian.json",
                    "mode_metadata.json", "fitted_params_picked.json", "parameter_status.csv",
                    "profiles/profile_reference.json", "profiles/profile_walk.json", "model/model.xml", "model/forms.tsv",
                    "model/conditions.tsv",
                    "posterior/posterior_diagnostics.json",
                    "posterior/posterior_summary.csv", "model_inputs.csv")
#: Files of each MCMC job (mcmc/<job>/) copied to provenance/mcmc/<job>/ (plus its corner*.png).
MCMC_FILES = ("posterior_summary.csv", "laplace_vs_mcmc.csv", "diagnostics.json", "state.json")
NOT_PRODUCED = "not produced by the network model"
#: reason for the tables of perturbations: they are experiments on the finished model, not outputs of the run
#: schema 1.3: a model without data (phoskintime build) has no fit; its predictions are this scenario and sample
UNFITTED_SCENARIO, UNFITTED_SAMPLE = "prediction", "given"
NEEDS_DATA = "a model without data (fitted false): needs observations"
EXPERIMENTS = "not part of a run: in-silico experiments are written as experiment bundles (phoskintime simulate)"
#: Units of table columns (written to manifest.files[].columns[].unit; time is in minutes, values are fold changes).
COLUMN_UNITS = {"trajectories": {"time": "min", "value_obs": "fold change", "value_pred": "fold change"},
                "trajectories_dense": {"time": "min", "value_pred": "fold change"},
                "kinase_activity": {"time": "min"},
                "steady_state": {"time": "min", "value": "model level (not a fold change)"}}


class BundleError(RuntimeError):
    """The run folder cannot be bundled (the message says why)."""


#: a species id of a generated form table (model.form_table: ``F_<gene>_<code>``)
_GENERATED_SPECIES = re.compile(r"<species\b[^>]*\bid=\"F_")
#: the file next to model.xml that lists a generated model's forms, one row per form and site (exchange.sbml)
FORMS_FILE = "forms.tsv"


def _model_xml(run: Path) -> Path | None:
    """The run's SBML model: ``model/model.xml`` (a fitted run) or ``model.xml`` (a model without data)."""
    return _first(Path(run), "model/model.xml", "model.xml")


def has_generated_forms(run: Path) -> bool:
    """True when the run's model has generated forms (``F_<gene>_<code>`` species; mechanism files with
    ``[[site_groups]]``, model.form_table)."""
    xml = _model_xml(run)
    return bool(xml and _GENERATED_SPECIES.search(xml.read_text(encoding="utf-8", errors="replace")))


def _state_patterns(df: pd.DataFrame | None) -> list:
    """The ``state_pattern`` of each row of a run's trajectory file (None: a marginal; no column: all None)."""
    if df is None or "state_pattern" not in df.columns:
        return [None] * (0 if df is None else len(df))
    return [_nullable_str(v) for v in df["state_pattern"]]


def condition_folders(run: Path) -> dict:
    """``{condition id: its folder}`` of a run over several experimental conditions (``metadata.json``
    ``conditions_run``: ids and folders, written by ``networkmodel.run.conditions_run.record``); empty for any other
    run."""
    rec = _run_meta(Path(run)).get("conditions_run")
    if not isinstance(rec, dict) or int(rec.get("n", 0) or 0) < 2:
        return {}
    folders = rec.get("folders") or {}
    return {str(c): Path(run) / str(folders.get(c, f"{CONDITIONS_FOLDER}/{c}")) for c in rec.get("ids", [])}


def _run_policy(run: Path) -> str:
    """The run's initial_condition_policy from its metadata.json ("data" when not recorded, as ``_initial_state``)."""
    meta = run / "metadata.json"
    if not meta.is_file():
        return "data"
    try:
        es = json.loads(meta.read_text(encoding="utf-8")).get("effective_settings") or {}
    except (OSError, ValueError):
        return "data"
    return str(es.get("initial_condition_policy") or "data")


def described_fields(run: Path) -> list:
    """The manifest fields of schema 1.7 a run's bundle will carry: "study" (the run has study/study.json),
    "removed_parameters" and "latent_tfs" (in its metadata.json)."""
    run = Path(run)
    out = ["study"] if (run / "study" / "study.json").is_file() else []
    meta = run / "metadata.json"
    if meta.is_file():
        m = json.loads(meta.read_text(encoding="utf-8"))
        out += [k for k in ("removed_parameters", "latent_tfs") if isinstance(m.get(k), dict)]
    return out


def schema_for(run: Path) -> str:
    """The bundle schema a run is written in: 1.5 (``CONDITIONS_SCHEMA``) for a run over several experimental
    conditions (``condition_folders``), 1.4 (``LATEST_SCHEMA``) for a model with generated forms or State series
    (``model_trajectories.csv`` rows with a ``state_pattern``), else 1.3 (``BUNDLE_SCHEMA``), unchanged. A run under
    initial_condition_policy "per_layer" (N18) is written as 1.6 (``PER_LAYER_SCHEMA``, which has 1.5's tables). A run
    whose manifest has study, removed_parameters or latent_tfs (``described_fields``) is written as 1.7
    (``DESCRIBED_FIELDS_SCHEMA``: 1.6's tables, those fields described)."""
    if described_fields(Path(run)):
        return DESCRIBED_FIELDS_SCHEMA
    if _run_policy(Path(run)) == "per_layer":
        return PER_LAYER_SCHEMA
    if condition_folders(run):
        return CONDITIONS_SCHEMA
    if has_generated_forms(run):
        return LATEST_SCHEMA
    traj = _first(Path(run), "model_trajectories.csv", "tables/model_trajectories.csv")
    if traj is not None:
        head = pd.read_csv(traj, nrows=0)
        if "state_pattern" in head.columns and any(_state_patterns(pd.read_csv(traj, usecols=["state_pattern"]))):
            return LATEST_SCHEMA
    return BUNDLE_SCHEMA


@dataclass
class BuiltTables:
    """Tables and arrays derived from a run folder, with what is missing or skipped and why.

    Attributes:
        tables (dict): Contract table name to DataFrame.
        arrays (dict): Array name to ``(array, axes, unit)``.
        matrix_labels (list): Labels of the matrix arrays.
        missing (list): Entries for contract tables that could not be built, with the reason.
        skipped (list): Entries for outputs deliberately left out, with the reason.
        warnings (list): Warning entries (``code``, ``message``) for the manifest.
    """

    tables: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)
    matrix_labels: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.is_file() else None


def _first(run: Path, *names) -> Path | None:
    for n in names:
        if (run / n).is_file():
            return run / n
    return None


_NAME = re.compile(r"^(?P<prefix>[A-Za-z_]+?)\[(?P<entity>[^\]]+)\]$")


def split_parameter_name(name: str) -> dict:
    """protein / psite / kinase of a network-model parameter name (``A_i[ABL2]``, ``Dp_i[ABL2_S_620]``,
    ``c_k[MAPK3]``, ``tf_scale``).

    The parameter table (``model.parameter_table``) says what a group's entries belong to: a kinase group's name gives
    the kinase, a site group's is split at the first ``_`` of the entity into protein and psite, a protein group's gives
    the protein. The noise parameters ``sigma[<modality>]`` (log_fc_gaussian, phoskintime.networkmodel.fit.noise) give
    all None; other bracketed names give the protein. Names without brackets give all None.

    Args:
        name (str): Parameter name.

    Returns:
        dict: ``protein``, ``psite`` and ``kinase`` (each a string or None).
    """
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    out = {"protein": None, "psite": None, "kinase": None}
    m = _NAME.match(str(name))
    if not m:
        return out
    prefix, entity = m.group("prefix"), m.group("entity")
    if prefix == "sigma":  # a modality's noise sd, not an entity of the network
        return out
    e = ParameterTable.default().entity(name)  # what the group's entries belong to (model.parameter_table)
    if e["group"] is not None:
        return {k: e[k] for k in out}
    out["protein"] = entity  # a bracketed name of no group of the table: the protein, as before
    return out


def _state(layer: str, protein: str, psite, pattern=None) -> str:
    if layer == "rna":
        return f"{protein}_R"
    if layer == "protein":
        return f"{protein}_P"
    return f"{protein}_{psite}" if pattern is None else f"{protein}_{psite}|{pattern}"


def _nullable_str(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) == "" else str(v)


# ---------------------------------------------------------------------------------------------- tables

#: The data a data-driven regulator is driven by (metadata regulators.data_driven[<tf>].measurement) -> layer.
_DRIVE_LAYERS = {"mrna": "rna", "rna": "rna", "protein": "protein"}


def _prescribed(run: Path) -> set:
    """The rows that are model inputs, not observations: what the run's ``prescribed`` option names, and the
    series a data-driven regulator is driven by (``regulators.data_driven``: an orphan TF follows its own mRNA or
    protein data, and its listed sites), and the protein of a TF with a declared drive (``regulators.declared_drive``);
    empty for a run with none of them."""
    from phoskintime.networkmodel.run.options import prescribed_keys

    try:
        meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    out = set(prescribed_keys(((meta.get("effective_settings") or {}).get("options") or {}).get("prescribed", "")))
    for tf, how in ((meta.get("regulators") or {}).get("data_driven") or {}).items():
        if not isinstance(how, dict):
            continue
        layer = _DRIVE_LAYERS.get(str(how.get("measurement", "")).lower())
        if layer:
            out.add((layer, str(tf), None))
        out |= {("phospho", str(tf), str(site)) for site in (how.get("psites") or [])}
    # TFOpt#31: a TF without data whose activity is a declared tf_drive (regulators.declared_drive): its activity in
    # the TF input is prescribed, so its protein row is too (it has no data; its own states influence nothing)
    for tf in (((meta.get("regulators") or {}).get("declared_drive") or {}).get("tfs") or {}):
        out.add(("protein", str(tf), None))
    return out


def _roles(traj: pd.DataFrame, prescribed: set) -> list:
    """The role of each trajectory row (schema 1.2): ``prescribed`` (a model input, `_prescribed`), else
    ``unobserved`` when its state has no observation at any time (in its condition), else ``observed``."""
    has_obs = "value_obs" in traj.columns
    keys = list(zip(traj["layer"], traj["protein"], [s if lay == "phospho" else None
                                                       for lay, s in zip(traj["layer"], traj["psite"])]))
    patterns = ([_nullable_str(p) for p in traj["state_pattern"]] if "state_pattern" in traj.columns
                else [None] * len(traj))
    if any(p is not None for p in patterns):  # schema 1.4: a State series is a series of its own
        keys = [k if p is None else (*k, p) for k, p in zip(keys, patterns)]
    seen = set()
    if has_obs:
        cond = traj["condition"] if "condition" in traj.columns else pd.Series([None] * len(traj), index=traj.index)
        seen = {(k, c) for k, c, v in zip(keys, cond, traj["value_obs"]) if pd.notna(v)}
        conds = list(cond)
    out = []
    for i, k in enumerate(keys):
        if k in prescribed:
            out.append("prescribed")
        elif has_obs and (k, conds[i]) not in seen:
            out.append("unobserved")
        else:
            out.append("observed")
    return out


def _with_inputs(run: Path, traj: pd.DataFrame, out: BuiltTables) -> pd.DataFrame:
    """The data the data-driven TFs read (model_inputs.csv, schema 1.2) on their own series: ``value_obs`` the data,
    ``value_pred`` the drive's value there (the model's input, not a prediction; the role is ``prescribed``).

    The series replaces the TF's own simulated state of that layer, which drives nothing. A series with no state of
    its own in the model (the sites of a TF driven by ``phospho``) is left out, so ``state_index`` keeps the model's
    states only, and is named in a warning ``input_without_state``.
    """
    path = _first(run, "model_inputs.csv", "tables/model_inputs.csv")
    if path is None:
        return traj
    inputs = pd.read_csv(path)
    inputs = inputs[inputs["type"].isin(list(LAYERS))]
    if inputs.empty:
        return traj
    layer = inputs["type"].map(LAYERS)
    psite = [(_nullable_str(p) if lay == "phospho" else None) for p, lay in zip(inputs["psite"], layer)]
    states = [_state(lay, str(p), s_) for lay, p, s_ in zip(layer, inputs["protein"], psite)]
    have = set(traj["state"])
    keep = [st in have for st in states]
    lost = sorted({st for st, k in zip(states, keep) if not k})
    if lost:
        out.warnings.append({"code": "input_without_state", "message": f"{len(lost)} input series of data-driven "
                             f"TFs have no state in the model and are not in trajectories: {', '.join(lost[:10])} "
                             "(provenance/model_inputs.csv has them)"})
    rows = pd.DataFrame({
        "workflow": WORKFLOW, "scenario": "fit", "sample_id": "best", "layer": layer.to_numpy(),
        "protein": inputs["protein"].astype(str).to_numpy(), "psite": psite, "state": states,
        "time": inputs["time"].astype(float).to_numpy(), "value_obs": inputs["fc_obs"].astype(float).to_numpy(),
        "value_pred": inputs["fc_input"].astype(float).to_numpy(),
        # a multi-condition run's inputs are per condition (KNOWN_ISSUES V58): the column model_inputs.csv carries
        "condition": (inputs["condition"].astype(str).to_numpy() if "condition" in inputs.columns else None)})[keep]
    if rows.empty:
        return traj
    replaced = traj["state"].isin(set(rows["state"]))
    return pd.concat([traj[~replaced], rows], ignore_index=True).sort_values(
        ["layer", "protein", "psite", "time"], na_position="first", kind="stable").reset_index(drop=True)


def _conditions(df: pd.DataFrame) -> list:
    """The experimental condition of each row (schema 1.2): the run file's ``condition`` column, or null for a run
    without a conditions table (one implicit condition)."""
    if "condition" not in df.columns:
        return [None] * len(df)
    return [None if pd.isna(c) else str(c) for c in df["condition"]]


def _trajectories(run: Path, out: BuiltTables, version: str = BUNDLE_SCHEMA):
    """Build ``trajectories`` and ``state_index`` from model_trajectories.csv; unknown layer types are left out.

    Schema 1.4: a row with a ``state_pattern`` (a State series, fitted against the forms of its pattern) has the
    state ``<protein>_<psite>|<pattern>`` and its own ``state_index`` row."""
    df = _read_csv(run / "model_trajectories.csv")
    if df is None:
        df = _read_csv(run / "tables" / "model_trajectories.csv")
    if df is None:
        raise BundleError(f"{run}: model_trajectories.csv not found (not a finished network-model run?)")
    unknown = sorted(set(df["type"]) - set(LAYERS))
    if unknown:
        out.warnings.append({"code": "unknown_layer", "message": f"trajectory rows of type {unknown} were left out"})
        df = df[df["type"].isin(list(LAYERS))]
    layer = df["type"].map(LAYERS)
    psite = [(_nullable_str(p) if lay == "phospho" else None) for p, lay in zip(df["psite"], layer)]
    pattern = [(q if lay == "phospho" else None) for q, lay in zip(_state_patterns(df), layer)]
    traj = pd.DataFrame({
        "workflow": WORKFLOW, "scenario": "fit", "sample_id": "best", "layer": layer.to_numpy(),
        "protein": df["protein"].astype(str).to_numpy(), "psite": psite,
        "state": [_state(lay, p, s, q) for lay, p, s, q in zip(layer, df["protein"].astype(str), psite, pattern)],
        "time": df["time"].astype(float).to_numpy(),
        "value_obs": df["fc_obs"].astype(float).to_numpy(), "value_pred": df["fc_pred"].astype(float).to_numpy()})
    if version != BUNDLE_SCHEMA:  # schema 1.4: the State series' patterns (null: the site marginal)
        traj.insert(traj.columns.get_loc("state") + 1, "state_pattern", pattern)
    traj["condition"] = _conditions(df)
    traj = _with_inputs(run, traj, out)
    traj["role"] = _roles(traj, _prescribed(run))
    out.tables["trajectories"] = traj
    keep = ["state", "layer", "protein", "psite", *(["state_pattern"] if "state_pattern" in traj.columns else [])]
    order = traj.drop_duplicates("state")[keep].reset_index(drop=True)
    order.insert(0, "index", np.arange(len(order), dtype=np.int64))
    out.tables["state_index"] = order
    return traj


def _trajectories_dense(run: Path, out: BuiltTables, version: str = BUNDLE_SCHEMA):
    """Build ``trajectories_dense`` (schema 1.2) from model_trajectories_dense.csv, when the run wrote one."""
    df = _first(run, "model_trajectories_dense.csv", "tables/model_trajectories_dense.csv")
    if df is None:
        out.missing.append({"artifact": "trajectories_dense", "workflow": WORKFLOW,
                            "reason": "the run did not ask for it (config key dense_trajectory_points = 0)"})
        return
    df = pd.read_csv(df)
    df = df[df["type"].isin(list(LAYERS))]
    layer = df["type"].map(LAYERS)
    psite = [(_nullable_str(p) if lay == "phospho" else None) for p, lay in zip(df["psite"], layer)]
    pattern = [(q if lay == "phospho" else None) for q, lay in zip(_state_patterns(df), layer)]
    dense = pd.DataFrame({
        "workflow": WORKFLOW, "scenario": "fit", "sample_id": "best", "layer": layer.to_numpy(),
        "protein": df["protein"].astype(str).to_numpy(), "psite": psite,
        "state": [_state(lay, p, s, q) for lay, p, s, q in zip(layer, df["protein"].astype(str), psite, pattern)],
        "time": df["time"].astype(float).to_numpy(), "value_pred": df["fc_pred"].astype(float).to_numpy()})
    if version != BUNDLE_SCHEMA:
        dense.insert(dense.columns.get_loc("state") + 1, "state_pattern", pattern)
    dense["condition"] = _conditions(df)
    dense["role"] = _roles(dense, _prescribed(run))
    traj = out.tables.get("trajectories")
    inputs = _first(run, "model_inputs.csv", "tables/model_inputs.csv")
    if inputs is not None and traj is not None:
        # a series a data-driven TF reads: its simulated own state drives nothing; the input is in trajectories
        replaced = set(traj.loc[traj["role"] == "prescribed", "state"])
        dense = dense[~dense["state"].isin(replaced)].reset_index(drop=True)
    if traj is not None:  # the dense table has no observations: a state unobserved there is unobserved here
        gone = {(st, c) for st, c, r in zip(traj["state"], traj["condition"], traj["role"]) if r == "unobserved"}
        dense["role"] = ["unobserved" if r == "observed" and (st, c) in gone else r
                         for st, c, r in zip(dense["state"], dense["condition"], dense["role"])]
    out.tables["trajectories_dense"] = dense


#: the shipped form sets' ids (schema 1.4: their bundles list the table forms in missing)
SHIPPED_FORMS = "the shipped form sets (P_, X_, M_ species): their ids name their forms"
_FORM_COLUMNS = ("protein", "form", "code", "position", "name", "site", "ptm", "state", "digit")


def _forms_from_sbml(xml: Path) -> pd.DataFrame:
    """The forms table from the SBML species of a generated model (a run written before ``forms.tsv``): each form's
    modified sites as its name lists them (``K_4:me1 K_9:me2``); a site's PTM type and digit are not in the SBML
    (null), and its unmodified sites are not listed."""
    import xml.etree.ElementTree as ET

    rows = []
    seen: dict = {}
    for el in ET.parse(xml).getroot().iter():
        if el.tag.rsplit("}", 1)[-1] != "species":
            continue
        sid_ = el.get("id") or ""
        if not sid_.startswith("F_"):
            continue
        gene, code = sid_[2:].rsplit("_", 1)
        name = el.get("name") or "unmodified"
        pos = seen[gene] = seen.get(gene, -1) + 1
        base = {"protein": gene, "form": sid_, "code": int(code), "position": pos, "name": name}
        terms = [t.split(":", 1) for t in name.split() if ":" in t]
        rows += [{**base, "site": site, "ptm": None, "state": state, "digit": None} for site, state in terms] or \
            [{**base, "site": None, "ptm": None, "state": None, "digit": None}]
    return pd.DataFrame(rows, columns=list(_FORM_COLUMNS))


def _forms(run: Path, out: BuiltTables) -> None:
    """Build ``forms`` (schema 1.4) for a model with generated forms: ``forms.tsv`` next to its model.xml (written
    with the model, exchange.sbml ``form_rows``), else the SBML species' names (warning ``forms_from_sbml``). A
    model of a shipped form set lists the table in missing."""
    if not has_generated_forms(run):
        out.missing.append({"artifact": "forms", "workflow": WORKFLOW, "reason": SHIPPED_FORMS})
        return
    xml = _model_xml(run)
    tsv = xml.parent / FORMS_FILE
    if tsv.is_file():
        df = pd.read_csv(tsv, sep="\t", dtype={"protein": str, "form": str, "name": str, "site": str, "ptm": str,
                                               "state": str})
        for c in ("site", "ptm", "state"):
            df[c] = [_nullable_str(v) for v in df[c]]
    else:
        df = _forms_from_sbml(xml)
        out.warnings.append({"code": "forms_from_sbml", "message": f"{xml.name} has no {FORMS_FILE} beside it; the "
                             "table forms lists each form's modified sites from the SBML species names only"})
    df.insert(0, "workflow", WORKFLOW)
    out.tables["forms"] = df[["workflow", *_FORM_COLUMNS]].reset_index(drop=True)


def _entities_of_run(run: Path):
    """name -> {protein, psite, kinase}: from the run's own parameter table (``model_spec/parameter_table.tsv``, which
    knows a mechanism file's own groups) when it has one, else ``split_parameter_name`` (the shipped table; v0.7.0
    runs have no parameter table)."""
    tsv = Path(run) / "model_spec" / "parameter_table.tsv"
    if not tsv.is_file():
        return split_parameter_name
    t = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    known = {r["parameter"]: {k: (r[k] or None) for k in ("protein", "psite", "kinase")} for r in t.to_dict("records")}

    def split(name):
        return dict(known[name]) if name in known else split_parameter_name(name)

    return split


def _parameters(run: Path, out: BuiltTables):
    """Build ``parameters`` (best fit from parameter_status.csv, plus multistart rows); returns names and groups."""
    st = _first(run, "parameter_status.csv", "tables/parameter_status.csv")
    if st is None:
        raise BundleError(f"{run}: parameter_status.csv not found")
    ps = pd.read_csv(st)
    split = _entities_of_run(run)
    rows = []
    for r in ps.itertuples(index=False):
        parts = split(r.parameter)
        rows.append({"workflow": WORKFLOW, "scenario": "fit", "sample_id": "best", "name": str(r.parameter),
                     "group": _nullable_str(getattr(r, "group", None)), "label": None, **parts,
                     "value": float(r.value), "lower": getattr(r, "lower", np.nan),
                     "upper": getattr(r, "upper", np.nan), "unit": None,
                     "identifiability_label": _nullable_str(getattr(r, "label", None)),
                     "status": _nullable_str(getattr(r, "status", None)),
                     "value_data_only": getattr(r, "value_data_only", np.nan),
                     "profile_lower": getattr(r, "profile_lower", np.nan),
                     "profile_upper": getattr(r, "profile_upper", np.nan)})
    best_names = [r["name"] for r in rows]
    ms = _first(run, "optimization/multistart_parameters.csv")
    if ms is not None:
        wide = pd.read_csv(ms)
        groups = {r["name"]: r["group"] for r in rows}
        for r in wide.to_dict("records"):
            for name in best_names:
                if name in r and pd.notna(r[name]):
                    rows.append({"workflow": WORKFLOW, "scenario": "multistart",
                                 "sample_id": f"start{int(r['start_id'])}", "name": name, "group": groups.get(name),
                                 "label": None, **split(name), "value": float(r[name]),
                                 "lower": np.nan, "upper": np.nan, "unit": None})
    out.tables["parameters"] = pd.DataFrame(rows)
    return best_names, {r["name"]: r["group"] for r in rows if r["sample_id"] == "best"}


def _metrics(run: Path, traj: pd.DataFrame, out: BuiltTables):
    """Build ``metrics``: RMSE, MAE and n_obs overall, per layer and per protein, plus objective, Fréchet and profile
    reference values when the run has them."""
    rows = []
    ok = traj.dropna(subset=["value_obs", "value_pred"])
    if "role" in ok.columns:  # rows the user prescribes are model inputs, not observations (schema 1.2)
        ok = ok[ok["role"] != "prescribed"]
    # pooled over the conditions (condition null), and per condition when the run has several (schema 1.2)
    named = ok["condition"].notna() if "condition" in ok.columns else pd.Series(False, index=ok.index)
    scopes = [(None, ok)] + ([(c, g) for c, g in ok[named].groupby("condition")] if named.any() else [])
    groups = []
    for cond, part in scopes:
        groups += [((cond, None, None), part)] + [((cond, lay, None), g) for lay, g in part.groupby("layer")] + \
            [((cond, lay, p), g) for (lay, p), g in part.groupby(["layer", "protein"])]
    for (cond, layer, protein), g in groups:
        r = g["value_pred"] - g["value_obs"]
        for metric, value in (("rmse", float(np.sqrt(np.mean(r ** 2)))), ("mae", float(np.mean(np.abs(r)))),
                              ("n_obs", float(len(g)))):
            rows.append({"workflow": WORKFLOW, "scenario": "fit", "condition": cond, "layer": layer,
                         "protein": protein,
                         "metric": metric, "value": value})
    so = _first(run, "scalar_objective.csv", "tables/scalar_objective.csv")
    if so is not None:
        rows.append({"workflow": WORKFLOW, "scenario": "fit", "layer": None, "protein": None,
                     "metric": "objective", "value": float(pd.read_csv(so)["scalar_objective"].iloc[0])})
    sel = _first(run, "optimization/frechet_selection.csv")
    if sel is not None:
        f = pd.read_csv(sel)
        f = f[f["selected"].astype(str).str.lower().eq("true")]
        if len(f):
            for layer, col in ((None, "frechet_total"), ("protein", "frechet_protein"), ("rna", "frechet_rna"),
                               ("phospho", "frechet_phospho")):
                if col in f:
                    rows.append({"workflow": WORKFLOW, "scenario": "fit", "layer": layer, "protein": None,
                                 "metric": "frechet_distance", "value": float(f[col].iloc[0])})
    ref = run / "profiles" / "profile_reference.json"
    if ref.is_file():
        r = json.loads(ref.read_text(encoding="utf-8"))
        for metric, key in (("data_objective_at_fit", "f_at_theta_hat"), ("data_only_optimum", "f_ref"),
                            ("profile_threshold", "threshold")):
            v = r.get(key)
            rows.append({"workflow": WORKFLOW, "scenario": "fit", "layer": None, "protein": None, "metric": metric,
                         "value": float(v) if v is not None else None})
    metrics = pd.DataFrame(rows)
    # the run-level metrics (objective, Fréchet, profile reference) belong to no single condition: null
    metrics["condition"] = [c if isinstance(c, str) else None for c in metrics.get("condition", [None] * len(metrics))]
    out.tables["metrics"] = metrics


def _multistart(run: Path, out: BuiltTables):
    """Build ``multistart`` from optimization/multistart_summary.csv, or record it as missing."""
    p = _first(run, "optimization/multistart_summary.csv")
    if p is None:
        out.missing.append({"artifact": "multistart", "reason": "the run has no optimization/multistart_summary.csv",
                            "workflow": WORKFLOW})
        return
    s = pd.read_csv(p)
    sel = s["selected_best"].astype(str).str.lower().eq("true") if "selected_best" in s else False
    df = pd.DataFrame({"workflow": WORKFLOW, "start": s["start_id"].astype(np.int64),
                       "objective": pd.to_numeric(s["final_objective"], errors="coerce"),
                       "converged": s["convergence_status"].astype(str).eq("converged"), "selected": sel})
    for extra in ("convergence_status", "accepted", "kkt_residual", "kkt_passed", "runtime_seconds"):
        if extra in s:
            df[extra] = s[extra]
    out.tables["multistart"] = df


def _profiles(run: Path, out: BuiltTables):
    """Build ``profile_likelihood`` (objective minus f_ref; NaN for unusable points), or record it as missing."""
    summary = _first(run, "profiles/profile_likelihood_summary.csv")
    ref = run / "profiles" / "profile_reference.json"
    if summary is None or not ref.is_file():
        out.missing.append({"artifact": "profile_likelihood", "reason": "no profile likelihoods in this run",
                            "workflow": WORKFLOW})
        return
    r = json.loads(ref.read_text(encoding="utf-8"))
    f_ref = r.get("f_ref")
    from phoskintime.networkmodel.fit.noise import is_likelihood

    statistic = ("delta_neg_log_likelihood" if is_likelihood(r.get("observation_model"))
                 else "delta_data_objective")
    s = pd.read_csv(summary)
    usable = s["convergence_status"].astype(str).isin(["converged", "near_converged"])
    delta = pd.to_numeric(s["objective_value"], errors="coerce") - (f_ref if f_ref is not None else np.nan)
    out.tables["profile_likelihood"] = pd.DataFrame({
        "workflow": WORKFLOW, "name": s["parameter_name"].astype(str),
        "grid_value": pd.to_numeric(s["grid_value_physical"], errors="coerce"),
        "delta": delta.where(usable), "space": "physical", "statistic": statistic,
        "side": s.get("side"), "convergence_status": s["convergence_status"].astype(str),
        "threshold": float(r["threshold"]) if r.get("threshold") is not None else np.nan})
    out.tables["profile_likelihood"] = out.tables["profile_likelihood"].dropna(subset=["grid_value"])


#: a run over several conditions writes its per-condition outputs here (networkmodel.run.conditions_run.FOLDER)
CONDITIONS_FOLDER = "conditions"


def _per_condition(run: Path, rel: str) -> str | None:
    """The reason a table without a ``condition`` column is missing from a multi-condition run's bundle (the run
    writes it per condition, ``conditions/<id>/<rel>``), or None for any other run."""
    folder = Path(run) / CONDITIONS_FOLDER
    if not folder.is_dir() or not any((d / rel).is_file() for d in folder.iterdir() if d.is_dir()):
        return None
    return (f"the run has several experimental conditions and writes it per condition ({CONDITIONS_FOLDER}/<id>/"
            f"{rel}); this table has no condition column")


def _by_condition(run: Path, rel: str, version: str) -> list:
    """Schema 1.5: ``[(condition id, path)]`` of a multi-condition run's per-condition files ``conditions/<id>/<rel>``
    (the conditions without one left out); empty for an earlier schema or any other run."""
    if version not in (CONDITIONS_SCHEMA, PER_LAYER_SCHEMA, DESCRIBED_FIELDS_SCHEMA):
        return []
    return [(c, folder / rel) for c, folder in condition_folders(run).items() if (folder / rel).is_file()]


def _kinase_activity_rows(path: Path, condition) -> pd.DataFrame:
    wide = pd.read_csv(path)
    long = wide.melt(id_vars="time", var_name="kinase", value_name="value")
    rows = {"workflow": WORKFLOW, "kinase": long["kinase"].astype(str)}
    if condition is not None:  # schema 1.5
        rows["condition"] = str(condition)
    return pd.DataFrame({**rows, "time": long["time"].astype(float), "value": long["value"].astype(float),
                         "representation": "rhs_pchip"})


def _kinase_activity(run: Path, out: BuiltTables, version: str = BUNDLE_SCHEMA):
    """Build ``kinase_activity`` (long form) from diagnostics/dense_kinase_drive.csv, or record it as missing.

    Schema 1.5 (a run over several conditions): from each condition's ``conditions/<id>/diagnostics/
    dense_kinase_drive.csv``, each row with its ``condition``."""
    rel = "diagnostics/dense_kinase_drive.csv"
    per = _by_condition(run, rel, version)
    if per:
        out.tables["kinase_activity"] = pd.concat([_kinase_activity_rows(p, c) for c, p in per], ignore_index=True)
        return
    p = _first(run, "diagnostics/dense_kinase_drive.csv")
    if p is None:
        out.missing.append({"artifact": "kinase_activity",
                            "reason": _per_condition(run, "diagnostics/dense_kinase_drive.csv")
                            or "the run has no diagnostics/dense_kinase_drive.csv", "workflow": WORKFLOW})
        return
    wide = pd.read_csv(p)
    long = wide.melt(id_vars="time", var_name="kinase", value_name="value")
    out.tables["kinase_activity"] = pd.DataFrame({
        "workflow": WORKFLOW, "kinase": long["kinase"].astype(str), "time": long["time"].astype(float),
        "value": long["value"].astype(float), "representation": "rhs_pchip"})


def _matrices(run: Path, out: BuiltTables):
    """Build the dense kinase-site and TF-target weight matrices (absent edges 0) and their labels, or skip them."""
    for name, fname, row, col in (("matrix_W_site_kinase", "network_W_global.csv", "Site", "Kinase"),
                                  ("matrix_tf_target_tf", "network_tf_mat.csv", "Target", "Source_TF")):
        p = _first(run, fname, f"tables/{fname}")
        if p is None:
            out.skipped.append({"artifact": name, "reason": f"the run has no {fname}", "workflow": WORKFLOW})
            continue
        e = pd.read_csv(p)
        rows, cols = sorted(e[row].astype(str).unique()), sorted(e[col].astype(str).unique())
        m = np.zeros((len(rows), len(cols)), dtype=np.float64)  # an absent edge has weight 0 in the model
        ri, ci = {r: i for i, r in enumerate(rows)}, {c: i for i, c in enumerate(cols)}
        for a, b, w in zip(e[row].astype(str), e[col].astype(str), e["Weight"].astype(float)):
            m[ri[a], ci[b]] = w
        out.arrays[name] = (m, ["row", "col"], None)
        out.matrix_labels += [{"matrix": name, "axis": 0, "position": i, "label": r} for i, r in enumerate(rows)]
        out.matrix_labels += [{"matrix": name, "axis": 1, "position": i, "label": c} for i, c in enumerate(cols)]


def _posterior(run: Path, best_names: list, out: BuiltTables):
    """Build the ``posterior_draws`` array (chain, draw, parameter; NaN for fixed parameters), or record why not."""
    p = _first(run, "posterior/posterior_samples.csv")
    if p is None:
        out.missing.append({"artifact": "posterior_draws", "reason": "no posterior sampling in this run "
                            "([networkmodel.posterior] method none)", "workflow": WORKFLOW})
        return
    s = pd.read_csv(p)
    if "chain" not in s:
        out.skipped.append({"artifact": "posterior_draws", "reason": "posterior_samples.csv has no chain column "
                            "(legacy layout)", "workflow": WORKFLOW})
        return
    chains = sorted(s["chain"].unique())
    n_draw = int(s.groupby("chain").size().min())
    arr = np.full((len(chains), n_draw, len(best_names)), np.nan)
    sampled = [n for n in best_names if n in s]
    for ci, c in enumerate(chains):
        g = s[s["chain"] == c].head(n_draw)
        for pi, n in enumerate(best_names):
            if n in g:
                arr[ci, :, pi] = g[n].to_numpy(dtype=float)
    if len(sampled) < len(best_names):
        out.warnings.append({"code": "posterior_fixed_parameters",
                             "message": f"{len(best_names) - len(sampled)} parameters were not sampled (fixed); "
                                        "their posterior_draws entries are NaN"})
    out.arrays["posterior_draws"] = (arr, ["chain", "draw", "parameter"], None)


def _run_meta(run: Path) -> dict:
    """The run's metadata.json ({} without one)."""
    path = Path(run) / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _sensitivity(run: Path, metadata: dict, out: BuiltTables):
    p = _first(run, "sensitivity_indices.csv", "sensitivity/sensitivity_indices.csv")
    if p is None:
        out.missing.append({"artifact": "sensitivity", "reason": _per_condition(run, "sensitivity_indices.csv")
                            or "the sensitivity analysis was not run for this run (sensitivity = true / "
                               "--sensitivity)", "workflow": WORKFLOW})
        return
    s = pd.read_csv(p)
    metric = ((metadata.get("effective_settings") or {}).get("sensitivity_metric")) or "total_signal"
    out.tables["sensitivity"] = pd.DataFrame({
        "workflow": WORKFLOW, "protein": None, "output": str(metric), "parameter": s["Parameter"].astype(str),
        "mu": pd.to_numeric(s.get("mu"), errors="coerce") if "mu" in s else np.nan,
        "mu_star": pd.to_numeric(s["mu_star"], errors="coerce"), "sigma": pd.to_numeric(s["sigma"], errors="coerce"),
        "mu_star_conf": pd.to_numeric(s.get("mu_star_conf"), errors="coerce") if "mu_star_conf" in s else np.nan})


#: steady_state_protein_summary.csv column -> state name in the steady_state table
STEADY_STATES = {"R_ss": "R", "P_unphos_ss": "P_unphos", "P_phos_ss": "P_phos", "P_total_ss": "P_total"}


def _parameter_provenance(run: Path, out: BuiltTables):
    """Build ``parameter_provenance`` (schema 1.3, owner decision Q7) from the run's parameter_provenance.csv."""
    p = _first(run, "parameter_provenance.csv", "tables/parameter_provenance.csv")
    if p is None:
        out.missing.append({"artifact": "parameter_provenance", "workflow": WORKFLOW,
                            "reason": "the run has no per-parameter provenance record (written since PhosKinTime "
                                      "0.7.2)"})
        return
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    if "parameter" not in df or "provenance" not in df:
        raise BundleError(f"{p}: needs the columns parameter and provenance")
    cols = [c["name"] for c in load_contract()["tables"]["parameter_provenance"]["columns"] if c["name"] != "workflow"]
    tab = pd.DataFrame({"workflow": [WORKFLOW] * len(df)})
    for c in cols:
        vals = [(v if v != "" else None) for v in df[c]] if c in df else [None] * len(df)
        tab[c] = pd.array([None if v is None else int(float(v)) for v in vals], dtype="Int64") \
            if c in ("seed", "draw_index") else vals
    out.tables["parameter_provenance"] = tab


def _steady_state_rows(path: Path, condition) -> list | None:
    """The ``steady_state`` rows of one steady-state summary (None: the summary has no time column)."""
    s = pd.read_csv(path)
    if "time" not in s:
        return None
    own = {} if condition is None else {"condition": str(condition)}  # schema 1.5
    return [{"workflow": WORKFLOW, "protein": str(r["protein"]), **own, "state": state, "time": float(r["time"]),
             "value": float(r[col]) if pd.notna(r[col]) else None, "dydt_abs": None}
            for _, r in s.iterrows() for col, state in STEADY_STATES.items() if col in s]


def _steady_state(run: Path, out: BuiltTables, version: str = BUNDLE_SCHEMA):
    """Build ``steady_state`` from steady_state_summary/steady_state_protein_summary.csv, or record it as missing.

    Schema 1.5 (a run over several conditions): from each condition's own summary, each row with its
    ``condition``."""
    per = _by_condition(run, "steady_state_summary/steady_state_protein_summary.csv", version)
    if per:
        rows = [_steady_state_rows(p, c) for c, p in per]
        if all(r is not None for r in rows):
            out.tables["steady_state"] = pd.DataFrame([r for part in rows for r in part])
            return
    p = _first(run, "steady_state_summary/steady_state_protein_summary.csv")
    if p is None:
        out.missing.append({"artifact": "steady_state",
                            "reason": _per_condition(run, "steady_state_summary/steady_state_protein_summary.csv")
                            or "the run has no steady-state summary", "workflow": WORKFLOW})
        return
    s = pd.read_csv(p)
    if "time" not in s:
        out.missing.append({"artifact": "steady_state", "reason": "the run's steady-state summary has no time column "
                            "(written by PhosKinTime v0.7.0 or later)", "workflow": WORKFLOW})
        return
    rows = [{"workflow": WORKFLOW, "protein": str(r["protein"]), "state": state, "time": float(r["time"]),
             "value": float(r[col]) if pd.notna(r[col]) else None, "dydt_abs": None}
            for _, r in s.iterrows() for col, state in STEADY_STATES.items() if col in s]
    out.tables["steady_state"] = pd.DataFrame(rows)


def _fitted(run: Path) -> bool:
    """False for the folder of a model without data (metadata.json ``fitted: false``, schema 1.3)."""
    try:
        return json.loads((run / "metadata.json").read_text(encoding="utf-8")).get("fitted", True) is not False
    except (OSError, ValueError):
        return True


def build_tables(run_dir, version: str | None = None) -> BuiltTables:
    """Derive the contract's tables and arrays from a finished network-model run folder (read only).

    The tables are those of bundle schema ``version`` (default ``schema_for(run_dir)``: 1.5 for a run over several
    experimental conditions, 1.4 for a model with generated forms or State series, else 1.3).

    The folder of a model without data (``phoskintime build``, metadata ``fitted: false``) gives its predictions as
    scenario ``prediction``, sample ``given``, with no observed values; the fit's tables are listed in ``missing``.

    Args:
        run_dir (str | Path): The run's output folder.

    Returns:
        BuiltTables: tables (DataFrames), arrays, matrix labels, missing/skipped entries and warnings.
    """
    run = Path(run_dir)
    out = BuiltTables()
    version = schema_for(run) if version is None else version
    fitted = _fitted(run)
    traj = _trajectories(run, out, version)
    _trajectories_dense(run, out, version)
    if version != BUNDLE_SCHEMA:
        _forms(run, out)
    best_names, _ = _parameters(run, out)
    if fitted:
        _metrics(run, traj, out)
    _multistart(run, out)
    _profiles(run, out)
    _kinase_activity(run, out, version)
    _matrices(run, out)
    _posterior(run, best_names, out)
    meta_path = run / "metadata.json"
    _sensitivity(run, json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}, out)
    _steady_state(run, out, version)
    _parameter_provenance(run, out)
    if out.matrix_labels:
        out.tables["matrix_labels"] = pd.DataFrame(out.matrix_labels)
    if not fitted:  # schema 1.3: predictions of given values; the fit's tables need data
        for name in ("trajectories", "parameters"):
            t = out.tables[name]
            t.loc[t["scenario"] == "fit", "sample_id"] = UNFITTED_SAMPLE
            t.loc[t["scenario"] == "fit", "scenario"] = UNFITTED_SCENARIO
        fit_tables = ("metrics", "multistart", "profile_likelihood", "convergence", "pareto", "sensitivity")
        out.missing = [m for m in out.missing if m["artifact"] not in fit_tables]
        out.missing += [{"artifact": name, "reason": NEEDS_DATA, "workflow": WORKFLOW} for name in fit_tables]
    reasons = {
        "embeddings": "the network model has no embeddings (PCA/t-SNE were protwise outputs, removed in v0.7.0)",
        "convergence": "the network model records no per-iteration objective history",
        "pareto": "the fit keeps one vector with one scalar objective (scalar_objective.csv); there is no front",
        "knockouts": EXPERIMENTS, "perturbations": EXPERIMENTS, "parameter_profiles": NOT_PRODUCED,
        "perturbation_samples": EXPERIMENTS,
        "matrix_labels": "the run has no network matrices",
    }
    if version in (PER_LAYER_SCHEMA, DESCRIBED_FIELDS_SCHEMA):  # 1.5's nullable condition column; null for a run with
        # one implicit condition
        for name in ("kinase_activity", "steady_state"):
            tab = out.tables.get(name)
            if tab is not None and "condition" not in tab.columns:
                tab.insert(2, "condition", pd.Series([None] * len(tab), index=tab.index, dtype=object))
    for name in load_contract(version)["tables"]:
        if name not in out.tables and not any(m["artifact"] == name for m in out.missing + out.skipped):
            out.missing.append({"artifact": name, "reason": reasons.get(name, NOT_PRODUCED), "workflow": WORKFLOW})
    return out


# ------------------------------------------------------------------------------------------ typing

_ARROW = None


def _pa():
    global _ARROW
    if _ARROW is None:
        import pyarrow as pa
        _ARROW = pa
    return _ARROW


def _arrow_type(dtype: str):
    pa = _pa()
    return {"string": pa.string(), "int64": pa.int64(), "int32": pa.int32(), "float64": pa.float64(),
            "float32": pa.float32(), "bool": pa.bool_()}[dtype]


def _extra_dtype(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int64"
    if pd.api.types.is_numeric_dtype(series):
        return "float64"
    return "string"


def _column_values(series: pd.Series, dtype: str) -> list:
    if dtype == "string":
        return [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in series]
    if dtype == "bool":
        return [None if v is None or (isinstance(v, float) and np.isnan(v)) else
                (str(v).lower() == "true" if isinstance(v, str) else bool(v)) for v in series]
    if dtype in ("int64", "int32"):
        return [None if pd.isna(v) else int(v) for v in series]
    return [None if v is None or pd.isna(v) else float(v) for v in series]


def typed_table(df: pd.DataFrame, spec: dict, units: dict | None = None):
    """A pyarrow Table with the contract's dtypes and nullability (extra columns typed as string/int64/float64/bool).

    Contract columns come first, in contract order, followed by the extra columns of ``df``.

    Args:
        df (pd.DataFrame): Table to convert.
        spec (dict): Contract table spec (``columns`` with ``name``, ``dtype``, ``nullable``, ``unit``; optional
            ``name`` for messages).
        units (dict | None): Column units overriding the contract's (a unit ``"from manifest"`` is written as None).

    Raises:
        BundleError: If a contract column is not in ``df`` or a non-nullable column has missing values.

    Returns:
        (pyarrow.Table, list[dict]): the table and its manifest column entries.
    """
    pa = _pa()
    cols, arrays, fields = [], [], []
    known = {c["name"]: c for c in spec["columns"]}
    for c in spec["columns"]:
        if c["name"] not in df:
            raise BundleError(f"table {spec.get('name', '?')}: column {c['name']} not built")
    for name in list(known) + [c for c in df.columns if c not in known]:
        c = known.get(name) or {"name": name, "dtype": _extra_dtype(df[name]), "nullable": True, "unit": None}
        values = _column_values(df[name], c["dtype"])
        if not c.get("nullable", False) and any(v is None for v in values):
            raise BundleError(f"column {name} has missing values but the contract says it is not nullable")
        arrays.append(pa.array(values, type=_arrow_type(c["dtype"])))
        fields.append(pa.field(name, _arrow_type(c["dtype"]), nullable=c.get("nullable", False)))
        unit = (units or {}).get(name, c.get("unit"))
        cols.append({"name": name, "dtype": c["dtype"], "unit": None if unit == "from manifest" else unit,
                     "nullable": c.get("nullable", False)})
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields)), cols


def _parquet_bytes(table) -> bytes:
    import pyarrow.parquet as pq
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr, dtype="<f8"), allow_pickle=False)
    return buf.getvalue()


# ------------------------------------------------------------------------------------- known issues

def known_issues(root: Path) -> tuple[list, dict | None]:
    """Open entries of KNOWN_ISSUES.md (State column starting with "Open") and the file's provenance.

    Table rows with at least six cells whose first cell is an issue id (e.g. ``N31``) are read; the last cell is the
    state, the fifth the description.

    Args:
        root (Path): Folder holding KNOWN_ISSUES.md.

    Returns:
        tuple[list, dict | None]: The open entries (``id``, ``severity``, ``status``, ``title``, ``text``) and the
        file's path, git commit and sha256; ``([], None)`` if the file is missing.
    """
    path = root / "KNOWN_ISSUES.md"
    if not path.is_file():
        return [], None
    text = path.read_text(encoding="utf-8")
    items = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or not re.match(r"^[A-Z]+[0-9]+[a-z]?$", cells[0]):
            continue
        state = cells[-1]
        if not state.lower().startswith("open"):
            continue
        desc = re.sub(r"\*\*|`", "", cells[4])
        items.append({"id": cells[0], "severity": cells[1], "status": state.split(".")[0][:200],
                      "title": desc.split(". ")[0][:160], "text": desc[:2000]})
    from phoskintime.common.results import git_commit
    commit = git_commit()  # None outside a git checkout (a source export): the key is left out, not written as null
    return items, {"path": "KNOWN_ISSUES.md", **({"commit": commit} if commit else {}),
                   "sha256": _sha256(text.encode("utf-8"))}


# ------------------------------------------------------------------------------------------- writer

def _layers(metadata: dict) -> list:
    es = metadata.get("effective_settings", {}) or {}
    base = es.get("baseline_times") or {}
    method = ((es.get("options") or {}).get("observable_reference")) or "baseline_time"
    layers = []
    for lid in ("rna", "protein", "phospho"):
        entry = {"id": lid, "label": LAYER_LABELS[lid], "unit": "fold change"}
        if lid in base and base[lid] is not None:
            entry["fold_change_baseline"] = {"time": float(base[lid]), "method": str(method)}
        layers.append(entry)
    return layers


def _writer_version() -> str:
    from phoskintime.common.results import package_version
    v = package_version()
    if v:
        return str(v)
    root = Path(__file__).resolve().parents[2] / "__init__.py"
    m = re.search(r'__version__\s*=\s*"([^"]+)"', root.read_text(encoding="utf-8")) if root.is_file() else None
    return m.group(1) if m else "unknown"


def default_output(run_dir, zip: bool = False) -> Path:
    """``<run>/<run name>.pkt`` (``.pkt.zip`` with zip).

    Args:
        run_dir: Run folder (resolved).
        zip (bool): Return the zip file name.

    Returns:
        Path: The default bundle path inside the run folder.
    """
    run = Path(run_dir).resolve()
    return run / f"{run.name}.pkt{'.zip' if zip else ''}"


#: Provenance copies whose text may carry the run's paths; rewritten when the bundle is portable.
_TEXT_SUFFIXES = (".json", ".yaml", ".yml", ".txt", ".log", ".csv", ".xml")


def portable_roots(metadata: dict, run: Path) -> list[tuple[str, str]]:
    """The folder prefixes a portable bundle replaces, longest first: ``(absolute prefix, replacement)``.

    The project folder (the folder relative paths of the config are read from: the config's own folder, or the code
    root when the config lies inside it, as for the shipped ``configs/config.toml``) becomes relative to itself; the
    code folder becomes ``phoskintime==<version>``; the home folder becomes ``~``. A run of a study folder
    (``<run>/study/study.json``) is relative to the study folder: it is the project folder when the run lies in it
    (``results/<run>``), else it becomes ``<study>`` (P-9/P-13).

    Args:
        metadata (dict): The run's metadata.json.
        run (Path): The run folder (resolved).

    Returns:
        list[tuple[str, str]]: Replacements, applied in this order.
    """
    from phoskintime.common.results import code_provenance

    code_root = str((metadata.get("code") or {}).get("code_root") or code_provenance().get("code_root") or "")
    conf = metadata.get("resolved_config_path")
    project = Path(conf).parent if conf else run.parent
    if code_root and (project == Path(code_root) or Path(code_root) in project.parents):
        project = Path(code_root)
    version = metadata.get("package_version") or _writer_version()
    study_root = _study_folder(run)
    roots = {}
    if study_root is not None:
        if study_root == Path(run).resolve() or study_root in Path(run).resolve().parents:
            project = study_root
        else:
            roots[str(study_root)] = "<study>"
    roots.setdefault(str(project), ".")
    if code_root and code_root not in roots:
        roots[code_root] = f"phoskintime=={version}"
    home = str(Path.home())
    if home not in roots and len(home) > 1:
        roots[home] = "~"
    return sorted(roots.items(), key=lambda kv: len(kv[0]), reverse=True)


#: The edge lists of metadata.json: (path, the column of the regulator in an edge)
_EDGE_LISTS = ((("regulators", "dropped_edges"), 0), (("regulators", "kinases_without_data", "dropped_edges"), 2),
               (("regulators", "zero_weight_edges", "kinase"), 1), (("regulators", "zero_weight_edges", "tf"), 1),
               (("regulators", "negative_kinase_weights", "edges"), 1),
               (("regulators", "negative_kinase_weights", "kept_at_zero"), 1),
               (("inputs_report", "kinases_without_data", "dropped_edges"), 2),
               (("inputs_report", "kinopt_kinase_fallback", "only_kinopt"), 2),
               (("inputs_report", "kinopt_kinase_fallback", "only_phoskintime"), 2),
               (("inputs_report", "kinopt_kinase_fallback", "expected"), 2),
               (("inputs_report", "tfopt_tf_edges", "only_tfopt"), 0),
               (("inputs_report", "tfopt_tf_edges", "only_phoskintime"), 0))


def edge_counts(meta: dict) -> dict:
    """A copy of a run's metadata.json whose network is stored by reference, as the bundle holds it: each edge list
    (``_EDGE_LISTS``: the regulators record and the KinOpt/TFOpt comparisons) becomes ``{"n_edges", "regulators"}``
    (the count and the regulator ids), so the bundle carries no edge of the network (P-16; owner decision 2026-12-22:
    network by reference)."""
    import copy

    meta = copy.deepcopy(meta)
    for path, col in _EDGE_LISTS:
        holder = meta
        for key in path[:-1]:
            holder = holder.get(key) if isinstance(holder, dict) else None
        if not isinstance(holder, dict) or not isinstance(holder.get(path[-1]), list):
            continue
        edges = holder[path[-1]]
        holder[path[-1]] = {"n_edges": len(edges), "regulators": sorted({str(e[col]) for e in edges
                                                                          if isinstance(e, (list, tuple))
                                                                          and len(e) > col})}
    return meta


def edges_by_count(metadata: bytes) -> bytes:
    """``edge_counts`` of metadata.json's bytes (unchanged when they are not a JSON object)."""
    try:
        meta = json.loads(metadata)
    except ValueError:
        return metadata
    if not isinstance(meta, dict):
        return metadata
    return (json.dumps(edge_counts(meta), indent=2) + "\n").encode("utf-8")


def _study_folder(run: Path) -> Path | None:
    """The study folder a run was made from (``folder`` of ``<run>/study/study.json``), or None."""
    rec = Path(run) / "study" / "study.json"
    if not rec.is_file():
        return None
    try:
        folder = json.loads(rec.read_text(encoding="utf-8")).get("folder")
    except (OSError, ValueError):
        return None
    return Path(folder).resolve() if folder and Path(folder).is_absolute() else None


def portable_text(text: str, roots) -> str:
    """``text`` with every root replaced (``<root>/x`` -> ``x`` for the project folder ``.``, else ``<new>/x``).

    Args:
        text (str): The text of a provenance file.
        roots: `portable_roots`.

    Returns:
        str: The rewritten text.
    """
    for old, new in roots:
        if new == ".":
            text = text.replace(old + "/", "").replace(old, ".")
        else:
            text = text.replace(old, new)
    return text


def _strictness(metadata: dict) -> str:
    """The run's ``input_strictness`` option (``legacy`` for a run made before it)."""
    from phoskintime.networkmodel.run.options import from_run

    return str(from_run((metadata.get("effective_settings") or {}))["input_strictness"])


def _initial_state(es: dict) -> dict:
    """How the run set its initial state (schema 1.2): the policy and, for ``data``, the phosphorylated fraction.

    A run that did not record ``max_pho_frac`` (made before the option) used 0.3, as the registry assumes.
    """
    from phoskintime.networkmodel.run.options import from_run

    policy = str(es.get("initial_condition_policy") or "data")  # a missing key means "data" (T1.2)
    return {"policy": policy, "max_pho_frac": float(from_run(es)["max_pho_frac"])}


def _forms_field(built: BuiltTables) -> dict:
    """The manifest fields ``forms`` and ``state_patterns`` of a 1.4 bundle."""
    forms = built.tables.get("forms")
    traj = built.tables["trajectories"]
    n = 0 if "state_pattern" not in traj.columns else int(traj.loc[traj["state_pattern"].notna(), "state"].nunique())
    if forms is None:  # a shipped form set: its ids name the forms
        return {"state_patterns": n}
    return {"forms": {"sets": "generated", "count": int(forms["form"].nunique()), "id_scheme": "F_<gene>_<code>"},
            "state_patterns": n}


def metadata_warnings(metadata: dict) -> list[dict]:
    """The bundle warnings that a run's metadata.json implies: clamped start values, and the comparisons of
    KinOpt's kinase edges and TFOpt's TF edges with this run's (owner decisions 2026-12-22, issue #107).

    Args:
        metadata (dict): The run's metadata.json.

    Returns:
        list[dict]: ``{code, message}`` per warning, in a fixed order.
    """
    warnings = []
    if metadata.get("start_clamped"):  # fit.problem.build_problem (owner decision 2026-12-22)
        _c = metadata["start_clamped"]
        warnings.append({"code": "start_values_clamped", "message": (
            f"{len(_c)} start value(s) lay outside their bounds and were moved to the nearer edge (metadata.json "
            f"start_clamped), e.g. {_c[0]['parameter']} {_c[0]['old']:g} -> {_c[0]['new']:g}")})
    # tf_orphans.compare_kinopt_fallback: KinOpt's kinase edges against this run's (owner decision 2026-12-22)
    _kf = (metadata.get("inputs_report") or {}).get("kinopt_kinase_fallback") or {}
    if _kf.get("status") == "mismatch_allowed":
        warnings.append({"code": "kinase_fallback_mismatch_allowed", "message": (
            f"the KinOpt bundle fitted other kinase edges than this run (dropped only by KinOpt "
            f"{_kf.get('only_kinopt')}, only by PhosKinTime {_kf.get('only_phoskintime')}); used because "
            "allow_network_mismatch is set")})
    elif _kf.get("status") == "not_compared":
        warnings.append({"code": "kinase_fallback_not_compared", "message":
                         "the KinOpt bundle records no kinase_data; its kinase edges were not compared"})
    _tfe = (metadata.get("inputs_report") or {}).get("tfopt_tf_edges") or {}  # tf_orphans.compare_tfopt_edges (#107)
    if _tfe.get("status") == "mismatch_allowed":
        warnings.append({"code": "tf_edges_mismatch_allowed", "message": (
            f"the TFOpt bundle fitted other TF edges than this run (left out only by TFOpt {_tfe.get('only_tfopt')}, "
            f"only by PhosKinTime {_tfe.get('only_phoskintime')}); used because allow_network_mismatch is set")})
    _dds = (metadata.get("inputs_report") or {}).get("declared_drive_sites") or {}
    if _dds.get("not_fitted"):
        warnings.append({"code": "declared_drive_sites_not_fitted", "message": (
            f"{len(_dds['not_fitted'])} site(s) of kinase(s) with a declared drive were not fitted by KinOpt "
            f"({', '.join(_dds['kinases'][:10])}): their edges have no KinOpt α")})
    if _dds.get("sites"):
        warnings.append({"code": "declared_drive_sites", "message": (
            f"{len(_dds['sites'])} site(s) have a kinase with a declared drive that KinOpt did not fit "
            f"({', '.join(_dds['kinases'][:10])}): "
            + ("KinOpt's α used as they are (use_kinopt_weights_with_declared_drives = true)"
               if _dds.get("weights") == "kinopt" else "their edges take the default weight α = 1.0"))})
    if _kf.get("declared_drive"):
        warnings.append({"code": "kinase_edges_declared_drive", "message": (
            f"KinOpt dropped the kinase(s) {_kf['declared_drive'][:10]}, which the mechanism drives (declared drive; "
            "not in KinOpt): not compared")})
    if _kf.get("expected"):
        _n = _kf["expected"]["n_edges"] if isinstance(_kf["expected"], dict) else len(_kf["expected"])
        warnings.append({"code": "kinase_edges_sites_only", "message": (
            f"{_n} kinase edge(s) KinOpt fitted are dropped here: their kinase has phosphosite "
            "data only and no KinOpt site β to drive it (an expected difference)")})
    return warnings


def make_bundle(run_dir, out=None, zip: bool = False, max_input_mb: float = 50.0, *, synthetic: bool = False,
                portable: bool | None = None) -> Path:
    """Write the bundle of a finished network-model run.

    Args:
        run_dir: The run's output folder (read only).
        out: Bundle folder (``<name>.pkt``) or, with ``zip``, zip file; default `default_output`. Must not exist.
        zip (bool): Write ``<name>.pkt.zip`` (entries under ``<name>.pkt/``) instead of a folder.
        max_input_mb (float): Inputs up to this size are copied to ``provenance/inputs/``; larger ones are referenced
            by sha256 (warning ``input_not_copied``).
        synthetic (bool): Mark the bundle as built from synthetic data (warning ``synthetic``).
        portable (bool | None): Write paths portable (`portable_roots`): the provenance copies and the inputs'
            ``source_path``. ``None`` takes the run's ``portable_paths`` option (default false, paths as recorded).

    Returns:
        Path: the bundle folder or zip.

    Raises:
        BundleError: not a finished network-model run, no git commit recorded, the output exists, or
            config_resolved.yaml is missing.
    """
    from phoskintime.common.results import code_provenance

    as_zip = zip  # the keyword matches KinOpt's make_bundle; the builtin is builtins.zip below
    run = Path(run_dir).resolve()
    meta_path = run / "metadata.json"
    if not meta_path.is_file():
        raise BundleError(f"{run}: no metadata.json (not a finished network-model run)")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    code = metadata.get("code") or {}
    commit = code.get("git_commit") or metadata.get("git_commit")
    if commit and not re.fullmatch(r"[0-9a-f]{7,40}", str(commit)):
        raise BundleError(f"{run}: the run's git commit {commit!r} is not a commit hash")
    if not commit and not code.get("code_fingerprint"):
        # an installed PhosKinTime records no commit (results.git_commit) but always a fingerprint of its code
        raise BundleError(f"{run}: the run records neither a git commit nor a code fingerprint of its code; a bundle "
                          "needs one of them (producer.git_commit, producer.code_fingerprint)")
    target = Path(out).resolve() if out else default_output(run, as_zip)
    if target.exists():
        raise BundleError(f"{target} exists; remove it or choose another --out")
    name = target.name[:-4] if target.name.endswith(".zip") else target.name
    if not name.endswith(".pkt"):
        name = f"{name}.pkt"

    schema = schema_for(run)  # 1.5 several conditions; 1.4 generated forms or State series; else 1.3, unchanged
    contract = load_contract(schema)
    built = build_tables(run, schema)
    files: dict[str, tuple[bytes, dict]] = {}
    warnings = list(built.warnings)
    if synthetic:
        warnings.append({"code": "synthetic", "message": "built from a synthetic run folder (test fixture), not data"})

    if portable is None:
        portable = bool(((metadata.get("effective_settings") or {}).get("options") or {}).get("portable_paths", False))
    roots = portable_roots(metadata, run) if portable else []

    def _copy(path: Path) -> bytes:
        data = path.read_bytes()
        if roots and path.suffix in _TEXT_SUFFIXES:
            try:
                data = portable_text(data.decode("utf-8"), roots).encode("utf-8")
            except UnicodeDecodeError:
                pass
        return data

    _rec = run / "study" / "study.json"
    network_by_ref = _rec.is_file() and ((json.loads(_rec.read_text(encoding="utf-8")).get("network_record") or {})
                                         .get("storage") == "reference")
    for rel in PROVENANCE_FILES:
        p = run / rel
        if p.is_file():
            data = _copy(p)
            if rel == "metadata.json" and network_by_ref:
                data = edges_by_count(data)
            files[f"provenance/{rel}"] = (data, {"kind": "provenance"})
    # the MCMC posterior per job (phoskintime.networkmodel.uncertainty.posterior_zeus): summaries, the Laplace comparison, diagnostics and the
    # corner plots (the draws stay in the run folder; the bundle's posterior_draws are the Laplace draws)
    for p in sorted((run / "mcmc").glob("*/*")) if (run / "mcmc").is_dir() else []:
        if p.is_file() and p.name in MCMC_FILES or (p.is_file() and p.name.startswith("corner") and p.suffix == ".png"):
            files[f"provenance/mcmc/{p.parent.name}/{p.name}"] = (p.read_bytes(), {"kind": "provenance"})
    warnings.extend(metadata_warnings(edge_counts(metadata) if network_by_ref else metadata))
    # a run of a study folder (phoskintime.study): the folder as the run read it, every file with its sha256
    # (provenance/study/; study/study.json is the study's record, with the sha256 of each file of the folder)
    study_dir, study_rec, edge_sha = run / "study", None, set()
    if (study_dir / "study.json").is_file():
        study_rec = json.loads((study_dir / "study.json").read_text(encoding="utf-8"))
        # a KinOpt/TFOpt result fitted on another network (allowed) or not comparable (study.tool_network)
        from phoskintime.study.tool_network import bundle_warnings

        warnings.extend(bundle_warnings(study_rec))
        # network by reference (owner decision 2026-12-22): the engine's own copies of its edges stay out too; their
        # sha256 are in study.json (inputs_sha256), the folder copy holds network_reference.json
        by_ref = ((study_rec.get("network_record") or {}).get("storage") == "reference")
        edge_inputs = {"inputs/kinase_net.csv", "inputs/tf_net.csv", "inputs/tf_signs.csv"}
        if by_ref:
            edge_sha = {v for k, v in (study_rec.get("inputs_sha256") or {}).items() if f"inputs/{k}" in edge_inputs}
        for p in sorted(study_dir.rglob("*")):
            if p.is_file() and not (by_ref and p.relative_to(study_dir).as_posix() in edge_inputs):
                # the study's own records are portable text; the folder copy and the inputs keep their bytes (their
                # sha256 are in study.json)
                own = p.parent == study_dir
                files[f"provenance/study/{p.relative_to(study_dir).as_posix()}"] = (_copy(p) if own else p.read_bytes(),
                                                                                    {"kind": "provenance"})
    cfg = run / "config_resolved.yaml"
    if not cfg.is_file():
        raise BundleError(f"{run}: config_resolved.yaml not found")
    inputs = []
    for i, item in enumerate(metadata.get("inputs") or []):
        if not isinstance(item, dict) or not item.get("sha256"):
            continue
        src = Path(item.get("resolved_path") or item.get("path") or "")
        entry = {"name": Path(str(item.get("path") or src)).name, "sha256": item["sha256"],
                 "bytes": int(item.get("size_bytes") or 0),
                 "source_path": portable_text(str(item.get("path") or src), roots),
                 "copied": False}
        if item["sha256"] in edge_sha:
            # network by reference (CONTRACTS.md §7): the run's edge inputs are listed by sha256, never copied
            warnings.append({"code": "input_by_reference", "message": f"input {entry['name']} is the study's network, "
                             "stored by reference; referenced by sha256, not copied"})
        elif src.is_file() and src.stat().st_size <= max_input_mb * 2 ** 20:
            data = src.read_bytes()
            if _sha256(data) == item["sha256"]:
                rel = f"provenance/inputs/{i:02d}_{src.name}"
                files[rel] = (data, {"kind": "provenance"})
                entry.update(copied=True, path=rel)
            else:
                warnings.append({"code": "input_changed", "message": f"input {entry['name']} changed since the run; "
                                 "referenced by its recorded sha256, not copied"})
        else:
            warnings.append({"code": "input_not_copied", "message": f"input {entry['name']} "
                             f"{'is larger than ' + str(max_input_mb) + ' MB' if src.is_file() else 'is not found'}; "
                             "referenced by sha256"})
        inputs.append(entry)

    # schema 1.3: the model's PEtab problem (problem/petab_v1, problem/petab_v2 of the run folder)
    for version in ("v1", "v2"):
        folder = run / "problem" / f"petab_{version}"
        for p in sorted(folder.rglob("*")) if folder.is_dir() else []:
            if p.is_file():
                files[f"petab/{version}/{p.relative_to(folder).as_posix()}"] = (_copy(p), {"kind": "petab"})

    for tname, df in built.tables.items():
        spec = contract["tables"][tname]
        table, cols = typed_table(df, {**spec, "name": tname}, COLUMN_UNITS.get(tname))
        files[f"tables/{tname}.parquet"] = (_parquet_bytes(table), {"kind": "table", "table": tname,
                                                                    "rows": table.num_rows, "columns": cols})
    for aname, (arr, axes, unit) in built.arrays.items():
        files[f"arrays/{aname}.npy"] = (_npy_bytes(arr), {"kind": "array", "array": {
            "name": aname, "dtype": "float64", "shape": [int(s) for s in arr.shape], "axes": axes, "unit": unit}})

    params = built.tables["parameters"]
    best = params[params["sample_id"] == "best"]
    groups = sorted({g for g in best["group"] if isinstance(g, str) and g})  # sigma[<m>] has no group (NaN)
    issues, issues_source = known_issues(Path(code_provenance().get("code_root") or Path(__file__).resolve()
                                              .parents[3]))
    file_entries = [{"path": p, "sha256": _sha256(d), "bytes": len(d), **info} for p, (d, info) in
                    sorted(files.items())]
    es = metadata.get("effective_settings", {}) or {}
    _v = _writer_version()
    fitted = metadata.get("fitted", True) is not False
    traj = built.tables["trajectories"]
    n_obs = int((traj["value_obs"].notna() & (traj["role"] != "prescribed")).sum())
    # the counts per label of the table parameter_provenance (owner decision Q7); absent without the table
    pp = built.tables.get("parameter_provenance")
    provenance_of = None if pp is None else {k: int(v) for k, v in pp["provenance"].value_counts().items()}
    manifest = {
        "bundle_schema": schema,
        "bundle_id": "pkt-" + _sha256("".join(f["sha256"] for f in file_entries).encode())[:16],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_created_utc": metadata.get("timestamp"),
        "producer": {"phoskintime_version": str(metadata.get("package_version") or _v), "git_commit": str(commit) if commit else None,
                     **({"git_dirty": bool(code["git_dirty"])} if isinstance(code.get("git_dirty"), bool) else {}),
                     **({"code_fingerprint": code["code_fingerprint"]} if code.get("code_fingerprint") else {}),
                     "repository": REPOSITORY, "doi": DOI, "bundle_writer_version": _v},
        "workflows": [WORKFLOW],
        "model": {"model_id": str(es.get("model") or "networkmodel"),
                  **({"variant": f"model_code {es['model_code']}"} if es.get("model_code") is not None else {}),
                  "description": "PhosKinTime global network model (signalling and gene-regulatory ODE system)",
                  **{k: v for k, v in (_run_meta(run).get("model") or {}).items()
                     if k in ("conservation_laws", "steady_state_method")}},
        # of the copy in the bundle (provenance/config_resolved.yaml): the run's own file unless the paths are portable
        "config_sha256": _sha256(_copy(cfg)),
        "parameter_order_sha256": order_sha256(best["name"]),
        "state_order_sha256": order_sha256(built.tables["state_index"]["state"]),
        "layers": _layers(metadata),
        "parameters": [{"name": n, "label": None, "group": g if isinstance(g, str) and g else None, "unit": None,
                        "description": None}
                       for n, g in builtins.zip(best["name"], best["group"])],
        "parameter_groups": [{"id": g, "label": None, "unit": None, "description": None} for g in groups],
        "inputs": inputs,
        "fitted": fitted,
        "observations": n_obs,
        **({"value_provenance": provenance_of} if provenance_of is not None else {}),
        **({"model_inputs": metadata["model_inputs"]} if metadata.get("model_inputs") else {}),
        "files": file_entries,
        "missing": built.missing,
        "skipped": built.skipped,
        "warnings": warnings,
        "known_issues_open": issues,
        **({"known_issues_source": issues_source} if issues_source else {}),
        "initial_state": _initial_state(es),
        **({"portable_paths": True} if portable else {}),
        # how strictly the inputs were checked (DATA_SCHEMA.md); absent for the default, "legacy"
        **({"input_strictness": strictness} if (strictness := _strictness(metadata)) != "legacy" else {}),
        # the run's conditions table (issue #82), in its order; absent for a run with one implicit condition
        **({"conditions": metadata["conditions"]} if isinstance(metadata.get("conditions"), list) else {}),
        # the config's [provenance] table, unchanged and uninterpreted (schema 1.2); absent without one
        **({"provenance": metadata["provenance"]} if isinstance(metadata.get("provenance"), dict) else {}),
        # schema 1.4: the model's forms and its State series
        **(_forms_field(built) if schema != BUNDLE_SCHEMA else {}),
        # a run of a study folder: its name, label ("network" / "no network") and the sha256 of each file of the
        # folder (the files are in provenance/study/); absent otherwise
        **({"study": {**{k: study_rec.get(k) for k in ("name", "label", "mechanism", "data", "network",
                                                       "files_sha256")},
                      **({"network_storage": "reference"}
                         if (study_rec.get("network_record") or {}).get("storage") == "reference" else {})}}
           if study_rec else {}),
        # V73 (2): parameter groups with no structural effect in this network (not estimated); absent otherwise
        **({"removed_parameters": metadata["removed_parameters"]}
           if isinstance(metadata.get("removed_parameters"), dict) else {}),
        # V71: the latent TFs (data_drive_fallback = "latent", model.latent_tf); absent otherwise
        **({"latent_tfs": metadata["latent_tfs"]} if isinstance(metadata.get("latent_tfs"), dict) else {}),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

    staging = target.parent / f".partial-{uuid.uuid4().hex}"
    try:
        staging.mkdir(parents=True)
        if as_zip:
            tmp = staging / "bundle.zip"
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(f"{name}/manifest.json", manifest_bytes)
                for p, (d, _) in sorted(files.items()):
                    zf.writestr(f"{name}/{p}", d)
            tmp.rename(target)
        else:
            root = staging / name
            for p, (d, _) in files.items():
                (root / p).parent.mkdir(parents=True, exist_ok=True)
                (root / p).write_bytes(d)
            (root / "manifest.json").write_bytes(manifest_bytes)
            root.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target
