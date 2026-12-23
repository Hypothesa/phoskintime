"""One input set, read once: ``load_dataset(spec) -> Dataset`` (S7, GitHub issue #79).

``DatasetSpec`` names what to read (the input paths, the wide files' time grids, the scaling method and the run's
ingestion options); ``load_dataset`` reads it with the readers of :mod:`phoskintime.networkmodel.data.io` (one per input,
unchanged) and returns a ``Dataset``: the canonical tables, the counts, the scaling report, the external files'
provenance and a ``ValidationReport``. ``phoskintime.networkmodel.data.io.load_data(args)`` is a thin wrapper over it and
still returns today's seven tables, value for value (tests/test_networkmodel_io.py, the golden snapshot in
tests/fixtures/dataset_golden).

What this module adds beside the tables:

- **the dataset manifest** (``dataset_manifest``): one record per input set -- every file with its sha256 and the
  adapter that reads it, the wide files' time grids, the scaling method, the ingestion options and the KinOpt/TFOpt
  tool versions and DOIs. ``manifest_sha256`` is the hash a run records (``metadata.json`` ``inputs``), so two runs
  can be compared by one hash instead of by six paths. ``spec_from_manifest`` reads an input set back from a
  manifest; paths in a manifest resolve against the manifest's own folder, not the working directory (N37).
- **the validation report** (``validate``, ``RULES``): one finding per rule that fired, with its level, count and a
  few examples, written per run as ``inputs/validation_report.json``.

Strictness (``DatasetSpec.strictness``, run option ``input_strictness``):

==========  ==================================================================================================
value       behaviour
==========  ==================================================================================================
``strict``  the default (owner decision N37, 2026-12-21): a finding of level "error" raises ``InputError``
            (DECISIONS_IO 3.9).
``lenient`` the rows an error-level rule names are dropped and counted ("dropped" per finding).
==========  ==================================================================================================

``legacy`` (every rule counted, nothing raised or dropped, x1.. time columns read by position) was the default
up to v0.7.2. It is removed for new runs: the config key and the command-line flag refuse it. It remains only as
the value of a run made with v0.7.1 or earlier, so that the run's rebuild (profiles, posterior, analyses) reads its inputs
as the run did (``REBUILD_ONLY``).

See Also:
    - DATA_SCHEMA.md (repository root): the canonical tables, the rules and each rule's fixture.
    - [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890))
    - [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567))
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd

from phoskintime.common.results import file_sha256

SCHEMA = "phoskintime.dataset/1"
STRICTNESS = ("strict", "lenient")
#: The strictness of a run made with v0.7.1 or earlier: accepted by ``load_dataset`` for that run's rebuild, never for a new run.
REBUILD_ONLY = "legacy"
#: Why a new run cannot select ``REBUILD_ONLY`` (the config key, the command-line flag; run.options).
LEGACY_REFUSAL = ('input_strictness = "legacy" was removed after v0.7.2 (owner decision N37): use "strict" (the '
                  'default: an error-level input rule stops the run) or "lenient" (the rows such a rule names are '
                  'dropped and counted). A run made with v0.7.1 or earlier is still rebuilt as it was read.')
SITE_RE = re.compile(r"^[STY]_[0-9]+$")
ALPHA_SUM_TOL = 1e-6

#: The inputs of one dataset: role -> the adapter that reads it (phoskintime.networkmodel.data.io).
REQUIRED_INPUTS = ("kinase_net", "tf_net", "ms")  # rna, kinopt, tfopt, collectri and conditions are optional
ADAPTERS = {"kinase_net": "net_input2", "tf_net": "net_input4", "ms": "wide_input1", "rna": "wide_input3",
            "kinopt": "kinopt_workbook", "tfopt": "tfopt_workbook", "collectri": "collectri_csv",
            "conditions": "conditions_csv"}
#: A KinOpt/TFOpt input may also be the tool's run bundle; then the adapter is "<role>_bundle".
#: What the values of an observation file are (DECISIONS_IO 3.1: MS and RNA are fold changes against an
#: unstimulated control; the fc_start scaling to the first sample is a model-side step, not a property of the file).
VALUE_KIND = {"ms": ("fold_change", "control"), "rna": ("fold_change", "control")}
#: The external tools' DOIs (the same citations as phoskintime/common/external_results.py).
TOOL_DOI = {"KinOpt": "10.5281/zenodo.24676890", "TFOpt": "10.5281/zenodo.24690567"}
#: Ingestion options that change the tables (recorded in the manifest).
MANIFEST_OPTIONS = ("missing_alpha_policy", "tf_sign_source", "tf_sign_policy_missing", "kinopt_alpha_source",
                    "kinopt_run_dir", "kinopt_ensemble_tol", "kinopt_ensemble_member", "time_unit")


# --------------------------------------------------------------------------------------------------------------------
# the rules
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    """One validation rule.

    Attributes:
        id (str): Its name in the report.
        level (str): "error", "warning" or "info".
        table (str): The canonical table it applies to.
        what (str): One line: what the rule checks.
        drops (bool): Whether ``lenient`` can drop the rows it names (a rule about whole files cannot).
    """

    id: str
    level: str
    table: str
    what: str
    drops: bool = False


RULES: tuple[Rule, ...] = (
    Rule("required_column_missing", "error", "any", "a required column is missing (raised by the reader)"),
    Rule("time_columns_exceed_grid", "error", "observations",
         "a wide file has a time column whose time is not on its time grid, or positional x1.. columns (raised by "
         "the reader)"),
    Rule("time_columns_below_grid", "warning", "observations",
         "a wide file has no column for some times of its time grid: those times have no data"),
    Rule("time_unit_assumed", "warning", "observations",
         "time_unit is not set and the headers were read as minutes (input_strictness = \"lenient\"; strict "
         "refuses an unset unit)"),
    Rule("empty_identifier_cell", "error", "edges",
         "a network row with an empty identifier cell (dropped and counted by the reader)"),
    Rule("duplicate_observation_key", "error", "observations",
         "two observations of the same entity, site and time", drops=True),
    Rule("site_format", "error", "observations", "a site that is not <S|T|Y>_<position>", drops=True),
    Rule("site_case_collision", "error", "observations",
         "one entity with the same site written in two cases (S_620 and s_620 are two rows, one site)", drops=True),
    Rule("nonpositive_value", "error", "observations",
         "a value that is not finite and positive in a fold-change table", drops=True),
    Rule("alpha_out_of_range", "warning", "edges", "an edge weight outside [0, 1]"),
    Rule("alpha_row_sum", "warning", "edges", "the weights of a site's kinases or a target's TFs do not sum to 1"),
    Rule("edge_without_alpha", "warning", "edges",
         "a network edge the KinOpt/TFOpt estimate does not cover (missing_alpha_policy decides)"),
    Rule("weights_without_edge", "warning", "edges", "an α or β row that matches no edge of the network"),
    Rule("network_entity_without_data", "warning", "observations",
         "a kinase without protein data (constant drive), a network site without phospho data, a target without mRNA"),
    Rule("kinase_value_missing", "error", "observations",
         "a kinase with protein data has no value at a time of the protein grid: its drive would be 1.0 there "
         "(model.network.KinaseInput), not a measured value"),
    Rule("data_without_network_role", "info", "observations", "an entity with data and no role in either network"),
    Rule("driven_tf_data_unused", "info", "observations",
         "an orphan TF driven by its own data (tf_data_drive_measurement) has data in another layer: those values "
         "are neither an observation nor the drive (tf_orphans.drop_driven_observations)", drops=False),
    Rule("duplicate_edges_removed", "info", "edges", "exact duplicate network edges (removed by the reader)"),
    Rule("site_level_beta_not_used", "info", "weights",
         "site-level β rows of the workbooks (kept in the schema, not used by the model)"),
    Rule("values_dropped", "info", "observations", "values dropped as missing or not finite after scaling"),
    # --- conditions (issue #82) ---------------------------------------------------------------------------------
    Rule("duplicate_condition_id", "error", "conditions",
         "the conditions table declares the same condition identifier twice"),
    Rule("condition_not_declared", "error", "observations",
         "an observation names a condition the conditions table does not declare", drops=True),
    Rule("condition_without_data", "warning", "conditions", "a declared condition with no observation"),
    Rule("perturbation_target_unknown", "warning", "conditions",
         "a condition's perturbation names a kinase or gene that is not in the network"),
)
BY_ID = {r.id: r for r in RULES}


@dataclass
class Finding:
    """One rule that fired.

    Attributes:
        rule (str): The rule id.
        level (str): The rule's level.
        table (str): Which table.
        count (int): How many rows, files or entities the rule names.
        detail (str): One line for a human reader.
        examples (list): Up to 10 of the offending keys.
        dropped (int): How many rows were dropped for it (``lenient`` only).
        rows (Any): Index of the offending rows (never serialised).
    """

    rule: str
    level: str
    table: str
    count: int
    detail: str = ""
    examples: list = field(default_factory=list)
    dropped: int = 0
    rows: Any = None

    def to_dict(self) -> dict:
        """The finding as it is written to ``inputs/validation_report.json`` (without the row index)."""
        return {"rule": self.rule, "level": self.level, "table": self.table, "count": int(self.count),
                "detail": self.detail, "examples": list(self.examples)[:10], "dropped": int(self.dropped),
                "what": BY_ID[self.rule].what if self.rule in BY_ID else ""}


@dataclass
class ValidationReport:
    """The findings of one load.

    Attributes:
        strictness (str): "strict" or "lenient" ("legacy" for the rebuild of a run made with v0.7.1 or earlier).
        findings (list[Finding]): One per rule that fired.
    """

    strictness: str = "strict"
    findings: list[Finding] = field(default_factory=list)

    def of_level(self, level: str) -> list[Finding]:
        """The findings of one level ("error", "warning" or "info")."""
        return [f for f in self.findings if f.level == level]

    @property
    def errors(self) -> list[Finding]:
        """The error-level findings."""
        return self.of_level("error")

    @property
    def warnings(self) -> list[Finding]:
        """The warning-level findings."""
        return self.of_level("warning")

    def counts(self) -> dict:
        """{rule id: count} for every rule that fired."""
        return {f.rule: int(f.count) for f in self.findings}

    def to_dict(self) -> dict:
        """The report as written to ``inputs/validation_report.json``."""
        return {"schema": SCHEMA, "strictness": self.strictness,
                "rules_checked": [r.id for r in RULES],
                "counts": self.counts(),
                "errors": [f.to_dict() for f in self.errors],
                "warnings": [f.to_dict() for f in self.warnings],
                "info": [f.to_dict() for f in self.of_level("info")],
                "dropped_rows": int(sum(f.dropped for f in self.findings))}


# --------------------------------------------------------------------------------------------------------------------
# the spec
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    """What to read: the input paths, the wide files' time grids, the scaling method and the ingestion options.

    Attributes:
        kinase_net (str): The kinase network CSV (input2).
        tf_net (str): The TF network CSV (input4).
        ms (str): The MS CSV (input1).
        rna (str | None): The RNA CSV (input3), or an absent-path marker ("", None, "NA", "-").
        kinopt (str | None): The KinOpt result workbook, or None.
        tfopt (str | None): The TFOpt result workbook, or None.
        collectri (str): The CollecTRI file (only for ``tf_sign_source = "network"``).
        conditions (str | None): The conditions table (issue #82), or an absent-path marker: then the observations
            form one implicit condition.
        time_points (Mapping[str, tuple]): The wide files' grids, by modality ("protein", "rna").
        scaling_method (str): The scaling of the observation files.
        options (Mapping[str, Any]): The ingestion options (missing_alpha_policy, tf_sign_source, kinopt_*).
        strictness (str): "strict" (default) or "lenient" ("legacy" only for the rebuild of a run made
            with v0.7.1 or earlier, ``REBUILD_ONLY``).
        manifest_path (str | None): The manifest this spec was read from, if any.
        manifest_sha256 (str | None): That manifest's hash.
        tf_drive_measurement (str): The layer that drives an orphan TF (``tf_data_drive_measurement``: "mrna",
            "protein" or "phospho"); read by the rule ``driven_tf_data_unused`` only, and not part of the manifest
            or its hash.
    """

    kinase_net: str
    tf_net: str
    ms: str
    rna: str | None = None
    kinopt: str | None = None
    tfopt: str | None = None
    collectri: str = ""
    conditions: str | None = None
    time_points: Mapping[str, Any] = field(default_factory=dict)
    scaling_method: str = ""
    options: Mapping[str, Any] = field(default_factory=dict)
    strictness: str = "strict"
    manifest_path: str | None = None
    manifest_sha256: str | None = None
    tf_drive_measurement: str = "mrna"

    @classmethod
    def from_args(cls, args) -> "DatasetSpec":
        """The spec of a run's ``args`` (the command line, the config or a finished run's settings).

        Absent time grids and scaling method take the loaded configuration's, as ``load_data`` has always done.

        Args:
            args (argparse.Namespace | SimpleNamespace): Inputs and options.

        Returns:
            DatasetSpec: The spec.
        """
        from phoskintime.networkmodel.run.config import SCALING_METHOD, TIME_POINTS_PROTEIN, TIME_POINTS_RNA

        def opt(key, default=None):
            return getattr(args, key, default) if args is not None else default

        tp_prot = opt("time_points_protein")
        tp_rna = opt("time_points_rna")
        return cls(
            kinase_net=opt("kinase_net"), tf_net=opt("tf_net"), ms=opt("ms"), rna=opt("rna"),
            kinopt=opt("kinopt"), tfopt=opt("tfopt"), collectri=opt("collectri", "") or "",
            conditions=opt("conditions", "") or "",
            time_points={"protein": tuple(np.asarray(TIME_POINTS_PROTEIN if tp_prot is None else tp_prot, float)),
                         "rna": tuple(np.asarray(TIME_POINTS_RNA if tp_rna is None else tp_rna, float))},
            scaling_method=str(opt("scaling_method") or SCALING_METHOD),
            options={k: opt(k) for k in MANIFEST_OPTIONS if opt(k) is not None},
            strictness=str(opt("input_strictness", "strict") or "strict"),
            manifest_path=opt("dataset_manifest") or None,
            tf_drive_measurement=str(opt("tf_data_drive_measurement", "mrna") or "mrna"),
        )

    def to_namespace(self) -> SimpleNamespace:
        """The spec as the ``args`` the readers of :mod:`phoskintime.networkmodel.data.io` expect."""
        return SimpleNamespace(kinase_net=self.kinase_net, tf_net=self.tf_net, ms=self.ms, rna=self.rna,
                               kinopt=self.kinopt, tfopt=self.tfopt, collectri=self.collectri,
                               conditions=self.conditions,
                               scaling_method=self.scaling_method,
                               time_points_protein=np.asarray(self.time_points.get("protein", ()), float),
                               time_points_rna=np.asarray(self.time_points.get("rna", ()), float),
                               **dict(self.options))

    def option(self, key, default=None):
        """One ingestion option (the spec's value, else ``default``)."""
        return self.options.get(key, default)


# --------------------------------------------------------------------------------------------------------------------
# the dataset
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Dataset:
    """One input set as the model sees it.

    Attributes:
        kinase_edges (pd.DataFrame): ``[protein, psite, kinase, alpha]``.
        tf_edges (pd.DataFrame): ``[tf, target, alpha (, sign)]``.
        protein (pd.DataFrame): ``[protein, time, fc]``.
        phospho (pd.DataFrame): ``[protein, psite, time, fc]``.
        rna (pd.DataFrame): ``[protein, time, fc]``.
        conditions (pd.DataFrame | None): The conditions table ``[condition, stimulus, perturbation, dose,
            description, ...]`` (issue #82), or None when the input set declares none (one implicit condition).
        kinase_beta (dict): Kinase-level β.
        tf_beta (dict): TF-level β.
        spec (DatasetSpec): What was read.
        counts (dict): The per-file counts (``metadata.json`` ``inputs_report``).
        scaling (dict): The per-layer scaling report.
        provenance (list[dict]): The external files' provenance records.
        report (ValidationReport): The rules that fired.
    """

    kinase_edges: pd.DataFrame
    tf_edges: pd.DataFrame
    protein: pd.DataFrame
    phospho: pd.DataFrame
    rna: pd.DataFrame
    kinase_beta: dict
    tf_beta: dict
    spec: DatasetSpec
    conditions: Any = None
    counts: dict = field(default_factory=dict)
    scaling: dict = field(default_factory=dict)
    provenance: list = field(default_factory=list)
    report: ValidationReport = field(default_factory=ValidationReport)

    def as_tuple(self) -> tuple:
        """The seven tables ``load_data`` returns, in its order."""
        return (self.kinase_edges, self.tf_edges, self.protein, self.phospho, self.rna, self.kinase_beta,
                self.tf_beta)

    def manifest(self) -> dict:
        """The dataset manifest of this input set (``dataset_manifest``)."""
        return dataset_manifest(self.spec, provenance=self.provenance)


def load_dataset(spec: DatasetSpec) -> Dataset:
    """Read one input set: the canonical tables, the counts, the provenance and the validation report.

    The readers and their order are those of ``phoskintime.networkmodel.data.io.load_data`` (kinase network and KinOpt,
    TF network and TFOpt, the signs, MS, RNA), so the tables are the ones every PhosKinTime version since v0.7.0
    produced. The module-level reports of :mod:`phoskintime.networkmodel.data.io` (``EXTERNAL_RESULTS_PROVENANCE``,
    ``SCALING_REPORT``, ``INPUT_REPORT``) are cleared and refilled as before, and copied into the ``Dataset``.

    Args:
        spec (DatasetSpec): What to read.

    Returns:
        Dataset: The tables, the counts and the report.

    Raises:
        InputError: If a file cannot be read as specified, or -- with ``strictness = "strict"`` -- if an error-level
            rule fired.
    """
    from phoskintime.networkmodel.data import io as nm_io

    if spec.strictness not in (*STRICTNESS, REBUILD_ONLY):
        raise nm_io.InputError(f"input_strictness must be one of {STRICTNESS}, got {spec.strictness!r}")
    missing = [k for k in REQUIRED_INPUTS if nm_io._is_missing_input_path(getattr(spec, k))]
    if missing:
        raise nm_io.InputError(f"[networkmodel] {', '.join(missing)} not set: give the path of each required input "
                               f"file ({', '.join(REQUIRED_INPUTS)}) in the config, or run a study folder "
                               "(phoskintime study run <folder>), which sets them")
    if not len(spec.time_points.get("protein", ())):
        raise nm_io.InputError("[networkmodel.timepoints] protein is empty: list the times (in minutes) of the MS "
                               "columns; a study folder takes them from its data")
    if not nm_io._is_missing_input_path(spec.rna) and not len(spec.time_points.get("rna", ())):
        raise nm_io.InputError("[networkmodel.timepoints] rna is empty, but rna is set: list the times (in minutes) "
                               "of the RNA columns")
    unit = str(spec.option("time_unit", "unset") or "unset").strip().lower()
    assumed_unit = False
    if unit == "unset":  # round 4: no unit is assumed under strict inputs
        if spec.strictness == "strict":
            raise nm_io.InputError("time_unit is not set: declare the unit of the time headers of ms and rna in "
                                   "[networkmodel] (time_unit = \"min\", \"h\" or \"s\"); no unit is assumed under "
                                   "input_strictness = \"strict\"")
        unit, assumed_unit = "min", spec.strictness != REBUILD_ONLY
    tcol = {"time_unit": unit,
            "positional_ok": spec.strictness == REBUILD_ONLY}  # N37: x1.. only for a run made with v0.7.1 or earlier
    args = spec.to_namespace()
    nm_io.EXTERNAL_RESULTS_PROVENANCE.clear()
    nm_io.SCALING_REPORT.clear()
    nm_io.INPUT_REPORT.clear()
    nm_io.KINOPT_SITE_BETA.clear()
    nm_io.TFOPT_SITE_BETA.clear()
    rep = {k: {} for k in ("kinase_network", "kinopt", "kinase_alpha", "tf_network", "tfopt", "tf_alpha", "ms", "rna",
                           "collectri", "conditions")}
    policy = spec.option("missing_alpha_policy", "one")

    nm_io.logger.info(f"[Data] Loading Kinase Net: {spec.kinase_net}")
    kin_edges = nm_io.read_kinase_network(spec.kinase_net, rep["kinase_network"])
    kin_alpha, kin_beta = nm_io.read_kinopt(spec.kinopt, args, rep["kinopt"])
    df_kin = nm_io.merge_alpha(kin_edges, kin_alpha, ["protein", "psite", "kinase"], ["protein", "psite"],
                               policy=policy, what="kinase network", report=rep["kinase_alpha"])

    nm_io.logger.info(f"[Data] Loading TF Net: {spec.tf_net}")
    tf_edges = nm_io.read_tf_network(spec.tf_net, rep["tf_network"])
    tf_alpha, tf_beta = nm_io.read_tfopt(spec.tfopt, rep["tfopt"])
    df_tf = nm_io.merge_alpha(tf_edges, tf_alpha, ["target", "tf"], ["target"], policy=policy, what="TF network",
                              report=rep["tf_alpha"])
    sign_source = spec.option("tf_sign_source", "beta")
    signs = nm_io.read_collectri_signs(spec.collectri, rep["collectri"]) if sign_source == "network" else None
    df_tf = nm_io.attach_tf_signs(df_tf, source=sign_source,
                                  missing=spec.option("tf_sign_policy_missing", "activating"), signs=signs,
                                  report=rep["tf_network"])
    if signs is not None:
        nm_io.EXTERNAL_RESULTS_PROVENANCE.append(
            {"tool": "CollecTRI", "role": "TF edge signs (tf_sign_source network)", "status": "loaded",
             "path": str(rep["collectri"]["path"]),
             "resolved_path": str(Path(rep["collectri"]["path"]).resolve()),
             "sha256": rep["collectri"]["sha256"]})

    nm_io.logger.info(f"[Data] Loading MS: {spec.ms}")
    df_prot, df_pho = nm_io.read_ms(spec.ms, time_points=args.time_points_protein,
                                    scaling_method=spec.scaling_method, report=rep["ms"], **tcol)
    nm_io.logger.info(f"[Data] Loading RNA: {spec.rna}")
    df_rna = nm_io.read_rna(spec.rna, time_points=args.time_points_rna, scaling_method=spec.scaling_method,
                            report=rep["rna"], **tcol)
    df_cond = nm_io.read_conditions(spec.conditions, rep["conditions"])  # issue #82; None = one implicit condition
    nm_io.INPUT_REPORT.update({k: v for k, v in rep.items() if v})

    ds = Dataset(kinase_edges=df_kin, tf_edges=df_tf, protein=df_prot, phospho=df_pho, rna=df_rna,
                 kinase_beta=kin_beta, tf_beta=tf_beta, spec=spec, conditions=df_cond,
                 counts={k: dict(v) for k, v in nm_io.INPUT_REPORT.items()},
                 scaling={k: dict(v) for k, v in nm_io.SCALING_REPORT.items()},
                 provenance=[dict(p) for p in nm_io.EXTERNAL_RESULTS_PROVENANCE],
                 report=ValidationReport(strictness=spec.strictness))
    if assumed_unit:
        _fire(ds, "time_unit_assumed", 1, "time headers of ms and rna read as min")
    validate(ds, alpha_tables={"kinase": kin_alpha, "tf": tf_alpha})
    _enforce(ds)
    return ds


# --------------------------------------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------------------------------------
def _fire(ds: Dataset, rule: str, count, detail: str = "", examples=(), rows=None) -> None:
    """Record a finding of ``rule`` on ``ds`` when ``count`` is not zero."""
    if not int(count):
        return
    r = BY_ID[rule]
    ds.report.findings.append(Finding(rule=rule, level=r.level, table=r.table, count=int(count), detail=detail,
                                      examples=[str(e) for e in list(examples)[:10]], rows=rows))


def _count(ds: Dataset, *path, default=0):
    """One number of the counts report (``ds.counts[a][b]``), or ``default``."""
    node: Any = ds.counts
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _observation_tables(ds: Dataset):
    """(name, frame, key columns, modality) of the three observation tables. The key gains ``condition`` on a table
    that carries one (issue #82): the same entity, site and time in two conditions are two observations."""
    def keys(df, base):  # study inputs: a replicate is an observation of its own
        cols = getattr(df, "columns", ())
        return [*base, *(["condition"] if "condition" in cols else []), *(["replicate"] if "replicate" in cols else [])]

    pho = ["protein", "psite", "time", *(["state"] if "state" in getattr(ds.phospho, "columns", ()) else [])]
    return (("protein", ds.protein, keys(ds.protein, ["protein", "time"]), "protein"),
            ("phospho", ds.phospho, keys(ds.phospho, pho), "phospho"),
            ("rna", ds.rna, keys(ds.rna, ["protein", "time"]), "mrna"))


def validate(ds: Dataset, *, alpha_tables: Mapping[str, Any] | None = None) -> ValidationReport:
    """Check every rule of ``RULES`` on ``ds`` and fill ``ds.report`` (nothing is changed or raised here).

    Args:
        ds (Dataset): The loaded tables.
        alpha_tables (Mapping[str, Any] | None): The workbooks' α tables ("kinase", "tf"), for the rule about α rows
            that match no edge; None skips that rule.

    Returns:
        ValidationReport: ``ds.report``.
    """
    alpha_tables = alpha_tables or {}

    # --- counted by the readers --------------------------------------------------------------------------------
    empty = sum(int(_count(ds, k, "rows_with_empty_cell_dropped")) for k in ("kinase_network", "tf_network"))
    _fire(ds, "empty_identifier_cell", empty, f"{empty} network row(s) with an empty identifier cell were dropped")
    dups = sum(int(_count(ds, k, "duplicate_edges_removed")) for k in ("kinase_network", "tf_network"))
    _fire(ds, "duplicate_edges_removed", dups, f"{dups} exact duplicate edge(s) were removed")
    dropped = sum(int(_count(ds, k, w)) for k in ("ms", "rna")
                  for w in ("missing_values_dropped", "non_finite_after_scaling_dropped"))
    _fire(ds, "values_dropped", dropped, f"{dropped} value(s) were missing or not finite after scaling")
    beta_rows = sum(int(_count(ds, k, "site_level_beta_rows_not_used")) for k in ("kinopt", "tfopt"))
    _fire(ds, "site_level_beta_not_used", beta_rows, f"{beta_rows} site-level β row(s) are not used by the model")
    for what, modality in (("ms", "protein"), ("rna", "rna")):
        have = _count(ds, what, "time_columns", default=None)
        want = len(ds.spec.time_points.get(modality, ()))
        if have is not None and want and int(have) < want:
            _fire(ds, "time_columns_below_grid", want - int(have),
                  f"the {what} file has {have} time column(s) for a grid of {want} point(s)")
    for what in ("kinase_alpha", "tf_alpha"):
        n = int(_count(ds, what, "without_alpha"))
        _fire(ds, "edge_without_alpha", n,
              f"{what}: {n} edge(s) without an α (policy {_count(ds, what, 'policy', default='?')})")

    # --- the observation tables --------------------------------------------------------------------------------
    for name, df, keys, _modality in _observation_tables(ds):
        if df.empty:
            continue
        dup = df.duplicated(subset=keys, keep=False)
        if dup.any():
            keyed = df.loc[dup, keys].astype(str).agg("|".join, axis=1)
            _fire(ds, "duplicate_observation_key", int(dup.sum()),
                  f"{name}: {keyed.nunique()} key(s) occur more than once", sorted(set(keyed))[:10],
                  rows=(name, df.index[df.duplicated(subset=keys, keep="first")]))
        bad = ~np.isfinite(df["fc"].to_numpy(float)) | (df["fc"].to_numpy(float) <= 0.0)
        if bad.any():
            _fire(ds, "nonpositive_value", int(bad.sum()),
                  f"{name}: {int(bad.sum())} value(s) are not finite and positive",
                  sorted(set(df.loc[bad, "protein"]))[:10], rows=(name, df.index[bad]))
    if not ds.phospho.empty:
        site = ds.phospho["psite"].astype(str)
        bad = ~site.map(lambda s: bool(SITE_RE.fullmatch(s))).to_numpy(bool)
        _fire(ds, "site_format", int(bad.sum()), f"phospho: {int(bad.sum())} row(s) have a site that is not "
              "<S|T|Y>_<position>", sorted(set(site[bad]))[:10], rows=("phospho", ds.phospho.index[bad]))
        pairs = pd.DataFrame({"protein": ds.phospho["protein"], "site": site, "upper": site.str.upper()})
        per = pairs.drop_duplicates().groupby(["protein", "upper"])["site"].nunique()
        clash = per[per > 1]
        if len(clash):
            keys = set(clash.index)
            rows = pairs.set_index(["protein", "upper"]).index.isin(keys)
            _fire(ds, "site_case_collision", int(len(clash)),
                  f"{len(clash)} (entity, site) pair(s) are written in more than one case",
                  [f"{p}:{s}" for p, s in list(keys)[:10]], rows=("phospho", ds.phospho.index[rows]))

    # --- the edge tables ---------------------------------------------------------------------------------------
    for name, df, row_keys in (("kinase", ds.kinase_edges, ["protein", "psite"]), ("tf", ds.tf_edges, ["target"])):
        if df.empty or "alpha" not in df:
            continue
        a = df["alpha"].to_numpy(float)
        out = ~np.isfinite(a) | (a < 0.0) | (a > 1.0)
        _fire(ds, "alpha_out_of_range", int(out.sum()), f"{name}: {int(out.sum())} edge weight(s) outside [0, 1]")
        sums = df.groupby(row_keys)["alpha"].sum()
        off = sums[(sums - 1.0).abs() > ALPHA_SUM_TOL]
        _fire(ds, "alpha_row_sum", int(len(off)),
              f"{name}: the weights of {len(off)} of {len(sums)} row(s) do not sum to 1 "
              f"(min {float(sums.min()):.3g}, max {float(sums.max()):.3g})",
              [str(k) for k in list(off.index)[:10]])
    for name, alpha, keys, edges in (("kinase", alpha_tables.get("kinase"), ["protein", "psite", "kinase"],
                                      ds.kinase_edges),
                                     ("tf", alpha_tables.get("tf"), ["target", "tf"], ds.tf_edges)):
        if alpha is None or edges.empty or not set(keys) <= set(alpha.columns):
            continue
        have = set(map(tuple, edges[keys].astype(str).to_numpy()))
        rows = [tuple(r) for r in alpha[keys].astype(str).to_numpy()]
        extra = [r for r in rows if r not in have]
        _fire(ds, "weights_without_edge", len(extra),
              f"{name}: {len(extra)} of {len(rows)} α row(s) match no edge of the network",
              [":".join(r) for r in extra[:10]])
    beta_extra = [k for k in ds.kinase_beta if k not in set(ds.kinase_edges.get("kinase", pd.Series(dtype=object)))]
    beta_extra += [k for k in ds.tf_beta if k not in set(ds.tf_edges.get("tf", pd.Series(dtype=object)))]
    _fire(ds, "weights_without_edge", len(beta_extra), f"{len(beta_extra)} β row(s) match no regulator of the "
          "network", beta_extra[:10])

    # --- network and data cover each other -----------------------------------------------------------------------
    prot_with_data = set(ds.protein["protein"]) if not ds.protein.empty else set()
    rna_with_data = set(ds.rna["protein"]) if not ds.rna.empty else set()
    sites_with_data = set(zip(ds.phospho["protein"], ds.phospho["psite"])) if not ds.phospho.empty else set()
    kinases = set(ds.kinase_edges["kinase"]) if not ds.kinase_edges.empty else set()
    net_sites = set(zip(ds.kinase_edges["protein"], ds.kinase_edges["psite"])) if not ds.kinase_edges.empty else set()
    targets = set(ds.tf_edges["target"]) if not ds.tf_edges.empty else set()
    missing_kin = sorted(kinases - prot_with_data)
    missing_sites = sorted(net_sites - sites_with_data)
    missing_targets = sorted(targets - rna_with_data) if rna_with_data else []
    total = len(missing_kin) + len(missing_sites) + len(missing_targets)
    _fire(ds, "network_entity_without_data", total,
          f"{len(missing_kin)} kinase(s) without protein data (constant drive), {len(missing_sites)} network "
          f"site(s) without phospho data, {len(missing_targets)} target(s) without mRNA",
          [*missing_kin[:4], *[f"{p}:{s}" for p, s in missing_sites[:3]], *missing_targets[:3]])
    # a blank cell in a kinase's protein row: the drive knot there silently stays 1.0; a grid time before every
    # protein sample is not a blank cell (#112: the stimulus time, where 1 is the control's fold change by assumption)
    first = float(ds.protein["time"].min()) if not ds.protein.empty else float("-inf")
    grid = [float(t) for t in ds.spec.time_points.get("protein", ()) if float(t) >= first]
    if grid and kinases and not ds.protein.empty:
        prot = ds.protein[ds.protein["protein"].isin(kinases)]
        by = ["condition"] if "condition" in prot.columns else []
        holes = []
        for key, sub in (prot.groupby(by) if by else [((), prot)]):
            for kin, rows in sub.groupby("protein"):
                have = {float(t) for t in rows["time"]}
                where = f"{key[0]}:" if by else ""
                holes += [f"{where}{kin}@{t:g}" for t in grid if t not in have]
        _fire(ds, "kinase_value_missing", len(holes),
              f"{len(holes)} kinase value(s) missing on the protein grid; the drive is 1.0 at each (a measured "
              "value, or input_strictness = 'lenient' to go on without it)", holes[:10])
    _driven_tf_data_unused(ds, prot_with_data, rna_with_data, sites_with_data, {p for p, _ in net_sites}, kinases)
    roles = kinases | {p for p, _ in net_sites} | targets
    roles |= set(ds.tf_edges["tf"]) if not ds.tf_edges.empty else set()
    idle = sorted((prot_with_data | rna_with_data | {p for p, _ in sites_with_data}) - roles)
    _fire(ds, "data_without_network_role", len(idle), f"{len(idle)} entity(ies) with data have no network role",
          idle[:10])

    # --- the conditions (issue #82) ------------------------------------------------------------------------------
    _validate_conditions(ds)
    return ds.report


def _driven_tf_data_unused(ds: Dataset, prot_with_data, rna_with_data, sites_with_data, proteins_with_sites,
                           kinases) -> None:
    """The rule ``driven_tf_data_unused``: an orphan TF (a TF of the TF network that is not a protein with sites of
    the kinase network) with data in the drive's layer is driven by those data and its other data leave the loss
    (``tf_orphans.prepare_regulators``, ``drop_driven_observations``); name them, one example per layer and site."""
    if ds.tf_edges.empty:
        return
    universe = proteins_with_sites | kinases | prot_with_data | rna_with_data | {p for p, _ in sites_with_data}
    edges = ds.tf_edges[ds.tf_edges["target"].isin(universe)]
    orphans = sorted(set(edges["tf"].astype(str)) - set(map(str, proteins_with_sites)))
    measurement = str(ds.spec.tf_drive_measurement or "mrna")
    drive_layer = {"mrna": rna_with_data, "protein": prot_with_data,
                   "phospho": {p for p, _ in sites_with_data}}.get(measurement, rna_with_data)
    unused = []
    for tf in (t for t in orphans if t in drive_layer):
        if measurement != "protein" and tf in prot_with_data:
            unused.append(f"protein:{tf}")
        if measurement != "mrna" and tf in rna_with_data:
            unused.append(f"rna:{tf}")
        if measurement != "phospho":
            unused += [f"phospho:{tf}:{s}" for p, s in sorted(sites_with_data) if p == tf]
    _fire(ds, "driven_tf_data_unused", len(unused),
          f"{len(unused)} series of data-driven TFs are not used (the drive reads their {measurement} data; "
          "tf_data_drive_measurement chooses the layer)", unused[:10])


def _validate_conditions(ds: Dataset) -> None:
    """The rules of the conditions table and the observations' ``condition`` key (issue #82).

    Without a conditions table nothing fires: the observations are one implicit condition, as every input set was
    before this schema version.
    """
    from phoskintime.networkmodel.data.conditions import DEFAULT_CONDITION, parse_perturbations

    declared: list[str] = []
    if ds.conditions is not None and len(ds.conditions):
        ids = [str(c) for c in ds.conditions["condition"]]
        declared = list(dict.fromkeys(ids))
        dup = [c for c in declared if ids.count(c) > 1]
        _fire(ds, "duplicate_condition_id", len(dup),
              f"the conditions table declares {len(dup)} identifier(s) more than once", dup[:10])
        known = set(ds.kinase_edges.get("kinase", pd.Series(dtype=object))) | set(ds.protein.get(
            "protein", pd.Series(dtype=object))) | set(ds.rna.get("protein", pd.Series(dtype=object)))
        unknown = []
        for row in ds.conditions.itertuples():
            # an entry that is no perturbation of the experiment vocabulary raises here (SpecError), as a reader
            # error does: the conditions table cannot be read as written
            perts = parse_perturbations(getattr(row, "perturbation", ""), dose=getattr(row, "dose", None),
                                        what=f"condition {row.condition}")
            for pert in perts:
                target = pert.target or pert.kinase or pert.tf or pert.gene or ""
                if pert.kind == "set":  # "<group>@<entity>": the entity is what the network must have
                    target = str(target).partition("@")[2]
                if target and str(target).upper() not in {str(k).upper() for k in known}:
                    unknown.append(f"{row.condition}: {pert.kind} {target}")
        _fire(ds, "perturbation_target_unknown", len(unknown),
              f"{len(unknown)} perturbation(s) name a target that is not in the network or the data", unknown[:10])

    seen: set[str] = set()
    for name, df, _keys, _modality in _observation_tables(ds):
        if df.empty or "condition" not in df.columns:
            continue
        values = df["condition"].astype(str)
        seen |= set(values)
        if not declared:
            continue
        bad = ~values.isin(declared).to_numpy(bool)
        _fire(ds, "condition_not_declared", int(bad.sum()),
              f"{name}: {int(bad.sum())} observation(s) name a condition the conditions table does not declare",
              sorted(set(values[bad]))[:10], rows=(name, df.index[bad]))
    if declared:
        empty = [c for c in declared if c not in (seen or {DEFAULT_CONDITION})]
        _fire(ds, "condition_without_data", len(empty),
              f"{len(empty)} declared condition(s) have no observation", empty[:10])


def _enforce(ds: Dataset) -> None:
    """Apply the strictness: "strict" raises on an error-level finding, "lenient" drops the rows it names."""
    from phoskintime.networkmodel.data.io import InputError, logger

    errors = ds.report.errors
    if ds.spec.strictness == "strict" and errors:
        lines = "; ".join(f"{f.rule} ({f.count}): {f.detail}" for f in errors)
        raise InputError(f"input_strictness = 'strict': {len(errors)} input rule(s) of level error fired: {lines}. "
                         "Fix the inputs, or use input_strictness = 'lenient' to drop and count the offending rows. "
                         "See DATA_SCHEMA.md.")
    if ds.spec.strictness == "lenient":
        for f in errors:
            if f.rows is None or not BY_ID[f.rule].drops:
                continue
            name, index = f.rows
            df = getattr(ds, name)
            keep = df.index.difference(pd.Index(index))
            f.dropped = int(len(df) - len(keep))
            setattr(ds, name, df.loc[keep].reset_index(drop=True))
        total = sum(f.dropped for f in ds.report.findings)
        if total:
            logger.warning("[Data] input_strictness = 'lenient': %d observation row(s) dropped by the input rules "
                           "(%s)", total, {f.rule: f.dropped for f in ds.report.findings if f.dropped})
    for f in ds.report.warnings:
        logger.warning("[Data] %s: %s", f.rule, f.detail)


# --------------------------------------------------------------------------------------------------------------------
# the dataset manifest
# --------------------------------------------------------------------------------------------------------------------
def _file_record(role: str, path) -> dict | None:
    """One file of the manifest: its path, size, sha256 and adapter (None when the input is absent)."""
    from phoskintime.networkmodel.data.io import _is_missing_input_path

    if _is_missing_input_path(path):
        return None
    p = Path(str(path)).expanduser()
    if not p.is_file():
        return None
    from phoskintime.common.external_results import bundle_contract_for

    kind, reference = VALUE_KIND.get(role, (None, None))
    adapter = ADAPTERS.get(role)
    if role in ("kinopt", "tfopt") and bundle_contract_for(path) is not None:
        adapter = f"{role}_bundle"  # a run bundle, not the result workbook
    return {"role": role, "path": str(path), "resolved_path": str(p.resolve()), "bytes": int(p.stat().st_size),
            "sha256": file_sha256(p), "adapter": adapter, "value_kind": kind, "reference": reference}


def tool_records(provenance) -> dict:
    """{tool: {status, sha256, version, doi}} from the provenance of a load (KinOpt, TFOpt, CollecTRI).

    The version is the workbook's "Metadata" sheet entry (``version`` or ``tool_version``) when it has one, or the
    version a run bundle's manifest records (``phoskintime.common.external_results`` reads both); None otherwise.

    Args:
        provenance (Iterable[dict]): ``EXTERNAL_RESULTS_PROVENANCE`` or ``Dataset.provenance``.

    Returns:
        dict: One record per tool.
    """
    out: dict[str, dict] = {}
    for rec in provenance or ():
        tool = str(rec.get("tool"))
        meta = rec.get("metadata") or {}
        version = next((meta[k] for k in ("version", "tool_version", f"{tool.lower()}_version") if k in meta), None)
        out[tool] = {"status": rec.get("status"), "sha256": rec.get("sha256"), "version": version,
                     "doi": TOOL_DOI.get(tool)}
    return out


def dataset_manifest(spec: DatasetSpec, *, provenance=None) -> dict:
    """The manifest of one input set: every file with its sha256 and adapter, the wide files' time grids, the
    scaling method, the ingestion options and the external tools.

    The manifest holds nothing that changes between two reads of the same files (no timestamp, no version of
    PhosKinTime), so ``manifest_sha256`` identifies the input set itself.

    Args:
        spec (DatasetSpec): The input set.
        provenance (Iterable[dict] | None): The provenance records of a load, for the tool versions.

    Returns:
        dict: The manifest.
    """
    files = {}
    for role in ADAPTERS:
        if role == "collectri" and spec.option("tf_sign_source", "beta") != "network":
            continue  # the CollecTRI file is only read for tf_sign_source = "network"
        rec = _file_record(role, getattr(spec, role, None))
        if rec is not None:
            files[role] = rec
    return {"schema": SCHEMA,
            "files": files,
            "time_grids": {k: [float(t) for t in v] for k, v in sorted(dict(spec.time_points).items())},
            "scaling_method": str(spec.scaling_method),
            "options": {k: spec.options[k] for k in sorted(spec.options)},
            "tools": tool_records(provenance)}


def manifest_identity(manifest: Mapping[str, Any]) -> dict:
    """What a manifest says about the input set itself: each file's role and sha256, the time grids, the scaling
    method and the ingestion options -- not where the files are and not the tools' versions.

    Args:
        manifest (Mapping[str, Any]): A manifest from ``dataset_manifest``.

    Returns:
        dict: The identity projection ``manifest_sha256`` hashes.
    """
    files = manifest.get("files") or {}
    return {"schema": manifest.get("schema"),
            "files": {role: (rec or {}).get("sha256") for role, rec in sorted(files.items())},
            "time_grids": {k: [float(t) for t in v] for k, v in sorted((manifest.get("time_grids") or {}).items())},
            "scaling_method": manifest.get("scaling_method"),
            "options": dict(sorted((manifest.get("options") or {}).items()))}


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """SHA-256 of a manifest's identity (``manifest_identity``): the hash a run records.

    Two manifests of the same files, grids and options have the same hash wherever the files are, so the hash
    compares input sets between machines and runs; it changes as soon as any input file changes.

    Args:
        manifest (Mapping[str, Any]): A manifest from ``dataset_manifest``.

    Returns:
        str: The hex digest.
    """
    import hashlib

    blob = json.dumps(manifest_identity(manifest), sort_keys=True, separators=(",", ":"),
                      default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def write_manifest(path, manifest: Mapping[str, Any]) -> Path:
    """Write a manifest as JSON (the folder is created).

    Args:
        path (str | Path): Where to write it.
        manifest (Mapping[str, Any]): The manifest.

    Returns:
        Path: The file written.
    """
    p = Path(str(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return p


def spec_from_manifest(path, *, options=None, strictness: str = "strict", verify: bool = True) -> DatasetSpec:
    """The input set a manifest names, as a ``DatasetSpec``.

    A relative path in a manifest resolves against the manifest's own folder (not the working directory, N37), so a
    manifest and its files can be moved together.

    Args:
        path (str | Path): The manifest file.
        options (Mapping[str, Any] | None): Ingestion options overriding the manifest's.
        strictness (str): "strict" or "lenient" ("legacy" for the rebuild of a run made with v0.7.1 or earlier).
        verify (bool): Check every file's sha256 against the manifest.

    Returns:
        DatasetSpec: The spec, with ``manifest_path`` and ``manifest_sha256`` set.

    Raises:
        InputError: If the manifest is not of this schema, a file is missing, or a sha256 differs.
    """
    from phoskintime.networkmodel.data.io import InputError

    p = Path(str(path)).expanduser()
    manifest = json.loads(p.read_text(encoding="utf-8"))
    if str(manifest.get("schema")) != SCHEMA:
        raise InputError(f"{p}: not a PhosKinTime dataset manifest (schema {manifest.get('schema')!r}, "
                         f"expected {SCHEMA!r}).")
    paths = {}
    for role, rec in (manifest.get("files") or {}).items():
        given = Path(str(rec["path"]))
        candidates = [given] if given.is_absolute() else [p.parent / given]
        if rec.get("resolved_path"):
            candidates.append(Path(str(rec["resolved_path"])))
        f = next((c for c in candidates if c.is_file()), candidates[0])
        if not f.is_file():
            raise InputError(f"{p}: the manifest's {role} file is missing: {', '.join(str(c) for c in candidates)}")
        if verify and rec.get("sha256") and file_sha256(f) != rec["sha256"]:
            raise InputError(f"{p}: the {role} file {f} has changed since the manifest was written (sha256 differs).")
        paths[role] = str(f)
    missing = [r for r in ("kinase_net", "tf_net", "ms") if r not in paths]
    if missing:
        raise InputError(f"{p}: the manifest has no {', '.join(missing)} file.")
    return DatasetSpec(**{r: paths.get(r) for r in ADAPTERS},
                       time_points={k: tuple(float(t) for t in v)
                                    for k, v in (manifest.get("time_grids") or {}).items()},
                       scaling_method=str(manifest.get("scaling_method") or ""),
                       options={**(manifest.get("options") or {}), **(options or {})},
                       strictness=strictness, manifest_path=str(p), manifest_sha256=manifest_sha256(manifest))


def write_input_records(run_dir, dataset: Dataset) -> dict:
    """Write a run's input records -- ``inputs/dataset_manifest.json`` and ``inputs/validation_report.json`` -- and
    return the pointer for ``metadata.json`` ``inputs``.

    The folder is created only here, when both files are written (a run leaves no empty folder behind).

    Args:
        run_dir (str | Path): The run directory.
        dataset (Dataset): The loaded input set.

    Returns:
        dict: ``{"dataset_manifest": ..., "dataset_manifest_sha256": ..., "validation_report": ..., "strictness":
        ..., "rules_fired": {...}}`` -- the manifest hash is what identifies the input set of the run.
    """
    manifest = dataset.manifest()
    folder = Path(str(run_dir)) / "inputs"
    write_manifest(folder / "dataset_manifest.json", manifest)
    (folder / "validation_report.json").write_text(
        json.dumps(dataset.report.to_dict(), indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return {"dataset_manifest": "inputs/dataset_manifest.json",
            "dataset_manifest_sha256": manifest_sha256(manifest),
            "dataset_manifest_source": dataset.spec.manifest_path,
            "validation_report": "inputs/validation_report.json",
            "strictness": dataset.spec.strictness,
            "rules_fired": dataset.report.counts()}
