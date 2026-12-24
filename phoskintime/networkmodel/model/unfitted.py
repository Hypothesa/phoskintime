"""A model built without data (owner decision 4, mechanism v2 step 6): mechanism file + network + parameter values.

Data are never required to compile or simulate a model. ``build`` makes the model's System and its SBML model from

- a mechanism file whose kinase drive is a prescribed input (``[[inputs]] id = "kinase_drive"`` of kind ``expr``,
  ``table`` or ``pchip``: ``model.inputs``), not the data's;
- the kinase-site edges with their weights (``protein``, ``psite``, ``kinase``, ``alpha``) and, optionally, the TF
  edges (``tf``, ``target``, ``alpha``, optional ``sign``), each edge set with a ``source`` (``literature``,
  ``uniform``, ``user``);
- a value for every parameter group of the mechanism's parameter table (``model.parameter_table``): one number for
  the whole group, a list in entity order, or a table ``{entity = value}``; each group with its provenance, one
  label (or a table ``{label = ..., reference = ..., ...}``: ``model.provenance``) for the group, a list in entity
  order, or a table ``{entity = label}`` (``PROVENANCE``: from_tool, from_run, literature, estimate, placeholder). A
  missing group or entity is an error, unless the values are drawn from the prior (``draw``): then every group
  without a value is drawn from its prior (the priors file's, or the mechanism file's own), truncated to its bounds
  without data, with the label ``prior_draw``, which a file cannot give (owner decision Q7, 2026-12-19).

The initial state is ``model_defaults`` (mRNA and the unmodified form 1, every other form 0.01: ``System.data_y0``) or
``steady_state`` (the rest point under the input's value at its first time, on the SBML model).

What needs data is not here and refuses a model without it (``fit.problem.NoDataError``): the fit, profiles,
posterior, empirical Bayes, identifiability labels and goodness of fit.

``Unfitted.write`` gives the folder the files ``phoskintime bundle create`` reads (schema 1.3: ``fitted: false``, no
observations, the inputs and the value provenance in the manifest, the PEtab problem under ``petab/``):
``model_trajectories.csv`` (the predictions, no observed values), ``parameter_status.csv``, ``metadata.json``,
``config_resolved.yaml`` and ``problem/petab_v1`` (the SBML model, the parameter table with the given values and
``estimate`` 0, one condition, the observables of the series, an empty measurement table).

Entry points: ``build``, ``read_parameters`` (a parameter-values TOML file), ``Unfitted.write``.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.model.provenance import FILE, counts, frame, row
#: the labels a parameter-values file can give (model.provenance; prior_draw only comes from ``draw``:
#: phoskintime build --draw-from-prior)
from phoskintime.networkmodel.model.provenance import GIVEN as PROVENANCE

EDGE_SOURCES = ("literature", "uniform", "user")
INITIAL_STATES = ("model_defaults", "steady_state")
MANIFEST_FORMAT = "phoskintime.unfitted/1"


class UnfittedError(ValueError):
    """A data-free model that cannot be built (the message names what is missing)."""


@dataclass
class Unfitted:
    """A model built without data: its System, export plan, parameter values and records."""

    sys: object
    plan: object
    parameters: dict
    provenance: dict
    edges: dict
    mechanism: object
    initial_state: str
    manifest: dict = field(default_factory=dict)

    def write(self, out, times=None) -> Path:
        """Write ``model.xml`` (SBML, validated), ``parameters.tsv``, ``manifest.json`` and the bundle's files.

        Args:
            out: The model folder.
            times: Times of ``model_trajectories.csv`` (min; default: 0 and the input's grid).

        Returns:
            Path: The SBML file.

        Raises:
            UnfittedError: The written SBML model has errors.
        """
        from phoskintime.networkmodel.exchange import sbml_model as sm
        from phoskintime.networkmodel.model.parameter_table import ParameterTable

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        _redirect_logs(out)
        xml = out / "model.xml"
        res = sm.write_sbml(self.plan, self.sys, xml)
        if res["errors"]:
            raise UnfittedError(f"the SBML model has {res['errors']} errors: {res['messages']}")
        from phoskintime.networkmodel.exchange.sbml import write_form_table

        write_form_table(self.plan, out)  # generated forms only: forms.tsv (bundle schema 1.4, the table forms)
        rows = parameter_rows(self)
        rows.to_csv(out / "parameters.tsv", sep="\t", index=False)
        table = ParameterTable.of(self.mechanism)
        frame(_rows(table, self.sys.idx, self.provenance)).to_csv(out / FILE, index=False)
        _bundle_files(self, out, xml, rows, times)
        man = dict(self.manifest)
        man["files"] = {"sbml": {"path": xml.name, "sha256": hashlib.sha256(xml.read_bytes()).hexdigest()},
                        "parameters": {"path": "parameters.tsv"}}
        (out / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return xml


def _redirect_logs(log_dir) -> None:
    """Send the model layer's file logs (set up at import for the run's output folder) to ``log_dir``, or, without
    one, to this process's temporary folder: a model without data has no run output folder."""
    import tempfile

    from phoskintime.config.logconf import redirect_file_logs
    from phoskintime.networkmodel.run.config import RESULTS_DIR

    target = Path(log_dir) if log_dir is not None else Path(tempfile.gettempdir()) / "phoskintime-unfitted-logs"
    redirect_file_logs(target, [RESULTS_DIR])


def _edges(df, cols, what: str, source: str) -> pd.DataFrame:
    if df is None:
        return None
    df = pd.read_csv(df) if isinstance(df, (str, Path)) else pd.DataFrame(df).copy()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise UnfittedError(f"{what}: missing column(s) {missing}; needs {list(cols)} (alpha: the edge weight)")
    if df[list(cols)].isna().any().any():
        raise UnfittedError(f"{what}: empty cells in {list(cols)} (a missing weight is an error, never 1)")
    if source not in EDGE_SOURCES:
        raise UnfittedError(f"{what}: source must be one of {list(EDGE_SOURCES)}, got {source!r}")
    for c in cols:
        if c != "alpha":
            df[c] = df[c].astype(str).str.strip()
    df["alpha"] = df["alpha"].astype(float)
    if not np.isfinite(df["alpha"].to_numpy()).all():
        raise UnfittedError(f"{what}: non-finite weights")
    return df


def _labels(g, ents, p) -> list[dict]:
    """The provenance of each of a group's entities (``model.provenance.entry``): one label or table for the group, a
    list in entity order, or a table {entity = label or table}."""
    from phoskintime.networkmodel.model.provenance import ProvenanceError, entry

    def one(v, what):
        try:
            return entry(v, f"provenance of {what}")
        except ProvenanceError as err:
            raise UnfittedError(str(err)) from None

    if isinstance(p, dict) and "label" not in p:
        missing = [e for e in ents if e not in p]
        if missing:
            raise UnfittedError(f"provenance of {g.id!r}: no label for {missing[:10]}")
        return [one(p[e], f"{g.id}[{e}]") for e in ents]
    if isinstance(p, (list, tuple)):
        if len(p) != len(ents):
            raise UnfittedError(f"provenance of {g.id!r}: {len(p)} labels for {len(ents)} parameters")
        return [one(x, f"{g.id}[{e}]") for x, e in zip(p, ents)]
    e = one(p, repr(g.id))
    return [dict(e) for _ in ents]


def _values(table, idx, parameters: dict, provenance: dict, drawn=None) -> tuple[dict, dict]:
    """The physical value of every group (System defaults) and its provenance (group -> one entry per entity,
    ``model.provenance``), from ``parameters``; ``drawn``: group -> the entries of its draw (``draw_from_prior``)."""
    drawn = drawn or {}
    out, prov = {}, {}
    for g in table.groups:
        if getattr(g, "where", "") == "no_kinase" and not table.entities(g, idx):  # N32: no flagged site, no value
            out[g.id], prov[g.id] = np.zeros(0), []
            continue
        if g.id not in parameters:
            raise UnfittedError(f"no value for parameter group {g.id!r} ({g.label}); give every group of "
                                f"{table.ids} (a number, a list in entity order or a table by entity), or draw the "
                                "missing ones from the prior (phoskintime build --draw-from-prior)")
        # a global group without a structural effect here (V73 (2): tf_scale without a TF edge) has no parameter but
        # keeps its value as a constant of the model
        names = table.names_of(g, idx) or ([g.id] if g.per == "global" else [])
        ents = [e if not isinstance(e, tuple) else f"{e[0]}_{e[1]}" for e in table.entities(g, idx)]
        p = drawn[g.id] if g.id in drawn else _labels(g, ents, provenance.get(g.id))
        v = parameters[g.id]
        if isinstance(v, dict):
            missing = [e for e in ents if e not in v]
            if missing:
                raise UnfittedError(f"{g.id}: no value for {missing[:10]} (a missing value is an error)")
            arr = np.asarray([float(v[e]) for e in ents])
        elif isinstance(v, (list, tuple, np.ndarray)):
            arr = np.asarray(v, dtype=float)
            if arr.size != len(names):
                raise UnfittedError(f"{g.id}: {arr.size} values for {len(names)} parameters ({names[:5]} ...)")
        else:
            arr = np.full(len(names), float(v))
        if not np.isfinite(arr).all():
            raise UnfittedError(f"{g.id}: non-finite values")
        out[g.id] = float(arr[0]) if g.per == "global" else arr
        prov[g.id] = p
    return out, prov


@dataclass(frozen=True)
class Draw:
    """Draw the groups without a value from their prior (``phoskintime build --draw-from-prior``).

    Attributes:
        seed (int): The seed of the draw (numpy default_rng); recorded in the manifest.
        priors (str | Path | None): The priors file of the shipped groups (default: ``configs/priors_lognormal.toml``);
            a file's own groups use the mechanism file's prior.
        time_points (dict | None): The planned observation grids ``protein``, ``rna``, ``phospho`` (minutes) that
            set the rate bounds the draw is truncated to (``utils.design_rate_bounds``); default: the selected
            config's ``[networkmodel.timepoints]``. Recorded in the manifest.
    """
    seed: int
    priors: object = None
    time_points: dict | None = None


#: the most tries of the truncation to the bounds per parameter
DRAW_TRIES = 10_000


def _draw_grids(time_points) -> dict:
    """The observation grids of a draw's rate bounds: ``time_points`` as given, else the selected config's; a grid
    with fewer than two distinct points is refused by name (P-24: a model without data has no grids of its own)."""
    if time_points is None:
        from phoskintime.networkmodel.run.config import TIME_POINTS_PHOSPHO, TIME_POINTS_PROTEIN, TIME_POINTS_RNA

        time_points, where = ({"protein": TIME_POINTS_PROTEIN, "rna": TIME_POINTS_RNA, "phospho": TIME_POINTS_PHOSPHO},
                              "the selected config's [networkmodel.timepoints]")
    else:
        where = "time_points"
    missing = sorted(set(("protein", "rna", "phospho")) - set(time_points))
    if missing:
        raise UnfittedError(f"--draw-from-prior: time_points has no grid {missing}; give protein, rna and phospho "
                            "(minutes)")
    short = [k for k in ("protein", "rna", "phospho") if len({float(t) for t in time_points[k]}) < 2]
    if short:
        raise UnfittedError(f"--draw-from-prior: the rate bounds of the draw come from the planned observation grids, "
                            f"and {where} has fewer than two distinct points in {short}. Give the grids (minutes): "
                            "build_model(..., time_points={'protein': [...], 'rna': [...], 'phospho': [...]}), "
                            "phoskintime build --time-points protein=0,10,60 --time-points rna=... --time-points "
                            "phospho=..., or [networkmodel.timepoints] in a config selected for the build (not a "
                            "study's config.toml, whose grids come from its data)")
    return {k: [float(t) for t in time_points[k]] for k in ("protein", "rna", "phospho")}


def draw_from_prior(table, mech, idx, tf_mat, groups, draw: Draw) -> tuple[dict, dict, dict]:
    """Values for ``groups`` drawn from their prior, truncated to their bounds without data (rejection): (group ->
    values in entity order, group -> their provenance entries (prior_draw: seed, prior, draw_index), the record:
    seed, priors file and its sha256, per group the family, centre, width, scale, bounds).

    The prior is resolved as the fit resolves it (``fit.priors.resolve``: "design_geomean" and "design_range/4" from
    the bounds); without data the bounds are the groups' ``bounds_without_data`` (``model.bound_rules``, the run
    config's observation grids for the rate bounds). Families: lognormal and hierarchical_lognormal (ln x normal),
    normal (on its scale), halfnormal, flat (log-uniform on positive bounds, else uniform).

    Args:
        table: The model's ``model.parameter_table.ParameterTable``.
        mech: The ``model.mechanism.Mechanism`` (its own priors and bound rules).
        idx: The network's ``model.network.Index``.
        tf_mat: The TF matrix (for the bound rules).
        groups (Iterable[str]): The groups to draw.
        draw (Draw): The seed and priors file.

    Returns:
        tuple[dict, dict, dict]: Values per group, provenance entries per group, and the draw's record.

    Raises:
        UnfittedError: A priors file with a ``[[laplacian]]`` term, or no draw inside the bounds in ``DRAW_TRIES``.
    """
    from phoskintime.networkmodel.fit import priors as P
    from phoskintime.networkmodel.model import bound_rules as br
    from phoskintime.networkmodel.model.mechanism import bound_rules_of

    path = Path(draw.priors) if draw.priors else P.default_prior_file()  # a clone or a wheel (P-26)
    spec = P.with_declared(P.load_spec(path), mech,
                           present={g.id for g in table.groups if g.id in groups and table.names_of(g, idx)})
    grids = _draw_grids(draw.time_points)
    q = br.quantities(idx, tf_mat=tf_mat, time_points=grids, has_data=False)
    bounds, _ = br.evaluate(bound_rules_of(mech), q)
    names, lower, upper, owner = [], [], [], []
    for g in table.groups:
        if g.id in groups:
            n = table.names_of(g, idx)
            lo, hi = bounds[g.id]
            names += n
            lower += [float(lo)] * len(n)
            upper += [float(hi)] * len(n)
            owner += [g.id] * len(n)
    if spec.get("laplacian"):
        raise UnfittedError(f"{path}: --draw-from-prior draws every parameter independently; the priors file's "
                            "[[laplacian]] term correlates them, so the draw would not be from this prior. Remove "
                            "the [[laplacian]] entries for the draw (or give the values)")
    # the strength of the prior term is not part of a draw (only family, centre and width are): any weight will do
    prior = P.resolve(spec, names, np.asarray(lower), np.asarray(upper), spec_path=path, pseudo_observation_weight=1.0,
                      regularization_lambda=1.0)
    rng = np.random.default_rng(int(draw.seed))
    out = {g: [] for g in groups}
    labels = {g: [] for g in groups}
    record = {"seed": int(draw.seed), "priors": str(path),
              "priors_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "time_points": {k: [float(t) for t in v] for k, v in grids.items()}, "groups": {}}
    for k, (row, gid, lo, hi) in enumerate(zip(prior.rows, owner, lower, upper)):
        fam, c, w = row["family"], float(row.get("center") or np.nan), float(row.get("width") or np.nan)
        scale = row.get("scale") or ("log" if "lognormal" in fam else "linear")

        def one():
            if fam == "flat":
                return float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if lo > 0 else float(rng.uniform(lo, hi))
            if fam == "halfnormal":
                return float(abs(rng.normal(0.0, w)))
            if scale == "log":
                return float(np.exp(rng.normal(np.log(c), w)))
            return float(rng.normal(c, w))

        for _ in range(DRAW_TRIES):
            v = one()
            if lo <= v <= hi:
                break
        else:
            raise UnfittedError(f"{row['parameter']}: no draw of its prior ({fam}, centre {c:g}, width {w:g}) inside "
                                f"its bounds [{lo:g}, {hi:g}] in {DRAW_TRIES} tries")
        out[gid].append(v)
        labels[gid].append({"provenance": "prior_draw", "seed": int(draw.seed), "draw_index": k,
                            "prior": f"{fam}(center={c:.6g}, width={w:.6g}, scale={scale}) truncated to "
                                     f"[{lo:.6g}, {hi:.6g}] ({path.name}, sha256 {record['priors_sha256'][:12]})"})
        record["groups"].setdefault(gid, {"family": fam, "center": c, "width": w, "scale": scale,
                                          "lower": lo, "upper": hi})
    return out, labels, record


def build(mechanism, kinase_edges, tf_edges=None, *, parameters: dict, provenance: dict,
          kinase_source: str = "user", tf_source: str = "user", initial_state: str = "model_defaults",
          log_dir=None, draw: Draw | None = None) -> Unfitted:
    """Build a model without data (see the module docstring).

    Args:
        mechanism: A Mechanism or a mechanism file with a prescribed ``kinase_drive`` input.
        kinase_edges: DataFrame or CSV path (``protein``, ``psite``, ``kinase``, ``alpha``).
        tf_edges: DataFrame or CSV path (``tf``, ``target``, ``alpha``, optional ``sign``) or None.
        parameters (dict): group -> number | list | {entity: value} (every group of the parameter table).
        provenance (dict): group -> ``literature`` | ``user`` | ``from_tool``, one label or per entity.
        kinase_source, tf_source (str): Where the edge weights come from (``EDGE_SOURCES``).
        initial_state (str): ``model_defaults`` or ``steady_state``.
        log_dir: Where the file logs go (default: the model folder given to ``write``; until then, none are written
            to the configured run output folder).
        draw (Draw | None): Draw the groups without a value from their prior (label ``prior_draw``).

    Returns:
        Unfitted: The model (``write`` puts its SBML model and records in a folder).

    Raises:
        UnfittedError: A missing input, edge weight, parameter value or provenance, or a drive that reads data.
    """
    from phoskintime.networkmodel.exchange.sbml import make_plan
    from phoskintime.networkmodel.model import mechanism as _m
    from phoskintime.networkmodel.model.build_matrix import build_tf_matrix, build_W_parallel
    from phoskintime.networkmodel.model.inputs import record
    from phoskintime.networkmodel.model.network import Index, System
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    _redirect_logs(log_dir)
    mech = mechanism if isinstance(mechanism, _m.Mechanism) else _m.load(mechanism)
    from phoskintime.networkmodel.model.edges import estimated as _estimated_sets

    if _estimated_sets(mech):  # λ option 4 fits weights against data: no fit here
        raise UnfittedError(f"{mech.path}: the edge set(s) {[s.id for s in _estimated_sets(mech)]} fit their weights "
                            "(weights = \"dirichlet\", λ option 4); a model without data takes given weights")
    drive = mech.inputs.get("kinase_drive")
    from phoskintime.networkmodel.model.inputs import FROM_DATA

    if drive is None or drive.kind in FROM_DATA:
        raise UnfittedError(f"{mech.path}: the kinase drive reads data (no [[inputs]] kinase_drive of kind expr, "
                            "table or pchip); a model without data needs a prescribed input")
    if initial_state not in INITIAL_STATES:
        raise UnfittedError(f"initial_state must be one of {list(INITIAL_STATES)}, got {initial_state!r}")
    df_kin = _edges(kinase_edges, ("protein", "psite", "kinase", "alpha"), "kinase edges", kinase_source)
    df_tf = _edges(tf_edges, ("tf", "target", "alpha"), "TF edges", tf_source) if tf_edges is not None else None
    if df_kin.empty:
        raise UnfittedError("kinase edges: no edges")
    idx = Index(df_kin, tf_interactions=df_tf, forms=mech.forms)
    from phoskintime.networkmodel.model.observables import Observables

    idx.observables = Observables.of(mech)
    from phoskintime.networkmodel.model.network import KinaseDataError, KinaseInput

    try:  # no data: every kinase must be driven by the input
        kin = KinaseInput(idx.kinases, pd.DataFrame(columns=["protein", "time", "fc"]),
                          grid=np.asarray(drive.grid, dtype=float), inputs=drive)
    except KinaseDataError as e:
        raise UnfittedError(str(e)) from None
    W = build_W_parallel(df_kin, idx, n_cores=1)
    tf_mat = build_tf_matrix(df_tf if df_tf is not None else pd.DataFrame(columns=["tf", "target", "alpha"]), idx)
    tf_deg = np.asarray(np.abs(tf_mat).sum(axis=1)).ravel().astype(np.float64)
    tf_deg[tf_deg < 1e-12] = 1.0
    table = ParameterTable.of(mech)
    drawn, drawn_labels, draw_record = {}, {}, None
    if draw is not None:
        missing = [g.id for g in table.groups if g.id not in parameters]
        if missing:
            drawn, drawn_labels, draw_record = draw_from_prior(table, mech, idx, tf_mat, missing, draw)
    values, prov = _values(table, idx, {**parameters, **drawn}, provenance, drawn=drawn_labels)
    sys = System(idx, W, tf_mat, kin, values, tf_deg)
    sys.mechanism = mech
    sys.ic_policy = "steady_state_all" if initial_state == "steady_state" else "data"  # "data" without data: defaults
    code = mech.model_code if mech.model_code is not None else 0
    plan = make_plan(sys, values, model_code=code, mechanism=mech)
    edges = {"kinase": {"n": int(len(df_kin)), "source": kinase_source},
             "tf": {"n": int(0 if df_tf is None else len(df_tf)), "source": tf_source}}
    manifest = {
        "format": MANIFEST_FORMAT, "fitted": False, "observations": 0,
        "mechanism": {"name": mech.name, "family": mech.family, "forms": mech.forms.sets,
                      "path": str(mech.path), "sha256": mech.sha256},
        "inputs": [record(i) for i in mech.inputs.values()],
        "edges": edges, "initial_state": initial_state,
        "parameters": {"provenance": counts(_rows(table, idx, prov)), "table": FILE,
                       **({"draw": draw_record} if draw_record else {})},
        "not_available": ["fit", "profiles", "posterior", "empirical_bayes", "identifiability", "goodness_of_fit"],
    }
    return Unfitted(sys=sys, plan=plan, parameters=values, provenance=prov, edges=edges, mechanism=mech,
                    initial_state=initial_state, manifest=manifest)


def _rows(table, idx, prov) -> list[dict]:
    """One row per parameter (``model.provenance.COLUMNS``)."""
    return [row(n, g.id, e) for g in table.groups for n, e in zip(table.names_of(g, idx), prov[g.id])]


def series(model: Unfitted, times) -> pd.DataFrame:
    """The model's predictions at ``times`` in the run's layout (``model_trajectories.csv``): mRNA, total protein and
    each site (the forms that carry it, as ``exchange.petab.series_formula``) as fold changes over their value at
    the first time, floored as PhosKinTime's fold change; ``fc_obs`` empty (no data).

    Args:
        model (Unfitted): The model.
        times (array-like): Times (min); sorted and made unique.

    Returns:
        pandas.DataFrame: One row per series and time.
    """
    from phoskintime.networkmodel.data.baselines import FC_FLOOR
    from phoskintime.networkmodel.run import config as _run_config
    from phoskintime.networkmodel.sim.simulate_sbml import simulate

    _rc = _run_config.of(model.sys)  # the System's own config (issue #115)
    ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL = _rc.ODE_ABS_TOL, _rc.ODE_MAX_STEPS, _rc.ODE_REL_TOL

    idx, forms = model.sys.idx, model.mechanism.forms
    idx.observables.require_plain("a model without data (its series are plain fold changes)")
    t = np.unique(np.asarray(times, dtype=float))
    Y = np.asarray(simulate(model.sys, t, rtol=ODE_REL_TOL, atol=ODE_ABS_TOL, max_steps=ODE_MAX_STEPS))
    if Y.shape[0] != t.size:  # (state, time) -> (time, state)
        Y = Y.T
    rows = []

    def add(kind, protein, psite, x):
        fc = np.maximum(x, FC_FLOOR) / max(float(x[0]), FC_FLOOR)
        rows.extend({"type": kind, "protein": protein, "psite": psite, "time": float(ti), "fc_obs": np.nan,
                     "fc_pred": float(v)} for ti, v in zip(t, fc))

    from phoskintime.networkmodel.model.observables import table_for

    from phoskintime.networkmodel.model.templates import layer_view

    Yp, Ypho = layer_view(Y, idx, "protein"), layer_view(Y, idx, "phospho")  # model.templates: copies, complexes
    for p, gene in enumerate(idx.proteins):
        off, ns = int(idx.offset_y[p]), len(idx.sites[p])
        table = table_for(idx, p)  # a generated form table (None: a shipped set)
        obs = idx.observables  # model.observables: the states each layer sums (a layer it lacks is not observed)
        if obs.observed("mrna"):
            add("RNA", gene, np.nan, Y[:, off])
        if obs.observed("protein"):
            add("Protein", gene, np.nan,
                Yp[:, [off + 1 + k for k in obs.form_positions("protein", forms, ns, table=table)]].sum(axis=1))
        for s, site in enumerate(idx.sites[p] if obs.observed("phospho") else ()):
            ks = [off + 1 + k for k in obs.form_positions("phospho", forms, ns, s, table=table)]
            add("Phosphorylation", gene, site, Ypho[:, ks].sum(axis=1))
    return pd.DataFrame(rows)


def _bundle_files(model: Unfitted, out: Path, xml: Path, rows: pd.DataFrame, times) -> None:
    """The files ``phoskintime bundle create`` reads, for a model without data (see the module docstring)."""
    from datetime import datetime, timezone

    import phoskintime
    from phoskintime.common.results import code_provenance

    drive = model.mechanism.inputs["kinase_drive"]
    t = np.asarray(times if times is not None else np.r_[0.0, np.asarray(drive.grid, float)], dtype=float)
    series(model, t).to_csv(out / "model_trajectories.csv", index=False)
    pd.DataFrame({"parameter": rows["parameter"], "group": rows["group"], "value": rows["value"],
                  "lower": np.nan, "upper": np.nan, "status": "given",
                  "provenance": rows["provenance"]}).to_csv(out / "parameter_status.csv", index=False)
    prov = code_provenance()
    policy = "steady_state_all" if model.initial_state == "steady_state" else "model_defaults"
    meta = {"workflow": "networkmodel.unfitted", "fitted": False,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "package_version": phoskintime.__version__, "git_commit": prov.get("git_commit"),
            "code": {k: prov.get(k) for k in ("git_commit", "git_dirty", "code_fingerprint")},
            "effective_settings": {"model": model.mechanism.family or model.mechanism.name,
                                   "model_code": model.mechanism.model_code, "initial_condition_policy": policy,
                                   "options": {}},
            "value_provenance": model.manifest["parameters"]["provenance"],
            "model_inputs": model.manifest["inputs"], "edges": model.edges, "inputs": []}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "config_resolved.yaml").write_text(
        "# a model without data (phoskintime build): no config.toml, no fit\n"
        f"mechanism: {model.mechanism.path}\nmechanism_sha256: {model.mechanism.sha256}\n"
        f"initial_state: {model.initial_state}\n", encoding="utf-8")
    _petab(model, out / "problem" / "petab_v1", xml, rows)


def _petab(model: Unfitted, folder: Path, xml: Path, rows: pd.DataFrame) -> None:
    """A PEtab v1 problem without measurements: the model, the given values (``estimate`` 0), one condition, the
    observables of every series, an empty measurement table. It records the model; there is nothing to estimate."""
    import shutil

    from phoskintime.networkmodel.data.baselines import FC_FLOOR
    from phoskintime.networkmodel.exchange.petab import series_formula
    from phoskintime.networkmodel.exchange.sbml import num, sid

    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(xml, folder / "model.xml")
    pd.DataFrame({"parameterId": rows["sbml_id"], "parameterName": rows["parameter"], "parameterScale": "lin",
                  "lowerBound": rows["value"], "upperBound": rows["value"], "nominalValue": rows["value"],
                  "estimate": 0}).to_csv(folder / "parameters.tsv", sep="\t", index=False)
    pd.DataFrame({"conditionId": ["default"]}).to_csv(folder / "conditions.tsv", sep="\t", index=False)
    idx, y0 = model.sys.idx, model.sys.data_y0()
    obs = []
    for p in range(idx.N):
        series = [("mrna", 0), ("protein", 0)] + [("phospho", s) for s in range(len(idx.sites[p]))]
        for modality, s in [(m, s) for m, s in series if idx.observables.observed(m)]:
            if modality == "mrna":  # over the initial value, as series() (the fitted export's R4 is an event)
                gene, r0 = idx.proteins[p], float(y0[int(idx.offset_y[p])])
                oid = sid("obs_mrna", gene)
                formula = f"max({sid('R', gene)}, {num(FC_FLOOR)}) / {num(max(r0, FC_FLOOR))}"
            else:
                oid, formula = series_formula(model.plan, idx, y0, modality, p, s)
            obs.append({"observableId": oid, "observableFormula": formula, "noiseFormula": 1,
                        "observableTransformation": "lin", "noiseDistribution": "normal"})
    pd.DataFrame(obs).to_csv(folder / "observables.tsv", sep="\t", index=False)
    pd.DataFrame(columns=["observableId", "simulationConditionId", "measurement", "time"]).to_csv(
        folder / "measurements.tsv", sep="\t", index=False)
    (folder / "problem.yaml").write_text(
        "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- sbml_files: [model.xml]\n"
        "  condition_files: [conditions.tsv]\n  observable_files: [observables.tsv]\n"
        "  measurement_files: [measurements.tsv]\n", encoding="utf-8")


def parameter_rows(model: Unfitted) -> pd.DataFrame:
    """One row per parameter: name, group, entity, SBML id, unit, value, provenance.

    Args:
        model (Unfitted): The model.

    Returns:
        pandas.DataFrame: ``parameter``, ``group``, ``per``, ``protein``, ``psite``, ``kinase``, ``sbml_id``,
            ``unit``, ``value``, ``provenance`` (``parameters.tsv``).
    """
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    table = ParameterTable.of(model.mechanism)
    idx = model.sys.idx
    ids = table.sbml_ids(idx)
    rows = []
    for g in table.groups:
        vals = np.atleast_1d(np.asarray(model.parameters[g.id], dtype=float))
        for name, v, label in zip(table.names_of(g, idx), vals, model.provenance[g.id]):
            e = table.entity(name)
            rows.append({"parameter": name, "group": g.id, "per": g.per, "protein": e["protein"], "psite": e["psite"],
                         "kinase": e["kinase"], "sbml_id": ids[name], "unit": g.unit, "value": float(v),
                         "provenance": label["provenance"]})
    return pd.DataFrame(rows)


def read_parameters(path) -> tuple[dict, dict]:
    """A parameter-values TOML file: ``[values]`` group = number | list | {entity = value}, ``[provenance]`` group =
    label | list | {entity = label} (or one ``provenance = "<label>"`` for all).

    Args:
        path (str | Path): The TOML file.

    Returns:
        tuple[dict, dict]: (values, provenance) per group.
    """
    doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    values = dict(doc.get("values") or {})
    prov = doc.get("provenance")
    if isinstance(prov, str):
        prov = {g: prov for g in values}
    return values, dict(prov or {})
