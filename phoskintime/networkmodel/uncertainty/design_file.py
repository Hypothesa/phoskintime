"""Experiment design from a declared measurement plan, with or without data (V53; owner decision 2026-12-19).

A design file names what would be measured, when, and with what noise; ``score`` gives its Fisher information at one
parameter set (a local design, labelled as such) on the model's SBML simulation, with the Jacobian code of
``experiment_design.score_designs`` (``design_rows_function``, ``sensitivity_matrix.central_jacobian``: central
differences in ln θ).

The design file (TOML)::

    format = "phoskintime-design/1"
    observation_model = "log_fc_gaussian"   # required: the likelihood of the later fit (or "linear_fc_mse")
    measurements = "measurements.tsv"       # PEtab measurement table without the measurement column
    observables = "observables.tsv"         # PEtab observable table: the noise formula of each observable
    interest = ["c_k"]                      # optional: Ds-optimality on these groups or parameters
    baseline_noise = false                  # optional: also score with the shared baseline error (delta method)
    fixed = ["E_i"]                         # optional: groups or parameters not differentiated
    baseline_time = 0.0                     # optional, data-free only: the fold-change reference time
    conditions = "conditions.tsv"           # optional: several conditions, each with its perturbations

- ``measurements.tsv``: ``observableId``, ``simulationConditionId`` (one condition without a conditions table),
  ``time``, ``noiseParameters``
  ``"a;b"`` (σ = a + b·|y|; a > 0 and b >= 0, both required: relative noise alone breaks near zero) and optionally
  ``replicates`` (default 1: the row's Fisher information times n). petab 0.11's lint refuses null measurements, so
  the table has no ``measurement`` column (a table with one is refused).
- ``observables.tsv``: ``observableId``, ``observableTransformation`` (``log`` for log_fc_gaussian, ``lin`` for
  linear_fc_mse) and ``noiseFormula = noiseParameter1_<id> + noiseParameter2_<id> * abs(<id>)``, exactly. The ids are
  PhosKinTime's PEtab ids: ``obs_mrna_<gene>``, ``obs_protein_<gene>``, ``obs_phospho_<gene>_<site>``.
- The noise is on the observation model's scale: y is the fold change under linear_fc_mse and ln of it under
  log_fc_gaussian, so no delta-method conversion is made.
- Rows are independent and the reference value has no error by default: the likelihood the fit uses. With
  ``baseline_noise``, the rows of one observable also share the error of its reference value (σ₀ of a row at the
  reference time, else a + b·|y_ref|): Σ = diag(σ²/n) + σ₀² 1 1ᵀ per observable, scored next to the default.
- Parameters: the run's θ̂ (or θ_start), or a model without data's values. A parameter with neither a value nor a
  prior is an error unless the design fixes it. Fixed, derived (``initial = "..."``) and held parameters are not
  differentiated. Ds-optimality: log det of the Schur complement F_ii − F_in F_nn⁻¹ F_ni of the parameters of
  interest.
- No design file: a clear stop, nothing inferred.
- ``conditions.tsv`` (optional; no-hardcoding phase 5): one row per ``simulationConditionId`` of the measurements,
  with ``conditionId`` and optionally ``conditionName``, ``baseCondition`` and ``perturbation``. A condition is solved
  with the drive, initial state and declared perturbations of its base condition -- a condition of the run, by
  default the one of the same id, else the run's only condition -- plus its own ``perturbation`` cell, in the
  vocabulary of the input set's conditions table (``data.conditions.parse_perturbations``: ``inhibit:K@0.5``,
  ``knockdown:G@0.7``, ``set:D_i@G=0.3``, ``K->G_S_1``, ``tf:A->B``, ``pulse:K@30/60`` or JSON), applied as the fit
  applies a condition's (``data.conditions``): known changes, nothing fitted. The parameters are shared, so the rows
  of every condition are stacked into one Fisher information. A model without data has one base condition, its own.
  Without the table the design has one condition and is scored exactly as before.

Not here yet (the accepted second version): a robust criterion averaged over prior draws, and greedy selection from a
candidate grid within a budget.

Entry points: ``read`` and ``score`` (a ``fit.problem.Problem`` or a ``model.unfitted.Unfitted``).

References:
    - D-optimality: Kiefer J., Wolfowitz J. (1960) The equivalence of two extremum problems. Canadian Journal of
      Mathematics 12: 363–366. https://doi.org/10.4153/CJM-1960-030-4
    - Ds-optimality (log det of the Schur complement of the parameters of interest): Atkinson A.C., Donev A.N.,
      Tobias R.D. (2007) Optimum Experimental Designs, with SAS. Oxford University Press.
      https://doi.org/10.1093/oso/9780199296590.001.0001
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT = "phoskintime-design/1"
OBSERVATION_MODELS = {"log_fc_gaussian": "log", "linear_fc_mse": "lin"}
_KEYS = {"format", "observation_model", "measurements", "observables", "interest", "baseline_noise", "fixed",
         "baseline_time", "conditions"}
_CONDITION_COLUMNS = ("conditionId", "conditionName", "baseCondition", "perturbation")
_MODALITY = {"obs_mrna": "mrna", "obs_protein": "protein", "obs_phospho": "phospho"}


class DesignError(ValueError):
    """A design file that cannot be read or scored (the message names what is wrong)."""


@dataclass(frozen=True)
class Row:
    observable: str
    time: float
    a: float
    b: float
    replicates: int
    condition: str = ""


@dataclass
class Design:
    path: Path
    observation_model: str
    rows: list
    interest: list = field(default_factory=list)
    fixed: list = field(default_factory=list)
    baseline_noise: bool = False
    baseline_time: float | None = None
    #: condition id -> ``DesignCondition``; empty: one condition, the run's own (no conditions table)
    conditions: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DesignCondition:
    """One condition of a design's conditions table (``conditions.tsv``)."""

    id: str
    base: str | None = None
    perturbations: tuple = ()
    name: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", str(text))


def read(path) -> Design:
    """Read and check a design file (see the module docstring)."""
    if path is None:
        raise DesignError("no design file: a design needs a declared measurement plan (phoskintime-design/1); "
                          "nothing is inferred")
    path = Path(path)
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = sorted(set(doc) - _KEYS)
    if unknown:
        raise DesignError(f"{path}: unknown key(s) {unknown}; the keys are {sorted(_KEYS)}")
    if doc.get("format") != FORMAT:
        raise DesignError(f"{path}: format must be {FORMAT!r}, got {doc.get('format')!r}")
    om = doc.get("observation_model")
    if om not in OBSERVATION_MODELS:
        raise DesignError(f"{path}: observation_model must be one of {list(OBSERVATION_MODELS)} (the likelihood of "
                          f"the later fit), got {om!r}")
    for key in ("measurements", "observables"):
        if not doc.get(key):
            raise DesignError(f"{path}: {key} = \"<file>\" is required")
    base = path.parent
    obs = pd.read_csv(base / doc["observables"], sep="\t")
    for c in ("observableId", "observableTransformation", "noiseFormula"):
        if c not in obs:
            raise DesignError(f"{doc['observables']}: no column {c!r}")
    for r in obs.itertuples():
        oid = str(r.observableId)
        want = f"noiseParameter1_{oid}+noiseParameter2_{oid}*abs({oid})"
        if _norm(r.noiseFormula) != want:
            raise DesignError(f"{doc['observables']}: {oid}: noiseFormula must be noiseParameter1_{oid} + "
                              f"noiseParameter2_{oid} * abs({oid}) (σ = a + b·|y|), got {r.noiseFormula!r}")
        if str(r.observableTransformation) != OBSERVATION_MODELS[om]:
            raise DesignError(f"{doc['observables']}: {oid}: observableTransformation must be "
                              f"{OBSERVATION_MODELS[om]!r} under {om} (the noise is on the observation model's "
                              f"scale), got {r.observableTransformation!r}")
    known = set(map(str, obs["observableId"]))
    meas = pd.read_csv(base / doc["measurements"], sep="\t")
    if "measurement" in meas:
        raise DesignError(f"{doc['measurements']}: a design has no measurements; drop the measurement column "
                          "(petab lint refuses null measurements)")
    for c in ("observableId", "simulationConditionId", "time", "noiseParameters"):
        if c not in meas:
            raise DesignError(f"{doc['measurements']}: no column {c!r}")
    conditions = _read_conditions(base / doc["conditions"], doc["conditions"]) if doc.get("conditions") else {}
    if not conditions and meas["simulationConditionId"].nunique() > 1:
        raise DesignError(f"{doc['measurements']}: one simulation condition per design file without a conditions "
                          f"table (got {sorted(meas['simulationConditionId'].unique())}); declare them in "
                          "conditions = \"conditions.tsv\"")
    unknown_c = sorted(set(map(str, meas["simulationConditionId"])) - set(conditions)) if conditions else []
    if unknown_c:
        raise DesignError(f"{doc['measurements']}: simulationConditionId {unknown_c} not in {doc['conditions']}")
    rows = []
    for k, r in enumerate(meas.itertuples(), start=1):
        oid = str(r.observableId)
        if oid not in known:
            raise DesignError(f"{doc['measurements']} row {k}: observable {oid!r} is not in {doc['observables']}")
        parts = str(r.noiseParameters).split(";")
        try:
            a, b = (float(x) for x in parts)
        except ValueError:
            raise DesignError(f"{doc['measurements']} row {k}: noiseParameters must be \"a;b\" (both required), got "
                              f"{r.noiseParameters!r}") from None
        if not (a > 0 and b >= 0 and np.isfinite(a) and np.isfinite(b)):
            raise DesignError(f"{doc['measurements']} row {k}: σ = a + b·|y| needs a > 0 and b >= 0, got a = {a}, "
                              f"b = {b}")
        n = int(getattr(r, "replicates", 1)) if "replicates" in meas else 1
        if n < 1:
            raise DesignError(f"{doc['measurements']} row {k}: replicates must be >= 1, got {n}")
        rows.append(Row(oid, float(r.time), a, b, n, str(r.simulationConditionId)))
    if not rows:
        raise DesignError(f"{doc['measurements']}: no rows")
    return Design(path=path, observation_model=om, rows=rows, interest=list(doc.get("interest") or []),
                  fixed=list(doc.get("fixed") or []), baseline_noise=bool(doc.get("baseline_noise", False)),
                  baseline_time=None if doc.get("baseline_time") is None else float(doc["baseline_time"]),
                  conditions=conditions)


def _read_conditions(path, label) -> dict:
    """The design's conditions table: condition id -> ``DesignCondition`` (see the module docstring)."""
    from phoskintime.networkmodel.data.conditions import parse_perturbations
    from phoskintime.networkmodel.sim.experiments import SpecError

    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "conditionId" not in table:
        raise DesignError(f"{label}: no column 'conditionId'")
    extra = [c for c in table.columns if c not in _CONDITION_COLUMNS]
    if extra:
        raise DesignError(f"{label}: unknown column(s) {extra}; a design condition is its base condition plus its "
                          f"'perturbation' cell (columns {list(_CONDITION_COLUMNS)})")
    out = {}
    for k, r in enumerate(table.to_dict("records"), start=1):
        cid = str(r["conditionId"]).strip()
        if not cid or cid in out:
            raise DesignError(f"{label} row {k}: conditionId {cid!r} is empty or repeated")
        try:
            perts = parse_perturbations(r.get("perturbation", ""), what=f"{label}: condition {cid}")
        except SpecError as exc:
            raise DesignError(str(exc)) from None
        out[cid] = DesignCondition(cid, base=str(r.get("baseCondition", "")).strip() or None, perturbations=perts,
                                   name=str(r.get("conditionName", "")))
    if not out:
        raise DesignError(f"{label}: no rows")
    return out


class _Unfitted:
    """A model without data as the target of the design code (the Problem interface it reads)."""

    def __init__(self, model, observation_model: str, baseline_time: float):
        from phoskintime.networkmodel.model import parameterisation as P
        from phoskintime.networkmodel.model.parameter_table import ParameterTable

        idx = model.sys.idx
        table = ParameterTable.of(model.mechanism)
        self.layout, parts, start = {}, [], 0
        for g in table.groups:
            v = np.atleast_1d(np.asarray(model.parameters[g.id], dtype=float))
            self.layout[g.id] = slice(start, start + v.size)
            parts.append(v)
            start += v.size
        phys = np.concatenate(parts)
        if np.any(phys <= 0):
            bad = [n for g in table.groups for n, v in zip(table.names_of(g, idx),
                                                            np.atleast_1d(model.parameters[g.id])) if v <= 0]
            raise DesignError(f"the design differentiates in ln θ; parameters <= 0: {bad[:10]} (fix them)")
        self.theta = np.asarray(P.to_raw_np(phys), dtype=float)
        self.lower, self.upper = self.theta - 1.0, self.theta + 1.0
        self.sys = model.sys
        self.sys.observation_model = observation_model
        self.sys.baseline_times = {"protein": baseline_time, "rna": baseline_time, "phospho": baseline_time}
        prot_map = np.zeros((idx.N, 2), dtype=np.int32)
        for i in range(idx.N):
            prot_map[i, 0] = idx.block(i).start
            prot_map[i, 1] = int(idx.n_states[i]) if idx.forms.by_mask else int(idx.n_sites[i])
        self.loss_data = {"prot_map": prot_map, "n_sites": np.asarray(idx.n_sites, dtype=np.int32),
                          "state_layout": idx.forms.layout, "forms": idx.forms,
                          "observables": getattr(idx, "observables", None),
                          # a generated form table per protein (model.form_table; None for a shipped set), as data.cache
                          "form_tables": list(idx.tables) if getattr(idx, "tables", None) is not None else None}
        self.names = [n for g in table.groups for n in table.names_of(g, idx)]
        self.derived = set(getattr(model.mechanism, "derived", None) or ())


class _SystemView:
    """The design target with a condition's own System (everything else the target's)."""

    def __init__(self, target, sys_obj):
        self._target, self.sys = target, sys_obj

    def __getattr__(self, key):
        return getattr(self._target, key)


def _perturbed(sys_obj, perturbations, what: str):
    """(a System with the structural perturbations applied, the parameter overrides) of a design condition's own
    ``perturbation`` cell, as ``data.conditions.condition_system`` applies a condition's; no perturbation: the
    System itself."""
    import copy

    from phoskintime.networkmodel.data import conditions as C
    from phoskintime.networkmodel.sim.experiments import SpecError

    if not perturbations:
        return sys_obj, ()
    own = sys_obj.private()
    if getattr(own, "kin", None) is not None:
        own.kin = copy.copy(own.kin)  # a pulse rewrites the drive's knots: this condition's, not the run's
    try:
        C.structural_setup(own, perturbations)
        C.pulse_drive(own, perturbations)
        return own, C.parameter_overrides(own, perturbations)
    except SpecError as exc:
        raise DesignError(f"{what}: {exc}") from None


def conditions_function(design, problem, rows, ref, *, run: bool):
    """f(raw) -> the model values of the design rows over the design's conditions, and a report per condition.

    Each condition is solved on the union of its own row times, the reference times and (a run) its base
    condition's time axis, with the base condition's System (drive, initial state, structural changes) and parameter
    overrides plus the condition's own ``perturbation`` (see the module docstring).

    Args:
        design (Design): The design (with ``conditions``).
        problem: The design target (a ``Problem`` or ``_Unfitted``).
        rows (list): ``(modality, protein, site, time)`` per design row.
        ref (dict): The reference times per modality.
        run (bool): The target is a run (it has conditions of its own).

    Returns:
        tuple: ``(f, report)``.
    """
    from functools import partial

    from phoskintime.networkmodel.data.conditions import apply_overrides
    from phoskintime.networkmodel.uncertainty.experiment_design import design_rows_function

    run_ids = [c.id for c in problem.conditions] if run else []
    parts = {}
    if len(run_ids) > 1:  # the run's own conditions: their Systems and overrides (data.conditions)
        parts = {cid: (part, ov) for cid, part, ov in problem.numpy_objective(prior_off=True).parts}
    pieces, report = [], []
    for cid, dc in design.conditions.items():
        ks = [k for k, r in enumerate(design.rows) if r.condition == cid]
        if run:
            base = dc.base or (cid if cid in run_ids else (run_ids[0] if len(run_ids) == 1 else None))
            if base not in run_ids:
                raise DesignError(f"design condition {cid}: baseCondition {base!r} is not a condition of the run "
                                  f"({', '.join(run_ids)}); name one in the conditions table")
        else:
            if dc.base is not None:
                raise DesignError(f"design condition {cid}: a model without data has one base condition, its own "
                                  f"(baseCondition {dc.base!r})")
            base = None
        if base in parts:
            part, base_overrides = parts[base]
            sys_base, run_grid = part.sys, np.asarray(part.time_grid, dtype=float)
        else:
            sys_base, base_overrides = problem.sys, ()
            run_grid = np.asarray(getattr(problem, "solver_times", []), dtype=float)
        sys_c, own = _perturbed(sys_base, dc.perturbations, f"design condition {cid}")
        overrides = tuple(base_overrides) + tuple(own)
        hook = partial(apply_overrides, sys_c, overrides) if overrides else None
        report.append({"condition": cid, "base": base, "perturbations": len(dc.perturbations),
                       "overrides": len(overrides), "n_rows": len(ks)})
        if not ks:
            continue
        grid = np.unique(np.r_[[design.rows[k].time for k in ks], list(ref.values()), run_grid])
        pieces.append((np.asarray(ks), design_rows_function(_SystemView(problem, sys_c), [rows[k] for k in ks], grid,
                                                            hook=hook)))

    def f(raw):
        out = np.full(len(rows), np.nan)
        for ks, fc in pieces:
            out[ks] = fc(raw)
        return out

    return f, report


def _series_of(idx) -> dict:
    """PhosKinTime's PEtab observable id -> (modality, protein index, site index or -1)."""
    from phoskintime.networkmodel.exchange.sbml import sid

    out = {}
    for p, gene in enumerate(idx.proteins):
        out[sid("obs_mrna", gene)] = ("mrna", p, -1)
        out[sid("obs_protein", gene)] = ("protein", p, -1)
        for s, site in enumerate(idx.sites[p]):
            out[sid("obs_phospho", gene, site)] = ("phospho", p, s)
    return out


def _schur_log_det(F, interest):
    """log det of F_ii − F_in F_nn⁺ F_ni (the parameters of interest), -inf when not positive definite."""
    i = np.asarray(interest, dtype=int)
    n = np.setdiff1d(np.arange(F.shape[0]), i)
    Fii = F[np.ix_(i, i)]
    if n.size:
        Fin = F[np.ix_(i, n)]
        Fii = Fii - Fin @ np.linalg.pinv(F[np.ix_(n, n)]) @ Fin.T
    sign, ld = np.linalg.slogdet(0.5 * (Fii + Fii.T))
    return float(ld) if sign > 0 else float("-inf")


def score(design, target, *, theta_raw=None, prior_precision=None, rank_tol=1e-6) -> dict:
    """The Fisher information of a design at one parameter set (see the module docstring).

    Args:
        design (Design | str | Path): The design (``read``).
        target: A ``fit.problem.Problem`` (θ̂ when fitted, else θ_start) or a ``model.unfitted.Unfitted``.
        theta_raw (array-like | None): Raw θ to score at (a Problem only; default as above).
        prior_precision (array-like | None): Diagonal prior precision of all parameters (added to F).
        rank_tol (float): Relative singular-value threshold of ``fisher_summary``.

    Returns:
        dict: ``label`` ("local at θ = ..."), ``n_rows``, ``n_measurements`` (with replicates), ``parameters`` (the
        differentiated names), ``log_det_F``, ``rank``, the ``fisher_summary`` keys, ``ds_log_det`` and ``interest``
        (with a parameter subset), ``baseline_noise_log_det`` (with ``baseline_noise``).

    Raises:
        DesignError: No design file, an observable the model does not have, an observation model other than the
            run's, or a parameter of interest that is not differentiated.
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.uncertainty.experiment_design import design_rows_function
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import central_jacobian, fisher_summary, free_mask

    from phoskintime.networkmodel.fit.problem import Problem

    design = design if isinstance(design, Design) else read(design)
    if isinstance(target, Problem):
        run_om = str(getattr(target.sys, "observation_model", "linear_fc_mse"))
        if run_om != design.observation_model:
            raise DesignError(f"the design's observation_model {design.observation_model!r} is not the run's "
                              f"{run_om!r}: the Fisher information must use the fit's likelihood")
        if design.baseline_time is not None:
            raise DesignError("baseline_time is for a model without data; a run's fold changes use its own baseline "
                              "times")
        problem = target
        if theta_raw is None:
            fitted = getattr(problem, "theta_hat", None)
            theta_raw = problem.theta_start if fitted is None else fitted
            where = "the run's θ_start" if fitted is None else "the run's θ̂"
        else:
            where = "the given θ"
        theta_raw = np.asarray(theta_raw, dtype=float)
        names = list(problem.parameter_names)
        free = free_mask(problem)
        derived = set()
    else:  # a model without data
        if theta_raw is not None:
            raise DesignError("a model without data is scored at its own values (theta_raw is for a run)")
        times = [r.time for r in design.rows]
        problem = _Unfitted(target, design.observation_model,
                            min(times) if design.baseline_time is None else design.baseline_time)
        theta_raw, names, derived = problem.theta, problem.names, problem.derived
        free = np.ones(theta_raw.size, dtype=bool)
        where = "the model's values"
    groups = [n.split("[")[0] for n in names]
    for k, (n, g) in enumerate(zip(names, groups)):
        if n in design.fixed or g in design.fixed or g in derived:
            free[k] = False
    unknown_fixed = sorted(set(design.fixed) - set(names) - set(groups))
    if unknown_fixed:
        raise DesignError(f"fixed names no parameter or group of the model: {unknown_fixed}")
    series = _series_of(problem.sys.idx)
    missing = sorted({r.observable for r in design.rows} - set(series))
    if missing:
        raise DesignError(f"the model has no observable {missing[:10]} (PhosKinTime's PEtab ids: obs_mrna_<gene>, "
                          "obs_protein_<gene>, obs_phospho_<gene>_<site>)")
    bt = getattr(problem.sys, "baseline_times", None) or {}
    ref = {m: float(bt.get(k, 0.0)) for m, k in (("protein", "protein"), ("mrna", "rna"), ("phospho", "phospho"))}
    rows = [(*series[r.observable], r.time) for r in design.rows]
    if design.conditions:  # several conditions, each with its base condition and its perturbations
        f, condition_report = conditions_function(design, problem, rows, ref, run=isinstance(target, Problem))
    else:
        run_grid = np.asarray(getattr(problem, "solver_times", []), dtype=float)  # a run: its grid, as score_designs
        grid = np.unique(np.r_[[r.time for r in design.rows], list(ref.values()), run_grid])
        f = design_rows_function(problem, rows, grid)
    y = f(theta_raw)
    if not np.all(np.isfinite(y)):
        raise DesignError("the model gives no finite value for some design rows at θ (no steady state, or a failed "
                          "simulation)")
    a = np.asarray([r.a for r in design.rows])
    b = np.asarray([r.b for r in design.rows])
    n = np.asarray([r.replicates for r in design.rows], dtype=float)
    sigma = a + b * np.abs(y)
    J = central_jacobian(f, theta_raw, free)
    S = J / sigma[:, None] * np.sqrt(n)[:, None]
    fnames = [nm for nm, fr in zip(names, free) if fr]
    pp = None if prior_precision is None else np.asarray(prior_precision, dtype=float)[free]
    theta_phys = np.asarray(P.to_physical_np(theta_raw), dtype=float)[free]
    out = fisher_summary(S, prior_precision=pp, names=fnames, rank_tol=rank_tol, theta=theta_phys)
    F = S.T @ S + (np.diag(pp) if pp is not None else 0.0)
    sign, ld = np.linalg.slogdet(F)
    out.update({"label": f"local at θ = {where}", "n_rows": len(rows), "n_measurements": int(n.sum()),
                "parameters": fnames, "log_det_F": float(ld) if sign > 0 else float("-inf"),
                "observation_model": design.observation_model})
    if design.conditions:
        out["conditions"] = condition_report
    if design.interest:
        sel = [k for k, nm in enumerate(fnames) if nm in design.interest or nm.split("[")[0] in design.interest]
        absent = sorted(set(design.interest) - {fnames[k] for k in sel} - {fnames[k].split("[")[0] for k in sel})
        if absent:
            raise DesignError(f"interest names no differentiated parameter: {absent} (fixed, derived or held "
                              "parameters are excluded)")
        out["interest"] = [fnames[k] for k in sel]
        out["ds_log_det"] = _schur_log_det(F, sel)
    if design.baseline_noise:
        Fb = np.zeros_like(F)
        for cid, oid in sorted({(r.condition, r.observable) for r in design.rows}):  # per condition and observable
            ks = [k for k, r in enumerate(design.rows) if r.observable == oid and r.condition == cid]
            m = series[oid][0]
            at_ref = [k for k in ks if design.rows[k].time == ref[m]]
            if at_ref:
                k0 = at_ref[0]
                s0 = sigma[k0] ** 2 / n[k0]
            else:  # the reference value's error at the model's reference level (1, ln 1 = 0)
                y_ref = 0.0 if design.observation_model == "log_fc_gaussian" else 1.0
                s0 = (a[ks[0]] + b[ks[0]] * abs(y_ref)) ** 2
            keep = [k for k in ks if design.rows[k].time != ref[m]]
            if not keep:
                continue
            Sig = np.diag(sigma[keep] ** 2 / n[keep]) + s0
            Jk = J[keep]
            Fb += Jk.T @ np.linalg.solve(Sig, Jk)
        if pp is not None:
            Fb = Fb + np.diag(pp)
        sb, lb = np.linalg.slogdet(Fb)
        out["baseline_noise_log_det"] = float(lb) if sb > 0 else float("-inf")
        out["baseline_noise_note"] = ("rows of one observable share the error of its reference value "
                                      "(delta method); for the design score only, the fit assumes independent rows")
    return out
