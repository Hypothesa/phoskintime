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

- ``measurements.tsv``: ``observableId``, ``simulationConditionId`` (one condition), ``time``, ``noiseParameters``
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

Not here yet (the accepted second version): a robust criterion averaged over prior draws, and greedy selection from a
candidate grid within a budget.

Entry points: ``read`` and ``score`` (a ``fit.problem.Problem`` or a ``model.unfitted.Unfitted``).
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
         "baseline_time"}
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


@dataclass
class Design:
    path: Path
    observation_model: str
    rows: list
    interest: list = field(default_factory=list)
    fixed: list = field(default_factory=list)
    baseline_noise: bool = False
    baseline_time: float | None = None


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
    if meas["simulationConditionId"].nunique() > 1:
        raise DesignError(f"{doc['measurements']}: one simulation condition per design file "
                          f"(got {sorted(meas['simulationConditionId'].unique())})")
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
        rows.append(Row(oid, float(r.time), a, b, n))
    if not rows:
        raise DesignError(f"{doc['measurements']}: no rows")
    return Design(path=path, observation_model=om, rows=rows, interest=list(doc.get("interest") or []),
                  fixed=list(doc.get("fixed") or []), baseline_noise=bool(doc.get("baseline_noise", False)),
                  baseline_time=None if doc.get("baseline_time") is None else float(doc["baseline_time"]))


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
                          "observables": getattr(idx, "observables", None)}
        self.names = [n for g in table.groups for n in table.names_of(g, idx)]
        self.derived = set(getattr(model.mechanism, "derived", None) or ())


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
    run_grid = np.asarray(getattr(problem, "solver_times", []), dtype=float)  # a run: its grid, as score_designs
    grid = np.unique(np.r_[[r.time for r in design.rows], list(ref.values()), run_grid])
    rows = [(*series[r.observable], r.time) for r in design.rows]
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
        for oid in sorted({r.observable for r in design.rows}):
            ks = [k for k, r in enumerate(design.rows) if r.observable == oid]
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
