"""Time-resolved export of every networkmodel quantity, at the knot times and on a continuous grid
(TIME_RESOLVED_EXPORT.md).

Principle: every exported quantity is the run's own SBML model's (the model the fit solved:
``phoskintime.networkmodel.sim.simulate_sbml.model_of``), reported by roadrunner at the requested times from one solve with the fit's
tolerances; nothing is re-interpolated.
- constants: their fitted value (broadcast to every time point for convenience);
- K_raw (the drive), Kt (the activity c_k·K), S, TF inputs, the data drives of data-driven TFs (TFD_*), synthesis:
  the model's assignment rules;
- states: the solve; dy/dt: the model's right-hand side at (t, y(t)); fluxes: the model's reaction rates.
Nothing is PCHIP- or linearly interpolated from values at the knots or observation times (PCHIP is nonlinear:
PCHIP(sum W c_k K) != sum W c_k PCHIP(K)).

The run is rebuilt from its model specification (``phoskintime.networkmodel.exchange.sbml.fitted_plan`` ->
``phoskintime.networkmodel.fit.problem.load_problem``, which checks the rebuilt objective at θ̂ against the fit), so every model
family, mechanism file and tf_orphan_policy is exported as fitted. The export checks that its states at the
observation times agree with the fit's own solve (``objective.trajectory`` at θ̂) to solver accuracy.

Two time sets, one evaluation: KNOTS (the kinase knots plus every modality's observation times, each labelled) and
CONTINUOUS (n_log log-spaced + n_lin linear points + all KNOTS times, from t0 to t_end). Both are slices of one solve
over their union. Entry points: ``python -m phoskintime.networkmodel.sim.time_resolved --run-dir <dir> [--t-end T] [--export-fluxes]``
(pixi task ``time-resolved``) and the runner flag ``--export-time-resolved``.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("phoskintime.networkmodel.sim.time_resolved")

N_LOG = 400
N_LIN = 600
MAX_FLUX_STATES = 64  # model 2: per-state fluxes only for proteins with <= 64 states
# The exported states come from one solve over the union of both time sets, so they agree with the fit's own solve to
# solver accuracy, not bit for bit (both integrate at rtol 1e-8 on different time grids). Accepted bound: 5e-8, relative
# to the largest state, about five solver tolerances (owner decision 2026-12-02; it
# replaces Q0's 2e-7 absolute of DECISIONS_M2, which did not scale with the states: the real B4 run, states up to
# ~200, agrees to 1.8e-9 relative = 3.5e-7 absolute).
FIT_AGREEMENT_REL = 5e-8
# A disagreement beyond this, relative to the largest state, is a defect (not solver accuracy): the export stops.
FIT_CHECK_REL = 1e-5
from phoskintime.networkmodel.model.families import MODEL_NAMES  # noqa: E402  (the one table, model.families)
RUN_FILES = ("metadata.json", "fitted_params_picked.json", "model_spec/spec.json", "model_spec/theta_hat.npy",
             "parameter_status.csv")


@dataclass
class RunModel:
    """The fitted model of a run (``load_run``), or of a System (tests).

    Attributes:
        run_dir (Path): The run folder.
        sys: The System (``idx``, ``kin``, the fitted parameters; ``tf_drive`` for data-driven TFs).
        model_id (int): Model code (``MODEL_NAMES``).
        params (dict): Fitted physical parameters per group (the groups of the parameter table).
        y0 (np.ndarray): Initial state of the fit's solve.
        state_names (list): State names (``<protein>:R``, ``<protein>:state<k>``), the run's dense-trajectory columns.
        site_labels (list): ``(protein, psite)`` in S row order.
        solver (dict): The fit's tolerances (``rtol``, ``atol``, ``max_steps``).
        drive_extrapolation (str): The run's drive_extrapolation.
        drive_tau (float): The run's drive_baseline_tau.
        obs_times (dict): Observation times per modality (``protein``, ``phospho``, ``rna``).
        status (pd.DataFrame | None): parameter_status.csv, if present.
        metadata (dict): The run's metadata.json.
        sbml (phoskintime.networkmodel.sim.simulate_sbml.SbmlModel): The SBML model in roadrunner.
        fit_reference (tuple | None): ``(times, states)`` of the fit's own solve at θ̂ (the check's reference).
    """
    run_dir: Path
    sys: object
    model_id: int
    params: dict
    y0: np.ndarray
    state_names: list
    site_labels: list
    solver: dict
    drive_extrapolation: str
    drive_tau: float
    obs_times: dict
    status: pd.DataFrame | None
    metadata: dict
    sbml: object = None
    fit_reference: tuple | None = None

    @property
    def idx(self):
        """The network index (``sys.idx``)."""
        return self.sys.idx


def state_names_of(idx) -> list:
    """State names in PhosKinTime's state order (as ``diagnostics/dense_trajectories.csv``)."""
    from phoskintime.networkmodel.model.templates import blocks_end, extra_names

    names = []
    end = blocks_end(idx)
    for i, p in enumerate(idx.proteins):
        width = (int(idx.offset_y[i + 1]) if i + 1 < idx.N else end) - int(idx.offset_y[i])
        names += [f"{p}:R"] + [f"{p}:state{k}" for k in range(width - 1)]
    return names + extra_names(idx)  # the species templates' states after the blocks (model.templates)


def _tree_dirty():
    """True/False if the code tree has uncommitted changes to tracked files; None if git is unavailable."""
    import subprocess

    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, check=True).stdout
    except Exception:
        return None
    return bool(out.strip())


def load_run(run_dir) -> RunModel:
    """The fitted model of a finished run, rebuilt from its model specification (no refit).

    ``fitted_plan`` rebuilds the run (``load_problem`` checks the objective at θ̂ against the fit); the SBML model is
    the one the fit solved (``model_of``); y0, tolerances and the reference trajectory are the fit's own
    (``objective.trajectory`` at θ̂: the data state, or the rest point under initial_condition_policy
    "steady_state_all").

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        RunModel: The model, with ``fit_reference`` set.

    Raises:
        ValueError: The fit's own solve has no finite trajectory at θ̂, or the run's model code is unknown.
    """
    from phoskintime.networkmodel.model.parameter_table import table_of

    from phoskintime.networkmodel.exchange.sbml import fitted_plan
    from phoskintime.networkmodel.run.run_settings import load_run_settings
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    run = Path(run_dir)
    _plan, _start, fitted, problem = fitted_plan(run)
    if len(tuple(getattr(problem, "conditions", ()) or ())) > 1:
        raise ValueError(f"{run} is a run over {len(problem.conditions)} experimental conditions "
                         f"({', '.join(str(c.id) for c in problem.conditions)}): each has its own model; use "
                         "load_run_conditions (export_time_resolved writes conditions/<id>/time_resolved/)")
    eff = load_run_settings(run)
    model_id = int(eff.get("model_code", 0))
    if model_id not in MODEL_NAMES:
        raise ValueError(f"Unknown model_code {model_id} of {run}.")
    sys, idx = problem.sys, problem.sys.idx
    obj = problem.numpy_objective()
    t_fit, Y_fit = obj.trajectory(np.asarray(problem.theta_hat, dtype=float))  # sets θ̂ on the System
    if not np.all(np.isfinite(Y_fit)):
        raise ValueError(f"{run}: the fit's own solve at θ̂ is not finite (no rest point?); nothing to export.")
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8")) if (run / "metadata.json").is_file() else {}
    status_csv = run / "parameter_status.csv"
    tp = eff.get("time_points") or {}
    obs = {"protein": eff.get("time_points_protein", tp.get("protein", [])),
           "phospho": eff.get("time_points_phospho", tp.get("phospho_protein", tp.get("phospho", []))),
           "rna": eff.get("time_points_rna", tp.get("rna", []))}
    kin = sys.kin
    return RunModel(
        run_dir=run, sys=sys, model_id=model_id,
        params={k: np.atleast_1d(np.asarray(fitted[k], dtype=np.float64)) for k in table_of(sys).ids if k in fitted},
        y0=np.asarray(Y_fit[0], dtype=np.float64), state_names=state_names_of(idx),
        site_labels=[(str(p), str(s)) for i, p in enumerate(idx.proteins) for s in idx.sites[i]],
        solver={k: obj.tol[k] for k in ("rtol", "atol", "max_steps")},
        drive_extrapolation=str(eff.get("drive_extrapolation", getattr(kin, "extrapolation", "hold"))),
        drive_tau=float(eff.get("drive_baseline_tau", getattr(kin, "tau", 60.0))),
        obs_times={m: [float(x) for x in v] for m, v in obs.items()},
        status=pd.read_csv(status_csv) if status_csv.is_file() else None,
        metadata=meta, sbml=model_of(sys), fit_reference=(np.asarray(t_fit, dtype=float), np.asarray(Y_fit)))


def load_run_conditions(run_dir) -> dict:
    """The fitted model of every experimental condition of a multi-condition run (KNOWN_ISSUES V58), each a
    ``RunModel`` as ``load_run`` builds it, from that condition's own System at θ̂: its drive, initial state and
    declared perturbations (``run.conditions_run.system_at``). θ̂ is shared; the parameter values are the condition's
    (a perturbation that scales a parameter scales it here). The reference trajectory is the condition's own solve
    (``MultiConditionObjective.parts``), and the observation times are the condition's own
    (``run.conditions_run.condition_times``).

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        dict: Condition id -> RunModel, in the conditions' order.

    Raises:
        ValueError: A run with one condition (use ``load_run``), or a condition whose solve at θ̂ is not finite.
    """
    from phoskintime.networkmodel.model.parameter_table import table_of

    from phoskintime.networkmodel.exchange.sbml import fitted_plan
    from phoskintime.networkmodel.run import conditions_run as C
    from phoskintime.networkmodel.run.run_settings import load_run_settings
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    run = Path(run_dir)
    _plan, _start, _fitted, problem = fitted_plan(run)
    if not C.is_multi(problem):
        raise ValueError(f"{run} has one experimental condition: use load_run")
    eff = load_run_settings(run)
    model_id = int(eff.get("model_code", 0))
    if model_id not in MODEL_NAMES:
        raise ValueError(f"Unknown model_code {model_id} of {run}.")
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8")) if (run / "metadata.json").is_file() else {}
    status_csv = run / "parameter_status.csv"
    tp = eff.get("time_points") or {}
    grids = (eff.get("time_points_protein", tp.get("protein", [])), eff.get("time_points_rna", tp.get("rna", [])),
             eff.get("time_points_phospho", tp.get("phospho_protein", tp.get("phospho", []))))
    theta = np.asarray(problem.theta_hat, dtype=float)
    net = problem.net
    out = {}
    for cond, part, _overrides in C.parts(problem):
        t_fit, Y_fit = part.trajectory(theta)
        if not np.all(np.isfinite(Y_fit)):
            raise ValueError(f"{run}: condition {cond.id!r}: the fit's own solve at θ̂ is not finite; nothing to export.")
        sys = C.system_at(part, theta)  # the condition's parameters stay on its System
        idx = sys.idx
        own = C.frames(cond.id, net.df_prot, net.df_rna, net.df_pho)
        obs = dict(zip(("protein", "rna", "phospho"),
                       C.condition_times(grids, own, getattr(sys, "baseline_times", None))))
        out[cond.id] = RunModel(
            run_dir=run, sys=sys, model_id=model_id,
            params={k: np.atleast_1d(np.asarray(getattr(sys, k), dtype=np.float64)).copy()
                    for k in table_of(sys).ids if hasattr(sys, k)},
            y0=np.asarray(Y_fit[0], dtype=np.float64), state_names=state_names_of(idx),
            site_labels=[(str(p), str(s_)) for i, p in enumerate(idx.proteins) for s_ in idx.sites[i]],
            solver={k: part.tol[k] for k in ("rtol", "atol", "max_steps")},
            drive_extrapolation=str(eff.get("drive_extrapolation", getattr(sys.kin, "extrapolation", "hold"))),
            drive_tau=float(eff.get("drive_baseline_tau", getattr(sys.kin, "tau", 60.0))),
            obs_times={m: [float(x) for x in np.asarray(v, float)] for m, v in obs.items()},
            status=pd.read_csv(status_csv) if status_csv.is_file() else None,
            metadata={**meta, "condition": str(cond.id)}, sbml=model_of(sys),
            fit_reference=(np.asarray(t_fit, dtype=float), np.asarray(Y_fit)))
    return out


def time_sets(knots, obs_times: dict, t_end=None, n_log: int = N_LOG, n_lin: int = N_LIN):
    """Return the KNOTS (times, labels) and CONTINUOUS times.

    Labels: 'knot' and 'obs_<modality>', joined with ';'. CONTINUOUS holds ``n_lin`` linear points from the first KNOTS
    time to ``t_end``, ``n_log`` log-spaced points from the first positive knot to ``t_end``, and every KNOTS time up
    to ``t_end``.

    Args:
        knots (array-like): Kinase drive knots.
        obs_times (dict): Observation times per modality.
        t_end (float | None): End of the continuous grid (default: last knot).
        n_log (int): Log-spaced points.
        n_lin (int): Linear points.

    Returns:
        tuple: (k_times, k_labels, c_times, t_end).

    Raises:
        ValueError: ``t_end`` is not after the first time point.
    """
    knots = np.asarray(knots, dtype=np.float64)
    labels: dict[float, list[str]] = {float(t): ["knot"] for t in knots}
    for mod in ("protein", "phospho", "rna"):
        for t in obs_times.get(mod, []):
            labels.setdefault(float(t), []).append(f"obs_{mod}")
    k_times = np.asarray(sorted(labels), dtype=np.float64)
    k_labels = [";".join(labels[float(t)]) for t in k_times]
    t0 = float(k_times[0])
    t_end = float(knots[-1]) if t_end is None else float(t_end)
    if not t_end > t0:
        raise ValueError(f"t_end ({t_end}) must be after the first time point ({t0}).")
    pos = knots[knots > 0.0]
    t_first = float(pos[0]) if pos.size else t_end
    parts = [np.linspace(t0, t_end, int(n_lin)), k_times[k_times <= t_end]]
    if t_first < t_end:
        parts.append(np.geomspace(t_first, t_end, int(n_log)))
    c_times = np.unique(np.concatenate(parts))
    c_times = c_times[(c_times >= t0) & (c_times <= t_end)]
    return k_times, k_labels, c_times, t_end


def _plan(model: RunModel):
    """The reaction plan of the model's SBML model (ids of species, rules and reactions; the numbers are the
    System's)."""
    from phoskintime.networkmodel.exchange import sbml as ex
    from phoskintime.networkmodel.sim.simulate_sbml import _DataStart, _parameters

    return ex.make_plan(_DataStart(model.sys), _parameters(model.sys), model_code=model.model_id)


def _driver_ids(model: RunModel, plan) -> list:
    """Per protein, the id of the quantity its TF output uses (``driver_activity``): its data drive (``TFD_*``) if it
    is data-driven, else its kinase's activity ``Kt`` (``tf_kinase_input = "activity"``) or drive ``K`` ("drive") if it
    is a kinase or proxied by one, else its total protein."""
    from phoskintime.networkmodel.exchange.sbml import sid

    idx = model.idx
    kinases = set(map(str, idx.kinases))
    proxies = dict(getattr(idx, "proxy_map", {}) or {})
    mode = str(getattr(model.sys, "tf_kinase_input", "activity"))
    out = []
    for g in map(str, idx.proteins):
        kp = g if g in kinases else proxies.get(g)
        if sid("TFD", g) in plan.species or sid("TFD", g) in plan.assignments:
            out.append(sid("TFD", g))
        elif kp in kinases:
            out.append(sid("Kt" if mode == "activity" else "K", kp))
        else:
            out.append(sid("Ptotal", g))
    return out


def evaluate(model: RunModel, times) -> dict:
    """Run one solve of the SBML model at ``times`` (strictly increasing) with its rules and reaction rates reported,
    and dy/dt at every (t, y(t)).

    Logs a warning if ``times`` extend past the last kinase knot.

    Args:
        model (RunModel): The model.
        times (array-like): Strictly increasing times; the first is the start of the solve (y0).

    Returns:
        dict: ``K_raw``, ``Kt``, ``S_all``, ``P_vec``, ``TF_inputs``, ``synth``, ``TFD`` (the data drives, possibly no
        column), ``rates`` (reaction rates, ``rate_ids``) plus ``time``, ``y`` and ``dydt``, as float64 arrays.
    """
    from phoskintime.networkmodel.exchange.sbml import sid

    times = np.asarray(times, dtype=np.float64)
    last = float(np.asarray(model.sys.kin.grid, dtype=float)[-1])
    if float(times[-1]) > last:
        policy = model.drive_extrapolation + (f" (tau = {model.drive_tau:g} min)"
                                              if model.drive_extrapolation == "baseline" else "")
        logger.warning("[Drive] Exporting to t = %g min, past the last kinase knot (%g min): the run's "
                       "drive_extrapolation = %s.", float(times[-1]), last, policy)
    idx, sm, s = model.idx, model.sbml, model.solver
    plan = _plan(model)
    genes, kinases = list(map(str, idx.proteins)), list(map(str, idx.kinases))
    tfd = [k for k in plan.species if k.startswith("TFD_")] + [k for k in plan.assignments if k.startswith("TFD_")
                                                                and k not in plan.species]
    groups = {"K_raw": [sid("K", k) for k in kinases], "Kt": [sid("Kt", k) for k in kinases],
              "S_all": [sid("S", g, str(site)) for i, g in enumerate(genes) for site in idx.sites[i]],
              "TF_inputs": [sid("TFinput", g) for g in genes], "synth": [sid("synth", g) for g in genes],
              "P_vec": _driver_ids(model, plan), "TFD": tfd, "rates": [r.id for r in plan.reactions]}
    rr = sm.rr
    sm.start(model.sys, float(times[0]), model.y0)
    rr.integrator.relative_tolerance = float(s["rtol"])
    rr.integrator.absolute_tolerance = float(s["atol"])
    rr.integrator.maximum_num_steps = int(s["max_steps"])
    extra = [x for ids in groups.values() for x in ids]
    rr.timeCourseSelections = ["time"] + sm.state_map + extra
    res = np.asarray(rr.simulate(times=[float(x) for x in times]), dtype=np.float64)
    Y = res[:, 1:1 + len(sm.state_map)]
    out, col = {}, 1 + len(sm.state_map)
    for name, ids in groups.items():
        out[name] = res[:, col:col + len(ids)]
        col += len(ids)
    dydt = np.stack([sm.rates(model.sys, float(t_), y) for t_, y in zip(times, Y)])
    out.update(time=times, y=Y, dydt=dydt, rate_ids=groups["rates"], tfd_names=tfd, plan=plan)
    return out


#: the state part of a reaction name: ``_m<k>`` (subsets), ``_f<k>`` / ``_f<k>_f<k>`` (a generated table's form and
#: move scopes, model.form_table)
_STATE_SUFFIX = re.compile(r"(?:^|_)(?:m\d+|f\d+(?:_f\d+)?)$")


def _reaction_entities(plan, idx) -> list:
    """Per reaction of ``plan``: (kind, protein, site), from its name ``"<kind> <gene>[_<site>][_m<k> | _f<k>[_f<k>]]"``."""
    genes = sorted(map(str, idx.proteins), key=len, reverse=True)
    sites = {str(g): set(map(str, idx.sites[i])) for i, g in enumerate(idx.proteins)}
    out = []
    for r in plan.reactions:
        kind, label = r.name.split(" ", 1)
        gene = next((g for g in genes if label == g or label.startswith(g + "_")), "")
        rest = _STATE_SUFFIX.sub("", label[len(gene) + 1:] if label != gene else "")
        out.append((kind, gene, rest if rest in sites.get(gene, set()) else ""))
    return out


def fluxes(model: RunModel, ev: dict) -> pd.DataFrame:
    """Return the per-reaction fluxes of the SBML model (its reaction rates).

    Long table: time, flux (the reaction kind of the mechanism file, e.g. ``phosphorylation``, ``phospho_decay``),
    protein, site, from_state, to_state, value. '' as from_state = a source, '' as to_state = a sink. Subsets
    (model 2) and generated forms: only proteins with <= ``MAX_FLUX_STATES`` states.

    Args:
        model (RunModel): The model.
        ev (dict): Output of `evaluate`.

    Returns:
        pd.DataFrame: The flux table.
    """
    plan, idx, T = ev["plan"], model.idx, ev["time"]
    from phoskintime.networkmodel.model.forms import forms_of_plan

    name_of = dict(zip(plan.state_map, model.state_names))
    forms = forms_of_plan(plan)  # the mechanism file's [forms] (model.forms)
    capped = forms.by_mask or forms.is_generated  # forms that grow with the sites' combinations
    big = {str(g) for i, g in enumerate(idx.proteins)
           if capped and int(idx.n_states[i]) > MAX_FLUX_STATES}
    for g in sorted(big):
        logger.info("[TimeResolved] fluxes skipped for %s: more than %d states", g, MAX_FLUX_STATES)
    rows = []
    for k, (r, (kind, prot, site)) in enumerate(zip(plan.reactions, _reaction_entities(plan, idx))):
        if prot in big:
            continue
        src = next((name_of[x] for x in r.reactants if x in name_of), "")
        dst = next((name_of[x] for x in r.products if x in name_of), "")
        rows.append(pd.DataFrame({"time": T, "flux": kind, "protein": prot, "site": site, "from_state": src,
                                  "to_state": dst, "value": np.asarray(ev["rates"][:, k], dtype=np.float64)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["time", "flux", "protein", "site", "from_state", "to_state", "value"])


def dydt_from_fluxes(state_names, flux_df: pd.DataFrame, times) -> np.ndarray:
    """Return the sum of inflows minus outflows per state (a check that the fluxes are complete).

    Args:
        state_names (list): State names, in column order.
        flux_df (pd.DataFrame): Output of `fluxes`.
        times (array-like): The times of ``flux_df``.

    Returns:
        np.ndarray: Shape (n_times, n_states).
    """
    pos = {n: k for k, n in enumerate(state_names)}
    t_index = {float(t): k for k, t in enumerate(np.asarray(times, dtype=np.float64))}
    dy = np.zeros((len(t_index), len(state_names)))
    ti = np.asarray([t_index[float(t)] for t in flux_df["time"]])
    v = flux_df["value"].to_numpy(dtype=np.float64)
    for col, sign in (("to_state", 1.0), ("from_state", -1.0)):
        names = flux_df[col].to_numpy()
        mask = names != ""
        np.add.at(dy, (ti[mask], np.asarray([pos[n] for n in names[mask]], dtype=int)), sign * v[mask])
    return dy


def _raw_of(v, group=None):
    """Return the raw coordinate of physical value(s) ``v``: ln in log mode, ``ln(expm1(v))`` in softplus mode; a
    group with its own ``parameterisation`` takes that (``model.parameterisation.raw_in``)."""
    from phoskintime.networkmodel.model import parameterisation as P

    kind = getattr(group, "parameterisation", "")
    if kind:
        return np.asarray(P.raw_in(kind, v, getattr(group, "interval", ()))).reshape(np.shape(v))
    return np.log(v) if P.is_log() else np.log(np.expm1(v))


def _constants(model: RunModel) -> pd.DataFrame:
    """Return the fitted constants (parameter, group, entity, value, raw_value).

    Columns of parameter_status.csv are joined when the run has them.
    """
    from phoskintime.networkmodel.model.parameter_table import table_of

    idx = model.idx
    rows = []
    table = table_of(model.sys)
    for grp in table.groups:  # θ order (model.parameter_table)
        if grp.id not in model.params:
            continue
        ents = ["" if e is None else (f"{e[0]}_{e[1]}" if isinstance(e, tuple) else e)
                for e in table.entities(grp, idx)]
        for name, e, v in zip(table.names_of(grp, idx), ents, np.ravel(model.params[grp.id])):
            rows.append({"parameter": name, "group": grp.id, "entity": e,
                         "value": float(v), "raw_value": float(_raw_of(v, grp)) if v > 0 else float("nan")})
    df = pd.DataFrame(rows)
    if model.status is not None:
        keep = [c for c in ("parameter", "lower", "upper", "status", "label", "identifiability", "is_estimate")
                if c in model.status.columns]
        df = df.merge(model.status[keep], on="parameter", how="left")
    return df


def _set_tables(model: RunModel, ev: dict, sel: np.ndarray, extra: dict) -> dict:
    """Return the wide tables of one time set (kinase_drive, S_sites, driver_activity, tf_input, effective_synthesis,
    states, dydt; tf_data_drive when the model has data-driven TFs), each with time, ``extra`` columns and an
    ``extrapolated`` flag.
    """
    idx = model.idx
    t = ev["time"][sel]
    ext = t > float(model.sys.kin.grid[-1])
    base = {"time": t, **{k: np.asarray(v) for k, v in extra.items()}, "extrapolated": ext}

    def frame(values, cols):
        return pd.DataFrame({**base, **{c: values[:, k] for k, c in enumerate(cols)}})

    site_cols = [f"{p}_{s}" for p, s in model.site_labels]
    drive = np.concatenate([ev["K_raw"][sel], ev["Kt"][sel]], axis=1)
    tables = {
        "kinase_drive": frame(drive, [f"K_raw:{k}" for k in idx.kinases] + [f"Kt:{k}" for k in idx.kinases]),
        "S_sites": frame(ev["S_all"][sel], site_cols),
        "driver_activity": frame(ev["P_vec"][sel], list(idx.proteins)),
        "tf_input": frame(ev["TF_inputs"][sel], list(idx.proteins)),
        "effective_synthesis": frame(ev["synth"][sel], list(idx.proteins)),
        "states": frame(ev["y"][sel], model.state_names),
        "dydt": frame(ev["dydt"][sel], model.state_names),
    }
    if ev["tfd_names"]:
        tables["tf_data_drive"] = frame(ev["TFD"][sel], [n[len("TFD_"):] for n in ev["tfd_names"]])
    return tables


LONG_QUANTITIES = (("K_raw", "kinases"), ("Kt", "kinases"), ("S_all", "sites"), ("P_vec", "proteins"),
                   ("TF_inputs", "proteins"), ("synth", "proteins"), ("TFD", "tfd"), ("y", "states"),
                   ("dydt", "states"))
LONG_NAMES = {"S_all": "S", "P_vec": "driver_activity", "TF_inputs": "tf_input", "synth": "effective_synthesis",
              "TFD": "tf_data_drive", "y": "state"}


def _long(model: RunModel, ev: dict, sets: dict, consts: pd.DataFrame) -> pd.DataFrame:
    """Return the long table of every quantity and constant over both time sets.

    Columns: time, time_set, quantity, entity, value, extrapolated.
    """
    names = {"kinases": list(model.idx.kinases), "sites": [f"{p}_{s}" for p, s in model.site_labels],
             "proteins": list(model.idx.proteins), "states": list(model.state_names),
             "tfd": [n[len("TFD_"):] for n in ev["tfd_names"]]}
    last = float(model.sys.kin.grid[-1])
    parts = []
    for set_name, sel in sets.items():
        t = ev["time"][sel]
        for key, kind in LONG_QUANTITIES:
            ents = names[kind]
            if not ents:
                continue
            vals = ev[key][sel]
            parts.append(pd.DataFrame({"time": np.repeat(t, len(ents)), "time_set": set_name,
                                       "quantity": LONG_NAMES.get(key, key), "entity": np.tile(ents, t.size),
                                       "value": vals.reshape(-1), "extrapolated": np.repeat(t > last, len(ents))}))
        parts.append(pd.DataFrame({"time": np.repeat(t, len(consts)), "time_set": set_name, "quantity": "constant",
                                   "entity": np.tile(consts["parameter"].to_numpy(), t.size),
                                   "value": np.tile(consts["value"].to_numpy(), t.size),
                                   "extrapolated": np.repeat(t > last, len(consts))}))
    return pd.concat(parts, ignore_index=True)


def fit_check(model: RunModel, ev: dict) -> dict:
    """Compare the exported states with the fit's own solve at θ̂ at the fit's solver times.

    Returns:
        dict: reference, n_times, max_abs_diff, max_rel_diff (to the largest state), within_bound
        (max_rel_diff <= FIT_AGREEMENT_REL);
        ``{"reference": None}`` without a reference (a model built from a System).

    Raises:
        RuntimeError: A difference is not finite or exceeds FIT_CHECK_REL of the largest state (a defect, not solver
            accuracy); nothing is exported.
    """
    if model.fit_reference is None:
        return {"reference": None}
    t_fit, Y_fit = model.fit_reference
    pos = {float(t): k for k, t in enumerate(ev["time"])}
    common = [k for k, t in enumerate(t_fit) if float(t) in pos]
    if not common:
        raise RuntimeError(f"{model.run_dir}: no fit solver time in the export's time sets; cannot check the export.")
    got = ev["y"][[pos[float(t_fit[k])] for k in common]]
    ref = np.asarray(Y_fit)[common]
    diff = float(np.max(np.abs(got - ref)))
    scale = max(float(np.max(np.abs(ref))), 1e-300)
    out = {"reference": "the fit's own solve at theta-hat (objective.trajectory)", "n_times": len(common),
           "max_abs_diff": diff, "max_rel_diff": diff / scale, "within_bound": diff / scale <= FIT_AGREEMENT_REL,
           "agreement_bound_rel": FIT_AGREEMENT_REL, "stop_bound_rel": FIT_CHECK_REL}
    if not np.isfinite(diff) or diff / scale > FIT_CHECK_REL:
        raise RuntimeError(f"Time-resolved export of {model.run_dir} does not reproduce the fit's solve at θ̂ "
                           f"(max abs diff {diff:.3e}, relative {diff / scale:.3e} > {FIT_CHECK_REL:g}); not exporting.")
    if diff / scale > FIT_AGREEMENT_REL:
        logger.warning("[TimeResolved] states differ from the fit's solve by %.3e relative (> bound %g of the largest "
                       "state)", diff / scale, FIT_AGREEMENT_REL)
    return out


def export_time_resolved(run_dir, out_dir=None, t_end=None, export_fluxes: bool = False,
                         n_log: int = N_LOG, n_lin: int = N_LIN) -> Path:
    """Rebuild the run in ``run_dir`` (no refit) and write ``<run_dir>/time_resolved/`` (or ``out_dir``).

    Args:
        run_dir (str | Path): The run folder.
        out_dir (str | Path | None): Output folder.
        t_end (float | None): End of the continuous grid (default: last knot).
        export_fluxes (bool): Also write per-reaction fluxes.
        n_log (int): Log-spaced points of the continuous grid.
        n_lin (int): Linear points of the continuous grid.

    Returns:
        Path: The output folder.
    """
    if _is_multi_run(run_dir):
        # several conditions (KNOWN_ISSUES V58): one export per condition, <out>/<id>/ (default
        # <run>/conditions/<id>/time_resolved/), each from that condition's own model at θ̂
        from phoskintime.networkmodel.run.conditions_run import condition_dir

        for cid, model in load_run_conditions(run_dir).items():
            own = condition_dir(run_dir, cid)
            folder = Path(out_dir) / own.name if out_dir is not None else own / "time_resolved"
            export_model(model, folder, t_end=t_end, export_fluxes=export_fluxes, n_log=n_log, n_lin=n_lin)
        return Path(out_dir) if out_dir is not None else Path(run_dir) / "conditions"
    model = load_run(run_dir)
    out = Path(out_dir) if out_dir is not None else Path(run_dir) / "time_resolved"
    return export_model(model, out, t_end=t_end, export_fluxes=export_fluxes, n_log=n_log, n_lin=n_lin)


def _is_multi_run(run_dir) -> bool:
    """True when the run's metadata records several experimental conditions (``conditions_run``)."""
    f = Path(run_dir) / "metadata.json"
    if not f.is_file():
        return False
    rec = (json.loads(f.read_text(encoding="utf-8")) or {}).get("conditions_run") or {}
    return int(rec.get("n", 1) or 1) > 1


def export_model(model: RunModel, out, t_end=None, export_fluxes: bool = False,
                 n_log: int = N_LOG, n_lin: int = N_LIN) -> Path:
    """Evaluate ``model`` on both time sets (one solve over their union) and write the time_resolved/ layout.

    Writes ``knots/`` and ``continuous/`` (wide CSV tables, optional fluxes.csv), constants.csv, long.parquet (or
    long.csv if parquet cannot be written), time_resolved.npz and metadata.json; earlier outputs are removed first.

    Args:
        model (RunModel): The model.
        out (str | Path): Output folder.
        t_end (float | None): End of the continuous grid (default: last knot).
        export_fluxes (bool): Also write per-reaction fluxes.
        n_log (int): Log-spaced points of the continuous grid.
        n_lin (int): Linear points of the continuous grid.

    Returns:
        Path: The output folder.
    """
    import shutil

    from phoskintime.common.results import file_sha256, git_commit, to_json_safe

    out = Path(out)
    for name in ("knots", "continuous"):
        if (out / name).is_dir():
            shutil.rmtree(out / name)
    for name in ("constants.csv", "long.parquet", "long.csv", "time_resolved.npz", "metadata.json"):
        (out / name).unlink(missing_ok=True)
    k_times, k_labels, c_times, t_end = time_sets(model.sys.kin.grid, model.obs_times, t_end, n_log, n_lin)
    union = np.unique(np.concatenate([k_times, c_times]))
    ev = evaluate(model, union)
    check = fit_check(model, ev)
    pos = {float(t): k for k, t in enumerate(union)}
    sets = {"knots": np.asarray([pos[float(t)] for t in k_times]),
            "continuous": np.asarray([pos[float(t)] for t in c_times])}
    consts = _constants(model)
    (out / "knots").mkdir(parents=True, exist_ok=True)
    (out / "continuous").mkdir(parents=True, exist_ok=True)
    consts.to_csv(out / "constants.csv", index=False)
    flux_all = fluxes(model, ev) if export_fluxes else None
    for set_name, sel in sets.items():
        extra = {"time_label": k_labels} if set_name == "knots" else {}
        for name, df in _set_tables(model, ev, sel, extra).items():
            df.to_csv(out / set_name / f"{name}.csv", index=False)
        if flux_all is not None:
            keep = flux_all["time"].isin(set(ev["time"][sel].tolist()))
            flux_all[keep].to_csv(out / set_name / "fluxes.csv", index=False)
    long = _long(model, ev, sets, consts)
    try:
        long.to_parquet(out / "long.parquet", index=False)
        long_file = "long.parquet"
    except (ImportError, ValueError):
        long.to_csv(out / "long.csv", index=False)
        long_file = "long.csv"
    npz = {"time": ev["time"], "knots_index": sets["knots"], "continuous_index": sets["continuous"],
           "constants": np.broadcast_to(consts["value"].to_numpy(), (union.size, len(consts))).copy(),
           "constant_names": np.asarray(consts["parameter"].tolist()),
           "kinases": np.asarray(model.idx.kinases), "proteins": np.asarray(model.idx.proteins),
           "sites": np.asarray([f"{p}_{s}" for p, s in model.site_labels]), "states": np.asarray(model.state_names),
           "tf_data_drives": np.asarray([n[len("TFD_"):] for n in ev["tfd_names"]])}
    for key, _ in LONG_QUANTITIES:
        npz[LONG_NAMES.get(key, key)] = ev[key]
    np.savez(out / "time_resolved.npz", **npz)
    last = float(model.sys.kin.grid[-1])
    run = Path(model.run_dir)
    meta = {
        "principle": "every quantity is the run's SBML model's own (its rules, reaction rates and right-hand side, "
                     "reported by roadrunner) at the requested times from one solve with the fit's tolerances; "
                     "nothing is re-interpolated",
        "model_id": model.model_id, "model": MODEL_NAMES[model.model_id],
        "mechanism": (getattr(getattr(model.sys, "mechanism", None), "name", None)),
        "tf_orphan_policy": (model.metadata.get("effective_settings") or {}).get(
            "options", {}).get("tf_orphan_policy"),
        "time_sets": {"knots": {"times": k_times.tolist(), "labels": k_labels},
                      "continuous": {"times": c_times.tolist(), "n_log": int(n_log), "n_lin": int(n_lin),
                                     "t_end": float(t_end)}},
        "last_knot": last, "n_extrapolated_points": int(np.sum(union > last)),
        "drive_extrapolation": model.drive_extrapolation, "drive_baseline_tau": model.drive_tau,
        "solver": {"solver": "roadrunner CVODE (the run's SBML model)", **dict(model.solver)},
        "commit": git_commit(), "commit_dirty": _tree_dirty(), "run_commit": model.metadata.get("git_commit"),
        "run_files_sha256": {f: file_sha256(run / f) for f in RUN_FILES if (run / f).is_file()},
        "inputs": model.metadata.get("inputs"),
        "parameter_source": {"run_dir": str(run.resolve()), "file": "model_spec/theta_hat.npy (fitted_plan)",
                             "sha256": file_sha256(run / "model_spec" / "theta_hat.npy")
                             if (run / "model_spec" / "theta_hat.npy").is_file() else None},
        "fit_check": check, "fluxes": bool(export_fluxes), "long_file": long_file,
        "fit_agreement": f"agrees with the fit to solver accuracy (states at the observation times within "
                         f"{FIT_AGREEMENT_REL:g} of the largest state of the fit's own solve; one combined solve)",
    }
    (out / "metadata.json").write_text(json.dumps(to_json_safe(meta), indent=2), encoding="utf-8")
    logger.info("[TimeResolved] wrote %s (%d knot-set times, %d continuous times)", out, k_times.size, c_times.size)
    return out


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of ``python -m phoskintime.networkmodel.sim.time_resolved``."""
    ap = argparse.ArgumentParser(prog="python -m phoskintime.networkmodel.sim.time_resolved",
                                 description="Time-resolved export of a finished networkmodel run (no refit).")
    ap.add_argument("--run-dir", required=True, help="A finished networkmodel run folder (with model_spec/).")
    ap.add_argument("--t-end", type=float, default=None, help="End of the continuous grid (default: last knot).")
    ap.add_argument("--export-fluxes", action="store_true", help="Also write per-reaction fluxes (fluxes.csv).")
    ap.add_argument("--out-dir", default=None, help="Output folder (default: <run-dir>/analysis/time_resolved; a "
                                                    "finished run is not changed).")
    return ap


def main(argv=None) -> int:
    """Command-line entry point: export a finished run and print the output folder.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv``).

    Returns:
        int: 0.
    """
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from phoskintime.common.posthoc import output_dir

    out = export_time_resolved(a.run_dir, out_dir=output_dir("time_resolved", runs=[a.run_dir], out=a.out_dir),
                               t_end=a.t_end, export_fluxes=a.export_fluxes)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
