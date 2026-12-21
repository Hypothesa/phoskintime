"""Run experiments on a fitted model in sbmlsim, with bands over posterior draws (#92).

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/simulation/)
"""
from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.sim.experiments import Experiment, SpecError, apply_structure, parameter_changes, times_for
from phoskintime.networkmodel.sim.model import FittedModel, load, sbml_id

#: integrator settings of every experiment (as the standards archive and the parity checks)
TOLERANCES = {"relative_tolerance": 1e-10, "absolute_tolerance": 1e-12}
QUANTILES = (0.025, 0.5, 0.975)
#: parameter names of PhosKinTime's posterior samples -> SBML id prefixes
def column_sbml_id(col: str, table=None) -> str | None:
    """The SBML id of a parameter column of PhosKinTime's samples (``A_i[<gene>]``, ``Dp_i[<gene>_<site>]``,
    ``tf_scale``), from the model's parameter table (``model.parameter_table``; default: the shipped one); None for a
    column of no group (a noise sd, a smoothing strength)."""
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    table = table or ParameterTable.default()
    m = re.fullmatch(r"(\w+)\[(.+)\]", col)
    if m and m.group(1) in table.ids and table.group(m.group(1)).per != "global":
        return f"{table.group(m.group(1)).sbml}_{sbml_id(m.group(2))}"
    if col in table.ids and table.group(col).per == "global":
        return table.group(col).sbml
    return None


@dataclass
class Result:
    """The result of experiments on one model.

    Attributes:
        model (FittedModel): The model.
        experiments (list): The experiments run.
        trajectories (pd.DataFrame): scenario, time (min), variable, value, fold_change (value / value at the first
            output time).
        bands (pd.DataFrame): scenario, time, variable, q<quantile> columns of the fold change over the draws (empty
            without draws).
        draws (dict): source, n, seed of the draws used (empty without draws).
        engine (dict): runtime and versions.
    """

    model: FittedModel
    experiments: list
    trajectories: pd.DataFrame
    bands: pd.DataFrame = field(default_factory=pd.DataFrame)
    draws: dict = field(default_factory=dict)
    engine: dict = field(default_factory=dict)


def outputs(model: FittedModel) -> list[str]:
    """The reported variables: every state (mRNA, protein forms) and every gene's total protein."""
    rules = model.rules()
    return list(model.species) + sorted(v for v in rules if v.startswith("Ptotal_"))


def engine_record() -> dict:
    """The runtime and its versions (recorded in every experiment bundle)."""
    from importlib.metadata import version

    return {"runtime": "sbmlsim (local)", "sbmlsim": version("sbmlsim"), "sbmlsim_core": version("sbmlsim-core"),
            **TOLERANCES}


def _simulation(times, before, timed):
    from sbmlsim.simulation import Change, Simulation

    t = sorted({float(x) for x in times} | {0.0} | {x for x, _ in timed if x <= max(times)})
    return Simulation(end=t[-1], start=0.0, times=t, preinit_changes=before or None,
                      changes=[Change(x, v) for x, v in timed if x <= t[-1]] or None)


def _simulate_one(simulator, path, model, experiment_times, perturbations, variables, values=None):
    before, timed = parameter_changes(model, perturbations, values)
    res = simulator.simulate(path, _simulation(experiment_times, before, timed))
    cols = list(res.columns)
    arr = np.asarray(res.values, dtype=float)
    want = sorted({float(t) for t in experiment_times})
    time = arr[:, cols.index("time")]
    rows = [int(np.flatnonzero(np.isclose(time, t, rtol=0, atol=1e-9))[-1]) for t in want]
    return np.asarray(want), arr[np.ix_(rows, [cols.index(v) for v in variables])]


def _fold(values):
    base = values[0]
    return values / np.where(np.abs(base) > 1e-12, base, np.nan)


def load_draws(run_dir, source: str = "laplace", n: int = 200, seed: int = 0, protein: str | None = None) -> pd.DataFrame:
    """Posterior draws of a run as SBML parameter values: ``posterior/posterior_samples.csv`` (laplace) or
    ``mcmc/<protein or network>/posterior_samples.csv`` (mcmc); ``n`` rows picked without replacement.

    Raises:
        SpecError: If the run has no such draws.
    """
    run = Path(run_dir)
    if source == "laplace":
        f = run / "posterior" / "posterior_samples.csv"
    elif source == "mcmc":
        f = run / "mcmc" / (protein or "network") / "posterior_samples.csv"
    else:
        raise SpecError(f"draw source must be laplace or mcmc, got {source!r}")
    if not f.is_file():
        raise SpecError(f"{f} not found: the run has no {source} posterior")
    df = pd.read_csv(f)
    out = {}
    for col in df.columns:
        key = column_sbml_id(col)
        if key is not None:
            out[key] = df[col].to_numpy(float)
    d = pd.DataFrame(out)
    if n < len(d):
        d = d.iloc[np.sort(np.random.default_rng(seed).choice(len(d), n, replace=False))].reset_index(drop=True)
    d.attrs = {"source": source, "file": str(f), "n": len(d), "seed": seed}
    return d


def simulate(model, experiments, *, draws: pd.DataFrame | None = None, quantiles=QUANTILES,
             variables=None) -> Result:
    """Run experiments on a fitted model.

    Args:
        model: A ``FittedModel`` or anything ``phoskintime.networkmodel.sim.load`` accepts.
        experiments: An ``Experiment`` or a list.
        draws (pd.DataFrame | None): Parameter draws (columns: SBML parameter ids; ``load_draws``): each experiment is
            also run for every draw and the quantiles of the fold changes are returned as bands.
        quantiles: Quantiles of the bands.
        variables (list | None): Reported variables (default ``outputs``).

    Returns:
        Result: Trajectories of every scenario, and bands when draws are given.
    """
    from sbmlsim.simulator import Simulator

    model = model if isinstance(model, FittedModel) else load(model)
    experiments = [experiments] if isinstance(experiments, Experiment) else list(experiments)
    variables = list(variables or outputs(model))
    if draws is not None:
        unknown = set(draws.columns) - set(model.parameters)
        if unknown:
            raise SpecError(f"draws name parameters the model does not have: {sorted(unknown)[:8]}")
    simulator = Simulator()
    simulator.set_integrator_settings(**TOLERANCES)
    traj, bands = [], []
    with tempfile.TemporaryDirectory(prefix="phoskintime_sim_") as tmp:
        k = 0
        for exp in experiments:
            exp_times = times_for(exp, model)
            for scenario, perts in exp.scenarios():
                path = Path(tmp) / f"s{k}.xml"
                k += 1
                path.write_text(apply_structure(model, perts), encoding="utf-8")
                t, y = _simulate_one(simulator, path, model, exp_times, perts, variables)
                fc = _fold(y)
                traj.append(pd.DataFrame({"scenario": scenario, "time": np.repeat(t, len(variables)),
                                          "variable": np.tile(variables, t.size), "value": y.ravel(),
                                          "fold_change": fc.ravel()}))
                if draws is None or not len(draws):
                    continue
                stack = np.stack([_fold(_simulate_one(simulator, path, model, exp_times, perts, variables,
                                                      values=dict(row))[1]) for row in draws.to_dict("records")])
                q = np.nanquantile(stack, quantiles, axis=0)
                frame = {"scenario": scenario, "time": np.repeat(t, len(variables)),
                         "variable": np.tile(variables, t.size)}
                frame.update({f"q{x:g}": q[i].ravel() for i, x in enumerate(quantiles)})
                bands.append(pd.DataFrame(frame))
    return Result(model=model, experiments=experiments, trajectories=pd.concat(traj, ignore_index=True),
                  bands=pd.concat(bands, ignore_index=True) if bands else pd.DataFrame(),
                  draws=dict(getattr(draws, "attrs", {})) if draws is not None else {}, engine=engine_record())
