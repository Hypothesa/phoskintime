"""Global sensitivity of a fitted model, on sbmlsim's own designs and indices.

What this replaces. `phoskintime.networkmodel.uncertainty.sensitivity` builds a Morris design with SALib, perturbs the fitted
parameters, simulates each point in a pool of its own worker processes, reduces every trajectory to a scalar and
computes the Morris indices itself. sbmlsim-core carries all of that: the designs
(`sbmlsim.simulation.sampling`: `morris`, `sobol`, `fast`, `lhs`, `random`, `local`, `population`), the runner
that evaluates a design (`sbmlsim.simulator.Simulator.run`, threaded by the engine) and the indices over the
result (`sbmlsim.sensitivity`: `morris`, `sobol`, `fast`, `local`), with the confidence intervals of a bootstrap
and without reducing a trajectory to one number first -- an index is computed per observable and per time point.

Why that matters beyond tidiness:

  - **one level of parallelism.** The engine's threads evaluate the design. Nothing here opens a process pool,
    so there is no pool of processes each running a threaded solver.
  - **more than Morris.** Sobol (with second order), FAST, a Latin hypercube, a plain random sample, and the
    local design of a relative step, chosen by name rather than by rewriting the module.
  - **exact local sensitivities.** `sbmlsim.sensitivity.forward` integrates dx/dp with the states (CVODES,
    `CV_STAGGERED`): one simulation where a difference needs ``2k + 1``, and to the tolerance of the integration
    rather than of a step. See `phoskintime.networkmodel.sim.bands.forward_sensitivities`.
  - **the plots come with it** (`plot_morris`, `plot_indices`, `plot_heatmap`), as `sbmlsim_core.chart` charts,
    so a figure is a chart object the caller renders or hands to a page -- not a PNG written beside the run.

The parameters are varied **log-uniformly inside the run's own bounds**, which is what the fit samples its starts
in (`SamplingType.LOGUNIFORM_LHS`), so a design here explores the space the fit explored.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25298577)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [sensitivity](https://matthiaskoenig.github.io/sbmlsim-core/sensitivity/)
    - Morris method ([Morris 1991](https://doi.org/10.1080/00401706.1991.10484804))
    - Sobol indices ([Sobol 2001](https://doi.org/10.1016/S0378-4754(00)00270-6))
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: the designs this module can build, by name
DESIGNS = ("morris", "sobol", "fast", "lhs", "random", "local")
#: how wide a parameter is varied around its fitted value when no bounds are given, as a factor
SPREAD = 2.0
#: the Morris indices of a scan, the columns of ``morris_table``
MORRIS_INDICES = ("mu", "mu_star", "sigma", "mu_star_conf")
#: how a trajectory becomes one number per observable (``scalar_observables``)
REDUCTIONS = ("mean", "max", "min", "last")
#: the file ``write_by_observable`` writes, beside the run's own sensitivity_indices.csv
BY_OBSERVABLE_CSV = "sensitivity_indices_by_observable.csv"


class SensitivityError(ValueError):
    """A design or an index that cannot be computed (the message says what is missing)."""


def bound_distributions(model, parameters, *, lower=None, upper=None, spread: float = SPREAD) -> dict:
    """``{parameter: LogUniform}`` over the run's bounds, or a factor around the fitted value.

    Log-uniform because that is what the fit draws its starts in (`SamplingType.LOGUNIFORM_LHS`), so a design
    explores the space the fit explored rather than a different one.

    Args:
        model: A ``FittedModel``; its ``parameters`` give the fitted values.
        parameters (Sequence[str]): The SBML parameter ids to vary.
        lower (Mapping[str, float] | None): Lower bounds by id; a parameter without one uses ``spread``.
        upper (Mapping[str, float] | None): Upper bounds by id.
        spread (float): The factor above and below the fitted value when a bound is missing.

    Returns:
        dict: The distributions, for a design of `sbmlsim.simulation.sampling`.

    Raises:
        SensitivityError: A parameter the model does not carry, or one whose fitted value is not positive.
    """
    from sbmlsim.simulation.sampling import LogUniform

    out = {}
    for pid in parameters:
        if pid not in model.parameters:
            raise SensitivityError(f"the model has no parameter {pid!r}")
        value = float(model.parameters[pid])
        lo = float((lower or {}).get(pid, value / float(spread)))
        hi = float((upper or {}).get(pid, value * float(spread)))
        if not (0.0 < lo < hi):
            raise SensitivityError(f"{pid}: a log-uniform range needs 0 < lower < upper, got [{lo}, {hi}]")
        out[pid] = LogUniform(lower=lo, upper=hi)
    return out


def design(kind: str, distributions, n: int, *, seed: int = 0, levels: int = 4, second_order: bool = False,
           delta: float = 0.1, model=None, simulation=None):
    """One design of `sbmlsim.simulation.sampling`, by name.

    Args:
        kind (str): One of ``DESIGNS``. ``morris`` takes ``n`` as its trajectories, the rest as their points,
            and ``local`` ignores it (it is one point per parameter, both ways).
        distributions (Mapping): ``{parameter: Distribution}`` from ``bound_distributions``.
        n (int): Trajectories (morris) or points (the rest).
        seed (int): Seed of the design.
        levels (int): Levels of the Morris grid.
        second_order (bool): Sobol: compute the second-order indices too.
        delta (float): Local: the relative step.
        model: The model, which ``local`` needs and the others may use for their domains.
        simulation: The simulation the design belongs to, when the design needs it.

    Returns:
        sbmlsim.simulation.Dimension: The design.

    Raises:
        SensitivityError: An unknown design, or ``local`` without a model.
    """
    from sbmlsim.simulation import sampling

    if kind not in DESIGNS:
        raise SensitivityError(f"unknown design {kind!r}; known: {', '.join(DESIGNS)}")
    common = {"model": model, "simulation": simulation}
    if kind == "local":
        if model is None:
            raise SensitivityError("the local design needs the model whose targets it steps")
        return sampling.local(list(distributions), float(delta), model=model, simulation=simulation)
    if kind == "morris":
        return sampling.morris(distributions, int(n), levels=int(levels), seed=int(seed), **common)
    if kind == "sobol":
        return sampling.sobol(distributions, int(n), seed=int(seed), second_order=bool(second_order), **common)
    if kind == "fast":
        return sampling.fast(distributions, int(n), seed=int(seed), **common)
    if kind == "lhs":
        return sampling.lhs(distributions, int(n), seed=int(seed), **common)
    return sampling.random(distributions, int(n), seed=int(seed), **common)


def indices(kind: str, result, *, observables=None, conf_level: float = 0.95, num_resamples: int = 100):
    """The sensitivity indices of a scan's result, by the design that produced it.

    An index is computed per observable and per time point: nothing is reduced to one scalar first, which is
    what the module this replaces had to do before it could call SALib.

    Args:
        kind (str): The design the result came from (``DESIGNS``).
        result: The ``ScanResult`` of `sbmlsim.simulator.Simulator.run`.
        observables (Sequence[str] | None): Keep only these; None keeps every variable of the result.
        conf_level (float): Confidence level of the bootstrap intervals.
        num_resamples (int): Bootstrap resamples.

    Returns:
        sbmlsim.sensitivity.SensitivityResult: The indices.

    Raises:
        SensitivityError: An unknown design.
    """
    import sbmlsim.sensitivity as S

    if kind not in DESIGNS:
        raise SensitivityError(f"unknown design {kind!r}; known: {', '.join(DESIGNS)}")
    if kind in ("lhs", "random"):
        raise SensitivityError(f"{kind} is a sample, not a design with indices; use sobol, fast, morris or local")
    if kind == "local":
        return S.local(result, observables=list(observables) if observables else None)
    fn = {"morris": S.morris, "sobol": S.sobol, "fast": S.fast}[kind]
    return fn(result, observables=list(observables) if observables else None,
              conf_level=float(conf_level), num_resamples=int(num_resamples))


def run_design(sbml, built, *, end: float, start: float = 0.0, steps: int = 96, keep=None, workers: int | None = None,
               backend: str | None = None, progress: str | bool | None = None, observables=None, simulation=None,
               **integrator):
    """Evaluate a design and return its ``ScanResult``.

    The engine's own threads evaluate the points (`Simulator.run`). Nothing here opens a process pool: a pool of
    processes each running a threaded solver is how a machine ends up oversubscribed.

    Args:
        sbml (str | Path): The model.
        built: The design, from ``design``.
        end (float): Last output time.
        start (float): First output time.
        steps (int): Output steps.
        keep (Sequence[str] | None): Variables to keep; None keeps the model's selections.
        workers (int | None): Engine threads; None lets the engine choose.
        backend (str | None): ``native-jit`` | ``native-c`` | ``native-tiered``; None for the engine's default.
        progress (str | bool | None): What the engine shows while it evaluates the points, see
            `phoskintime.config.progress.shown`; None follows the run's setting (SBMLSIM_PROGRESS).
        observables (Sequence | None): What the run computes from every simulation
            (`sbmlsim.simulation.observables`), e.g. the scalar reductions of ``scalar_observables``; None leaves
            the model's selections as the result's variables.
        simulation (sbmlsim.simulation.Simulation | None): The simulation the points share; None builds one from
            ``start``, ``end`` and ``steps``. A design built for a simulation (``design(..., simulation=sim)``)
            is evaluated with that same object.
        **integrator: Integrator settings, e.g. ``relative_tolerance``.

    Returns:
        The ``ScanResult``.
    """
    from sbmlsim.simulation import Scan, Simulation
    from sbmlsim.simulator import Simulator

    from phoskintime.config.progress import shown

    sim = Simulator(n_workers=workers, **({"backend": backend} if backend else {}), **integrator)
    model = sim.load(str(sbml))
    tc = simulation if simulation is not None else Simulation(start=float(start), end=float(end), steps=int(steps))
    scan = Scan(tc, [built])
    return sim.run(model, scan, list(observables) if observables else None, keep=list(keep) if keep else None,
                   progress=shown(progress))


def charts(result, observable: str, *, index: str = "mu_star", title: str | None = None) -> dict:
    """The library's own figures of a sensitivity result, as `sbmlsim_core.chart` charts.

    A chart is an object the caller renders where it belongs -- a page, a report, a file if it asks -- rather
    than a PNG written beside the run. `phoskintime-vis` and the Explorer are where a figure of this project is
    looked at.

    Args:
        result: A ``SensitivityResult``.
        observable (str): The observable to draw.
        index (str): The index a heatmap draws, e.g. ``mu_star`` for Morris or ``S1`` for Sobol.
        title (str | None): Title of the charts.

    Returns:
        dict: ``{"heatmap": Chart}``, with ``"indices"`` for a Sobol or FAST result and ``"morris"`` for a Morris one.
    """
    import sbmlsim.sensitivity as S

    out = {"heatmap": S.plot_heatmap(result, index, title=title)}
    try:
        out["indices"] = S.plot_indices(result, observable, title=title)
    except (KeyError, ValueError, TypeError):
        pass                      # not a Sobol or FAST result: it has no S1/ST to draw
    try:
        out["morris"] = S.plot_morris(result, observable, title=title)
    except (KeyError, ValueError, TypeError):
        pass                      # not a Morris result: it has no mu/sigma to draw
    return out


def scalar_observables(model, names=None, *, reduce: str = "mean", end: float | None = None) -> list:
    """One scalar observable per name: a reduction of its trajectory over the time of a simulation.

    The indices of `sbmlsim.sensitivity` are computed per observable; an observable that is a timecourse carries
    an index per time point, and only a **scalar** observable gives the one row per (parameter, observable) that
    ``morris_table`` writes. These are the reductions sbmlsim's formulas offer
    (`sbmlsim.simulator.formula`): ``mean`` (the time-weighted mean), ``max``, ``min`` and ``last`` (the value at
    the last output time, ``at(x, end)``).

    Args:
        model: A ``FittedModel`` (`phoskintime.networkmodel.sim.model`); its ``species`` are the default names.
        names (Sequence[str] | Mapping[str, str] | None): The observables. A sequence gives the selections to
            reduce, each one its own observable, e.g. species ids; a mapping gives ``{id: expression}``, so a sum
            of species (a protein's total amount) is one observable. None takes every state of the model.
        reduce (str): The reduction, one of ``REDUCTIONS``.
        end (float | None): The time of ``last``; required for it.

    Returns:
        list: The ``sbmlsim.simulation.observables.Formula`` observables, in the order of ``names``.

    Raises:
        SensitivityError: An unknown reduction, ``last`` without ``end``, or no name at all.
    """
    from sbmlsim.simulation.observables import Formula

    if reduce not in REDUCTIONS:
        raise SensitivityError(f"unknown reduction {reduce!r}; known: {', '.join(REDUCTIONS)}")
    if reduce == "last" and end is None:
        raise SensitivityError("the reduction 'last' needs the last output time (end)")
    if names is None:
        items = {f"{s}__{reduce}": str(s) for s in model.species}
    elif isinstance(names, dict):
        items = {str(k): str(v) for k, v in names.items()}
    else:
        items = {f"{s}__{reduce}": str(s) for s in names}
    if not items:
        raise SensitivityError("no observable: the model has no state, or the names are empty")
    return [Formula(id=oid, formula=(f"at({expr}, {float(end)})" if reduce == "last" else f"{reduce}({expr})"))
            for oid, expr in items.items()]


def morris_table(result, *, indices=MORRIS_INDICES):
    """The Morris indices of every scalar observable as one table, a row per parameter and observable.

    The indices are read as they are (`SensitivityResult.index`), never averaged over the observables: an
    elementary effect is linear in the observable, so ``mu`` adds under a weighted sum of observables, but
    ``mu_star`` only obeys a triangle inequality and ``sigma`` would need the covariance across observables. That
    is why this is a table of its own and not a column of ``sensitivity_indices.csv``, whose rows are the indices
    of the run's single scalar response (`phoskintime.networkmodel.uncertainty.sensitivity`).

    Args:
        result: A ``SensitivityResult`` of a Morris design.
        indices (Sequence[str]): The indices to read, the columns of the table.

    Returns:
        pandas.DataFrame: ``Parameter``, ``observable`` and one column per index, sorted by observable and then by
        ``mu_star`` descending.

    Raises:
        SensitivityError: The result has no scalar observable with these indices, or an index is spread over more
            than (parameter, observable).
    """
    import pandas as pd

    frames = {}
    for name in indices:
        try:
            da = result.index(name)
        except (KeyError, ValueError) as exc:
            raise SensitivityError(f"the result has no scalar observable with the index {name!r}: {exc}") from exc
        if tuple(da.dims) != ("parameter", "observable"):
            raise SensitivityError(f"the index {name!r} is spread over {tuple(da.dims)}; a table of one row per "
                                   f"parameter and observable needs scalar observables (see scalar_observables)")
        frames[name] = da.to_series()
    out = pd.DataFrame(frames).reset_index()
    out = out.rename(columns={"parameter": "Parameter"})
    out["Parameter"] = out["Parameter"].astype(str)
    out["observable"] = out["observable"].astype(str)
    sort = ["observable"] + (["mu_star"] if "mu_star" in out.columns else [])
    return out.sort_values(sort, ascending=[True] + [False] * (len(sort) - 1)).reset_index(drop=True)


def by_observable(sbml, parameters, *, observables=None, reduce: str = "mean", trajectories: int = 10,
                  levels: int = 4, seed: int = 0, start: float = 0.0, end: float = 120.0, steps: int = 96,
                  lower=None, upper=None, spread: float = SPREAD, conf_level: float = 0.95,
                  num_resamples: int = 100, workers: int | None = None, backend: str | None = None,
                  progress: str | bool | None = None, **integrator):
    """Morris indices of a fitted model per parameter **and observable**, in sbmlsim.

    One Morris design over ``parameters`` (log-uniform in the bounds, see ``bound_distributions``), one scan of
    ``trajectories * (len(parameters) + 1)`` simulations, and the indices of every observable of that one scan
    (`sbmlsim.sensitivity.morris`), each a scalar reduction of its trajectory (``scalar_observables``). It is a
    second analysis beside `phoskintime.networkmodel.uncertainty.sensitivity`, which reduces a whole simulation to one number
    before it analyses it, and it leaves that one alone.

    Args:
        sbml (str | Path): The model (an SBML file, a run folder or a bundle; `phoskintime.networkmodel.sim.model`).
        parameters (Sequence[str]): The SBML parameter ids to vary.
        observables (Sequence[str] | Mapping[str, str] | Sequence | None): The observables; strings or a mapping
            are reduced by ``scalar_observables``, ready-made observables are taken as they are, None takes every
            state of the model.
        reduce (str): How a trajectory becomes one number per observable (``REDUCTIONS``).
        trajectories (int): Morris trajectories.
        levels (int): Levels of the Morris grid.
        seed (int): Seed of the design and of the bootstrap.
        start (float): First output time.
        end (float): Last output time.
        steps (int): Output steps.
        lower (Mapping[str, float] | None): Lower bounds by parameter id; a parameter without one uses ``spread``.
        upper (Mapping[str, float] | None): Upper bounds by parameter id.
        spread (float): The factor above and below the fitted value when a bound is missing.
        conf_level (float): Confidence level of the bootstrap intervals of ``mu_star_conf``.
        num_resamples (int): Bootstrap resamples.
        workers (int | None): Engine threads; None lets the engine choose.
        backend (str | None): The backend the model is compiled with; None for the engine's default.
        progress (str | bool | None): What the engine shows while it evaluates the points.
        **integrator: Integrator settings, e.g. ``relative_tolerance``.

    Returns:
        tuple: The table of ``morris_table`` and the ``SensitivityResult`` it was read from (the charts of
        ``morris_charts`` are drawn from the result).

    Raises:
        SensitivityError: A parameter the model does not carry, a parameter whose range is not positive, or a
            result without scalar observables.
    """
    from sbmlsim.simulation import Simulation

    from phoskintime.networkmodel.sim.model import load as load_model

    model = load_model(sbml)
    names = list(parameters)
    if not names:
        raise SensitivityError("no parameter to vary")
    distributions = bound_distributions(model, names, lower=lower, upper=upper, spread=spread)
    given = None if observables is None or isinstance(observables, dict) else list(observables)
    obs = (given if given and all(hasattr(o, "id") for o in given)     # ready-made observables, taken as they are
           else scalar_observables(model, observables, reduce=reduce, end=end))
    simulation = Simulation(start=float(start), end=float(end), steps=int(steps))
    built = design("morris", distributions, int(trajectories), seed=int(seed), levels=int(levels),
                   model=Path(model.source), simulation=simulation)
    result = run_design(model.source, built, start=start, end=end, steps=steps, keep=[o.id for o in obs],
                        observables=obs, simulation=simulation, workers=workers, backend=backend,
                        progress=progress, **integrator)
    si = indices("morris", result, conf_level=float(conf_level), num_resamples=int(num_resamples))
    return morris_table(si), si


def write_by_observable(table, out_dir, *, name: str = BY_OBSERVABLE_CSV) -> Path:
    """Write the per-observable table beside a run's other sensitivity files.

    Args:
        table (pandas.DataFrame): The table of ``morris_table``.
        out_dir (str | Path): The folder (created).
        name (str): The file name.

    Returns:
        Path: The written file.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    table.to_csv(path, index=False)
    return path


def morris_charts(result, observable: str | None = None, *, index: str = "mu_star", observables=None,
                  title: str | None = None) -> dict:
    """The library's own figures of a Morris result, as `sbmlsim_core.chart` charts.

    A chart is an object a caller renders where it belongs -- the Explorer, a page, a report -- next to the PNGs
    `phoskintime.networkmodel.uncertainty.sensitivity` writes, never in place of them. ``save_charts`` writes one as the JSON
    of the figure contract (`sbmlsim_core.chart`: ``Chart.save`` takes ``.svg``, ``.png`` and ``.json``).

    `sbmlsim.sensitivity.plot_indices` is not here: it draws the S1 and ST of a Sobol or FAST analysis, which a
    Morris result does not have.

    Args:
        result: A ``SensitivityResult`` of a Morris design.
        observable (str | None): The observable of the mu/sigma scatter; None leaves it out.
        index (str): The index the heatmap draws, e.g. ``mu_star``.
        observables (Sequence[str] | None): The observables of the heatmap; None takes every scalar one.
        title (str | None): Title of the charts.

    Returns:
        dict: ``{"heatmap": Chart}`` and, with an observable, ``"morris"``.
    """
    import sbmlsim.sensitivity as S

    out = {"heatmap": S.plot_heatmap(result, index, observables=list(observables) if observables else None,
                                     title=title)}
    if observable is not None:
        out["morris"] = S.plot_morris(result, observable, title=title)
    return out


def save_charts(charts: dict, out_dir, *, prefix: str = "sensitivity_by_observable", suffix: str = ".json") -> dict:
    """Write the charts of ``morris_charts`` as files, ``<prefix>_<name><suffix>``.

    Args:
        charts (dict): The charts, by name.
        out_dir (str | Path): The folder (created).
        prefix (str): First part of every file name.
        suffix (str): ``.json`` (the figure contract's spec), ``.svg`` or ``.png``; what ``Chart.save`` takes.

    Returns:
        dict: ``{name: Path}``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {name: Path(chart.save(out / f"{prefix}_{name}{suffix}")) for name, chart in charts.items()}


def population_design(function, covariates, n: int, *, seed: int = 0, method: str = "random", model=None,
                      simulation=None):
    """A population of the model: parameters drawn from covariates through ``function``.

    `sbmlsim.simulation.sampling.population` draws the covariates and maps each draw to model values, so a
    population is a design like any other and is evaluated by ``run_design``.

    Args:
        function (Callable): ``{covariate: value} -> {parameter: value}``.
        covariates (Mapping): ``{covariate: Distribution}``.
        n (int): Members.
        seed (int): Seed of the draws.
        method (str): How the covariates are drawn, e.g. ``random`` or ``lhs``.
        model: The model, when the draws need it.
        simulation: The simulation the design belongs to.

    Returns:
        sbmlsim.simulation.Dimension: The population.
    """
    from sbmlsim.simulation import sampling

    return sampling.population(function, covariates, int(n), seed=int(seed), method=str(method),
                               model=model, simulation=simulation)
