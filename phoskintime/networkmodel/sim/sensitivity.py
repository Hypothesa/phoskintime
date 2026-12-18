"""Global sensitivity of a fitted model, on sbmlsim's own designs and indices.

What this replaces. `phoskintime.networkmodel.sensitivity` builds a Morris design with SALib, perturbs the fitted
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
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.24731998)):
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
               backend: str | None = None, progress: str | bool | None = None, **integrator):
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
        **integrator: Integrator settings, e.g. ``relative_tolerance``.

    Returns:
        The ``ScanResult``.
    """
    from sbmlsim.simulation import Scan, Simulation
    from sbmlsim.simulator import Simulator

    from phoskintime.config.progress import shown

    sim = Simulator(n_workers=workers, **({"backend": backend} if backend else {}), **integrator)
    model = sim.load(str(sbml))
    scan = Scan(Simulation(start=float(start), end=float(end), steps=int(steps)), [built])
    return sim.run(model, scan, keep=list(keep) if keep else None, progress=shown(progress))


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
        dict: ``{"indices": Chart, "heatmap": Chart}`` and, for a Morris result, ``"morris"``.
    """
    import sbmlsim.sensitivity as S

    out = {"indices": S.plot_indices(result, observable, title=title),
           "heatmap": S.plot_heatmap(result, index, title=title)}
    try:
        out["morris"] = S.plot_morris(result, observable, title=title)
    except (KeyError, ValueError, TypeError):
        pass                      # not a Morris result: it has no mu/sigma to draw
    return out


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
