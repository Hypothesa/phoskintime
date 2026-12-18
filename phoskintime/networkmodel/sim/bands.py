"""Error bands for the curves of a fitted model, from the uncertainty a run already carries.

Two ways to push parameter uncertainty forward onto a trajectory, both without refitting:

**A, the ensemble (Monte Carlo).** Simulate the model once per parameter vector of an ensemble and take
pointwise percentiles over the simulations. It assumes nothing about how the states depend on the parameters,
costs one solve per member, and is as good as the ensemble it is given.

**B, linear propagation (the delta method).** Take the state sensitivities ``S(t) = dx(t)/dtheta`` and read the
variance off them, ``Var[x(t)] ~ S(t) . Sigma . S(t)^T``. It is a first-order approximation -- exact only where
the trajectory is linear in the parameters over the width of ``Sigma`` -- and without AMICI the sensitivities
come from central differences, which costs ``2 * n_free`` solves. With 308 free parameters that is ten times
the ensemble's bill, so B is the expensive one here, not the cheap one.

What the band means, and does not
---------------------------------
The only uncertainty a PhosKinTime run stores is its multistart: ``optimization/multistart_parameters.csv``
holds every start's final parameter vector. There is no Hessian, no Fisher information, no profile and no
posterior sample in a run folder. So an ensemble built here is an ensemble of **optimiser endpoints**, and a
band from it says *how far the good fits that were found disagree*, not *where the parameters probably lie*.
It is not a credible interval and must not be read or labelled as one.

For the TNBC runs it is also wide for a reason worth knowing: all 64 starts of
``results_tnbc_m0_distributive`` land within 1e-3 of the same objective while their vectors differ by over 4
in the fitted scale, which is practical non-identifiability. The flat directions dominate whatever band comes
out of them. Recorded in ``KNOWN_ISSUES.md``; the fix is the owner's.

A Hessian, a profile set or a posterior sample would all slot in as ``cov`` or as ``thetas`` without changing
anything below, and would make the band mean what a reader expects it to mean.

See Also:
    - `sbmlsim.simulation.sampling`: `posterior_parameters`, `profile_parameters`, `parameter_distributions`,
      which write distributions into the SBML so the browser draws its own band per knob setting.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

#: the central mass a band covers, as a probability
LEVEL = 0.9
#: how much of the diagonal to mix into a sample covariance, so a rank-deficient one can still be used
SHRINK = 0.1
#: the widest lognormal sigma whose variance is still a number, as sbmlsim bounds it
#: (`sbmlsim.simulation.sampling.MAX_SIGMA`); wider than this and `expm1(sigma**2)` overflows
MAX_SIGMA = 26.0


class BandError(ValueError):
    """A band that cannot be computed (the message says what the run is missing)."""


def z_for(level: float = LEVEL) -> float:
    """The two-sided normal quantile of ``level`` (0.9 -> 1.6449)."""
    if not 0.0 < level < 1.0:
        raise BandError(f"a level is a probability strictly between 0 and 1, not {level!r}")
    return float(NormalDist().inv_cdf(0.5 + level / 2.0))


def read_ensemble(run_dir, *, converged_only: bool = True) -> tuple:
    """The parameter ensemble a run stores, as ``(theta_hat, thetas, names, free)``.

    The columns of ``optimization/multistart_parameters.csv`` are ``start_id, seed, success``, then one per
    parameter in the order of ``model_spec/spec.json``'s ``parameter_names``, then ``selected_best``. The order
    is checked against that list rather than assumed.

    Args:
        run_dir (Path | str): The run folder.
        converged_only (bool): Keep only the starts the optimiser reported as successful. Half of a typical
            multistart did not converge, and a vector the optimiser abandoned is not an estimate of anything.

    Returns:
        tuple: ``(theta_hat (n,), thetas (m, n), names (n,), free (n,) of bool)``.

    Raises:
        BandError: The run carries no multistart, or its columns do not match the parameter names.
    """
    run = Path(run_dir)
    spec_path = run / "model_spec" / "spec.json"
    csv_path = run / "optimization" / "multistart_parameters.csv"
    hat_path = run / "model_spec" / "theta_hat.npy"
    for p in (spec_path, csv_path, hat_path):
        if not p.is_file():
            raise BandError(f"{run.name} carries no {p.relative_to(run)}: there is no uncertainty to push forward")
    names = list(json.loads(spec_path.read_text(encoding="utf-8"))["parameter_names"])
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise BandError(f"{csv_path.name} has no start in it")
    missing = [n for n in names if n not in rows[0]]
    if missing:
        raise BandError(f"{csv_path.name} is missing {len(missing)} of the parameters of spec.json "
                        f"(first: {missing[0]})")
    keep = [r for r in rows if (not converged_only or str(r.get("success", "")).strip().lower() == "true")]
    if len(keep) < 2:
        raise BandError(f"{csv_path.name} holds {len(keep)} converged start(s); a band needs at least two")
    thetas = np.array([[float(r[n]) for n in names] for r in keep], dtype=float)
    theta_hat = np.load(hat_path).astype(float)
    if theta_hat.shape != (len(names),):
        raise BandError(f"theta_hat has {theta_hat.shape} for {len(names)} parameter names")
    mask_path = run / "model_spec" / "fixed_mask.npy"
    fixed = np.load(mask_path).astype(bool) if mask_path.is_file() else np.zeros(len(names), dtype=bool)
    return theta_hat, thetas, names, ~fixed


def multistart_draws(run_dir, *, converged_only: bool = True, n: int | None = None, seed: int = 0):
    """The multistart ensemble as a draws frame `sim.simulate` accepts: columns are SBML parameter ids.

    This is the same column mapping `sim.load_draws` applies to a posterior sample
    (``group[target]`` -> ``<prefix>_<sbml id>``, `phoskintime.networkmodel.sim.run._GROUPS`), reused rather
    than rewritten, so an ensemble from the multistart reaches `sim.simulate` by exactly the route a posterior
    would. Method A is then the project's own band code, not a second implementation of it.

    One step `load_draws` does not need: ``multistart_parameters.csv`` holds the **raw optimiser coordinate**,
    bit-identical to ``theta_hat.npy`` in its ``selected_best`` row, while a posterior sample is already in the
    units of the model. The run's own coordinate is read with
    `phoskintime.networkmodel.model.parameterisation.set_mode_from_run` and undone with ``to_physical_np``, which for
    these runs is a softplus and not a logarithm. Checked against the model: the transform reproduces 1093 of
    the 1094 SBML parameter values of `results_tnbc_m0_distributive` exactly, and disagrees with none.

    The frame carries the same ``attrs`` as `load_draws`, with ``source="multistart"`` so a reader can tell
    where a band came from -- which matters, because these are optimiser endpoints and not posterior draws.

    Args:
        run_dir (Path | str): The run folder.
        converged_only (bool): Keep only the starts the optimiser reported as successful.
        n (int | None): At most this many members, sampled without replacement; None keeps all.
        seed (int): The seed of that sampling.

    Returns:
        pandas.DataFrame: One row per member, one column per SBML parameter.

    Raises:
        BandError: The run carries no usable multistart, or none of its columns is a known parameter group.
    """
    import re

    import pandas as pd

    from phoskintime.networkmodel.model import parameterisation as coordinate
    from phoskintime.networkmodel.sim.model import sbml_id
    from phoskintime.networkmodel.sim.run import _GROUPS

    _hat, thetas, names, _free = read_ensemble(run_dir, converged_only=converged_only)
    coordinate.set_mode_from_run(run_dir)          # softplus or log, as the run itself recorded it
    physical = coordinate.to_physical_np(thetas)   # the optimiser's coordinate is not the model's value
    out = {}
    for col, values in zip(names, physical.T):
        m = re.fullmatch(r"(\w+)\[(.+)\]", col)
        if m and m.group(1) in _GROUPS:
            out[f"{_GROUPS[m.group(1)]}_{sbml_id(m.group(2))}"] = values
        elif col == "tf_scale":
            out[col] = values
    if not out:
        raise BandError(f"no column of the multistart of {Path(run_dir).name} is a known parameter group "
                        f"({', '.join(sorted(_GROUPS))})")
    frame = pd.DataFrame(out)
    if n is not None and n < len(frame):
        pick = np.sort(np.random.default_rng(seed).choice(len(frame), int(n), replace=False))
        frame = frame.iloc[pick].reset_index(drop=True)
    frame.attrs = {"source": "multistart", "run": str(run_dir), "n": len(frame), "seed": seed,
                   "converged_only": bool(converged_only)}
    return frame


def posterior_covariance(run_dir, *, parameters=None) -> tuple:
    """The covariance of the fit's Laplace posterior: the Σ of the delta method, properly.

    This is what method B should be fed. `phoskintime.networkmodel.uncertainty.posterior_sbmlsim` writes it with
    `sbmlsim.fit.posterior.posterior_laplace`: the precision ``J'J/σ² + H_prior`` at the MAP, with ``J`` the
    jacobian of the residuals, inverted. It is the curvature of the negative log posterior, so unlike a
    covariance estimated from an ensemble it needs no shrinking and has no member count to run out of.

    The covariance is in **the space the optimizer searched** (`ParameterPosterior.scales`): a parameter on a
    logarithmic scale is a log-normal of its value, so its row and column are in ln θ. A jacobian multiplied
    into it must be in the same coordinates -- `phoskintime.networkmodel.uncertainty.sensitivity_matrix.central_jacobian`
    differentiates in φ = ln θ, which matches a log scale and *not* a linear one. `scales` is returned so a
    caller can check rather than assume.

    Args:
        run_dir (Path | str): The run folder; the posterior is read from ``posterior/posterior.json``.
        parameters (list | None): Keep only these parameter ids, in this order; None keeps all.

    Returns:
        tuple: ``(covariance (k, k), pids (k,), scales (k,), values (k,))``.

    Raises:
        BandError: The run has no posterior, or none of ``parameters`` is in it. The message names what to run,
            because the posterior is a step of the fit and not something this module can produce.
    """
    from sbmlsim.fit.posterior import POSTERIOR_FILE, ParameterPosterior

    run = Path(run_dir)
    path = run / "posterior" / POSTERIOR_FILE
    if not path.is_file():
        raise BandError(
            f"{run.name} has no posterior/{POSTERIOR_FILE}: there is no covariance of the fit to propagate. "
            f"It is written by `phoskintime.networkmodel.uncertainty.posterior_sbmlsim.run_posterior`, which needs the fit's "
            f"observation_model to be log_fc_gaussian -- the legacy linear_fc_mse data term is no likelihood, so "
            f"it has no curvature to take."
        )
    post = ParameterPosterior.read(path)
    pids = list(post.pids)
    cov = np.asarray(post.covariance, dtype=float)
    scales = [str(x) for x in (post.scales or [""] * len(pids))]
    values = np.asarray(post.values, dtype=float)
    if cov.shape != (len(pids), len(pids)):
        raise BandError(f"the posterior of {run.name} has a {cov.shape} covariance for {len(pids)} parameters")
    if parameters is None:
        return cov, pids, scales, values
    want = [p for p in parameters if p in set(pids)]
    if not want:
        raise BandError(f"none of the {len(list(parameters))} parameters asked for is in the posterior of {run.name}")
    at = {p: i for i, p in enumerate(pids)}
    take = np.array([at[p] for p in want])
    return cov[np.ix_(take, take)], want, [scales[i] for i in take], values[take]


def covariance(thetas, *, shrink: float = SHRINK) -> np.ndarray:
    """The sample covariance of an ensemble, with a little of its diagonal mixed back in.

    An ensemble of ``m`` vectors spans at most ``m - 1`` directions, so in more dimensions than that its
    covariance is singular and the delta method reads a variance of exactly zero along every direction the
    ensemble happens not to cover. Shrinking towards the diagonal
    (``(1 - s) * S + s * diag(S)``, Ledoit-Wolf's form with a fixed intensity) keeps those directions from
    vanishing without inventing correlations. ``shrink=0`` gives the plain sample covariance.

    Args:
        thetas (ndarray): ``(m, n)``, one row per ensemble member.
        shrink (float): How much of the diagonal to mix in, in ``[0, 1]``.

    Returns:
        ndarray: ``(n, n)``, symmetric and positive semi-definite.

    Raises:
        BandError: Fewer than two members, or a shrink outside [0, 1].
    """
    t = np.asarray(thetas, dtype=float)
    if t.ndim != 2 or t.shape[0] < 2:
        raise BandError(f"a covariance needs at least two members, got {t.shape}")
    if not 0.0 <= shrink <= 1.0:
        raise BandError(f"shrink is a fraction, not {shrink!r}")
    s = np.cov(t, rowvar=False)
    s = np.atleast_2d(s)
    if shrink == 0.0:
        return s
    return (1.0 - shrink) * s + shrink * np.diag(np.diag(s))


def distribution_formulas(draws, *, tol: float = 0.0) -> dict:
    """A distrib formula for every parameter of a draws frame that moves.

    The grammar is `sbmlsim.distrib`'s: ``lognormal(mu, sigma)`` with mu and sigma of the natural logarithm, or
    ``normal(mean, sd)``. A parameter whose draws are all positive gets the lognormal -- every rate and scale of
    this model is positive, and a normal wide enough to describe a 300 % spread would put mass below zero.

    Args:
        draws (pandas.DataFrame): One row per ensemble member, one column per SBML parameter, in model units.
        tol (float): Treat a spread at or below this as no movement; such a parameter gets no distribution.

    Returns:
        dict: ``{parameter id: formula}``, only for the parameters that move.
    """
    values = draws.to_numpy(dtype=float)
    moves = varying(values, tol=tol)
    out = {}
    for pid, column, use in zip(draws.columns, values.T, moves):
        if not use or not np.all(np.isfinite(column)):
            continue
        if np.all(column > 0.0):
            logs = np.log(column)
            mu, sigma = float(logs.mean()), float(logs.std(ddof=1))
            if 0.0 < sigma < MAX_SIGMA:
                out[str(pid)] = f"lognormal({mu!r}, {sigma!r})"
                continue
        mean, sd = float(column.mean()), float(column.std(ddof=1))
        if sd > 0.0:
            out[str(pid)] = f"normal({mean!r}, {sd!r})"
    return out


def write_distributions(sbml_in, sbml_out, formulas, *, name: str = "multistart") -> int:
    """Write distrib uncertainties into a copy of a model, so a reader draws its own band.

    This is what makes a band *live*. sbmlsim-web samples the distributions the SBML carries and runs the draws
    in the browser, in the same request as the curve, so a band reappears whenever a knob moves -- the bundle
    carries the recipe, not the band. Nothing else in the library can produce a band that follows a knob.

    Each parameter gets an `Uncertainty` holding one `UncertParameter` of the type
    ``DISTRIB_UNCERTTYPE_DISTRIBUTION`` whose math is the formula, which is the shape
    `sbmlsim.simulation.sampling.parameter_distributions` reads back. The uncertainties share ``name``, which
    that library reports as the provenance of a band.

    **The draws are independent.** distrib states one distribution per parameter and carries no correlation; a
    correlation reaches a Latin hypercube only as an argument of `uncertainty_dimension`, which the bundle
    export does not take from the file. Where the uncertainty of a fit lies in correlated directions -- and for
    a non-identifiable model it does -- independent marginals explore combinations the data rule out, so the
    band is wider than the ensemble's own spread. Method B, which takes the full covariance, is the check on
    how much wider.

    Args:
        sbml_in (Path | str): The model to read.
        sbml_out (Path | str): Where to write the copy; the input is never modified.
        formulas (dict): ``{parameter id: formula}``, from `distribution_formulas`.
        name (str): The name the uncertainties share, as provenance.

    Returns:
        int: How many parameters were given a distribution.

    Raises:
        BandError: The file has no model, a parameter is not in it, or libsbml refuses the result.
    """
    import libsbml

    doc = libsbml.readSBMLFromFile(str(sbml_in))
    model = doc.getModel()
    if model is None:
        raise BandError(f"{sbml_in} holds no SBML model")
    doc.enablePackage(libsbml.DistribExtension.getXmlnsL3V1V1(), "distrib", True)
    doc.setPackageRequired("distrib", True)
    written = 0
    for pid, formula in formulas.items():
        parameter = model.getParameter(pid)
        if parameter is None:
            raise BandError(f"the model has no parameter {pid!r} to give a distribution to")
        plugin = parameter.getPlugin("distrib")
        if plugin is None:
            raise BandError("libsbml was built without the distrib package")
        uncertainty = plugin.createUncertainty()
        uncertainty.setName(name)
        child = uncertainty.createUncertParameter()
        child.setType(libsbml.DISTRIB_UNCERTTYPE_DISTRIBUTION)
        math = libsbml.parseL3Formula(formula)
        if math is None:
            raise BandError(f"{formula!r} is no formula libsbml can read for {pid}")
        child.setMath(math)
        written += 1
    if libsbml.writeSBMLToFile(doc, str(sbml_out)) != 1:
        raise BandError(f"libsbml refused to write {sbml_out}")
    return written


def varying(values, *, tol: float = 0.0) -> np.ndarray:
    """Which coordinates of an ensemble actually move, as a boolean mask.

    A fixed parameter has the same value in every member, so its variance is exactly zero and no amount of
    shrinking towards the diagonal lifts it: the covariance keeps a null space as wide as the fixed block. On a
    TNBC run that is 786 of 1094 coordinates, and the delta method would differentiate every one of them for a
    sensitivity that is structurally zero. Restricting to the movers makes the covariance positive definite and
    cuts the differences from ``2 * 1094`` solves to ``2 * 306``.

    Args:
        values (ndarray): ``(m, n)``, one row per member.
        tol (float): Treat a spread at or below this as no movement.

    Returns:
        ndarray: ``(n,)`` of bool.
    """
    v = np.asarray(values, dtype=float)
    if v.ndim != 2:
        raise BandError(f"an ensemble is two-dimensional, got {v.shape}")
    return (np.nanmax(v, axis=0) - np.nanmin(v, axis=0)) > tol


def percentile_band(draws, *, level: float = LEVEL) -> tuple:
    """Method A's reduction: the pointwise percentiles of a set of simulated curves.

    Args:
        draws (ndarray): ``(m, nt)``, one simulated curve per ensemble member.
        level (float): The central mass the band covers.

    Returns:
        tuple: ``(low, median, high)``, each ``(nt,)``, with NaN wherever fewer than two members are finite.

    Raises:
        BandError: Fewer than two members.
    """
    y = np.asarray(draws, dtype=float)
    if y.ndim != 2 or y.shape[0] < 2:
        raise BandError(f"a percentile band needs at least two curves, got {y.shape}")
    q = [50.0 * (1.0 - level), 50.0, 50.0 * (1.0 + level)]
    enough = np.isfinite(y).sum(axis=0) >= 2
    with np.errstate(invalid="ignore"):
        out = np.nanpercentile(np.where(np.isfinite(y), y, np.nan), q, axis=0)
    low, mid, high = (np.where(enough, row, np.nan) for row in out)
    return low, mid, high


def delta_band(y, jac, cov, *, level: float = LEVEL, log_state: bool = True) -> tuple:
    """Method B's reduction: the first-order band of one curve from its sensitivities.

    The variance is accumulated one time point at a time rather than from a materialised
    ``(nt, nstates, npar)`` Jacobian: at 300 curves that array is 222 MB, and per time point it is under a
    megabyte for a fifth more time. See the benchmark in the session notes.

    ``log_state`` propagates in the log of the state, ``dlog(x)/dtheta = (1/x) dx/dtheta``, and exponentiates
    the result. A fold change is positive by construction, and a band taken in the state itself goes negative
    as soon as the standard deviation approaches the value -- which, for a curve near 1 with a wide ensemble,
    it does. Time points where the curve is not positive fall back to the symmetric band, and the band is NaN
    where the curve itself is not finite.

    Args:
        y (ndarray): ``(nt,)``, the curve at the estimate.
        jac (ndarray): ``(nt, k)``, ``dy/dtheta`` over the ``k`` coordinates ``cov`` describes.
        cov (ndarray): ``(k, k)``, the covariance of those coordinates, in the same scale as ``jac``.
        level (float): The central mass the band covers.
        log_state (bool): Propagate in log state, so the band stays positive.

    Returns:
        tuple: ``(low, y, high)``, each ``(nt,)``.

    Raises:
        BandError: The shapes do not agree.
    """
    v = np.asarray(y, dtype=float)
    j = np.asarray(jac, dtype=float)
    c = np.asarray(cov, dtype=float)
    if j.ndim != 2 or j.shape[0] != v.shape[0]:
        raise BandError(f"a jacobian of {j.shape} does not match a curve of {v.shape}")
    if c.shape != (j.shape[1], j.shape[1]):
        raise BandError(f"a covariance of {c.shape} does not match a jacobian of {j.shape}")
    z = z_for(level)
    sd = np.full(v.shape, np.nan)
    for i in range(v.shape[0]):           # one time point at a time: the Jacobian is never held whole
        row = j[i]
        if not np.all(np.isfinite(row)) or not np.isfinite(v[i]):
            continue
        var = float(row @ (c @ row))
        sd[i] = np.sqrt(var) if var > 0.0 else 0.0
    if not log_state:
        return v - z * sd, v, v + z * sd
    # log state where the curve is positive, the symmetric band where it is not
    positive = np.isfinite(v) & (v > 0.0) & np.isfinite(sd)
    low = np.where(positive, v * np.exp(-z * sd / np.where(positive, v, 1.0)), v - z * sd)
    high = np.where(positive, v * np.exp(z * sd / np.where(positive, v, 1.0)), v + z * sd)
    return low, v, high


def forward_sensitivities(sbml, curves, parameters, *, start: float = 0.0, end: float = 960.0,
                          steps: int = 96, workers: int = 1, backend: str | None = None, **integrator):
    """``{curve: (nt, k)}``: dx/dp integrated along with the states, exactly.

    sbmlsim-core integrates the derivatives with the trajectory (CVODES, ``CV_STAGGERED``), so **one** simulation
    answers what ``2k + 1`` simulations of a central difference answer, with no step to choose and to the
    tolerance of the integration rather than of a difference. Checked against central differences on the real
    model over six parameters of one gene and its three site curves: the worst relative difference is 1.75e-06,
    which is the finite difference's own error at a step of 1e-4 -- the exact path is the accurate one.

    This replaces the central differences this module used to take. Those cost ``2k`` solves (616 of them, 657 s,
    for the 308 free parameters of a distributive run), needed a step, and needed a screen for the columns that
    come back zero. None of that is needed now.

    Args:
        sbml (str | Path): The model, as `sbmlsim.simulator.Simulator.load` takes it.
        curves (Sequence[str]): The columns the derivatives are of.
        parameters (Sequence[str]): The ids the derivatives are taken in, in order.
        start (float): First output time.
        end (float): Last output time.
        steps (int): Output steps.
        workers (int): Threads of the simulator; one is enough for one simulation.
        backend (str | None): What sbmlsim-core compiles the model with (``native-jit``, ``native-c``,
            ``native-tiered``); None for its own default. Only the speed changes.
        **integrator: Integrator settings, e.g. ``relative_tolerance``/``absolute_tolerance``.

    Returns:
        dict: ``{curve: ndarray (nt, k)}``, the columns in the order of ``parameters``.

    Raises:
        BandError: The model gives no sensitivity for a parameter or a curve asked for.
    """
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    want = list(parameters)
    cols = list(curves)
    if not want or not cols:
        raise BandError("forward sensitivities need at least one parameter and one curve")
    sim = Simulator(n_workers=int(workers), **({"backend": backend} if backend else {}), **integrator)
    model = sim.load(str(sbml))
    answer = sim.sensitivities(model, Simulation(start=float(start), end=float(end), steps=int(steps)),
                               want, selections=cols)
    out = {}
    for c in cols:
        try:
            out[c] = np.stack([np.asarray(answer[c, p], dtype=float).ravel() for p in want], axis=1)
        except (KeyError, IndexError, TypeError) as exc:
            raise BandError(f"the model gives no sensitivity of {c!r}: {exc}") from exc
    return out


def ensemble_curves(simulate, thetas) -> dict:
    """Method A's simulations: every curve of every ensemble member.

    Args:
        simulate (callable): ``theta (n,) -> {curve id: (nt,)}``.
        thetas (ndarray): ``(m, n)``, the ensemble.

    Returns:
        dict: ``{curve id: (m, nt)}``.

    Raises:
        BandError: A member returned other curves than the first did.
    """
    from sbmlsim.progress import activity

    t = np.asarray(thetas, dtype=float)
    # One ODE solve per member, which is what the caller waits for: reported as an activity so the run's
    # reporter can show it. Outside a reporting this costs a lookup and shows nothing.
    with activity("bands", f"ensemble of {t.shape[0]} members", total=int(t.shape[0])) as act:
        first = {k: np.asarray(v, dtype=float) for k, v in simulate(t[0]).items()}
        out = {k: np.empty((t.shape[0], v.shape[0])) for k, v in first.items()}
        for k, v in first.items():
            out[k][0] = v
        act.advance()
        for m in range(1, t.shape[0]):
            got = simulate(t[m])
            if set(got) != set(first):
                raise BandError(f"member {m} of the ensemble returned other curves than the first")
            for k in first:
                out[k][m] = np.asarray(got[k], dtype=float)
            act.advance()
    return out
