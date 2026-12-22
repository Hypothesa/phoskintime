"""Empirical-Bayes pooling (POOLING_GENERAL): mu and tau of a pooled prior group from a Laplace-approximate marginal
likelihood, in an EM-style outer loop around the usual fit (the outer loop and the M-step; the inner fit and the
variances are sbmlsim's, phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim). It is the point-estimate approximation of the hierarchical
model; full posterior sampling is a later phase.

Per pool g the members' prior is ln θ_k ~ N(mu_g, tau_g²), held FIXED during each inner fit (a convex term, so tau
cannot collapse inside a fit).

Outer iteration:
a) inner fit with (mu_g, tau_g) fixed;
b) m_k = ln θ̂_k and V_k = Laplace posterior variance of ln θ_k (sbmlsim's Laplace approximation);
c) mu_g = mean_k m_k (unweighted); tau_g from the MAP step ``tau_update``;
d) stop when mu_g and tau_g change by less than tol (relative; mu absolute while |mu| < 1) in two consecutive
   iterations; at most max_iter iterations, otherwise "empirical_bayes_not_converged" (flagged). The objective change
   is recorded as a diagnostic and does not stop the loop.

A member in a direction where the Hessian is not positive definite has no variance: it is left out of the tau update
and flagged; the run goes on. A pool with no variance at all keeps its tau and does not count as converged.

Objective units (mode 'penalty'): f = 2·kappa·(−log posterior), kappa = the weight of one pseudo-observation (priors
module), hence the members' variance in f's units is 2·kappa·Cov (mode 'likelihood': Cov). This is exact when
lambda_m·sigma_m²/N_m is equal across modalities and an approximation otherwise.

tau hyperprior: ln tau ~ N(ln tau0, s_tau²), tau0 = 1, s_tau = 1, MAP taken in ln tau (no 1/tau Jacobian), so a pool
without information stays at tau0.

Acceleration (opt-in, ``acceleration = "squarem"``; KNOWN_ISSUES N33, owner decision 2026-12-21): the outer loop is
a fixed-point map F of x = (mu_g, ln tau_g) over the pools, and it contracts linearly. SQUAREM (Varadhan & Roland 2008,
scheme S3) takes two map steps x1 = F(x0), x2 = F(x1), r = x1 − x0, v = x2 − x1 − r, α = −‖r‖/‖v‖ (at most −1), and
jumps to x′ = x0 − 2αr + α²v; the next inner fit starts the following cycle at x′ (its map step is SQUAREM's
stabilisation step). α = −1 gives x′ = x2, plain EM. The fixed point is F's, so the same as plain EM's; the stop rule
reads the residual |F(x) − x| of every inner fit, as without acceleration, and every inner fit counts towards
max_iter. An extrapolated point that is not finite or has a tau at or below tau_min falls back to x2; a pool without a
variance in either step is not extrapolated (the whole cycle falls back to x2).

See Also:
    - Varadhan R, Roland C (2008). Simple and globally convergent methods for accelerating the convergence of any EM
      algorithm. Scandinavian Journal of Statistics 35(2):335–353. https://doi.org/10.1111/j.1467-9469.2007.00585.x
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

TAU0 = 1.0
S_TAU = 1.0
TAU_MIN = 0.05  # safety floor: reaching it is a failure of the run, not a result
MAX_ITER = 50
TOL = 1e-3
CONSECUTIVE = 2  # settled iterations in a row needed to call it converged
ACCELERATIONS = ("none", "squarem")
AT_INDEFINITE = 1e-8  # squared eigenvector component above which a coordinate lies in a non-positive direction


class EmpiricalBayesError(RuntimeError):
    """The Laplace step cannot be computed, or the run is not a result.

    Attributes:
        record (dict | None): What was computed up to the failure (set by fit_pools).
    """

    record: dict | None = None


def tau_update(S: float, K: int, tau0: float = TAU0, s_tau: float = S_TAU) -> float:
    """Return the MAP tau of a pool from its sum of squares S and member count K.

    argmax over u = ln tau of −K u − S/(2 e^{2u}) − (u − ln tau0)²/(2 s_tau²), S = Σ_k ((m_k − mu)² + V_k).
    The derivative −K + S e^{−2u} − (u − ln tau0)/s_tau² is strictly decreasing: one root, found by brentq on
    u in (ln 1e-8, ln 1e8); if the derivative is already <= 0 at the lower end, 1e-8 is returned.

    Args:
        S (float): Σ_k ((m_k − mu)² + V_k).
        K (int): Number of members with a variance.
        tau0 (float): Centre of the tau hyperprior.
        s_tau (float): Sd of the ln tau hyperprior.

    Returns:
        float: tau.
    """

    def d(u):
        return -K + S * math.exp(-2.0 * u) - (u - math.log(tau0)) / s_tau ** 2

    lo, hi = math.log(1e-8), math.log(1e8)
    if d(lo) <= 0.0:
        return math.exp(lo)
    return math.exp(brentq(d, lo, hi, xtol=1e-14))


def hyper_change(old, new) -> float:
    """Return the largest relative change of (mu, tau); mu relative to max(|mu|, 1) (a relative change of a mean near 0
    on the ln scale is undefined).

    Args:
        old (tuple): Previous (mu, tau).
        new (tuple): New (mu, tau).

    Returns:
        float: The larger of the two changes.
    """
    return max(abs(new[0] - old[0]) / max(abs(old[0]), 1.0), abs(new[1] - old[1]) / old[1])


def pool_update(m, V, tau0: float = TAU0, s_tau: float = S_TAU, indefinite=None, bounds=None):
    """Return (mu, tau, number of members used for tau) of one pool.

    ``bounds``: (a, b), the members' bounds on ln θ. Each member's prior N(mu, tau²) is truncated to them, and the
    normaliser log Z_k(mu, tau) depends on both hyperparameters, so the M-step includes it (owner decision 2026-12-22,
    KNOWN_ISSUES V73): mu minimises Σ_k [(m_k − mu)²/(2 tau²) + log Z_k] and tau the same with the variances and the
    hyperprior, alternated to a fixed point (``_truncated_update``). Far from every bound (Z = 1 in floating point)
    this is the closed form below, unchanged.

    Members in an indefinite Hessian direction (mask ``indefinite``) are left out of the whole update (DECISIONS_S5 2d);
    with none left mu is None. Other members without a variance (V = NaN: at a bound) count for mu only; with no
    variance at all tau is None.

    Args:
        m (array-like): ln θ̂ of the members.
        V (array-like): Laplace posterior variance of ln θ per member (NaN: none).
        tau0 (float): Centre of the tau hyperprior.
        s_tau (float): Sd of the ln tau hyperprior.
        indefinite (array-like | None): Bool mask of members in an indefinite direction.
        bounds (tuple | None): (lower, upper) arrays of the members' bounds on ln θ; None: untruncated.

    Returns:
        tuple: (mu, tau, n_used); mu and tau may be None as described above.
    """
    m, V = np.asarray(m, float), np.asarray(V, float)
    a = b = None
    if bounds is not None:
        a, b = (np.asarray(x, float) for x in bounds)
    if indefinite is not None:
        keep = ~np.asarray(indefinite, bool)
        m, V = m[keep], V[keep]
        if a is not None:
            a, b = a[keep], b[keep]
        if m.size == 0:
            return None, None, 0
    mu = float(np.mean(m))
    ok = np.isfinite(V)
    if not ok.any():
        return mu, None, 0
    S = float(np.sum((m[ok] - mu) ** 2 + V[ok]))
    tau = tau_update(S, int(ok.sum()), tau0, s_tau)
    if a is not None:
        from phoskintime.networkmodel.fit.priors import _far_from_bounds

        if not _far_from_bounds(mu, tau, a, b):
            mu, tau = _truncated_update(m, V, a, b, mu, tau, tau0, s_tau)
    return mu, tau, int(ok.sum())


def _truncated_update(m, V, a, b, mu, tau, tau0, s_tau, *, max_cycles: int = 200, tol: float = 1e-12):
    """(mu, tau) of the truncated M-step, alternated from the closed form (``pool_update``) to a fixed point.

    mu-step: minimise Σ_all [(m_k − mu)²/(2 tau²) + log Z_k(mu, tau)] (every member counts for mu, as untruncated);
    tau-step over u = ln tau: Σ_ok [u + ((m_k − mu)² + V_k)/(2 e^{2u}) + log Z_k(mu, e^u)] + (u − ln tau0)²/(2 s_tau²)
    (the members with a variance, as ``tau_update``). Each step is a bounded 1-D minimisation."""
    from scipy.optimize import minimize_scalar

    from phoskintime.networkmodel.fit.priors import truncation_log_z

    ok = np.isfinite(V)
    span = (float(np.min(a)) - 10.0, float(np.max(b)) + 10.0)
    for _ in range(max_cycles):
        def f_mu(x, t=tau):
            return float(np.sum((m - x) ** 2) / (2.0 * t * t) + np.sum(truncation_log_z(x, t, a, b)))

        mu_new = float(minimize_scalar(f_mu, bounds=span, method="bounded", options={"xatol": 1e-13}).x)

        def f_u(u, x=mu_new):
            t = math.exp(u)
            return float(np.sum(u + ((m[ok] - x) ** 2 + V[ok]) / (2.0 * t * t)
                                + truncation_log_z(x, t, a[ok], b[ok]))
                         + (u - math.log(tau0)) ** 2 / (2.0 * s_tau ** 2))

        u0 = math.log(tau)
        tau_new = math.exp(float(minimize_scalar(f_u, bounds=(u0 - 12.0, u0 + 12.0), method="bounded",
                                                 options={"xatol": 1e-13}).x))
        done = abs(mu_new - mu) <= tol * max(abs(mu), 1.0) and abs(tau_new - tau) <= tol * tau
        mu, tau = mu_new, tau_new
        if done:
            break
    return mu, tau


def _vector(values, pools):
    """(mu, ln tau) of the pools, in order, as one vector."""
    return np.array([c for g in pools for c in (values[g][0], math.log(values[g][1]))], float)


def squarem_step(x0, x1, x2):
    """SQUAREM's extrapolation (Varadhan & Roland 2008, scheme S3): (x′, α) from x0 and two map steps x1, x2.

    r = x1 − x0, v = x2 − x1 − r, α = −‖r‖/‖v‖ capped at −1, x′ = x0 − 2αr + α²v. With v = 0 (or α = −1) x′ = x2.

    Args:
        x0, x1, x2 (array-like): The point and its two map steps.

    Returns:
        tuple: (x′ as an array, α).
    """
    x0, x1, x2 = (np.asarray(x, float) for x in (x0, x1, x2))
    r, v = x1 - x0, x2 - 2.0 * x1 + x0
    nv = float(np.linalg.norm(v))
    if nv == 0.0:
        return x2.copy(), -1.0
    alpha = min(-1.0, -float(np.linalg.norm(r)) / nv)
    return x0 - 2.0 * alpha * r + alpha ** 2 * v, alpha


def run_empirical_bayes(initial, inner, *, theta0, max_iter: int = MAX_ITER, tol: float = TOL,
                        tau_min: float = TAU_MIN, logger=None, history=None, on_iteration=None,
                        acceleration: str = "none") -> dict:
    """Run the EM-style outer loop.

    ``initial``: {pool: (mu, tau)}. ``inner(values, theta_start)`` fits with those values fixed and returns
    {theta, objective, ln_members: {pool: array}, V: {pool: array, NaN where there is no variance}} (optionally
    ``indefinite_mask``, ``terms``, ``members_indefinite``). ``on_iteration(history)`` is called after each iteration.
    The loop stops as "empirical_bayes_floor" as soon as a tau is <= ``tau_min``, as "converged" after ``CONSECUTIVE``
    settled iterations, otherwise after ``max_iter`` iterations.

    Args:
        initial (dict): pool -> (mu, tau) of the first inner fit.
        inner (Callable): The inner fit, as above.
        theta0 (array-like): Start of the first inner fit.
        max_iter (int): Maximum outer iterations.
        tol (float): Settled when the largest `hyper_change` is below this (and every pool has a variance).
        tau_min (float): Floor at which the run stops with "empirical_bayes_floor".
        logger (logging.Logger | None): Logs one line per iteration.
        history (list | None): List to append the iteration records to (kept by the caller if the loop fails).
        on_iteration (Callable | None): Called with the history after each iteration.
        acceleration (str): "none" (plain EM, the default) or "squarem" (see the module docstring).

    Returns:
        dict: {status: "converged" | "empirical_bayes_floor" | "empirical_bayes_not_converged", iterations, values (the
            updated mu, tau), values_fit (those of the last inner fit), theta, objective, history}.
    """
    if acceleration not in ACCELERATIONS:
        raise ValueError(f"acceleration must be one of {ACCELERATIONS}, got {acceleration!r}")
    values = {g: (float(mu), float(tau)) for g, (mu, tau) in initial.items()}
    pools = list(values)
    cycle = []  # SQUAREM: the cycle's start and its map steps, as (values, had every pool a variance)
    theta, previous, settled_in_a_row = np.asarray(theta0, float), None, 0
    history = [] if history is None else history  # the caller's list survives a failure
    status = "empirical_bayes_not_converged"
    for it in range(1, int(max_iter) + 1):
        res = inner(values, theta)
        theta = np.asarray(res["theta"], float)
        new, records, empty = {}, {}, []
        for g in values:
            mu, tau, n_used = pool_update(res["ln_members"][g], res["V"][g],
                                          indefinite=res.get("indefinite_mask", {}).get(g),
                                          bounds=(res.get("ln_bounds") or {}).get(g))
            if mu is None:  # every member is in an indefinite direction: mu is not updated either
                mu = values[g][0]
            if tau is None:  # no member has a variance: tau is not updated
                tau = values[g][1]
                empty.append(g)
            new[g] = (mu, tau)
            V = np.asarray(res["V"][g], float)
            Vf = V[np.isfinite(V)]
            records[g] = {**{name: (float(fn(Vf)) if Vf.size else None) for name, fn in
                             (("min", np.min), ("median", np.median), ("max", np.max))},
                          "n_used": n_used, "n_members": int(V.size)}
        objective = float(res["objective"])
        change = max(hyper_change(values[g], new[g]) for g in values)
        entry = {"iteration": it, "mu": {g: new[g][0] for g in new}, "tau": {g: new[g][1] for g in new},
                 "mu_fit": {g: values[g][0] for g in values}, "tau_fit": {g: values[g][1] for g in values},
                 "hyper_change": change, "objective": objective,
                 "objective_rel_change": None if previous is None else abs(objective - previous) / max(abs(previous),
                                                                                                      1e-300),
                 "V": records, "pools_without_variance": empty}
        for key in ("terms", "members_indefinite"):
            if key in res:
                entry[key] = res[key]
        history.append(entry)
        if logger:
            logger.info("[EmpiricalBayes] iteration %d: objective %.10g, change %.3g; %s", it, objective, change,
                        "; ".join(f"{g}: mu {new[g][0]:.4f}, tau {new[g][1]:.4f}, n {records[g]['n_used']}"
                                  for g in new))
        settled_in_a_row = settled_in_a_row + 1 if change < tol and not empty else 0
        floored = any(tau <= tau_min for _, tau in new.values())
        fitted, values, previous, last_map = values, new, objective, new
        if acceleration == "squarem" and not floored and settled_in_a_row < CONSECUTIVE:
            if not cycle:
                cycle.append((fitted, True))
            cycle.append((new, not empty))
            if len(cycle) == 3:  # x0, F(x0), F(F(x0)): extrapolate; the next inner fit is the stabilisation step
                ok = all(flag for _, flag in cycle[1:])
                x2 = values
                if ok:
                    xs, alpha = squarem_step(*(_vector(v, pools) for v, _ in cycle))
                    jump = {g: (float(xs[2 * k]), float(math.exp(xs[2 * k + 1]))) for k, g in enumerate(pools)}
                    if np.all(np.isfinite(xs)) and all(t > tau_min for _, t in jump.values()):
                        values = jump
                    else:
                        alpha = None
                else:
                    alpha = None
                entry["squarem"] = {"alpha": alpha, "extrapolated": values is not x2,
                                    "next": {g: {"mu": values[g][0], "tau": values[g][1]} for g in values}}
                if logger:
                    logger.info("[EmpiricalBayes] SQUAREM: alpha %s, %s", "n/a" if alpha is None else f"{alpha:.3g}",
                                "extrapolated" if values is not x2 else "plain step (no extrapolation)")
                cycle = []
        if on_iteration is not None:
            on_iteration(history)
        if floored:
            status = "empirical_bayes_floor"
            break
        if settled_in_a_row >= CONSECUTIVE:
            status = "converged"
            break
    # "values": the last map step F(x) (an extrapolated point not yet fitted is never returned)
    return {"status": status, "iterations": len(history), "values": last_map, "values_fit": fitted, "theta": theta,
            "objective": history[-1]["objective"], "history": history}


def _flags(status, history, max_iter) -> list:
    """Return what a reader of the outputs must see about this run: no convergence, members in an indefinite Hessian
    direction, and pools without any posterior variance.
    """
    flags = []
    if status != "converged":
        flags.append(f"NOT CONVERGED: {status} after {len(history)} of at most {max_iter} iterations")
    indefinite = sorted({name for h in history for name in h.get("members_indefinite", [])})
    if indefinite:
        last = history[-1].get("members_indefinite", [])
        flags.append(f"indefinite Hessian direction, left out of the mu and tau update: {', '.join(indefinite)} "
                     f"(in the last iteration: {', '.join(last) or 'none'})")
    empty = sorted({g for h in history for g in h.get("pools_without_variance", [])})
    if empty:
        flags.append(f"pools without any posterior variance in some iteration (tau kept): {', '.join(empty)}")
    return flags
