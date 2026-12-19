"""Observable sensitivity matrix and Fisher information of a networkmodel run (T1.6; DYNESTYX memo §d).

S(φ) = ∂ỹ/∂φ, φ = ln θ of the free parameters, ỹ_r = h_r(θ)/σ_r the model observables of the loss rows (the fit's own
observables, phoskintime.networkmodel.fit.objective_np.predict_observables on the run's SBML model), standardised by the per-row noise
scale: the LK-1 σ̂_m on the ln scale (observation_model log_fc_gaussian: h = ln FC) or, under the legacy data term, σ_m
from the PROFILE_RULE approximation σ̂² = f_ref / n_eff with the λ_m-implied modality variances (h = FC).

S is computed by central differences in φ (PHASE_FINAL_ADD7 item 12) on trajectories of the SBML model in roadrunner at
rtol 1e-12 / atol 1e-14 (``JACOBIAN_TOLERANCES``); with the step ``JACOBIAN_STEP`` (1e-4 in ln θ) it matches the
former JAX Jacobian to ~1e-7 relative (1.3e-7 on a synthetic run; the investigation: 2.3e-7,
.final/reports/C_JACOBIANS_STEADYSTATE.md), limited by the JAX solve at rtol 1e-8.

F = SᵀS (Fisher information in log coordinates), optionally F_post = F + P with P = diag(1 / w_j²) the prior precision
of lognormal prior rows (priors_resolved.csv). From F: singular values of S, numerical rank (σ_k/σ_1 > rank_tol), the
near-null directions named by their loadings, predicted sd of ln θ_j (sqrt(diag F_post⁻¹)) and a predicted label
"two-sided" when θ̂_j·exp(±1.96 sd_j) lies inside both bounds.

Designs (extra rows evaluated with the same model and observables): see phoskintime.networkmodel.uncertainty.experiment_design. Entry points:
`solve`, `central_jacobian`, `sensitivity_matrix` and `fisher_summary`.
"""
from __future__ import annotations

import numpy as np

JACOBIAN_TOLERANCES = {"rtol": 1e-12, "atol": 1e-14, "max_steps": 10 ** 7}
JACOBIAN_STEP = 1e-4  # central-difference step in ln θ; measured against the former JAX Jacobian on a synthetic run:
# 1.3e-7 relative (6e-6: 1.6e-6, solver noise; 1e-3: 1.8e-7)


def free_mask(problem) -> np.ndarray:
    """The free parameters of the model block (``upper > lower``; the tails — prior hyperparameters, estimated σ_m — do
    not move the observables)."""
    free = np.asarray(np.asarray(problem.upper) > np.asarray(problem.lower), dtype=bool)
    free[max(int(sl.stop) for sl in problem.layout.values()):] = False
    return free


def solve(problem, raw, grid, *, hook=None) -> np.ndarray:
    """The trajectory of the run's SBML model at raw θ on ``grid`` (from the data-built state, or under
    initial_condition_policy steady_state_all from the accepted rest point under the drive held at ``grid[0]``; all
    NaN when there is none), at ``JACOBIAN_TOLERANCES``. ``hook``: called right after the parameter update (a
    condition's known parameter changes, ``data.conditions.apply_overrides``; None: none)."""
    from phoskintime.common.initial_conditions import STEADY_STATE_TOL
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.sim.simulate_sbml import simulate, steady_state

    raw = np.asarray(raw, dtype=float)
    n_model = max(int(sl.stop) for sl in problem.layout.values())
    sys = problem.sys
    grid = np.asarray(grid, dtype=float)
    # The update and the simulation that reads it are one critical section: `update` writes the parameters into
    # the System in place, so two threads that each update and then integrate both read whichever wrote last and
    # each gets a trajectory of the other's parameters, with nothing raised. `hold` makes concurrent callers wait
    # rather than fail; for parallelism that is not serial give each worker `problem.sys.private()`.
    with sys.hold():
        sys.update(**unpack_params(raw[:n_model], problem.layout))
        if hook is not None:
            hook()
        y0 = sys.data_y0()
        if str(getattr(sys, "ic_policy", "data")) == "steady_state_all":
            tol = getattr(sys, "steady_state_tol", None)
            y0 = steady_state(sys, t0=float(grid[0]), guess=y0, tol=STEADY_STATE_TOL if tol is None else float(tol))
            if y0 is None:
                return np.full((grid.size, sys.idx.state_dim), np.nan)
        return simulate(sys, grid, y0=y0, **JACOBIAN_TOLERANCES)


def central_jacobian(fun, theta_raw, free) -> np.ndarray:
    """∂fun/∂φ by central differences, φ = ln θ (physical) of the ``free`` parameters, step ``JACOBIAN_STEP``.

    Args:
        fun (Callable): raw θ -> vector.
        theta_raw (array-like): Raw θ.
        free (array-like): Bool mask of the differentiated parameters.

    Returns:
        np.ndarray: rows × free parameters.
    """
    from phoskintime.networkmodel.model import parameterisation as P

    theta_raw = np.asarray(theta_raw, dtype=float)
    idx = np.flatnonzero(free)
    phi = np.log(np.asarray(P.to_physical_np(theta_raw), dtype=float))
    cols = []
    for j in idx:
        pts = []
        for sgn in (1.0, -1.0):
            raw = theta_raw.copy()
            raw[j] = float(np.asarray(P.to_raw_np(np.asarray([np.exp(phi[j] + sgn * JACOBIAN_STEP)]), index=[j]))[0])
            pts.append(np.asarray(fun(raw), dtype=float))
        cols.append((pts[0] - pts[1]) / (2.0 * JACOBIAN_STEP))
    return np.stack(cols, axis=1) if cols else np.zeros((0, 0))


def observable_function(problem, *, modalities=None):
    """Build f(raw θ) -> standardised observables of the loss rows for a ``phoskintime.networkmodel.fit.problem.Problem``.

    Each loss row's observable h (ln h under the log_fc_gaussian observation model, floored at ``FC_FLOOR``) is
    multiplied by the square root of the row weight and divided by the modality's σ.

    Args:
        problem (phoskintime.networkmodel.fit.problem.Problem): The run's problem.
        modalities (Iterable[str] | None): Keep only these modalities' rows (default: all).

    Returns:
        tuple: (f, free, rows, table, log_model): ``f(raw, sigma)`` (sigma: modality -> scale) returns the concatenated
            standardised observables; ``free`` (bool array) marks the free parameters; ``rows`` (dict) are the
            likelihood rows per modality; ``table`` (list of dicts) has modality, row, protein_index and time_index
            per output row; ``log_model`` (bool) is True under log_fc_gaussian.
    """
    from phoskintime.networkmodel.model.backend import OBS_KEYS, likelihood_rows
    from phoskintime.networkmodel.data.baselines import fc_floor_of
    from phoskintime.networkmodel.fit.objective_np import predict_observables

    FC_FLOOR = fc_floor_of(problem.loss_data)  # noqa: N806 (the run's fc_floor)

    lam = {"protein": problem.lambdas.get("protein", 1.0), "rna": problem.lambdas.get("rna", 1.0),
           "phospho": problem.lambdas.get("phospho", 1.0)}
    rows = likelihood_rows(problem.loss_data, problem.data_mode, lam)
    if modalities is not None:
        rows = {m: r for m, r in rows.items() if m in modalities}
    from phoskintime.networkmodel.fit.noise import gaussian_log_model

    log_model = gaussian_log_model(problem, "the sensitivity matrix")
    free = free_mask(problem)
    grid = np.asarray(problem.solver_times, dtype=float)

    def f(raw, sigma):
        preds = predict_observables(solve(problem, raw, grid), problem.loss_data, problem.data_mode)
        parts = []
        for m, r in rows.items():
            h = preds[m][0][np.asarray(r["index"])]
            h = np.log(np.maximum(h, FC_FLOOR)) if log_model else h
            parts.append(h * np.sqrt(np.asarray(r["w"])) / float(sigma[m]))
        return np.concatenate(parts) if parts else np.zeros(0)

    table = []
    for m, r in rows.items():
        key = OBS_KEYS[m]
        for k in r["index"]:
            table.append({"modality": m, "row": int(k), "protein_index": int(problem.loss_data[f"p_{key}"][k]),
                          "time_index": int(problem.loss_data[f"t_{key}"][k])})
    return f, free, rows, table, log_model


def sensitivity_matrix(problem, theta_raw, sigma: dict, *, modalities=None) -> dict:
    """S at raw θ (central differences on the SBML model; see the module docstring).

    Args:
        problem (phoskintime.networkmodel.fit.problem.Problem): The run's problem.
        theta_raw (array-like): Raw parameter vector.
        sigma (dict): Noise scale per modality.
        modalities (Iterable[str] | None): Keep only these modalities' rows.

    Returns:
        dict: ``S`` (rows × free params), ``y`` (standardised observables), ``free`` (bool mask), ``table`` (row
            table), ``log_model`` (bool) and ``phi`` (ln θ of the free parameters).
    """
    from phoskintime.networkmodel.model import parameterisation as P

    f, free, rows, table, log_model = observable_function(problem, modalities=modalities)
    theta_raw = np.asarray(theta_raw, dtype=float)
    phi = np.log(np.asarray(P.to_physical_np(theta_raw), dtype=float))[free]
    y = f(theta_raw, sigma)
    S = central_jacobian(lambda raw: f(raw, sigma), theta_raw, free)
    return {"S": S, "y": y, "free": free, "table": table, "log_model": log_model, "phi": phi}


def fisher_summary(S, *, prior_precision=None, names=None, rank_tol=1e-6, flat_tol=None, theta=None, lower=None,
                   upper=None) -> dict:
    """Summarise S and F = SᵀS (+ prior precision) spectrally.

    Reports singular values, numerical rank, near-null directions (right singular vectors with σ_k/σ_1 <= ``flat_tol``
    if given, else <= ``rank_tol``) with their up to four largest loadings (|v| > 0.1), predicted sd of ln θ_j from
    the diagonal of F_post⁻¹ (inf if F_post is singular), and the predicted interval labels.

    Args:
        S (array-like): Sensitivity matrix, rows × parameters.
        prior_precision (array-like | None): Diagonal prior precision added to F.
        names (Iterable[str] | None): Parameter names (default ``p0``, ``p1``, ...).
        rank_tol (float): Relative singular-value threshold for the numerical rank.
        flat_tol (float | None): Relative threshold for near-null directions (default ``rank_tol``).
        theta (array-like | None): Physical parameter values, for the labels.
        lower (array-like | None): Physical lower bounds, for the labels.
        upper (array-like | None): Physical upper bounds, for the labels.

    Returns:
        dict: ``singular_values``, ``relative``, ``rank``, ``n_params``, ``near_null``, ``sd_ln``, ``labels``
            ("two-sided (predicted)", "upper limit only (predicted)", "lower limit only (predicted)", "not
            identifiable (predicted)" or "not assessed"), ``log_det_F`` (of F_post; -inf if not positive),
            ``min_eigenvalue`` and ``condition_number`` (of S).
    """
    S = np.asarray(S, dtype=float)
    p = S.shape[1]
    names = list(names) if names is not None else [f"p{j}" for j in range(p)]
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    rel = sv / sv[0] if sv.size and sv[0] > 0 else np.zeros_like(sv)
    rank = int(np.sum(rel > rank_tol))
    F = S.T @ S
    Fp = F + (np.diag(prior_precision) if prior_precision is not None else 0.0)
    try:
        cov = np.linalg.inv(Fp)
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    except np.linalg.LinAlgError:
        sd = np.full(p, np.inf)
    null = []
    for k in range(len(sv)):
        if rel[k] <= (flat_tol if flat_tol is not None else rank_tol):
            v = Vt[k]
            top = np.argsort(-np.abs(v))[:4]
            null.append({"singular_value_rel": float(rel[k]),
                         "loadings": {names[j]: float(v[j]) for j in top if abs(v[j]) > 0.1}})
    labels = []
    for j in range(p):
        if theta is None or lower is None or upper is None or not np.isfinite(sd[j]):
            labels.append("not assessed")
            continue
        lo_j, hi_j = theta[j] * np.exp(-1.96 * sd[j]), theta[j] * np.exp(1.96 * sd[j])
        labels.append("two-sided (predicted)" if lo_j > lower[j] and hi_j < upper[j] else
                      "upper limit only (predicted)" if lo_j <= lower[j] < hi_j < upper[j] else
                      "lower limit only (predicted)" if lower[j] < lo_j and hi_j >= upper[j] else
                      "not identifiable (predicted)")
    sign, logdet = np.linalg.slogdet(Fp) if p else (1.0, 0.0)
    return {"singular_values": sv.tolist(), "relative": rel.tolist(), "rank": rank, "n_params": p,
            "near_null": null, "sd_ln": sd.tolist(), "labels": labels,
            "log_det_F": float(logdet) if sign > 0 else float("-inf"),
            "min_eigenvalue": float(np.linalg.eigvalsh(Fp).min()) if p else float("nan"),
            "condition_number": float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else float("inf")}
