"""Gate 1 on a finished synthetic run (subprocess of tests/standards/test_sbml_gate1_runs.py).

Rebuilds the run's problem from model_spec/ (phoskintime.networkmodel.fit.problem.load_problem: the System exactly as the run built
it, with its options), writes its SBML with sbmlutils (phoskintime.networkmodel.exchange.sbml_model) at the fitted θ̂, and checks
it against independent references (the former JAX right-hand side was removed in v0.7.0; the parity with it was
established on these cases before, and tests/standards/test_sbml_gate1.py keeps the recorded JAX reference):

- validation: libsbml all categories (errors; warnings other than KNOWN_ISSUES V33);
- right-hand side: roadrunner's rates of change vs the reaction plan's own numpy evaluator
  (phoskintime.networkmodel.exchange.sbml.evaluate_reaction_plan_rhs) at 300 random states and times at θ̂ (the writer: units,
  K -> Kt, rules, events);
- trajectories in roadrunner and sbmlsim (both rtol 1e-12 / atol 1e-14) vs scipy's Radau on the
  plan's right-hand side at rtol 1e-12 / atol 1e-14, integrated knot interval by knot interval (an independent
  integrator), at the data time points, a dense grid and every PCHIP knot;
- steady_state_all: the rest point from roadrunner's solver (phoskintime.networkmodel.sim.simulate_sbml.steady_state) vs a scipy root of
  the plan's right-hand side at t0;
- the fold-change observables of the fit (phoskintime.networkmodel.fit.objective_np.predict_observables) from each trajectory.

Usage: python tests/standards/gate1_case.py <run_dir> <model_code> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(run_dir: str, model_code: int, out_path: str) -> None:
    import roadrunner
    from scipy.integrate import solve_ivp
    from scipy.optimize import root
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator.simulator import Simulator

    import phoskintime.networkmodel.exchange.sbml as ex
    from phoskintime.common.initial_conditions import STEADY_STATE_TOL
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.sim.simulate_sbml import _DataStart, steady_state

    run = Path(run_dir)
    P.set_mode_from_run(run)
    problem = load_problem(run)
    s = problem.sys
    n_model = max(int(sl.stop) for sl in problem.slices.values())
    p = unpack_params(np.asarray(problem.theta_hat, float)[:n_model], problem.slices)
    s.update(**p)
    start = _DataStart(s)
    plan = ex.make_plan(start, p, model_code=model_code)
    sbml = run / "gate1_model.xml"
    val = sm.write_sbml(plan, start, sbml)
    others = [m for m in val["messages"] if not (m[1] == 10513 and "TFinput_" in m[2])]
    out = {"errors": val["errors"], "other_warnings": [list(m) for m in others], "n_states": int(s.idx.state_dim),
           "n_reactions": len(plan.reactions)}

    def f(t, y):
        return ex.evaluate_reaction_plan_rhs(plan, start, float(t), np.asarray(y, float))

    # initial state: the data state, or the rest point under the drive held at t0
    grid = np.asarray(s.kin.grid, dtype=float)
    solver_t = np.asarray(problem.solver_times, dtype=float)
    y_data = np.asarray(s.data_y0(), dtype=float)
    steady = getattr(s, "ic_policy", "data") == "steady_state_all"
    if steady:
        tol = getattr(s, "steady_state_tol", None) or STEADY_STATE_TOL
        y0 = steady_state(s, t0=float(solver_t[0]), guess=y_data, tol=float(tol))
        ref = root(lambda y: f(float(solver_t[0]), y), y0, method="hybr", options={"xtol": 1e-14})
        out["rest_point_rel_scale"] = float(np.max(np.abs(ref.x - y0)) / max(float(np.max(np.abs(ref.x))), 1e-300))
        out["rest_point_plan_residual"] = float(np.max(np.abs(f(float(solver_t[0]), y0))))
    else:
        y0 = y_data

    # right-hand side at θ̂ (random states and times): roadrunner on the written file vs the plan
    rr = roadrunner.RoadRunner(str(sbml))
    rng = np.random.default_rng(11)
    fl = list(rr.model.getFloatingSpeciesIds())
    order = [fl.index(sp) for sp in plan.state_map]
    worst = 0.0
    for _ in range(300):
        y = y0 * np.exp(rng.uniform(-1.0, 1.0, y0.size)) + rng.uniform(0.0, 0.2, y0.size)
        t = float(rng.uniform(grid[0] - 1.0, grid[-1] + 60.0))
        rr.model.setTime(t)
        st = np.empty(len(fl))
        st[order] = y
        rr.model.setFloatingSpeciesAmounts(st)
        na = rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        rates = np.asarray(na).ravel()[[cols.index(sp) for sp in plan.state_map]]
        refv = f(t, y)
        worst = max(worst, float(np.max(np.abs(rates - refv)) / max(float(np.max(np.abs(refv))), 1e-300)))
    out["rhs_max_rel_flux_scale"] = worst

    # trajectories: scipy Radau on the plan (piecewise between the knots) vs roadrunner and sbmlsim
    ts = np.unique(np.concatenate([solver_t, np.linspace(solver_t[0], solver_t[-1], 401), grid[grid >= solver_t[0]]]))
    breaks = np.unique(np.concatenate([[ts[0]], grid[(grid > ts[0]) & (grid < ts[-1])], [ts[-1]]]))
    A = np.empty((ts.size, y0.size))
    y = y0.copy()
    for a, b in zip(breaks[:-1], breaks[1:]):
        sel = (ts >= a) & (ts <= b)
        sol = solve_ivp(f, (a, b), y, method="Radau", t_eval=ts[sel], rtol=1e-12, atol=1e-14, dense_output=True)
        A[sel] = sol.y.T
        y = sol.sol(b)
    rr.reset()
    rr.model.setTime(float(ts[0]))
    st = np.empty(len(fl))
    st[order] = y0
    rr.model.setFloatingSpeciesAmounts(st)
    rr.integrator.relative_tolerance = 1e-12
    rr.integrator.absolute_tolerance = 1e-14
    rr.timeCourseSelections = ["time"] + list(plan.state_map)
    R = np.asarray(rr.simulate(times=list(ts)))[:, 1:]
    if steady:  # sbmlsim starts from the file's initial amounts: write the rest point into the file
        start_rest = _DataStart(s)
        start_rest.y0 = lambda: y0
        sm.write_sbml(ex.make_plan(start_rest, p, model_code=model_code), start_rest, sbml)
    simr = Simulator(n_workers=1, relative_tolerance=1e-12, absolute_tolerance=1e-14)
    res = simr.run(simr.load(sbml), Simulation(start=float(ts[0]), end=float(ts[-1]), times=[float(t) for t in ts]))
    ds = res.to_xarray() if hasattr(res, "to_xarray") else res
    names = list(getattr(ds, "data_vars", {}))
    S = np.stack([np.asarray(ds[f"[{sp}]" if f"[{sp}]" in names else sp]).reshape(-1) for sp in plan.state_map], 1)

    def cmp(X, Y):
        """max abs; max elementwise relative; max over columns of max|X - Y| / max|Y| (relative to each species' or
        observable row's own scale, the Gate 1 criterion: elementwise relative errors blow up where a state passes
        close to zero)."""
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if Y.ndim == 1:  # one modality's observables (rows of every series): the modality's scale
            X, Y = X[:, None], Y[:, None]
        d = np.abs(X - Y)
        scale = np.maximum(np.max(np.abs(Y), axis=0), 1e-12)
        return {"max_abs": float(d.max()), "max_rel": float((d / np.maximum(np.abs(Y), 1e-12)).max()),
                "max_rel_scale": float((d.max(axis=0) / scale).max())}

    at_data = np.isin(ts, solver_t)
    at_knots = np.isin(ts, grid)
    for name, X in (("roadrunner", R), ("sbmlsim", S)):
        out[f"traj_{name}_vs_reference"] = cmp(X, A)
        out[f"traj_{name}_vs_reference_at_data"] = cmp(X[at_data], A[at_data])
        if at_knots.any():
            out[f"traj_{name}_vs_reference_at_knots"] = cmp(X[at_knots], A[at_knots])
    out["traj_sbmlsim_vs_roadrunner"] = cmp(S, R)

    def obs(Y):
        o = predict_observables(Y[at_data], problem.loss_data, problem.data_mode)
        return {k: np.asarray(v[0]) for k, v in o.items() if v is not None}

    oA = obs(A)
    for name, X in (("roadrunner", R), ("sbmlsim", S)):
        oX = obs(X)
        out[f"obs_{name}_vs_reference"] = {k: cmp(oX[k], oA[k]) for k in oA if k in oX}
    Path(out_path).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
