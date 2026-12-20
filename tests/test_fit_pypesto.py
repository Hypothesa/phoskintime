"""The second fit engine, fit_engine = "pypesto" (phoskintime.networkmodel.fit.fit_pypesto; owner decision AMICI_PYPESTO_WIRING).

Without AMICI (the default environment): the engine reports what is missing and how to run it. In the amici
environment, on the synthetic network (PHOSKINTIME_E2E=1, runs the runner):

- a 2-start fit writes the same optimization files as sbmlsim; pyPESTO's cost differs from PhosKinTime's objective by
  one constant on every repeat; metadata.json records the engine;
- AMICI's gradient equals central differences of its own objective;
- a rerun runs only the repeat whose record is missing (resumable);
- pyPESTO, started from each start of the sbmlsim fit of the same problem, reaches the objective sbmlsim reached.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.fit import fit_pypesto


def test_without_amici_the_engine_names_what_is_missing(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_amici(name, *a, **k):
        if name == "amici" or name.startswith("amici."):
            raise ImportError("No module named 'amici'")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_amici)
    reason = fit_pypesto.available()
    assert reason and "amici environment" in reason and "pixi run -e amici" in reason


def test_starts_are_seeded_and_independent_of_which_run():
    from types import SimpleNamespace

    prob = SimpleNamespace(lb=np.array([-5.0, -2.0, 0.0]), ub=np.array([1.0, 3.0, 4.0]))
    a, b = fit_pypesto.starts(prob, 6, 3), fit_pypesto.starts(prob, 6, 3)
    np.testing.assert_array_equal(a, b)
    assert np.all(a >= prob.lb) and np.all(a <= prob.ub)
    for d in range(3):  # Latin hypercube: one start per stratum of every coordinate
        strata = np.floor((a[:, d] - prob.lb[d]) / (prob.ub[d] - prob.lb[d]) * 6).astype(int)
        assert sorted(strata) == list(range(6))


def test_the_starts_of_a_problem_with_fixed_parameters_are_full_guesses():
    """A PEtab with estimate = 0 rows: the starts are drawn for the free parameters and given to pyPESTO as full
    vectors (the free ones at x_free_indices, the fixed ones at their values); the reduced rows are refused."""
    pypesto = pytest.importorskip("pypesto", reason="pyPESTO is in the amici environment")

    lb, ub = np.full(5, -3.0), np.full(5, 2.0)
    problem = pypesto.Problem(objective=pypesto.Objective(fun=lambda x: float(np.sum(x ** 2))), lb=lb, ub=ub,
                              x_fixed_indices=[1, 3], x_fixed_vals=[0.5, -1.5])
    assert problem.dim == 3 and problem.dim_full == 5
    for n in (2, 5):  # 5 = dim_full: a 2-D array of that many rows must not pass as one full vector
        x0 = fit_pypesto.starts(problem, n, 7)
        assert x0.shape == (n, 3)
        with pytest.raises(ValueError, match="dim_full"):
            problem.set_x_guesses(x0)
        full = fit_pypesto.full_guesses(problem, x0)
        assert full.shape == (n, 5)
        np.testing.assert_array_equal(full[:, problem.x_free_indices], x0)
        np.testing.assert_array_equal(full[:, problem.x_fixed_indices], np.tile([0.5, -1.5], (n, 1)))
        problem.set_x_guesses(full)
        np.testing.assert_array_equal(problem.x_guesses, x0)


e2e = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1" or fit_pypesto.available() is not None,
                         reason="end-to-end AMICI runs: PHOSKINTIME_E2E=1 in the amici environment")


def _run(folder, *, rerun=False, engine="pypesto", n=2):
    from tests.synthetic_network import run_networkmodel

    return run_networkmodel(folder, flags=["--fit-engine", engine], settings={"n_starts": n}, rerun=rerun)


@e2e
def test_pypesto_fit_records_resumes_and_matches_sbmlsim(tmp_path):
    out, _conf, rc = _run(tmp_path / "p")
    assert rc == 0, (tmp_path / "p" / "run.log").read_text()[-3000:]
    s = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    assert {"start_id", "final_objective", "pypesto_cost", "engine_cost", "selected_best", "success"} <= set(s.columns)
    ok = s[s["success"]]
    assert len(ok) == 2
    offset = (ok["pypesto_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-6 * max(1.0, float(np.abs(offset).max())), offset
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["multistart"]["engine"] == "pypesto" and meta["effective_settings"]["fit_engine"] == "pypesto"
    assert (out / "problem" / "petab_v2" / "problem.yaml").is_file()  # the profiles/posterior read it in sbmlsim

    # gradient: AMICI's sensitivities vs central differences of its own objective, at a start
    problem, _ = fit_pypesto.build_problem(out / "problem" / "petab_v1" / "problem.yaml",
                                           out / fit_pypesto.MODEL_DIR, rtol=1e-12, atol=1e-14, max_steps=10 ** 6,
                                           steady=False)
    x = fit_pypesto.starts(problem, 1, 5)[0]
    f, g = problem.objective(x, sensi_orders=(0, 1))
    h = 1e-5
    fd = np.array([(problem.objective(x + h * e) - problem.objective(x - h * e)) / (2 * h) for e in np.eye(x.size)])
    assert np.max(np.abs(g - fd)) <= 1e-4 * max(1.0, float(np.max(np.abs(fd)))), (g, fd)

    # resumable: only the missing repeat runs again
    (out / fit_pypesto.RUNS_DIR / "start_1.json").unlink()
    out2, _, rc2 = _run(tmp_path / "p", rerun=True)
    assert rc2 == 0, (tmp_path / "p" / "run_rerun.log").read_text()[-3000:]
    ms = json.loads((out2 / "metadata.json").read_text())["multistart"]
    assert ms["resumed"] == 1 and ms["resumed_start_ids"] == [0]

    # cross-engine, from the same starts: the sbmlsim fit of the same problem draws its starts; pyPESTO (fides) starts
    # from each of them; every start reaches the same optimum in both engines (PhosKinTime's objective)
    import logging

    import pypesto
    import pypesto.optimize as optimize
    from sbmlsim.fit.result import OptimizationResult

    from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL

    out_s, _, rc_s = _run(tmp_path / "s", engine="sbmlsim")
    assert rc_s == 0, (tmp_path / "s" / "run.log").read_text()[-3000:]
    v1 = out_s / "problem" / "petab_v1"
    from tests.golden.capture import _sbml_math

    # one problem, so one pyPESTO constant: the same tables and the same model math (the model's notes and dates
    # name the time and the commit of each export)
    for name in ("parameters.tsv", "measurements.tsv"):
        assert (v1 / name).read_bytes() == (out / "problem" / "petab_v1" / name).read_bytes(), name
    assert _sbml_math((v1 / "model.xml").read_text(encoding="utf-8")) == \
        _sbml_math((out / "problem" / "petab_v1" / "model.xml").read_text(encoding="utf-8"))
    s_s = pd.read_csv(out_s / "optimization" / "multistart_summary.csv").set_index("start_id")
    fits = OptimizationResult.from_directory(out_s / "optimization" / "sbmlsim_runs")
    ids = [c for c in fits.df_fits.columns if c.startswith("ln_")]  # the fitted PEtab ids, in the order of x0
    problem, _ = fit_pypesto.build_problem(v1 / "problem.yaml", out / fit_pypesto.MODEL_DIR, rtol=float(ODE_REL_TOL),
                                           atol=float(ODE_ABS_TOL), max_steps=int(ODE_MAX_STEPS), steady=False)
    free = [problem.x_names[i] for i in problem.x_free_indices]
    assert sorted(free) == sorted(ids)
    runs = sorted(int(r) for r in fits.df_fits["run"])
    by_run = fits.df_fits.set_index("run")
    x0 = np.array([[dict(zip(ids, by_run.loc[k, "x0"]))[n] for n in free] for k in runs], dtype=float)
    problem.set_x_guesses(fit_pypesto.full_guesses(problem, x0))
    res = optimize.minimize(problem, optimizer=optimize.FidesOptimizer(verbose=logging.WARNING), n_starts=len(runs),
                            ids=[str(k) for k in runs], engine=pypesto.engine.SingleCoreEngine(), progress_bar=False)
    c_p = float(np.mean(offset))  # pyPESTO's cost = PhosKinTime's objective + this constant
    same = {int(r.id): (float(r.fval) - c_p, float(s_s.loc[int(r.id), "final_objective"])) for r in res.optimize_result.list}
    print("per start (pyPESTO, sbmlsim):", same)
    for k, (obj_p, obj_s) in same.items():
        assert abs(obj_p - obj_s) <= 1e-3 * max(1.0, obj_s), (k, obj_p, obj_s)
