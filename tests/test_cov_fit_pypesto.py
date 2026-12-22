"""phoskintime.networkmodel.fit.fit_pypesto without AMICI (the dev environment has neither AMICI nor pyPESTO): its availability and
refusals, the starts, the solver settings it applies, and its bookkeeping of repeats (records, resume, scoring with
PhosKinTime's objective), with pyPESTO replaced by a stand-in that "optimises" nothing. What AMICI and fides compute
is not tested here (tests/test_fit_pypesto.py runs in the amici environment)."""
from __future__ import annotations

import json
import math
import sys
import types
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.run import api
from phoskintime.networkmodel.fit import fit_pypesto
from tests.cov_fit_helpers import isolated_runtime


@pytest.fixture(scope="module")
def example_problem(tmp_path_factory):
    base = tmp_path_factory.mktemp("cov_fit_pypesto")
    with isolated_runtime():
        conf = api.write_example(base / "project", n_starts=1, cores=1)
        yield api.problem(conf, work_dir=base / "work")


def test_without_amici_the_engine_says_how_to_get_it():
    if fit_pypesto.available() is None:
        pytest.skip("AMICI and pyPESTO are installed")
    reason = fit_pypesto.available()
    assert "pixi run -e amici" in reason and "No module named" in reason
    with pytest.raises(RuntimeError, match="pixi run -e amici"):
        fit_pypesto.fit(None, None, output_dir=".", eff={}, n_starts=1, seed=0, cores=1)


def test_every_package_present_means_available(monkeypatch):
    for name in ("amici", "fides", "pypesto"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    assert fit_pypesto.available() is None


def test_fixed_tau_pooling_has_no_pypesto_form():
    prior = SimpleNamespace(n_hyper=1, mode="penalty")
    why = fit_pypesto.unsupported(SimpleNamespace(prior=prior), {})
    assert len(why) == 1 and "fixed_tau" in why[0]
    prior = SimpleNamespace(n_hyper=1, mode="likelihood")
    assert len(fit_pypesto.unsupported(SimpleNamespace(prior=prior), {})) == 2
    assert fit_pypesto.unsupported(SimpleNamespace(prior=None), {}) == []


def test_starts_are_a_seeded_latin_hypercube_in_the_bounds():
    problem = SimpleNamespace(lb=[-2.0, 0.0, 5.0], ub=[2.0, 1.0, 15.0])
    x = fit_pypesto.starts(problem, 8, seed=4)
    assert x.shape == (8, 3) and np.all(x >= problem.lb) and np.all(x <= problem.ub)
    strata = np.floor((x - problem.lb) / (np.subtract(problem.ub, problem.lb)) * 8).astype(int)
    assert all(sorted(strata[:, j]) == list(range(8)) for j in range(3))  # one start per stratum and parameter
    assert np.array_equal(x, fit_pypesto.starts(problem, 8, seed=4))
    assert not np.array_equal(x, fit_pypesto.starts(problem, 8, seed=5))


class _Setters:
    """Records every setter call; ``camel``: only the pre-1.0 camelCase names exist."""

    def __init__(self, camel=False):
        self.calls, self.camel = {}, camel

    def __getattr__(self, name):
        if not name.startswith("set") or (self.camel and "_" in name) or (not self.camel and "_" not in name):
            raise AttributeError(name)
        return lambda value: self.calls.__setitem__(name.replace("_", "").lower(), value)


@pytest.mark.parametrize("dim, steady, camel", [(3, False, False), (101, True, True)])
def test_the_solver_gets_the_runs_tolerances_and_sensitivity_method(monkeypatch, tmp_path, dim, steady, camel):
    solver, model = _Setters(camel), _Setters(camel)
    member = SimpleNamespace(amici_solver=solver, amici_model=model)
    problem = SimpleNamespace(objective=SimpleNamespace(_objectives=[member, SimpleNamespace()]), dim=dim)
    seen = {}

    class Importer:
        def __init__(self, pp, output_folder, model_name):
            seen["folder"] = output_folder

        def create_problem(self):
            return problem

    sundials = SimpleNamespace(SensitivityMethod_adjoint="adjoint", SensitivityMethod_forward="forward",
                               SteadyStateComputationMode_integrationOnly="c",
                               SteadyStateSensitivityMode_integrationOnly="s")
    petab_v1 = SimpleNamespace(Problem=SimpleNamespace(from_yaml=lambda p: "pp"))
    modules = {"petab": SimpleNamespace(v1=petab_v1), "petab.v1": petab_v1,
               "amici": SimpleNamespace(), "amici.sim": SimpleNamespace(sundials=sundials),
               "amici.sim.sundials": sundials, "pypesto": SimpleNamespace(),
               "pypesto.petab": SimpleNamespace(PetabImporter=Importer)}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    out, pp = fit_pypesto.build_problem(tmp_path / "p.yaml", tmp_path / "m", rtol=1e-9, atol=1e-11, max_steps=77,
                                        steady=steady)
    assert out is problem and pp == "pp" and seen["folder"] == str(tmp_path / "m")
    expected = {"setrelativetolerance": 1e-9, "setabsolutetolerance": 1e-11, "setmaxsteps": 77,
                "setsensitivitymethod": "adjoint" if dim > fit_pypesto.ADJOINT_ABOVE else "forward"}
    assert solver.calls == expected
    assert model.calls == ({"setsteadystatecomputationmode": "c", "setsteadystatesensitivitymode": "s"} if steady
                           else {})
    assert fit_pypesto._amici_objectives(member) == [member]


def _stand_in(monkeypatch, problem_def, fvals):
    """pyPESTO replaced: every repeat "ends" at its start, with the given objective values and exit flags."""
    from phoskintime.networkmodel.exchange.petab import name_map

    nm = name_map(problem_def.idx)
    names = [f"ln_{nm[n]}" for k, n in enumerate(problem_def.parameter_names)
             if n in nm and problem_def.lower[k] < problem_def.upper[k]][:3]
    guesses, runs = {}, []

    class Problem:
        x_names, x_free_indices, dim, dim_full = names, list(range(3)), 3, 3
        x_fixed_indices, x_fixed_vals = [], []
        lb, ub = np.log([0.05] * 3), np.log([0.5] * 3)

        def get_full_vector(self, x, x_fixed_vals=None):  # pyPESTO's, for a problem without fixed parameters
            assert len(x) == self.dim_full
            return np.asarray(x)

        def set_x_guesses(self, x):
            guesses["x"] = np.asarray(x)

    def minimize(problem, optimizer, n_starts, ids, engine, progress_bar):
        runs.append(list(ids))
        items = [SimpleNamespace(id=i, x=guesses["x"][j], fval=fvals[int(i)][0], exitflag=fvals[int(i)][1],
                                 message="stand-in", n_fval=2, n_grad=1, time=0.1) for j, i in enumerate(ids)]
        return SimpleNamespace(optimize_result=SimpleNamespace(list=items))

    class MultiProcessEngine:
        def __init__(self, n_procs):
            self.n_procs = n_procs

    class SingleCoreEngine:
        pass

    optimize = SimpleNamespace(FidesOptimizer=lambda **kw: "fides", minimize=minimize)
    engine = SimpleNamespace(MultiProcessEngine=MultiProcessEngine, SingleCoreEngine=SingleCoreEngine)
    pypesto = types.ModuleType("pypesto")
    pypesto.optimize, pypesto.engine = optimize, engine
    monkeypatch.setitem(sys.modules, "pypesto", pypesto)
    monkeypatch.setitem(sys.modules, "pypesto.optimize", optimize)
    monkeypatch.setattr(fit_pypesto, "available", lambda: None)
    monkeypatch.setattr(fit_pypesto, "build_problem", lambda *a, **k: (Problem(), None))
    return names, runs


def test_repeats_are_recorded_scored_with_phoskintimes_objective_and_resumed(example_problem, monkeypatch, tmp_path):
    problem_def = example_problem
    fvals = {0: (10.0, 0), 1: (float("nan"), 0), 2: (11.0, -1), 3: (9.0, None)}
    names, runs = _stand_in(monkeypatch, problem_def, fvals)
    with isolated_runtime():
        res = fit_pypesto.fit(problem_def, problem_def.theta_start, output_dir=tmp_path, eff=problem_def.settings,
                              n_starts=3, seed=7, cores=1)
        assert runs == [["0"], ["1"], ["2"]] and res["resumed"] == []
        assert res["parallel"] == "pyPESTO SingleCoreEngine (1)" and res["tolerances"]["relative"] > 0
        s = res["summary"]
        assert list(s["success"]) == [True, False, False]  # NaN cost, then a negative fides exit flag
        assert res["best_start_id"] == 0
        rec = json.loads((tmp_path / fit_pypesto.RUNS_DIR / "start_0.json").read_text())
        assert rec["x"] == rec["x0"] and set(rec["x"]) == set(names)
        # the recorded objective is PhosKinTime's own at the repeat's parameters, not pyPESTO's value
        raw = res["best"][list(problem_def.parameter_names)].iloc[0].to_numpy(float)
        assert s["final_objective"].iloc[0] == pytest.approx(problem_def.value(raw), rel=1e-12)
        assert s["pypesto_cost"].iloc[0] == 10.0 and s["number_of_iterations"].iloc[0] == 1
        again = fit_pypesto.fit(problem_def, problem_def.theta_start, output_dir=tmp_path, eff=problem_def.settings,
                                n_starts=4, seed=7, cores=2)
        assert again["resumed"] == [0, 1, 2] and runs[3:] == [["3"]]
        assert again["parallel"] == "pyPESTO MultiProcessEngine (2)" and list(again["summary"]["success"]) == \
            [True, False, False, True]
        fewer = fit_pypesto.fit(problem_def, problem_def.theta_start, output_dir=tmp_path, eff=problem_def.settings,
                                n_starts=1, seed=7, cores=1)
        assert list(fewer["summary"]["start_id"]) == [0] and runs[4:] == []
    assert (tmp_path / "problem" / "petab_v2" / "problem.yaml").is_file()
    saved = pd.read_csv(tmp_path / "optimization" / "multistart_summary.csv")
    assert len(saved) == 1 and math.isfinite(saved["final_objective"].iloc[0])


def test_a_run_pypesto_cannot_fit_is_refused(monkeypatch):
    monkeypatch.setattr(fit_pypesto, "available", lambda: None)
    pypesto = types.ModuleType("pypesto")
    pypesto.optimize = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pypesto", pypesto)
    monkeypatch.setitem(sys.modules, "pypesto.optimize", pypesto.optimize)
    problem = SimpleNamespace(prior=SimpleNamespace(n_hyper=1, mode="penalty"))
    with isolated_runtime(), pytest.raises(RuntimeError, match="cannot fit this run: pooling fixed_tau"):
        fit_pypesto.fit(problem, None, output_dir=".", eff={}, n_starts=1, seed=0, cores=1)
