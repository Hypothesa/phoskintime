"""Steady states by simulation to rest, the optional Newton polish and the time limits (KNOWN_ISSUES V57).

Owner decision (2026-12-20, round 3): default to simulating to steady state, with a convergence check on the norm of
the right-hand side; optionally polish with Newton; a time limit with a clear error instead of a stall; conservation
laws from the structure, totals from the actual initial state; the method of each steady state in the log.

- the time-frozen model (``sim.steady.frozen_time_sbml``): every reference to time in rules, rate laws and events
  reads the held time, initial assignments keep theirs;
- a large combinatorial model (``tools/bench_network.py``'s network at 12 proteins, 116 states) under all three
  methods, within a stated time, without roadrunner's full Jacobian;
- the limits: a model that never comes to rest (a Lotka–Volterra cycle) stops at the wall-time and at the
  simulated-time limit, and a run's System reports the error with the model, the method, the limit, the time reached,
  the last max |dy/dt| and the setting to raise;
- the Newton polish on and off (kept only when it lowers max |dy/dt|), the method record, the rest report's bounded
  eigenvalues, and the run options (defaults; runs made before the options assume v0.7.x's Newton solve).

The conserved-pool model is in tests/test_conservation.py (every method; a naive Newton is singular there).
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from tests.mechanism_files import _written_out
from tests.small_systems import _make_sys, _random_params


def _opts(method):
    """The options of ``method``; v0.7.x's "newton" only as a finished run's (KNOWN_ISSUES V65)."""
    from phoskintime.networkmodel.sim.steady import SteadyStateOptions

    return SteadyStateOptions(method=method, finished_run=method == "newton")


def _small(model_id=0, seed=7):
    """tests/test_pre_equilibration.py's System of one family (data initial state: all ones)."""
    from phoskintime.networkmodel.sim.simulate_sbml import PARAM_KEYS, SbmlModel

    rng = np.random.default_rng(seed + model_id)
    sys_ = _make_sys(model_id, rng)
    idx = sys_.idx
    idx.sites = [[f"S{j}" for j in range(int(n))] for n in idx.n_sites]
    idx.proxy_map = {}
    par = _random_params(sys_, rng)
    par["tf_scale"] = 0.8
    for k in PARAM_KEYS:
        setattr(sys_, k, np.atleast_1d(np.asarray(par[k], float)) if k != "tf_scale" else float(par[k]))
    sys_.data_y0 = lambda: np.ones(idx.state_dim)
    sys_.y0 = sys_.data_y0
    return sys_, SbmlModel(sys_, model_id)


def _lotka_volterra_sbml(t_rule: bool = False) -> str:
    """A -> 2A, A + B -> 2B, B -> (closed orbits around (1, 1): never at rest); ``t_rule``: also a rule k = time."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("lotka_volterra")
    c = m.createCompartment()
    c.setId("c"), c.setSize(1), c.setConstant(True)
    for sid_, v in (("A", 2.0), ("B", 0.5)):
        s = m.createSpecies()
        s.setId(sid_), s.setCompartment("c"), s.setInitialAmount(v), s.setHasOnlySubstanceUnits(True)
        s.setBoundaryCondition(False), s.setConstant(False)
    for rid, reac, prod, law in (("birth", ["A"], ["A", "A"], "A"), ("eat", ["A", "B"], ["B", "B"], "A * B"),
                                 ("death", ["B"], [], "B")):
        r = m.createReaction()
        r.setId(rid), r.setReversible(False)
        for x in reac:
            sr = r.createReactant()
            sr.setSpecies(x), sr.setStoichiometry(1), sr.setConstant(True)
        for x in prod:
            sr = r.createProduct()
            sr.setSpecies(x), sr.setStoichiometry(1), sr.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))
    if t_rule:
        k = m.createParameter()
        k.setId("k"), k.setConstant(False)
        rule = m.createAssignmentRule()
        rule.setVariable("k"), rule.setMath(libsbml.parseL3Formula("2 * time"))
        k0 = m.createParameter()
        k0.setId("k0"), k0.setConstant(True)
        ia = m.createInitialAssignment()
        ia.setSymbol("k0"), ia.setMath(libsbml.parseL3Formula("time + 1"))
    return libsbml.writeSBMLToString(doc)


# ---- the time-frozen model ------------------------------------------------------------------------------------------
def test_frozen_time_replaces_time_in_rules_but_not_in_initial_assignments():
    import libsbml
    import roadrunner

    from phoskintime.networkmodel.sim.steady import T_HOLD, frozen_time_sbml

    m = libsbml.readSBMLFromString(frozen_time_sbml(_lotka_volterra_sbml(t_rule=True))).getModel()
    assert libsbml.formulaToL3String(m.getRule(0).getMath()) == f"2 * {T_HOLD}"
    assert libsbml.formulaToL3String(m.getInitialAssignment(0).getMath()) == "time + 1"
    assert m.getParameter(T_HOLD).getConstant()
    rr = roadrunner.RoadRunner(frozen_time_sbml(_lotka_volterra_sbml(t_rule=True)))
    rr.model[T_HOLD] = 5.0
    rr.simulate(0, 3, 2)
    assert rr["k"] == pytest.approx(10.0)  # held at 5 while the model time ran to 3
    with pytest.raises(ValueError, match="already has an element"):
        frozen_time_sbml(frozen_time_sbml(_lotka_volterra_sbml()))


# ---- the limits -----------------------------------------------------------------------------------------------------
def _cycle_runner():
    import roadrunner

    rr = roadrunner.RoadRunner(_lotka_volterra_sbml())
    fl = list(rr.model.getFloatingSpeciesIds())
    return rr, np.array([fl.index("A"), fl.index("B")])


def test_a_model_never_at_rest_stops_at_the_wall_time_limit():
    from phoskintime.networkmodel.sim.steady import Deadline, simulate_to_rest

    rr, order = _cycle_runner()
    limit = 0.5
    start = time.perf_counter()
    run = simulate_to_rest(rr, order, t0=0.0, tol=1e-8, max_time=1e300, deadline=Deadline(limit), rtol=1e-8,
                           atol=1e-8, max_steps=200000)
    took = time.perf_counter() - start
    assert run["status"] == "wall_time"
    assert took < limit + 0.5  # stops within one integrator step of the limit (generous margin for a busy machine)
    assert run["steps"] > 0 and run["time_reached"] > 0 and run["max_abs_rate"] > 1e-3


def test_a_model_never_at_rest_stops_at_the_simulated_time_limit():
    from phoskintime.networkmodel.sim.steady import Deadline, simulate_to_rest

    rr, order = _cycle_runner()
    run = simulate_to_rest(rr, order, t0=2.0, tol=1e-8, max_time=50.0, deadline=Deadline(60.0), rtol=1e-8,
                           atol=1e-8, max_steps=200000)
    assert run["status"] == "max_time"
    assert run["time_reached"] >= 50.0
    assert run["max_abs_rate"] > 1e-3


@pytest.mark.parametrize("which, value, words", [
    ("wall_time", 1e-9, ["within the wall-time limit of 1e-09 s", "steady_state_wall_time",
                         "--steady-state-wall-time"]),
    ("max_time", 1e-3, ["within the simulated-time limit of 0.001 min", "steady_state_max_time",
                        "--steady-state-max-time"]),
])
def test_the_limit_error_names_the_model_method_limit_time_and_norm(which, value, words):
    from phoskintime.networkmodel.sim.steady import SteadyStateError, SteadyStateOptions

    sys_, sm = _small(0)
    sys_.steady_state_options = {f"steady_state_{which}": value}
    sys_._sbml_model = sm
    start = time.perf_counter()
    assert sm.steady_state(sys_, t0=0.0, guess=np.ones(sys_.idx.state_dim), tol=1e-8) is None
    assert time.perf_counter() - start < 5.0
    rec = sm.last_steady_state
    assert rec["status"] == which and not rec["accepted"]
    msg = rec["error"]
    for w in ["phoskintime_distributive", f"({sys_.idx.state_dim} states)",
              "simulation, full system (no conservation laws)", "max |dy/dt| <= 1e-08", "min of model time after t0",
              "last max |dy/dt| = ", *words]:
        assert w in msg, (w, msg)
    sys_.ic_policy = "steady_state_all"
    from phoskintime.networkmodel.model.network import System

    with pytest.raises(SteadyStateError, match="No accepted steady state") as err:
        System.steady_state_y0(sys_)
    assert isinstance(err.value, RuntimeError) and err.value.record["status"] == which
    assert SteadyStateOptions.of(sys_).method == "simulation"


# ---- the methods on the small families ------------------------------------------------------------------------------
@pytest.mark.parametrize("model_id", [0, 1, 2, 4], ids=["distributive", "sequential", "combinatorial", "saturation"])
def test_the_methods_agree_and_the_polish_lowers_the_norm(model_id):
    from phoskintime.networkmodel.sim.steady import SteadyStateOptions

    sys_, sm = _small(model_id)
    g = np.ones(sys_.idx.state_dim)
    out, recs = {}, {}
    for method in ("simulation", "simulation+newton", "newton"):
        out[method] = sm.steady_state(sys_, t0=0.0, guess=g, tol=1e-8, options=_opts(method))
        recs[method] = dict(sm.last_steady_state)
        assert out[method] is not None, recs[method]
        assert recs[method]["accepted"] and recs[method]["max_abs_rate"] <= 1e-8
        assert recs[method]["stability"]["checked"] and recs[method]["stability"]["max_real_eigenvalue"] < 0
    sim, pol = recs["simulation"], recs["simulation+newton"]
    assert "polish" not in sim and sim["steps"] > 0 and sim["time_reached"] > 0 and sim["wall_time_s"] > 0
    assert sim["method_label"] == "simulation, full system (no conservation laws)"
    assert pol["polish"]["kept"] and pol["polish"]["max_abs_rate_after"] < pol["polish"]["max_abs_rate_before"]
    assert pol["method_label"] == "simulation + newton, full system (no conservation laws)"
    assert pol["max_abs_rate"] < 1e-12  # Newton's quadratic convergence from the simulated point
    assert recs["newton"]["method_label"] == "newton, full system (no conservation laws)"
    # the simulated point is within tol / |slowest rate| of the exact rest point; the polish lands on Newton's
    assert np.max(np.abs(out["simulation"] - out["newton"])) < 1e-6
    assert np.max(np.abs(out["simulation+newton"] - out["newton"])) < 1e-9


def test_a_polish_that_does_not_lower_the_norm_is_not_kept(monkeypatch):
    from phoskintime.networkmodel.sim import steady as S

    sys_, sm = _small(0)
    real = S.newton_polish

    def worse(F, y, Z, **kw):
        out = real(F, y, Z, **kw)
        return {**out, "y": out["y"] + 1e-3, "max_abs_rate": 1.0}

    monkeypatch.setattr(S, "newton_polish", worse)
    y = sm.steady_state(sys_, t0=0.0, guess=np.ones(sys_.idx.state_dim), tol=1e-8,
                        options=S.SteadyStateOptions(method="simulation+newton"))
    rec = sm.last_steady_state
    assert y is not None and rec["accepted"]
    assert rec["polish"] == {**rec["polish"], "kept": False, "reason": "it did not lower max |dy/dt|"}
    assert rec["method_label"] == "simulation (Newton polish not kept), full system (no conservation laws)"
    assert rec["max_abs_rate"] <= 1e-8 and rec["max_abs_rate"] == pytest.approx(rec["polish"]["max_abs_rate_before"])


def test_an_unstable_rest_point_is_refused_with_the_reason(monkeypatch):
    sys_, sm = _small(0)
    monkeypatch.setattr(type(sm), "_stability", lambda *a: {"max_real_eigenvalue": 0.5, "checked": True,
                                                             "of": "full system"})
    assert sm.steady_state(sys_, t0=0.0, guess=np.ones(sys_.idx.state_dim), tol=1e-8) is None
    rec = sm.last_steady_state
    assert rec["status"] == "rejected" and not rec["accepted"]
    assert ("simulation, full system (no conservation laws) was refused, not accepted: largest real eigenvalue 0.5 "
            ">= 0") in rec["error"]


def test_the_log_names_the_method_once_per_model_and_change(monkeypatch):
    import logging

    from phoskintime.networkmodel.sim import simulate_sbml
    from phoskintime.networkmodel.sim.steady import SteadyStateOptions

    class Keep(logging.Handler):
        def __init__(self):
            super().__init__(logging.DEBUG)
            self.records = []

        def emit(self, record):
            self.records.append(record)

    log, keep = logging.getLogger("tests.steady_state_v57"), Keep()
    log.setLevel(logging.DEBUG)
    log.addHandler(keep)
    monkeypatch.setattr(simulate_sbml, "_log", lambda: log)
    sys_, sm = _small(1)
    g = np.ones(sys_.idx.state_dim)
    for method in ("simulation", "simulation", "simulation+newton"):
        sm.steady_state(sys_, t0=0.0, guess=g, tol=1e-8, options=SteadyStateOptions(method=method))
    log.removeHandler(keep)
    assert sum(r.levelno == logging.DEBUG for r in keep.records) == 1  # the repeat
    lines = [r.getMessage() for r in keep.records if r.levelno == logging.INFO and "[SteadyState]" in r.getMessage()]
    assert len(lines) == 2
    assert lines[0].startswith("[SteadyState] simulation, full system (no conservation laws): max |dy/dt| ")
    assert lines[1].startswith("[SteadyState] simulation + newton, full system")
    assert "min of model time" in lines[0] and "tolerance 1e-08" in lines[0]


def test_rest_report_skips_the_eigenvalues_above_the_size_limit(monkeypatch):
    from phoskintime.networkmodel.sim import steady as S

    sys_, sm = _small(0)
    y = sm.steady_state(sys_, t0=0.0, guess=np.ones(sys_.idx.state_dim), tol=1e-8)
    rep = sm.rest_report(sys_, 0.0, y)
    assert rep["max_real_eigenvalue"] < 0 and rep["eigenvalues"] == "full system"
    monkeypatch.setattr(S, "EIGEN_MAX_STATES", 3)
    rep = sm.rest_report(sys_, 0.0, y)
    assert rep["max_real_eigenvalue"] is None
    assert rep["eigenvalues"] == f"skipped: {sys_.idx.state_dim} states > 3 (sim.steady.EIGEN_MAX_STATES)"
    assert rep["max_abs_rate"] <= 1e-8
    y2 = sm.steady_state(sys_, t0=0.0, guess=np.ones(sys_.idx.state_dim), tol=1e-8)
    assert y2 is not None and not sm.last_steady_state["stability"]["checked"]  # accepted on residual and sign


# ---- a large combinatorial model ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def bench116(tmp_path_factory):
    """tools/bench_network.py's network at 12 proteins, combinatorial (116 states; KNOWN_ISSUES V57's model), built
    without data with tests/test_unfitted.py's values and its expr kinase drive 1 + 2 exp(-0.1 t)."""
    from tests.test_skeleton_equivalence import _bench_edges, _build

    tmp = tmp_path_factory.mktemp("bench116")
    kin, tf = _bench_edges(tmp)
    model = _build(tmp / "m", _written_out("combinatorial"), kin, tf)
    assert model.sys.idx.state_dim == 116
    return model.sys


#: the stated time of one steady state of the 116-state model (each method; compile excluded), seconds; on an idle
#: machine it takes well under a second
BENCH_SECONDS = 30.0


@pytest.mark.parametrize("method", ["simulation", "simulation+newton", "newton"])
def test_the_116_state_combinatorial_model_within_the_stated_time(bench116, method, monkeypatch):
    import roadrunner

    from phoskintime.networkmodel.sim.simulate_sbml import model_of
    from phoskintime.networkmodel.sim.steady import SteadyStateOptions

    def refuse(*a, **k):
        raise AssertionError("roadrunner's getFullJacobian was called")

    monkeypatch.setattr(roadrunner.RoadRunner, "getFullJacobian", refuse)
    sys_ = bench116
    sm = model_of(sys_)
    sm._frozen_runner()  # compiled once, outside the timed part
    guess = np.asarray(sys_.y0(), float)
    # the drive 1 + 2 exp(-0.1 t) held at t = 10, not at its value at 0. roadrunner's Newton solver resets the model
    # time to 0 (v0.7.x's method: the inputs at 0, refused by the check at t0 when they differ), so it runs at 0
    t0 = 0.0 if method == "newton" else 10.0
    start = time.perf_counter()
    y = sm.steady_state(sys_, t0=t0, guess=guess, tol=1e-8,
                        options=SteadyStateOptions(method=method, wall_time=BENCH_SECONDS,
                                                    finished_run=method == "newton"))
    took = time.perf_counter() - start
    rec = sm.last_steady_state
    assert y is not None, rec
    assert took < BENCH_SECONDS and rec["wall_time_s"] <= took
    assert rec["accepted"] and rec["stability"]["checked"] and rec["stability"]["max_real_eigenvalue"] < 0
    assert np.max(np.abs(sm.rates(sys_, t0, y))) <= 1e-8  # at rest under the drive at t0 ...
    if t0 > 0:
        assert np.max(np.abs(sm.rates(sys_, 0.0, y))) > 1e-6  # ... and not under the drive at 0
    rep = sm.rest_report(sys_, t0, y)
    assert rep["max_real_eigenvalue"] < 0 and rep["max_abs_rate"] <= 1e-8


# ---- the run options ------------------------------------------------------------------------------------------------
def test_the_options_defaults_and_old_runs():
    from phoskintime.networkmodel.run.options import BY_KEY, from_run
    from phoskintime.networkmodel.sim import steady as S

    assert BY_KEY["steady_state_method"].default == "simulation"
    assert BY_KEY["steady_state_method"].choices == S.METHODS
    assert BY_KEY["steady_state_max_time"].default == S.DEFAULT_MAX_TIME
    assert BY_KEY["steady_state_wall_time"].default == S.DEFAULT_WALL_TIME
    old = from_run({"options": {}})  # a run made before the options
    assert old["steady_state_method"] == "newton"
    assert from_run({"options": {"steady_state_method": "simulation+newton"}})["steady_state_method"] == \
        "simulation+newton"

    class Bare:
        pass

    assert S.SteadyStateOptions.of(Bare()) == S.SteadyStateOptions()
    with pytest.raises(ValueError, match="steady_state_method"):
        S.SteadyStateOptions(method="nleq")
    with pytest.raises(ValueError, match="> 0"):
        S.SteadyStateOptions(wall_time=0.0)


def test_the_config_loader_reads_the_options(tmp_path):
    from pathlib import Path

    from phoskintime.config_loader import load_config_toml

    text = Path("configs/config.toml").read_text()
    assert "steady_state_method" not in text  # the shipped config leaves them at their defaults
    assert load_config_toml("configs/config.toml").options["steady_state_method"] == "simulation"
    new = text.replace('initial_condition_policy = "per_layer"', 'initial_condition_policy = "per_layer"\n'
                       'steady_state_method = "simulation+newton"\nsteady_state_wall_time = 5', 1)
    (tmp_path / "c.toml").write_text(new)
    cfg = load_config_toml(tmp_path / "c.toml")
    assert cfg.options["steady_state_method"] == "simulation+newton" and cfg.options["steady_state_wall_time"] == 5.0
    (tmp_path / "bad.toml").write_text(text.replace('initial_condition_policy = "per_layer"',
                                                    'initial_condition_policy = "per_layer"\nsteady_state_method = "nleq"', 1))
    with pytest.raises(ValueError, match="steady_state_method"):
        load_config_toml(tmp_path / "bad.toml")
