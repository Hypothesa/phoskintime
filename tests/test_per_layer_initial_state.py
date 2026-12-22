"""KNOWN_ISSUES N18 (owner decision 2026-12-21): the per-layer initial state, initial_condition_policy "per_layer".

Per protein and layer: a measurement at the first time is the start; a layer without one starts at its steady state
under the current parameters, the other states held (SBML initial assignments, exchange.rest_start). No later
measurement is copied back to the first time. Synthetic example project only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model.initial_conditions import rest_layers


class _Idx:
    """Two proteins: A (R, P, two site forms), B (R, P)."""
    proteins = ["A", "B"]
    offset_y = np.array([0, 4])
    state_dim = 6
    offset_c = 6


def _frame(rows, cols=("protein", "time", "fc")):
    return pd.DataFrame(rows, columns=list(cols))


def test_the_rule_per_layer():
    rna = _frame([("A", 4.0, 1.2), ("B", 0.0, 1.0)])          # A's mRNA first measured at 4 min
    prot = _frame([("A", 0.0, 1.0), ("A", 4.0, 1.1)])          # B's protein not measured
    pho = _frame([("A", "S_1", 4.0, 2.0)], ("protein", "psite", "time", "fc"))  # A's sites not at t0
    rest = rest_layers(_Idx(), prot, rna, pho, t_init=0.0)
    assert rest["free"] == [0, 5]  # A's mRNA; B's protein (B's mRNA is measured at 0)
    assert rest["scaled"] == {"A": [1, 2, 3]}  # A's total measured, its split at the steady state
    assert rest["layers"]["A"] == {"mrna": "steady_state", "protein": "data", "forms": "steady_state_split"}
    assert rest["layers"]["B"] == {"mrna": "data", "protein": "steady_state", "forms": "none"}


def test_phospho_at_t0_keeps_the_measured_split():
    prot = _frame([("A", 0.0, 1.0), ("B", 0.0, 1.0)])
    rna = _frame([("A", 0.0, 1.0), ("B", 0.0, 1.0)])
    pho = _frame([("A", "S_1", 0.0, 1.0)], ("protein", "psite", "time", "fc"))
    rest = rest_layers(_Idx(), prot, rna, pho, t_init=0.0)
    assert rest["free"] == [] and rest["scaled"] == {}


@pytest.fixture(scope="module")
def problems(tmp_path_factory):
    from phoskintime.networkmodel.run import api

    d = tmp_path_factory.mktemp("per_layer")
    conf = api.write_example(d / "proj")
    return {pol: api.problem(conf, ["--initial-condition-policy", pol], work_dir=d / pol)
            for pol in ("data", "per_layer")}


def test_the_free_states_are_at_rest_and_the_measured_ones_are_data(problems):
    from phoskintime.networkmodel.sim.trajectory import rhs_value

    s = problems["per_layer"].sys
    rest = s.rest_states()
    assert rest is not None and rest["free"]
    y, yd = s.y0(), s.data_y0()
    t0 = float(s.kin.grid[0])
    assert np.max(np.abs(rhs_value(s, t0, y)[rest["free"]])) < 1e-10
    held = np.setdiff1d(np.arange(y.size), rest["free"])
    assert np.array_equal(y[held], yd[held])


def test_the_start_follows_the_parameters(problems):
    """The steady state is the current θ's: at two different θ the free states differ and both are at rest."""
    from phoskintime.networkmodel.sim.trajectory import rhs_value

    prob = problems["per_layer"]
    obj = prob.numpy_objective()
    s = prob.sys
    rest = s.rest_states()
    th = np.asarray(prob.theta_start, float)
    starts = []
    for shift in (0.0, 0.3):
        theta = th + shift
        _, Y = obj.trajectory(theta)
        starts.append(Y[0])
    assert not np.allclose(starts[0][rest["free"]], starts[1][rest["free"]])
    for y0, shift in zip(starts, (0.0, 0.3)):
        obj.trajectory(th + shift)  # leaves the System at that θ
        assert np.max(np.abs(rhs_value(s, float(s.kin.grid[0]), y0)[rest["free"]])) < 1e-10


def test_no_later_measurement_is_copied_to_the_first_time(problems):
    s = problems["per_layer"].sys
    d = problems["data"].sys
    rest = s.rest_states()
    mrna = [int(s.idx.offset_y[i]) for i in range(s.idx.N) if int(s.idx.offset_y[i]) in rest["free"]]
    assert mrna  # the example's mRNA is first measured after t0
    assert np.all(s.data_y0()[mrna] == 1.0)  # a placeholder, not the first measurement
    assert not np.allclose(s.y0()[mrna], d.data_y0()[mrna])  # "data" copies it; per_layer does not


def test_the_objective_is_finite_and_differs_from_data(problems):
    vals = {k: p.value(np.asarray(p.theta_start, float)) for k, p in problems.items()}
    assert all(np.isfinite(v) for v in vals.values())
    assert vals["per_layer"] != vals["data"]


def test_the_sbml_carries_the_initial_assignments(problems, tmp_path):
    import libsbml

    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    m = model_of(problems["per_layer"].sys)
    doc = libsbml.readSBMLFromString(m.sbml)
    assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0
    ia = {doc.getModel().getInitialAssignment(k).getSymbol() for k in range(doc.getModel().getNumInitialAssignments())}
    rest = problems["per_layer"].sys.rest_states()
    assert {m.state_map[k] for k in rest["free"]} <= ia


def test_the_petab_export_self_check(problems, tmp_path):
    from phoskintime.networkmodel.exchange import petab

    prob = problems["per_layer"]
    ref = petab.export_problem(prob, prob.theta_start, tmp_path / "petab", eff=prob.settings)
    assert ref["observable_self_check_max_rel"] <= 1e-10


def test_the_mrna_fold_change_is_against_its_own_first_time(problems):
    """A layer without a t0 point: its fold change is taken against its own first measured time (fc_start)."""
    from phoskintime.networkmodel.data.baselines import baseline_index

    s = problems["per_layer"].sys
    grid = np.asarray(problems["per_layer"].time_grid if hasattr(problems["per_layer"], "time_grid") else
                      problems["per_layer"].numpy_objective().time_grid, float)
    k = int(baseline_index(grid, "rna", s.baseline_times))
    assert grid[k] > grid[0]


def test_a_definition_cycle_is_a_clear_error(tmp_path):
    """activator_repressor computes A from the mRNA's initial amount: under per_layer that is a cycle."""
    from phoskintime.networkmodel.exchange.rest_start import RestStartError
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    with pytest.raises(Exception) as info:  # at the first build of the SBML model
        prob = api.problem(conf, ["--mechanism", str(M.MODELS_DIR / "examples" / "activator_repressor.toml"),
                                  "--initial-condition-policy", "per_layer"], work_dir=tmp_path / "w")
        prob.value(np.asarray(prob.theta_start, float))
    err = info.value
    while err is not None and not isinstance(err, RestStartError):
        err = err.__cause__ or err.__context__
    assert isinstance(err, RestStartError) and "per_layer" in str(err) and "'data'" in str(err)


def test_a_fitted_mrna_start(tmp_path):
    """Opt-in: a file with the group sbml "Rstart" fits R(0) of the genes without an mRNA point at t0."""
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(M.MODELS_DIR / "examples" / "fitted_mrna_start.toml")],
                       work_dir=tmp_path / "w")
    obj = prob.numpy_objective()
    th = np.asarray(prob.theta_start, float)
    assert np.isfinite(obj.value(th))
    s = prob.sys
    rest = s.rest_states()
    mrna = [int(s.idx.offset_y[i]) for i in range(s.idx.N) if int(s.idx.offset_y[i]) in rest["free"]]
    _, Y = obj.trajectory(th)
    from phoskintime.networkmodel.model.params import unpack_params

    start = np.asarray(unpack_params(np.asarray(obj.coords.to_physical(th) if hasattr(obj.coords, "to_physical")
                                                else th)[: obj.n_model], obj.layout).get("Rstart_i", []), float)
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    m = model_of(s)
    assert all(m.state_map[k].startswith("R_") for k in mrna)
    import libsbml

    doc = libsbml.readSBMLFromString(m.sbml).getModel()
    ia = {doc.getInitialAssignment(k).getSymbol(): libsbml.formulaToL3String(doc.getInitialAssignment(k).getMath())
          for k in range(doc.getNumInitialAssignments())}
    assert all(ia[m.state_map[k]].startswith("Rstart_") for k in mrna)
    assert start.size == 0 or np.all(np.isfinite(start))


def test_the_activator_repressor_examples_run_with_the_default(tmp_path):
    """Round 4: the shipped examples declare the start they need ([mechanism] initial_condition_policy = "data"),
    so a run that leaves the policy at its default (per_layer) builds; a run that sets the policy keeps its own."""
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.run import api

    for name in ("activator_repressor", "activator_repressor_n2"):
        assert M.declared_policy(M.MODELS_DIR / "examples" / f"{name}.toml") == "data"
    assert M.declared_policy(M.MODELS_DIR / "distributive.toml") is None
    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(M.MODELS_DIR / "examples" / "activator_repressor.toml")],
                       work_dir=tmp_path / "w")
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))
    bad = tmp_path / "bad.toml"
    bad.write_text((M.MODELS_DIR / "examples" / "activator_repressor.toml").read_text()
                   .replace('initial_condition_policy = "data"', 'initial_condition_policy = "rest"'))
    with pytest.raises(M.MechanismError, match="initial_condition_policy must be one of"):
        M.declared_policy(bad)
