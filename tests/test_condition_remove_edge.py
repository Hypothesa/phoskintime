"""A condition's ``remove_edge`` has the in-silico experiment's meaning (KNOWN_ISSUES V61; owner decision 2026-12-20).

"Conditions follow the same default as simulate (knockout: the removed edge's contribution is lost, the other
weights and the row's degree unchanged), and ``renormalise = true`` is available in a condition too, with the same
meaning as ``sim.experiments``' option."

On the example project (rows: B_Y_4 <- K1 0.7, K2 0.3; B <- A -0.35, T1 0.3, degree 0.65), a condition's own System
after ``data.conditions.structural_setup`` is written as SBML and compared with ``sim.experiments.apply_structure``
on the unperturbed model at the same θ: the rule values (``S_B_Y_4``, ``TFinput_B``) and the whole time course.
Under λ option 4 (``fit.dirichlet``) the removed edge stays removed through ``System.update``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phoskintime.networkmodel import sim
from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.sim.experiments import Perturbation, SpecError, apply_structure

LIKELIHOOD = M.MODELS_DIR.parent / "configs" / "priors_likelihood.toml"
TIMES = np.array([0.0, 5.0, 30.0, 120.0, 480.0])
KINASE_EDGE = dict(kinase="K1", site="B_Y_4")
TF_EDGE = dict(tf="A", gene="B")


def _problem(tmp_path: Path, mechanism=None):
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    args = [] if mechanism is None else ["--mechanism", str(mechanism), "--prior-file", str(LIKELIHOOD),
                                         "--observation-model", "log_fc_gaussian"]
    return api.problem(conf, args, work_dir=tmp_path / "w")


@pytest.fixture(scope="module")
def problems(tmp_path_factory):
    root = tmp_path_factory.mktemp("cond_edge")
    return {"plain": _problem(root / "plain"),
            "kinase": _problem(root / "kinase", M.MODELS_DIR / "examples" / "dirichlet_weights.toml"),
            "tf": _problem(root / "tf", M.MODELS_DIR / "examples" / "dirichlet_tf_weights.toml")}


def _at_start(problem):
    """A private System of the problem at θ_start, and the parameters by group."""
    from phoskintime.networkmodel.model.params import unpack_params

    params = unpack_params(np.asarray(problem.theta_start, float)[: problem.n_model], problem.layout)
    sys_obj = problem.sys.private()
    sys_obj.update(**params)
    return sys_obj, params


def _sbml(sys_obj) -> str:
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    sys_obj._sbml_model = None
    m = model_of(sys_obj)
    m.set_parameters(sys_obj)
    return m.sbml


def _condition(problem, perturbation):
    """The SBML of a condition's own System with ``perturbation`` (``structural_setup``), at θ_start."""
    from phoskintime.networkmodel.data.conditions import structural_setup

    sys_obj, params = _at_start(problem)
    structural_setup(sys_obj, [perturbation])
    sys_obj.update(**params)  # a parameter update after the removal (λ option 4: the shares are written again)
    return sys_obj, _sbml(sys_obj)


def _run(sbml: str):
    import roadrunner

    rr = roadrunner.RoadRunner(sbml)
    rules = {v: rr[v] for v in ("S_B_Y_4", "TFinput_B")}
    rr.timeCourseSelections = ["time", *rr.model.getFloatingSpeciesIds()]
    res = rr.simulate(times=TIMES)
    return rules, {name: np.asarray(res[name]) for name in res.colnames}


def _compare(problem, perturbation):
    sys_obj, cond = _condition(problem, perturbation)
    base, _ = _at_start(problem)
    model = sim.FittedModel.from_sbml(_sbml(base))
    simulate = apply_structure(model, [perturbation])
    (r_c, y_c), (r_s, y_s) = _run(cond), _run(simulate)
    for var in r_c:
        assert r_c[var] == pytest.approx(r_s[var], rel=1e-12, abs=1e-15), var
    assert set(y_c) == set(y_s)
    for name in y_c:
        np.testing.assert_allclose(y_c[name], y_s[name], rtol=1e-6, atol=1e-10, err_msg=name)
    return sys_obj, r_c


@pytest.mark.parametrize("name", ["plain", "kinase", "tf"])
@pytest.mark.parametrize("edge", [KINASE_EDGE, TF_EDGE], ids=["kinase_edge", "tf_edge"])
def test_a_conditions_remove_edge_is_simulates_knockout(problems, name, edge):
    """The default: the removed edge's contribution is lost; the other weights and the TF degree are kept."""
    problem = problems[name]
    sys_obj, rules = _compare(problem, Perturbation("remove_edge", **edge))
    np.testing.assert_array_equal(sys_obj.tf_deg, problem.sys.tf_deg)
    if name == "plain" and edge is TF_EDGE:
        # TFinput_B = 0.3 · TFD_T1 / 0.65 (the knockout), not TFD_T1 (the degree recomputed: before V61)
        import roadrunner

        rr = roadrunner.RoadRunner(_sbml(sys_obj))
        assert rules["TFinput_B"] == pytest.approx(0.3 * rr["TFD_T1"] / 0.65, rel=1e-12)


@pytest.mark.parametrize("edge", [KINASE_EDGE, TF_EDGE], ids=["kinase_edge", "tf_edge"])
def test_renormalise_in_a_condition_is_simulates_renormalise(problems, edge):
    _compare(problems["plain"], Perturbation("remove_edge", **edge, renormalise=True))


def test_renormalise_in_a_condition_refuses_what_simulate_refuses_and_a_fitted_row(problems):
    from phoskintime.networkmodel.data.conditions import structural_setup

    sys_obj, _ = _at_start(problems["plain"])
    with pytest.raises(SpecError, match="only kinase of the site"):  # A_S_1 <- K1 alone
        structural_setup(sys_obj, [Perturbation("remove_edge", kinase="K1", site="A_S_1", renormalise=True)])
    sys_obj, _ = _at_start(problems["kinase"])
    with pytest.raises(SpecError, match="fitted shares"):
        structural_setup(sys_obj, [Perturbation("remove_edge", **KINASE_EDGE, renormalise=True)])


@pytest.mark.parametrize("name, edge, matrix", [("kinase", KINASE_EDGE, "W_global"), ("tf", TF_EDGE, "tf_mat")])
def test_the_lambda_4_update_keeps_a_removed_edge_removed(problems, name, edge, matrix):
    """Under λ option 4 ``System.update`` writes every fitted share back into the matrix; a condition's removed edge
    is not written back (before V61 it was: the next update put the edge back)."""
    from phoskintime.networkmodel.data.conditions import structural_setup

    problem = problems[name]
    sys_obj, params = _at_start(problem)
    structural_setup(sys_obj, [Perturbation("remove_edge", **edge)])
    (row, col), = sys_obj.removed_edges["site_kinases" if matrix == "W_global" else "regulators"]
    assert getattr(sys_obj, matrix)[row, col] == 0.0
    group = "v_site_kinases" if matrix == "W_global" else "v_regulators"
    moved = {**params, group: np.asarray(params[group], float) * np.linspace(0.5, 2.0, len(params[group]))}
    sys_obj.update(**moved)
    assert getattr(sys_obj, matrix)[row, col] == 0.0
    # and the other edges of the row are the fitted shares at the new v (the removed v counted: the knockout)
    fresh, _ = _at_start(problem)
    fresh.update(**moved)
    M_new, M_ref = getattr(sys_obj, matrix).tocsr(), getattr(fresh, matrix).tocsr()
    others = [c for c in M_ref.getrow(row).indices if c != col]
    assert others and all(M_new[row, c] == M_ref[row, c] for c in others)
    # without the record the update writes the removed edge back (the bug, found by code reading in V61)
    sys_obj.removed_edges = {}
    sys_obj.update(**moved)
    assert getattr(sys_obj, matrix)[row, col] == M_ref[row, col] != 0.0
