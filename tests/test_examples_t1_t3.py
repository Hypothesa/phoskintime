"""The example mechanisms T1-T3 of the format-2 brief (models/examples/): each compiles, simulates and computes its
formula on the synthetic network, as a model without data and as the example project's fit problem.

- T1 ``site_weighted_activity``: S = sum_k w K_k a_k, a_k the kinase's activity from its own forms (1 at t0; 1 for a
  kinase that is not a protein of the model).
- T2 ``saturating_drive``: a non-negative, saturating drive; rho, sigma_e -> 0 give the distributive model.
- T3 ``activator_repressor``: synthesis from activators and repressors without the abs()/piecewise kink.
"""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.model import mechanism as M

EXAMPLES = M.MODELS_DIR / "examples"
DECLARED = {"site_weighted_activity": {"beta0": 1.0, "beta_site": 1.0},
            "saturating_drive": {"rho": 1e-3, "sigma_e": 1e-3},
            "activator_repressor": {"rho_tx": 2.0, "Ktf": 1.0}}


def _rr(tmp_path, name, **values):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    path = tmp_path / f"{name}.toml"
    path.write_text((EXAMPLES / f"{name}.toml").read_text(encoding="utf-8") + EXPR, encoding="utf-8")
    vals = {**VALUES, **(DECLARED.get(name) or {}), **values}
    kin, tf = _example_edges()
    model = U.build(path, kin, tf, parameters=vals, provenance={g: "user" for g in vals})
    import roadrunner

    return roadrunner.RoadRunner(str(model.write(tmp_path / f"out_{name}")))


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_the_example_loads_and_declares_its_groups(name):
    mech = M.load(EXAMPLES / f"{name}.toml")
    assert set(mech.declared) == set(DECLARED[name])
    assert mech.forms.sets == "singletons"


def test_t1_the_site_inflow_reads_the_kinases_modelled_activity(tmp_path):
    rr = _rr(tmp_path, "site_weighted_activity")
    # K1 is a protein of the example network (site T_3), K2 is not: S of A's S_2 = Kt_K1 act_K1 + Kt_K2
    assert rr["act_K1"] == pytest.approx(1.0, rel=1e-12)  # 1 at t0
    for _ in range(2):
        assert rr["S_A_S_2"] == pytest.approx(rr["Kt_K1"] * rr["act_K1"] + rr["Kt_K2"], rel=1e-12)
        assert np.isfinite(np.asarray(rr.simulate(0.0, 30.0, 7))).all()
    assert rr["act_K1"] != pytest.approx(1.0, rel=1e-9)  # it moves with K1's own states


def test_t2_reduces_to_the_distributive_model(tmp_path):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    t2 = _rr(tmp_path, "saturating_drive", rho=1e-12, sigma_e=1e-12)
    path = tmp_path / "distributive.toml"
    path.write_text((M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8") + EXPR, encoding="utf-8")
    kin, tf = _example_edges()
    base = U.build(path, kin, tf, parameters=VALUES, provenance={g: "user" for g in VALUES})
    import roadrunner

    rd = roadrunner.RoadRunner(str(base.write(tmp_path / "out_d")))
    a, b = np.asarray(t2.simulate(0.0, 60.0, 13)), np.asarray(rd.simulate(0.0, 60.0, 13))
    cols = list(rd.timeCourseSelections)
    assert list(t2.timeCourseSelections) == cols
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12)  # every weight of the example is positive


def test_t2_the_drive_is_never_negative(tmp_path):
    rr = _rr(tmp_path, "saturating_drive")
    sids = [p for p in rr.model.getGlobalParameterIds() if p.startswith("S_")]
    assert sids
    out = rr.simulate(0.0, 60.0, 13, ["time"] + sids)
    assert (np.asarray(out)[:, 1:] >= 0).all()


def test_t3_synthesis_from_activators_and_repressors(tmp_path):
    rr = _rr(tmp_path, "activator_repressor")
    out = np.asarray(rr.simulate(0.0, 60.0, 13))
    assert np.isfinite(out).all()
    synth = [p for p in rr.model.getGlobalParameterIds() if p.startswith("synth_")]
    assert synth
    # every TF weight of the example is positive (no repressors): synth = A (1 + rho_tx a) / (1 + a) with a >= 0,
    # so A <= synth <= rho_tx A (A = 0.1, rho_tx = 2): smooth and bounded, no piecewise branch
    for s in synth:
        assert 0.1 * (1 - 1e-12) <= rr[s] <= 0.2 * (1 + 1e-12), (s, rr[s])


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_the_example_project_builds_the_fit_problem(tmp_path, name):
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(EXAMPLES / f"{name}.toml")], work_dir=tmp_path / "work")
    names = list(prob.parameter_names)
    for g in DECLARED[name]:
        assert any(n.startswith(f"{g}[") for n in names), g
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))
