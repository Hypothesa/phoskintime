"""KNOWN_ISSUES V33: a TF that is a kinase enters the TF input either with its activity on a 1-min time scale
(tf_kinase_input = "activity", the former default) or with its dimensionless drive ("drive", default since v0.7.0).
Both are unit-consistent: libSBML reports no unit warning (10513) on the TFinput rules."""
import numpy as np
import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.exchange import sbml_model as sm
from phoskintime.networkmodel.run.options import BY_KEY
from tests.test_export_petab import Sys


def _plan(mode, model=0):
    s = Sys(model)
    s.tf_kinase_input = mode
    return s, ex.make_plan(s, s.p, model_code=model)


def test_default_is_the_drive():
    assert BY_KEY["tf_kinase_input"].default == "drive" and BY_KEY["tf_kinase_input"].run_default == "activity"


@pytest.mark.parametrize("mode,term", [("activity", "(K_MAPK1 * tf_activity_time)"), ("drive", "(K_MAPK1 / ck_MAPK1)")])
def test_kinase_driven_tf_term_and_units(tmp_path, mode, term):
    s, plan = _plan(mode)
    assert term in plan.assignments["TFinput_EGFR"]
    assert ("tf_activity_time" in plan.parameters) == (mode == "activity")
    res = sm.write_sbml(plan, s, tmp_path / "m.xml")
    assert res["errors"] == 0 and not [m for m in res["messages"] if "10513" in str(m)]
    assert ex.verify_rhs(plan, s)["max_abs_rhs_error"] < 1e-12


def test_activity_with_time_scale_is_numerically_the_former_model():
    s, a = _plan("activity")
    t, y = 1.0, np.asarray(s.y0(), float) + 0.123
    rhs_a = ex.evaluate_reaction_plan_rhs(a, s, t, y)
    s2, d = _plan("drive")
    rhs_d = ex.evaluate_reaction_plan_rhs(d, s2, t, y)
    plan_old = ex.make_plan(s, s.p, model_code=0)  # activity again: deterministic
    np.testing.assert_array_equal(rhs_a, ex.evaluate_reaction_plan_rhs(plan_old, s, t, y))
    assert not np.allclose(rhs_a, rhs_d)  # the drive changes the model where c_k != 1


def test_drive_model_stays_defined_in_a_kinase_knockout(tmp_path):
    """The SBML model writes the drive itself (not Kt / c_k), so c_k = 0 simulates (experiments, phoskintime.networkmodel.sim)."""
    import roadrunner

    s, plan = _plan("drive")
    xml = tmp_path / "m.xml"
    assert sm.write_sbml(plan, s, xml)["errors"] == 0
    assert "/ ck_" not in xml.read_text()
    rr = roadrunner.RoadRunner(str(xml))
    rr.setValue("ck_MAPK1", 0.0)
    assert np.all(np.isfinite(np.asarray(rr.simulate(0, 60, 7))))
