"""Unit tests for the reaction topology without requiring python-libsbml.

Run from the repository root:
    python -m pytest -q tests/test_export_model_to_sbml.py
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix
import pytest

import phoskintime.networkmodel.exchange.sbml as ex

# Exported-network fixture used by two tests. It is not tracked in git.
FIXTURE_DIR = Path(__file__).resolve().parent / "fitted_ode_test"
FIXTURE_MISSING_REASON = "missing fixture directory tests/fitted_ode_test/ (not tracked in git)"


class FakeKinase:
    grid = np.array([0.0, 1.0, 4.0])
    Kmat = np.array([[1.0, 2.0, 2.5], [1.0, 1.5, 3.0]])

    def eval(self, t):
        # Independent PCHIP drive (scipy), as the fit uses since N17; hold the end values outside the knots.
        from scipy.interpolate import PchipInterpolator

        tt = min(max(float(t), self.grid[0]), self.grid[-1])
        return PchipInterpolator(self.grid, self.Kmat, axis=1)(tt)


class FakeSystem:
    def __init__(self):
        self.idx = SimpleNamespace(
            proteins=["EGFR", "MAPK1"],
            kinases=["EGFR", "MAPK1"],
            sites=[["T_693", "Y_1172"], ["T_185"]],
            N=2, total_sites=3, state_dim=7,
            offset_y=np.array([0, 4]), offset_s=np.array([0, 2]),
        )
        self.kin = FakeKinase()
        self.W_global = csr_matrix([[.5, .15], [.4, 0], [.3, 0]])
        self.tf_mat = csr_matrix([[0, .4], [.2, 0]])
        self.tf_deg = np.array([.4, .2])
        self._y0 = np.array([1, 1.1, .2, .3, 1, 1, .5])
        self.p = dict(A_i=np.array([.0235,.4]), B_i=np.array([.02,.5]),
                      C_i=np.array([.1,.7]), D_i=np.array([.014,.12]),
                      E_i=np.array([.56,.7]), Dp_i=np.array([.12,.01,.04]),
                      c_k=np.array([.06,.5]), tf_scale=1.377)

    def y0(self):
        return self._y0

    def rhs(self, t, y):
        # Independently reconstruct source System.rhs (distributive) for a test.
        p = self.p
        K = self.kin.eval(t)*p["c_k"]
        drive = self.W_global @ K
        TF = self.tf_mat @ K
        TF = TF/self.tf_deg
        d = np.zeros(7)
        for i in range(2):
            off = int(self.idx.offset_y[i]); so = int(self.idx.offset_s[i])
            R, P = y[off], y[off+1]
            q = TF[i]/(1+abs(TF[i])); s = p["tf_scale"]
            synth = p["A_i"][i]*(1+s*q/(1+q+1e-6)) if q >= 0 else p["A_i"][i]/(1+s*abs(q))
            d[off] = synth-p["B_i"][i]*R
            d[off+1] = p["C_i"][i]*R-p["D_i"][i]*P
            for j in range(len(self.idx.sites[i])):
                x=y[off+2+j]; rate=drive[so+j]
                d[off+1]-=rate*P-p["E_i"][i]*x
                d[off+2+j]=rate*P-(p["E_i"][i]+p["D_i"][i]+p["Dp_i"][so+j])*x
        return d


def test_reaction_graph_has_correct_edges_and_stoichiometry():
    system=FakeSystem()
    plan=ex.make_plan(system, system.p)
    assert len(plan.species)==9
    assert len(plan.reactions)==17
    assert sum(r.name.startswith("phosphorylation") for r in plan.reactions)==3
    assert all(r.reactants and r.products for r in plan.reactions if r.name.startswith("phosphorylation"))
    phosphorylation={r.name:r for r in plan.reactions if r.name.startswith("phosphorylation")}
    assert phosphorylation["phosphorylation EGFR_T_693"].modifiers == ("K_EGFR","K_MAPK1")
    transcription={r.name:r for r in plan.reactions if r.name.startswith("transcription")}
    assert transcription["transcription EGFR"].modifiers == ("K_MAPK1",)
    assert transcription["transcription MAPK1"].modifiers == ("K_EGFR",)
    assert plan.species["R_EGFR"]==1.
    assert plan.species["P_EGFR"]==1.1
    assert plan.species["X_EGFR_T_693"]==.2
    assert "Ptotal_EGFR" in plan.assignments
    assert "S_EGFR_T_693" in plan.assignments
    assert "tf_scale" in plan.parameters
    assert "tf_scale" in plan.assignments["synth_EGFR"]
    assert "TFinput_EGFR" in plan.assignments["q_EGFR"]
    assert "K_MAPK1" in plan.assignments["TFinput_EGFR"]


def test_rhs_numeric_matches_original():
    """The plan's right-hand side equals the test system's own hand-written one (an independent reference), and the
    written SBML in roadrunner equals the plan (verify_rhs)."""
    sys=FakeSystem()
    plan=ex.make_plan(sys, sys.p)
    y = np.maximum(np.asarray(sys.y0(), float), 0.0) + 0.123
    for t in (0.0, 0.5, 1.0):
        np.testing.assert_allclose(ex.evaluate_reaction_plan_rhs(plan, sys, t, y), sys.rhs(t, y), rtol=1e-8,
                                   atol=1e-10)
    v=ex.verify_rhs(plan,sys)
    assert v["max_abs_rhs_error"] < 1e-10
    assert v["tested_times"] == [0.,.5,1.]


def test_sbml_identifiers_do_not_alias():
    sys=FakeSystem()
    sys.idx.sites=[["T-693", "T_693"], ["T_185"]]
    with pytest.raises(ValueError, match="collision"):
        ex.make_plan(sys,sys.p)


def test_rhs_is_evaluated_from_exported_formulas_not_just_duplicate_python():
    system = FakeSystem()
    plan = ex.make_plan(system, system.p)
    y = system.y0() + .123
    reference = system.rhs(1.0, y)
    assert np.allclose(ex.evaluate_reaction_plan_rhs(plan, system, 1.0, y), reference)
    # Deliberately break one exported rule; numerical check must detect it.
    plan.assignments["S_EGFR_T_693"] = "0"
    altered = ex.evaluate_reaction_plan_rhs(plan, system, 1.0, y)
    assert not np.allclose(altered, reference)


def test_external_kinase_vs_simulated_protein_tf_drivers():
    system = FakeSystem()
    system.idx.kinases = ["EGFR"]
    system.kin = SimpleNamespace(
        grid=np.array([0., 1.]),
        Kmat=np.array([[1., 2.]]),
        eval=lambda t: np.array([1. if t < 1 else 2.]),
    )
    system.W_global = csr_matrix(np.array([[.5],[.4],[.3]]))
    system.p["c_k"] = np.array([.06])
    plan = ex.make_plan(system, system.p)
    # MAPK1 is now a non-kinase model state; TF network must use its total protein.
    assert "Ptotal_MAPK1" in plan.assignments["TFinput_EGFR"]
    transcription = next(r for r in plan.reactions if r.name == "transcription EGFR")
    assert set(transcription.modifiers) == {"P_MAPK1", "X_MAPK1_T_185"}
    assert "K_EGFR" in plan.assignments["TFinput_MAPK1"]


def test_real_libsbml_validates_complete_reaction_network(tmp_path):
    libsbml = pytest.importorskip("libsbml")
    from phoskintime.networkmodel.exchange import sbml_model as sm

    sys = FakeSystem()
    plan = ex.make_plan(sys, sys.p)
    path = tmp_path / "network.xml"
    res = sm.write_sbml(plan, sys, path)
    assert res["errors"] == 0
    parsed = libsbml.readSBMLFromFile(str(path))
    assert parsed.getModel().getNumReactions() == 17
    assert sum(r.getNumModifiers() for r in parsed.getModel().getListOfReactions()) > 0


def test_the_unit_check_is_off_by_default_and_still_reachable(tmp_path):
    """The unit category costs 650.9 s and reports nothing on a real model; the other six cost 1.08 s.

    Measured on the 6.5 MB SBML of a 206-gene distributive run: units alone 650.9 s / 0 messages, every other
    category together 1.08 s / 0 messages (`KNOWN_ISSUES` V47 records the same figure for the Explorer). It was
    paid on every write -- the PEtab export at theta_start and again at theta_hat, the throwaway copy inside
    `verify_rhs`, and every `simulate_sbml` System -- which is what made a first sensitivity jacobian take
    minutes. Off by default, still available for when the writer itself changes.
    """
    libsbml = pytest.importorskip("libsbml")
    from phoskintime.networkmodel.exchange import sbml_model as sm

    assert sm.UNITS_CONSISTENCY is False, "the unit check is back on by default: that is 11 minutes a write"
    sys = FakeSystem()
    plan = ex.make_plan(sys, sys.p)
    path = tmp_path / "network.xml"
    res = sm.write_sbml(plan, sys, path)
    assert res["errors"] == 0 and res["units_checked"] is False
    # the other categories still run: a model with a real error is still refused
    asked = sm.validate_sbml(path, units=True)
    assert asked["units_checked"] is True
    assert asked["errors"] == 0, "the small model should pass the unit check too"


@pytest.mark.parametrize("policy", ["hold", "baseline"])
def test_sbml_pchip_drive_matches_the_drive(policy):
    """B7: the SBML piecewise cubic equals the PCHIP drive (phoskintime.networkmodel.model.kinase_drive) to <= 1e-12 at >= 1,000
    points, including every knot and points just past the last knot, for both extrapolation policies."""
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    grid = np.array([0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0])
    rng = np.random.default_rng(9)
    K = rng.uniform(0.2, 3.0, (3, grid.size))
    K[1, 4:8] = 1.5
    drv = KinaseDrive(grid, K, extrapolation=policy, tau=45.0)
    t = np.unique(np.concatenate([np.linspace(-1.0, 960.0, 1200), grid, 960.0 + np.array([1e-9, 1e-3, 1.0, 30.0,
                                                                                            500.0, 5000.0])]))
    assert t.size >= 1000

    def piecewise(*a):
        for j in range(0, len(a) - 1, 2):
            if a[j + 1]:
                return a[j]
        return a[-1]

    for k in range(K.shape[0]):
        f = ex.piecewise_pchip(grid, K[k], drv.slopes[k], policy, 45.0)
        code = compile(f.replace("^", "**"), "<sbml>", "eval")
        got = np.array([eval(code, {"__builtins__": {}}, {"time": float(tt), "piecewise": piecewise,
                                                          "lt": lambda a, b: a < b, "leq": lambda a, b: a <= b,
                                                          "exp": np.exp}) for tt in t])
        ref = np.array([float(drv.evaluate(float(tt), grid=grid, Kmat=K, slopes=drv.slopes)[k]) for tt in t])
        assert np.max(np.abs(got - ref)) <= 1e-12 * max(1.0, np.max(np.abs(ref)))
