"""The Jacobian benchmark tool (tools/bench_jacobian.py): the column grouping, the steps, the SBML dependency graph,
and on the synthetic network the structure (a superset of the exact sensitivities' nonzeros), the grouped forward
differences recovering the fit's dense Jacobian, and the agreement of the ways on shape B. AMICI's way runs in the
amici environment (PHOSKINTIME_E2E=1)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("_pkt_bench_jacobian", ROOT / "tools" / "bench_jacobian.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bj = _tool()


# ------------------------------------------------------------------------------------------------ without the engine

def test_groups_are_valid_and_fewer_than_columns():
    rng = np.random.default_rng(1)
    S = rng.random((60, 40)) < 0.06
    S[:, 7] = False  # a column that reaches nothing
    groups = bj.group_columns(S)
    assert bj.check_groups(S, groups)
    assert len(groups) < S.shape[1]
    assert len(groups) >= int(S.sum(axis=1).max())  # a row's nonzeros all need groups of their own
    bad = [np.array([0, 1])] + [np.array([j]) for j in range(2, 40)]
    S2 = S.copy()
    S2[0, [0, 1]] = True
    assert not bj.check_groups(S2, bad)


class _Fake:
    """A residual function with a known sparsity, evaluated as the engine's batch (``residuals_many``)."""

    def __init__(self, S, seed=0):
        self.S = S
        self.W = np.where(S, np.random.default_rng(seed).normal(size=S.shape), 0.0)

    def r(self, x):
        x = np.asarray(x, float)
        return self.W @ np.sin(x) + 0.1 * (self.W ** 2) @ (x ** 2)

    def residuals_many(self, points):
        return [(self.r(p), False) for p in points]


def test_grouped_differences_recover_the_dense_ones():
    rng = np.random.default_rng(2)
    S = rng.random((50, 30)) < 0.08
    f = _Fake(S)
    x = rng.normal(size=30)
    steps = bj.steps_of(x, 1e-3)
    groups = bj.group_columns(S)
    J3, failed = bj.sparse_fd(f, x, S, groups, steps)
    r0 = f.r(x)
    J1 = np.stack([(f.r(x + np.eye(30)[j] * steps[j]) - r0) / steps[j] for j in range(30)], axis=1)
    assert failed == 0
    assert np.max(np.abs(J3 - J1)) <= 1e-12 * np.max(np.abs(J1))
    assert not np.any(J3[~S])


def test_steps_turn_at_the_bounds_as_scipy():
    from scipy.optimize._numdiff import _adjust_scheme_to_bounds

    x = np.array([0.0, 0.9995, -0.9995, 5.0, 0.2])
    lb = np.array([-1.0, -1.0, -1.0, -10.0, 0.1995])
    ub = np.array([1.0, 1.0, 1.0, 10.0, 0.2005])
    h0 = 1e-3 * np.maximum(1.0, np.abs(x))
    want, _ = _adjust_scheme_to_bounds(x, h0, 1, "1-sided", lb, ub)
    got = bj.steps_of(x, 1e-3, lb, ub)
    assert np.allclose(got, (x + want) - x, rtol=1e-12, atol=0)
    assert got[1] < 0 and got[0] > 0 and np.all(x + got <= ub) and np.all(x + got >= lb)


def test_agreement_measures():
    J1 = np.array([[1.0, 0.0], [2.0, 4.0]])
    J = J1.copy()
    J[1, 1] = 4.4
    a = bj.agreement(J, J1)
    assert a["max_rel"] == pytest.approx(0.1)
    assert a["column_max"] == pytest.approx(0.1) and a["column_median"] == pytest.approx(0.05)
    assert bj.agreement(J, J1, rows=np.array([True, False]))["max_rel"] == 0.0


def test_dependency_graph_of_a_small_model(tmp_path):
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    c = m.createCompartment()
    c.setId("c"), c.setSize(1.0), c.setConstant(True)
    for sid in ("X", "Y", "Z", "W"):
        s = m.createSpecies()
        s.setId(sid), s.setCompartment("c"), s.setInitialAmount(1.0), s.setConstant(False)
        s.setBoundaryCondition(False), s.setHasOnlySubstanceUnits(True)
    for pid in ("k1", "k2", "k3", "a", "ref"):
        p = m.createParameter()
        p.setId(pid), p.setValue(1.0), p.setConstant(pid not in ("a", "ref"))
    rule = m.createAssignmentRule()
    rule.setVariable("a"), rule.setMath(libsbml.parseL3Formula("2 * k1"))
    for rid, sub, prod, law in (("r1", "X", "Y", "a * X"), ("r2", "Y", None, "k2 * Y"),
                                ("r3", "Z", None, "k3 * Z")):
        r = m.createReaction()
        r.setId(rid), r.setReversible(False)
        sr = r.createReactant()
        sr.setSpecies(sub), sr.setStoichiometry(1), sr.setConstant(True)
        if prod:
            pr = r.createProduct()
            pr.setSpecies(prod), pr.setStoichiometry(1), pr.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))
    ev = m.createEvent()
    ev.setId("e"), ev.setUseValuesFromTriggerTime(True)
    tr = ev.createTrigger()
    tr.setMath(libsbml.parseL3Formula("time >= 4")), tr.setPersistent(True), tr.setInitialValue(False)
    ea = ev.createEventAssignment()
    ea.setVariable("ref"), ea.setMath(libsbml.parseL3Formula("Y"))
    path = tmp_path / "m.xml"
    libsbml.writeSBMLToFile(doc, str(path))
    g, counts = bj.dependency_graph(path)
    assert counts["events"] == 1 and counts["reactions"] == 3
    assert {"a", "X", "Y", "ref"} <= bj.reach(g, "k1")  # through the rule, the reaction and the event
    assert "Z" not in bj.reach(g, "k1") and "W" not in bj.reach(g, "k1")
    assert bj.reach(g, "k3") == {"k3", "Z", "r3"}
    assert "X" not in bj.reach(g, "k2") and "ref" in bj.reach(g, "k2")


# ------------------------------------------------------------------------------------------- on the synthetic network

def _run(tmp_path, *argv):
    out = tmp_path / "rec.json"
    rec = bj.main(["--label", "test", "--work-dir", str(tmp_path / "work"), "--out", str(out), "--repeat", "1",
                   "--cores", "4", *argv])
    return rec, dict(np.load(rec["work"]["arrays"]))


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("benchjac_small")
    return _run(tmp, "--proteins", "6", "--skip", "threads,reference", "--start-seconds", "3",
                "--scaling-seconds", "0")


def test_small_structure_is_a_superset_of_the_sensitivities(small):
    rec, arrays = small
    for point in ("start", "mid"):
        check = rec["points"][point]["structure_check"]["sensitivities"]
        assert check["exact"] and check["missed"] == 0 and check["nonzero_entries"] > 0
    S = arrays["structure"]
    sens = arrays["Jsens_start"]
    assert np.array_equal(S[:sens.shape[0]] | (sens != 0), S[:sens.shape[0]])
    assert rec["structure"]["density"] < 1.0


def test_small_grouping_recovers_the_fits_jacobian(small):
    rec, arrays = small
    assert rec["structure"]["groups"] < rec["structure"]["columns"]
    for point in ("start", "mid"):
        r = rec["points"][point]
        assert r["fd_current"]["step"]["reproduced"]  # the tool's steps are the engine's
        assert r["fd_sparse"]["failed"] == 0
        S = arrays["structure"]
        J1, J3 = arrays[f"J1_{point}"], arrays[f"J3_{point}"]
        # inside the structure the grouped columns are the fit's own difference quotients, up to the integrator's
        # noise; outside, the fit's quotients are that noise alone
        noise = r["structure_check"]["fd_current"]["outside_max_over_max"] * np.max(np.abs(J1))
        assert np.max(np.abs(np.where(S, J3 - J1, 0.0))) <= max(10 * noise, 1e-10 * np.max(np.abs(J1)))
        assert r["fd_sparse"]["agreement"]["max_rel"] <= 1e-3


def test_small_records_the_start(small):
    rec, _ = small
    st = rec["start"]
    assert st["jacobian"] == "difference_quotient"
    assert st["simulations"] == st["evaluations"] + st["jacobians"] * rec["structure"]["columns"]
    assert st["cost_model"]["simulations_per_jacobian"]["fd_sparse"] == rec["structure"]["groups"]


@pytest.fixture(scope="module")
def shape_b(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("benchjac_b")
    return _run(tmp, "--shape", "B", "--skip", "threads,start")


def test_shape_b_agreement(shape_b):
    rec, arrays = shape_b
    r = rec["points"]["start"]
    s = rec["structure"]
    assert s["columns"] == 195 and s["groups"] < s["columns"] // 3
    assert r["structure_check"]["sensitivities"]["missed"] == 0
    assert r["fd_sparse"]["agreement"]["max_rel"] <= 1e-6  # the fit's quotients' noise outside the structure
    # the exact sensitivities differ from the forward differences by their truncation error (step 1e-3)
    assert 1e-5 <= r["sensitivities"]["agreement_data_rows"]["max_rel"] <= 1e-2
    errs = r["reference"]["error_data_rows"]
    assert errs["sensitivities"]["median"] < errs["fd_current"]["median"]


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="AMICI's compile: set PHOSKINTIME_E2E=1")
def test_amici_way_on_the_small_shape(small, tmp_path):
    pytest.importorskip("amici")
    rec, _ = small
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    out = bj.main_amici([str(path), "--repeat", "1", "--model-dir", str(tmp_path / "amici_model")])
    for point in ("start", "mid"):
        a = out[point]
        assert a["status"] == 0 and a["residuals_max_rel"] < 1e-5
        assert a["structure_check"]["missed"] == 0
        assert a["sensitivities_vs_amici"]["max_rel"] < 1e-5
