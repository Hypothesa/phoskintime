"""Conservation laws and the steady-state method (owner decision 2026-12-19).

- roadrunner's own moiety analysis in the steady-state solver resets the initial amounts and the initial
  assignments to the SBML file's (reproduced below): PhosKinTime never uses it.
- The laws are computed at compile time (model.conservation: the left null space of the stoichiometry). None
  (every shipped file): Newton on the full system. Some: Newton on the moiety-reduced system, each conserved total set
  from the actual initial state; the rest point keeps the data's totals, not the file's.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.mechanism_files import written_out


def _pool_sbml(tmp_path):
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("pool")
    c = m.createCompartment()
    c.setId("c"), c.setSize(1), c.setConstant(True)
    for sid_, v in (("A", 8.0), ("Ap", 2.0)):
        s = m.createSpecies()
        s.setId(sid_), s.setCompartment("c"), s.setInitialAmount(v), s.setHasOnlySubstanceUnits(True)
        s.setBoundaryCondition(False), s.setConstant(False)
    for pid, v in (("k1", 0.3), ("k2", 0.1)):
        p = m.createParameter()
        p.setId(pid), p.setValue(v), p.setConstant(True)
    t0 = m.createParameter()
    t0.setId("T0"), t0.setConstant(True)
    ia = m.createInitialAssignment()
    ia.setSymbol("T0"), ia.setMath(libsbml.parseL3Formula("A + Ap"))
    for rid, a, b, law in (("act", "A", "Ap", "k1*A"), ("deact", "Ap", "A", "k2*Ap")):
        r = m.createReaction()
        r.setId(rid), r.setReversible(False)
        x = r.createReactant()
        x.setSpecies(a), x.setStoichiometry(1), x.setConstant(True)
        y = r.createProduct()
        y.setSpecies(b), y.setStoichiometry(1), y.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))
    path = tmp_path / "pool.xml"
    path.write_text(libsbml.writeSBMLToString(doc), encoding="utf-8")
    return path


def test_roadrunners_moiety_analysis_resets_the_initial_amounts_to_the_files(tmp_path):
    import roadrunner

    rr = roadrunner.RoadRunner(str(_pool_sbml(tmp_path)))
    rr.model.setFloatingSpeciesInitAmounts([50.0, 0.0])  # set at run time: total 50 (the file's: 8 + 2 = 10)
    rr.resetAll()
    assert rr["T0"] == pytest.approx(50.0)  # the initial assignment follows the run-time initial amounts
    solver = rr.getSteadyStateSolver()
    solver.setValue("allow_presimulation", False)
    solver.setValue("auto_moiety_analysis", True)
    rr.steadyState()
    # the analysis regenerated the model: the initial amounts and the initial assignment are the file's again
    assert list(rr.model.getFloatingSpeciesInitAmounts()) == [8.0, 2.0]
    assert rr["T0"] == pytest.approx(10.0)
    # and with it off, Newton on the full system of a conserved pool fails (singular Jacobian)
    rr2 = roadrunner.RoadRunner(str(_pool_sbml(tmp_path)))
    rr2.getSteadyStateSolver().setValue("auto_moiety_analysis", False)
    rr2.getSteadyStateSolver().setValue("allow_presimulation", False)
    with pytest.raises(Exception):
        rr2.steadyState()


def _pool_mechanism(tmp_path):
    """The distributive file without translation and without any protein decay: each protein's forms are a pool."""
    text = written_out("distributive")  # the skeleton written out: translation and protein_decay are dropped below
    head, *blocks = text.split("[[reactions]]")
    keep = [b for b in blocks if not any(f'kind = "{k}"' in b for k in ("translation", "protein_decay",
                                                                        "phospho_decay"))]
    assert len(keep) == len(blocks) - 3
    text = "[[reactions]]".join([head, *keep])
    text = text.replace('name = "distributive"', 'name = "distributive_pool"', 1)
    path = tmp_path / "pool.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_shipped_files_have_no_conservation_laws():
    import phoskintime.networkmodel.exchange.sbml as ex
    from tests.test_export_petab import Sys

    for code in (0, 1, 2):  # distributive, sequential, combinatorial
        plan = ex.make_plan(Sys(code), Sys(code).p, model_code=code)
        assert plan.conservation_laws == []


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    from phoskintime.networkmodel.run import api

    tmp = tmp_path_factory.mktemp("pool")
    conf = api.write_example(tmp / "proj")
    return api.problem(conf, ["--mechanism", str(_pool_mechanism(tmp))], work_dir=tmp / "w")


def test_a_pool_has_one_law_per_protein(pool):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    m = model_of(pool.sys)
    idx = pool.sys.idx
    laws = m.conservation_laws
    assert len(laws) == len(idx.proteins)
    for gene, sites in zip(idx.proteins, idx.sites):
        forms = {f"P_{gene}", *[f"X_{gene}_{s}" for s in sites]}
        assert {frozenset(l) for l in laws} >= {frozenset(forms)}
    for law in laws:
        assert set(law.values()) == {1.0}


def test_the_rest_point_keeps_the_initial_states_totals_not_the_files(pool):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    sys_ = pool.sys
    m = model_of(sys_)
    file_y0 = np.asarray(sys_.y0(), float)  # the SBML file's initial amounts are the data-built state
    guess = file_y0.copy()
    for i, sites in enumerate(sys_.idx.sites):  # another total for every pool (the protein forms)
        o = int(sys_.idx.offset_y[i])
        guess[o + 1: o + 2 + len(sites)] *= 1.7 + 0.1 * i
    y = m.steady_state(sys_, t0=0.0, guess=guess, tol=1e-8)
    assert y is not None, m.last_steady_state
    assert m.last_steady_state["method"].startswith("newton, moiety-reduced")
    assert m.last_steady_state["accepted"]
    for i, sites in enumerate(sys_.idx.sites):
        o = int(sys_.idx.offset_y[i])
        sl = slice(o + 1, o + 2 + len(sites))
        assert y[sl].sum() == pytest.approx(guess[sl].sum(), rel=1e-9)  # the initial state's total
        assert y[sl].sum() != pytest.approx(file_y0[sl].sum(), rel=1e-3)  # not the file's
    assert np.max(np.abs(m.rates(sys_, 0.0, y))) <= 1e-8


def test_a_failed_solve_says_which_method_and_returns_none(pool):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    m = model_of(pool.sys)
    guess = np.full_like(np.asarray(pool.sys.y0(), float), np.nan)
    assert m.steady_state(pool.sys, t0=0.0, guess=guess, tol=1e-8) is None
    assert m.last_steady_state["method"].startswith("newton, moiety-reduced")
    assert not m.last_steady_state["accepted"]
