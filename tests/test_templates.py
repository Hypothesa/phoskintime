"""Species templates (no-hardcoding phase 3c): the extra block of the state vector, compartments with transport,
kinase–substrate complexes (``model.templates``)."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.templates import Extra, Fold, blocks_end, extras_of, fold_view

KIN = pd.DataFrame({"protein": ["A", "A", "B"], "psite": ["S_1", "T_5", "Y_3"], "kinase": ["K1", "K2", "K1"]})


# ---- step 1: the layout extension -------------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["distributive", "sequential", "combinatorial", "saturation"])
def test_the_presets_have_no_extra_block(family):
    from phoskintime.networkmodel.model.network import Index

    mech = M.builtin(M.MODEL_CODES[family])
    assert mech.forms.templates is None
    idx = Index(KIN, forms=mech.forms)
    assert idx.extras == () and idx.offset_c == idx.state_dim == blocks_end(idx)
    assert idx.fold is None
    assert int(idx.block(idx.N - 1).stop) == idx.state_dim  # the last block ends the state vector, as in v0.7.1


class _FakeTemplates:
    """Two extras after the blocks: a copy of A's first form and a free kinase."""

    home = "cyt"
    complexes = (SimpleNamespace(enzyme_initial=0.5),)

    def extras(self, idx, interactions):
        return (Extra("copy", protein=0, form=0, compartment="nuc"), Extra("enzyme", kinase="K1", compartment="cyt"))


def _fake_index():
    from phoskintime.networkmodel.model.network import Index

    forms = dataclasses.replace(M.builtin(0).forms, templates=_FakeTemplates())
    return Index(KIN, forms=forms)


def test_the_extra_block_comes_after_every_protein_block():
    from phoskintime.networkmodel.model.network import Index

    plain = Index(KIN, forms=M.builtin(0).forms)
    idx = _fake_index()
    assert list(idx.offset_y) == list(plain.offset_y)  # the blocks do not move
    assert idx.offset_c == plain.state_dim and idx.state_dim == plain.state_dim + 2
    assert extras_of(idx)[1].kind == "enzyme"
    np.testing.assert_array_equal(idx.extra_initial(), [0.0, 0.5])


def test_the_initial_state_of_the_extra_block():
    from phoskintime.networkmodel.model.initial_conditions import build_y0_from_data

    idx = _fake_index()
    prot = pd.DataFrame({"protein": ["A", "B"], "time": [0.0, 0.0], "fc": [1.0, 1.0]})
    y0 = build_y0_from_data(idx, prot, None, None)
    assert y0.size == idx.state_dim
    np.testing.assert_array_equal(y0[idx.offset_c:], [0.0, 0.5])
    from phoskintime.networkmodel.model.network import Index

    plain = build_y0_from_data(Index(KIN, forms=M.builtin(0).forms), prot, None, None)
    np.testing.assert_array_equal(y0[:idx.offset_c], plain)  # the blocks are filled as before


def test_fold_view():
    fold = Fold(cols=np.array([5, 6]), bases=np.array([1, 2]), compartments=("nuc", "cyt"), home="cyt",
                form_cols=np.array([1, 2, 4]))
    Y = np.arange(14, dtype=float).reshape(2, 7)
    assert fold_view(Y, None) is Y
    all_ = fold_view(Y, fold)
    np.testing.assert_array_equal(all_[:, 1], Y[:, 1] + Y[:, 5])
    np.testing.assert_array_equal(all_[:, 2], Y[:, 2] + Y[:, 6])
    np.testing.assert_array_equal(all_[:, [0, 3, 4, 5, 6]], Y[:, [0, 3, 4, 5, 6]])
    home = fold_view(Y, fold, "cyt")  # the blocks and the complexes in the home compartment, not the copies
    np.testing.assert_array_equal(home[:, 1], Y[:, 1])
    np.testing.assert_array_equal(home[:, 2], Y[:, 2] + Y[:, 6])
    nuc = fold_view(Y, fold, "nuc")  # only the copies in nuc, in their forms' columns
    np.testing.assert_array_equal(nuc[:, [1, 2, 4]], np.c_[Y[:, 5], np.zeros(2), np.zeros(2)])
    np.testing.assert_array_equal(nuc[:, 0], Y[:, 0])  # the mRNA is not a form
    np.testing.assert_array_equal(fold_view(Y[0], fold), all_[0])


def test_every_floating_species_needs_a_state_index():
    from phoskintime.networkmodel.sim.simulate_sbml import _check_state_map

    _check_state_map(["R_A", "P_A"], ["R_A", "P_A"])
    with pytest.raises(RuntimeError, match=r"species without a state index \['C_x'\]"):
        _check_state_map(["R_A", "P_A", "C_x"], ["R_A", "P_A"])
    with pytest.raises(RuntimeError, match="state indices without a species"):
        _check_state_map(["R_A"], ["R_A", "P_A"])


def test_the_dense_state_names_list_the_extras():
    from phoskintime.networkmodel.sim.time_resolved import state_names_of

    idx = _fake_index()
    names = state_names_of(idx)
    assert len(names) == idx.state_dim
    assert names[-2:] == ["A:state0@nuc", "K1:free"]


# ---- step 2: compartments and transport ---------------------------------------------------------------------------
EXAMPLES = M.MODELS_DIR / "examples"


def _unfitted(tmp_path, name_or_text, values=None, kin=None):
    from phoskintime.networkmodel.model import unfitted as U
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    text = (EXAMPLES / f"{name_or_text}.toml").read_text(encoding="utf-8") if "\n" not in name_or_text \
        else name_or_text
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "m.toml"
    path.write_text(text + EXPR, encoding="utf-8")
    k, tf = _example_edges()
    vals = {**VALUES, **(values or {})}
    return U.build(path, k if kin is None else kin, tf, parameters=vals, provenance={g: "estimate" for g in vals})


def _unruled(plan):
    import copy

    out = copy.copy(plan)
    out.assignments = {}
    return out


def test_the_transport_example_loads():
    mech = M.load(EXAMPLES / "nuclear_transport.toml")
    t = mech.forms.templates
    assert t.home == "cyt" and [c.id for c in t.compartments] == ["cyt", "nuc"] and t.size("nuc") == 0.25
    assert t.transport[0].to == "nuc" and t.transport[0].reactions == ("dephosphorylation",)
    assert M.unused_groups(mech) == []  # k_import and k_export are read by the transport


def test_two_compartments_equal_the_hand_written_rhs(tmp_path):
    import sympy as sp

    from phoskintime.networkmodel.model import symbolic as S

    model = _unfitted(tmp_path, "nuclear_transport", {"k_import": 0.05, "k_export": 0.1})
    idx = model.sys.idx
    assert idx.offset_c == sum(int(idx.block(i).stop - idx.block(i).start) for i in range(idx.N))
    assert len(idx.extras) == sum(int(idx.block(i).stop - idx.block(i).start) - 1 for i in range(idx.N))
    f = S.rhs(_unruled(model.plan))
    sym = sp.Symbol
    R, P, X = sym("R_B"), sym("P_B"), sym("X_B_Y_4")
    Pn, Xn = sym("P_B_in_nuc"), sym("X_B_Y_4_in_nuc")
    C, D, E, Dp, S_, ki, ke = (sym(x) for x in ("C_B", "D_B", "E_B", "Dp_B_Y_4", "S_B_Y_4", "k_import_B",
                                               "k_export_B"))
    hand = {
        P: C * R - D * P - S_ * P + E * X - ki * P + ke * Pn,
        X: S_ * P - E * X - (D + Dp) * X - ki * X + ke * Xn,
        Pn: ki * P - ke * Pn + E * Xn,
        Xn: ki * X - ke * Xn - E * Xn,
    }
    for s, rhs in hand.items():
        assert sp.expand(f[str(s)] - rhs) == 0, s
    assert model.plan.species_compartments["X_B_Y_4_in_nuc"] == "nuc"
    assert model.plan.compartments == {"cyt": 1.0, "nuc": 0.25}


def test_without_transport_the_cytoplasm_is_the_one_compartment_model(tmp_path):
    from phoskintime.networkmodel.sim.simulate_sbml import simulate

    t = np.linspace(0.0, 60.0, 13)
    two = _unfitted(tmp_path / "two", "nuclear_transport", {"k_import": 0.0, "k_export": 0.1})
    one = _unfitted(tmp_path / "one", (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8"))
    tol = dict(rtol=1e-10, atol=1e-12, max_steps=200000)
    Y2, Y1 = simulate(two.sys, t, **tol), simulate(one.sys, t, **tol)
    end = two.sys.idx.offset_c
    assert two.plan.state_map[:end] == one.plan.state_map
    np.testing.assert_allclose(Y2[:, :end], Y1, rtol=1e-7, atol=1e-10)
    assert np.all(Y2[:, end:] == 0.0)  # nothing is imported
    # the observables are the one-compartment model's
    from phoskintime.networkmodel.model.unfitted import series

    s2, s1 = series(two, t), series(one, t)  # at the run's ODE tolerances: two systems, two step sequences
    np.testing.assert_allclose(s2["fc_pred"].to_numpy(), s1["fc_pred"].to_numpy(), rtol=1e-5)


def test_the_observables_sum_both_compartments_or_one(tmp_path):
    from phoskintime.networkmodel.exchange.petab import series_formula
    from phoskintime.networkmodel.model.templates import fold_view, layer_view
    from phoskintime.networkmodel.sim.simulate_sbml import simulate

    model = _unfitted(tmp_path / "a", "nuclear_transport", {"k_import": 0.2, "k_export": 0.05})
    idx, plan = model.sys.idx, model.plan
    t = np.linspace(0.0, 30.0, 4)
    Y = simulate(model.sys, t, rtol=1e-10, atol=1e-12, max_steps=200000)
    b = idx.p2i["B"]
    off = int(idx.offset_y[b])
    cols = [plan.state_map.index(x) for x in ("P_B_in_nuc", "X_B_Y_4_in_nuc")]
    V = layer_view(Y, idx, "protein")
    np.testing.assert_allclose(V[:, off + 1] + V[:, off + 2], Y[:, off + 1:off + 3].sum(axis=1) + Y[:, cols].sum(axis=1))
    oid, formula = series_formula(plan, idx, model.sys.data_y0(), "phospho", b, 0)
    assert "X_B_Y_4_in_nuc" in formula and "X_B_Y_4 " in formula + " "
    # one compartment: the nucleus only
    nuc = fold_view(Y, idx.fold, "nuc")
    np.testing.assert_allclose(nuc[:, off + 2], Y[:, cols[1]])
    text = (EXAMPLES / "nuclear_transport.toml").read_text(encoding="utf-8") + '''
[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
compartment = "nuc"
'''
    nmodel = _unfitted(tmp_path / "b", text, {"k_import": 0.2, "k_export": 0.05})
    assert [o.compartment for o in nmodel.sys.idx.observables.entries] == ["nuc"]
    oid, formula = series_formula(nmodel.plan, nmodel.sys.idx, nmodel.sys.data_y0(), "phospho", b, 0)
    assert "X_B_Y_4_in_nuc" in formula and "X_B_Y_4 " not in formula + " "


def test_the_objective_reads_the_copies(tmp_path):
    from phoskintime.networkmodel.fit.objective_np import _rows

    model = _unfitted(tmp_path, "nuclear_transport", {"k_import": 0.2, "k_export": 0.05})
    idx = model.sys.idx
    Y = np.random.default_rng(1).uniform(0.5, 2.0, size=(3, idx.state_dim))
    b = idx.p2i["B"]
    loss = {"prot_map": np.array([[int(idx.offset_y[i]), int(idx.n_sites[i])] for i in range(idx.N)]),
            "n_sites": idx.n_sites, "forms": idx.forms, "observables": idx.observables, "fold": idx.fold,
            "p_prot": np.array([b]), "t_prot": np.array([2]), "obs_prot": np.array([1.0]), "w_prot": np.array([1.0])}
    pred, _, _ = _rows(Y, loss, "prot", "protein", "prot_base_idx", normalise=False)
    off = int(idx.offset_y[b])
    nuc = [model.plan.state_map.index(x) for x in ("P_B_in_nuc", "X_B_Y_4_in_nuc")]
    assert pred[0] == pytest.approx(Y[2, off + 1] + Y[2, off + 2] + Y[2, nuc].sum(), rel=1e-15)
    del loss["fold"]  # a model without extras: the blocks only, as before
    pred0, _, _ = _rows(Y, loss, "prot", "protein", "prot_base_idx", normalise=False)
    assert pred0[0] == Y[2, off + 1] + Y[2, off + 2]


def test_the_sbml_model_has_the_compartments(tmp_path):
    import libsbml

    model = _unfitted(tmp_path, "nuclear_transport", {"k_import": 0.05, "k_export": 0.1})
    xml = model.write(tmp_path / "out")
    doc = libsbml.readSBMLFromFile(str(xml))
    assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0
    m = doc.getModel()
    assert {(c.getId(), c.getSize()) for c in m.getListOfCompartments()} == {("cyt", 1.0), ("nuc", 0.25)}
    sp = m.getSpecies("X_B_Y_4_in_nuc")
    assert sp.getCompartment() == "nuc" and sp.getHasOnlySubstanceUnits() and "nuc" in sp.getName()
    assert m.getSpecies("X_B_Y_4").getCompartment() == "cyt"
    assert m.getReaction("rx_nuclear_import_X_B_Y_4").getSBOTermID() == "SBO:0000185"


_TRANSPORT = '''
[[compartments]]
id = "cyt"

[[compartments]]
id = "nuc"
size = 0.25

[[transport]]
id = "nuclear"
to = "nuc"
import = "{k_import} * {form}"
export = "{k_export} * {copy}"
'''


@pytest.mark.parametrize("edit, match", [
    (('to = "nuc"', 'to = "cyt"'), "to must be a declared compartment other than the home"),
    (('size = 0.25', 'size = 0'), "size must be a positive number"),
    (('export = "{k_export} * {copy}"', 'export = "{k_export} * {copy} * {R}"'), "reads the species"),
    (('export = "{k_export} * {copy}"', 'export = "{k_nope} * {copy}"'), r"unknown symbol\(s\) \['k_nope'\]"),
    (('import = "{k_import} * {form}"', 'import = "{k_import} * {form}"\nreactions = ["nope"]'),
     "are not reaction kinds of the file"),
    (('import = "{k_import} * {form}"', 'import = "{k_import} * {form}"\nforms = "some"'), "forms must be one of"),
])
def test_transport_loader_errors(tmp_path, edit, match):
    text = (EXAMPLES / "nuclear_transport.toml").read_text(encoding="utf-8")
    start = text.index("[[compartments]]")
    stop = text.index("[[reactions]]")
    text = text[:start] + _TRANSPORT.replace(*edit) + "\n" + text[stop:]
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match=match):
        M.load(path)


def test_an_observable_names_a_declared_compartment(tmp_path):
    text = (EXAMPLES / "nuclear_transport.toml").read_text(encoding="utf-8") + '''
[[observables]]
layer = "protein"
value = "sum(forms)"
compartment = "golgi"
'''
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match="compartment 'golgi' is not a"):
        M.load(path)


def test_a_transport_needs_two_compartments(tmp_path):
    text = (EXAMPLES / "nuclear_transport.toml").read_text(encoding="utf-8").replace(
        '[[compartments]]\nid = "nuc"\nsize = 0.25\ndoc = "nucleus"\n', "")
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match="needs two"):
        M.load(path)
