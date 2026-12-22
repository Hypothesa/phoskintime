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

[protein_total]
compartment = "cyt"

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


# ---- [protein_total]: which compartments a protein's total reads (owner decision: no default) ----------------------
_TOTAL = '[protein_total]\ncompartment = "cyt"\n'


def _rules(xml):
    import libsbml

    doc = libsbml.readSBMLFromFile(str(xml))
    assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0
    m = doc.getModel()
    return {r.getVariable(): libsbml.formulaToL3String(r.getMath()) for r in m.getListOfRules()}, m


def test_a_file_with_compartments_must_state_the_protein_total(tmp_path):
    text = (EXAMPLES / "nuclear_transport.toml").read_text(encoding="utf-8")
    edited = text.replace(_TOTAL, "")
    assert edited != text
    path = tmp_path / "m.toml"
    path.write_text(edited, encoding="utf-8")
    with pytest.raises(M.MechanismError) as err:
        M.load(path)
    line = edited.splitlines().index("[[compartments]]") + 1
    assert str(err.value) == (
        f"{path}:{line}: [[compartments]] #1 (cyt): a file with compartments must state which of them a protein's "
        "total reads (Ptotal, every sum(forms, ...) of an assignment, and so the TF activity of a TF): add\n"
        "    [protein_total]\n"
        '    compartment = "cyt"   # the home compartment\'s forms only (the model before this key)\n'
        '    # compartment = "all"  # each form summed over every compartment (its copies too)\n'
        "(allowed values of compartment: ['all', 'cyt', 'nuc'])")


@pytest.mark.parametrize("edit, match", [
    ('compartment = "golgi"', r"compartment must be one of \['all', 'cyt', 'nuc'\], got 'golgi'"),
    ('compartment = "cyt"\nsize = 2', r"unknown key\(s\) \['size'\]"),
])
def test_bad_protein_totals_are_refused(tmp_path, edit, match):
    text = (EXAMPLES / "nuclear_transport.toml").read_text(encoding="utf-8").replace('compartment = "cyt"', edit, 1)
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match=match):
        M.load(path)


def test_a_protein_total_without_compartments_is_refused(tmp_path):
    path = tmp_path / "d.toml"
    path.write_text((M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8") + "\n" + _TOTAL, encoding="utf-8")
    with pytest.raises(M.MechanismError, match="declares none"):
        M.load(path)


def test_the_home_total_reads_the_home_forms_and_all_reads_the_copies(tmp_path):
    """``cyt``: Ptotal is the sum of the protein's own forms, as before the key (the SBML of the example is the one before
    the key but for the commit line, checked when the key was added); ``all``: the copies too, and a TF's activity
    (here A, a TF of B) reads them."""
    home = _unfitted(tmp_path / "home", "nuclear_transport", {"k_import": 0.05, "k_export": 0.1})
    text = (EXAMPLES / "nuclear_transport.toml").read_text(encoding="utf-8").replace(
        'compartment = "cyt"', 'compartment = "all"', 1)
    both = _unfitted(tmp_path / "all", text, {"k_import": 0.05, "k_export": 0.1})
    assert both.mechanism.forms.templates.total_compartments() == ("cyt", "nuc")
    r_home, _ = _rules(home.write(tmp_path / "home" / "out"))
    r_all, m = _rules(both.write(tmp_path / "all" / "out"))
    assert r_home["Ptotal_A"] == "P_A + X_A_S_1 + X_A_S_2"
    assert r_all["Ptotal_A"] == "P_A + X_A_S_1 + X_A_S_2 + P_A_in_nuc + X_A_S_1_in_nuc + X_A_S_2_in_nuc"
    assert "Ptotal_A" in r_all["TFinput_B"] and "Ptotal_A" in r_home["TFinput_B"]  # A's TF activity is its total
    mods = {x.getSpecies() for x in m.getReaction("rx_transcription_B").getListOfModifiers()}
    assert {"P_A_in_nuc", "X_A_S_1_in_nuc"} <= mods
    nuc = _unfitted(tmp_path / "nuc", text.replace('compartment = "all"', 'compartment = "nuc"', 1),
                    {"k_import": 0.05, "k_export": 0.1})
    r_nuc, _ = _rules(nuc.write(tmp_path / "nuc" / "out"))
    assert r_nuc["Ptotal_A"] == "P_A_in_nuc + X_A_S_1_in_nuc + X_A_S_2_in_nuc"


# ---- step 3: kinase–substrate complexes -----------------------------------------------------------------------------
CPLX = {"kon": 2.0, "koff": 0.5, "kcat": 1.5}


def test_the_complex_example_loads_and_replaces_the_modification(tmp_path):
    mech = M.load(EXAMPLES / "kinase_complex.toml")
    c = mech.forms.templates.complexes[0]
    assert (c.id, c.edges, c.enzyme_initial) == ("ks", "site_kinases", 1.0)
    assert M.unused_groups(mech) == []  # kon, koff, kcat are read by the complexes
    model = _unfitted(tmp_path, "kinase_complex", CPLX)
    ids = [r.id for r in model.plan.reactions]
    assert not any(r.startswith("rx_phosphorylation_") for r in ids)
    assert {"rx_ks_bind_K1_B_Y_4", "rx_ks_unbind_K2_B_Y_4", "rx_ks_catalysis_K1_A_S_1"} <= set(ids)
    idx = model.sys.idx
    kinds = [e.kind for e in idx.extras]
    assert kinds[:2] == ["enzyme", "enzyme"] and set(kinds[2:]) == {"complex"}
    np.testing.assert_array_equal(model.sys.data_y0()[idx.offset_c:idx.offset_c + 2], [1.0, 1.0])
    assert model.plan.species_names["Kfree_K1"] == "free kinase K1"


def test_complexes_equal_the_hand_written_rhs(tmp_path):
    import sympy as sp

    from phoskintime.networkmodel.model import symbolic as S

    model = _unfitted(tmp_path, "kinase_complex", CPLX)
    f = S.rhs(_unruled(model.plan))
    sym = sp.Symbol
    R, P, X = sym("R_B"), sym("P_B"), sym("X_B_Y_4")
    C, D, E, Dp = (sym(x) for x in ("C_B", "D_B", "E_B", "Dp_B_Y_4"))
    idx = model.sys.idx
    row = int(idx.offset_s[idx.p2i["B"]])
    W = model.sys.W_global.tocsr().getrow(row)
    w = {idx.kinases[int(c)]: sp.Float(float(v)) for c, v in zip(W.indices, W.data)}
    kon, koff, kcat, Kf = ({k: sym(f"{n}_{k}") for k in ("K1", "K2")} for n in ("kon", "koff", "kcat", "Kfree"))
    Cx = {k: sym(f"Cx_{k}_P_B_Y_4") for k in ("K1", "K2")}
    hand = {
        P: C * R - D * P + E * X + sum(-kon[k] * w[k] * Kf[k] * P + koff[k] * Cx[k] for k in Cx),
        X: sum(kcat[k] * Cx[k] for k in Cx) - E * X - (D + Dp) * X,
        **{Cx[k]: kon[k] * w[k] * Kf[k] * P - koff[k] * Cx[k] - kcat[k] * Cx[k] for k in Cx},
    }
    for s, rhs in hand.items():
        assert sp.expand(f[str(s)] - rhs) == 0, s
    # a free kinase: every complex it is in
    k1 = [x for x in model.plan.species if x.startswith("Cx_K1_")]
    assert len(k1) == 3
    subs = {x: sym(model.plan.extras[x]["form"]) for x in k1}
    wk = {}
    for x in k1:
        e = model.plan.extras[x]
        r = int(idx.offset_s[idx.p2i[e["protein"]]]) + list(idx.sites[idx.p2i[e["protein"]]]).index(e["site"])
        W = model.sys.W_global.tocsr().getrow(r)
        wk[x] = sp.Float(float(dict(zip(W.indices, W.data))[idx.kinases.index("K1")]))
    hand_k = sum(-kon["K1"] * wk[x] * Kf["K1"] * subs[x] + (koff["K1"] + kcat["K1"]) * sym(x) for x in k1)
    assert sp.expand(f["Kfree_K1"] - hand_k) == 0


_CLOSED = ('[skeleton]\npreset = "mrna_protein"\nwithout = ["transcription", "mrna_decay", "translation", '
           '"protein_decay"]')


def _closed_text():
    """The complex example without synthesis and decay: binding, catalysis and dephosphorylation only."""
    text = (EXAMPLES / "kinase_complex.toml").read_text(encoding="utf-8")
    text = text.replace('skeleton = "mrna_protein"', "").replace('format = "phoskintime-mechanism/2"',
                                                                  'format = "phoskintime-mechanism/2"\n'
                                                                  + _CLOSED)
    start = text.index('[[reactions]]\nkind = "phospho_decay"')
    stop = text.index("[[parameters]]", start)
    return text[:start] + text[stop:]


def test_complexes_conserve_kinase_and_substrate(tmp_path):
    import sympy as sp

    from phoskintime.networkmodel.sim.simulate_sbml import simulate

    model = _unfitted(tmp_path, _closed_text(), CPLX)
    plan, idx = model.plan, model.sys.idx
    laws = plan.conservation_laws
    species = [s for s in plan.species if s in plan.state_map]
    L = sp.Matrix([[law.get(s, 0) for s in species] for law in laws])
    expected = []
    for k in ("K1", "K2"):  # total kinase: free + bound
        expected.append({s: 1 for s in species if s == f"Kfree_{k}" or s.startswith(f"Cx_{k}_")})
    for i, gene in enumerate(idx.proteins):  # total substrate: its forms and the complexes that hold them
        forms = plan.state_map[int(idx.offset_y[i]) + 1: int(idx.block(i).stop)]
        expected.append({s: 1 for s in species if s in forms or plan.extras.get(s, {}).get("protein") == gene})
    for law in expected:
        v = sp.Matrix([[law.get(s, 0) for s in species]])
        assert L.col_join(v).rank() == L.rank(), law  # in the span of the laws found
    t = np.linspace(0.0, 50.0, 6)
    Y = simulate(model.sys, t, rtol=1e-10, atol=1e-12, max_steps=200000)
    for law in expected:
        cols = [plan.state_map.index(s) for s in law]
        tot = Y[:, cols].sum(axis=1)
        np.testing.assert_allclose(tot, tot[0], rtol=1e-8)


def test_little_kinase_approaches_michaelis_menten(tmp_path):
    """Quasi-steady state: with total kinase E_T small against Km + P, the phosphorylation of a site is
    kcat·E_T·P/(Km + P), Km = (koff + kcat)/(kon·w). Tolerance: 1 % of the modified form over the run."""
    from scipy.integrate import solve_ivp

    from phoskintime.networkmodel.sim.simulate_sbml import simulate

    E_T, kon, koff, kcat, E = 1e-3, 50.0, 1.0, 10.0, 0.01
    text = _closed_text().replace("enzyme_initial = 1.0", f"enzyme_initial = {E_T}")
    kin = pd.DataFrame({"protein": ["A"], "psite": ["S_1"], "kinase": ["K1"], "alpha": [1.0]})
    model = _unfitted(tmp_path, text, {"kon": kon, "koff": koff, "kcat": kcat, "E_i": E}, kin=kin)
    plan, idx = model.plan, model.sys.idx
    w = float(model.sys.W_global.toarray()[0, 0])
    Km = (koff + kcat) / (kon * w)
    y0 = model.sys.data_y0()
    P0, X0 = y0[plan.state_map.index("P_A")], y0[plan.state_map.index("X_A_S_1")]
    assert E_T < 0.05 * (Km + P0)

    def mm(_t, y):
        v = kcat * E_T * y[0] / (Km + y[0])
        return [-v + E * y[1], v - E * y[1]]

    t = np.linspace(0.0, 600.0, 61)
    ref = solve_ivp(mm, (t[0], t[-1]), [P0, X0], t_eval=t, rtol=1e-11, atol=1e-13).y
    Y = simulate(model.sys, t, rtol=1e-10, atol=1e-13, max_steps=500000)
    X = Y[:, plan.state_map.index("X_A_S_1")]
    assert X[-1] > 2 * X0  # the site is phosphorylated
    np.testing.assert_allclose(X, ref[1], rtol=1e-2)
    # the complex is at its quasi-steady state E_T·P/(Km + P) (after the first minutes)
    P = Y[:, plan.state_map.index("P_A")]
    Cx = Y[:, plan.state_map.index("Cx_K1_P_A_S_1")]
    late = t >= 30.0
    np.testing.assert_allclose(Cx[late], E_T * P[late] / (Km + P[late]), rtol=1e-2)


def test_complexes_on_a_files_own_edge_set(tmp_path):
    text = (EXAMPLES / "kinase_complex.toml").read_text(encoding="utf-8").replace(
        'edges = "site_kinases"', 'edges = "mine"') + '''
[[edges]]
id = "mine"
source = "kinase"
target = "site"
edges = [ { source = "K2", protein = "A", site = "S_1", weight = 0.25 } ]
'''
    model = _unfitted(tmp_path, text, CPLX)
    cx = [s for s in model.plan.species if s.startswith("Cx_")]
    assert cx == ["Cx_K2_P_A_S_1"]
    bind = next(r for r in model.plan.reactions if r.id == "rx_ks_bind_K2_A_S_1")
    assert "0.25" in bind.formula
    # the sites without an edge of the set keep their kinase-driven phosphorylation
    assert any(r.id == "rx_phosphorylation_A_S_2" for r in model.plan.reactions)
    assert not any(r.id == "rx_phosphorylation_A_S_1" for r in model.plan.reactions)


@pytest.mark.parametrize("edit, match", [
    (("enzyme_initial = 1.0", "enzyme_initial = 0"), "enzyme_initial must be a positive number"),
    (('unbind = "{koff} * {complex}"', 'unbind = "{koff} * {complex} * {enzyme}"'), "reads the species"),
    (('bind = "{kon} * {w} * {enzyme} * {from}"', 'bind = "{kon} * {w} * {enzyme}"\nedges = "nope"'),
     "edges must be 'site_kinases' or a file's own"),
    (('catalysis = "{kcat} * {complex}"', 'catalysis = "{kcat2} * {complex}"'), r"unknown symbol\(s\) \['kcat2'\]"),
    (("enzyme_initial = 1.0", "enzyme_initial = 1.0\nkon = 3"), r"unknown key\(s\) \['kon'\]"),
])
def test_complex_loader_errors(tmp_path, edit, match):
    text = (EXAMPLES / "kinase_complex.toml").read_text(encoding="utf-8")
    if edit[1].count("edges =") and 'edges = "site_kinases"' in text:
        text = text.replace('edges = "site_kinases"\n', "")
    path = tmp_path / "m.toml"
    path.write_text(text.replace(*edit), encoding="utf-8")
    with pytest.raises(M.MechanismError, match=match):
        M.load(path)


def test_complexes_refuse_other_kinase_driven_reactions(tmp_path):
    text = (EXAMPLES / "kinase_complex.toml").read_text(encoding="utf-8") + '''
[[reactions]]
kind = "other"
per = "site"
reactants = ["X"]
modifiers = "site_kinases"
rate = "{S} * {X}"
'''
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match=r"other reactions with modifiers 'site_kinases' \(\['other'\]\)"):
        M.load(path)


# ---- step 4: the exports of a model with templates ------------------------------------------------------------------
TEMPLATE_EXAMPLES = [("nuclear_transport", {"k_import": 0.05, "k_export": 0.02}), ("kinase_complex", CPLX)]


@pytest.mark.parametrize("name, values", TEMPLATE_EXAMPLES)
def test_the_sbml_of_a_template_model_is_valid(tmp_path, name, values):
    import libsbml

    from phoskintime.networkmodel.exchange import sbml_model as sm

    model = _unfitted(tmp_path, name, values)
    check = sm.write_sbml(model.plan, model.sys, tmp_path / "model.xml")
    assert check["errors"] == 0, check["messages"]
    doc = libsbml.readSBMLFromFile(str(tmp_path / "model.xml"))
    assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0
    m = doc.getModel()
    for key, e in model.plan.extras.items():  # every template state is a species, with its compartment
        assert m.getSpecies(key).getCompartment() == e["compartment"]


@pytest.mark.parametrize("name", ["nuclear_transport", "kinase_complex"])
def test_the_petab_export_of_a_template_model_passes_its_self_check(tmp_path, name):
    """The example project with the file: the PEtab observables read the copies or complexes, and the export's
    self-checks (written SBML against the System's RHS, observable formulas against PhosKinTime) pass."""
    from phoskintime.networkmodel.exchange import petab
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(EXAMPLES / f"{name}.toml")], work_dir=tmp_path / "work")
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))
    ref = petab.export_problem(prob, prob.theta_start, tmp_path / "petab", eff=prob.settings)
    assert ref["observable_self_check_max_rel"] <= 1e-10
    obs = (tmp_path / "petab" / "observables.tsv").read_text(encoding="utf-8")
    assert ("_in_nuc" in obs) if name == "nuclear_transport" else ("Cx_K1_P_A_S_1" in obs)


@pytest.mark.parametrize("name, values", TEMPLATE_EXAMPLES)
def test_the_sbgn_maps_of_a_template_model_are_valid(tmp_path, name, values):
    import libsbgnpy as L

    from phoskintime.networkmodel.exchange import sbgn

    model = _unfitted(tmp_path, name, values)
    out = sbgn.write_sbgn(model.plan, tmp_path / "sbgn")
    assert out["errors"] == []
    pd_map = sbgn.pd_map(model.plan)
    classes = {g.class_value for g in pd_map.glyph}
    if name == "nuclear_transport":
        comps = [g for g in pd_map.glyph if g.class_value == L.GlyphClass.COMPARTMENT]
        assert [g.label.text for g in comps] == ["cyt", "nuc"]
        assert all(g.compartment_ref for g in pd_map.glyph if g.class_value != L.GlyphClass.COMPARTMENT)
    else:
        assert L.GlyphClass.COMPLEX in classes and L.GlyphClass.COMPARTMENT not in classes


@pytest.mark.parametrize("name, values", TEMPLATE_EXAMPLES)
def test_the_explorer_labels_and_sites_of_a_template_model(tmp_path, name, values):
    from phoskintime.networkmodel.app import explorer as X
    from phoskintime.networkmodel.exchange import sbml_model as sm

    model = _unfitted(tmp_path, name, values)
    sm.write_sbml(model.plan, model.sys, tmp_path / "model.xml")
    text = (tmp_path / "model.xml").read_text(encoding="utf-8")
    names = X.template_names(text)
    assert set(names) == set(model.plan.extras)
    carriers = X.site_carriers(text)
    if name == "nuclear_transport":  # a site's occupancy sums its form over both compartments, as the fit does
        assert names["X_A_S_1_in_nuc"] == "A pS1 in nuc"
        assert carriers[("A", "S_1")] == ["X_A_S_1", "X_A_S_1_in_nuc"] and not X.site_is_its_own_state(carriers)
    else:
        assert names["Kfree_K1"] == "K1 free kinase" and names["Cx_K1_P_A_S_1"] == "K1:P_A complex at S_1"
        assert X.GROUPS["Kfree"] == "free_kinase" and X.GROUPS["Cx"] == "complex"


@pytest.mark.parametrize("name, values", TEMPLATE_EXAMPLES)
def test_a_bundle_with_a_template_model_is_contract_1_3(tmp_path, name, values):
    """The bundle carries the model's observables (trajectories, state_index: the series, copies and complexes
    folded into their forms), and model.xml as a file: contract 1.3, as before (no generated forms)."""
    pytest.importorskip("pyarrow")
    import json

    from phoskintime.common.bundle import check_bundle, make_bundle
    from phoskintime.common.bundle.synthetic import write_synthetic_run
    from phoskintime.networkmodel.exchange import sbml_model as sm

    run = write_synthetic_run(tmp_path / "run", git_commit="a" * 40)
    (run / "model").mkdir(exist_ok=True)
    model = _unfitted(tmp_path / "m", name, values)
    sm.write_sbml(model.plan, model.sys, run / "model" / "model.xml")
    out = make_bundle(run, out=tmp_path / "b.pkt")
    assert json.loads((out / "manifest.json").read_text())["bundle_schema"] == "1.3" and check_bundle(out).ok
