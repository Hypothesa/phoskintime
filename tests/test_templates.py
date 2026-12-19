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
