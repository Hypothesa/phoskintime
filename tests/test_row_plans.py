"""KNOWN_ISSUES V60: the structure of the objective's data rows (``fit.objective_np.RowPlan``) is computed once per
objective and reused, and computed again when the loss data's structure changes.

The values are ``_observable``'s, row by row and bit for bit (here on small loss data of every form set, with State
rows and ``[[observables.states]]``; ``tests/test_objective_rows_bit_identical.py`` pins whole objectives at 22 θ).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
from phoskintime.networkmodel.fit import objective_np as onp
from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.network import Index
from phoskintime.networkmodel.model.observables import Observables, parse_observables

GRID = np.array([0.0, 5.0, 10.0, 30.0])
MODE = SimpleNamespace(fit_phospho=True, fit_protein=True, fit_mrna=True)
LAYERS = [(m, k, layer, b) for m, k, layer, b in onp._LAYERS]


def _frames(proteins, sites):
    prot = pd.DataFrame([(p, t, 1.0 + t / 40) for p in proteins for t in GRID], columns=["protein", "time", "fc"])
    rna = pd.DataFrame([(p, t, 1.0 + t / 50) for p in proteins for t in GRID[1:]], columns=["protein", "time", "fc"])
    pho = pd.DataFrame([(p, s, t, 1.0 + t / 30, st) for p, s, st in sites for t in GRID],
                       columns=["protein", "psite", "time", "fc", "state"])
    return prot, rna, pho


def _loss(mech, sites, kin_sites, *, observables=None):
    kin = pd.DataFrame({"protein": [p for p, _ in kin_sites], "psite": [s for _, s in kin_sites],
                        "kinase": ["K"] * len(kin_sites)})
    idx = Index(kin, forms=mech.forms)
    idx.observables = observables or Observables.of(mech)
    prot, rna, pho = _frames(sorted({p for p, _ in kin_sites}), sites)
    ld = prepare_fast_loss_data(idx, prot, rna, pho, GRID)
    ld.update(prot_base_idx=0, rna_base_idx=1, pho_base_idx=0)
    return idx, ld


def _by_row(Y, ld, key, layer, base_key):
    """``_observable`` row by row (the code before V60)."""
    pm = np.asarray(ld["prot_map"], dtype=np.int64).reshape(-1, 2)
    p, t = np.asarray(ld[f"p_{key}"]), np.asarray(ld[f"t_{key}"])
    s = np.asarray(ld["s_pho"]) if layer == "phospho" else np.zeros_like(p)
    observables = onp._observables_of(ld)
    kinds = ld.get("pattern_pho") if layer == "phospho" else None
    kinds = np.full(p.size, -1) if kinds is None else np.asarray(kinds)
    own = onp._row_observables(ld, layer, observables, p.size)
    tables = ld.get("form_tables")
    return np.array([onp._observable(Y, int(pm[pi, 0]), int(pm[pi, 1]), int(ld["n_sites"][pi]), int(ti),
                                     int(ld.get(base_key, 0)), layer=layer, site=int(si), layout=ld["state_layout"],
                                     normalise=True, forms=onp._forms_of(ld), observables=observables,
                                     floor=onp._floor_of(ld), table=None if tables is None else tables[pi],
                                     pattern=ld["pho_patterns"][ki] if ki >= 0 else None, observable=oi)
                     for pi, ti, si, ki, oi in zip(p, t, s, kinds, own)], dtype=float)


def _cases():
    two = [("A", "S_1"), ("A", "T_5"), ("B", "Y_2")]
    out = {fam: (M.builtin(code), [(p, s, "") for p, s in two] + [("B", "S_9", "")], two)
           for fam, code in (("distributive", 0), ("sequential", 1), ("combinatorial", 2), ("saturation", 4))}
    out["combinatorial_states"] = (M.builtin(2), [(p, s, "") for p, s in two] +
                                   [("A", "T_5", "S_1:unmodified+T_5:modified")], two)
    methyl = M.load(M.MODELS_DIR / "examples" / "methylation_chain.toml")
    h3 = [("H3", "K_4"), ("H3", "K_9")]
    out["methylation_states"] = (methyl, [("H3", "K_4", ""), ("H3", "K_4", "me2"), ("H3", "K_9", "K_9:me3"),
                                          ("H3", "K_4", "K_4:me1+K_9:modified")], h3)
    return out


CASES = _cases()


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_plan_is_the_row_by_row_observable_bit_for_bit(case):
    mech, sites, kin_sites = CASES[case]
    idx, ld = _loss(mech, sites, kin_sites)
    plans = onp.RowPlans()
    for seed in range(5):
        Y = np.random.default_rng(seed).lognormal(0.0, 2.0, size=(GRID.size, idx.state_dim))
        Y[:, ::7] = 0.0  # states at the floor
        with_plans = onp.predict_observables(Y, ld, MODE, plans=plans)
        without = onp.predict_observables(Y, ld, MODE)
        for m, key, layer, base_key in LAYERS:
            ref = _by_row(Y, ld, key, layer, base_key)
            assert with_plans[m][0].tobytes() == ref.tobytes() == without[m][0].tobytes(), (case, m, seed)


def test_state_entries_relative_and_absolute_are_the_row_by_row_observable():
    methyl = M.load(M.MODELS_DIR / "examples" / "methylation_chain.toml")
    entries = [{"layer": "mrna", "value": "R"}, {"layer": "protein", "value": "sum(forms)", "normalise": "absolute"},
               {"layer": "phospho", "value": "sum(forms_with_site)",
                "states": [{"state": "me2", "normalise": "relative", "reference": "sum(forms)"},
                           {"state": "K_9:me3", "normalise": "relative", "reference": "R"},
                           {"state": "me1", "normalise": "none"}]}]
    obs = Observables(parse_observables(entries, "test"))
    sites = [("H3", "K_4", ""), ("H3", "K_4", "me2"), ("H3", "K_9", "K_9:me3"), ("H3", "K_9", "me1")]
    idx, ld = _loss(methyl, sites, [("H3", "K_4"), ("H3", "K_9")], observables=obs)
    assert ld.get("state_ref_pho") is not None
    Y = np.random.default_rng(9).lognormal(0.0, 1.0, size=(GRID.size, idx.state_dim))
    pred = onp.predict_observables(Y, ld, MODE, plans=onp.RowPlans())
    for m, key, layer, base_key in LAYERS:
        assert pred[m][0].tobytes() == _by_row(Y, ld, key, layer, base_key).tobytes(), m


def test_the_plan_is_computed_once_and_again_when_the_structure_changes():
    mech, sites, kin_sites = CASES["distributive"]
    idx, ld = _loss(mech, sites, kin_sites)
    plans = onp.RowPlans()
    first = plans.get(ld, "pho", "phospho", normalise=True)
    assert plans.get(ld, "pho", "phospho", normalise=True) is first  # reused
    assert plans.get(dict(ld), "pho", "phospho", normalise=True) is first  # another dict with the same entries
    # an entry replaced
    ld["t_pho"] = np.array(ld["t_pho"], copy=True)
    second = plans.get(ld, "pho", "phospho", normalise=True)
    assert second is not first and plans.get(ld, "pho", "phospho", normalise=True) is second
    # an index array changed in place
    ld["t_pho"][0] = 3
    third = plans.get(ld, "pho", "phospho", normalise=True)
    assert third is not second and int(third.t[0]) == 3
    # the observables replaced (another normalisation of the layer)
    ld["observables"] = Observables(parse_observables(
        [{"layer": "mrna", "value": "R"}, {"layer": "protein", "value": "sum(forms)"},
         {"layer": "phospho", "value": "sum(forms_with_site)", "normalise": "absolute"}], "test"))
    fourth = plans.get(ld, "pho", "phospho", normalise=True)
    assert fourth is not third and fourth.value_rows.size == fourth.n
    # and the values follow the change
    Y = np.random.default_rng(1).uniform(0.1, 1.0, size=(GRID.size, idx.state_dim))
    assert onp._rows(Y, ld, "pho", "phospho", "pho_base_idx", normalise=True, plans=plans)[0].tobytes() == \
        _by_row(Y, ld, "pho", "phospho", "pho_base_idx").tobytes()
    plans.clear()
    assert plans.get(ld, "pho", "phospho", normalise=True) is not fourth


def test_a_list_changed_in_place_is_seen():
    mech, sites, kin_sites = CASES["methylation_states"]
    idx, ld = _loss(mech, sites, kin_sites)
    plans = onp.RowPlans()
    first = plans.get(ld, "pho", "phospho", normalise=True)
    ld["pho_patterns"][0] = tuple(list(ld["pho_patterns"][0]))  # an equal pattern, another object
    assert plans.get(ld, "pho", "phospho", normalise=True) is not first


def test_an_objective_holds_its_plans_and_reuses_them(monkeypatch):
    """The objective computes the plans at its first evaluation only (and a MultiConditionObjective's conditions
    each hold their own: ``Objective.row_plans``, one Objective per condition)."""
    mech, sites, kin_sites = CASES["distributive"]
    idx, ld = _loss(mech, sites, kin_sites)
    built = []
    real = onp.RowPlan.__init__

    def counting(self, *a, **k):
        built.append(a[1:3])
        real(self, *a, **k)

    monkeypatch.setattr(onp.RowPlan, "__init__", counting)
    plans = onp.RowPlans()
    Y = np.random.default_rng(2).uniform(0.1, 1.0, size=(GRID.size, idx.state_dim))
    for _ in range(4):
        onp.predict_observables(Y, ld, MODE, plans=plans)
    assert sorted(built) == [("pho", "phospho"), ("prot", "protein"), ("rna", "mrna")]
