"""[[observables]] (KNOWN_ISSUES V51): one declaration of what each data layer measures, read by the objective.

The objective's observable (``fit.objective_np._observable``) now sums the state positions ``model.observables``
gives; ``_v071_observable`` below is v0.7.1's position arithmetic, kept here only to show the two are bit-identical
on random states for every form set (the golden record checks the same on the synthetic network).
"""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.forms import Forms
from phoskintime.networkmodel.model.observables import DEFAULT, Observables, ObservablesError, parse_observables


def _fold(v, b):
    from phoskintime.networkmodel.data.baselines import model_fold_change

    return model_fold_change(v, b)


def _v071_observable(Y, off, count, n_sites_p, t, b, *, layer, site, layout):
    """v0.7.1's fit.objective_np._observable (normalise=True), verbatim."""
    fold = _fold
    if layer == "mrna":
        return fold(Y[t, off], Y[b, off])
    if layout == "combinatorial":
        states = np.arange(count)
        pos = off + 1 + states
        if layer == "protein":
            return fold(Y[t, pos].sum(), Y[b, pos].sum())
        if site >= n_sites_p:
            return 0.0
        mask = ((states >> site) & 1).astype(float)
        return fold((Y[t, pos] * mask).sum(), (Y[b, pos] * mask).sum())
    if layer == "protein":
        pos = off + 1 + np.arange(count + 1)
        return fold(Y[t, pos].sum(), Y[b, pos].sum())
    if layout == "sequential":
        pos = off + 2 + np.arange(site, count)
        return fold(Y[t, pos].sum(), Y[b, pos].sum())
    return fold(Y[t, off + 2 + site], Y[b, off + 2 + site])


@pytest.mark.parametrize("sets", ["singletons", "prefixes", "subsets"])
@pytest.mark.parametrize("n_sites", [0, 1, 3, 5])
def test_the_declared_observables_are_v071_bit_for_bit(sets, n_sites):
    from phoskintime.networkmodel.fit.objective_np import _observable

    forms = Forms.of(sets)
    rng = np.random.default_rng(n_sites + 7 * len(sets))
    off = 3
    Y = rng.lognormal(size=(4, off + forms.block_size(n_sites) + 2))
    count = forms.n_forms(n_sites) if forms.by_mask else n_sites  # data.cache prot_map
    rows = [("mrna", 0), ("protein", 0)] + [("phospho", s) for s in range(n_sites)]
    for layer, site in rows:
        for t in range(4):
            new = _observable(Y, off, count, n_sites, t, 0, layer=layer, site=site, layout=forms.layout,
                              normalise=True, forms=forms, observables=Observables.default())
            old = _v071_observable(Y, off, count, n_sites, t, 0, layer=layer, site=site, layout=forms.layout)
            assert float(new) == float(old), (sets, layer, site, t)


def test_the_shipped_files_declare_the_defaults():
    for fam in ("distributive", "sequential", "combinatorial", "saturation"):
        assert M.load(M.MODELS_DIR / f"{fam}.toml").observables == DEFAULT
    assert Observables.of(object()) == Observables.default()


def test_a_file_without_observables_gets_the_defaults():
    assert parse_observables([], "x") == DEFAULT


def test_a_layer_without_an_entry_is_not_observed():
    """No-hardcoding phase 2: each layer is optional (it used to be an error to leave one out)."""
    obs = Observables(parse_observables([{"layer": "phospho", "value": "sum(forms_with_site)"},
                                         {"layer": "protein", "value": "sum(forms)"}], "x"))
    assert [o.layer for o in obs.entries] == ["protein", "phospho"]  # LAYERS order
    assert not obs.observed("mrna") and obs.observed("protein")
    assert all(Observables.default().observed(m) for m in ("mrna", "protein", "phospho"))


@pytest.mark.parametrize("entries, message", [
    ([{"layer": "lipid", "value": "R"}], "layer must be one of"),
    ([{"layer": "mrna", "value": "sum(forms)"}], r"value must be one of \['R'\]"),
    ([{"layer": "mrna", "value": "R", "normalise": "log"}], "normalise must be one of"),
    ([{"layer": "mrna", "value": "R", "colour": "red"}], "unknown key"),
    ([{"layer": "phospho", "per": "protein", "value": "sum(forms_with_site)"}], "per must be 'site'"),
    ([{"layer": "mrna", "value": "R"}, {"layer": "mrna", "value": "R"}], "declared twice"),
])
def test_bad_observables_are_refused(entries, message):
    with pytest.raises(ObservablesError, match=message):
        parse_observables(entries, "x")


def test_the_loader_refuses_bad_observables(tmp_path):
    f = tmp_path / "m.toml"
    f.write_text((M.MODELS_DIR / "distributive.toml").read_text().replace('value = "sum(forms)"', 'value = "R"'))
    with pytest.raises(M.MechanismError, match="value must be one of"):
        M.load(f)


def test_form_positions_follow_the_forms():
    obs = Observables.default()
    assert obs.form_positions("protein", Forms.of("subsets"), 2) == [0, 1, 2, 3]
    assert obs.form_positions("phospho", Forms.of("subsets"), 2, 1) == [2, 3]
    assert obs.form_positions("phospho", Forms.of("prefixes"), 3, 1) == [2, 3]
    assert obs.form_positions("phospho", Forms.of("singletons"), 3, 1) == [2]
    assert obs.form_positions("phospho", Forms.of("singletons"), 3, 5) == []
    assert obs.form_positions("mrna", Forms.of("singletons"), 3) == []
