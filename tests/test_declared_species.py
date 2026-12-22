"""KNOWN_ISSUES V51: a mechanism file declares species of its own (``[[species]]``) and reactions on them.

A declared species is one state per model in the extra block (``model.templates``, kind ``species``); reactions of
every scope list it among their reactants, products and modifiers, reactions of the ``global`` scope run once per
model, and rates and assignments read it as ``{<id>}`` (a rate that reads it without listing it gets it as a
modifier). ``models/examples/drug_inhibitor.toml``: a kinase inhibitor I cleared at k_clear, read by every kinase's
activity and by a drug-induced decay of the unmodified form.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import mechanism as M
from tests.test_unfitted import EXPR, VALUES, _example_edges

EXAMPLE = M.MODELS_DIR / "examples" / "drug_inhibitor.toml"
DRUG = {"k_clear": 0.02, "K_I": 0.5, "k_tox": 0.001}


def _file(tmp_path, text=None, name="drug.toml"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / name
    path.write_text((text if text is not None else EXAMPLE.read_text(encoding="utf-8")) + EXPR, encoding="utf-8")
    return path


def _model(tmp_path, text=None, values=DRUG):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    vals = {**VALUES, **values}
    return U.build(_file(tmp_path, text), kin, tf, parameters=vals, provenance={g: "estimate" for g in vals})


def _trajectories(model, out, times=(0, 10, 30, 60)):
    from phoskintime.networkmodel import sim

    fm = sim.load(model.write(out))
    return sim.simulate(fm, sim.preset("timecourse", fm, times=times)).trajectories


def test_the_example_declares_a_species_and_a_global_reaction():
    mech = M.load(EXAMPLE)
    (sp,) = mech.forms.templates.species
    assert (sp.id, sp.initial, sp.name, sp.sbo) == ("I", 1.0, "kinase inhibitor", "SBO:0000020")
    assert [r.kind for r in mech.scope("global")] == ["drug_clearance"]
    assert mech.scope("global")[0].reactants == ("I",)


def test_the_species_is_a_state_with_its_reactions_in_the_sbml(tmp_path):
    model = _model(tmp_path)
    idx = model.sys.idx
    assert idx.extras[-1].kind == "species" and idx.extras[-1].species == "I"
    assert idx.state_dim == int(idx.offset_c) + len(idx.extras)
    plan = model.plan
    assert plan.species["sp_I"] == 1.0 and plan.species_names["sp_I"] == "kinase inhibitor"
    assert plan.extras["sp_I"]["kind"] == "species"
    clear = next(r for r in plan.reactions if r.id == "rx_drug_clearance_model")
    assert clear.reactants == ("sp_I",) and clear.products == () and clear.formula == "k_clear * sp_I"
    decay = [r for r in plan.reactions if r.id.startswith("rx_drug_induced_decay_")]
    assert len(decay) == len(idx.proteins)
    assert all(r.modifiers == ("sp_I",) for r in decay)  # read by the rate, not listed: a modifier
    assert all(plan.assignments[f"K_{k}"].endswith("/ (1 + sp_I / K_I)") for k in idx.kinases)
    xml = model.write(tmp_path / "out").read_text(encoding="utf-8")
    import libsbml

    doc = libsbml.readSBMLFromString(xml)
    assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0
    s = doc.getModel().getSpecies("sp_I")
    assert s.getName() == "kinase inhibitor" and s.getSBOTermID() == "SBO:0000020"


def test_the_inhibitor_is_cleared_exponentially(tmp_path):
    tr = _trajectories(_model(tmp_path), tmp_path / "out")
    i = tr[tr.variable == "sp_I"].sort_values("time")
    expected = np.exp(-DRUG["k_clear"] * i["time"].to_numpy())
    assert np.allclose(i["value"].to_numpy(), expected, rtol=1e-8, atol=0)


def test_without_the_drug_the_model_is_the_distributive_one(tmp_path):
    """I = 0 at the start stays 0: the kinase activity and the decay are the shipped distributive model's."""
    text = EXAMPLE.read_text(encoding="utf-8").replace("initial = 1.0", "initial = 0.0")
    with_species = _trajectories(_model(tmp_path / "a", text), tmp_path / "a" / "out")
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    base = U.build(_file(tmp_path / "b", (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")), kin, tf,
                   parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    plain = _trajectories(base, tmp_path / "b" / "out")
    keys = ["variable", "time"]
    both = plain.merge(with_species, on=keys, suffixes=("_plain", "_species"))
    assert len(both) == len(plain)  # every variable of the plain model, at every time
    assert np.allclose(both["value_species"], both["value_plain"], rtol=1e-9, atol=1e-12)
    assert np.allclose(with_species.loc[with_species.variable == "sp_I", "value"], 0.0)


def test_the_drug_lowers_the_phosphorylation(tmp_path):
    drug = _trajectories(_model(tmp_path / "a"), tmp_path / "a" / "out")
    none = _trajectories(_model(tmp_path / "b", EXAMPLE.read_text(encoding="utf-8").replace(
        "initial = 1.0", "initial = 0.0")), tmp_path / "b" / "out")
    at = (drug.variable == "X_A_S_1") & (drug.time == 10.0)
    at_none = (none.variable == "X_A_S_1") & (none.time == 10.0)
    assert float(drug.loc[at, "value"].iloc[0]) < float(none.loc[at_none, "value"].iloc[0])


def test_the_sbgn_map_and_the_explorer_show_the_species(tmp_path):
    import libsbgnpy as L

    from phoskintime.networkmodel.app import explorer as X
    from phoskintime.networkmodel.exchange import sbgn

    model = _model(tmp_path)
    assert sbgn.write_sbgn(model.plan, tmp_path / "sbgn")["errors"] == []
    chem = [g for g in sbgn.pd_map(model.plan).glyph if g.class_value == L.GlyphClass.SIMPLE_CHEMICAL]
    assert [g.label.text for g in chem] == ["kinase inhibitor"]
    names = X.template_names(model.write(tmp_path / "out").read_text(encoding="utf-8"))
    assert names == {"sp_I": "kinase inhibitor"} and X.GROUPS["sp"] == "declared"


def test_the_fit_problem_and_the_petab_export_of_the_example(tmp_path):
    """The example project with the file: the objective is finite and the PEtab export's self-checks pass."""
    from phoskintime.networkmodel.exchange import petab
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(EXAMPLE)], work_dir=tmp_path / "work")
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))
    ref = petab.export_problem(prob, prob.theta_start, tmp_path / "petab", eff=prob.settings)
    assert ref["observable_self_check_max_rel"] <= 1e-10
    params = pd.read_csv(tmp_path / "petab" / "parameters.tsv", sep="\t")
    assert {"k_clear", "K_I", "k_tox"} <= set(params["parameterId"].str.replace("^ln_", "", regex=True))


GOOD = '''
[[species]]
id = "L"
initial = 2.0
'''


@pytest.mark.parametrize("extra, message", [
    ('\n[[species]]\nid = "P"\ninitial = 1.0\n', "already a symbol"),
    ('\n[[species]]\nid = "L"\ninitial = -1.0\n', "initial must be a number >= 0"),
    ('\n[[species]]\nid = "L"\ninitial = true\n', "initial must be a number >= 0"),
    ('\n[[species]]\nid = "L"\ninitial = 1.0\ncolour = "red"\n', "unknown key"),
    (GOOD + GOOD, "declared twice"),
    ('\n[[species]]\nid = "L"\ninitial = 1.0\ncompartment = "nuc"\n', "not a [[compartments]] entry"),
    ('\n[[reactions]]\nkind = "influx"\nper = "global"\nproducts = ["P"]\nrate = "1"\n',
     "declares no [[species]]"),
    (GOOD + '\n[[reactions]]\nkind = "influx"\nper = "global"\nproducts = ["P"]\nrate = "1"\n',
     "products must list species symbols"),
    (GOOD + '\n[[reactions]]\nkind = "nothing"\nper = "global"\nmodifiers = ["L"]\nrate = "{L}"\n',
     "changes a declared species"),
    (GOOD + '\n[[reactions]]\nkind = "loss"\nper = "global"\nreactants = ["L"]\nrate = "{A} * {L}"\n',
     "unknown symbol"),
    (GOOD + '\n[[reactions]]\nkind = "loss"\nper = "global"\nreactants = ["L"]\nmodifiers = "regulators"\n'
            'rate = "{L}"\n', "need a protein or site scope"),
])
def test_bad_declarations_are_errors(tmp_path, extra, message):
    path = tmp_path / "bad.toml"
    path.write_text((M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8") + extra, encoding="utf-8")
    with pytest.raises(M.MechanismError, match=message.replace("[", r"\[").replace("]", r"\]")):
        M.load(path)


def test_a_protein_reaction_can_produce_a_declared_species(tmp_path):
    """A species is a reactant or product of a reaction of any scope: here each protein's decay releases L."""
    extra = GOOD + ('\n[[reactions]]\nkind = "release"\nper = "protein"\nreactants = ["P"]\nproducts = ["P", "L"]\n'
                    'rate = "0.01 * {P}"\n')
    path = tmp_path / "release.toml"
    path.write_text((M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8") + extra + EXPR,
                    encoding="utf-8")
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    model = U.build(path, kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    rx = [r for r in model.plan.reactions if r.id.startswith("rx_release_")]
    assert len(rx) == len(model.sys.idx.proteins) and all("sp_L" in r.products for r in rx)
    tr = _trajectories(model, tmp_path / "out", times=(0, 30))
    lv = tr[tr.variable == "sp_L"].sort_values("time")["value"].to_numpy()
    assert lv[0] == 2.0 and lv[1] > 2.0  # L only accumulates
