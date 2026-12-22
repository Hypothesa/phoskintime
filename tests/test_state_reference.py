"""KNOWN_ISSUES V55: a measured State whose pattern has no mass at its reference is refused when the problem is built.

An MS row with a ``State`` is fitted as the fold change of its pattern over the phospho layer's baseline time. When the
data initial state gives the pattern no mass there (``me2`` under ``initial = "single_site"``, which puts a site's
initial mass on me1), the denominator is the fold-change floor and the row predicts about 1e10. The owner's decision
(round 2): refuse at build with one clear error, plus an explicit option to choose another reference
(``[[observables.states]]``: the pattern over another layer's value at the same time, or the value itself). No
warning-only path.

The cases run on the example project (``run.example``, synthetic) with ``models/examples/methylation_chain.toml``.
"""
from __future__ import annotations

from phoskintime.networkmodel.data.time_columns import parse_time_header  # time columns (N37)
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.observables import ObservablesError, StateReferenceError, parse_observables
from tests.policy_pin import pin_data

METHYL = M.MODELS_DIR / "examples" / "methylation_chain.toml"
PHOSPHO = '''[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
normalise = "fold_change"
doc = "a site's occupancy: the sum of the forms that carry the site"
'''
ME2_RELATIVE = PHOSPHO + '''
[[observables.states]]
state = "me2"
normalise = "relative"
reference = "sum(forms)"
'''


#: the objective terms at θ_start before the change (85df7a6), with the example's MS table and a State column;
#: re-recorded for sbmlsim-core's Rust SBML writer (owner decision 2026-12-20: objective and data term 1.7e-14
#: relative; with libSBML's writer the 85df7a6 values, 18968.0879202127 and 20512.987752854053, are reproduced)
# Re-recorded 2026-12-22 (owner approval): V29's default takes the example's T2 and T3 (no data, no regulator) out of
# the model. Under data_drive_fallback = "state" with the V29 refusal lifted (PHOSKINTIME_TEST_PRE_V29) the earlier
# record (me1 18968.087920212383, empty State 20512.98775285371) is reproduced bit for bit.
BEFORE = {"me1": {"objective": 12007.825301390549, "data_term": 12007.821752239714,
                  "prior_term": 0.003549150834509133},
          "empty State": {"objective": 12727.474505124115, "data_term": 12727.470787263646,
                          "prior_term": 0.0037178604692481233}}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    from phoskintime.networkmodel.run.example import write_example_project

    work = tmp_path_factory.mktemp("v55")
    conf = pin_data(write_example_project(work / "example"))
    old = os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG")
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    yield work, conf
    if old is None:
        os.environ.pop("PHOSKINTIME_NETWORKMODEL_CONFIG", None)
    else:
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = old


def _ms(work: Path, conf: Path, state: str | None) -> Path:
    """The example's MS table with a State column; with ``state``, one more row: A S_1 in that state."""
    ms = pd.read_csv(conf.parent / "data" / "ms.csv")
    ms.insert(2, "State", "")
    if state:
        row = ms[(ms.GeneID == "A") & (ms.Psite == "S_1")].copy()
        row["State"] = state
        xs = [c for c in ms.columns if parse_time_header(c) is not None]  # the time columns (N37)
        row[xs] = row[xs].to_numpy() * 0.5 + 0.5  # an invented series for the state
        ms = pd.concat([ms, row], ignore_index=True)
    path = work / f"ms_{state or 'empty'}.csv"
    ms.to_csv(path, index=False)
    return path


def _mech(work: Path, phospho: str) -> Path:
    text = METHYL.read_text(encoding="utf-8")
    assert text.count(PHOSPHO) == 1
    path = work / f"methyl_{abs(hash(phospho))}.toml"
    path.write_text(text.replace(PHOSPHO, phospho), encoding="utf-8")
    return path


def _problem(work, conf, mech, ms, tag):
    from phoskintime.networkmodel.run import api

    logging.disable(logging.WARNING)
    try:
        return api.problem(conf, ["--mechanism", str(mech), "--ms", str(ms)], work_dir=work / "work" / tag)
    finally:
        logging.disable(logging.NOTSET)


def _terms(p):
    t = p.numpy_objective().terms(np.asarray(p.theta_start, dtype=float))
    return {k: float(t[k]) for k in ("objective", "data_term", "prior_term")}


def test_an_me2_row_is_refused_when_the_problem_is_built(project):
    work, conf = project
    with pytest.raises(StateReferenceError) as err:
        _problem(work, conf, METHYL, _ms(work, conf, "me2"), "me2")
    text = str(err.value)
    # it names the protein, the site, the State, the pattern and the reference time, and says how to fix it
    assert "A S_1" in text and 'State "me2"' in text and "pattern S_1:me2" in text
    assert "at t = 0 min" in text and "fc_floor" in text and "KNOWN_ISSUES V55" in text
    assert str(METHYL) in text
    for line in ('[[observables.states]]', 'state = "me2"', 'normalise = "relative"', 'reference = "sum(forms)"',
                 '[[site_groups]] initial', "remove"):
        assert line in text, line


def test_the_error_text(project):
    """The whole message, pinned: one line per offending observable, then the fixes."""
    work, conf = project
    with pytest.raises(StateReferenceError) as err:
        _problem(work, conf, METHYL, _ms(work, conf, "me2"), "me2_text")
    text = str(err.value).replace(str(METHYL), "<file>")
    assert text == (
        "1 measured State observable(s) have no reference: under the data initial state their pattern has no mass "
        "(<= fc_floor = 1e-12) at the reference, so each fold change would be divided by the floor (about 1e+12 "
        "times the model value) and dominate the fit (KNOWN_ISSUES V55):\n"
        '  - A S_1, State "me2" (pattern S_1:me2): normalise = "fold_change", reference = the pattern at the phospho '
        "baseline time, at t = 0 min: 0\n"
        "Fix one of:\n"
        "  - give these rows another reference in <file>: after the phospho [[observables]] entry add, per State,\n"
        "        [[observables.states]]\n"
        '        state = "me2"\n'
        '        normalise = "relative"     # the pattern over another layer\'s value at the same time\n'
        '        reference = "sum(forms)"   # the protein (or "R": the mRNA); normalise = "absolute" or "none": the '
        "value itself\n"
        "    (a file without [[observables]] declares the three layers mrna, protein and phospho, as "
        "models/distributive.toml does);\n"
        "  - or give the state mass at the start: a [[site_groups]] initial rule that seeds it;\n"
        "  - or remove these rows (or their State) from the MS input.")


def test_the_option_makes_the_me2_case_finite(project):
    work, conf = project
    p = _problem(work, conf, _mech(work, ME2_RELATIVE), _ms(work, conf, "me2"), "me2_relative")
    t = _terms(p)
    assert all(np.isfinite(v) for v in t.values())
    res = p.numpy_objective().residual_table(p.theta_start)["phospho"]
    state = res[res["series"].str.count(r"\|") == 2]  # the State row's series <protein>|<site>|<pattern>
    assert len(state) and np.all(np.isfinite(state["pred"])) and float(state["pred"].max()) < 10.0
    # every row is kept: only a plain fold change has its baseline row (1 by construction) left out
    assert state["in_likelihood"].all()
    # the State row is me2 over the protein's total at the same time (objective_np, by hand)
    idx = p.net.idx
    a = idx.p2i["A"]
    off, table = int(idx.offset_y[a]), idx.table(a)
    _, Y = p.numpy_objective().trajectory(p.theta_start)
    me2 = [off + 1 + k for k in table.with_site(0, "me2")]
    tot = [off + 1 + k for k in range(table.n_forms)]
    hand = np.maximum(Y[:, me2].sum(axis=1), 1e-12) / np.maximum(Y[:, tot].sum(axis=1), 1e-12)
    assert np.allclose(state["pred"].to_numpy(), hand[state["time_index"].to_numpy()], rtol=1e-13, atol=0)


def test_the_me1_case_and_rows_without_state_are_unchanged(project):
    """me1 has initial mass (single_site seeds it): no refusal, and a file with the option gives the same objective
    (the option names me2 only). Without State rows the option changes nothing either."""
    work, conf = project
    me1 = _ms(work, conf, "me1")
    a = _terms(_problem(work, conf, METHYL, me1, "me1"))
    b = _terms(_problem(work, conf, _mech(work, ME2_RELATIVE), me1, "me1_option"))
    assert a == b == BEFORE["me1"]
    plain = _ms(work, conf, None)
    assert _terms(_problem(work, conf, METHYL, plain, "plain")) == \
        _terms(_problem(work, conf, _mech(work, ME2_RELATIVE), plain, "plain_option")) == BEFORE["empty State"]


def test_the_option_exports_to_petab(project, tmp_path):
    """The PEtab observable of the me2 rows is the declared one: its self-check (formula on the trajectory against
    PhosKinTime's prediction) passes."""
    from phoskintime.networkmodel.exchange.petab import export_problem

    work, conf = project
    p = _problem(work, conf, _mech(work, ME2_RELATIVE), _ms(work, conf, "me2"), "me2_petab")
    ref = export_problem(p, np.asarray(p.theta_start, float), tmp_path / "petab", eff=p.settings)
    assert ref["observable_self_check_max_rel"] <= 1e-10
    obs = pd.read_csv(tmp_path / "petab" / "observables.tsv", sep="\t").set_index("observableId")
    f = obs.loc["obs_state_A_S_1_me2", "observableFormula"]
    assert f.startswith("max((") and " / max((" in f  # the pattern over the protein's forms, both floored


def test_the_state_series_of_the_trajectories_follow_the_option(project):
    """``model_trajectories.csv``'s State series (sim.trajectory.measure_state_series) are the objective's."""
    from phoskintime.networkmodel.sim.trajectory import measure_state_series

    work, conf = project
    p = _problem(work, conf, _mech(work, ME2_RELATIVE), _ms(work, conf, "me2"), "me2_series")
    t, Y = p.numpy_objective().trajectory(p.theta_start)
    rows = p.net.df_pho[p.net.df_pho["state"].fillna("").astype(str).ne("")]
    series = measure_state_series(Y, p.net.idx, t, rows, baseline_times=p.sys.baseline_times)
    res = p.numpy_objective().residual_table(p.theta_start)["phospho"]
    pred = res[res["series"].str.count(r"\|") == 2]["pred"].to_numpy()
    assert np.array_equal(series["fc_pred"].to_numpy(), pred)


@pytest.mark.parametrize("family", ["distributive", "sequential", "combinatorial", "saturation"])
def test_presets_have_no_state_entries(family):
    mech = M.load(M.MODELS_DIR / f"{family}.toml")
    from phoskintime.networkmodel.model.observables import Observables

    assert all(o.states == () for o in mech.observables)
    assert all("states" not in r for r in Observables.of(mech).records())


@pytest.mark.parametrize("entry, match", [
    ({"state": "me2", "normalise": "fold_change"}, "normalise must be one of"),
    ({"state": "me2", "normalise": "relative"}, "reference"),
    ({"state": "me2", "normalise": "relative", "reference": "R0"}, "reference must be one of"),
    ({"state": "me2", "normalise": "none", "reference": "R"}, "reference"),
    ({"state": "me 2", "normalise": "none"}, "state must be a State"),
    ({"normalise": "none"}, "state must be a State"),
    ({"state": "me2", "normalise": "none", "baseline": 5}, "unknown key"),
])
def test_bad_state_entries_are_refused(entry, match):
    phospho = {"layer": "phospho", "value": "sum(forms_with_site)", "states": [entry]}
    with pytest.raises(ObservablesError, match=match):
        parse_observables([phospho], "f.toml")


def test_state_entries_belong_to_the_phospho_layer():
    with pytest.raises(ObservablesError, match="phospho"):
        parse_observables([{"layer": "protein", "value": "sum(forms)",
                            "states": [{"state": "me2", "normalise": "none"}]}], "f.toml")
    with pytest.raises(ObservablesError, match="twice"):
        parse_observables([{"layer": "phospho", "value": "sum(forms_with_site)",
                            "states": [{"state": "me2", "normalise": "none"},
                                       {"state": "me2", "normalise": "absolute"}]}], "f.toml")


def test_a_state_entry_matches_rows_by_their_pattern():
    from phoskintime.networkmodel.model.observables import row_pattern, state_entry

    obs = parse_observables([{"layer": "phospho", "value": "sum(forms_with_site)",
                              "states": [{"state": "me2", "normalise": "none"},
                                         {"state": "K_9:me3", "normalise": "relative", "reference": "R"}]}],
                            "f.toml")[0]
    sites = ["K_4", "K_9"]
    assert state_entry(obs, row_pattern("me2", sites, 0), sites) == 0
    assert state_entry(obs, row_pattern("K_4:me2", sites, 1), sites) == 0  # the same pattern, written another way
    assert state_entry(obs, row_pattern("me3", sites, 1), sites) == 1
    assert state_entry(obs, row_pattern("me3", sites, 0), sites) == -1  # K_4:me3 is not named
    assert state_entry(obs, row_pattern("me1", sites, 0), sites) == -1
