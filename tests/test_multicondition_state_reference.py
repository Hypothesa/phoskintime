"""KNOWN_ISSUES V59: the V55 check of a State row without mass at its reference, run for every condition.

With several experimental conditions each condition has its own initial state (its own baseline rows). The V55
check (``fit.objective_np.refuse_unreferenced_state_rows``) read the pooled problem: every condition's rows against
the shared System's initial state, which is the first condition's. A condition whose own initial state gives a
measured pattern no mass passed. The owner's decision (round 3): run the check at build for every condition, on that
condition's own rows and initial state; the error names the condition.

The case: the example project with ``models/examples/methylation_chain.toml`` (``initial = "single_site"``: a
site's initial mass is its marginal's baseline value, put on me1) and two conditions, both measuring A S_1 in State
me1. Condition "a" also measures the marginal of A S_1, so me1 has mass at t = 0; condition "b" does not, so in "b"
me1 starts at 0. Pooled, the shared System's initial state is "a"'s, and the check passes.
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
from phoskintime.networkmodel.model.observables import StateReferenceError

METHYL = M.MODELS_DIR / "examples" / "methylation_chain.toml"


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    from phoskintime.networkmodel.run.example import write_example_project

    work = tmp_path_factory.mktemp("v59")
    conf = write_example_project(work / "example")
    old = os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG")
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    yield work, conf
    if old is None:
        os.environ.pop("PHOSKINTIME_NETWORKMODEL_CONFIG", None)
    else:
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = old


def _inputs(work: Path, conf: Path, *, b_has_marginal: bool) -> list:
    """The example's MS and RNA tables in two conditions, a and b, each with an A S_1 row in State me1; condition b
    measures the marginal of A S_1 only when ``b_has_marginal``."""
    ms = pd.read_csv(conf.parent / "data" / "ms.csv")
    rna = pd.read_csv(conf.parent / "data" / "rna.csv")
    xs = [c for c in ms.columns if parse_time_header(c) is not None]
    ms.insert(2, "State", "")
    site = (ms.GeneID == "A") & (ms.Psite == "S_1")
    me1 = ms[site].copy()
    me1["State"] = "me1"
    me1[xs] = me1[xs].to_numpy() * 0.5 + 0.5  # an invented series for the state
    a = pd.concat([ms, me1], ignore_index=True).assign(Condition="a")
    b = pd.concat([ms if b_has_marginal else ms[~site], me1], ignore_index=True).assign(Condition="b")
    tag = "both" if b_has_marginal else "b_without"
    pd.concat([a, b], ignore_index=True).to_csv(work / f"ms_{tag}.csv", index=False)
    pd.concat([rna.assign(Condition="a"), rna.assign(Condition="b")]).to_csv(work / f"rna_{tag}.csv", index=False)
    return ["--mechanism", str(METHYL), "--ms", str(work / f"ms_{tag}.csv"), "--rna", str(work / f"rna_{tag}.csv")]


def _problem(conf, flags, work_dir):
    from phoskintime.networkmodel.run import api

    logging.disable(logging.WARNING)
    try:
        return api.problem(conf, flags, work_dir=work_dir)
    finally:
        logging.disable(logging.NOTSET)


def test_a_condition_without_mass_at_its_reference_is_refused_by_name(project):
    work, conf = project
    with pytest.raises(StateReferenceError) as err:
        _problem(conf, _inputs(work, conf, b_has_marginal=False), work / "w_refused")
    text = str(err.value)
    assert text.startswith("Experimental condition 'b' (its own rows and its own initial state; KNOWN_ISSUES V59): ")
    assert 'A S_1, State "me1" (pattern S_1:me1)' in text and "at t = 0 min: 0" in text
    assert "KNOWN_ISSUES V55" in text and "[[observables.states]]" in text


def test_the_pooled_check_would_have_passed(project, monkeypatch):
    """The same input set with the per-condition check switched off builds, and the pooled check (every row against
    the shared System's initial state, condition a's) finds nothing; the per-condition check finds condition b."""
    from phoskintime.networkmodel.data.baselines import fc_floor_of
    from phoskintime.networkmodel.fit import problem as P
    from phoskintime.networkmodel.fit.objective_np import unreferenced_state_rows

    work, conf = project
    monkeypatch.setattr(P, "refuse_unreferenced_state_rows_per_condition", lambda *a, **k: None)
    p = _problem(conf, _inputs(work, conf, b_has_marginal=False), work / "w_pooled")
    assert [c.id for c in p.conditions] == ["a", "b"]
    pooled = unreferenced_state_rows(p.loss_data, p.idx, p.sys.data_y0(), base_index=int(p.loss_data["pho_base_idx"]),
                                     floor=fc_floor_of(p.loss_data))
    assert pooled == []
    monkeypatch.undo()
    with pytest.raises(StateReferenceError, match="^Experimental condition 'b'"):
        P.refuse_unreferenced_state_rows_per_condition(p.net, floor=fc_floor_of(p.loss_data), mechanism=str(METHYL))
    # and the condition's own initial state is what the objective of condition b starts from: me1 at 0
    parts = {cid: part for cid, part, _ov in p.numpy_objective().parts}
    a = p.idx.p2i["A"]
    off, table = int(p.idx.offset_y[a]), p.idx.table(a)
    me1 = [off + 1 + k for k in table.with_site(0, "me1")]
    assert float(parts["a"].sys.data_y0()[me1].sum()) > 1e-6
    assert float(parts["b"].sys.data_y0()[me1].sum()) == 0.0


def test_both_conditions_with_mass_build(project):
    work, conf = project
    p = _problem(conf, _inputs(work, conf, b_has_marginal=True), work / "w_both")
    assert [c.id for c in p.conditions] == ["a", "b"]
    assert np.isfinite(p.value(p.theta_start))
