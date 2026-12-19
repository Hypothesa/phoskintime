"""A design file over several conditions (no-hardcoding phase 5; ``uncertainty.design_file``, ``conditions =``).

- Without a conditions table, and with a one-row table without a perturbation, a design scores exactly the same.
- A design condition is solved as its base condition of the run (its drive, initial state and perturbations) plus
  its own ``perturbation``: its values equal the run's own predictions of that condition.
- The example design (``tests/fixtures/conditions_example/design``) scores over its three conditions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests import cov_analysis_helpers as H
from tests.test_design_file import _ids, _loss_rows, _write

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "conditions_example" / "design" / "design.toml"


@pytest.fixture(scope="module")
def two_conditions(tmp_path_factory):
    """The synthetic two-condition problem (ctrl; inh with K2 inhibited to 40 %), at θ_start."""
    from tests.test_multicondition_petab import _problem

    return _problem(tmp_path_factory.mktemp("design_conditions"), "inhibit:K2@0.6")


@pytest.fixture(scope="module")
def one_condition():
    p = H.synthetic_problem()
    H.at_theta_hat(p)
    return p


def _conditions(path: Path, rows) -> str:
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path.name


def _reference_times(problem) -> dict:
    bt = problem.sys.baseline_times
    return {m: float(bt[k]) for m, k in (("protein", "protein"), ("mrna", "rna"), ("phospho", "phospho"))}


def test_the_example_design_scores_over_its_conditions(two_conditions):
    from phoskintime.networkmodel.uncertainty import design_file as DF

    res = DF.score(EXAMPLE, two_conditions)
    assert res["label"] == "local at θ = the run's θ_start" and res["n_rows"] == 42 and res["n_measurements"] == 48
    assert res["conditions"] == [
        {"condition": "ctrl", "base": "ctrl", "perturbations": 0, "overrides": 0, "n_rows": 14},
        {"condition": "inh", "base": "inh", "perturbations": 0, "overrides": 1, "n_rows": 14},
        {"condition": "ctrl_K1", "base": "ctrl", "perturbations": 1, "overrides": 1, "n_rows": 14}]
    assert np.isfinite(res["log_det_F"]) and np.isfinite(res["ds_log_det"])
    assert res["interest"] and all(n.startswith("c_k[") for n in res["interest"])


def test_a_design_condition_is_its_base_conditions_model(two_conditions):
    """The design's values of condition "inh" are the run's own predictions of "inh" (its drive and its K2
    inhibition), those of "ctrl" are "ctrl"'s, and "ctrl_K1" (ctrl with K1 inhibited) differs from "ctrl"."""
    from phoskintime.networkmodel.uncertainty import design_file as DF

    problem = two_conditions
    design = DF.read(EXAMPLE)
    series = DF._series_of(problem.sys.idx)
    rows = [(*series[r.observable], r.time) for r in design.rows]
    f, _report = DF.conditions_function(design, problem, rows, _reference_times(problem), run=True)
    theta = np.asarray(problem.theta_start, float)
    y = f(theta)
    assert np.all(np.isfinite(y))
    idx = problem.sys.idx
    predicted = {}
    for cid, part, _ov in problem.numpy_objective(prior_off=True).parts:
        df = part.residual_table(theta)["phospho"]
        for r in df.itertuples():
            p, s = (int(x) for x in str(r.series).split("|"))
            oid = f"obs_phospho_{idx.proteins[p]}_{idx.sites[p][s]}"
            predicted[(cid, oid, float(part.time_grid[int(r.time_index)]))] = float(r.pred)
    checked = 0
    for k, r in enumerate(design.rows):
        key = (r.condition, r.observable, r.time)
        if key in predicted:
            assert y[k] == pytest.approx(predicted[key], rel=1e-6), key
            checked += 1
    assert checked == 24  # the phospho rows of ctrl and inh
    by = {(r.condition, r.observable, r.time): y[k] for k, r in enumerate(design.rows)}
    ctrl = [by[k] for k in sorted(by) if k[0] == "ctrl" and k[1] == "obs_phospho_A_S_1"]
    k1 = [by[k] for k in sorted(by) if k[0] == "ctrl_K1" and k[1] == "obs_phospho_A_S_1"]
    assert not np.allclose(ctrl, k1)  # K1 phosphorylates A_S_1: inhibiting it changes the site


def test_a_one_row_table_scores_as_the_design_without_one(one_condition, tmp_path):
    """Bit-identity of the default: a conditions table with the run's one condition and no perturbation gives
    the same numbers as no table."""
    from phoskintime.networkmodel.uncertainty import design_file as DF

    rows = [r for r, *_ in _loss_rows(one_condition)]
    oids, times = _ids(one_condition, rows), [t for *_, t in rows]
    plain = DF.score(_write(tmp_path / "a", oids, times, 0.2, baseline_noise=True), one_condition)
    folder = tmp_path / "b"
    folder.mkdir()
    name = _conditions(folder / "cond.tsv", [{"conditionId": "c0", "perturbation": ""}])
    table = DF.score(_write(folder, oids, times, 0.2, baseline_noise=True, conditions=name), one_condition)
    assert table["log_det_F"] == plain["log_det_F"]
    assert table["singular_values"] == plain["singular_values"]
    assert table["baseline_noise_log_det"] == plain["baseline_noise_log_det"]
    assert table["conditions"] == [{"condition": "c0", "base": "default", "perturbations": 0, "overrides": 0,
                                    "n_rows": len(rows)}]


def test_a_second_perturbed_condition_adds_information(one_condition, tmp_path):
    from phoskintime.networkmodel.uncertainty import design_file as DF

    rows = [r for r, *_ in _loss_rows(one_condition)][:12]
    oids, times = _ids(one_condition, rows), [t for *_, t in rows]
    gene = one_condition.sys.idx.proteins[0]
    kinase = one_condition.sys.idx.kinases[0]
    path = _write(tmp_path, oids, times, 0.2, conditions="cond.tsv")
    meas = pd.read_csv(tmp_path / "meas.tsv", sep="\t")
    pd.concat([meas, meas.assign(simulationConditionId="kd")]).to_csv(tmp_path / "meas.tsv", sep="\t", index=False)
    _conditions(tmp_path / "cond.tsv", [{"conditionId": "c0", "perturbation": ""},
                                        {"conditionId": "kd", "perturbation": f"knockdown:{gene}@0.5; "
                                                                              f"inhibit:{kinase}@0.3"}])
    both = DF.score(path, one_condition)
    alone = DF.score(_write(tmp_path / "alone", oids, times, 0.2), one_condition)
    assert both["n_rows"] == 2 * alone["n_rows"]
    assert both["log_det_F"] >= alone["log_det_F"]  # F_c0 + F_kd ⪰ F_c0
    assert [c["overrides"] for c in both["conditions"]] == [0, 2]


def test_a_model_without_data_over_two_conditions(tmp_path):
    from phoskintime.networkmodel.model import unfitted as U
    from phoskintime.networkmodel.uncertainty import design_file as DF
    from tests.test_unfitted import VALUES, _example_edges, _mechanism

    kin, tf = _example_edges()
    model = U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    gene = model.sys.idx.proteins[0]
    oids = [f"obs_mrna_{gene}"] * 3 + [f"obs_protein_{gene}"] * 3
    path = _write(tmp_path / "d", oids, [0.0, 30.0, 120.0] * 2, 0.1, conditions="cond.tsv")
    meas = pd.read_csv(tmp_path / "d" / "meas.tsv", sep="\t")
    pd.concat([meas, meas.assign(simulationConditionId="kd")]).to_csv(tmp_path / "d" / "meas.tsv", sep="\t",
                                                                     index=False)
    _conditions(tmp_path / "d" / "cond.tsv", [{"conditionId": "c0"},
                                              {"conditionId": "kd", "perturbation": f"knockdown:{gene}@0.5"}])
    res = DF.score(path, model)
    assert res["n_rows"] == 12 and [c["base"] for c in res["conditions"]] == [None, None]
    assert np.isfinite(res["singular_values"]).all()
    _conditions(tmp_path / "d" / "cond.tsv", [{"conditionId": "c0", "baseCondition": "ctrl"},
                                              {"conditionId": "kd"}])
    with pytest.raises(DF.DesignError, match="one base condition"):
        DF.score(path, model)


@pytest.mark.parametrize("table, measured, message", [
    ([{"conditionId": "c0"}], ["c0", "x"], "not in cond.tsv"),
    ([{"conditionId": "c0", "drug": "x"}], ["c0"], "unknown column"),
    ([{"conditionId": "c0", "perturbation": "whatever"}], ["c0"], "not a perturbation"),
    ([{"conditionId": "c0"}, {"conditionId": "c0"}], ["c0"], "repeated"),
])
def test_a_bad_conditions_table_is_refused(tmp_path, table, measured, message):
    from phoskintime.networkmodel.uncertainty import design_file as DF

    path = _write(tmp_path, ["obs_mrna_A"] * len(measured), [30.0] * len(measured), 0.2, conditions="cond.tsv")
    meas = pd.read_csv(tmp_path / "meas.tsv", sep="\t")
    meas["simulationConditionId"] = measured
    meas.to_csv(tmp_path / "meas.tsv", sep="\t", index=False)
    _conditions(tmp_path / "cond.tsv", table)
    with pytest.raises(DF.DesignError, match=message):
        DF.read(path)


def test_two_conditions_need_a_table_and_a_known_base(one_condition, tmp_path):
    from phoskintime.networkmodel.uncertainty import design_file as DF

    path = _write(tmp_path, ["obs_mrna_A", "obs_mrna_A"], [30.0, 60.0], 0.2)
    meas = pd.read_csv(tmp_path / "meas.tsv", sep="\t")
    meas["simulationConditionId"] = ["c0", "c1"]
    meas.to_csv(tmp_path / "meas.tsv", sep="\t", index=False)
    with pytest.raises(DF.DesignError, match="declare them"):
        DF.read(path)
    rows = [r for r, *_ in _loss_rows(one_condition)][:2]
    bad = _write(tmp_path / "b", _ids(one_condition, rows), [t for *_, t in rows], 0.2, conditions="cond.tsv")
    _conditions(tmp_path / "b" / "cond.tsv", [{"conditionId": "c0", "baseCondition": "nope"}])
    with pytest.raises(DF.DesignError, match="not a condition of the run"):
        DF.score(bad, one_condition)
