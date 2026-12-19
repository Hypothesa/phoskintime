"""The fold-change floor and the mRNA reference are run settings (no-hardcoding phase 2, step 1).

``[networkmodel] fc_floor`` (default 1e-12, ``data.baselines.FC_FLOOR``) and ``rna_reference_time`` (default empty:
today's rule) reach the objective, the PEtab export and the analyses; the defaults are today's values, which the
golden records (``tests/test_golden_*.py``) keep bit-identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.data import baselines as B
from phoskintime.networkmodel.run import options as O

TP = {"protein": [0.0, 5.0, 30.0], "phospho": [0.0, 5.0, 30.0], "rna": [4.0, 30.0, 60.0]}


def test_the_defaults_are_todays_values():
    assert O.BY_KEY["fc_floor"].default == B.FC_FLOOR == 1e-12
    assert O.BY_KEY["rna_reference_time"].default == ""
    assert O.BY_KEY["fc_floor"].assumed_for_old_runs() == 1e-12  # a run made before the option
    assert B.fc_floor_of(None) == B.FC_FLOOR
    assert B.fc_floor_of({"fc_floor": 1e-6}) == 1e-6
    assert B.fc_floor_of(object()) == B.FC_FLOOR


def test_model_fold_change_takes_the_floor():
    v, b = np.array([0.0, 1e-9, 2.0]), np.array(1e-10)
    assert np.array_equal(B.model_fold_change(v, b), np.maximum(v, 1e-12) / np.maximum(b, 1e-12))
    assert np.array_equal(B.model_fold_change(v, b, 1e-6), np.maximum(v, 1e-6) / 1e-6)


def test_rna_reference_time_default_is_the_rule():
    assert B.rna_reference_time_of("", TP) is None
    assert B.rna_reference_time_of(None, TP) is None
    rule = B.baseline_times_for("baseline_time", TP)
    assert rule == {"protein": 0.0, "phospho": 0.0, "rna": 4.0}
    assert B.baseline_times_for("baseline_time", TP, rna_reference_time=None) == rule
    assert B.baseline_times_for("control", TP) == {"protein": 0.0, "phospho": 0.0, "rna": 0.0}


def test_rna_reference_time_moves_the_rna_baseline_only():
    t = B.rna_reference_time_of("30", TP, "none")
    assert t == 30.0
    assert B.baseline_times_for("baseline_time", TP, rna_reference_time=t) == {"protein": 0.0, "phospho": 0.0,
                                                                                "rna": 30.0}
    assert B.baseline_times_for("control", TP, rna_reference_time=t)["rna"] == 30.0
    # a recorded run keeps its own values
    assert B.baseline_times_for("baseline_time", TP, {"protein": 0.0, "phospho": 0.0, "rna": 4.0},
                                rna_reference_time=t)["rna"] == 4.0


@pytest.mark.parametrize("value,scaling,match", [("abc", None, "a time in min"), (7.0, None, "not a time"),
                                                 (30.0, "fc_start", "fc_start")])
def test_rna_reference_time_errors(value, scaling, match):
    with pytest.raises(ValueError, match=match):
        B.rna_reference_time_of(value, TP, scaling)
    assert B.rna_reference_time_of(4.0, TP, "fc_start") == 4.0  # the first RNA time agrees with fc_start


def test_the_floor_reaches_the_objective_and_the_petab_formula(tmp_path, monkeypatch):
    """A run with fc_floor set: its loss data, its predictions and its PEtab formulas use it."""
    from phoskintime.networkmodel.exchange.petab import series_formula
    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from tests.test_problem import build_synthetic

    _, prob, _ = build_synthetic(tmp_path, monkeypatch, extra=["--fc-floor", "1000.0"])
    assert prob.sys.fc_floor == 1000.0 and prob.loss_data["fc_floor"] == 1000.0
    obj = prob.numpy_objective()
    _, Y = obj.trajectory(prob.theta_start)
    preds = predict_observables(Y, prob.loss_data, prob.data_mode)
    for m, (pred, _obs, _w) in preds.items():  # every model value is below 1000: all fold changes are 1
        assert np.all(pred == 1.0), m
    from phoskintime.networkmodel.exchange.sbml import make_plan
    from phoskintime.networkmodel.model.params import unpack_params

    fitted = unpack_params(np.asarray(prob.theta_start)[: obj.n_model], obj.layout)
    plan = make_plan(prob.sys, fitted)
    _, formula = series_formula(plan, prob.sys.idx, prob.sys.y0(), "protein", 0, -1, 1000.0)
    assert "max(" in formula and ", 1000" in formula
    _, default = series_formula(plan, prob.sys.idx, prob.sys.y0(), "protein", 0, -1)
    assert "9.9999999999999998e-13" in default  # num(1e-12): the repr the golden export has
