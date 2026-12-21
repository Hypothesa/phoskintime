"""KNOWN_ISSUES V29 (owner decision 2026-12-21): TFs without data in their own state get A–D priors from the measured
proteins' fitted rates, are labelled "unobserved", and start at rest (per_layer). Synthetic values only."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.fit import unobserved as U


NAMES = ["A_i[P1]", "A_i[P2]", "A_i[P3]", "A_i[T9]", "B_i[P1]", "B_i[P2]", "B_i[T9]", "B_i[D1]", "c_k[K1]"]
THETA = np.array([0.01, 0.04, 0.02, 7.0, 0.1, 0.1, 3.0, 50.0, 1.0])


def test_the_prior_is_the_measured_proteins_distribution():
    rule = U.measured_rate_prior(NAMES, THETA, ["T9"], exclude=["D1"])
    a = rule["groups"]["A_i"]
    ln = np.log([0.01, 0.04, 0.02])
    assert a["n_measured"] == 3 and a["members"] == ["P1", "P2", "P3"]
    assert a["mu"] == pytest.approx(ln.mean()) and a["sd"] == pytest.approx(np.std(ln, ddof=1))
    c, w = rule["parameters"]["A_i[T9]"]
    assert c == pytest.approx(math.exp(ln.mean())) and w == pytest.approx(np.std(ln, ddof=1))
    # the unobserved TF's own (pilot) value and a data-driven TF do not enter
    assert "T9" not in a["members"] and "D1" not in rule["groups"]["B_i"]["members"]


def test_the_sd_has_a_floor():
    rule = U.measured_rate_prior(NAMES, THETA, ["T9"], exclude=["D1"])
    assert rule["groups"]["B_i"]["sd"] == U.SD_FLOOR  # P1 and P2 fitted the same B: sd 0, floored
    assert rule["parameters"]["B_i[T9]"][1] == U.SD_FLOOR


def test_only_the_rate_groups_and_only_unobserved_targets():
    rule = U.measured_rate_prior(NAMES, THETA, ["T9"], exclude=["D1"])
    assert set(rule["parameters"]) == {"A_i[T9]", "B_i[T9]"}
    assert set(rule["groups"]) == {"A_i", "B_i"}


def test_the_prior_rows_are_replaced():
    from dataclasses import dataclass, field

    @dataclass
    class _P:
        rows: list = field(default_factory=list)

    prior = _P(rows=[{"parameter": "A_i[T9]", "family": "flat", "center": 1.0, "width": 1.0, "fixed": False},
                     {"parameter": "A_i[P1]", "family": "lognormal", "center": 0.1, "width": 1.0, "fixed": False}])
    out = U.with_measured_prior(prior, {"A_i[T9]": (0.02, 0.5)})
    assert out.rows[0]["family"] == "lognormal" and out.rows[0]["center"] == 0.02 and out.rows[0]["width"] == 0.5
    assert out.rows[0]["source"].startswith("V29")
    assert out.rows[1] == prior.rows[1] and prior.rows[0]["family"] == "flat"  # a copy; others unchanged


def test_the_fallback_tfs():
    info = {"fallback": {"T2": "state", "T3": "state", "T4": "drop"}}
    assert U.unobserved_tfs(info, ["A", "T3", "T2", "T4"]) == ["T3", "T2"]
    assert U.unobserved_tfs(None, ["A"]) == []


def test_profile_widths():
    tab = pd.DataFrame({"parameter": ["A_i[T9]", "B_i[T9]"], "profile_lower": [0.01, np.nan],
                        "profile_upper": [0.1, np.nan]})
    w = U.profile_widths(tab, ["A_i[T9]", "B_i[T9]", "C_i[T9]"])
    assert w["A_i[T9]"] == pytest.approx(math.log(10.0)) and w["B_i[T9]"] is None and w["C_i[T9]"] is None


def test_the_status_label():
    from phoskintime.networkmodel.utils import parameter_status

    names = ["A_i[T9]", "A_i[P1]"]
    th = np.array([0.0, 0.0])
    tab = parameter_status(names, th, np.full(2, -5.0), np.full(2, 5.0), {"A_i": slice(0, 2)}, None,
                           unobserved=["A_i[T9]"])
    t9, p1 = tab.iloc[0], tab.iloc[1]
    assert t9["status"].endswith("; unobserved") and U.LABEL in t9["label"] and not t9["is_estimate"]
    assert "unobserved" not in p1["label"]


def test_flat_from_the_start_parameters_are_fixed(tmp_path):
    """V29 (round-4 review): a TF-without-data parameter that moves the data-only objective by nothing across its
    box is fixed at its start value; one that moves it is fitted; other proteins' parameters are not tested."""
    from types import SimpleNamespace

    import numpy as np

    from phoskintime.common.results import update_metadata
    from phoskintime.networkmodel.run import runner

    names = ["A_i[T]", "B_i[T]", "A_i[P]"]
    update_metadata(tmp_path, {})

    def value(theta, prior_off=False):
        assert prior_off
        return 1.0 + 0.3 * float(theta[1]) ** 2 + 0.0 * float(theta[0]) + 0.5 * float(theta[2]) ** 2

    prob = SimpleNamespace(parameter_names=names, n_model=3, lower=np.array([-2.0, -2.0, -2.0]),
                           upper=np.array([2.0, 2.0, 2.0]), fixed_mask=np.zeros(3, bool),
                           zero_influence={"names": []}, value=value)
    net = SimpleNamespace(tf_info={"fallback": {"T": "state"}}, idx=SimpleNamespace(proteins=["P", "T"]))
    fixed = runner._fix_flat_unobserved(SimpleNamespace(output_dir=str(tmp_path)), prob, net, np.array([0.5, 0.1, 0.2]))
    assert fixed == ["A_i[T]"]
    assert prob.fixed_mask.tolist() == [True, False, False] and prob.lower[0] == prob.upper[0] == 0.5
    assert prob.zero_influence["unobserved_flat"] == ["A_i[T]"] and "A_i[T]" in prob.zero_influence["names"]
    import json
    assert json.loads((tmp_path / "metadata.json").read_text())["unobserved_flat"]["parameters"] == ["A_i[T]"]
