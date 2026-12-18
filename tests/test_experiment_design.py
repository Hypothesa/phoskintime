"""T1.6 (S8): the Fisher summary of a sensitivity matrix and the experiment-design report (end to end gated by
PHOSKINTIME_E2E=1)."""
import os

import numpy as np
import pytest


def test_fisher_summary_finds_the_null_direction():
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import fisher_summary

    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 2))
    # columns: a, b, a + b (exactly collinear: only a + b's components are resolved)
    S = np.column_stack([base[:, 0], base[:, 1], base[:, 0] + base[:, 1]])
    out = fisher_summary(S, names=["a", "b", "c"], theta=np.ones(3), lower=np.full(3, 1e-3), upper=np.full(3, 1e3))
    assert out["rank"] == 2 and out["n_params"] == 3
    loads = out["near_null"][0]["loadings"]
    assert set(loads) == {"a", "b", "c"}
    assert np.sign(loads["a"]) == np.sign(loads["b"]) == -np.sign(loads["c"])
    assert out["log_det_F"] == float("-inf") or out["log_det_F"] < -20


def test_prior_precision_regularises_and_labels():
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import fisher_summary

    S = np.column_stack([np.linspace(1, 2, 10) * 10.0, np.zeros(10)])  # parameter 2 has no data influence
    out = fisher_summary(S, prior_precision=np.array([0.0, 1.0]), names=["a", "b"], theta=np.ones(2),
                         lower=np.full(2, 0.01), upper=np.full(2, 100.0))
    assert out["labels"][0] == "two-sided (predicted)"
    assert out["sd_ln"][1] == pytest.approx(1.0)  # the prior alone: sd 1 on ln θ
    assert out["labels"][1] == "two-sided (predicted)"  # exp(±1.96) inside [0.01, 100]
    narrow = fisher_summary(S, prior_precision=np.array([0.0, 1.0]), theta=np.ones(2),
                            lower=np.full(2, 0.5), upper=np.full(2, 2.0))
    assert narrow["labels"][1] == "not identifiable (predicted)"


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_experiment_design_report_on_a_synthetic_run(tmp_path):
    from phoskintime.networkmodel.analysis.design_report import analyse_run
    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    res = analyse_run(out, tmp_path / "t16", points=2, seed=0, rank_tol=1e-6)
    hat = res["points"]["theta_hat"]
    assert "current" in hat and hat["current"]["rank"] >= 1
    assert {"D1", "D2", "D6"} <= set(hat)
    assert 0.0 < hat["D6"]["delta_log_det"] <= hat["current"]["n_params"] * np.log(2.0) + 1e-9  # with the prior
