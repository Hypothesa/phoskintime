"""Information criteria of finished runs (analysis.compare, phoskintime compare)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from phoskintime.networkmodel.analysis.compare import CompareError, compare, criteria


def _run(path, *, nll, n=(30, 20), k_free=5, fixed=2, obs="log_fc_gaussian", prior_term=0.0, mech="a.toml"):
    d = path / "model_spec"
    d.mkdir(parents=True)
    m = k_free + fixed
    lower, upper = np.zeros(m), np.ones(m)
    mask = np.zeros(m, bool)
    mask[:fixed] = True
    upper[:fixed] = 0.0
    for name, a in (("lower", lower), ("upper", upper), ("fixed_mask", mask)):
        np.save(d / f"{name}.npy", a)
    json.dump({"observation_model": obs, "inputs": {"mechanism": {"path": f"models/{mech}"}},
               "prior": {"file": None}}, (d / "spec.json").open("w"))
    json.dump({"objective": nll + prior_term, "data_term": nll, "prior_term": prior_term,
               "breakdown": {"n_mrna": n[0], "n_protein": n[1], "sigma_mrna": 0.1}}, (d / "fit.json").open("w"))
    return path


def test_the_criteria_of_one_run(tmp_path):
    r = criteria(_run(tmp_path / "a", nll=10.0))
    assert (r["n"], r["k"]) == (50, 5)
    assert r["AIC"] == pytest.approx(2 * 5 + 20.0)
    assert r["BIC"] == pytest.approx(5 * math.log(50) + 20.0)
    assert r["AICc"] == pytest.approx(r["AIC"] + 2 * 5 * 6 / (50 - 5 - 1))
    assert r["mechanism"] == "a.toml" and r["theta_hat"] == "maximum likelihood"


def test_the_table_ranks_and_weights(tmp_path):
    a = _run(tmp_path / "n1", nll=12.0, k_free=5, mech="activator_repressor.toml")
    b = _run(tmp_path / "n2", nll=10.0, k_free=6, mech="activator_repressor_n2.toml")
    df = compare([a, b])
    assert list(df["mechanism"]) == ["activator_repressor_n2.toml", "activator_repressor.toml"]
    assert df["dAIC"].tolist() == pytest.approx([0.0, 2.0])
    assert df["akaike_weight"].sum() == pytest.approx(1.0)
    assert df["akaike_weight"][0] == pytest.approx(1 / (1 + math.exp(-1.0)))


def test_what_cannot_be_compared(tmp_path):
    with pytest.raises(CompareError, match="no likelihood"):
        criteria(_run(tmp_path / "mse", nll=1.0, obs="linear_fc_mse"))
    with pytest.raises(CompareError, match="different data"):
        compare([_run(tmp_path / "x", nll=1.0), _run(tmp_path / "y", nll=1.0, n=(30, 21))])
    with pytest.raises(CompareError, match="finished run"):
        (tmp_path / "empty").mkdir()
        criteria(tmp_path / "empty")


def test_the_command(tmp_path):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app

    a, b = _run(tmp_path / "n1", nll=12.0), _run(tmp_path / "n2", nll=10.0, k_free=6)
    res = CliRunner().invoke(app, ["compare", str(a), str(b), "--out", str(tmp_path / "t.csv")])
    assert res.exit_code == 0, res.output
    assert "akaike_weight" in res.output and (tmp_path / "t.csv").is_file()
    bad = CliRunner().invoke(app, ["compare", str(_run(tmp_path / "m", nll=1.0, obs="linear_fc_mse"))])
    assert bad.exit_code == 1
