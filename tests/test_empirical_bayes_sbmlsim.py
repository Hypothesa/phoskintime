"""Empirical-Bayes pooling with fit_engine "sbmlsim" (phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim; PHASE_FINAL_ADD7 item 6).

The synthetic network with the D_i group pooled (pooling = "empirical_bayes"): the runner runs the outer loop with
sbmlsim fits and sbmlsim's Laplace variances, records it in metadata.json["pooling"] (engine sbmlsim, μ and τ per
pool, the iterations) and fits the final problem at the pooled prior. Penalty mode (priors_lognormal.toml) and
likelihood mode (priors_likelihood.toml with log_fc_gaussian). Runs the runner (minutes): PHOSKINTIME_E2E=1 only.
"""
from __future__ import annotations

import json
import os

import pytest

from tests.synthetic_network import ROOT, run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


def _pooled_priors(tmp_path, source: str):
    text = (ROOT / "configs" / source).read_text(encoding="utf-8")
    head = "[group.D_i]\n"
    assert text.count(head) == 1
    text = text.replace(head, head + 'pooling = "empirical_bayes"\n')
    path = tmp_path / "priors_pooled.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("mode", ["penalty", "likelihood"])
def test_empirical_bayes_runs_around_sbmlsim_fits(tmp_path, mode):
    source = "priors_lognormal.toml" if mode == "penalty" else "priors_likelihood.toml"
    flags = ["--seed", "3", "--prior-file", str(_pooled_priors(tmp_path, source))]
    if mode == "likelihood":
        flags += ["--observation-model", "log_fc_gaussian"]
    settings = {"n_starts": 2}
    if mode == "likelihood":
        # both repeats of this synthetic case's final fit end in sbmlsim's SolverFailed at the default fit_tolerance
        # 1e-12; at 1e-8 one of the two succeeds (KNOWN_ISSUES V43; owner decision: this test only)
        settings["fit_tolerance"] = 1e-8
    out, _conf, rc = run_networkmodel(tmp_path / "run", cores=4, settings=settings, flags=flags)
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    pooling = meta["pooling"]
    assert pooling["engine"] == "sbmlsim" and pooling["status"] in ("converged", "empirical_bayes_not_converged")
    assert pooling["iterations"] >= 1 and pooling["variance_factor"] > 0
    pool = next(iter(pooling["pools"].values()))
    assert pool["tau"] > 0 and len(pool["members"]) >= 2
    assert meta["multistart"]["engine"] == "sbmlsim" and meta["multistart"]["status"] == "complete"
