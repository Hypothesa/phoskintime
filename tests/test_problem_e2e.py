"""End to end on the synthetic network (no real data): every consumer rebuilds the run through phoskintime.networkmodel.fit.problem
(model_spec/), and the log_fc_gaussian noise model is one definition (σ_m estimated with LK-2's prior) through the
fit, the profiles, LK-2 and the PEtab export. Runs the runner in its own process (minutes), so the module runs only
with PHOSKINTIME_E2E=1."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import ROOT, run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


def test_log_model_run_fits_profiles_samples_and_exports_with_estimated_sigma(tmp_path):
    from phoskintime.networkmodel.exchange.petab import export
    from phoskintime.networkmodel.fit.problem import load_problem, read_fit, read_spec

    out, conf, rc = run_networkmodel(
        tmp_path / "log", flags=["--observation-model", "log_fc_gaussian",
                                 "--prior-file", str(ROOT / "configs" / "priors_likelihood.toml"), "--posterior-method", "laplace"],
        profile=True, settings={"laplace_draws": 10})
    assert rc == 0, (tmp_path / "log" / "run.log").read_text()[-4000:]
    spec = read_spec(out)
    sig_names = [n for n in spec["parameter_names"] if n.startswith("sigma[")]
    assert sig_names and spec["parameter_names"][-len(sig_names):] == sig_names
    assert spec["noise"]["treatment"] == "estimated" and spec["noise"]["parameters"] == sig_names
    fit = read_fit(out)
    assert fit["objective"] == pytest.approx(fit["data_term"] + fit["prior_term"], rel=1e-12)
    # profiles: the rebuild check passed (labels assessed against the fit's data term)
    meta = json.loads((out / "metadata.json").read_text())
    ident = meta["parameter_status"]["identifiability"]
    assert ident.get("profiles_run") and (ident.get("rebuild_check") or {}).get("ok", True)
    status = pd.read_csv(out / "parameter_status.csv")
    assert set(sig_names) <= set(status["parameter"])
    # LK-2: its outputs keep their layout (phoskintime/common/bundle reads them)
    samples = pd.read_csv(out / "posterior" / "posterior_samples.csv")
    assert "chain" in samples and {"sigma[protein]", "sigma[mrna]", "sigma[phospho]"} <= set(samples.columns)
    # PEtab: σ_m estimated with the problem's prior
    env_conf = os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG")
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    try:
        export(out, tmp_path / "petab")
    finally:
        if env_conf is None:
            os.environ.pop("PHOSKINTIME_NETWORKMODEL_CONFIG", None)
        else:
            os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = env_conf
    par = pd.read_csv(tmp_path / "petab" / "parameters.tsv", sep="\t").set_index("parameterName")
    for n in sig_names:
        assert par.loc[n, "objectivePriorType"] == "parameterScaleNormal" and par.loc[n, "estimate"] == 1
    rb = load_problem(out)
    lo, hi = rb.noise.bounds_physical()
    np.testing.assert_allclose(par.loc[sig_names, "lowerBound"], lo, rtol=1e-12)
    np.testing.assert_allclose(par.loc[sig_names, "upperBound"], hi, rtol=1e-12)


def test_a_moved_run_is_profiled_in_place_and_a_changed_fit_record_fails_the_rebuild(tmp_path, monkeypatch):
    from phoskintime.networkmodel.analysis import milestone_profiles
    from phoskintime.networkmodel.fit.problem import ModelSpecError, load_problem

    out, conf, rc = run_networkmodel(tmp_path / "orig")
    assert rc == 0, (tmp_path / "orig" / "run.log").read_text()[-4000:]
    moved = tmp_path / "moved"
    shutil.copytree(out, moved)
    shutil.rmtree(out)  # the original is gone: nothing may be read from or written to it
    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", str(conf))
    assert milestone_profiles.main(["--runs", str(moved), "--out", str(tmp_path / "ms"), "--indices", "0"]) == 0
    # P6: the profiles go to the output folder; the finished run is not changed
    assert (tmp_path / "ms" / "moved" / "profiles" / "profile_reference.json").is_file() and not out.exists()
    assert not (moved / "profiles").exists() and not (moved / "profile_workers").exists()
    tab = pd.read_csv(tmp_path / "ms" / "moved_labels.csv")
    assert bool(tab["rebuild_ok"].iloc[0])
    rec = json.loads((moved / "model_spec" / "fit.json").read_text())
    rec["data_term"] *= 1.0 + 1e-6
    (moved / "model_spec" / "fit.json").write_text(json.dumps(rec))
    with pytest.raises(ModelSpecError, match="Rebuild check failed"):
        load_problem(moved, prior_off=True)
