"""Verification (slow, not in default CI): the data-only profile intervals of the walk with restarts against pyPESTO's
profiles with AMICI on the run's PEtab export without priors (KNOWN_ISSUES V44; owner decision 2026-12-03).

Needs the verification environment (AMICI, pyPESTO, fides): PHOSKINTIME_VERIFY=1 pixi run -e amici pytest
tests/test_profiles_pypesto.py. Synthetic run; takes tens of minutes.
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
#: relative agreement of an interval end both tools assess
AGREEMENT = 1.15

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(os.environ.get("PHOSKINTIME_VERIFY") != "1",
                                 reason="verification against pyPESTO/AMICI: set PHOSKINTIME_VERIFY=1 (amici env)")]


def test_profile_intervals_agree_with_pypesto(tmp_path, monkeypatch):
    pytest.importorskip("amici")
    pytest.importorskip("pypesto")
    from phoskintime.networkmodel.exchange.petab import export
    from phoskintime.networkmodel.analysis.milestone_profiles import report
    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import run_profiles
    from tests.synthetic_network import run_networkmodel

    out, conf, rc = run_networkmodel(tmp_path / "run", flags=["--seed", "3", "--observation-model",
                                                             "log_fc_gaussian", "--prior-file",
                                                             str(ROOT / "configs" / "priors_likelihood.toml")])
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-3000:]
    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", str(conf))
    names = ["c_k[K1]", "A_i[A]", "D_i[B]"]
    from phoskintime.networkmodel.fit.problem import read_spec

    indices = [list(read_spec(out)["parameter_names"]).index(n) for n in names]
    res = run_profiles(out, indices, out_dir=tmp_path / "walk")
    table = report(out, res["summary"], res["reference"], res["refinement"])["table"]
    labels = tmp_path / "labels.csv"
    table.to_csv(labels, index=False)
    export(out, tmp_path / "petab", overwrite=True)
    data_only = tmp_path / "petab_dataonly"
    shutil.copytree(tmp_path / "petab", data_only)
    par = pd.read_csv(data_only / "parameters.tsv", sep="\t", dtype=str)
    par.drop(columns=[c for c in ("objectivePriorType", "objectivePriorParameters") if c in par]).to_csv(
        data_only / "parameters.tsv", sep="\t", index=False)
    proc = subprocess.run([sys.executable, str(ROOT / "validation/petab/compare_amici.py"), "--problem",
                           str(data_only / "problem.yaml"), "--starts", "20", "--profile-parameters",
                           ",".join(names), "--labels", str(labels)], cwd=ROOT, capture_output=True, text=True,
                          timeout=3600)
    comparison = data_only / "amici_comparison.json"
    assert comparison.is_file(), proc.stderr[-4000:]
    profiles = json.loads(comparison.read_text())["profiles"]
    apart = {}
    for name, e in profiles.items():
        for end, (mine, theirs) in enumerate(zip(e["phoskintime_interval"], e["pypesto_interval"])):
            if math.isfinite(mine) and abs(math.log(mine / theirs)) > math.log(AGREEMENT):
                apart[(name, "lower" if end == 0 else "upper")] = (mine, theirs)
    assert profiles and not apart, apart
