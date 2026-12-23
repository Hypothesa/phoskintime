"""The runner's main fit with SciPy's least squares (fit_engine "scipy", phoskintime.networkmodel.fit.fit_scipy; #109).

On the synthetic network (tests/synthetic_network):

- the run finishes; metadata.json["multistart"] records engine scipy and every start; the starts are sbmlsim runs in
  optimization/scipy_runs and start k begins at sbmlsim's start k;
- optimization/multistart_summary.csv holds PhosKinTime's objective, and scipy's cost differs from it by one constant;
- the best objective is no worse than the sbmlsim engine's (the same problem, Jacobian, starts and tolerances);
- a rerun into the same folder takes every start from optimization/scipy_runs (resumable).

Runs the runner (minutes), so it runs only with PHOSKINTIME_E2E=1.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from tests.synthetic_network import run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")


def _run(folder, engine, rerun=False):
    return run_networkmodel(folder, cores=4, settings={"n_starts": "4", "fit_engine": f'"{engine}"'},
                            flags=["--seed", "3"], rerun=rerun)


def test_the_runner_fits_with_scipy_as_sbmlsim_does_and_resumes(tmp_path):
    from sbmlsim.fit.result import OptimizationResult

    out, _conf, rc = _run(tmp_path / "scipy", "scipy")
    assert rc == 0, (tmp_path / "scipy" / "run.log").read_text()[-3000:]
    meta = json.loads((out / "metadata.json").read_text())
    ms = meta["multistart"]
    assert ms["engine"] == "scipy" and ms["status"] == "complete" and len(ms["starts"]) == 4
    assert ms["completed"] >= 1 and ms["resumed"] == 0 and ms["versions"]["scipy"]
    assert meta["effective_settings"]["fit_engine"] == "scipy"

    s = pd.read_csv(out / "optimization" / "multistart_summary.csv")
    ok = s[s["success"]]
    offset = (ok["scipy_cost"] - ok["final_objective"]).to_numpy()
    assert np.ptp(offset) <= 1e-5 * max(1.0, float(np.abs(offset).max())), offset

    ref, _conf, rc = _run(tmp_path / "sbmlsim", "sbmlsim")
    assert rc == 0, (tmp_path / "sbmlsim" / "run.log").read_text()[-3000:]
    fits = {e: OptimizationResult.from_directory(d / "optimization" / f"{e}_runs").df_fits.sort_values("run")
            for e, d in (("scipy", out), ("sbmlsim", ref))}
    x0 = {e: np.vstack(f["x0"].to_numpy()) for e, f in fits.items()}
    assert np.allclose(x0["scipy"], x0["sbmlsim"], rtol=1e-12, atol=0)  # start k is the same point
    best = {e: json.loads((d / "model_spec" / "fit.json").read_text())["objective"]
            for e, d in (("scipy", out), ("sbmlsim", ref))}
    # no worse than sbmlsim from the same starts (on this network, sbmlsim's start 1 uses up its evaluation budget on
    # the way to the lower optimum that scipy reaches from starts 0 and 1)
    assert best["scipy"] <= best["sbmlsim"] * (1 + 1e-6), best

    out2, _, rc2 = _run(tmp_path / "scipy", "scipy", rerun=True)
    assert rc2 == 0, (tmp_path / "scipy" / "run_rerun.log").read_text()[-3000:]
    ms2 = json.loads((out2 / "metadata.json").read_text())["multistart"]
    assert ms2["resumed"] == 4 and ms2["best_start_id"] == ms["best_start_id"]
