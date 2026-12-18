"""phoskintime.networkmodel.fit.objective_np (PhosKinTime's objective on the SBML model, without JAX) equals the JAX objective it
replaces (PHASE_FINAL_ADD6 A: "replace and reorient when the numbers are checked").

The trajectories come from two integrators at the run's rtol 1e-8, so the objectives agree within integration error
(measured on the synthetic runs: 2e-8 to 1.3e-7 relative); the prior terms are the same formulas and agree to
rounding. Runs the runner (minutes), so it runs only with PHOSKINTIME_E2E=1.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.synthetic_network import ROOT, run_networkmodel

pytestmark = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                                reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")

_CHECK = r"""
import json, sys
from pathlib import Path
import numpy as np
from phoskintime.networkmodel.model import parameterisation as P
run = Path(sys.argv[1]); P.set_mode_from_run(run)
from phoskintime.networkmodel.fit.problem import load_problem
from phoskintime.networkmodel.fit.objective_np import Objective
pb = load_problem(run, check=False)
lo, hi = np.asarray(pb.lower, float), np.asarray(pb.upper, float)
rng = np.random.default_rng(1)
pts = [np.asarray(pb.theta_hat, float), np.asarray(pb.theta_start, float)] + \
      [lo + (hi - lo) * rng.uniform(0.2, 0.8, lo.size) for _ in range(2)]
out = {"rel": [], "prior": []}
for off in (False, True):
    ob = Objective(pb, prior_off=off)
    for th in pts:
        n = ob.terms(th)
        if off:
            a = pb.value(th, prior_off=True)
        else:
            j = pb.terms(th); a = j["objective"]
            out["prior"].append(abs(j["prior_term"] - n["prior_term"]) / max(1.0, abs(j["prior_term"])))
        out["rel"].append(abs(a - n["objective"]) / max(1.0, abs(a)))
print(json.dumps({k: max(v) for k, v in out.items()}))
"""


def _compare(out: Path, conf: Path) -> dict:
    import json

    done = subprocess.run([sys.executable, "-c", _CHECK, str(out)], capture_output=True, text=True, timeout=3000,
                          env={**os.environ, "PYTHONPATH": str(ROOT), "PHOSKINTIME_NETWORKMODEL_CONFIG": str(conf)})
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


SMOOTHING = ["--weight-smoothing-estimate", "true", "--weight-smoothing-kin", "0.3", "--weight-smoothing-tf", "0.2"]


def pooled_priors(folder, pooling: str, source: str = "priors_lognormal.toml"):
    """The repository's priors file with the D_i group pooled (``pooling = "<pooling>"``)."""
    text = (ROOT / "configs" / source).read_text(encoding="utf-8")
    head = "[group.D_i]\n"
    assert text.count(head) == 1
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"priors_{pooling}.toml"
    path.write_text(text.replace(head, head + f'pooling = "{pooling}"\n'), encoding="utf-8")
    return path


@pytest.mark.parametrize("case", ["linear", "log", "smoothing", "steady_state", "fixed_tau"])
def test_the_numpy_objective_equals_the_jax_objective(tmp_path, case):
    """``smoothing``: weight_smoothing_estimate, λ_kin and λ_tf fitted (SBML parameters in the rate laws);
    ``steady_state``: initial_condition_policy steady_state_all (roadrunner's rest point under the drive held at t0,
    accepted with PhosKinTime's rule, against the JAX Newton solve); ``fixed_tau``: pooling fixed_tau of D_i (the pooled
    penalty term with mu on the tail of θ)."""
    log = ["--observation-model", "log_fc_gaussian", "--prior-file", str(ROOT / "configs" / "priors_likelihood.toml")]
    flags = {"linear": [], "smoothing": SMOOTHING, "log": log,
             "steady_state": ["--initial-condition-policy", "steady_state_all"],
             "fixed_tau": ["--prior-file", str(pooled_priors(tmp_path / "priors", "fixed_tau"))]}[case]
    out, conf, rc = run_networkmodel(tmp_path, flags=flags)
    assert rc == 0, (tmp_path / "run.log").read_text()[-3000:]
    r = _compare(out, conf)
    assert r["rel"] <= 1e-6, r
    assert r["prior"] <= 1e-12, r
