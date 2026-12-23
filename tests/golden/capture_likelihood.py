"""Golden record of the observation model ``log_fc_gaussian`` of each shipped family (no-hardcoding run, phase 2).

``tests/golden/capture.py`` and ``tests/golden/capture_exports.py`` record the default observation model
(``linear_fc_mse``). This module records the other one, ``log_fc_gaussian`` with the likelihood priors
(``configs/priors_likelihood.toml``), so that phase 2 (layers, normalisation, noise models) cannot change it unnoticed:

- ``likelihood.json`` per family and ``noise_sigma`` ("estimated", "fixed"): objective, data term, prior term and
  breakdown at θ_start and at the second fixed θ (``capture._second_theta``), the parameter names, and every file of
  the PEtab v1 export at θ_start (linear and log parameters, as ``capture_exports`` writes them).

The record was captured at the head of phase 2 (``nh/phase2`` at d3cc50b), before phase 2 changed the observation
code. ``tests/test_golden_likelihood.py`` compares a fresh capture bit-identically; regenerate only for an
owner-approved change: ``python -m tests.golden.capture_likelihood``.

Synthetic inputs only (``phoskintime.networkmodel.run.example``); no real data.
"""
from __future__ import annotations

from phoskintime.networkmodel.run.example import example_config_text
import argparse
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tests.golden.capture import FAMILIES, ROOT, _floats, _second_theta
from tests.golden.capture_exports import _files

OUT = ROOT / "tests" / "golden" / "likelihood"
SIGMA_MODES = ("estimated", "fixed")


def _config(tmp: Path, family: str, noise_sigma: str) -> Path:
    text = example_config_text()
    for key, value in (("default_model", family), ("observation_model", "log_fc_gaussian"),
                       ("noise_sigma", noise_sigma)):
        text, n = re.subn(rf'(?m)^{key}\s*=.*$', f'{key} = "{value}"', text, count=1)
        assert n == 1, key
    path = tmp / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _problem(run: Path, conf: Path):
    """The synthetic problem as ``capture._problem`` builds it, with the likelihood priors."""
    from phoskintime.networkmodel.fit import problem as pm
    from phoskintime.networkmodel.fit.posterior_objective import build_run_system, live_settings
    from phoskintime.networkmodel.run.example import write_inputs
    from phoskintime.networkmodel.run.runner import _record_effective_settings, initialize_run_contract, \
        parse_runtime_args

    p = write_inputs(run / "in")
    argv = ["--conf", str(conf), "--output-dir", str(run), "--cores", "1",
            "--initial-condition-policy", "data",  # the records predate N18's per_layer default (v0.7.2's start)
            *[x for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt")
              for x in (f"--{k.replace('_', '-')}", str(p[k]))]]
    args, _ = parse_runtime_args(argv)
    args.prior_file = str(ROOT / "configs" / "priors_likelihood.toml")
    args = initialize_run_contract(args)
    log = logging.getLogger("golden")
    net = build_run_system(args, {}, live_settings(args), log=log)
    prob = pm.build_problem(net, live_settings(args), lambdas={"protein": args.lambda_protein, "rna": args.lambda_rna,
                                                               "phospho": args.lambda_phospho,
                                                               "prior": args.lambda_prior},
                            optimizer="sbmlsim least_squares", max_iter=0, seed=args.seed, log=log)
    args.baseline_times = dict(net.sys.baseline_times)
    _record_effective_settings(args, prob.custom_bounds, prob.slices, prob.lower, prob.upper, net.weight_cfg)
    pm.fit_prior(prob, args, output_dir=run, log=log)
    return prob


def capture(family: str, noise_sigma: str, out: Path) -> None:
    from phoskintime.networkmodel.exchange.petab import export_problem
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pkt_golden_lik_") as tmp:
        run = Path(tmp) / "run"
        prob = _problem(run, Path(os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"]))
        assert prob.observation_model == "log_fc_gaussian", prob.observation_model
        eff = load_run_settings(run)
        theta = np.asarray(prob.theta_start, float)
        th2 = _second_theta(prob)
        rec = {"parameter_names": list(prob.parameter_names), "theta_start": _floats(theta), "theta_2": _floats(th2),
               "at_theta_start": prob.terms(theta), "at_theta_2": prob.terms(th2), "petab": {}}
        for name, log in (("linear", False), ("log", True)):
            folder = Path(tmp) / f"petab_{name}"
            export_problem(prob, theta, folder, eff=eff, label="golden", log_parameters=log)
            rec["petab"][name] = _files(folder, tmp)
    (out / f"likelihood_{noise_sigma}.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=float)
                                                        + "\n", encoding="utf-8")


def run_family(family: str, noise_sigma: str, out: Path, *, timeout: int = 1800) -> None:
    """Capture ``family`` under ``noise_sigma`` in a fresh process (the family is fixed per process)."""
    with tempfile.TemporaryDirectory(prefix="pkt_golden_cfg_") as tmp:
        env = dict(os.environ, PHOSKINTIME_NETWORKMODEL_CONFIG=str(_config(Path(tmp), family, noise_sigma)))
        res = subprocess.run([sys.executable, "-m", "tests.golden.capture_likelihood", "--family", family,
                              "--noise-sigma", noise_sigma, "--out", str(out), "--in-process"], cwd=ROOT, env=env,
                             capture_output=True, text=True, timeout=timeout)
    if res.returncode:
        raise RuntimeError(f"likelihood capture of {family}/{noise_sigma} failed:\n{res.stdout[-3000:]}\n"
                           f"{res.stderr[-6000:]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=FAMILIES, action="append")
    ap.add_argument("--noise-sigma", choices=SIGMA_MODES, action="append")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    fams = a.family or list(FAMILIES)
    modes = a.noise_sigma or list(SIGMA_MODES)
    if a.in_process:
        assert len(fams) == 1 and len(modes) == 1
        capture(fams[0], modes[0], a.out)
        return 0
    for fam in fams:
        for mode in modes:
            run_family(fam, mode, a.out / fam)
            print(f"captured {fam}/{mode} -> {a.out / fam}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
