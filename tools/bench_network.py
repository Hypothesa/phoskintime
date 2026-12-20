"""Benchmark the network model on a synthetic network of a chosen size (no measurements, no data/ folder).

    pixi run python tools/bench_network.py --label baseline [--proteins 100] [--model distributive]

The network is invented (seeded): ``--proteins`` proteins with 1-4 sites each, a fifth of them kinases (1-3 kinases
per site), a tenth of them TFs (5-15 targets each), smooth curves as data on the example's time points, and
KinOpt/TFOpt workbooks of normalised weights. It is a size test, never a result.

Timed, each in this process:

- ``build``: `phoskintime.networkmodel.run.api.problem` (network, System, SBML, problem, prior);
- ``objective_first``: the first objective value at θ_start (includes compiling the SBML model in roadrunner);
- ``objective``: the median of five further values;
- ``jacobian``: the central-difference Jacobian of the standardised observables with respect to every free
  parameter (`uncertainty.sensitivity_matrix.central_jacobian`), i.e. 2 x n_free simulations: the cost of one
  sensitivity matrix, and the dominant cost of one finite-difference least-squares iteration.

A fit start is not timed here: a fit needs a run folder's settings, and runs are the e2e tests' job.

Writes ``benchmarks/<label>-<model>-<proteins>.json`` (sizes, times, versions, git revision) and prints it.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks"


def _generator():
    """``tests/synthetic_network.py`` of this checkout, loaded by its path: the one generator of the bench tool and the
    tests. By path, because a "before" run puts another checkout's library (and its ``tests`` package) first."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pkt_bench_synthetic_network", ROOT / "tests" / "synthetic_network.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_network(folder: Path, n_proteins: int, seed: int = 0) -> dict[str, Path]:
    """Write a synthetic input set of ``n_proteins`` proteins (``tests.synthetic_network.write_network``)."""
    return _generator().write_network(folder, n_proteins, seed)


def write_config(folder: Path, paths: dict, model: str) -> Path:
    from phoskintime.config_loader import shipped_file
    from phoskintime.networkmodel.run.example import config_text

    shutil.copyfile(shipped_file("priors_lognormal.toml"), folder / "priors_lognormal.toml")
    settings = {**{k: paths[k] for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt")},
                "output_dir": folder / "results", "n_starts": 1, "cores": 1, "profile_likelihood": False,
                "prior_file": "priors_lognormal.toml", "default_model": model}
    conf = folder / "config.toml"
    conf.write_text(config_text(shipped_file("config.toml").read_text(encoding="utf-8"), settings), encoding="utf-8")
    return conf


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="Name of the measurement (e.g. phase0-before).")
    ap.add_argument("--proteins", type=int, default=100)
    ap.add_argument("--model", default="distributive")
    ap.add_argument("--seed", type=int, default=0, help="Seed of the invented network and curves.")
    ap.add_argument("--no-jacobian", action="store_true")
    args = ap.parse_args(argv)

    load0 = list(os.getloadavg())  # 1, 5, 15 min: timings under load are not comparable with idle ones
    work = Path(tempfile.mkdtemp(prefix="pkt-bench-"))
    paths = write_network(work / "data", args.proteins, args.seed)
    conf = write_config(work, paths, args.model)
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    from phoskintime.networkmodel.run import api

    times: dict[str, float] = {}
    t0 = time.perf_counter()
    prob = api.problem(str(conf), [], work_dir=work / "work")
    times["build"] = time.perf_counter() - t0
    theta = np.asarray(prob.theta_start, float)
    t0 = time.perf_counter()
    first = prob.value(theta)
    times["objective_first"] = time.perf_counter() - t0
    reps = []
    for _ in range(5):
        t0 = time.perf_counter()
        prob.value(theta)
        reps.append(time.perf_counter() - t0)
    times["objective"] = statistics.median(reps)
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import central_jacobian, observable_function

    f, free, rows, _table, _log = observable_function(prob)
    sigma = {m: 1.0 for m in rows}

    def fun(raw):
        return f(raw, sigma)

    n_obs = int(np.asarray(fun(theta)).size)
    free = np.asarray(free, bool)
    if not args.no_jacobian:
        t0 = time.perf_counter()
        jac = central_jacobian(fun, theta, free)
        times["jacobian"] = time.perf_counter() - t0
        assert np.all(np.isfinite(jac)), "non-finite Jacobian"
    sys_ = prob.sys
    rec = {
        "label": args.label, "git": _git_rev(), "model": args.model, "proteins": args.proteins, "seed": args.seed,
        "sizes": {"theta": int(theta.size), "theta_model": int(prob.n_model), "theta_free": int(free.sum()),
                  "observables": n_obs, "states": int(prob.idx.state_dim), "sites": int(np.sum(prob.idx.n_sites)),
                  "kinases": len(prob.idx.kinases), "proteins": int(prob.idx.N)},
        "objective_at_start": float(first),
        "seconds": {k: round(v, 4) for k, v in times.items()},
        "machine": {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
                    "cpus": os.cpu_count(), "load_at_start": load0, "load_at_end": list(os.getloadavg())},
    }
    try:
        import roadrunner
        import sbmlsim

        rec["versions"] = {"roadrunner": roadrunner.__version__, "sbmlsim": sbmlsim.__version__}
    except ImportError:
        pass
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{args.label}-{args.model}-{args.proteins}.json"
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    return rec


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
