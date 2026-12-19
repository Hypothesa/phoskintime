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


def _curve(t, amp, tau, base):
    t = np.asarray(t, float)
    return base * (1.0 + amp * (t / tau) * np.exp(1.0 - t / tau))


def write_network(folder: Path, n_proteins: int, seed: int = 0) -> dict[str, Path]:
    """Write a synthetic input set of ``n_proteins`` proteins (see the module docstring)."""
    from phoskintime.networkmodel.run.example import PROTEIN_TIMES, RNA_TIMES

    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    genes = [f"P{i:03d}" for i in range(1, n_proteins + 1)]
    kinases = genes[: max(2, n_proteins // 5)]
    tfs = genes[-max(1, n_proteins // 10):]
    sites = {g: [f"S_{10 * j + int(rng.integers(1, 9))}" for j in range(int(rng.integers(1, 5)))] for g in genes}
    kin_rows, alpha_rows = [], []
    for g in genes:
        for s in sites[g]:
            pool = [k for k in kinases if k != g]
            ks = sorted(rng.choice(pool, size=min(len(pool), int(rng.integers(1, 4))), replace=False))
            kin_rows.append({"GeneID": g, "Psite": s, "Kinase": "{" + ", ".join(ks) + "}"})
            w = rng.dirichlet(np.ones(len(ks)))
            alpha_rows += [{"Gene": g, "Psite": s, "Kinase": k, "Alpha": float(a)} for k, a in zip(ks, w)]
    beta_rows = []
    for k in kinases:
        own = sites[k]
        w = rng.dirichlet(np.ones(len(own) + 1))
        beta_rows.append({"Kinase": k, "Psite": None, "Beta": float(w[0])})
        beta_rows += [{"Kinase": k, "Psite": s, "Beta": float(b)} for s, b in zip(own, w[1:])]
    tf_rows = []
    for t in tfs:
        targets = rng.choice([g for g in genes if g != t], size=int(rng.integers(5, 16)), replace=False)
        tf_rows += [{"Source": t, "Target": str(g)} for g in targets]
    tf_df = pd.DataFrame(tf_rows)
    tf_alpha = []
    for g, grp in tf_df.groupby("Target"):
        w = rng.dirichlet(np.ones(len(grp)))
        tf_alpha += [{"mRNA": g, "TF": s, "Value": float(v)} for s, v in zip(grp["Source"], w)]
    tf_beta = []
    for t in tfs:
        w = rng.dirichlet(np.ones(len(sites[t]) + 1))
        tf_beta.append({"TF": t, "PSite": None, "Value": float(w[0])})
        tf_beta += [{"TF": t, "PSite": s, "Value": float(b)} for s, b in zip(sites[t], w[1:])]
    ms_rows, rna_rows = [], []
    for g in genes:
        for s in ["", *sites[g]]:
            v = _curve(PROTEIN_TIMES, float(rng.uniform(-0.4, 1.5)), float(rng.choice([2, 4, 8, 16, 30, 60, 120])),
                       2.0)
            ms_rows.append({"GeneID": g, "Psite": s, **{f"x{i + 1}": x for i, x in enumerate(v)}})
        v = _curve(RNA_TIMES, float(rng.uniform(-0.3, 1.0)), float(rng.choice([15, 30, 60, 120, 240])), 3.0)
        rna_rows.append({"GeneID": g, **{f"x{i + 1}": x for i, x in enumerate(v)}})
    paths = {"kinase_net": folder / "kinase_net.csv", "tf_net": folder / "tf_net.csv", "ms": folder / "ms.csv",
             "rna": folder / "rna.csv", "kinopt": folder / "kinopt_results.xlsx",
             "tfopt": folder / "tfopt_results.xlsx"}
    pd.DataFrame(kin_rows).to_csv(paths["kinase_net"], index=False)
    tf_df.to_csv(paths["tf_net"], index=False)
    pd.DataFrame(ms_rows).to_csv(paths["ms"], index=False)
    pd.DataFrame(rna_rows).to_csv(paths["rna"], index=False)
    sheets = {"kinopt": {"Alpha Values": pd.DataFrame(alpha_rows), "Beta Values": pd.DataFrame(beta_rows),
                         "Estimated": pd.DataFrame({"Gene": [], "Psite": []})},
              "tfopt": {"Alpha Values": pd.DataFrame(tf_alpha), "Beta Values": pd.DataFrame(tf_beta),
                        "Estimated": pd.DataFrame({"mRNA": []})}}
    for key, book in sheets.items():
        with pd.ExcelWriter(paths[key]) as writer:
            for name, df in book.items():
                df.to_excel(writer, sheet_name=name, index=False)
    return paths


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
