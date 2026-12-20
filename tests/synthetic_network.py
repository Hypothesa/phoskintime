"""End-to-end runner helpers on the synthetic example inputs (phoskintime.networkmodel.run.example; DECISIONS_S6 item 2).

Network:
- kinases K1 (also a protein with a site) and K2 (kinase only, measured protein);
- proteins with sites A (S_1, S_2), B (Y_4), K1 (T_3);
- TFs: A (a protein with sites, not an orphan) -> B; orphans T1 (mRNA and one own site, S_9), T2 (no data at all),
  T3 (protein data only).
- KinOpt: A S_2 has a vertex weight (K2 alpha 0). TFOpt: A's TF-level beta is negative, so B's TF row has a negative
  weight in networkmodel's reading (alpha x TF-level beta; .mx/reports/ALPHA_BETA_review.md).
"""
from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTEIN_TIMES = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
RNA_TIMES = [4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]


from phoskintime.networkmodel.run.example import write_inputs  # noqa: E402,F401  (the inputs live in the library: phoskintime example)


def write_config(path: Path, *, model: str = "distributive", n_starts: int = 2, profile: bool = False,
                 profile_indices: str = "0", extra: dict | None = None,
                 settings: dict | None = None) -> Path:
    """config.toml with small run settings (only the values below change; every other value is the repository's).
    ``settings``: further keys of the file set to the given TOML literals (the key must exist in config.toml)."""
    text = (ROOT / "configs" / "config.toml").read_text(encoding="utf-8")

    def _set(key, value, text):
        new, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text, count=1)
        assert n == 1, key
        return new

    text = _set("n_starts", n_starts, text)
    text = _set("profile_likelihood", "true" if profile else "false", text)
    text = _set("profile_indices", f'"{profile_indices}"', text)
    text = _set("default_model", f'"{model}"', text)
    text = _set("prior_file", f'"{(ROOT / "configs" / "priors_lognormal.toml").as_posix()}"', text)
    for key, value in (settings or {}).items():
        text = _set(key, value, text)
    if extra:
        lines = "".join(f"{k} = {v!r}\n".replace("'", '"') for k, v in extra.items())
        text = text.replace("[networkmodel]\n", "[networkmodel]\n" + lines, 1)
    path.write_text(text, encoding="utf-8")
    return path


def run_networkmodel(folder: Path, *, flags=(), model: str = "distributive", flat_kinases: bool = False,
                     until_payload: bool = False, timeout: int = 3000, cores: int = 1, profile: bool = False,
                     settings: dict | None = None,
                     rerun: bool = False, inputs: dict | None = None):
    """Run the networkmodel runner on the synthetic inputs in a fresh process; returns (output dir, config path,
    return code). Small settings: 2 starts.

    ``until_payload``: profiles on (parameter 0), and the run is stopped once it has written its model specification
    (model_spec/ with theta_hat.npy and fit.json, written after the fit and before the profile workers start); profile
    refits take minutes per grid point. The fit's outputs written up to then: network_*.csv, observations_scaled/, optimization/,
    metadata.json (regulators, effective_settings).

    The fit runs in sbmlsim (phoskintime.networkmodel.fit.fit_sbmlsim); ``cores`` > 1 runs its repeats in parallel;
    ``profile`` runs the profiles of parameter 0 to the end; ``settings``: further
    config.toml values (``write_config``). ``rerun``: run the same command again on the inputs and configuration
    already in ``folder`` (not rewritten: their bytes, which the model specification records, stay the same; the log
    goes to run_rerun.log). ``inputs``: the input files to run on ({kinase_net, tf_net, ms, rna, kinopt, tfopt}: paths,
    e.g. the two-condition set of tests/test_multicondition.py) instead of the synthetic example's."""
    import os
    import signal
    import subprocess
    import sys
    import time

    if rerun:
        names = {"kinase_net": "kinase_net.csv", "tf_net": "tf_net.csv", "ms": "ms.csv", "rna": "rna.csv",
                 "kinopt": "kinopt_results.xlsx", "tfopt": "tfopt_results.xlsx"}
        p = {k: folder / "in" / v for k, v in names.items()}
        conf = folder / "config.toml"
    else:
        p = dict(inputs) if inputs is not None else write_inputs(folder / "in", flat_kinases=flat_kinases)
        conf = write_config(folder / "config.toml", model=model, profile=until_payload or profile,
                            settings=settings)
    out = folder / "out"
    cmd = [sys.executable, "-m", "phoskintime.networkmodel.run.runner", "--conf", str(conf), "--kinase-net", str(p["kinase_net"]),
           "--tf-net", str(p["tf_net"]), "--ms", str(p["ms"]), "--rna", str(p["rna"]),
           "--kinopt", str(p["kinopt"]), "--tfopt", str(p["tfopt"]), "--output-dir", str(out), "--cores", str(cores),
           *flags]
    env = dict(os.environ, MPLBACKEND="Agg")
    log = open(folder / ("run_rerun.log" if rerun else "run.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    try:
        while proc.poll() is None:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"runner did not finish in {timeout} s")
            if until_payload and (out / "profile_workers").is_dir():  # payload complete; profile workers started
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
                return out, conf, 0
            time.sleep(2)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    return out, conf, proc.returncode


REBUILD_SCRIPT = r'''
import json, sys
import numpy as np
from phoskintime.networkmodel.fit.problem import load_problem

rebuilt = load_problem(sys.argv[1])  # checks the objective at theta-hat against model_spec/fit.json (P2)
problem = rebuilt  # the Problem carries sys, loss_data and the objective (value) since the JAX removal
s = problem.sys
drive = getattr(s, "tf_drive", None)
ld = problem.loss_data
json.dump({
    "proteins": list(s.idx.proteins), "kinases": list(s.idx.kinases),
    "W": np.asarray(s.W_global.toarray()).tolist(), "tf_mat": np.asarray(s.tf_mat.toarray()).tolist(),
    "sites": [[str(x) for x in row] for row in s.idx.sites],
    "tf_drive": None if drive is None else {"names": list(drive.names), "grid": np.asarray(drive.grid).tolist(),
                                            "values": np.asarray(drive.values).tolist()},
    "ic_policy": str(getattr(s, "ic_policy", "data")),
    "n_obs": {m: int(len(ld.get(f"obs_{k}", []))) for m, k in (("protein", "prot"), ("rna", "rna"), ("phospho", "pho"))},
    "objective_at_theta0": float(rebuilt.value(rebuilt.theta_hat)),
}, open(sys.argv[2], "w"))
'''


def rebuild(out: Path, conf: Path, dest: Path, timeout: int = 1800) -> dict:
    """Rebuild the run's problem the way profile/posterior workers do (phoskintime.networkmodel.fit.problem.load_problem) and dump
    its network."""
    import json
    import os
    import subprocess
    import sys

    env = dict(os.environ, PHOSKINTIME_NETWORKMODEL_CONFIG=str(conf), MPLBACKEND="Agg")
    proc = subprocess.run([sys.executable, "-c", REBUILD_SCRIPT, str(out), str(dest / "rebuild.json")], cwd=ROOT,
                          env=env, capture_output=True, text=True, timeout=timeout)
    (dest / "rebuild.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((dest / "rebuild.json").read_text())
