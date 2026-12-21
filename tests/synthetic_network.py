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

from phoskintime.networkmodel.data.time_columns import parse_time_header  # time columns (N37)
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROTEIN_TIMES = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
RNA_TIMES = [4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]


from phoskintime.networkmodel.data.time_columns import format_time  # noqa: E402  (time columns named by the time, N37)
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


# --- The sized network of the benchmark (tools/bench_network.py) and of tests/test_synthetic_network_shape.py --------
#
# An invented, seeded network of a chosen shape: a size test, never a result. Its knobs:
#
# - ``n_proteins`` model proteins P001.. (each with protein, phospho and mRNA data);
# - ``sites_per_protein`` (lo, hi): sites per protein, drawn uniformly (inclusive);
# - ``n_kinases``: the first proteins are also kinases (default max(2, n_proteins // 5));
# - ``kinase_only``: further kinases K001.. that are no model protein (no states, no own rates): graph nodes with a
#   kinase gain c_k and protein data for their drive;
# - ``kinases_per_site`` (lo, hi): kinases of a site, drawn uniformly (inclusive) from the kinases but the site's own
#   protein;
# - ``n_tfs``: the last proteins are TFs (default max(1, n_proteins // 10)), each with ``targets_per_tf`` (lo, hi)
#   targets among the other proteins;
# - ``protein_times``, ``rna_times``: the time points of the data (default the example's, 14 and 9; also the
#   default of configs/config.toml). A config for other time points: ``write_network_config``.
#
# The input format has no replicates: one row per observable (a duplicated observation key is an error,
# data.dataset rule duplicate_observation_key), so the data grow with the series and the time points only.
#
# With the defaults the files are byte-identical to those of the first bench tool (phase 0, 2125020), so the earlier
# benchmarks/*.json stay comparable.

def _curve(t, amp, tau, base):
    t = np.asarray(t, float)
    return base * (1.0 + amp * (t / tau) * np.exp(1.0 - t / tau))


def _draw(rng, bounds) -> int:
    """An integer uniform in ``bounds`` = (lo, hi), both included."""
    lo, hi = int(bounds[0]), int(bounds[1])
    if hi < lo or lo < 0:
        raise ValueError(f"bad range {bounds!r}: need 0 <= lo <= hi")
    return int(rng.integers(lo, hi + 1))


def write_network(folder: Path, n_proteins: int, seed: int = 0, *, sites_per_protein=(1, 4),
                  n_kinases: int | None = None, kinase_only: int = 0, kinases_per_site=(1, 3),
                  n_tfs: int | None = None, targets_per_tf=(5, 15), protein_times=None,
                  rna_times=None) -> dict[str, Path]:
    """Write a synthetic input set of a chosen shape (the knobs: see the comment above).

    Args:
        folder (Path): Where the files go (created).
        n_proteins (int): Model proteins.
        seed (int): Seed of the network, the KinOpt/TFOpt weights and the curves.
        sites_per_protein (tuple): (lo, hi) sites per protein.
        n_kinases (int | None): Proteins that are also kinases (default max(2, n_proteins // 5)).
        kinase_only (int): Kinases that are no model protein.
        kinases_per_site (tuple): (lo, hi) kinases per site.
        n_tfs (int | None): Proteins that are TFs (default max(1, n_proteins // 10)).
        targets_per_tf (tuple): (lo, hi) targets per TF.
        protein_times (list | None): Time points of the protein and phospho data (default ``PROTEIN_TIMES``).
        rna_times (list | None): Time points of the mRNA data (default ``RNA_TIMES``).

    Returns:
        dict[str, Path]: kinase_net, tf_net, ms, rna, kinopt, tfopt.
    """
    t_prot = list(PROTEIN_TIMES if protein_times is None else protein_times)
    t_rna = list(RNA_TIMES if rna_times is None else rna_times)
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    genes = [f"P{i:03d}" for i in range(1, n_proteins + 1)]
    kinases = genes[: max(2, n_proteins // 5) if n_kinases is None else int(n_kinases)]
    only = [f"K{i:03d}" for i in range(1, int(kinase_only) + 1)]
    kinases += only
    n_tf = max(1, n_proteins // 10) if n_tfs is None else int(n_tfs)
    tfs = genes[-n_tf:] if n_tf > 0 else []
    sites = {g: [f"S_{10 * j + int(rng.integers(1, 9))}" for j in range(_draw(rng, sites_per_protein))]
             for g in genes}
    sites.update({k: [] for k in only})  # kinase-only nodes: no sites
    kin_rows, alpha_rows = [], []
    for g in genes:
        for s in sites[g]:
            pool = [k for k in kinases if k != g]
            ks = sorted(rng.choice(pool, size=min(len(pool), _draw(rng, kinases_per_site)), replace=False))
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
        pool = [g for g in genes if g != t]
        targets = rng.choice(pool, size=min(len(pool), _draw(rng, targets_per_tf)), replace=False)
        tf_rows += [{"Source": t, "Target": str(g)} for g in targets]
    tf_df = pd.DataFrame(tf_rows, columns=["Source", "Target"])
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
            v = _curve(t_prot, float(rng.uniform(-0.4, 1.5)), float(rng.choice([2, 4, 8, 16, 30, 60, 120])), 2.0)
            ms_rows.append({"GeneID": g, "Psite": s, **{format_time(t): x for t, x in zip(t_prot, v)}})
        v = _curve(t_rna, float(rng.uniform(-0.3, 1.0)), float(rng.choice([15, 30, 60, 120, 240])), 3.0)
        rna_rows.append({"GeneID": g, **{format_time(t): x for t, x in zip(t_rna, v)}})
    for k in only:  # kinase-only nodes: protein data for their drive
        v = _curve(t_prot, float(rng.uniform(-0.4, 1.5)), float(rng.choice([2, 4, 8, 16, 30, 60, 120])), 2.0)
        ms_rows.append({"GeneID": k, "Psite": "", **{format_time(t): x for t, x in zip(t_prot, v)}})
    paths = {"kinase_net": folder / "kinase_net.csv", "tf_net": folder / "tf_net.csv", "ms": folder / "ms.csv",
             "rna": folder / "rna.csv", "kinopt": folder / "kinopt_results.xlsx",
             "tfopt": folder / "tfopt_results.xlsx"}
    pd.DataFrame(kin_rows, columns=["GeneID", "Psite", "Kinase"]).to_csv(paths["kinase_net"], index=False)
    tf_df.to_csv(paths["tf_net"], index=False)
    pd.DataFrame(ms_rows).to_csv(paths["ms"], index=False)
    pd.DataFrame(rna_rows).to_csv(paths["rna"], index=False)
    sheets = {"kinopt": {"Alpha Values": pd.DataFrame(alpha_rows, columns=["Gene", "Psite", "Kinase", "Alpha"]),
                         "Beta Values": pd.DataFrame(beta_rows, columns=["Kinase", "Psite", "Beta"]),
                         "Estimated": pd.DataFrame({"Gene": [], "Psite": []})},
              "tfopt": {"Alpha Values": pd.DataFrame(tf_alpha), "Beta Values": pd.DataFrame(tf_beta),
                        "Estimated": pd.DataFrame({"mRNA": []})}}
    for key, book in sheets.items():
        with pd.ExcelWriter(paths[key]) as writer:
            for name, df in book.items():
                df.to_excel(writer, sheet_name=name, index=False)
    return paths


def write_network_config(folder: Path, paths: dict, model: str = "distributive", *, protein_times=None,
                         rna_times=None, settings: dict | None = None) -> Path:
    """``folder/config.toml``: the shipped config.toml (``phoskintime.config_loader.shipped_file``, so it is the
    library's own on the path) with the inputs of ``paths``, ``output_dir`` folder/results, the shipped lognormal
    prior file (copied beside it), ``default_model`` and, if given, the time points of the data in
    ``[networkmodel.timepoints]`` (phospho_protein = protein). Every other value is the shipped one (n_starts, cores,
    fit_engine, fit_tolerance, the solver tolerances, ...). ``settings``: further keys set as ``config_text`` writes
    them (each must have a line in the file)."""
    import shutil

    from phoskintime.config_loader import shipped_file
    from phoskintime.networkmodel.run.example import config_text

    folder = Path(folder)
    shutil.copyfile(shipped_file("priors_lognormal.toml"), folder / "priors_lognormal.toml")
    values = {**{k: paths[k] for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt")},
              "output_dir": folder / "results", "prior_file": "priors_lognormal.toml", "default_model": model,
              **(settings or {})}
    text = config_text(shipped_file("config.toml").read_text(encoding="utf-8"), values)
    times = {"protein": protein_times, "phospho_protein": protein_times, "rna": rna_times}
    if any(v is not None for v in times.values()):
        head, sep, tail = text.partition("[networkmodel.timepoints]\n")
        assert sep, "config.toml has no [networkmodel.timepoints] table"
        body, nxt, rest = tail.partition("\n[")
        for key, value in times.items():
            if value is not None:
                body, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = [{', '.join(repr(float(x)) for x in value)}]",
                                  body, count=1)
                assert n == 1, key
        text = head + sep + body + nxt + rest
    conf = folder / "config.toml"
    conf.write_text(text, encoding="utf-8")
    return conf


def network_shape(paths: dict, problem=None) -> dict:
    """The shape of an input set (``write_network``'s or any other in its format), read from its files, and with
    ``problem`` (its ``fit.problem.Problem``) the model's sizes.

    Files: ``proteins`` (model proteins: kinase-net substrates, TFs and TF targets, as ``model.network.Index``),
    ``kinases`` (of them ``kinase_only``: no model protein), ``tfs``, ``sites``, ``kinase_edges`` (kinase-site
    pairs), ``tf_edges``, ``graph_nodes`` (proteins and kinases), ``proteins_plus_sites``, ``series`` (data rows per
    layer) and ``points`` (measured values per layer; the observed rows of the bundle's ``trajectories`` table),
    ``time_points`` per layer.

    Problem: ``theta`` (θ size), ``theta_model`` (without prior hyperparameters and noise), ``theta_free`` (not in
    ``fixed_mask``: the free parameters the fit estimates), ``theta_groups`` (group -> size), ``states`` (ODE state
    dimension) and ``observables`` (residual rows of the objective per layer: the points without the baseline
    time)."""
    kin = pd.read_csv(paths["kinase_net"], dtype=str, keep_default_na=False)
    tf = pd.read_csv(paths["tf_net"], dtype=str, keep_default_na=False)
    ms = pd.read_csv(paths["ms"], keep_default_na=False, dtype={"GeneID": str, "Psite": str})
    rna = pd.read_csv(paths["rna"], dtype={"GeneID": str})
    edges = [(g, s, k.strip()) for g, s, ks in kin[["GeneID", "Psite", "Kinase"]].itertuples(index=False)
             for k in ks.strip("{}").split(",") if k.strip()]
    kinases = sorted({k for _, _, k in edges})
    proteins = sorted(set(kin["GeneID"]) | set(tf.get("Source", [])) | set(tf.get("Target", [])))
    sites = sorted({(g, s) for g, s, _ in edges})
    xcols = [c for c in ms.columns if parse_time_header(c) is not None]
    rcols = [c for c in rna.columns if parse_time_header(c) is not None]
    is_site = ms["Psite"].astype(str).str.len() > 0
    in_model = ms["GeneID"].isin(proteins)
    vals = ms[xcols].apply(pd.to_numeric, errors="coerce")
    out = {
        "proteins": len(proteins), "kinases": len(kinases), "kinase_only": len(set(kinases) - set(proteins)),
        "tfs": int(tf["Source"].nunique()) if len(tf) else 0, "sites": len(sites), "kinase_edges": len(edges),
        "tf_edges": int(len(tf)), "graph_nodes": len(set(proteins) | set(kinases)),
        "proteins_plus_sites": len(proteins) + len(sites),
        "series": {"protein": int((~is_site & in_model).sum()), "phospho": int((is_site & in_model).sum()),
                   "rna": int(rna["GeneID"].isin(proteins).sum()), "kinase_drive": int((~is_site & ~in_model).sum())},
        "points": {"protein": int(vals[~is_site & in_model].notna().sum().sum()),
                   "phospho": int(vals[is_site & in_model].notna().sum().sum()),
                   "rna": int(rna.loc[rna["GeneID"].isin(proteins), rcols].notna().sum().sum()),
                   "kinase_drive": int(vals[~is_site & ~in_model].notna().sum().sum())},
        "time_points": {"protein": len(xcols), "rna": len(rcols)},
    }
    out["points"]["model"] = out["points"]["protein"] + out["points"]["phospho"] + out["points"]["rna"]
    if problem is not None:
        layout = getattr(problem, "layout", None)
        layout = layout if layout is not None else problem.slices  # v0.7.x: Problem.slices (a dict)
        groups = {str(g): int(sl.stop - sl.start) for g, sl in dict(layout).items() if isinstance(sl, slice)}
        ld = problem.loss_data
        fixed = np.asarray(problem.fixed_mask, bool)
        out.update({"theta": int(np.asarray(problem.theta_start).size), "theta_model": int(problem.n_model),
                    "theta_free": int((~fixed).sum()), "theta_groups": groups,
                    "states": int(problem.idx.state_dim),
                    "observables": {"protein": int(ld.get("n_p", 0)), "rna": int(ld.get("n_r", 0)),
                                    "phospho": int(ld.get("n_ph", 0))}})
        out["observables"]["total"] = sum(out["observables"].values())
    return out
