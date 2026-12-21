"""Benchmark the network model on a synthetic network of a chosen shape (no measurements, no data/ folder).

    pixi run python tools/bench_network.py --label after --shape A
    pixi run python tools/bench_network.py --label after --shape B
    pixi run python tools/bench_network.py --label x --proteins 40 --sites 1 4 ...   (a shape of your own)

"Before" (another checkout's library, here the tool of this checkout):

    cd <before checkout> && pixi run python <this checkout>/tools/bench_network.py --label before --shape A

pixi puts the checkout it runs in first on the path (``PYTHONPATH = $PIXI_PROJECT_ROOT``), so the library imported is
the one of the folder pixi runs in; the JSON records ``phoskintime.__file__`` and its revision to show which one.

The network is invented and seeded (``tests/synthetic_network.py``: ``write_network``, the one generator of this tool
and the tests). It is a size test, never a result. The shapes:

- ``A``, "about 100 nodes and 8000 trajectories": 100 proteins with 2-6 sites each (about 400 sites), 20 of them
  kinases with 1-3 kinases per site, 10 TFs with 5-15 targets each, the shipped time points (14 protein and phospho,
  9 mRNA): 395 sites, 7830 data points (the observed rows of the bundle's trajectories table), θ 916.
- ``B``, "150-200 parameters": 25 proteins with 1-4 sites each (64 sites; 89 proteins + sites), 5 kinases, 2 TFs:
  θ 195, all free, 1471 data points. The shape of the earlier phase benchmarks at 25 proteins.
- ``custom`` (the default): the knobs given (``--proteins`` and the others; the defaults are phase 0's generator).

No shape has all three of the owner's numbers: see "The owner's network size" in benchmarks/README.md.

Timed, each in this process, in this order:

1. ``generate`` (not part of a run) and ``build``: `phoskintime.networkmodel.run.api.problem` (network, System,
   bounds, prior), as the runner builds its problem.
2. ``sbml_compile``: the System's SBML model built and compiled in roadrunner
   (`phoskintime.networkmodel.sim.simulate_sbml.model_of`); ``objective_first``: the first objective value at
   θ_start after it; ``objective``: the median of 5 further values (`Problem.value`, PhosKinTime's objective).
3. ``jacobian_central``: the central-difference Jacobian of the standardised observables with respect to every free
   parameter (`uncertainty.sensitivity_matrix.central_jacobian`, 2 x n_free simulations): the Jacobian of the
   sensitivity matrix and the Laplace step, not the one the fit uses.
4. The fit's own path, as `phoskintime.networkmodel.fit.fit_sbmlsim.fit` runs it (the shipped ``fit_engine`` is
   sbmlsim): ``petab_export`` (PEtab v1 and v2, `fit_sbmlsim.write_problem`), ``sbmlsim_load``
   (`exchange.petab.load_sbmlsim`), ``sbmlsim_initialize`` (`OptimizationProblem.initialize`, the models compiled
   in sbmlsim-core), ``sbmlsim_residuals_first`` and ``sbmlsim_residuals`` (median of 5; the fit's objective is the
   half sum of their squares), ``sbmlsim_fit_handle`` (the problem of sbmlsim-core the start runs on, for its
   threads), ``jacobian_fit`` (its ``optimizer_jacobian``: the Jacobian the trust region steps with; the start's
   run file says where it came from, ``start.jacobian_of``, e.g. "difference_quotient" for the shipped
   ``jac = "2-point"``) and ``jacobian_sensitivities`` (`OptimizationProblem.jacobian`: sbmlsim-core's forward
   sensitivities of the data residuals where the problem has them, ``counts.jacobian_sensitivities_of``), all at the
   start values of the timed start.
5. ``start``: one multistart start, `sbmlsim.fit.runner.run_optimization` with the arguments `fit_sbmlsim.fit` gives
   it (``size`` = the config's n_starts, its seed, its cores, ``indices`` = [the start], `run_options`,
   `lsq_options`), so the start values are those start k of the run draws. Recorded with its function evaluations,
   its exit status and message, and the engine's own seconds of the run (``start_engine``). ``--start-timeout``
   caps it (as the option fit_timeout would; recorded); the default is the shipped config's: no cap.

Writes ``benchmarks/<label>-<model>-<shape>.json`` (``<shape>`` is A, B or the protein count) with the shape, the times,
the counts, the library and tool revisions, the versions, the load average at start and end, the CPU count and the
thread settings, and prints it. ``--note`` records how it was taken (e.g. "validation, busy machine").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks"

#: the named shapes (write_network's knobs); see the module docstring
SHAPES = {
    "A": {"n_proteins": 100, "sites_per_protein": (2, 6)},
    "B": {"n_proteins": 25},
}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "RAYON_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _generator():
    """``tests/synthetic_network.py`` of this checkout, loaded by its path: the one generator of the bench tool and the
    tests. By path, because a "before" run puts another checkout's library (and its ``tests`` package) first."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pkt_bench_synthetic_network", ROOT / "tests" / "synthetic_network.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_network(folder: Path, n_proteins: int, seed: int = 0, **knobs) -> dict[str, Path]:
    """Write a synthetic input set (``tests.synthetic_network.write_network``)."""
    return _generator().write_network(folder, n_proteins, seed, **knobs)


def _git_rev(checkout: Path) -> str:
    """The commit checked out in ``checkout``, read from its .git files (no git process: the "before" checkout is
    another agent's, and git is not run in it). "unknown" if it cannot be read."""
    try:
        git = Path(checkout) / ".git"
        gitdir = Path(git.read_text().split("gitdir:", 1)[1].strip()) if git.is_file() else git
        common = gitdir
        if (gitdir / "commondir").is_file():
            common = (gitdir / (gitdir / "commondir").read_text().strip()).resolve()
        head = (gitdir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:12]
        ref = head.split(":", 1)[1].strip()
        for base in (gitdir, common):
            if (base / ref).is_file():
                return (base / ref).read_text().strip()[:12]
        packed = common / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0][:12]
    except (OSError, IndexError):
        pass
    return "unknown"


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("libroadrunner", "sbmlsim", "sbmlsim-core", "sbmlutils", "numpy", "scipy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def _threads() -> dict:
    """The thread settings in force: the environment variables, the CPUs sbmlsim-core sees, BLAS pools."""
    out: dict = {"env": {k: os.environ.get(k) for k in THREAD_VARS}}
    try:
        out["cpus_available"] = len(os.sched_getaffinity(0))
    except AttributeError:
        out["cpus_available"] = os.cpu_count()
    try:
        from sbmlsim.fit import core_problem

        out["sbmlsim_core_threads"] = int(core_problem.threads())
    except Exception as exc:  # noqa: BLE001 - recorded, not needed
        out["sbmlsim_core_threads"] = f"unavailable: {type(exc).__name__}"
    try:
        from threadpoolctl import threadpool_info

        out["threadpools"] = [{k: p.get(k) for k in ("internal_api", "num_threads")} for p in threadpool_info()]
    except ImportError:
        out["threadpools"] = "threadpoolctl not installed"
    return out


def _timed(fn, *a, **kw):
    t0 = time.perf_counter()
    res = fn(*a, **kw)
    return res, time.perf_counter() - t0


def _median_of(fn, n: int = 5) -> float:
    reps = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        reps.append(time.perf_counter() - t0)
    return statistics.median(reps)


def _knobs(args) -> tuple[str, dict]:
    """(shape tag, write_network keyword arguments) of the command line."""
    if args.shape in SHAPES:
        knobs = dict(SHAPES[args.shape])
        tag = args.shape
    else:
        knobs = {"n_proteins": args.proteins}
        tag = str(args.proteins)
    for key, value in (("sites_per_protein", args.sites), ("n_kinases", args.kinases),
                       ("kinase_only", args.kinase_only), ("kinases_per_site", args.kinases_per_site),
                       ("n_tfs", args.tfs), ("targets_per_tf", args.targets_per_tf),
                       ("protein_times", args.protein_times), ("rna_times", args.rna_times)):
        if value is not None:
            if args.shape in SHAPES:
                raise SystemExit(f"--shape {args.shape} is fixed; give its knobs with --shape custom")
            knobs[key] = tuple(value) if isinstance(value, list) and key not in ("protein_times", "rna_times") \
                else value
    return tag, knobs


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="Name of the measurement (e.g. before, after).")
    ap.add_argument("--shape", choices=["A", "B", "custom"], default="custom", help="A named shape or custom.")
    ap.add_argument("--note", default="", help='How it was taken, e.g. "validation, busy machine".')
    ap.add_argument("--model", default="distributive")
    ap.add_argument("--seed", type=int, default=0, help="Seed of the invented network and curves.")
    g = ap.add_argument_group("custom shape (tests/synthetic_network.write_network)")
    g.add_argument("--proteins", type=int, default=100)
    g.add_argument("--sites", type=int, nargs=2, metavar=("LO", "HI"), help="Sites per protein (default 1 4).")
    g.add_argument("--kinases", type=int, help="Proteins that are kinases (default proteins // 5, at least 2).")
    g.add_argument("--kinase-only", type=int, help="Kinases that are no model protein (default 0).")
    g.add_argument("--kinases-per-site", type=int, nargs=2, metavar=("LO", "HI"), help="Default 1 3.")
    g.add_argument("--tfs", type=int, help="Proteins that are TFs (default proteins // 10, at least 1).")
    g.add_argument("--targets-per-tf", type=int, nargs=2, metavar=("LO", "HI"), help="Default 5 15.")
    g.add_argument("--protein-times", type=float, nargs="+", help="Default: the shipped 14 time points.")
    g.add_argument("--rna-times", type=float, nargs="+", help="Default: the shipped 9 time points.")
    r = ap.add_argument_group("what runs")
    r.add_argument("--cores", type=int, default=None,
                   help="Threads of the start (default: the config's cores; 0 = the machine's, as the runner).")
    r.add_argument("--start-index", type=int, default=0, help="Which start of the multistart (default 0).")
    r.add_argument("--start-timeout", type=float, default=0.0,
                   help="Seconds the start may run (default 0: no cap, as the shipped config).")
    r.add_argument("--skip", default="", help="Comma-separated: jacobian_central, jacobian_fit, start.")
    r.add_argument("--work-dir", default=None, help="Folder for the inputs and the PEtab problem (default: temp).")
    r.add_argument("--keep", action="store_true", help="Keep the work folder.")
    r.add_argument("--out", default=None, help="JSON file (default benchmarks/<label>-<model>-<shape>.json).")
    args = ap.parse_args(argv)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    unknown = skip - {"jacobian_central", "jacobian_fit", "start"}
    if unknown:
        raise SystemExit(f"--skip: unknown {sorted(unknown)}")
    tag, knobs = _knobs(args)

    load0 = list(os.getloadavg())  # 1, 5, 15 min: timings under load are not comparable with idle ones
    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="pkt-bench-"))
    work.mkdir(parents=True, exist_ok=True)
    gen = _generator()
    times: dict[str, float] = {}
    counts: dict = {}
    paths_taken: dict[str, str] = {}

    n = knobs.pop("n_proteins")
    paths, times["generate"] = _timed(gen.write_network, work / "data", n, args.seed, **knobs)
    conf = gen.write_network_config(work, paths, args.model, protein_times=knobs.get("protein_times"),
                                    rna_times=knobs.get("rna_times"))
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)

    import phoskintime
    from phoskintime.networkmodel.run import api

    # (a) compile: the build, then the roadrunner model, then the first objective
    prob, times["build"] = _timed(api.problem, str(conf), [], work_dir=work / "work")
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    counts["sbml_compiled_in_build"] = getattr(prob.sys, "_sbml_model", None) is not None
    _, times["sbml_compile"] = _timed(model_of, prob.sys)
    theta = np.asarray(prob.theta_start, float)
    first, times["objective_first"] = _timed(prob.value, theta)
    # (b) one objective evaluation
    times["objective"] = _median_of(lambda: prob.value(theta))
    shape = gen.network_shape(paths, prob)
    paths_taken["layout"] = "Problem.layout" if getattr(prob, "layout", None) is not None else "Problem.slices"

    # (c) the central-difference Jacobian of the observables (sensitivity matrix, Laplace)
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import central_jacobian, observable_function

    f, free, rows, _table, _log = observable_function(prob)
    sigma = {m: 1.0 for m in rows}
    free = np.asarray(free, bool)
    counts["observable_function_rows"] = int(np.asarray(f(theta, sigma)).size)
    counts["jacobian_central_columns"] = int(free.sum())
    if "jacobian_central" not in skip:
        jac, times["jacobian_central"] = _timed(central_jacobian, lambda raw: f(raw, sigma), theta, free)
        counts["jacobian_central_finite"] = bool(np.all(np.isfinite(jac)))
        del jac

    # the fit's own path (fit_sbmlsim.fit), its settings from the run's effective settings
    from dataclasses import replace

    from sbmlsim.fit.options import ObjectiveType
    from sbmlsim.fit.result import OptimizationResult
    from sbmlsim.fit.runner import run_optimization

    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from phoskintime.networkmodel.fit import fit_sbmlsim as fs
    from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_REL_TOL
    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import resolve_cores

    if hasattr(api, "_problem_settings"):
        eff = api._problem_settings(prob)
        paths_taken["effective_settings"] = "api._problem_settings"
    else:  # v0.7.x has no api._problem_settings; the same dict, as the runner records it
        eff = {**dict(prob.settings), "baseline_times": dict(prob.sys.baseline_times)}
        paths_taken["effective_settings"] = "Problem.settings + System.baseline_times"
    cfg_text = conf.read_text(encoding="utf-8")
    shipped = _shipped_values(cfg_text, ("n_starts", "cores", "seed", "fit_engine", "fit_tolerance"))
    from phoskintime.networkmodel.run.options import from_run

    opts = from_run(eff)
    engine = str(opts.get("fit_engine", "sbmlsim"))
    if engine != "sbmlsim":
        raise SystemExit(f"fit_engine {engine!r}: this tool times the sbmlsim fit only")
    n_starts, seed = int(shipped["n_starts"]), int(shipped["seed"])
    cores = int(shipped["cores"]) if args.cores is None else int(args.cores)
    cores = resolve_cores(None) if cores <= 0 else cores  # the runner's rule (parse_runtime_args)
    run_dir = work / "run"
    (yaml_file, _ref), times["petab_export"] = _timed(fs.write_problem, prob, theta, run_dir, eff=eff)
    (problem, settings), times["sbmlsim_load"] = _timed(load_sbmlsim, yaml_file)
    prior_on = prob.prior is not None and bool(getattr(prob.prior, "active", False))
    objective = ObjectiveType.POSTERIOR if prior_on else ObjectiveType.LIKELIHOOD
    settings = replace(settings, objective=objective, relative_tolerance=float(ODE_REL_TOL),
                       absolute_tolerance=float(ODE_ABS_TOL), **fs.fit_settings(eff))
    _, times["sbmlsim_initialize"] = _timed(problem.initialize, settings)
    ropts, lopts = fs.run_options(eff), fs.lsq_options(eff)
    if args.start_timeout > 0:
        ropts["timeout"] = float(args.start_timeout)
    starts = problem.start_values(n_starts, ropts["algorithm"], ropts["sampling"], seed=seed)
    x0 = np.asarray(starts[args.start_index], dtype=float)
    xlog = problem.to_scale(x0)
    _, times["sbmlsim_residuals_first"] = _timed(problem.residuals, xlog)
    res0 = np.asarray(problem.residuals(xlog), dtype=float)
    times["sbmlsim_residuals"] = _median_of(lambda: problem.residuals(xlog))
    counts.update({"sbmlsim_parameters": len(problem.parameters), "sbmlsim_residual_rows": int(res0.size),
                   "sbmlsim_cost_at_start": float(0.5 * np.sum(res0 ** 2)),
                   "sensitivities_refused_because": problem.refused_jacobian,
                   "start_values_sha256": hashlib.sha256(x0.tobytes()).hexdigest()[:16]})
    # the problem of sbmlsim-core the start runs on (OptimizationProblem._fit_handle, private, the same in every
    # sbmlsim this tool runs with): built here so its build is timed apart; run_optimization reuses it (cached by
    # threads and start values)
    handle = None
    if hasattr(problem, "_fit_handle"):
        handle, times["sbmlsim_fit_handle"] = _timed(problem._fit_handle, cores)
        paths_taken["jacobian_fit"] = "OptimizationProblem._fit_handle(cores).optimizer_jacobian"
    else:
        paths_taken["jacobian_fit"] = "OptimizationProblem.optimizer_jacobian (no _fit_handle)"
    if "jacobian_fit" not in skip:
        if handle is not None:
            jf, times["jacobian_fit"] = _timed(handle.optimizer_jacobian, [float(v) for v in xlog])
        else:
            jf, times["jacobian_fit"] = _timed(problem.optimizer_jacobian, xlog)
        counts["jacobian_fit_shape"] = list(np.shape(jf))
        counts["jacobian_fit_finite"] = bool(np.all(np.isfinite(jf)))
        del jf
        # the Jacobian of the data residuals from sbmlsim-core's forward sensitivities where it has them
        (jd, of, _step), times["jacobian_sensitivities"] = _timed(problem.jacobian, xlog)
        counts["jacobian_sensitivities_of"] = of
        counts["jacobian_sensitivities_shape"] = list(np.shape(jd))
        del jd

    # (d) one multistart start, as fit_sbmlsim.fit runs its repeats
    start: dict = {"index": int(args.start_index), "size": n_starts, "seed": seed, "cores": cores,
                   "objective": objective.value, "algorithm": ropts["algorithm"].name,
                   "sampling": ropts["sampling"].name, "optimizer_arguments": lopts,
                   "timeout": ropts.get("timeout"), "as_shipped": args.start_timeout <= 0 and args.cores is None,
                   "show_progress": False}
    if "start" not in skip:
        runs = run_dir / fs.RUNS_DIR
        runs.mkdir(parents=True, exist_ok=True)
        _, times["start"] = _timed(run_optimization, problem, settings, size=n_starts, seed=seed, n_cores=cores,
                                   show_progress=False, runs_dir=runs, indices=[int(args.start_index)],
                                   **ropts, **lopts)
        row = OptimizationResult.from_directory(runs).df_fits.iloc[0]
        record = _run_record(runs)
        start.update(record)
        if "duration" in record:
            times["start_engine"] = float(record["duration"])
        try:
            raw = fs._raw_vector(prob, {c: row[c] for c in row.index})
            start["phoskintime_objective_after"] = float(prob.value(raw))
        except Exception as exc:  # noqa: BLE001 - recorded
            start["phoskintime_objective_after"] = f"{type(exc).__name__}: {exc}"

    rec = {
        "label": args.label, "note": args.note, "shape_name": args.shape, "model": args.model, "seed": args.seed,
        "knobs": {"n_proteins": n, **{k: list(v) if isinstance(v, tuple) else v for k, v in knobs.items()}},
        "library": {"file": phoskintime.__file__, "version": getattr(phoskintime, "__version__", None),
                    "git": _git_rev(Path(phoskintime.__file__).resolve().parents[1])},
        "tool": {"file": str(Path(__file__).resolve()), "git": _git_rev(ROOT)},
        "api_paths": paths_taken,
        "config": {**shipped, "cores_resolved": cores, "start_timeout": args.start_timeout or None},
        "shape": shape,
        "objective_at_start": float(first),
        "seconds": {k: round(v, 4) for k, v in times.items()},
        "counts": counts,
        "start": start,
        "machine": {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
                    "cpus": os.cpu_count(), "load_at_start": load0, "load_at_end": list(os.getloadavg()),
                    "threads": _threads()},
        "versions": _versions(),
    }
    out = Path(args.out) if args.out else OUT / f"{args.label}-{args.model}-{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2))
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return rec


def _shipped_values(text: str, keys) -> dict:
    """The values of ``keys`` in the [networkmodel] table of a config text (the run's settings)."""
    import tomllib

    nm = tomllib.loads(text)["networkmodel"]
    return {k: nm[k] for k in keys if k in nm}


def _run_record(runs: Path) -> dict:
    """How the start ended, from sbmlsim's run file (``fits[0]``): status, message, success, cost, duration (the
    engine's seconds), nfev (function evaluations; sbmlsim-core records no Jacobian count: ``njev`` None), and the
    optimizer's arguments with ``jacobian``, where the trust region's Jacobian came from in the run."""
    files = sorted(runs.glob("*_run_*.json"))
    if not files:
        return {}
    fit = (json.loads(files[0].read_text(encoding="utf-8")).get("fits") or [{}])[0]
    out = {k: fit.get(k) for k in ("status", "message", "success", "cost", "duration", "nfev")}
    out["njev"] = fit.get("njev")
    kw = dict(fit.get("optimizer_kwargs") or {})
    out["jacobian_of"] = kw.get("jacobian")
    out["optimizer_kwargs"] = kw
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
