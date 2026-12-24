"""VAL: AMICI / pyPESTO cross-check of a PhosKinTime run exported with `phoskintime export petab` (phoskintime/networkmodel/exchange/petab.py).

Runs in this folder's environment (pixi run --manifest-path validation/petab/pixi.toml compare -- --problem <yaml>);
it reads only the exported files and never imports PhosKinTime. In the order of the VAL entry check (ROADMAP.md as released in v0.8.0):

1. forward: AMICI (CVODES, rtol = atol = 1e-12 unless --rtol/--atol) simulates the problem at θ̂ (the parameter table's
   nominal values); every measurement row's simulated observable is compared with PhosKinTime's prediction
   (phoskintime_reference.tsv). Pass: max relative difference <= --forward-tol (1e-6).
2. objective: AMICI's −log likelihood at θ̂ minus the predicted constant (phoskintime_reference.json) against
   PhosKinTime's data term; the prior term from the parameter table's objective priors against PhosKinTime's.
3. optimum (--starts > 0): pyPESTO multistart (Fides, else SciPy L-BFGS-B) from the initialization priors; the best
   objective (minus the constant) against PhosKinTime's objective at θ̂, and the distance |ln θ_pyPESTO − ln θ̂| per
   parameter.
4. profiles (--profile-parameters): pyPESTO profiles from the best optimum; the 95 % intervals (χ²(1)/2 threshold)
   against PhosKinTime's milestone labels CSV (--labels, columns parameter, lower, upper), matched by parameterName.

Writes <problem dir>/amici_comparison.json and .md; exit code 0 when the forward check (and, if run, the optimum
check: pyPESTO's objective at PhosKinTime's θ̂ within --objective-tol of pyPESTO's best) passes.

See Also:
    - [AMICI](https://github.com/AMICI-dev/AMICI) ([Fröhlich et al. 2021](https://doi.org/10.1093/bioinformatics/btab227)):
      [docs](https://amici.readthedocs.io/en/latest/), [tutorial](https://amici.readthedocs.io/en/latest/python_examples.html)
    - [pyPESTO](https://github.com/ICB-DCM/pyPESTO) ([Schälte et al. 2023](https://doi.org/10.1093/bioinformatics/btad711)):
      [docs](https://pypesto.readthedocs.io/en/latest/), [tutorial](https://pypesto.readthedocs.io/en/latest/example.html)
    - [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)):
      [docs](https://petab.readthedocs.io/en/latest/), [tutorial](https://petab.readthedocs.io/en/latest/v1/tutorial/tutorial.html)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _crossing(xs, drop, start: int, step: int, threshold: float) -> float:
    """Walk the profile path from ``start`` in direction ``step`` to the first point whose −ln ratio exceeds
    ``threshold`` and interpolate the crossing linearly; the outermost point if none does."""
    i = start
    while 0 <= i + step < len(xs):
        j = i + step
        if drop[j] > threshold:
            w = (threshold - drop[i]) / (drop[j] - drop[i])
            return float(xs[i] + w * (xs[j] - xs[i]))
        i = j
    return float(xs[i])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--problem", required=True, type=Path)
    # 1e-12: at 1e-8 CVODES's own error reaches ~3e-6 relative on fast early transients (B4, 2026-11-30), so the
    # forward check would measure AMICI's integration error rather than the model's equivalence.
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--atol", type=float, default=1e-12)
    ap.add_argument("--forward-tol", type=float, default=1e-6)
    ap.add_argument("--objective-tol", type=float, default=1e-4, help="relative")
    ap.add_argument("--starts", type=int, default=0)
    ap.add_argument("--profile-parameters", default="", help="comma-separated parameterName values")
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--cores", type=int, default=0,
                    help="processes of the multistart and the profiles (default 0: all available cores but one)")
    args = ap.parse_args(argv)

    import petab.v1 as petab
    from amici.importers.petab.v1 import import_petab_problem
    from amici.sim.sundials.petab.v1 import simulate_petab

    d = args.problem.parent
    problem = petab.Problem.from_yaml(str(args.problem))
    lint = bool(petab.lint_problem(problem))
    ref = json.loads((d / "phoskintime_reference.json").read_text())
    ref_rows = pd.read_csv(d / "phoskintime_reference.tsv", sep="\t")
    model = import_petab_problem(problem, output_dir=str(d / "amici_model"), compile_=True)
    solver = model.create_solver()  # AMICI 1.x (snake_case API)
    solver.set_relative_tolerance(args.rtol)
    solver.set_absolute_tolerance(args.atol)
    par = problem.parameter_df
    nominal = {pid: float(v) for pid, v in par["nominalValue"].items()}
    sim = simulate_petab(problem, amici_model=model, solver=solver, problem_parameters=nominal,
                         scaled_parameters=False)
    rdata = sim["rdatas"][0]
    out = {"petab_lint_errors": lint, "amici_status": int(rdata.status), "llh_at_theta_hat": float(sim["llh"])}

    # 1. forward: simulated observables vs PhosKinTime predictions, row by row
    from amici.sim.sundials.petab.v1 import rdatas_to_simulation_df

    simdf = rdatas_to_simulation_df(sim["rdatas"], model, problem.measurement_df)
    merged = problem.measurement_df.reset_index(drop=True).assign(simulation=simdf["simulation"].to_numpy())
    if len(merged) != len(ref_rows):
        raise SystemExit("row count of the measurement table and the PhosKinTime reference differ")
    rel = np.abs(merged["simulation"].to_numpy() - ref_rows["prediction"].to_numpy()) / np.maximum(
        np.abs(ref_rows["prediction"].to_numpy()), 1e-300)
    out["forward"] = {"max_rel_diff": float(rel.max()), "median_rel_diff": float(np.median(rel)),
                      "worst_rows": ref_rows.assign(rel=rel).nlargest(5, "rel")[["observableId", "time", "rel"]]
                      .to_dict(orient="records"), "tolerance": args.forward_tol,
                      "passed": bool(rel.max() <= args.forward_tol), "rtol": args.rtol, "atol": args.atol}

    # 2. objective at θ̂
    nllh = -float(sim["llh"])
    out["objective"] = {"amici_neg_llh": nllh, "predicted_constant": ref["constant_offset"],
                        "amici_minus_constant": nllh - ref["constant_offset"], "phoskintime_data_term": ref["data_term"],
                        "difference": nllh - ref["constant_offset"] - ref["data_term"]}

    ok = out["forward"]["passed"] and out["amici_status"] == 0
    # 3. optimum
    if args.starts > 0:
        import pypesto.engine
        import pypesto.optimize
        import pypesto.petab

        importer = pypesto.petab.PetabImporter(problem, output_folder=str(d / "pypesto"))
        pp = importer.create_problem()
        try:
            optimizer = pypesto.optimize.FidesOptimizer()
        except Exception:
            optimizer = pypesto.optimize.ScipyOptimizer(method="L-BFGS-B")
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
        cores = args.cores or max(1, available - 1)
        engine = pypesto.engine.MultiProcessEngine(n_procs=cores) if cores > 1 else pypesto.engine.SingleCoreEngine()
        res = pypesto.optimize.minimize(pp, n_starts=args.starts, optimizer=optimizer, engine=engine,
                                        progress_bar=False)
        best = res.optimize_result.list[0]
        x = dict(zip(pp.x_names, np.asarray(best.x, dtype=float)))
        scale = par["parameterScale"].to_dict()
        lin = {k: (10 ** v if scale.get(k) == "log10" else math.exp(v) if scale.get(k) == "log" else v)
               for k, v in x.items()}
        dist = {k: abs(math.log(lin[k]) - math.log(nominal[k])) for k in lin if nominal.get(k, 0) > 0 and lin[k] > 0}
        f_best = float(best.fval)
        # pyPESTO's objective is −log likelihood − log prior density (PEtab priors, normalised), which differs from
        # PhosKinTime's objective by more than the likelihood constant whenever priors are present. The comparison is
        # therefore made on pyPESTO's own objective: its value at θ̂ against the best it finds.
        x_hat = []
        for pid in pp.x_names:
            v, sc = float(nominal[pid]), scale.get(pid)
            x_hat.append(math.log10(v) if sc == "log10" else math.log(v) if sc == "log" else v)
        f_hat = float(pp.objective(pp.get_reduced_vector(np.asarray(x_hat))))
        f_pkt = ref["objective_at_theta_hat"] + ref["constant_offset"]
        out["optimum"] = {"pypesto_best_fval": f_best, "pypesto_fval_at_theta_hat": f_hat,
                          "phoskintime_objective_plus_constant": f_pkt,
                          "relative_difference": (f_hat - f_best) / max(abs(f_best), 1e-12),
                          "n_starts": args.starts, "fvals": [float(r.fval) for r in res.optimize_result.list],
                          "max_abs_ln_theta_diff": max(dist.values()) if dist else float("nan"),
                          "ln_theta_diff": dist}
        out["optimum"]["passed"] = bool(abs(out["optimum"]["relative_difference"]) <= args.objective_tol)
        ok = ok and out["optimum"]["passed"]
        # 4. profiles
        names = [n.strip() for n in args.profile_parameters.split(",") if n.strip()]
        if names:
            import pypesto.profile

            ids = list(par.index)
            pname = par["parameterName"].to_dict() if "parameterName" in par else {i: i for i in ids}
            want = [pp.x_names.index(i) for i in ids if (pname.get(i) in names or i in names) and i in pp.x_names]
            # pyPESTO >= 0.5 takes the indices themselves (a boolean mask is read as indices 0/1)
            prof = pypesto.profile.parameter_profile(problem=pp, result=res, optimizer=optimizer,
                                                     profile_index=[int(k) for k in want], engine=engine,
                                                     progress_bar=False)
            labels = pd.read_csv(args.labels).set_index("parameter") if args.labels else None
            out["profiles"] = {}
            for k in want:
                pr = prof.profile_result.list[0][k]
                xs = np.asarray(pr.x_path)[k]
                ratio = np.asarray(pr.ratio_path)
                # 95 % interval as PhosKinTime's: per side the first crossing of χ²(1)/2 walking outward from the optimum,
                # interpolated linearly in the parameter scale; a side that never crosses ends at its outermost point
                drop = -np.log(np.maximum(ratio, 1e-300))
                ends = [_crossing(xs, drop, int(np.argmin(drop)), step, 3.841458820694124 / 2) for step in (-1, 1)]
                pid = pp.x_names[k]
                tr = (lambda v: 10 ** v) if scale.get(pid) == "log10" else (np.exp if scale.get(pid) == "log" else
                                                                           (lambda v: v))
                iv = [float(tr(v)) for v in ends]
                entry = {"pypesto_interval": iv}
                # the profile's points: parameters (linear scale, by parameterName) and likelihood ratio
                full = np.asarray(pr.x_path)
                entry["path"] = [{"ratio": float(ratio[m]), "parameters": {
                    str(pname.get(q, q)): float((10 ** full[a, m]) if scale.get(q) == "log10" else
                                                (math.exp(full[a, m]) if scale.get(q) == "log" else full[a, m]))
                    for a, q in enumerate(pp.x_names) if q in nominal}} for m in range(full.shape[1])]
                if labels is not None and pname.get(pid) in labels.index:
                    lab = labels.loc[pname[pid]]
                    entry.update(phoskintime_interval=[float(lab["lower"]), float(lab["upper"])],
                                 phoskintime_label=str(lab["label"]))
                out["profiles"][pname.get(pid, pid)] = entry
    out["passed"] = bool(ok)
    (d / "amici_comparison.json").write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")
    lines = ["# AMICI / pyPESTO comparison", "", f"Problem: {args.problem}", "",
             f"- forward: max relative difference {out['forward']['max_rel_diff']:.3g} (tolerance "
             f"{args.forward_tol:g}): {'pass' if out['forward']['passed'] else 'FAIL'}",
             f"- objective at θ̂: AMICI −llh − constant = {out['objective']['amici_minus_constant']:.10g}; PhosKinTime "
             f"data term {out['objective']['phoskintime_data_term']:.10g} (difference "
             f"{out['objective']['difference']:.3g})"]
    if "optimum" in out:
        o = out["optimum"]
        lines.append(f"- optimum ({o['n_starts']} starts): pyPESTO best {o['pypesto_best_fval']:.10g}, pyPESTO at "
                     f"PhosKinTime's θ̂ {o['pypesto_fval_at_theta_hat']:.10g} (relative {o['relative_difference']:.3g}; "
                     f"> 0 means pyPESTO found a lower point); "
                     f"max |Δ ln θ| {o['max_abs_ln_theta_diff']:.3g}: {'pass' if o['passed'] else 'FAIL'}")
    for name, e in (out.get("profiles") or {}).items():
        lines.append(f"- profile {name}: pyPESTO {e['pypesto_interval']}, PhosKinTime "
                     f"{e.get('phoskintime_interval', '—')} ({e.get('phoskintime_label', '')})")
    (d / "amici_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
