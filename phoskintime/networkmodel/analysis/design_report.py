"""T1.6 experiment-design report for finished networkmodel runs (report only; phoskintime.networkmodel.uncertainty.experiment_design).

For each run folder (it needs model_spec/ with fit.json, written by every fit): rebuild the run's problem
(phoskintime.networkmodel.fit.problem.load_problem, which checks the rebuilt objective at θ̂ against the fit),
then at θ̂, at the data-only profile reference (``profile_reference_file``: the run's in-run profiles/, else the
post-hoc profiles of ``phoskintime analyze profiles`` under --profiles-dir or <run>/analysis/profiles/; the file used is
recorded) and at ``--points``
seeded log-uniform draws in the design box: the sensitivity matrix of the standardised observables, its spectrum and
near-null directions, the predicted labels, and the scores of designs D1–D6 (which designs, D1's and D2's times and
D5's factor: ``[analysis.design]`` of ``--conf``, else of the config the run was made with, else the defaults: times
from the run's own grid; #84). Noise per modality: the LK-1 σ̂_m at θ̂
(observation_model log_fc_gaussian), else the PROFILE_RULE approximation σ_m² = f·n_m / (λ_m·n_eff) of the legacy data
term (f its value at θ̂; stated in the report).

Writes <out>/<run name>/experiment_design.json, <out>/experiment_design_report.md (one table per run: designs ×
rank, Δ log det F, smallest eigenvalue on the flat subspace, predicted two-sided count; the near-null combinations)
and <out>/record.json. <out> defaults to <run>/analysis/design/ for a single run; any other folder must lie outside
every run folder (D2 P6: a finished run is not changed).

Entry points: ``main`` (command line), ``analyse_run`` (one run), ``report_lines`` (its Markdown section).

Usage:

    pixi run phoskintime analyze design --runs <run1> [<run2> ...] [--out <folder>]
             [--points 10] [--seed 0] [--rank-tol 1e-6] [--profiles-dir <analyze profiles --out>]
             [--conf <config with [analysis.design]>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _noise(problem, theta_raw) -> tuple[dict, str]:
    """Noise level per modality at ``theta_raw`` and a description of the rule used (see the module docstring).

    Args:
        problem (phoskintime.networkmodel.fit.problem.Problem): The run's rebuilt problem.
        theta_raw: Parameter vector on the optimiser's scale.

    Returns:
        tuple[dict, str]: σ per modality (``protein``, ``mrna``, ``phospho``) and the rule text.
    """
    from phoskintime.networkmodel.utils import n_eff_per_modality

    br = problem.terms(np.asarray(theta_raw, dtype=float))["breakdown"]
    from phoskintime.networkmodel.fit.noise import gaussian_log_model

    if gaussian_log_model(problem, "the design report"):
        return {m: br[f"sigma_{m}"] for m in ("protein", "mrna", "phospho") if f"sigma_{m}" in br}, \
            "LK-1 sigma-hat per modality (ln fold-change scale) at theta-hat"
    lam = {"protein": problem.lambdas.get("protein", 1.0), "rna": problem.lambdas.get("rna", 1.0),
           "phospho": problem.lambdas.get("phospho", 1.0)}
    n = n_eff_per_modality(problem.loss_data, problem.data_mode, lam)
    f = sum(float(lam["rna" if m == "mrna" else m]) * br[m] for m in ("protein", "mrna", "phospho") if m in br)
    n_eff = max(sum(n.values()), 1)
    out = {m: float(np.sqrt(f * n[m] / (max(float(lam["rna" if m == "mrna" else m]), 1e-12) * n_eff)))
           for m in ("protein", "mrna", "phospho") if n.get(m, 0)}
    return out, "PROFILE_RULE approximation sigma_m^2 = f n_m / (lambda_m n_eff) (legacy data term; fold-change scale)"


def profile_reference_file(run: Path, profiles_dir: Path | None = None) -> Path | None:
    """The data-only profile reference of a run that T1.6 evaluates (D2 P6: post-hoc profiles are not in the run).

    Order: ``<profiles_dir>/<run name>/profiles/profile_reference.json`` when ``profiles_dir`` is given (the
    ``--out`` of ``phoskintime analyze profiles``); else the run's in-run ``profiles/profile_reference.json``; else
    the default post-hoc location ``<run>/analysis/profiles/<run name>/profiles/profile_reference.json``.

    Args:
        run (Path): Run folder.
        profiles_dir (Path | None): Output folder of a post-hoc profile run.

    Returns:
        Path | None: The file, None if there is none.
    """
    run = Path(run)
    cands = ([Path(profiles_dir) / run.name / "profiles"] if profiles_dir is not None else
             [run / "profiles", run / "analysis" / "profiles" / run.name / "profiles"])
    return next((c / "profile_reference.json" for c in cands if (c / "profile_reference.json").is_file()), None)


def design_settings(run: Path, conf: Path | None = None) -> tuple[dict, str | None]:
    """``[analysis.design]`` for ``run`` and the file it came from: ``conf``, else the config the run was made with
    (``analysis.run_config``), else the defaults (``run.sections.DESIGN``; file None).

    Raises:
        phoskintime.networkmodel.run.sections.SectionError: The file's ``[analysis.design]`` is invalid (the
            file's other sections are not read).
    """
    from phoskintime.networkmodel.analysis import run_config
    from phoskintime.networkmodel.run import sections

    import tomllib

    path = Path(conf) if conf is not None else run_config(run)
    if path is None:
        return sections.parse(None, sections.DESIGN, "analysis.design"), None
    doc = tomllib.loads(path.read_text(encoding="utf-8"))  # only this section: the others are not the report's
    return sections.parse((doc.get("analysis") or {}).get("design"), sections.DESIGN, "analysis.design"), str(path)


def analyse_run(run: Path, out: Path, points: int, seed: int, rank_tol: float,
                profiles_dir: Path | None = None, design: Path | None = None, settings: dict | None = None,
                settings_file: str | None = None) -> dict:
    """Score the experiment designs for one finished run and write ``<out>/experiment_design.json``.

    Evaluates ``phoskintime.networkmodel.uncertainty.experiment_design.score_designs`` at θ̂, at the profile reference (if present) and at
    ``points`` seeded log-uniform draws in the physical box (mapped back and clipped to the raw bounds). A point that
    fails is recorded as ``{"failed": repr(exc)}``. Lognormal priors with finite width enter as prior precision
    ``1 / width**2``.

    Args:
        run (Path): Finished run folder with ``model_spec/`` (``fit.json`` included).
        out (Path): Output folder for this run.
        points (int): Number of random draws.
        seed (int): Seed of the draws.
        rank_tol (float): Relative rank tolerance passed to ``score_designs``.
        profiles_dir (Path | None): Output folder of a post-hoc profile run (see ``profile_reference_file``).
        design (Path | None): A design file (``uncertainty.design_file``, V53): its plan is scored at θ̂ with the
            same prior precision, under ``design_file``.
        settings (dict | None): ``[analysis.design]`` (``design_settings``; None: the defaults).
        settings_file (str | None): The file ``settings`` came from (recorded).

    Returns:
        dict: ``run``, ``sigma``, ``sigma_rule``, ``reference_file`` (the profile reference used, or None),
        ``settings`` (``[analysis.design]`` and its file), ``points`` (label to scores) and, with ``design``,
        ``design_file`` (its path and score).

    Raises:
        FileNotFoundError: If the run has no model specification.
        phoskintime.networkmodel.fit.problem.ModelSpecError: If the run has not finished its fit, or the rebuild is not the fit.
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.uncertainty.experiment_design import score_designs
    from phoskintime.networkmodel.fit.problem import ModelSpecError, load_problem

    P.set_mode_from_run(run)
    problem_def = load_problem(run)  # P2: the rebuilt objective at θ̂ equals the fit's
    if problem_def.theta_hat is None:
        raise ModelSpecError(f"{run}: the fit has not finished (no model_spec/theta_hat.npy)")
    problem = problem_def
    names = list(problem_def.parameter_names)
    prior = problem_def.prior
    pp = None
    if prior is not None:
        pp = np.array([1.0 / r["width"] ** 2 if r["family"] == "lognormal" and np.isfinite(r["width"]) else 0.0
                       for r in prior.rows] + [0.0] * (len(names) - prior.n))
    theta_hat = np.asarray(problem_def.theta_hat, dtype=float)
    sigma, sigma_rule = _noise(problem, theta_hat)
    pts = {"theta_hat": theta_hat}
    ref = profile_reference_file(run, profiles_dir)
    if ref is not None:
        pts["reference"] = np.asarray(json.loads(ref.read_text())["theta_ref"], dtype=float)
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(problem_def.lower, float), np.asarray(problem_def.upper, float)
    lo_p, hi_p = P.to_physical_np(np.minimum(lo, hi)), P.to_physical_np(np.maximum(lo, hi))
    for k in range(points):
        phys = np.exp(rng.uniform(np.log(lo_p), np.log(hi_p)))
        pts[f"draw{k + 1}"] = np.clip(P.to_raw_np(phys), lo, hi)
    res = {"run": str(run), "sigma": sigma, "sigma_rule": sigma_rule,
           "reference_file": None if ref is None else str(ref),
           "settings": {"file": settings_file, **(settings or {})}, "points": {}}
    for label, th in pts.items():
        try:
            res["points"][label] = score_designs(problem, th, sigma, names=names, prior_precision=pp,
                                                 rank_tol=rank_tol, settings=settings)
        except Exception as exc:  # a stiff point may fail; reported, not dropped
            res["points"][label] = {"failed": repr(exc)}
    if design is not None:
        from phoskintime.networkmodel.uncertainty.design_file import score as score_file

        res["design_file"] = {"path": str(design),
                              "score": score_file(design, problem, theta_raw=theta_hat, prior_precision=pp,
                                                  rank_tol=rank_tol)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiment_design.json").write_text(json.dumps(res, indent=2, default=float) + "\n", encoding="utf-8")
    return res


def report_lines(name: str, res: dict) -> list[str]:
    """Markdown lines of one run's report section (current design at θ̂, near-null combinations, designs table, rank).

    Args:
        name (str): Section heading (the run name).
        res (dict): Result of ``analyse_run``.

    Returns:
        list[str]: Markdown lines.
    """
    lines = [f"## {name}", "", f"Noise: {res['sigma_rule']}: {res['sigma']}", ""]
    hat = res["points"].get("theta_hat", {})
    if "current" not in hat:
        return lines + [f"θ̂: {hat.get('failed', 'not computed')}", ""]
    used = hat.get("settings") or {}
    if used:
        src = (res.get("settings") or {}).get("file") or "the defaults"
        lines += [f"Designs {', '.join(used['designs'])} ([analysis.design] of {src}): D1 at "
                  f"{_times(used['times']['D1'])} min ({used['times_from']['D1']}), D2 at "
                  f"{_times(used['times']['D2'])} min ({used['times_from']['D2']}), D5 factor "
                  f"{used['perturbation_factor']:g}.", ""]
    cur = hat["current"]
    lines += [f"Current design at θ̂: rank {cur['rank']} of {cur['n_params']}, condition number "
              f"{cur['condition_number']:.3g}, predicted two-sided {cur['two_sided']}, flat dimension "
              f"{cur['flat_dimension']}.", "", "Near-null combinations (loadings) at θ̂:", ""]
    lines += [f"- σ/σ₁ = {n['singular_value_rel']:.2g}: {n['loadings']}" for n in cur["near_null"]] or ["- none"]
    lines += ["", "| design | rank | Δ log det F | min eigenvalue on the flat subspace | predicted two-sided |",
              "|---|---|---|---|---|"]
    for d in (hat.get("settings") or {}).get("designs", ("D1", "D2", "D3", "D4", "D5", "D6")):
        r = hat.get(d, {})
        if "rank" not in r:
            lines.append(f"| {d} | {r.get('failed', r.get('skipped', '—'))} | | | |")
            continue
        lines.append(f"| {d}: {r.get('design', d)} | {r['rank']} | {r['delta_log_det']:.3g} | "
                     f"{r['flat_min_eigenvalue']:.3g} | {r['two_sided']} |")
    ranks = [p["current"]["rank"] for p in res["points"].values() if "current" in p]
    lines += ["", f"Rank over {len(ranks)} points (θ̂, reference, draws): min {min(ranks) if ranks else '—'}, max "
                  f"{max(ranks) if ranks else '—'} (generic rank = max).", ""]
    return lines


def _times(times) -> str:
    return ", ".join(f"{t:g}" for t in times) or "none"


def main(argv=None) -> int:
    """Command-line entry point; writes the per-run JSON files and ``experiment_design_report.md``.

    A run that fails is reported in the Markdown file rather than stopping the others.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: Exit code 0.
    """
    from phoskintime.common.posthoc import PostHoc

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None,
                    help="output folder (default with one run: <run>/analysis/design; never inside a run otherwise)")
    ap.add_argument("--points", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank-tol", type=float, default=1e-6)
    ap.add_argument("--profiles-dir", default=None,
                    help="output folder of 'phoskintime analyze profiles' whose reference to use (default: the "
                         "run's in-run profiles/, else <run>/analysis/profiles/)")
    ap.add_argument("--conf", default=None,
                    help="config file with [analysis.design] (default: the config each run was made with, else the "
                         "defaults: D1 and D2 times from the run's own time grid)")
    ap.add_argument("--design", default=None,
                    help="a design file (phoskintime-design/1: a PEtab measurement table without measurements and "
                         "its observables' noise a + b|y|) to score at θ̂ as well")
    args = ap.parse_args(argv)
    try:
        ph = PostHoc("design", runs=args.runs, out=args.out,
                     settings={"points": args.points, "seed": args.seed, "rank_tol": args.rank_tol,
                               "profiles_dir": args.profiles_dir, "design": args.design, "conf": args.conf})
    except ValueError as exc:
        ap.error(str(exc))
    with ph:
        _report(args, ph)
    return 0


def _report(args, ph) -> None:
    """Analyse every run of ``args.runs`` into ``ph.dir`` (see ``main``)."""
    out = ph.dir
    profiles_dir = None if args.profiles_dir is None else Path(args.profiles_dir)
    lines = ["# T1.6 experiment-design report (local Fisher information; report only)", "",
             "Designs: D1 denser early protein/phospho sampling; D2 later times; D3 RNA at t = 0; D4 absolute "
             "mRNA and protein levels; D5 the strongest single perturbation (a kinase gain or a basal transcription "
             "times a factor) as a second condition; D6 replicates (σ/√2). Each run's times and factor are listed "
             "with it ([analysis.design]). Local (linear) predictions: optimistic on a flat, multimodal landscape "
             "(N29); compare with the profile labels.", ""]
    for run in args.runs:
        run = Path(run)
        sub = ph.path(run.name)
        sub.mkdir(parents=True, exist_ok=True)
        try:
            settings, settings_file = design_settings(run, None if args.conf is None else Path(args.conf))
            res = analyse_run(run, sub, args.points, args.seed, args.rank_tol, profiles_dir=profiles_dir,
                              design=None if args.design is None else Path(args.design), settings=settings,
                              settings_file=settings_file)
            lines += report_lines(run.name, res)
            if "design_file" in res:
                sc = res["design_file"]["score"]
                lines += [f"Design file {res['design_file']['path']} ({sc['label']}, {sc['observation_model']}): "
                          f"{sc['n_rows']} rows, {sc['n_measurements']} measurements, log det F = "
                          f"{sc['log_det_F']:.4g}, rank {sc['rank']} of {len(sc['parameters'])}"
                          + (f", Ds log det ({len(sc['interest'])} of interest) = {sc['ds_log_det']:.4g}"
                             if "ds_log_det" in sc else "")
                          + (f", with the shared baseline error {sc['baseline_noise_log_det']:.4g}"
                             if "baseline_noise_log_det" in sc else ""), ""]
            ph.result.setdefault("runs", {})[run.name] = {"status": "ok", "reference_file": res["reference_file"]}
        except Exception as exc:
            lines += [f"## {run.name}", "", f"failed: {exc!r}", ""]
            ph.result.setdefault("runs", {})[run.name] = {"status": "failed", "error": repr(exc)}
    ph.path("experiment_design_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[experiment_design] wrote {out / 'experiment_design_report.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
