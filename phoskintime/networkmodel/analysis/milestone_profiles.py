"""Milestone profile likelihoods of finished networkmodel runs (S8; DECISIONS_S3: profiles at milestones).

For each run folder (it needs model_spec/ with fit.json, written by every fit): data-only profiles of every free
parameter (or ``--indices``) through the runner's own machinery (phoskintime.networkmodel.uncertainty.profiles_sbmlsim: the data-only reference
with refinement rounds in sbmlsim; it builds the run's PEtab problem from model_spec/, so runs fitted before the move to
sbmlsim are profiled the same way), then the run's identifiability report (P1: phoskintime.networkmodel.utils.identifiability_report, the
runner's own): labels with the unstable-reference override (profiles/profile_reference_refinement.json), intervals,
the rebuild check (data term at θ̂ from the rebuild vs the fit's, model_spec/fit.json; a mismatch -> every label
"not assessed") and the exact fit-inside-interval verdict (DECISIONS_S3 1: data(θ̂_fit) − f_ref <= threshold holds
for every free parameter or for none; evaluated only with a passing rebuild check and a usable reference). The profile
settings (n_eff_rule, observation model) are the run's own (metadata.json); ``--cores`` are sbmlsim-core threads (default: all
available cores but one).

A finished run is not changed (D2 P6): the profiles of each run go to <out>/<run name>/ (profiles/ and plots/profile_likelihood/, the layout the runner uses in the run folder), with
<out>/<run name>_labels.csv, <out>/milestone_profiles.md and <out>/record.json (phoskintime.common.posthoc). <out> defaults to
<run>/analysis/profiles/ for a single run; any other folder must lie outside every run folder.

Entry points: ``main`` (command line), ``report`` / ``labels`` (report / label table of one run), ``base_label``.

Usage:

    pixi run phoskintime analyze profiles --runs <run1> [<run2> ...] [--out <folder>]
             [--cores N] [--indices 0,3,5] [--walk restarts|legacy] [--restarts 8]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def free_indices(run: Path) -> list[int]:
    """Indices of the free parameters of a run (upper bound > lower bound in ``model_spec/``).

    Args:
        run (Path): Run folder.

    Returns:
        list[int]: Parameter indices.
    """
    from phoskintime.networkmodel.fit.problem import read_arrays

    arrays = read_arrays(run)
    return [int(i) for i in np.flatnonzero(arrays["upper"] > arrays["lower"])]


BASE_LABELS = ("estimate (two-sided)", "upper limit only", "lower limit only", "not identifiable (flat)", "not assessed")


def base_label(label: str) -> str:
    """The label without its qualifiers ("(approximate: …)", "(lower side not assessed)"): the longest base it starts
    with. (A greedy regex on the last parenthesis also removed "(two-sided)" and "(flat)".)

    Args:
        label (str): Full label.

    Returns:
        str: The matching base label from ``BASE_LABELS``, or the label unchanged if none matches.
    """
    label = str(label)
    hits = [b for b in BASE_LABELS if label.startswith(b)]
    return max(hits, key=len) if hits else label


def fit_data_term(run: Path) -> float:
    """Data term of the fit at θ̂ (objective minus prior term), as recorded by the fit in ``model_spec/fit.json``.

    Args:
        run (Path): Run folder.

    Returns:
        float: The data term, NaN if the run has no fit.json (the rebuild check then fails).
    """
    from phoskintime.networkmodel.fit.problem import read_fit

    rec = read_fit(run)
    return float("nan") if rec is None else float(rec["data_term"])


def read_refinement(run: Path) -> dict | None:
    """The reference refinement record of the run's profiles (``profiles/profile_reference_refinement.json``).

    Args:
        run (Path): Run folder.

    Returns:
        dict | None: The record (``unstable_parameters``, ...), None if absent.
    """
    path = run / "profiles" / "profile_reference_refinement.json"
    return json.loads(path.read_text()) if path.is_file() else None


def report(run: Path, summary: pd.DataFrame, reference: dict, refinement: dict | None = None) -> dict:
    """The identifiability report of one run (``phoskintime.networkmodel.utils.identifiability_report``, as the runner uses it).

    Args:
        run (Path): Run folder (reads ``model_spec/`` and, without ``refinement``,
            ``profiles/profile_reference_refinement.json``).
        summary (pd.DataFrame): Profile summary with a ``parameter_name`` column.
        reference (dict): Profile reference (``f_ref``, ``threshold``; optional ``theta_ref``, ``status``,
            ``usable``, ``f_at_theta_hat``).
        refinement (dict | None): Refinement record; None reads it from the run folder.

    Returns:
        dict: The report (labels, table, fit_inside_interval, rebuild_check, note, meta, ...).
    """
    from phoskintime.networkmodel.utils import identifiability_report

    from phoskintime.networkmodel.fit.problem import read_arrays, read_spec

    names = list(read_spec(run)["parameter_names"])
    arrays = read_arrays(run)
    lo, hi, theta_hat = arrays["lower"], arrays["upper"], arrays["theta_hat"]
    if refinement is None:
        refinement = read_refinement(run)
    return identifiability_report(summary, reference, refinement, names, theta_hat, lo, hi,
                                  data_fit=fit_data_term(run))


def labels(run: Path, summary: pd.DataFrame, reference: dict, refinement: dict | None = None) -> pd.DataFrame:
    """Identifiability label, interval and fit-inside-interval verdict of every profiled parameter (P1: the same
    report as the runner's, ``phoskintime.networkmodel.utils.identifiability_report``).

    Values are on the physical scale (``logaddexp`` mapping). Parameters still beaten after the last refinement round
    are "not assessed (reference unstable)" without an interval; if the data term at θ̂ from the rebuild
    (``reference["f_at_theta_hat"]``) differs from the fit's (``model_spec/fit.json``) every label is "not
    assessed"; the fit-inside-interval verdict (one per run, repeated on every row) is None unless the rebuild check
    passes and the reference is usable. Data-only values and intervals are NaN without a usable reference.

    Args:
        run (Path): Run folder (see ``report``).
        summary (pd.DataFrame): Profile summary with a ``parameter_name`` column.
        reference (dict): Profile reference.
        refinement (dict | None): Refinement record; None reads it from the run folder.

    Returns:
        pd.DataFrame: One row per parameter: parameter, label, value_fit, value_data_only, lower, upper,
        n_usable_below, n_usable_above, fit_inside_interval, better_points, reference_status, reference_usable,
        rebuild_ok, note.
    """
    return report(run, summary, reference, refinement)["table"]


def main(argv=None) -> int:
    """Command-line entry point: profile every run and write the label CSVs and ``milestone_profiles.md``.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: Exit code 0.
    """
    from phoskintime.common.posthoc import PostHoc

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None,
                    help="output folder (default with one run: <run>/analysis/profiles; never inside a run otherwise)")
    ap.add_argument("--cores", type=int, default=None, help="sbmlsim-core threads (default: all available cores but one)")
    ap.add_argument("--indices", default="")
    ap.add_argument("--walk", choices=("restarts", "legacy"), default=None, help="default: the run's profile_walk")
    ap.add_argument("--restarts", type=int, default=None, help="restarts per step (default: the run's, 8)")
    args = ap.parse_args(argv)
    try:
        ph = PostHoc("profiles", runs=args.runs, out=args.out,
                     settings={"cores": args.cores, "indices": args.indices, "walk": args.walk,
                               "restarts": args.restarts})
    except ValueError as exc:
        ap.error(str(exc))
    with ph:
        _profile_runs(args, ph)
    return 0


def _profile_runs(args, ph) -> None:
    """Profile every run of ``args.runs`` into ``ph.dir`` (see ``main``)."""
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import run_profiles

    out = ph.dir
    md = ["# Milestone profiles (data-only profile likelihoods)", "",
          "| run | threshold | f_ref | reference status | two-sided | upper only | lower only | flat | not assessed | "
          "data term at θ̂ − f_ref | rebuild check | fit inside interval |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    notes = []
    for run in map(Path, args.runs):
        P.set_mode_from_run(run)
        idx = [int(i) for i in args.indices.split(",") if i.strip()] or free_indices(run)
        run_out = ph.path(run.name)
        res = run_profiles(run, idx, cores=args.cores, out_dir=run_out, walk=args.walk, restarts=args.restarts)
        ref = res.get("reference") or json.loads((run_out / "profiles" / "profile_reference.json").read_text())
        rep = report(run, res["summary"], ref, res.get("refinement"))
        tab = rep["table"]
        tab.to_csv(ph.path(f"{run.name}_labels.csv"), index=False)
        ph.result.setdefault("runs", {})[run.name] = {
            "profiles": str(run_out / "profiles"), "labels": str(out / f"{run.name}_labels.csv"),
            "walk": res.get("walk"),
            "rebuild_check": rep["rebuild_check"], "fit_inside_interval": rep["fit_inside_interval"],
            "label_counts": {k: int(v) for k, v in tab["label"].map(base_label).value_counts().items()}}
        c = tab["label"].map(base_label).value_counts()
        excess = rep["rebuild_check"]["data_terms_fit"] - float(ref["f_ref"]) if rep["rebuild_check"] else np.nan
        inside = rep["fit_inside_interval"]
        rebuild = "—" if rep["rebuild_check"] is None else ("ok" if rep["rebuild_check"]["ok"] else "mismatch")
        md.append(f"| {run.name} | {float(ref['threshold']):.4g} | {float(ref['f_ref']):.8g} | {ref.get('status')} | "
                  f"{c.get('estimate (two-sided)', 0)} | {c.get('upper limit only', 0)} | "
                  f"{c.get('lower limit only', 0)} | {c.get('not identifiable (flat)', 0)} | "
                  f"{c.get('not assessed', 0)} | {excess:.4g} ({excess / float(ref['threshold']):.2f} × threshold) | "
                  f"{rebuild} | {'not evaluated' if inside is None else inside} |")
        if rep["note"]:
            notes.append(f"- {run.name}: {rep['note']}")
    if notes:
        md += ["", "Notes:", ""] + notes
    ph.path("milestone_profiles.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[milestone_profiles] wrote {out / 'milestone_profiles.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
