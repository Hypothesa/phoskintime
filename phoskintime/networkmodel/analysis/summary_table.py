"""Summary table of finished networkmodel runs (S8 summary table; E3 side-by-side of optimizers).

One row per run (``--runs label=folder ...``), read from the run's files only (no refit):
objective (kept start); optimizer; starts converged / near-converged / not converged; accepted starts and
KKT verdicts (KinOpt/TFOpt acceptance record, final phase A4); the kept start's KKT stationarity; fit wall time
(metadata timestamp → fitted_params_picked.json); observation model, options that differ from the defaults; and, when
labels exist (a milestone labels CSV ``<labels-dir>/<run folder name>_labels.csv``, else the identifiability labels in
the run's metadata.json), the label counts and, from the CSV, the fit-inside-interval verdict. N32: a c_k fixed because its KinOpt weights are ≈ 0 is annotated "set by the KinOpt
weight (N32)".

Writes <out>.md and <out>.csv.

Entry points: ``main`` (command line) and ``run_row`` (one run).

Usage:

    pixi run phoskintime analyze summary --runs B4=<run> B4-slsqp=<run> ... --out <path stem>
             [--labels-dir <milestone out>]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def _wall_time(run: Path, meta: dict) -> float:
    """Seconds from the metadata timestamp to the modification time of fitted_params_picked.json (NaN if unknown)."""
    end = run / "fitted_params_picked.json"
    try:
        start = datetime.fromisoformat(meta["timestamp"]).timestamp()
        return float(end.stat().st_mtime - start) if end.is_file() else float("nan")
    except Exception:
        return float("nan")


def run_row(label: str, run: Path, labels_dir: Path | None) -> dict:
    """One summary row for a run, read from its ``metadata.json`` (and the labels CSV, if any).

    Args:
        label (str): Row label.
        run (Path): Run folder.
        labels_dir (Path | None): Folder with ``<run folder name>_labels.csv`` from the milestone profiles.

    Returns:
        dict: Column name to value.
    """
    from phoskintime.networkmodel.run.options import OPTIONS

    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    eff = meta.get("effective_settings") or {}
    ms = meta.get("multistart") or {}
    starts = ms.get("starts") or []
    kept = next((s for s in starts if s.get("selected_best")), {})
    status = pd.Series([s.get("convergence_status") for s in starts]).value_counts().to_dict() if starts else {}
    opts = eff.get("options") or {}
    nondefault = {o.key: opts[o.key] for o in OPTIONS if o.key in opts and opts[o.key] != o.default}
    row = {"run": label, "folder": str(run), "optimizer": eff.get("optimizer"),
           "observation_model": opts.get("observation_model", "linear_fc_mse"),
           "objective": kept.get("final_objective"), "n_starts": len(starts),
           "converged": status.get("converged", 0), "near_converged": status.get("near_converged", 0),
           "not_converged": status.get("not_converged", 0) + status.get("failed", 0),
           "accepted": sum(bool(s.get("accepted")) for s in starts),
           "kkt_passed": sum(bool(s.get("kkt_passed")) for s in starts),
           "kept_kkt_stationarity": kept.get("kkt_stationarity"), "kept_kkt_residual": kept.get("kkt_residual"),
           "selection_rule": ms.get("selection_rule"), "wall_time_s": _wall_time(run, meta),
           "options_not_default": json.dumps(nondefault, sort_keys=True)}
    zi = meta.get("zero_influence") or {}
    row["set_by_kinopt_weight"] = ", ".join(f"{p} (N32)" for p in zi.get("set_by_kinopt_weight", []))
    lab = None
    if labels_dir is not None and (labels_dir / f"{run.name}_labels.csv").is_file():
        lab = pd.read_csv(labels_dir / f"{run.name}_labels.csv")
    elif ((meta.get("parameter_status") or {}).get("identifiability") or {}).get("labels"):
        lab = pd.DataFrame({"label": list(meta["parameter_status"]["identifiability"]["labels"].values())})
    if lab is not None and len(lab):
        from phoskintime.networkmodel.analysis.milestone_profiles import base_label

        c = lab["label"].astype(str).map(base_label).value_counts()
        row.update({"two_sided": int(c.get("estimate (two-sided)", 0)), "upper_only": int(c.get("upper limit only", 0)),
                    "lower_only": int(c.get("lower limit only", 0)), "flat": int(c.get("not identifiable (flat)", 0)),
                    "not_assessed": int(c.get("not assessed", 0))})
        if "fit_inside_interval" in lab:
            row["fit_inside_interval"] = bool(lab["fit_inside_interval"].all())
    return row


def main(argv=None) -> int:
    """Command-line entry point: write ``<out>.csv`` and ``<out>.md`` and print the Markdown table.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: Exit code 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="label=folder")
    ap.add_argument("--out", required=True, help="output path stem (.md and .csv are added)")
    ap.add_argument("--labels-dir", default=None)
    args = ap.parse_args(argv)
    rows = []
    for item in args.runs:
        label, _, folder = item.partition("=")
        rows.append(run_row(label, Path(folder or label), Path(args.labels_dir) if args.labels_dir else None))
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    cols = [c for c in ("run", "optimizer", "observation_model", "objective", "n_starts", "converged",
                        "near_converged", "not_converged", "accepted", "kkt_passed", "kept_kkt_stationarity",
                        "wall_time_s", "two_sided", "upper_only", "lower_only", "flat", "not_assessed",
                        "fit_inside_interval", "set_by_kinopt_weight", "options_not_default") if c in df]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.10g}" if isinstance(v, float) else str(v))
                                       for v in r) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
