"""KinOpt per-start ensemble (LK-1): one networkmodel fit per accepted KinOpt start, and the spread of the results.

KinOpt's α are not uniquely determined (vertex solutions; KNOWN_ISSUES N32): starts with nearly the same objective put
the weight on different kinases. This script reads the KinOpt run folder (General/multistart_params.npz,
General/multistart_summary.csv), selects the accepted starts within ``--tol`` of the best (phoskintime.networkmodel.data.io
kinopt_ensemble_members), runs the networkmodel runner once per start with
``--kinopt-alpha-source ensemble_member --kinopt-ensemble-member <id>`` (every other setting from ``--conf`` and the
extra runner flags), and writes:

- <out>/member_<id>/: each run's result folder;
- <out>/kinopt_ensemble_parameters.csv: fitted physical parameters per member (rows) and parameter (columns);
- <out>/kinopt_ensemble_summary.csv: per parameter mean, sd, min, max, relative range over the members, and the
  members' objective;
- <out>/kinopt_ensemble.md: the same as a table.

A member whose ``fitted_params_picked.json`` already exists is not rerun; a member whose runner fails is skipped.

Usage:

    pixi run phoskintime analyze kinopt-ensemble --conf config.toml --kinopt <workbook> \
        --kinopt-run-dir <KinOpt run folder> --out <folder> [--tol 0.01] [--max-members 20] [-- <runner flags>]

See Also:
    - [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)):
      [docs](https://bibymaths.github.io/KinOpt/)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def select_members(run_dir: str, tol: float, max_members: int | None) -> list[int]:
    """Accepted KinOpt starts within ``tol`` of the best, ordered by objective.

    Args:
        run_dir (str): KinOpt run folder (reads ``General/multistart_summary.csv``).
        tol (float): Tolerance passed to ``phoskintime.networkmodel.data.io.kinopt_ensemble_members``.
        max_members (int | None): Keep at most this many (the best first); ``None`` or 0 keeps all.

    Returns:
        list[int]: KinOpt start ids.
    """
    from phoskintime.networkmodel.data.io import kinopt_ensemble_members

    summary = pd.read_csv(Path(run_dir) / "General" / "multistart_summary.csv")
    members = kinopt_ensemble_members(summary.sort_values("start_id"), tol)
    order = summary.set_index("start_id").loc[members, "fun"].sort_values(kind="stable")
    members = [int(m) for m in order.index]
    return members[:max_members] if max_members else members


def flatten_parameters(fitted: dict, names: dict | None = None) -> dict:
    """{label: value} from fitted_params_picked.json (vector groups as `group[k]`).

    Args:
        fitted (dict): Parameter group to value or vector.
        names (dict | None): Optional labels per group (as from ``_labels``); used where available.

    Returns:
        dict: Flat label to float mapping.
    """
    out = {}
    for group, value in fitted.items():
        v = np.ravel(np.asarray(value, dtype=float))
        labels = (names or {}).get(group)
        for k, x in enumerate(v):
            out[labels[k] if labels and k < len(labels) else (group if v.size == 1 else f"{group}[{k}]")] = float(x)
    return out


def summarise(members: dict[int, dict], objectives: dict[int, float]) -> pd.DataFrame:
    """Per-parameter spread over the ensemble members.

    Args:
        members (dict[int, dict]): Member id to flat parameters (``flatten_parameters``).
        objectives (dict[int, float]): Member id to final objective.

    Returns:
        pd.DataFrame: One row per parameter with ``mean``, ``sd`` (ddof 1; 0 for one member), ``min``, ``max`` and
        ``relative_range`` ((max − min) / abs(mean); NaN if the mean is 0). ``attrs["objective"]`` holds the min, max
        and count of the objectives.
    """
    table = pd.DataFrame.from_dict(members, orient="index").sort_index()
    rows = []
    for col in table.columns:
        x = table[col].to_numpy(dtype=float)
        mean = float(np.mean(x))
        rows.append({"parameter": col, "mean": mean, "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
                     "min": float(np.min(x)), "max": float(np.max(x)),
                     "relative_range": float((np.max(x) - np.min(x)) / abs(mean)) if mean else float("nan")})
    out = pd.DataFrame(rows)
    obj = np.asarray([objectives[m] for m in sorted(objectives)], dtype=float)
    out.attrs["objective"] = {"min": float(obj.min()), "max": float(obj.max()), "n": int(obj.size)} if obj.size else {}
    return out


def _labels(run: Path) -> dict:
    """Parameter labels per group from the run's priors_resolved.csv (parameter order), if present.

    Groups ending in ``_hyper`` or ``_pool`` are skipped.

    Args:
        run (Path): Run folder.

    Returns:
        dict: Group to list of parameter names; empty if the file is missing.
    """
    p = run / "priors_resolved.csv"
    if not p.is_file():
        return {}
    pr = pd.read_csv(p)
    out: dict[str, list[str]] = {}
    for name, grp in zip(pr["parameter"], pr["group"]):
        if not str(grp).endswith(("_hyper", "_pool")):
            out.setdefault(str(grp), []).append(str(name))
    return out


def main(argv=None) -> int:
    """Command-line entry point; unknown arguments (after an optional ``--``) are passed to the runner.

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: 0 on success, 1 if no member finished.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--conf", required=True)
    ap.add_argument("--kinopt", required=True, help="KinOpt workbook (its run folder must belong to it)")
    ap.add_argument("--kinopt-run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--max-members", type=int, default=None)
    args, runner_flags = ap.parse_known_args(argv)
    runner_flags = [f for f in runner_flags if f != "--"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    members = select_members(args.kinopt_run_dir, args.tol, args.max_members)
    print(f"[kinopt_ensemble] {len(members)} members: {members}", flush=True)
    params, objectives = {}, {}
    for m in members:
        run = out / f"member_{m}"
        cmd = [sys.executable, "-m", "phoskintime.networkmodel.run.runner", "--conf", args.conf, "--kinopt", args.kinopt,
               "--kinopt-alpha-source", "ensemble_member", "--kinopt-run-dir", args.kinopt_run_dir,
               "--kinopt-ensemble-member", str(m), "--output-dir", str(run), *runner_flags]
        if not (run / "fitted_params_picked.json").is_file():
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"[kinopt_ensemble] member {m}: runner exited {rc}; skipped", flush=True)
                continue
        fitted = json.loads((run / "fitted_params_picked.json").read_text(encoding="utf-8"))
        params[m] = flatten_parameters(fitted, _labels(run))
        meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        best = (meta.get("multistart") or {}).get("starts") or []
        kept = [s for s in best if s.get("selected_best")]
        objectives[m] = float(kept[0]["final_objective"]) if kept else float("nan")
    if not params:
        print("[kinopt_ensemble] no member finished", flush=True)
        return 1
    table = pd.DataFrame.from_dict(params, orient="index").sort_index()
    table.insert(0, "objective", pd.Series(objectives))
    table.index.name = "kinopt_start"
    table.to_csv(out / "kinopt_ensemble_parameters.csv")
    summary = summarise(params, objectives)
    summary.to_csv(out / "kinopt_ensemble_summary.csv", index=False)
    lines = [f"# KinOpt per-start ensemble ({len(params)} members: {sorted(params)})", "",
             f"Objective over members: {summary.attrs.get('objective')}", "",
             "| parameter | mean | sd | min | max | relative range |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.parameter} | {r.mean:.4g} | {r.sd:.3g} | {r.min:.4g} | {r.max:.4g} | {r.relative_range:.3g} |"
              for r in summary.itertuples()]
    (out / "kinopt_ensemble.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[kinopt_ensemble] wrote {out / 'kinopt_ensemble_summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
