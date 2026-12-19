"""Golden record of the exports of one model family on the synthetic network (no-hardcoding run, phase 0).

``tests/golden/capture.py`` records the model, the objective and the bounds. This module records what the exports
write from the same synthetic problem at θ_start, so that a change of the parameter layout, the layers or the
observation code cannot change an export unnoticed:

- ``petab.json``: every file of the PEtab v1 export (``exchange.petab.export_problem``, at θ_start, ``log_parameters``
  as the sbmlsim fit writes it, and without): the tables as text, the SBML model as its canonical math
  (``capture._sbml_math``), the YAML and ``phoskintime_reference.json`` with the temporary folder replaced by
  ``<tmp>``.

The record was captured at the head of phase 0 (``nh/phase0``, the code of 8e19c88), before any phase changed the
parameter layout. ``tests/test_golden_exports.py`` compares a fresh capture with ``tests/golden/exports/<family>/``;
regenerate only for an owner-approved change: ``python -m tests.golden.capture_exports``.

Synthetic inputs only (``phoskintime.networkmodel.run.example``); no real data.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tests.golden.capture import FAMILIES, ROOT, _config, _problem, _sbml_math

OUT = ROOT / "tests" / "golden" / "exports"


def _files(folder: Path, tmp: str) -> dict:
    out = {}
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        rel = f.relative_to(folder).as_posix()
        text = f.read_text(encoding="utf-8")
        if f.suffix == ".xml":
            out[rel] = _sbml_math(text)
        else:
            out[rel] = text.replace(tmp, "<tmp>")
    return out


def capture(family: str, out: Path) -> None:
    from phoskintime.networkmodel.exchange.petab import export_problem
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pkt_golden_exp_") as tmp:
        run = Path(tmp) / "run"
        prob = _problem(run, Path(os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"]))
        eff = load_run_settings(run)
        theta = np.asarray(prob.theta_start, float)
        rec = {}
        for name, log in (("linear", False), ("log", True)):
            folder = Path(tmp) / f"petab_{name}"
            export_problem(prob, theta, folder, eff=eff, label="golden", log_parameters=log)
            rec[name] = _files(folder, tmp)
    (out / "petab.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def run_family(family: str, out: Path, *, timeout: int = 1800) -> None:
    """Capture ``family`` in a fresh process (the family is fixed per process)."""
    with tempfile.TemporaryDirectory(prefix="pkt_golden_cfg_") as tmp:
        env = dict(os.environ, PHOSKINTIME_NETWORKMODEL_CONFIG=str(_config(Path(tmp), family)))
        res = subprocess.run([sys.executable, "-m", "tests.golden.capture_exports", "--family", family, "--out",
                              str(out), "--in-process"], cwd=ROOT, env=env, capture_output=True, text=True,
                             timeout=timeout)
    if res.returncode:
        raise RuntimeError(f"export capture of {family} failed:\n{res.stdout[-3000:]}\n{res.stderr[-6000:]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=FAMILIES, action="append")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    fams = a.family or list(FAMILIES)
    if a.in_process:
        assert len(fams) == 1
        capture(fams[0], a.out)
        return 0
    for fam in fams:
        run_family(fam, a.out / fam)
        print(f"captured {fam} -> {a.out / fam}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
