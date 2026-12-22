"""Golden record of PhosKinTime's numpy objective, row by row, at many θ (KNOWN_ISSUES V60).

V60 computes the structure of the objective's rows (the state positions and masks of each data row, its reference,
its normalisation) once per objective instead of once per row and evaluation. The owner's condition: the objective
stays bit-identical. This module records, per case and per θ, ``float.hex`` of the objective, the data term, the
prior term and every number of the breakdown, and a SHA-256 of each modality's predictions (the residual table's
``pred`` column, as float64 bytes), so that a test can compare the code after the change with the code before it.

The θ of a case: θ_start, the golden records' second θ (``capture._second_theta``) and 20 seeded draws, uniform
between the raw bounds of the free parameters (the fixed ones at θ_start).

The cases, on the example project (``run.example``, synthetic; ``api.problem``), each in its own process (the
family is fixed per process) and recorded in ``tests/golden/objective_rows/<case>.json``:

- the four shipped families (``models/<family>.toml``);
- ``models/examples/methylation_chain.toml`` (a generated form table) with an MS row in State ``me1`` (a pattern);
- the same file with ``[[observables.states]]`` (``me2`` relative to the protein) and an MS row in State ``me2``;
- the combinatorial family with State rows (``modified``, and a two-site pattern read from the preset's table);
- ``models/examples/observation_scale.toml`` (phospho relative to the protein, with scale and offset);
- ``models/examples/nuclear_transport.toml`` (species templates: the layer's view of the state);
- two conditions (``tests/test_multicondition.py``'s input set, ``MultiConditionObjective``): per condition its
  terms and predictions.

The record was captured at 9818788 (``feat/no-hardcoding``), before V60 changed the objective's code.
``tests/test_objective_rows_bit_identical.py`` compares a fresh capture; regenerate only for an owner-approved change
of the numbers: ``python -m tests.golden.capture_objective_rows``.
"""
from __future__ import annotations

from phoskintime.networkmodel.data.time_columns import parse_time_header  # time columns (N37)
import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from tests.golden.capture import FAMILIES, ROOT, _second_theta

OUT = ROOT / "tests" / "golden" / "objective_rows"
N_RANDOM = 20
SEED = 20261220
MODELS = ROOT / "models"
PHOSPHO = '''[[observables]]
layer = "phospho"
value = "sum(forms_with_site)"
normalise = "fold_change"
doc = "a site's occupancy: the sum of the forms that carry the site"
'''
ME2_RELATIVE = PHOSPHO + '''
[[observables.states]]
state = "me2"
normalise = "relative"
reference = "sum(forms)"
'''
CASES = (*FAMILIES, "methylation_me1", "methylation_me2_relative", "combinatorial_states", "observation_scale",
         "nuclear_transport", "two_conditions")


def _hex(x) -> str:
    return float(x).hex()


def _thetas(prob) -> list:
    """θ_start, the second θ and ``N_RANDOM`` seeded draws between the raw bounds of the free parameters."""
    start = np.asarray(prob.theta_start, float)
    lo, hi = np.asarray(prob.lower, float), np.asarray(prob.upper, float)
    free = ~np.asarray(prob.fixed_mask, bool) & np.isfinite(lo) & np.isfinite(hi)
    rng = np.random.default_rng(SEED)
    out = [start, _second_theta(prob)]
    for _ in range(N_RANDOM):
        th = start.copy()
        th[free] = lo[free] + rng.random(int(free.sum())) * (hi[free] - lo[free])
        out.append(th)
    return out


def _pred_hashes(objective, theta) -> dict:
    return {m: hashlib.sha256(np.ascontiguousarray(df["pred"].to_numpy(dtype=np.float64)).tobytes()).hexdigest()
            for m, df in sorted(objective.residual_table(theta).items())}


def _terms_hex(t: dict) -> dict:
    out = {k: _hex(t[k]) for k in ("objective", "data_term", "prior_term")}
    out["breakdown"] = {k: _hex(v) for k, v in sorted(t["breakdown"].items()) if not isinstance(v, dict)}
    per = t.get("per_condition") or {k: v for k, v in t["breakdown"].items() if isinstance(v, dict)}
    if per:
        out["per_condition"] = {c: {k: _hex(v) for k, v in sorted(b.items()) if not isinstance(v, dict)}
                                for c, b in sorted(per.items())}
    return out


def _at(prob, theta) -> dict:
    """The record of one θ: the prior-on objective's terms and the predictions (per condition with several)."""
    try:
        obj = prob.numpy_objective()
        rec = _terms_hex(obj.terms(theta))
        parts = getattr(obj, "parts", None)
        if parts is None:
            rec["pred_sha256"] = _pred_hashes(obj, theta)
        else:
            rec["pred_sha256"] = {str(cid): _pred_hashes(part, theta) for cid, part, _o in parts}
        return rec
    except Exception as exc:  # a θ the solver refuses: the error is the record
        return {"error": type(exc).__name__}


# ---- the cases ------------------------------------------------------------------------------------------------------

def _ms_with_state(conf: Path, work: Path, states, name: str) -> Path:
    """The example's MS table with a State column and, per (gene, site, state) of ``states``, one more row: that
    site's series in that state (``tests/test_state_reference.py``'s construction)."""
    import pandas as pd

    ms = pd.read_csv(conf.parent / "data" / "ms.csv")
    ms.insert(2, "State", "")
    xs = [c for c in ms.columns if parse_time_header(c) is not None]  # the time columns (N37)
    extra = []
    for k, (gene, site, state) in enumerate(states):
        row = ms[(ms.GeneID == gene) & (ms.Psite == site)].copy()
        assert len(row) == 1, (gene, site)
        row["State"] = state
        row[xs] = row[xs].to_numpy() * (0.5 + 0.1 * k) + 0.5
        extra.append(row)
    ms = pd.concat([ms, *extra], ignore_index=True)
    path = work / f"ms_{name}.csv"
    ms.to_csv(path, index=False)
    return path


def _methyl(work: Path, phospho: str, name: str) -> Path:
    text = (MODELS / "examples" / "methylation_chain.toml").read_text(encoding="utf-8")
    assert text.count(PHOSPHO) == 1
    path = work / f"methyl_{name}.toml"
    path.write_text(text.replace(PHOSPHO, phospho), encoding="utf-8")
    return path


def _two_sites(conf: Path):
    """(gene, first site, second site) of the first protein of the example's MS table with two sites."""
    import pandas as pd

    ms = pd.read_csv(conf.parent / "data" / "ms.csv")
    sites = ms[ms.Psite.fillna("").astype(str).ne("")].groupby("GeneID", sort=False)["Psite"].apply(list)
    for gene, s in sites.items():
        if len(s) >= 2:
            return str(gene), str(s[0]), str(s[1])
    raise AssertionError("the example has no protein with two measured sites")


def build(case: str, conf: Path, work: Path):
    """The problem of ``case`` (see the module docstring)."""
    from phoskintime.networkmodel.run import api

    work.mkdir(parents=True, exist_ok=True)
    if case in FAMILIES:
        args = ["--mechanism", str(MODELS / f"{case}.toml")]
    elif case == "methylation_me1":
        args = ["--mechanism", str(MODELS / "examples" / "methylation_chain.toml"),
                "--ms", str(_ms_with_state(conf, work, [("A", "S_1", "me1")], case))]
    elif case == "methylation_me2_relative":
        args = ["--mechanism", str(_methyl(work, ME2_RELATIVE, case)),
                "--ms", str(_ms_with_state(conf, work, [("A", "S_1", "me2")], case))]
    elif case == "combinatorial_states":
        gene, s1, s2 = _two_sites(conf)
        states = [(gene, s1, "modified"), (gene, s2, f"{s1}:unmodified+{s2}:modified")]
        args = ["--mechanism", str(MODELS / "combinatorial.toml"), "--ms", str(_ms_with_state(conf, work, states, case))]
    elif case == "observation_scale":
        args = ["--mechanism", str(MODELS / "examples" / "observation_scale.toml")]
    elif case == "nuclear_transport":
        args = ["--mechanism", str(MODELS / "examples" / "nuclear_transport.toml")]
    elif case == "two_conditions":
        from tests.test_multicondition import _write_two_condition_inputs

        paths = _write_two_condition_inputs(work / "data")
        args = [a for key, path in paths.items() for a in (f"--{key.replace('_', '-')}", str(path))]
    else:
        raise ValueError(case)
    logging.disable(logging.WARNING)
    try:
        # the records predate N18's per_layer default: v0.7.2's initial state
        return api.problem(conf, [*args, "--initial-condition-policy", "data"], work_dir=work / "work")
    finally:
        logging.disable(logging.NOTSET)


def capture_case(case: str, conf: Path, work: Path) -> dict:
    prob = build(case, conf, work / case)
    thetas = _thetas(prob)
    return {"n_theta": len(thetas), "theta_sha256": hashlib.sha256(np.concatenate(thetas).tobytes()).hexdigest(),
            "at": [_at(prob, th) for th in thetas]}


def example_config(work: Path, family: str = "distributive") -> Path:
    """The example project's config with ``default_model = family`` (the family is fixed per process: one process per
    case, as ``capture.py``)."""
    import re

    from phoskintime.networkmodel.run.example import write_example_project

    conf = write_example_project(work / "example")
    text, n = re.subn(r'(?m)^default_model\s*=.*$', f'default_model = "{family}"', conf.read_text(encoding="utf-8"),
                      count=1)
    assert n == 1
    conf.write_text(text, encoding="utf-8")
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    return conf


def _family(case: str) -> str:
    return case if case in FAMILIES else ("combinatorial" if case == "combinatorial_states" else "distributive")


def capture_in_process(case: str, out: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="pkt_golden_rows_", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        rec = capture_case(case, example_config(work, _family(case)), work)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def run_case(case: str, out_dir: Path, *, timeout: int = 600) -> Path:
    """Capture ``case`` in a fresh process into ``out_dir/<case>.json``.

    A case takes about 12 s; on PR #104's CI every case printed a traceback and then ran into the timeout (1800 s
    then), which pytest showed truncated. A timeout now raises with the child's whole output.
    """
    import subprocess

    out = Path(out_dir) / f"{case}.json"
    env = {k: v for k, v in os.environ.items() if k != "PHOSKINTIME_NETWORKMODEL_CONFIG"}
    try:
        res = subprocess.run([sys.executable, "-m", "tests.golden.capture_objective_rows", "--case", case, "--out",
                              str(out), "--in-process"], cwd=ROOT, env=env, capture_output=True, text=True,
                             timeout=timeout)
    except subprocess.TimeoutExpired as err:
        def text(b):
            return b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")
        raise RuntimeError(f"capture of {case} did not finish in {timeout} s:\n--- stdout ---\n"
                           f"{text(err.stdout)[-3000:]}\n--- stderr ---\n{text(err.stderr)[-12000:]}") from None
    if res.returncode:
        raise RuntimeError(f"capture of {case} failed:\n{res.stdout[-3000:]}\n{res.stderr[-6000:]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--case", choices=CASES, action="append")
    ap.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    cases = tuple(a.case or CASES)
    if a.in_process:
        assert len(cases) == 1
        capture_in_process(cases[0], a.out)
        return 0
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        for out in pool.map(lambda c: run_case(c, a.out), cases):
            print(f"captured {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
