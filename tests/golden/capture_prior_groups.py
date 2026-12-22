"""Golden record of the prior term at many θ, over many priors (KNOWN_ISSUES V64).

V64 builds the prior's group structure (``Prior._groups``: the rows per family, scale and group, with their centre
and width arrays) once per prior instead of once per evaluation. The owner's condition: every number stays
bit-identical. This module records, per prior variant and per θ, ``float.hex`` of ``Prior.term``, of
``Prior.neg_log_density`` (likelihood variants), a SHA-256 of ``Prior.residuals`` (float64 bytes), and ``float.hex``
of the numpy objective's terms with that prior (``Objective.prior`` set to the variant: the objective's own prior
path, ``Objective.prior_terms``), and the prior-off objective.

The problem is the example project's (``run.example``, synthetic; distributive family) with its shipped prior; the θ
are those of ``capture_objective_rows`` (θ_start, the second θ, 20 seeded draws). The variants, built from the
shipped prior's rows:

- ``shipped`` (penalty, aggregation sum), ``mean`` (aggregation mean), ``likelihood`` (strength 1),
  ``likelihood_s2.5`` (strength 2.5), ``none`` (mode none: no term);
- ``mixed_penalty`` / ``mixed_likelihood``: the lognormal rows' families mixed (lognormal, halfnormal, normal on the linear and
  on the log scale, flat, hierarchical_lognormal for two groups), widths of 1 and not, some rows fixed and one fixed
  row kept in the term (``fixed_in_term``);
- ``eb_*``: one group in an empirical_bayes pool, before and after ``with_pool_values`` (the update empirical Bayes
  makes), penalty and likelihood, and ``eb_independent`` (``Prior.independent``);
- ``fixed_tau``: one group in a fixed_tau pool with its hyperparameter (penalty; ``term`` with ``hyper_physical``);
- ``laplacian_penalty`` / ``laplacian_likelihood``: a [[laplacian]] term on one group's first rows.

Captured at 2fbac09 + a90014c (``nh3/fixes``), before V64 changed ``fit/priors.py``.
``tests/test_prior_groups_bit_identical.py`` compares a fresh capture; regenerate only for an owner-approved change of
the numbers: ``python -m tests.golden.capture_prior_groups``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.golden.capture import ROOT

OUT = ROOT / "tests" / "golden" / "prior_groups" / "distributive.json"


def _hex(x):
    return None if x is None else float(x).hex()


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def _groups_of(rows) -> list:
    seen = []
    for r in rows:
        if r["group"] not in seen:
            seen.append(r["group"])
    return seen


def _copy(rows):
    return [dict(r) for r in rows]


def _mixed(rows):
    rows = _copy(rows)
    groups = _groups_of(rows)
    hier = set(groups[1:3])
    for k, r in enumerate(rows):
        if r["family"] != "lognormal" or not np.isfinite(float(r["center"])):
            continue  # the shipped flat and log-uniform rows stay as they are
        if r["group"] in hier:
            r.update(family="hierarchical_lognormal", scale="log", hyper_width=0.4 + 0.1 * (groups.index(r["group"])),
                     width=0.6 if k % 2 else 1.0)
            continue
        kind = k % 6
        if kind == 1:
            r.update(family="halfnormal", scale="linear", width=0.7)
        elif kind == 2:
            r.update(family="normal", scale="linear", width=0.5 * float(r["center"]) + 0.1)
        elif kind == 3:
            r.update(family="normal", scale="log", width=1.0)
        elif kind == 4:
            r.update(family="flat")
        if k % 7 == 5:
            r["fixed"] = True
        if k % 11 == 3:
            r.update(fixed=True, fixed_in_term=True)
    return rows


def _pooled(rows, pooling, group):
    rows = _copy(rows)
    for r in rows:
        if r["group"] == group and not r.get("fixed"):
            r.update(pooling=pooling, pool=group)
    return rows


def variants(prior) -> dict:
    """{name: (Prior, hyper_physical or None)} (see the module docstring)."""
    groups = _groups_of(prior.rows)
    g_eb, g_ft, g_lap = groups[2 % len(groups)], groups[0], groups[3 % len(groups)]
    lik = replace(prior, mode="likelihood", strength=1.0)
    out = {"shipped": (prior, None), "mean": (replace(prior, aggregation="mean"), None), "likelihood": (lik, None),
           "likelihood_s2.5": (replace(prior, mode="likelihood", strength=2.5), None),
           "none": (replace(prior, mode="none"), None)}
    mixed = _mixed(prior.rows)
    out["mixed_penalty"] = (replace(prior, rows=mixed), None)
    out["mixed_likelihood"] = (replace(lik, rows=_copy(mixed), strength=1.7), None)
    eb = replace(prior, rows=_pooled(prior.rows, "empirical_bayes", g_eb))
    for r in eb.rows:
        if r.get("pool"):
            r["independent"] = {key: r[key] for key in ("center", "width", "source")}
    out["eb_before"] = (eb, None)
    out["eb_updated_penalty"] = (eb.with_pool_values({g_eb: (0.3, 0.8)}, iteration=2), None)
    out["eb_updated_likelihood"] = (replace(eb, mode="likelihood", strength=1.0).with_pool_values({g_eb: (-0.7, 1.3)}),
                                    None)
    out["eb_independent"] = (eb.with_pool_values({g_eb: (0.3, 0.8)}).independent(), None)
    hyper_rows = [{"parameter": f"{g_ft}_hyper[mu]", "group": f"{g_ft}_hyper", "pool": g_ft, "center": 0.2,
                   "width": 1.5, "hyper_width": 0.6, "lower": 1e-3, "upper": 1e3}]
    out["fixed_tau"] = (replace(prior, rows=_pooled(prior.rows, "fixed_tau", g_ft), hyper_rows=hyper_rows),
                        np.array([1.7]))
    members = [r["parameter"] for r in prior.rows if r["group"] == g_lap and not r.get("fixed")][:5]
    edges = [[a, b, 0.5 + 0.25 * j] for j, (a, b) in enumerate(zip(members, members[1:]))]
    lap = [{"group": g_lap, "graph": "chain", "lam": 0.8, "source": "golden", "edges": edges}]
    out["laplacian_penalty"] = (replace(prior, laplacian=lap), None)
    out["laplacian_likelihood"] = (replace(lik, laplacian=lap), None)
    return out


def _at(obj, prior, hyper, theta) -> dict:
    rates = np.asarray(obj.P.to_physical_np(np.asarray(theta, float)[: obj.n_model]), float)
    rec = {}
    try:
        rec["term"] = _hex(prior.term(rates, hyper) if hyper is not None else prior.term(rates))
        rec["residuals"] = _sha(prior.residuals(rates))
        if prior.mode == "likelihood":
            rec["nld"] = _hex(prior.neg_log_density(rates, strength=prior.strength))
    except Exception as exc:  # noqa: BLE001
        rec["error"] = type(exc).__name__
    if hyper is None:  # the objective's own prior path (no fixed_tau tail in this θ)
        saved = obj.prior
        obj.prior = prior if prior.active else None
        try:
            t = obj.terms(theta)
            rec["objective"] = {k: _hex(t[k]) for k in ("objective", "data_term", "prior_term")}
        except Exception as exc:  # noqa: BLE001
            rec["objective"] = {"error": type(exc).__name__}
        finally:
            obj.prior = saved
    return rec


def capture_in_process(out: Path) -> None:
    from tests.golden.capture_objective_rows import _thetas, build, example_config

    with tempfile.TemporaryDirectory(prefix="pkt_golden_prior_", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        prob = build("distributive", example_config(work, "distributive"), work / "distributive")
        thetas = _thetas(prob)
        obj = prob.numpy_objective()
        off = prob.numpy_objective(prior_off=True)
        rec = {"n_theta": len(thetas), "theta_sha256": hashlib.sha256(np.concatenate(thetas).tobytes()).hexdigest(),
               "prior_off": [_hex(off.value(th)) for th in thetas], "variants": {}}
        for name, (prior, hyper) in variants(prob.prior).items():
            rec["variants"][name] = [_at(obj, prior, hyper, th) for th in thetas]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def run(out: Path, *, timeout: int = 1800) -> Path:
    """Capture in a fresh process into ``out``."""
    import subprocess

    env = {k: v for k, v in os.environ.items() if k != "PHOSKINTIME_NETWORKMODEL_CONFIG"}
    res = subprocess.run([sys.executable, "-m", "tests.golden.capture_prior_groups", "--out", str(out), "--in-process"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    if res.returncode:
        raise RuntimeError(f"capture failed:\n{res.stdout[-3000:]}\n{res.stderr[-6000:]}")
    return Path(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.in_process:
        logging.disable(logging.WARNING)
        capture_in_process(a.out)
    else:
        print(f"captured {run(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
