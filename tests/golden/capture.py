"""Golden record of one model family on the synthetic network (mechanism v2 refactor, step 1).

The mechanism-format-2 work must not change a number of the four shipped families. This module writes, for one family,
everything that would show a change, as JSON (Python's float repr round-trips, so the values are exact):

- ``sbml.json``: the SBML model's math, canonicalised -- every species, compartment and parameter with its initial
  value, every assignment and rate rule, every reaction with its reactants, products and kinetic law, each formula
  written by libSBML's L3 infix writer, everything sorted by id;
- ``rhs.json``: the state order, dy/dt and roadrunner's full Jacobian at two points (the data initial state at the
  first solver time, and the trajectory's state at a later solver time between kinase knots), at θ_start;
- ``objective.json``: objective, data term, prior term and breakdown at θ_start and at a second fixed θ;
- ``observables.json``: the predicted observables of each fitted modality at θ_start;
- ``bounds.json``: parameter names, raw lower/upper bounds, the design bounds, the fixed mask and the physical
  design bounds per group (``utils.calculate_bio_bounds``);
- ``s_rates.json``: ``S_rates_picked.csv`` as ``export_S_rates`` writes it.

The family is read once from the config into module constants (``run.config.MODEL``), so each family is captured in
its own process: ``python -m tests.golden.capture --family sequential --out DIR``. ``tests/test_golden_mechanism.py``
runs this for each family and compares with ``tests/golden/v0_7_1/<family>/``; ``--write`` there (or this module
alone) regenerates the record, which only an approved change of the numbers may do.

Synthetic inputs only (``phoskintime.networkmodel.run.example``); no real data.
"""
from __future__ import annotations

from phoskintime.networkmodel.run.example import example_config_text
import argparse
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")


def _floats(a) -> list:
    return [float(x) for x in np.asarray(a, dtype=float).ravel()]


def _config(tmp: Path, family: str, *, pre_v29: bool = False) -> Path:
    text = example_config_text()
    text, n = re.subn(r'(?m)^default_model\s*=.*$', f'default_model = "{family}"', text, count=1)
    assert n == 1
    if pre_v29:  # the behaviour before V29: a TF without data becomes its own state (tests/golden/pre_v29)
        text, n = re.subn(r'(?m)^\[networkmodel\]\n', '[networkmodel]\ndata_drive_fallback = "state"\n', text, count=1)
        assert n == 1
    path = tmp / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _problem(run: Path, conf: Path):
    """The synthetic problem built in this process as the runner builds it (as tests/test_problem.py does)."""
    from phoskintime.networkmodel.fit import problem as pm
    from phoskintime.networkmodel.fit.posterior_objective import build_run_system, live_settings
    from phoskintime.networkmodel.run.example import write_inputs
    from phoskintime.networkmodel.run.runner import _record_effective_settings, initialize_run_contract, \
        parse_runtime_args

    p = write_inputs(run / "in")
    argv = ["--conf", str(conf), "--output-dir", str(run), "--cores", "1",
            "--initial-condition-policy", "data",  # the records predate N18's per_layer default (v0.7.2's start)
            *[x for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt")
              for x in (f"--{k.replace('_', '-')}", str(p[k]))]]
    args, _ = parse_runtime_args(argv)
    args.prior_file = str(ROOT / "configs" / "priors_lognormal.toml")
    args = initialize_run_contract(args)
    log = logging.getLogger("golden")
    net = build_run_system(args, {}, live_settings(args), log=log)
    prob = pm.build_problem(net, live_settings(args), lambdas={"protein": args.lambda_protein, "rna": args.lambda_rna,
                                                               "phospho": args.lambda_phospho,
                                                               "prior": args.lambda_prior},
                            optimizer="sbmlsim least_squares", max_iter=0, seed=args.seed, log=log)
    args.baseline_times = dict(net.sys.baseline_times)
    _record_effective_settings(args, prob.custom_bounds, prob.slices, prob.lower, prob.upper, net.weight_cfg)
    pm.fit_prior(prob, args, output_dir=run, log=log)
    return prob


def _sbml_math(sbml: str) -> dict:
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    m = doc.getModel()
    f = libsbml.formulaToL3String

    def value(x, attr):
        return float(getattr(x, attr)()) if getattr(x, f"isSet{attr[3:]}")() else None

    out = {
        "compartments": {c.getId(): value(c, "getSize") for c in m.getListOfCompartments()},
        "species": {s.getId(): {"initial_amount": value(s, "getInitialAmount"),
                                "initial_concentration": value(s, "getInitialConcentration"),
                                "boundary": bool(s.getBoundaryCondition()), "constant": bool(s.getConstant())}
                    for s in m.getListOfSpecies()},
        "parameters": {p.getId(): {"value": value(p, "getValue"), "constant": bool(p.getConstant())}
                       for p in m.getListOfParameters()},
        "initial_assignments": {a.getSymbol(): f(a.getMath()) for a in m.getListOfInitialAssignments()},
        "rules": {r.getVariable(): {"type": r.getElementName(), "math": f(r.getMath())} for r in m.getListOfRules()},
        "functions": {d.getId(): f(d.getMath()) for d in m.getListOfFunctionDefinitions()},
        "events": len(m.getListOfEvents()),
        "reactions": {},
    }
    for r in m.getListOfReactions():
        out["reactions"][r.getId()] = {
            "reversible": bool(r.getReversible()),
            "reactants": sorted((s.getSpecies(), float(s.getStoichiometry())) for s in r.getListOfReactants()),
            "products": sorted((s.getSpecies(), float(s.getStoichiometry())) for s in r.getListOfProducts()),
            "modifiers": sorted(s.getSpecies() for s in r.getListOfModifiers()),
            "law": f(r.getKineticLaw().getMath()) if r.isSetKineticLaw() else None,
            "local": {p.getId(): float(p.getValue()) for p in r.getKineticLaw().getListOfLocalParameters()}
            if r.isSetKineticLaw() else {},
        }
    return {k: (dict(sorted(v.items())) if isinstance(v, dict) else v) for k, v in out.items()}


def _second_theta(prob) -> np.ndarray:
    """A fixed second point: 37 % of the way from the lower to the upper raw bound (θ_start where fixed or unbounded)."""
    th = np.asarray(prob.theta_start, float).copy()
    lo, hi = np.asarray(prob.lower, float), np.asarray(prob.upper, float)
    free = ~np.asarray(prob.fixed_mask, bool) & np.isfinite(lo) & np.isfinite(hi)
    th[free] = lo[free] + 0.37 * (hi[free] - lo[free])
    return th


def capture(family: str, out: Path) -> None:
    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.run import config as rc
    from phoskintime.networkmodel.run.export import export_S_rates
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    expected = FAMILIES.index(family)
    assert int(rc.MODEL) == (4 if expected == 3 else expected), (family, rc.MODEL)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pkt_golden_") as tmp:
        run = Path(tmp) / "run"
        prob = _problem(run, Path(os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"]))
        obj = prob.numpy_objective()
        theta = np.asarray(prob.theta_start, float)
        t, Y = obj.trajectory(theta)
        sysm = prob.sys
        mdl = model_of(sysm)
        with sysm.hold():
            sysm.update(**unpack_params(theta[: obj.n_model], prob.slices))
            points = []
            k = min(len(t) - 1, max(1, len(t) // 2))
            for ti, yi in ((float(t[0]), sysm.data_y0()), (float(t[k]), Y[k])):
                dy = mdl.rates(sysm, ti, yi)
                J = np.asarray(mdl.rr.getFullJacobian(), float)[np.ix_(mdl._order, mdl._order)]
                points.append({"t": ti, "y": _floats(yi), "dydt": _floats(dy), "jacobian": [_floats(r) for r in J]})
            export_S_rates(sysm, sysm.idx, str(run), filename="S_rates_picked.csv", long=True)
        s_rates = (run / "S_rates_picked.csv").read_text(encoding="utf-8")

        preds = predict_observables(Y, prob.loss_data, prob.data_mode)
        th2 = _second_theta(prob)
        records = {
            "sbml.json": _sbml_math(mdl.sbml),
            "rhs.json": {"state_map": list(mdl.state_map), "points": points},
            "objective.json": {"theta_start": _floats(theta), "theta_2": _floats(th2),
                               "at_theta_start": prob.terms(theta), "at_theta_2": prob.terms(th2)},
            "observables.json": {"times": _floats(t),
                                 "modalities": {m: {"pred": _floats(p), "obs": _floats(o), "w": _floats(w)}
                                                for m, (p, o, w) in preds.items()}},
            "bounds.json": {"parameter_names": list(prob.parameter_names), "lower": _floats(prob.lower),
                            "upper": _floats(prob.upper), "design_lower": _floats(prob.design_lower),
                            "design_upper": _floats(prob.design_upper),
                            "fixed_mask": [bool(x) for x in np.asarray(prob.fixed_mask)],
                            "custom_bounds": {str(g): [float(v) for v in np.asarray(b, float).ravel()]
                                              for g, b in sorted(prob.custom_bounds.items())}},
            "s_rates.json": {"csv": s_rates},
        }
    for name, rec in records.items():
        (out / name).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def run_family(family: str, out: Path, *, timeout: int = 1800, pre_v29: bool = False) -> None:
    """Capture ``family`` in a fresh process (the family is fixed per process).

    ``pre_v29``: capture as before V29 (``tests/golden/pre_v29``): ``data_drive_fallback = "state"`` and the V29
    refusal of an unregulated TF in its own state lifted by the test-only environment variable
    ``tf_orphans.PRE_V29_ENV`` (owner decision 2026-12-22: the old behaviour stays checkable; no config key)."""
    import subprocess

    from phoskintime.networkmodel.data.tf_orphans import PRE_V29_ENV

    with tempfile.TemporaryDirectory(prefix="pkt_golden_cfg_") as tmp:
        env = dict(os.environ, PHOSKINTIME_NETWORKMODEL_CONFIG=str(_config(Path(tmp), family, pre_v29=pre_v29)))
        env.pop(PRE_V29_ENV, None)
        if pre_v29:
            env[PRE_V29_ENV] = "1"
        res = subprocess.run([sys.executable, "-m", "tests.golden.capture", "--family", family, "--out", str(out),
                              "--in-process"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    if res.returncode:
        raise RuntimeError(f"golden capture of {family} failed:\n{res.stdout[-3000:]}\n{res.stderr[-6000:]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=FAMILIES, action="append")
    ap.add_argument("--out", type=Path, default=ROOT / "tests" / "golden" / "v0_7_1")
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
