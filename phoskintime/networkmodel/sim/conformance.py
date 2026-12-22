"""The conformance suite (#96): every runtime must reproduce the golden trajectories.

``golden/`` holds the SBML models of small synthetic networks of every model family (invented rates) and the
reference trajectories of a fixed set of experiments, computed with libroadrunner, the engine PhosKinTime fits
with. A runtime passes when every trajectory agrees within ``TOLERANCE_REL`` of the largest value of the scenario.
Runtimes: ``roadrunner`` (PhosKinTime's own), ``sbmlsim`` (local experiments) and ``browser`` (the WebAssembly
engine under Node.js; skipped, and reported as skipped, without Node.js). ``tools/build_sim_golden.py`` rebuilds
the golden files when the model's mathematics changes on purpose.

See Also:
    - [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)):
      [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html)
    - [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026):
      [docs](https://matthiaskoenig.github.io/sbmlsim-core/), [tutorial](https://matthiaskoenig.github.io/sbmlsim-core/simulating/)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.sim.experiments import Experiment, apply_structure, parameter_changes, read_spec, times_for
from phoskintime.networkmodel.sim.model import FittedModel, load
from phoskintime.networkmodel.sim.run import TOLERANCES, outputs, simulate
from phoskintime.networkmodel.sim.web import WebError, node, simulate_node

GOLDEN = Path(__file__).resolve().parent / "golden"
MODELS = ("distributive", "sequential", "combinatorial", "saturation")
RUNTIMES = ("roadrunner", "sbmlsim", "browser")
TOLERANCE_REL = 1e-6


def simulate_roadrunner(model: FittedModel, exp: Experiment) -> dict:
    """``{scenario: values (time x variable)}`` of an experiment in libroadrunner (segments between timed changes)."""
    import roadrunner

    variables = outputs(model)
    out = {}
    for scenario, perts in exp.scenarios():
        rr = roadrunner.RoadRunner(apply_structure(model, perts))
        rr.integrator.relative_tolerance = TOLERANCES["relative_tolerance"]
        rr.integrator.absolute_tolerance = TOLERANCES["absolute_tolerance"]
        rr.integrator.maximum_num_steps = 100000
        before, timed = parameter_changes(model, perts)
        times = sorted({float(t) for t in times_for(exp, model)} | {0.0})
        for pid, v in before.items():
            rr.setValue(pid, v)
        cuts = [(t, v) for t, v in timed if t < times[-1]]
        edges = [0.0, *[t for t, _ in cuts], times[-1]]
        rows = {}
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            if k:
                for pid, v in cuts[k - 1][1].items():
                    rr.setValue(pid, v)
            grid = sorted({lo, hi, *[t for t in times if lo <= t <= hi]})
            res = np.asarray(rr.simulate(times=grid, selections=["time", *variables]))
            for r in res:
                rows[float(r[0])] = r[1:]
        out[scenario] = np.asarray([rows[min(rows, key=lambda x: abs(x - t))] for t in times])
    return out


def _run(runtime: str, model: FittedModel, experiments) -> dict:
    variables = outputs(model)
    if runtime == "roadrunner":
        return {k: v for e in experiments for k, v in simulate_roadrunner(model, e).items()}
    if runtime == "sbmlsim":
        t = simulate(model, experiments).trajectories
        return {s: g.pivot(index="time", columns="variable", values="value")[variables].to_numpy(float)
                for s, g in t.groupby("scenario")}
    return {r["scenario"]: r["values"] for r in simulate_node(model, experiments)}


def golden_experiments(name: str) -> list:
    """The experiments of a golden model."""
    return read_spec(GOLDEN / f"{name}.experiments.json")


def run(runtimes=RUNTIMES, models=MODELS) -> pd.DataFrame:
    """Run the suite: one row per runtime, model and scenario with ``max_rel_diff``, ``ok`` and ``note``."""
    rows = []
    for name in models:
        model = load(GOLDEN / f"{name}.xml")
        experiments = golden_experiments(name)
        ref = pd.read_csv(GOLDEN / f"{name}.reference.csv")
        variables = outputs(model)
        for runtime in runtimes:
            if runtime == "browser" and node() is None:
                rows.append({"runtime": runtime, "model": name, "scenario": "*", "max_rel_diff": np.nan, "ok": None,
                             "note": "skipped: Node.js not installed"})
                continue
            try:
                got = _run(runtime, model, experiments)
            except (WebError, RuntimeError, ValueError) as exc:
                rows.append({"runtime": runtime, "model": name, "scenario": "*", "max_rel_diff": np.nan, "ok": False,
                             "note": str(exc)[:300]})
                continue
            for scenario, g in ref.groupby("scenario"):
                want = g.pivot(index="time", columns="variable", values="value")[variables].to_numpy(float)
                have = got.get(scenario)
                if have is None or have.shape != want.shape:
                    rows.append({"runtime": runtime, "model": name, "scenario": scenario, "max_rel_diff": np.nan,
                                 "ok": False, "note": "scenario or shape missing"})
                    continue
                d = float(np.max(np.abs(have - want)) / max(float(np.max(np.abs(want))), 1e-300))
                rows.append({"runtime": runtime, "model": name, "scenario": scenario, "max_rel_diff": d,
                             "ok": bool(d <= TOLERANCE_REL), "note": ""})
    return pd.DataFrame(rows)
