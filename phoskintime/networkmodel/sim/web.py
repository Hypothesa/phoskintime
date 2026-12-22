"""The browser engine (#95): the fitted SBML model compiled to WebAssembly with sbmlsim-core.

``compile_web`` writes, into a folder, everything a page needs to simulate the model offline: ``model.wasm`` and
``model.json`` (the compiled model), ``engine.wasm`` and ``mathlib.wasm`` (the engine), ``sbmlsim-core.js`` (its
JavaScript host) and ``THIRD_PARTY.md`` (the engine's notices). The model definition stays the run's SBML model.
``simulate_node`` runs an experiment in that engine under Node.js (when installed), the way a browser runs it; the
conformance suite and the go/no-go check compare it with sbmlsim.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/webapp/)
    - [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026):
      [docs](https://matthiaskoenig.github.io/sbmlsim-core/), [tutorial](https://matthiaskoenig.github.io/sbmlsim-core/simulating/)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from phoskintime.networkmodel.sim.experiments import Experiment, apply_structure, parameter_changes, times_for
from phoskintime.networkmodel.sim.model import FittedModel, load
from phoskintime.networkmodel.sim.run import TOLERANCES, _simulation, outputs, simulate

_RUNNER = """
const fs = require('fs');
const core = require('./host.cjs');
const read = (n) => fs.readFileSync(__dirname + '/' + n);
(async () => {
  const runtime = await core.createRuntime({engine: read('engine.wasm'), mathlib: read('mathlib.wasm')});
  const out = [];
  for (const job of JSON.parse(read('jobs.json'))) {
    const instance = await runtime.instantiate(read(job.wasm), read(job.description).toString());
    let table; const t0 = process.hrtime.bigint();
    for (let i = 0; i < job.repeat; i++) table = instance.simulate(job.request);
    out.push({columns: table.columns, nRows: table.nRows, values: Array.from(table.values),
              ms: Number(process.hrtime.bigint() - t0) / 1e6 / job.repeat});
  }
  process.stdout.write(JSON.stringify(out));
})().catch((e) => { console.error(e.message || e); process.exit(1); });
"""


class WebError(RuntimeError):
    """A model that the browser engine cannot compile or run."""


def node() -> str | None:
    """The Node.js executable, or None."""
    return shutil.which("node")


def _compiled(sbml: str):
    from sbmlsim.webapp.compile import compile_sbml

    try:
        return compile_sbml(sbml)
    except Exception as exc:  # the compiler names the feature it refuses
        raise WebError(f"the browser engine cannot compile the model: {exc}") from exc


def compile_web(model, out) -> Path:
    """Write the browser engine of a model into the folder ``out`` (see the module docstring).

    See Also:
        - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
          [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/webapp/)
        - [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026):
          [docs](https://matthiaskoenig.github.io/sbmlsim-core/), [tutorial](https://matthiaskoenig.github.io/sbmlsim-core/simulating/)
    """
    import sbmlsim_core
    from sbmlsim_core import web

    model = model if isinstance(model, FittedModel) else load(model)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    compiled = _compiled(model.sbml)
    runtime = sbmlsim_core.runtime_wasm()
    (out / "model.wasm").write_bytes(compiled.wasm)
    (out / "model.json").write_text(compiled.description, encoding="utf-8")
    (out / "engine.wasm").write_bytes(runtime["engine"])
    (out / "mathlib.wasm").write_bytes(runtime["mathlib"])
    # the renderer of the panels: without it sbmlsim-web waits for a renderer and draws nothing
    (out / "plot.wasm").write_bytes(sbmlsim_core.plot_wasm())
    (out / "sbmlsim-core.js").write_text(web.script(), encoding="utf-8")
    notices = getattr(sbmlsim_core, "THIRD_PARTY", None)
    if notices:
        (out / "THIRD_PARTY.md").write_text(str(notices), encoding="utf-8")
    (out / "lineage.json").write_text(json.dumps({"model_sha256": model.sha256,
                                                  "model_source": Path(model.source).name}, indent=2) + "\n")
    return out


def simulate_node(model, experiments, *, repeat: int = 1) -> list[dict]:
    """Run experiments in the WebAssembly engine under Node.js: one record per scenario with ``scenario``, ``time``,
    ``variables``, ``values`` (time x variable) and ``ms`` (mean time per simulation over ``repeat``).

    Raises:
        WebError: Without Node.js, or when the engine fails.
    """
    import sbmlsim_core
    from sbmlsim.simulator import Simulator
    from sbmlsim.simulator.executor_core import request_of
    from sbmlsim_core import web

    exe = node()
    if exe is None:
        raise WebError("Node.js is not installed: the browser engine cannot be run here")
    model = model if isinstance(model, FittedModel) else load(model)
    experiments = [experiments] if isinstance(experiments, Experiment) else list(experiments)
    variables = outputs(model)
    simulator = Simulator()
    simulator.set_integrator_settings(**TOLERANCES)
    runtime = sbmlsim_core.runtime_wasm()
    with tempfile.TemporaryDirectory(prefix="phoskintime_web_") as tmp:
        d = Path(tmp)
        (d / "engine.wasm").write_bytes(runtime["engine"])
        (d / "mathlib.wasm").write_bytes(runtime["mathlib"])
        (d / "host.cjs").write_text(web.script() + "\nmodule.exports = sbmlsimCore;\n", encoding="utf-8")
        jobs, meta = [], []
        for exp in experiments:
            exp_times = times_for(exp, model)
            for scenario, perts in exp.scenarios():
                k = len(jobs)
                sbml = apply_structure(model, perts)
                xml = d / f"m{k}.xml"
                xml.write_text(sbml, encoding="utf-8")
                compiled = _compiled(sbml)
                (d / f"m{k}.wasm").write_bytes(compiled.wasm)
                (d / f"m{k}.json").write_text(compiled.description, encoding="utf-8")
                loaded = simulator.load(xml)
                before, timed = parameter_changes(model, perts)
                plan = simulator.compile(loaded, _simulation(exp_times, before, timed))
                request = request_of(plan, loaded, ["time", *variables])
                jobs.append({"wasm": f"m{k}.wasm", "description": f"m{k}.json", "request": request, "repeat": repeat})
                meta.append((scenario, sorted({float(t) for t in exp_times})))
        (d / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
        (d / "run.cjs").write_text(_RUNNER, encoding="utf-8")
        proc = subprocess.run([exe, str(d / "run.cjs")], capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            raise WebError(f"the browser engine failed: {proc.stderr[-2000:]}")
        results = json.loads(proc.stdout)
    out = []
    for (scenario, times), r in zip(meta, results):
        arr = np.asarray(r["values"], dtype=float).reshape(r["nRows"], -1)
        t = arr[:, r["columns"].index("time")]
        rows = [int(np.flatnonzero(np.isclose(t, x, rtol=0, atol=1e-9))[-1]) for x in times]
        out.append({"scenario": scenario, "time": np.asarray(times), "variables": variables,
                    "values": arr[np.ix_(rows, [r["columns"].index(v) for v in variables])], "ms": r["ms"]})
    return out


#: go/no-go limits of the browser engine (#95): time per simulation and agreement with local sbmlsim
LIMIT_MS = 100.0
LIMIT_REL = 1e-6


def go_no_go(model, experiments=None, *, repeat: int = 20) -> dict:
    """The go/no-go check of the browser engine on a model: compiled size, time per simulation and the largest
    difference from local sbmlsim (relative to the largest value), against ``LIMIT_MS`` and ``LIMIT_REL``."""
    from phoskintime.networkmodel.sim.experiments import preset

    model = model if isinstance(model, FittedModel) else load(model)
    experiments = experiments or preset("timecourse", model)
    local = simulate(model, experiments).trajectories
    worst, ms = 0.0, 0.0
    for r in simulate_node(model, experiments, repeat=repeat):
        ref = (local[local.scenario == r["scenario"]].pivot(index="time", columns="variable", values="value")
               .loc[r["time"], r["variables"]].to_numpy(float))
        worst = max(worst, float(np.max(np.abs(r["values"] - ref)) / max(float(np.max(np.abs(ref))), 1e-300)))
        ms = max(ms, r["ms"])
    size = len(_compiled(model.sbml).wasm)
    return {"model_wasm_bytes": size, "states": len(model.species), "ms_per_simulation": ms,
            "max_rel_diff_vs_sbmlsim": worst, "limits": {"ms": LIMIT_MS, "rel": LIMIT_REL},
            "go": bool(ms <= LIMIT_MS and worst <= LIMIT_REL)}
