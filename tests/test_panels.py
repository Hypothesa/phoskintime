"""The sbmlsim-web declaration of a run (networkmodel.app.panels), its SBML copy and its static bundle."""
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("sbmlsim.panel")

import phoskintime.networkmodel.exchange.sbml as ex  # noqa: E402
from phoskintime.networkmodel.app import panels as P  # noqa: E402
from phoskintime.networkmodel.exchange import panels_sbml  # noqa: E402
from phoskintime.networkmodel.exchange.sbml_model import write_sbml  # noqa: E402
from phoskintime.networkmodel.sim.model import FittedModel  # noqa: E402
from tests.test_export_petab import Sys  # noqa: E402


def _model(code, tmp_path):
    s = Sys(code)
    write_sbml(ex.make_plan(s, s.p, model_code=code), s, tmp_path / "m.xml")
    return FittedModel.from_sbml((tmp_path / "m.xml").read_text(), "m.xml")


@pytest.mark.parametrize("code", [0, 1, 2, 4])
def test_the_declaration_is_built_for_every_family(code, tmp_path):
    """Every family gives a valid App with a page per gene and the drives, and panels the pages name."""
    app, panels = P.build(None, model=_model(code, tmp_path), end=10.0, data=False, family="test")
    ids = {page.id for page in app.pages}
    assert {"EGFR", "MAPK1", "drives"} <= ids
    for page in app.pages:
        assert page.panels, page.id
        for pid in page.panels:
            assert pid in panels, pid
    egfr = [p for p in app.pages if p.id == "EGFR"][0]
    assert len(egfr.panels) == 3  # mRNA, protein, phosphosites


@pytest.mark.parametrize("code", [0, 1, 2, 4])
def test_a_phosphosite_panel_draws_the_occupancy_not_a_state(code, tmp_path):
    """The phospho curves are Xsite_<gene>_<site>, the sum the fit uses, never a chain state or a pattern."""
    _, panels = P.build(None, model=_model(code, tmp_path), end=10.0, data=False)
    curves = [c.id for c in panels["EGFR_phospho"].curves]
    assert curves == ["Xsite_EGFR_T_693", "Xsite_EGFR_Y_1172"]
    assert not any(c.startswith(("M_", "X_")) for c in curves)
    assert panels["EGFR_mrna"].curves[0].id == "R_EGFR"
    assert panels["EGFR_protein"].curves[0].id == "Ptotal_EGFR"


def test_the_enriched_copy_declares_the_occupancies_and_the_knobs(tmp_path):
    model = _model(1, tmp_path)
    text = panels_sbml.enriched(model)
    assert "Xsite_EGFR_T_693" in text
    for knob in panels_sbml.KNOB_DEFAULTS:
        assert knob in text
    assert panels_sbml.enriched(model, knobs=False).count("inhibit_fraction") == 0


def test_writing_the_copy_leaves_the_run_model_untouched(tmp_path):
    """Hard rule 1: the export writes a copy; the run's own model/model.xml is byte-identical afterwards."""
    model = _model(2, tmp_path)
    run_file = tmp_path / "m.xml"
    before = hashlib.sha256(run_file.read_bytes()).hexdigest()
    out = panels_sbml.write(model, tmp_path / "export", run_file=run_file)
    assert out.is_file() and out != run_file
    assert hashlib.sha256(run_file.read_bytes()).hexdigest() == before


def test_the_experiment_knobs_cover_inhibition_and_knockdown():
    """Both single-target presets get a target choice and a fraction, and a knob is read by the derived formulas."""
    for kind, expected in (("inhibit", ["inhibit_target", "inhibit_fraction"]),
                           ("knockdown", ["knockdown_target", "knockdown_fraction"])):
        knobs = P.experiment_knobs(["EGFR", "MAPK1"], kind=kind)
        by_id = {k.id: k for k in knobs}
        assert list(by_id) == expected
        fraction = by_id[f"{kind}_fraction"]
        assert fraction.min == 0.0 and fraction.max == 1.0
        # a choice knob carries a number: the index of the target, which the derived formula switches on
        assert [(c.label, c.value) for c in by_id[f"{kind}_target"].choices] == [("EGFR", 0), ("MAPK1", 1)]
        assert by_id[f"{kind}_target"].default == 0
        assert all(k.target is None for k in knobs)


# ------------------------------------------------------------------------------- the static bundle of a run

def _bundle(tmp_path, code=1):
    from phoskintime.networkmodel.sim import panels_bundle

    model = _model(code, tmp_path)
    return panels_bundle.build(None, tmp_path / "export", model=model, points=20, data=False), model


def test_the_bundle_carries_the_declaration_and_a_compiled_model(tmp_path):
    """The export writes panelbundle/8 with the SBML, the compiled model and the engine, so a page needs no network."""
    from phoskintime.networkmodel.sim import panels_bundle

    out, _ = _bundle(tmp_path)
    assert out["contract"] == panels_bundle.BUNDLE_CONTRACT
    assert out["pages"] >= 3 and out["panels"] >= 6
    for needed in ("bundle.json", "model.xml", "model.wasm", "model.json", "engine.wasm", "mathlib.wasm",
                   "sbmlsim-core.js"):
        assert needed in out["files"], needed


def test_the_bundle_carries_the_sbmlsim_web_elements(tmp_path):
    """The custom elements come from the installed sbmlsim, so the page loads them from its own origin (CSP)."""
    out, _ = _bundle(tmp_path)
    assert "sbmlsim-web.iife.js" in out["files"]
    version = json.loads((Path(out["path"]) / "web" / "VERSION.json").read_text())
    assert version["package"] == "sbmlsim-web" and version["version"]


def test_verify_refuses_a_bundle_without_its_compiled_model(tmp_path):
    from phoskintime.networkmodel.sim import panels_bundle

    out, _ = _bundle(tmp_path)
    (Path(out["path"]) / "models" / "default" / "model.wasm").unlink()
    with pytest.raises(ValueError, match="model.wasm"):
        panels_bundle.verify(out["path"])


def test_the_datasets_are_written_where_the_reader_looks(tmp_path):
    """PanelData reads <data_path>/<dataset>/.<dataset>.tsv with a unit column per quantity."""
    import pandas as pd

    from phoskintime.networkmodel.sim import panels_bundle

    run = tmp_path / "run"
    (run / "observations_scaled").mkdir(parents=True)
    pd.DataFrame({"protein": ["EGFR"], "psite": ["T_693"], "time": [0.0], "fc": [1.0]}).to_csv(
        run / "observations_scaled" / "phospho.csv", index=False)
    out = panels_bundle.write_datasets(run, tmp_path / "data")
    frame = pd.read_csv(out / "phospho" / ".phospho.tsv", sep="\t")
    assert {"protein", "psite", "time", "fc", "time_unit", "fc_unit"} <= set(frame.columns)
    assert frame["time_unit"][0] == "min" and frame["fc_unit"][0] == "dimensionless"


def test_only_measured_series_are_declared(tmp_path):
    """A gene the run has no rows for gets no PanelData: the reader refuses a selection no row matches."""
    import pandas as pd

    run = tmp_path / "run"
    (run / "observations_scaled").mkdir(parents=True)
    pd.DataFrame({"protein": ["EGFR"], "time": [0.0], "fc": [1.0]}).to_csv(
        run / "observations_scaled" / "rna.csv", index=False)
    have = P.observed_index(run)
    assert have["mrna"] == {"EGFR"} and have["phospho"] == set()
    assert P._panel_data("EGFR", "mrna", [], have)
    assert P._panel_data("MAPK1", "mrna", [], have) == []


# ------------------------------------------------------------------- the experiment knobs reach the model

def test_the_experiment_panel_declares_knobs_and_derived_targets(tmp_path):
    model = _model(1, tmp_path)
    app, panels = P.build(None, model=model, end=10.0, data=False)
    assert "experiment" in {page.id for page in app.pages}
    panel = panels["experiment_inhibit"]
    ids = [k.id for k in panel.knobs]
    assert ids == ["inhibit_target", "inhibit_fraction"]
    assert all(k.target is None for k in panel.knobs)  # the derived formulas read them instead
    assert set(panel.simulation.derived) == {"ck_EGFR", "ck_MAPK1"}
    assert "inhibit_fraction" in panel.simulation.derived["ck_EGFR"]


def test_the_knob_grid_stays_within_the_limit():
    """The product over the knobs is what a request costs; sbmlsim bounds it by MAX_GRID."""
    from sbmlsim.panel import MAX_GRID

    knobs = P.experiment_knobs([f"K{i}" for i in range(40)], max_grid=MAX_GRID, steps=8)
    assert len(knobs[0].choices) * knobs[1].steps <= MAX_GRID


def test_the_exported_model_carries_the_knob_parameters(tmp_path):
    """The export turns the knobs into parameters with an initial assignment per derived target."""
    from phoskintime.networkmodel.sim import panels_bundle

    out, _ = _bundle(tmp_path)
    text = (Path(out["path"]) / "models" / "default" / "model.xml").read_text()
    assert "panel_knob__inhibit_fraction" in text and "panel_knob__inhibit_target" in text
    assert '<initialAssignment symbol="ck_EGFR"' in text
    assert panels_bundle.MODEL_ID  # the bundle names one model


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_the_knob_reproduces_the_inhibit_preset(fraction, tmp_path):
    """A kinase inhibited by the knob gives what sim.experiments' `inhibit` preset gives: ck_<k> * (1 - fraction)."""
    import libsbml
    import numpy as np
    from sbmlsim.simulator import Simulator

    from phoskintime.networkmodel.exchange import panels_sbml
    from phoskintime.networkmodel.sim import panels_bundle
    from phoskintime.networkmodel.sim.run import TOLERANCES, _simulate_one

    model = _model(1, tmp_path)
    out = panels_bundle.build(None, tmp_path / "export", model=model, points=20, data=False)
    exported = Path(out["path"]) / "models" / "default" / "model.xml"
    plain = tmp_path / "plain.xml"
    plain.write_text(panels_sbml.enriched(model, knobs=False))
    times, variables = [0.0, 2.0, 5.0, 10.0], ["Xsite_EGFR_T_693", "Xsite_EGFR_Y_1172"]
    sim = Simulator()
    sim.set_integrator_settings(**TOLERANCES)

    def run(path, values, name):
        doc = libsbml.readSBMLFromFile(str(path))
        m = doc.getModel()
        for pid, value in values.items():
            m.getParameter(pid).setValue(float(value))
        f = tmp_path / name
        f.write_text(libsbml.writeSBMLToString(doc))
        return _simulate_one(sim, str(f), FittedModel.from_sbml(f.read_text(), str(f)), times, [], variables)[1]

    knob = run(exported, {"panel_derived": 1.0, "panel_knob__inhibit_target": 0.0,
                          "panel_knob__inhibit_fraction": fraction}, f"knob{fraction}.xml")
    direct = run(plain, {"ck_EGFR": model.parameters["ck_EGFR"] * (1.0 - fraction)}, f"direct{fraction}.xml")
    assert np.allclose(knob, direct, rtol=1e-9, atol=1e-12)
    if fraction:  # the inhibition must actually bite, or the comparison would be vacuous
        unperturbed = run(plain, {"ck_EGFR": model.parameters["ck_EGFR"]}, "base.xml")
        assert not np.allclose(knob, unperturbed, rtol=1e-6)


# ---------------------------------------------- the exported bundle really simulates (node stands in for a browser)

#: the page's own glue, run outside a browser: the inline endpoint of sbmlsim-core answering a panel's simulation,
#: with node's worker_threads standing in for the Web Workers the browser gives it.
_HARNESS = r"""
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { Worker as NodeWorker } from 'node:worker_threads';

const dir = process.argv[2], panel = process.argv[3], values = JSON.parse(process.argv[4]);
const core = new Function(`${readFileSync(`${dir}/models/default/sbmlsim-core.js`, 'utf8')}; return sbmlsimCore;`)();

const files = {};
(function walk(d) {
  for (const name of readdirSync(d)) {
    const p = join(d, name);
    statSync(p).isDirectory() ? walk(p) : (files[relative(dir, p).split('\\').join('/')] = new Uint8Array(readFileSync(p)));
  }
})(dir);

const createWorker = () => {
  const w = new NodeWorker(core.WORKER_SOURCE, { eval: true });
  const on = { message: [], error: [] };
  w.on('message', (data) => on.message.forEach((f) => f({ data })));
  w.on('error', (e) => on.error.forEach((f) => f(e)));
  return { postMessage: (m, t) => w.postMessage(m, t), terminate: () => w.terminate(),
           addEventListener: (k, f) => on[k]?.push(f),
           removeEventListener: (k, f) => { on[k] = (on[k] || []).filter((x) => x !== f); },
           set onmessage(f) { on.message.push(f); }, set onerror(f) { on.error.push(f); } };
};

// the renderer the elements wait for, built exactly as the page builds it
const drawer = await core.loadPlot(readFileSync(`${dir}/models/default/plot.wasm`));
const renderer = { plot: drawer, attachFigure: core.attachFigure, boxStats: core.boxStats,
                   histogram: core.histogram };
// what sbmlsim-web checks before it will draw with a renderer
const rendererOk = typeof renderer.boxStats === 'function' && typeof renderer.histogram === 'function'
  && typeof renderer.attachFigure === 'function' && typeof renderer.plot?.geometry === 'function';
const endpoint = core.createInlineEndpoint({
  bundle: readFileSync(`${dir}/bundle.json`, 'utf8'), files,
  engine: new Uint8Array(readFileSync(`${dir}/models/default/engine.wasm`)),
  mathlib: new Uint8Array(readFileSync(`${dir}/models/default/mathlib.wasm`)),
  workers: 1, createWorker,
});
const base = 'https://sbmlsim-core.invalid';
const app = await (await endpoint(`${base}/api/models/model/app`)).json();
const r = await endpoint(`${base}/api/models/model/panels/${panel}/simulate`,
  { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ values }) });
const out = await r.json();
console.log(JSON.stringify({ status: r.status, renderer: drawer?.constructor?.name, rendererOk,
                             pages: (app.pages || []).map((p) => p.id), ok: out?.status?.ok,
                             x: out?.x?.length ?? 0, curves: out?.curves ?? {}, detail: out?.detail ?? null }));
// the pool keeps its workers alive, so node would never exit on its own
endpoint.close?.();
process.exit(0);
"""


def _run_in_node(bundle_dir, panel, values):
    """Run the harness and return its JSON, skipping when there is no node."""
    import json as _json
    import subprocess

    from phoskintime.networkmodel.sim.web import node

    exe = node()
    if exe is None:
        pytest.skip("node is not installed")
    script = Path(bundle_dir).parent / "harness.mjs"
    script.write_text(_HARNESS, encoding="utf-8")
    done = subprocess.run([exe, str(script), str(bundle_dir), panel, _json.dumps(values)],
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    return _json.loads(done.stdout.strip().splitlines()[-1])


def test_the_exported_bundle_simulates_and_carries_its_renderer(tmp_path):
    """End to end outside the browser: the endpoint answers, the renderer loads, and a panel returns real curves."""
    out, _ = _bundle(tmp_path)
    got = _run_in_node(out["path"], "EGFR_phospho", {})
    assert got["status"] == 200, got.get("detail")
    assert got["ok"] is True, got.get("detail")
    # a renderer is the object of four pieces, not the Plot alone: sbmlsim-web refuses anything else and draws nothing
    assert got["renderer"] == "Plot"
    assert got["rendererOk"] is True
    assert {"EGFR", "MAPK1", "drives", "experiment"} <= set(got["pages"])
    assert got["x"] > 1
    series = got["curves"]["Xsite_EGFR_T_693"]
    values = series[0] if isinstance(series[0], list) else series
    assert len(values) == got["x"]
    assert all(isinstance(v, (int, float)) for v in values) and values[0] > 0


def test_a_knob_changes_the_simulated_curves(tmp_path):
    """The inhibition knob reaches the engine through the bundle, not only through the SBML."""
    out, _ = _bundle(tmp_path)
    flat = lambda r: (r["curves"]["Xsite_EGFR_T_693"][0]  # noqa: E731
                      if isinstance(r["curves"]["Xsite_EGFR_T_693"][0], list) else r["curves"]["Xsite_EGFR_T_693"])
    base = _run_in_node(out["path"], "experiment_inhibit", {"inhibit_target": 0, "inhibit_fraction": 0})
    full = _run_in_node(out["path"], "experiment_inhibit", {"inhibit_target": 0, "inhibit_fraction": 1})
    assert base["ok"] and full["ok"]
    assert flat(base) != flat(full), "inhibiting the kinase changed nothing"


def test_curves_and_observed_points_share_one_scale(tmp_path):
    """A curve is delivered as a fold change against its own start, as the run's observations are.

    The export refuses a series whose column has a unit the curve has not ("the two are no one scale"), and
    without the conversion the points (fold changes) would sit beside curves in amounts.
    """
    import json as _json

    import pandas as pd

    from phoskintime.networkmodel.sim import panels_bundle

    model = _model(1, tmp_path)
    run = tmp_path / "run"
    (run / "observations_scaled").mkdir(parents=True)
    rows = [{"protein": "EGFR", "psite": s, "time": t, "fc": 1.0 + 0.1 * i}
            for s in ("T_693", "Y_1172") for i, t in enumerate((0.0, 1.0, 5.0))]
    pd.DataFrame(rows).to_csv(run / "observations_scaled" / "phospho.csv", index=False)
    pd.DataFrame([{"protein": "EGFR", "time": t, "fc": 1.0} for t in (0.0, 1.0, 5.0)]).to_csv(
        run / "observations_scaled" / "rna.csv", index=False)

    out = panels_bundle.build(run, tmp_path / "export", model=model, points=20)
    doc = _json.loads((Path(out["path"]) / "bundle.json").read_text())
    answers = doc["answers"][doc.get("variant") or "default"]
    panel = answers["panels"]["EGFR_phospho"]
    units = panel["run"]["units"]
    assert units["Xsite_EGFR_T_693"] == "dimensionless"
    series = panel["data"]["series"]
    assert series, "the observed points are not in the bundle"
    for one in series:
        assert one["unit"] == units[f"Xsite_EGFR_{one['id'].split('EGFR_')[1].rsplit('_obs', 1)[0]}"]


def test_a_fold_change_curve_starts_at_one(tmp_path):
    """The conversion divides by the value the curve starts at, so every curve begins at 1."""
    model = _model(1, tmp_path)
    base = P.baseline_values(model)
    assert base["Xsite_EGFR_T_693"] > 0
    _, panels = P.build(None, model=model, end=10.0, data=False)
    curve = panels["EGFR_phospho"].curves[0]
    assert curve.unit == "dimensionless"
    assert curve.conversion.factor == pytest.approx(1.0 / base[curve.id])
