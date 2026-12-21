"""The sbmlsim-web declaration of a run (networkmodel.app.panels), its SBML copy and its static bundle."""
import hashlib
import json
import os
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
    """The phospho curves name the variable that holds the occupancy, and the model really carries it.

    Where a site spans several states (sequential, combinatorial) that is the sum ``Xsite_<gene>_<site>`` the fit
    uses, never one chain state or one pattern. Where a site is its own state (distributive, saturation) the model
    carries no ``Xsite_`` at all, so the curve is that state: asking for ``Xsite_`` there made the engine refuse the
    whole request and every panel of the app drew nothing.
    """
    from phoskintime.networkmodel.app.explorer import (site_carriers, site_is_its_own_state, variables_of,
                                                       with_site_occupancy)

    model = _model(code, tmp_path)
    _, panels = P.build(None, model=model, end=10.0, data=False)
    curves = [c.id for c in panels["EGFR_phospho"].curves]
    enriched = with_site_occupancy(model)
    if site_is_its_own_state(site_carriers(enriched.sbml)):
        assert curves == ["X_EGFR_T_693", "X_EGFR_Y_1172"]
    else:
        assert curves == ["Xsite_EGFR_T_693", "Xsite_EGFR_Y_1172"]
        assert not any(c.startswith(("M_", "X_")) for c in curves)
    assert panels["EGFR_mrna"].curves[0].id == "R_EGFR"
    assert panels["EGFR_protein"].curves[0].id == "Ptotal_EGFR"
    # whatever the family: every curve of every panel is a variable the enriched model exposes. The engine refuses
    # a request naming a selection the model has not, and refuses it whole -- one wrong id blanks the entire app.
    known = set(variables_of(enriched))
    for panel in panels.values():
        for curve in panel.curves:
            assert curve.id in known, f"{panel.id}: {curve.id} is not a variable of the model"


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
    return panels_bundle.build(None, tmp_path / "export", model=model, points=20, data=False, end=10.0), model


def test_the_bundle_carries_the_declaration_and_a_compiled_model(tmp_path):
    """The export writes panelbundle/8 with the SBML, the compiled model and the engine, so a page needs no network."""
    from phoskintime.networkmodel.sim import panels_bundle

    out, _ = _bundle(tmp_path)
    assert out["contract"] == panels_bundle.BUNDLE_CONTRACT
    assert out["pages"] >= 3 and out["panels"] >= 6
    for needed in ("bundle.json", "model.xml", "model.wasm", "model.json", "engine.wasm", "mathlib.wasm",
                   "sbmlsim-core.js"):
        assert needed in out["files"], needed


def test_the_recipe_fingerprint_changes_with_the_code_that_writes_a_bundle(monkeypatch):
    """A cached bundle keyed without this is served after the export changes, hiding the change.

    ``verify`` accepts a stale bundle as sound, so the key of a cache must carry what decided the content.
    """
    from phoskintime.networkmodel.sim import panels_bundle as pb

    monkeypatch.setattr(pb, "_FINGERPRINT", None)
    first = pb.recipe_fingerprint()
    assert len(first) == 12 and all(c in "0123456789abcdef" for c in first)
    assert pb.recipe_fingerprint() == first  # computed once per process

    monkeypatch.setattr(pb, "_FINGERPRINT", None)
    monkeypatch.setattr(pb, "BUNDLE_CONTRACT", "panelbundle/999")
    assert pb.recipe_fingerprint() != first, "the contract is not in the fingerprint"

    monkeypatch.setattr(pb, "_FINGERPRINT", None)
    monkeypatch.setattr(pb, "BUNDLE_CONTRACT", "panelbundle/999")
    monkeypatch.setattr(pb, "_RECIPE_SOURCES", ())
    assert pb.recipe_fingerprint() != first

    # the page's own files too: a cached app kept its old shell after the shell alone changed
    monkeypatch.undo()
    monkeypatch.setattr(pb, "_FINGERPRINT", None)
    base = pb.recipe_fingerprint()
    monkeypatch.setattr(pb, "_FINGERPRINT", None)
    monkeypatch.setattr(pb, "_PAGE_FILES", ("sbmlsim-theme.css",))
    assert pb.recipe_fingerprint() != base, "the shell is not in the fingerprint"
    monkeypatch.setattr(pb, "_FINGERPRINT", None)


def test_stale_built_bundles_are_pruned(tmp_path):
    """Each recipe change leaves an unreachable directory of tens of megabytes; only a few are kept."""
    import types

    from phoskintime.networkmodel.app.explorer import WEBAPP_DIR, Explorer

    root = tmp_path / WEBAPP_DIR
    root.mkdir(parents=True)
    names = [f"{i:012x}" for i in range(5)]
    for i, name in enumerate(names):
        d = root / name
        d.mkdir()
        (d / "bundle.json").write_text("{}")
        os.utime(d, (1_000 + i, 1_000 + i))  # oldest first
    (root / "not-a-token").mkdir()  # nothing of ours: left alone

    fake = types.SimpleNamespace(session=types.SimpleNamespace(workspace=tmp_path),
                                 WEBAPP_CACHE=Explorer.WEBAPP_CACHE)
    gone = Explorer._prune_webapps(fake, keep=names[0])  # the oldest, but in use

    left = {d.name for d in root.iterdir()}
    assert "not-a-token" in left, "a directory that is not a bundle token was touched"
    assert names[0] in left, "the bundle asked for was deleted"
    assert names[-1] in left, "the newest bundle was deleted"
    assert set(gone) & set(names[1:]), gone
    assert len(left & set(names)) <= Explorer.WEBAPP_CACHE + 1  # the kept newest, plus the pinned oldest


def test_the_bundle_carries_the_sbmlsim_web_elements(tmp_path):
    """The custom elements come from the installed sbmlsim, so the page loads them from its own origin (CSP)."""
    out, _ = _bundle(tmp_path)
    assert "sbmlsim-web.iife.js" in out["files"]
    version = json.loads((Path(out["path"]) / "web" / "VERSION.json").read_text())
    assert version["package"] == "sbmlsim-web" and version["version"]


@pytest.mark.parametrize("code", [0, 1, 2, 4])
def test_a_band_is_declared_only_when_the_model_carries_distributions(code, tmp_path):
    """sbmlsim-web samples a band only from the `distrib` uncertainty in the SBML, so a panel must not ask for one
    the model cannot give: the export refuses the whole bundle ("No parameter ... has a distribution").

    The test of the substring "distrib" is not enough -- every family name of this project contains it
    ("distributive") -- so the namespace of the package is what decides.
    """
    import types

    model = _model(code, tmp_path)
    if code == 0:  # the distributive family: the bare substring "distrib" is in its own name, and must not count
        assert "distrib" in model.sbml
    assert P.model_uncertainty(model) is None, "a run without profiles or a posterior has nothing to shade"

    _, panels = P.build(None, model=model, end=10.0, data=False)
    assert all(p.simulation.uncertainty is None for p in panels.values())

    carries = types.SimpleNamespace(sbml=f'<sbml xmlns:distrib="http://www.sbml.org/{P.DISTRIB_NS}/version1">')
    band = P.model_uncertainty(carries)
    assert band is not None and band.max_draws == P.UNCERTAINTY_DRAWS and band.level == P.UNCERTAINTY_LEVEL


def test_a_panel_with_knobs_declares_no_band(tmp_path):
    """The draws are run once, at the knob defaults, and the band never moves again.

    Measured on the exported TNBC bundle, panel ``experiment_inhibit``, curve ``X_ABL2_Y_439``: at
    ``inhibit_fraction`` 0 the curve is inside its band at 301 of 301 points; at 0.25, 0.5 and 1.0 the band
    stays at exactly ``[1.1432, 1.1497]`` while the curve walks off to 0.886, 0.610 and 0.000, so it is inside
    at 1 of 301. A reader would see a curve wholly outside its own uncertainty. Pre-existing behaviour of the
    export, not of anything here: before the ensemble rows were seeded the independent-marginal band was
    identical across panels in the same way, and a knob that sets a target directly freezes exactly as one that
    drives a derived formula (both: curve moves 0.066, band moves 0.000).

    These panels still show a band -- `webapp-shell.js` computes it from one grid request over the `draw` knob
    `draw_knob` gives them, which runs real simulations at whatever the other knobs say. Measured on the real
    export: at fraction 0 that band is [1.1429, 1.1497], the same as the library's own, and at 0.5 it follows
    the curve to [0.6099, 0.6104]. What must not come back is the *declared* `PanelUncertainty`, which is the
    frozen one.
    """
    import types

    model = _model(1, tmp_path)
    carries = types.SimpleNamespace(sbml=f'<sbml xmlns:distrib="http://www.sbml.org/{P.DISTRIB_NS}/version1">')
    _app, panels = P.build(None, model=model, end=10.0, data=False, uncertainty=True)
    banded = {pid for pid, panel in panels.items() if panel.simulation.uncertainty is not None}
    assert banded, "a model that carries distributions should still band its knob-free panels"
    for pid, panel in panels.items():
        if panel.knobs:
            assert panel.simulation.uncertainty is None, f"{pid} bands a panel whose knobs the band ignores"
        else:
            assert panel.simulation.uncertainty is not None, f"{pid} could carry a band and does not"
    assert P.model_uncertainty(carries) is not None


def test_the_draw_matrix_the_bundle_copies_is_bounded():
    """The ceiling on the draws is a download cost, repeated once per panel.

    `sbmlsim.serve.export` precomputes a ``max_draws x (parameters with a distribution)`` matrix and copies it
    into *every* panel's run recipe -- 59 identical copies in a two-gene export of the TNBC run. Measured on
    that run with 308 distributions: a ceiling of 64 put 25.5 MB of duplicated draws into ``bundle.json`` and
    took the whole bundle from 14.8 MB to 50.9 MB. A reader's default is 16 either way
    (`sbmlsim.panel.PanelUncertainty.draws`), so a higher ceiling buys a smoother band nobody asked for at four
    times the download. Raising this is a deliberate act, not a default.
    """
    from sbmlsim.panel import PanelUncertainty

    assert P.UNCERTAINTY_DRAWS <= 16, "the draw ceiling is copied into every panel of the bundle"
    assert PanelUncertainty().draws <= P.UNCERTAINTY_DRAWS, (
        "the ceiling is below the library's own default, so a reader gets fewer draws than the default asks for"
    )


_KERNEL_HARNESS = r"""
// the shell is a browser script: give it a window and the few DOM calls its module body touches
globalThis.window = globalThis;
const { readFileSync } = await import('node:fs');
new Function(readFileSync(process.argv[2], 'utf8'))();
const k = window.pktShell;

const t = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const rise = [1, 1.5, 2, 2.5, 3, 2.8, 2.6, 2.4, 2.2, 2.0, 2.0];
const fall = [1, 0.9, 0.8, 0.7, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6];
const flat = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

console.log(JSON.stringify({
  rise: k.kinetics(t, rise),
  fall: k.kinetics(t, fall),
  flat: k.kinetics(t, flat),
  holes: k.kinetics(t, [1, null, 2, null, 3, 2.8, 2.6, 2.4, 2.2, 2.0, 2.0]),
  short: k.kinetics([0], [1]),
  spread: k.spread([1, 2, 3, 4, 5]),
  spreadOne: k.spread([2]),
  quantities: k.QUANTITIES.map((q) => q.key),
}));
"""


def test_the_kernels_of_the_parameter_table(tmp_path):
    """The quantities the table shows, against a curve whose answers are known by hand.

    They are deliberately not a non-compartmental analysis: these curves are fold changes that settle on a new
    plateau, so an area over the whole window measures the window and a terminal half-life has nothing to fit.
    """
    import json as _json
    import subprocess

    from phoskintime.networkmodel.sim.web import node

    exe = node()
    if exe is None:
        pytest.skip("node is not installed")
    shell = Path("phoskintime/networkmodel/app/static/webapp-shell.js").resolve()
    script = tmp_path / "kernels.mjs"
    script.write_text(_KERNEL_HARNESS, encoding="utf-8")
    done = subprocess.run([exe, str(script), str(shell)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]

    got = _json.loads(done.stdout.strip().splitlines()[-1])

    # a rise from 1 to 3 at t=4, settling on 2: every value below is worked out by hand
    r = got["rise"]
    assert r["baseline"] == 1
    assert r["peak"] == 3 and r["tPeak"] == 4
    assert r["tHalf"] == 2                       # crosses 1 + (3-1)/2 = 2 exactly at t=2
    assert abs(r["area"] - 12.5) < 1e-9          # trapezoid of (y - 1), dt = 1
    assert r["plateau"] == 2
    assert r["tSettle"] == 9                     # within 5% of |3 - 2| from t=9 on

    # a fall is a response too: the extreme furthest from the baseline, not the maximum
    f = got["fall"]
    assert f["peak"] == 0.6 and f["tPeak"] == 4
    assert f["area"] < 0, "a fall encloses a negative area against its baseline"
    assert f["tHalf"] == 2                       # crosses 1 - 0.4/2 = 0.8 at t=2

    # a flat curve has no response: no half time and no settling, and zero area
    fl = got["flat"]
    assert fl["area"] == 0 and fl["peak"] == 1
    assert fl["tHalf"] is None and fl["tSettle"] is None

    # gaps are dropped, not treated as zeros
    assert got["holes"]["peak"] == 3 and got["holes"]["baseline"] == 1
    assert got["short"] is None, "one point is not a curve"

    s = got["spread"]
    assert s["n"] == 5 and s["median"] == 3 and s["mean"] == 3
    assert abs(s["sd"] - 1.5811388300841898) < 1e-12     # sample sd of 1..5
    assert abs(s["cv"] - (s["sd"] / 3 * 100)) < 1e-9
    assert s["q1"] == 2 and s["q3"] == 4 and s["min"] == 1 and s["max"] == 5
    assert got["spreadOne"] is None, "one draw is no spread"

    assert got["quantities"] == ["peak", "tPeak", "tHalf", "area", "plateau", "tSettle"]


_MOUNT_HARNESS = r"""
// the shell is a browser script: give it a window and the few DOM calls mount() touches
globalThis.window = globalThis;
const { readFileSync } = await import('node:fs');

class N {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.attrs = {}; this.children = []; this.listeners = {}; this.dataset = {};
    this.className = ''; this.textContent = ''; this.value = ''; this.parentNode = null;
    if (this.tagName === 'SBMLSIM-PANEL') {
      // what a panel element hands the table once it has drawn
      this.drawn = () => ({ x: [0, 1, 2], curves: { c: [1, 2, 1.5] }, units: { x: 'min' } });
      this.activate = () => {};
    }
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return Object.hasOwn(this.attrs, k) ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  append(...kids) {
    for (const k of kids.flat()) {
      if (k instanceof N) { k.parentNode = this; this.children.push(k); } else { this.textContent += String(k); }
    }
  }
  replaceChildren(...kids) { this.children = []; this.textContent = ''; this.append(...kids); }
  remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this); }
  addEventListener(name, fn) { (this.listeners[name] ||= []).push(fn); }
  removeEventListener() {}
  dispatch(name, event) { for (const fn of [...(this.listeners[name] || [])]) fn(event); }
  querySelectorAll() { return []; }
  closest() { return null; }
  *walk() { yield this; for (const c of this.children) yield* c.walk(); }
  text() { return this.children.reduce((out, c) => out + c.text(), this.textContent); }
}
globalThis.Node = N;
globalThis.document = { createElement: (t) => new N(t), createElementNS: (ns, t) => new N(t) };
globalThis.location = { href: 'https://example.invalid/webapp' };
globalThis.history = { replaceState() {} };
globalThis.getComputedStyle = () => ({ getPropertyValue: () => '' });

new Function(readFileSync(process.argv[2], 'utf8'))();

const appOf = (variants) => ({
  title: 'a run', pages: [{ id: 'experiment', title: 'Experiment', panels: ['experiment_inhibit'] },
                          { id: 'drives', title: 'Drives', panels: ['drive_K_EGFR'] }],
  variants, variant: variants.length ? 'default' : '',
});
const asked = [];
const panelOf = (id, variant) => {
  asked.push(`${variant || '(default)'}:${id}`);
  return Promise.resolve({ declaration: { panel: { title: id }, curves: [{ id: 'c', label: 'a curve' }] } });
};
const run = async (variants) => {
  asked.length = 0;
  const host = new N('div');
  const opened = window.pktShell.mount({ endpoint: 'local:model', model: 'model', app: appOf(variants),
                                         panelOf, host });
  const nodes = () => [...host.walk()];
  const panels = () => nodes().filter((n) => n.tagName === 'SBMLSIM-PANEL');
  const picks = () => nodes().filter((n) => n.className === 'pkt-variant-select');
  for (const p of panels()) p.dispatch('sbmlsim-shown');
  await new Promise((ok) => setTimeout(ok, 0));
  const before = { panels: panels().length, variant: panels().map((p) => p.getAttribute('variant')) };
  const options = picks().length ? picks()[0].children.map((o) => [o.getAttribute('value'), o.text()]) : [];
  let after = null;
  if (picks().length) {
    picks()[0].dispatch('change', { target: { value: variants[variants.length - 1].id } });
    for (const p of panels()) p.dispatch('sbmlsim-shown');
    await new Promise((ok) => setTimeout(ok, 0));
    after = { panels: panels().length, variant: panels().map((p) => p.getAttribute('variant')),
              value: picks()[0].value };
  }
  const table = nodes().filter((n) => n.className === 'pkt-table');
  return { opened, pickers: picks().length, options, before, after, asked: [...asked],
           rows: table.length ? table[0].text() : '' };
};

console.log(JSON.stringify({
  plain: await run([]),
  switched: await run([{ id: 'default', label: 'all interactions' },
                       { id: 'no_MAPK1_EGFR_T_693', label: 'without MAPK1 on EGFR T693' }]),
}));
"""


def test_the_shell_mounts_a_page_and_switches_the_structure(tmp_path):
    """mount() builds a page, and with variants a picker that re-simulates the panels in the one it names.

    This is the one check short of a browser, and it is here because the shell shipped twice without rendering:
    a loop over an undeclared ``handles`` threw a ReferenceError out of ``mount`` at its first page, so the page
    showed its error line and no panels at all. Every assertion below is of what the shell *built*; nothing here
    can say that a browser paints it.

    A removed interaction is a model of its own and not a knob (`panels_bundle.STRUCTURAL`), so the picker
    chooses among the variants the export carries: the panel elements are given the chosen variant and the
    library asks the bundle for that variant's declaration and simulation.
    """
    import json as _json
    import subprocess

    from phoskintime.networkmodel.sim.web import node

    exe = node()
    if exe is None:
        pytest.skip("node is not installed")
    shell = Path("phoskintime/networkmodel/app/static/webapp-shell.js").resolve()
    script = tmp_path / "mount.mjs"
    script.write_text(_MOUNT_HARNESS, encoding="utf-8")
    done = subprocess.run([exe, str(script), str(shell)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    got = _json.loads(done.stdout.strip().splitlines()[-1])

    # an export without variants: the page is what it always was, and no picker is offered
    plain = got["plain"]
    assert plain["opened"]["page"] == "experiment"
    assert plain["pickers"] == 0 and plain["before"]["panels"] == 1
    assert plain["before"]["variant"] == [None], "a panel of an export with one model names no variant"
    assert plain["asked"] == ["(default):experiment_inhibit"]
    assert "peak fold change" in plain["rows"], "the quantities table did not render"

    # with variants: one option each, the labels the export declared, and the default first
    sw = got["switched"]
    assert sw["opened"]["variant"] == "default"
    assert sw["pickers"] == 1
    assert sw["options"] == [["default", "all interactions"],
                             ["no_MAPK1_EGFR_T_693", "without MAPK1 on EGFR T693"]]
    assert sw["before"]["variant"] == [None], "the page opens on the model itself"
    # picking one rebuilds the panels in it, and the declaration is read from that variant too
    assert sw["after"]["variant"] == ["no_MAPK1_EGFR_T_693"]
    assert sw["after"]["value"] == "no_MAPK1_EGFR_T_693"
    assert sw["asked"][-1] == "no_MAPK1_EGFR_T_693:experiment_inhibit"


_NAV_SCENARIO = r"""
// a reload of a link: the Experiment view of MAPK1
globalThis.location = { href: 'https://example.invalid/webapp?page=experiment&gene=MAPK1' };
globalThis.history = { replaceState(_, __, u) { globalThis.location.href = String(u); } };
const app = {
  title: 'a run',
  pages: [
    { id: 'EGFR', title: 'EGFR', panels: ['EGFR_mrna', 'EGFR_phospho'] },
    { id: 'MAPK1', title: 'MAPK1', panels: ['MAPK1_mrna'] },
    { id: 'drives', title: 'Drives', panels: ['drive_K_EGFR'] },
    { id: 'experiment', title: 'Inhibit', panels: ['experiment_inhibit__EGFR', 'experiment_inhibit__MAPK1'] },
    { id: 'experiment_knockout', title: 'Knockout',
      panels: ['experiment_knockout__EGFR', 'experiment_knockout__MAPK1'] },
  ],
  variants: [], variant: '',
};
const panelOf = (id) => Promise.resolve({ declaration: { panel: { title: id }, curves: [{ id: 'c', label: 'c' }] } });
const host = new N('div');
const opened = window.pktShell.mount({ endpoint: 'local:model', model: 'model', app, panelOf, host,
                                       onExport: () => {} });
const nodes = () => [...host.walk()];
const shown = () => nodes().filter((n) => n.tagName === 'SBMLSIM-PANEL').map((n) => n.getAttribute('panel'));
const select = (name) => nodes().find((n) => n.tagName === 'SELECT' && n.getAttribute('name') === name);
const options = (name) => (select(name) ? select(name).children.map((o) => o.getAttribute('value')) : null);
const choose = (name, value) => select(name).dispatch('change', { target: { value } });
const state = () => ({ shown: shown(), view: select('view') && select('view').value,
                       gene: select('gene') ? select('gene').value : null, experiment: options('experiment'),
                       genes: options('gene'), url: new URL(location.href).search,
                       buttons: nodes().filter((n) => n.tagName === 'BUTTON').map((n) => n.text()) });
const steps = { opened, reload: state() };
choose('gene', 'EGFR');                   steps.gene = state();
choose('experiment', 'experiment_knockout'); steps.knockout = state();
choose('view', 'gene');                   steps.geneView = state();
choose('view', 'drives');                 steps.drives = state();
choose('view', 'experiment');             steps.back = state();
// the app inside the Explorer has no Export button; its row must not read "null" where the button would be
const bare = new N('div');
window.pktShell.mount({ endpoint: 'local:model', model: 'model', app, panelOf, host: bare });
steps.noExport = [...bare.walk()].find((n) => n.className === 'pkt-tabs').text();
console.log(JSON.stringify(steps));
"""


def test_the_shell_navigates_by_dropdowns_and_keeps_the_gene(tmp_path):
    """The Experiment view opens the experiment of the gene the reader chose, and the views are dropdowns.

    The bug this pins: an export carried the experiment panels of its first gene only, and the shell had no
    notion of a chosen gene, so a reader who clicked MAPK1 in the diagram and went to Experiment saw the first
    protein's experiment. Now every gene's experiment is exported (``experiment_<kind>__<gene>``), the gene is
    one choice shared by every view and kept in the URL, and the row of a tab per page is three lists: the view,
    the gene and the experiment.
    """
    import json as _json
    import subprocess

    from phoskintime.networkmodel.sim.web import node

    exe = node()
    if exe is None:
        pytest.skip("node is not installed")
    shell = Path("phoskintime/networkmodel/app/static/webapp-shell.js").resolve()
    script = tmp_path / "nav.mjs"
    script.write_text(_MOUNT_HARNESS.split("const appOf")[0] + _NAV_SCENARIO, encoding="utf-8")
    done = subprocess.run([exe, str(script), str(shell)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    got = _json.loads(done.stdout.strip().splitlines()[-1])

    # a reload of the link opens MAPK1's experiment, not the first gene's
    assert got["opened"] == {"page": "experiment", "variant": "", "gene": "MAPK1"}
    reload = got["reload"]
    assert reload["shown"] == ["experiment_inhibit__MAPK1"]
    assert reload["view"] == "experiment" and reload["gene"] == "MAPK1"
    assert reload["genes"] == ["EGFR", "MAPK1"]
    assert reload["experiment"] == ["experiment", "experiment_knockout"]
    assert reload["buttons"] == ["Export ↓"], "a page is still a button: the navigation is the three lists"

    # another gene in the list: the same experiment, on that gene, and the link says so
    assert got["gene"]["shown"] == ["experiment_inhibit__EGFR"]
    assert "gene=EGFR" in got["gene"]["url"]
    # another experiment keeps the gene
    assert got["knockout"]["shown"] == ["experiment_knockout__EGFR"]
    # the Gene view opens the chosen gene's own page; the Drives view has no gene to choose
    assert got["geneView"]["view"] == "gene" and got["geneView"]["shown"] == ["EGFR_mrna", "EGFR_phospho"]
    assert got["drives"]["shown"] == ["drive_K_EGFR"] and got["drives"]["gene"] is None
    # back to Experiment: the experiment and the gene the reader left it on
    assert got["back"]["shown"] == ["experiment_knockout__EGFR"]
    assert "null" not in got["noExport"], f"the navigation row reads {got['noExport']!r}"


def test_the_exported_folder_opens_on_its_own(tmp_path):
    """The portable export: index.html beside the bundle, every path relative and really there.

    The Explorer's own page needs the running app (a session token, the export endpoint); this one needs nothing,
    so the folder can be copied to another machine and served statically. A path that does not resolve is the whole
    failure mode here and no browser is available to catch it.
    """
    import re

    from phoskintime.networkmodel.sim import panels_bundle

    out, _ = _bundle(tmp_path)
    d = Path(out["path"])
    page = (d / "index.html").read_text(encoding="utf-8")
    assert (d / "sbmlsim-theme.css").is_file(), "the page links a stylesheet the export did not copy"

    refs = set(re.findall(r'(?:src|href)="([^"]+)"', page))
    refs |= set(re.findall(r"""(?:fetch|bytes)\('([^']+)'""", page))
    refs |= {f"{m}{f}" for m in re.findall(r"var C = '([^']+)'", page)
             for f in ("engine.wasm", "mathlib.wasm", "plot.wasm", "model.wasm", "model.json", "model.xml")}
    assert refs, "no resources found in the page"
    for ref in refs:
        assert not ref.startswith(("/", "http:", "https:", "//")), f"{ref} is not relative to the folder"
        assert "token" not in ref, f"{ref} carries a session token into a portable export"
        assert (d / ref).is_file(), f"the page asks for {ref}, which the bundle does not carry"

    # the endpoint name and the element must name the same string, prefix included
    assert page.count("'local:" + panels_bundle.MODEL_ID) >= 2

    readme = (d / "README.md").read_text(encoding="utf-8")
    assert "python -m http.server" in readme
    assert "file://" in readme, "the README must say why opening the file directly cannot work"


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
    panel = panels["experiment_inhibit__EGFR"]
    ids = [k.id for k in panel.knobs]
    assert ids == ["inhibit_target", "inhibit_fraction"]
    assert all(k.target is None for k in panel.knobs)  # the derived formulas read them instead
    assert set(panel.simulation.derived) == {"ck_EGFR", "ck_MAPK1"}
    assert "inhibit_fraction" in panel.simulation.derived["ck_EGFR"]
    # every gene gets the experiment, with the same model-wide knobs; only its curves are its own
    other = panels["experiment_inhibit__MAPK1"]
    assert [k.id for k in other.knobs] == ids and other.simulation.derived == panel.simulation.derived
    assert {c.label for c in other.curves}.isdisjoint({c.label for c in panel.curves})


def test_a_structural_experiment_becomes_a_variant_of_the_model(tmp_path):
    """`pulse` and `remove_edge` rewrite the model's rules, so they are variants and not knobs.

    `experiments.apply_structure` is what the Explorer applies: `remove_edge` replaces a driver with `0 * driver`
    in an assignment rule, and `pulse` simulates to `t_off`, reads the drive there, and rewrites the
    `K_<kinase>` rule to a piecewise that relaxes back to 1 with time constant tau. Neither is a value a knob can
    set, so the library's own answer is a variant of the project a reader switches to (`AppVariant`), which
    `compile_models` then compiles. The cost is one SBML and one compiled model each, which is why the set is
    named by the caller rather than enumerated.
    """
    from phoskintime.networkmodel.sim import panels_bundle
    from phoskintime.networkmodel.sim.experiments import Perturbation

    model = _model(1, tmp_path)
    kinase = model.kinases[0]
    want = [(f"pulse_{kinase}_30", f"{kinase} withdrawn at 30 min",
             [Perturbation("pulse", kinase, t_off=30.0, tau=60.0)]),
            ("pulse_NOT_A_KINASE_30", "a kinase the model does not have",
             [Perturbation("pulse", "NOT_A_KINASE", t_off=30.0, tau=60.0)])]
    paths, declared = panels_bundle.structural_variants(model, tmp_path, want)

    assert list(paths) == [f"pulse_{kinase}_30"], "a target the model lacks must be skipped, not faked"
    assert [v.id for v in declared] == [f"pulse_{kinase}_30"]
    rewritten = paths[f"pulse_{kinase}_30"].read_text(encoding="utf-8")
    assert rewritten != model.sbml, "the variant is the same model"
    # the kinase drive now relaxes after t_off: a piecewise with an exponential, as the Explorer writes it
    assert "piecewise" in rewritten and "exp" in rewritten
    # and nothing is written for an empty request
    assert panels_bundle.structural_variants(model, tmp_path, ()) == ({}, ())


def test_the_variants_of_an_export_are_named_and_not_edited_into_the_code(monkeypatch):
    """Which interactions an export ships is a caller's choice: a spec string, not a constant in this module.

    ``phoskintime export webapp --remove-edge`` reads it on the command line; the app builds its bundle in
    process and takes no argument, so the environment names the variants of that build.
    """
    from phoskintime.networkmodel.sim import panels_bundle as pb

    got = pb.structural_spec("MAPK1->EGFR_T_693, tf:MYC->ABL2, pulse:EGFR@30/90")
    assert [v[0] for v in got] == ["no_MAPK1_EGFR_T_693", "no_tf_MYC_ABL2", "pulse_EGFR_30"]
    assert [v[1] for v in got] == ["without MAPK1 on EGFR T693", "without MYC on ABL2",
                                   "EGFR withdrawn at 30 min"]
    edge, tf, pulse = (v[2][0] for v in got)
    assert (edge.kind, edge.kinase, edge.site) == ("remove_edge", "MAPK1", "EGFR_T_693")
    assert (tf.kind, tf.tf, tf.gene) == ("remove_edge", "MYC", "ABL2")
    assert (pulse.kind, pulse.target, pulse.t_off, pulse.tau) == ("pulse", "EGFR", 30.0, 90.0)
    assert pb.structural_spec("") == () and pb.structural_spec(None) == ()
    with pytest.raises(ValueError, match="an interaction is"):
        pb.structural_spec("MAPK1 EGFR_T_693")

    # the default of an export nobody named one for: empty, or what the environment names
    monkeypatch.delenv(pb.VARIANTS_ENV, raising=False)
    assert pb.structural_default() == ()
    monkeypatch.setenv(pb.VARIANTS_ENV, "MAPK1->EGFR_T_693")
    assert [v[0] for v in pb.structural_default()] == ["no_MAPK1_EGFR_T_693"]
    # a typo in the environment costs the variant, never the bundle
    monkeypatch.setenv(pb.VARIANTS_ENV, "not an interaction")
    assert pb.structural_default() == ()


def test_a_bundle_of_a_variant_carries_a_model_of_it_the_page_can_switch_to(tmp_path):
    """The whole route: a named interaction becomes a second compiled model the exported page offers.

    The variant is derived from the **exported copy** and not from the run's model: the panels read the knob
    parameters and the occupancy rules `exchange.panels_sbml.enriched` adds, and a variant without them answers
    every curve of every panel with null.
    """
    import libsbml

    from phoskintime.networkmodel.sim import panels_bundle as pb

    model = _model(1, tmp_path)
    out = pb.build(None, tmp_path / "export", model=model, points=20, data=False, end=10.0,
                   structural=pb.structural_spec("MAPK1->EGFR_T_693"))
    d = Path(out["path"])
    assert out["variants"] == ["default", "no_MAPK1_EGFR_T_693"]
    for folder in ("default", "no_MAPK1_EGFR_T_693"):
        for needed in ("model.xml", "model.wasm", "model.json"):
            assert (d / "models" / folder / needed).is_file(), f"{folder}/{needed}"

    doc = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    app = doc["answers"]["default"]["app"]
    assert [(v["id"], v["label"]) for v in app["variants"]] == [
        ("default", "all interactions"), ("no_MAPK1_EGFR_T_693", "without MAPK1 on EGFR T693")]
    # the panels of a variant are the panels of the default: the same page, the other model under it
    assert list(doc["answers"]["no_MAPK1_EGFR_T_693"]["panels"]) == list(doc["answers"]["default"]["panels"])

    text = (d / "models" / "no_MAPK1_EGFR_T_693" / "model.xml").read_text(encoding="utf-8")
    assert "inhibit_target" in text, "the variant is of the run's model, not of the copy the panels read"
    doc_sbml = libsbml.readSBMLFromString(text)      # the document has to outlive the rule read out of it
    rule = doc_sbml.getModel().getAssignmentRule("S_EGFR_T_693")
    assert "0 dimensionless * Kt_MAPK1" in libsbml.formulaToL3String(rule.getMath())

    # the portable page loads a compiled model per directory the bundle names, not the first one alone
    page = (d / "index.html").read_text(encoding="utf-8")
    assert "dirsOf" in page and "models[key]" in page, "the page would 404 on the variant's model.wasm"


def test_the_model_figure_binds_blocks_to_panels_the_app_carries(tmp_path):
    """The network as blocks a reader clicks, bound by the key path of each part.

    `App` refuses a figure that names a panel the app does not carry, so every binding has to resolve. The edges
    are the model's own: `explorer.interactions` reads which kinases a site's inflow uses, so the drawing shows
    what the fitted model does and not what the network was built from.
    """
    model = _model(1, tmp_path)
    app, panels = P.build(None, model=model, end=10.0, data=False)
    fig = app.figure
    assert fig is not None, "a model with genes and sites should draw a figure"
    assert fig.svg.startswith("<svg") and "data-k=" in fig.svg
    assert fig.panels, "no part of the drawing selects anything"
    for key, ids in fig.panels.items():
        assert ids, f"{key} binds no panel"
        for pid in ids:
            assert pid in panels, f"{key} names {pid}, which the app does not carry"
        # the key path of a part must actually be in the drawing
        assert f'data-k="{key}"' in fig.svg, key
    # the page that shows it opens on panels it names, and they are its own
    page = next(q for q in app.pages if q.figure)
    assert page.id == "model" and page.shown
    assert set(page.shown) <= set(page.panels)


def test_a_model_without_sites_draws_no_figure(tmp_path):
    """A drawing of nothing is worse than none: the figure is omitted rather than empty."""
    from phoskintime.networkmodel.app import figure as F

    model = _model(1, tmp_path)
    assert F.model_figure(model, [], {}, {}) is None
    assert F.model_figure(model, ["EGFR"], {"EGFR": []}, {}) is None, "no panel to bind, so no figure"


def test_the_drives_are_one_panel_per_entity(tmp_path):
    """A matrix of one-curve panels, not one frame of every drive: 27 activities in one plot is a thicket."""
    model = _model(1, tmp_path)
    app, panels = P.build(None, model=model, end=10.0, data=False)
    drives = next(page for page in app.pages if page.id == "drives")
    assert len(drives.panels) == len(model.kinases) + len(P._tf_drives(model))
    for pid in drives.panels:
        assert len(panels[pid].curves) == 1, f"{pid} is not one entity"
    # every curve of the page is a drive of the model, and each appears once
    drawn = [panels[pid].curves[0].id for pid in drives.panels]
    assert len(set(drawn)) == len(drawn)
    assert all(c.startswith(("K_", "TFD_")) for c in drawn)


def test_the_default_genes_put_those_with_phosphosites_first():
    """Only a gene with phosphosites has experiments, so the default selection takes those first, in order."""
    genes = ["AR", "ABL2", "ATF1", "EGFR", "BRCA1", "MAPK1"]
    sites = {"ABL2": ["Y_439"], "EGFR": ["T_693"], "MAPK1": ["T_185"], "ATF1": []}
    assert P.default_genes(genes, sites, cap=4) == ["ABL2", "EGFR", "MAPK1", "AR"]
    assert P.default_genes(genes, sites) == ["ABL2", "EGFR", "MAPK1", "AR", "ATF1", "BRCA1"]
    assert P.default_genes(genes, {}, cap=2) == ["AR", "ABL2"], "with no sites at all, the model's order"


def test_the_experiment_pages_mirror_the_explorer_presets(tmp_path):
    """One page per experiment, each with a panel of every site and one panel per site.

    `pulse` and `remove_edge` are deliberately absent: the kinase drive is a boundary species written by an
    assignment rule whose body is a literal piecewise of time, so there is no parameter for a knob to turn and a
    timed change is overwritten by the rule. Giving them a page would need the exporter to write a gated drive.
    """
    model = _model(1, tmp_path)
    app, panels = P.build(None, model=model, end=10.0, data=False)
    ids = {page.id for page in app.pages}
    assert {"experiment", "experiment_knockout", "experiment_knockdown",
            "experiment_dose_response", "experiment_d5"} <= ids
    assert "experiment_pulse" not in ids and "experiment_remove_edge" not in ids
    n_sites = {g: len(panels[f"experiment_inhibit__{g}"].curves) for g in ("EGFR", "MAPK1")}
    assert n_sites == {"EGFR": 2, "MAPK1": 1}
    for page in app.pages:
        if not page.id.startswith("experiment"):
            continue
        # one panel per gene, every site of that gene on it, one set of knobs that moves them together
        genes = [pid.rsplit("__", 1)[1] for pid in page.panels]
        assert genes == ["EGFR", "MAPK1"], f"{page.id} carries the experiments of {genes}"
        for pid, gene in zip(page.panels, genes):
            panel = panels[pid]
            assert panel.knobs, f"{pid} carries no knob"
            assert len(panel.curves) == n_sites[gene], f"{pid} draws {len(panel.curves)} of {n_sites[gene]} sites"
    # knockout spends no grid on a fraction: its formula fixes it, so the whole budget buys targets
    ko = panels["experiment_knockout__EGFR"]
    assert [k.id for k in ko.knobs] == ["knockout_target"]
    assert all("(1)" in f for f in ko.simulation.derived.values())
    assert len(ko.knobs[0].choices) >= len(panels["experiment_inhibit__EGFR"].knobs[0].choices)


def test_the_dose_response_page_scans_the_explorer_fractions(tmp_path):
    """A page scan runs its values as real simulations (one grid request), not as interpolations of the knob."""
    model = _model(1, tmp_path)
    app, panels = P.build(None, model=model, end=10.0, data=False)
    page = next(q for q in app.pages if q.id == "experiment_dose_response")
    assert len(page.scan) == 1
    scan = page.scan[0]
    assert scan.knob == "dose_response_fraction"
    assert scan.values == (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0), "not the Explorer's doses"
    assert scan.on is False, "the page would open with seven curves and a legend before a knob was touched"
    # the knob the scan names must be declared by the panels of that page
    for pid in page.panels:
        assert any(k.id == scan.knob for k in panels[pid].knobs), pid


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
    out = panels_bundle.build(None, tmp_path / "export", model=model, points=20, data=False, end=10.0)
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


def test_the_distributive_bundle_simulates_its_site_curves(tmp_path):
    """A distributive run's panels must name the variable its model really has.

    The distributive family has no ``Xsite_<gene>_<site>``: each site is carried only by its own state, so
    ``with_site_occupancy`` returns the model unchanged (``test_explorer_shows_site_occupancy_and_keeps_the_dynamics``
    pins that). A panel that asked for ``Xsite_`` anyway made the engine refuse the whole request --
    ``model ... has no selection Xsite_...`` -- and every curve of every panel of the app came back null, which the
    page showed as "did not run at these settings". Only code 1 was ever bundled end to end, so nothing caught it.
    """
    out, _ = _bundle(tmp_path, code=0)
    got = _run_in_node(out["path"], "EGFR_phospho", {})
    assert got["status"] == 200, got.get("detail")
    assert got["ok"] is True, got.get("detail")
    assert "X_EGFR_T_693" in got["curves"], sorted(got["curves"])  # the state is the occupancy here
    assert not any(c.startswith("Xsite_") for c in got["curves"]), sorted(got["curves"])
    series = got["curves"]["X_EGFR_T_693"]
    values = series[0] if isinstance(series[0], list) else series
    assert len(values) == got["x"]
    assert all(isinstance(v, (int, float)) for v in values) and values[0] > 0


def test_a_knob_changes_the_simulated_curves(tmp_path):
    """The inhibition knob reaches the engine through the bundle, not only through the SBML."""
    out, _ = _bundle(tmp_path)
    flat = lambda r: (r["curves"]["Xsite_EGFR_T_693"][0]  # noqa: E731
                      if isinstance(r["curves"]["Xsite_EGFR_T_693"][0], list) else r["curves"]["Xsite_EGFR_T_693"])
    base = _run_in_node(out["path"], "experiment_inhibit__EGFR", {"inhibit_target": 0, "inhibit_fraction": 0})
    full = _run_in_node(out["path"], "experiment_inhibit__EGFR", {"inhibit_target": 0, "inhibit_fraction": 1})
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
