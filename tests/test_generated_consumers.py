"""The consumers of a model with generated forms (phase 3b): the SBGN maps, the time-resolved export, the posterior
ensemble's series, the steady-state summaries and design files read a generated form table (``F_<gene>_<code>``,
model.form_table) instead of raising a bare FormsError. Each is run on ``models/examples/methylation_chain.toml``
(H3 with K_4 and K_9, four states each, and B with K_1), built without data (model.unfitted)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_bundle_1_4 import _unfitted


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return _unfitted(tmp_path_factory.mktemp("gen"))


def _states(mp) -> dict:
    """{species id label of a glyph: {site: state value}} of a PD map's macromolecules with state variables."""
    out = {}
    for g in mp.glyph:
        sv = {c.state.variable: c.state.value or "" for c in (g.glyph or []) if c.state is not None}
        if sv:
            out.setdefault(g.label.text, []).append(sv)
    return out


def test_sbgn_maps_of_a_plan_show_each_site_s_state(built, tmp_path):
    from phoskintime.networkmodel.exchange import sbgn

    _, model = built
    res = sbgn.write_sbgn(model.plan, tmp_path, stem="gen")
    assert not res["errors"], res["errors"]
    states = _states(sbgn.pd_map(model.plan))
    assert len(states["H3"]) == 16 and len(states["B"]) == 4
    assert {"K_4": "me1", "K_9": "me2"} in states["H3"]  # F_H3_9
    assert {"K_4": "", "K_9": ""} in states["H3"]  # the unmodified form


def test_sbgn_maps_of_the_sbml_read_back(built):
    """The Explorer's maps (app.sbgn) read the forms' states from the species' SBML names."""
    from phoskintime.networkmodel.app import sbgn as app_sbgn

    folder, model = built
    xml = (folder / "model.xml").read_text()
    plan = app_sbgn.plan_from_sbml(xml)
    assert plan.form_states["F_H3_9"] == {"K_4": "me1", "K_9": "me2"} and plan.form_states["F_H3_0"] == {}
    out = app_sbgn.maps(xml, "gen")
    texts = {s["t"] for g in out["view"]["pd"]["glyphs"] for s in g["s"]}
    assert {"me1@K_4", "me2@K_9", "me3@K_1"} <= texts
    assert out["report"]["pd"]["glyphs"] > 20


def test_the_time_resolved_export_and_its_fluxes(built, tmp_path):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of
    from phoskintime.networkmodel.sim.time_resolved import RunModel, dydt_from_fluxes, export_model, state_names_of

    _, model = built
    sys = model.sys
    idx = sys.idx
    params = {g: np.atleast_1d(np.asarray(getattr(sys, g), dtype=float)) for g in sys.parameter_groups}
    rm = RunModel(run_dir=Path("."), sys=sys, model_id=int(model.mechanism.model_code or 0), params=params,
                  y0=np.asarray(sys.data_y0(), dtype=float), state_names=state_names_of(idx),
                  site_labels=[(p, s) for i, p in enumerate(idx.proteins) for s in idx.sites[i]],
                  solver={"rtol": 1e-8, "atol": 1e-8, "max_steps": 200000}, drive_extrapolation="hold",
                  drive_tau=60.0, obs_times={"protein": [0.0, 5.0, 30.0], "phospho": [0.0, 5.0, 30.0],
                                             "rna": [0.0, 10.0]}, status=None, metadata={})
    rm.sbml = model_of(sys)
    out = export_model(rm, tmp_path / "tr", export_fluxes=True)
    fx = pd.read_csv(out / "knots" / "fluxes.csv", keep_default_na=False)
    dy = pd.read_csv(out / "knots" / "dydt.csv")
    ref = dy[rm.state_names].to_numpy()
    rebuilt = dydt_from_fluxes(rm.state_names, fx, dy["time"].to_numpy())
    assert np.max(np.abs(rebuilt - ref)) <= 1e-12 * max(1.0, np.max(np.abs(ref)))
    moves = fx[fx["flux"].isin(["methylation", "demethylation"])]
    assert set(moves["site"]) == {"K_1", "K_4", "K_9"}  # the move reactions' sites (rx_..._<site>_f<k>_f<k>)


def test_posterior_ensemble_state_value_reads_the_table(built):
    from phoskintime.networkmodel.analysis.posterior_ensemble import state_value
    from phoskintime.networkmodel.fit.objective_np import _observable
    from phoskintime.networkmodel.model.observables import Observables

    _, model = built
    idx = model.sys.idx
    i = idx.p2i["H3"]
    table, off = idx.table(i), int(idx.offset_y[i])
    Y = np.random.default_rng(2).uniform(0.1, 1.0, size=(4, idx.state_dim))
    obs = getattr(idx, "observables", None) or Observables.default()
    for layer, site in (("protein", 0), ("phospho", 0), ("phospho", 1), ("mrna", 0)):
        v = state_value(Y, off, 0, len(idx.sites[i]), layer, site, "generated", forms=idx.forms, observables=obs,
                        table=table)
        ref = [_observable(Y, off, 0, len(idx.sites[i]), t, 0, layer=layer, site=site, layout="generated",
                           normalise=False, forms=idx.forms, observables=obs, table=table) for t in range(4)]
        assert np.allclose(v, ref, rtol=1e-14, atol=0)  # vectorised over time: the same states, summed
    me2 = state_value(Y, off, 0, 2, "phospho", 0, "generated", forms=idx.forms, observables=obs, table=table,
                      pattern=((0, ("me2",)),))
    assert np.allclose(me2, Y[:, [off + 1 + k for k in table.with_site(0, "me2")]].sum(axis=1), rtol=0, atol=0)


def test_the_steady_state_summaries(built, tmp_path):
    from phoskintime.networkmodel.uncertainty.steady_state_analysis import plot_steady_state_all, \
        steady_state_tail_report

    _, model = built
    sys, idx = model.sys, model.sys.idx
    y = np.asarray(sys.data_y0(), dtype=float)
    Y = np.vstack([y, y])
    rep = {r["protein"]: r for r in steady_state_tail_report(Y, idx)}
    h3 = idx.p2i["H3"]
    off = int(idx.offset_y[h3])
    assert rep["H3"]["final_total_protein"] == pytest.approx(y[off + 1: off + 17].sum(), rel=1e-15)
    plot_steady_state_all(np.array([0.0, 1.0]), Y, sys, idx, str(tmp_path))
    ss = pd.read_csv(tmp_path / "steady_state_summary" / "steady_state_protein_summary.csv").set_index("protein")
    assert ss.loc["H3", "P_phos_ss"] == pytest.approx(y[off + 2: off + 17].sum(), rel=1e-12)
    assert ss.loc["H3", "P_unphos_ss"] == pytest.approx(y[off + 1], rel=1e-15)


def test_a_design_file_on_generated_forms(built, tmp_path):
    from phoskintime.networkmodel.uncertainty import design_file as DF
    from tests.test_design_file import _write

    _, model = built
    oids = ["obs_phospho_H3_K_4"] * 3 + ["obs_protein_H3"] * 3
    res = DF.score(_write(tmp_path / "d", oids, [0.0, 30.0, 60.0] * 2, 0.1), model)
    assert res["n_rows"] == 6 and np.isfinite(res["singular_values"]).all()
