"""The Experiment Explorer end to end, on a small synthetic finished run.

A finished run, to the app, is a run folder with ``scalar_objective.csv`` and ``model/model.xml``. The fixture writes
one from ``tests.test_export_petab.Sys`` -- EGFR (T_693, Y_1172) and MAPK1 (T_185), both kinases, distributive --
so no fit runs and no real data is read. It adds the optional files that switch on the Explorer's other paths: the
family in ``metadata.json``, the baseline times in ``model_spec/spec.json``, observed fold changes in
``observations_scaled/`` and Laplace draws in ``posterior/``.

The simulations themselves run in the Explorer's own simulation process (``_worker_main``, a ``spawn`` process),
exactly as they do in the app. One Explorer serves the whole module, so the model is compiled once.
"""
from __future__ import annotations

import io
import json
import time

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.app import explorer as ex
from phoskintime.networkmodel.app.backend import BusyError, Session

PROJECT, RUN = "ex", "fit1"
GENES = ["EGFR", "MAPK1"]
#: a short grid keeps every simulation quick; the Explorer's own default is 960 min at 1000 points
GRID = {"t_end": 60.0, "n": 120, "spacing": "log"}
#: the slowest experiment of the module (the Gaussian-process continuation) finishes well inside this
TIMEOUT = 300.0


def _write_run(run_dir) -> None:
    """A finished run of the synthetic system, with every optional file the Explorer reads."""
    import phoskintime.networkmodel.exchange.sbml as sx
    from phoskintime.networkmodel.exchange.sbml_model import write_sbml
    from tests.test_export_petab import Sys

    s = Sys(0)
    (run_dir / "model").mkdir(parents=True)
    assert write_sbml(sx.make_plan(s, s.p, model_code=0), s, run_dir / "model" / "model.xml")["errors"] == 0
    (run_dir / "scalar_objective.csv").write_text("objective\n1.0\n", encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps({"effective_settings": {"model": "distributive"}}),
                                           encoding="utf-8")
    (run_dir / "model_spec").mkdir()
    (run_dir / "model_spec" / "spec.json").write_text(
        json.dumps({"settings": {"baseline_times": {"rna": 0.0, "protein": 0.0, "phospho": 0.0}}}), encoding="utf-8")

    obs = run_dir / "observations_scaled"
    obs.mkdir()
    t = [0.0, 5.0, 15.0, 30.0, 60.0]
    pd.DataFrame({"protein": np.repeat(GENES, len(t)), "time": t * 2,
                  "fc": [1.0, 1.1, 1.2, 1.15, 1.1] * 2}).to_csv(obs / "rna.csv", index=False)
    pd.DataFrame({"protein": np.repeat(GENES, len(t)), "time": t * 2,
                  "fc": [1.0, 1.05, 1.1, 1.1, 1.05] * 2}).to_csv(obs / "protein.csv", index=False)
    pd.DataFrame({"protein": ["EGFR"] * len(t), "psite": ["T_693"] * len(t), "time": t,
                  "fc": [1.0, 1.4, 1.6, 1.3, 1.1]}).to_csv(obs / "phospho.csv", index=False)

    # Laplace draws: the fitted values, jittered by a few percent (lognormal, so every rate stays positive)
    rng = np.random.default_rng(0)
    cols = {}
    for group in ("c_k", "A_i", "B_i", "C_i", "D_i", "E_i"):
        for i, gene in enumerate(GENES):
            cols[f"{group}[{gene}]"] = float(s.p[group][i]) * np.exp(rng.normal(0.0, 0.05, 24))
    (run_dir / "posterior").mkdir()
    pd.DataFrame(cols).to_csv(run_dir / "posterior" / "posterior_samples.csv", index=False)


@pytest.fixture(scope="module")
def explorer(tmp_path_factory):
    """One Explorer on a session that holds the synthetic finished run."""
    session = Session(tmp_path_factory.mktemp("explorer") / "ws", max_upload_bytes=1 << 20)
    session.create_example(PROJECT)
    folder = session.project_dir(PROJECT) / "runs" / RUN    # run_dir() refuses a run that does not exist yet
    folder.mkdir(parents=True)
    _write_run(folder)
    x = ex.Explorer(session)
    yield x
    if x._engine is not None:                              # the simulation process: end it with the module
        proc = x._engine[0]
        proc.terminate()
        proc.join(5)


def run(x, **spec) -> str:
    """Start an experiment and wait for it; returns its key. The job must finish, not fail or stop."""
    out = x.start({"project": PROJECT, "run": RUN, "grid": GRID, **spec})
    deadline = time.monotonic() + TIMEOUT
    while x.status()["state"] == "running":
        assert time.monotonic() < deadline, f"still running after {TIMEOUT} s: {x.status()}"
        time.sleep(0.05)
    status = x.status()
    assert status["state"] == "finished", status
    assert status["key"] == out["key"]
    return out["key"]


# --------------------------------------------------------------------------------------------- the model

def test_the_model_offers_its_genes_variables_controls_and_presets(explorer):
    info = explorer.model_info(PROJECT, RUN)
    assert info["genes"] == GENES and set(info["kinases"]) == set(GENES)
    assert info["family"] == "distributive"                # from metadata.json
    assert info["draws"] is True                           # posterior/posterior_samples.csv
    ids = {v["id"] for v in info["variables"]}
    assert {"R_EGFR", "P_EGFR", "X_EGFR_T_693", "X_MAPK1_T_185"} <= ids
    assert set(info["presets"]) == {"timecourse", "d5", "inhibit", "knockout", "dose_response", "pulse",
                                    "knockdown"}
    assert {c["key"] for c in info["controls"]} >= {"kinase_activity", "mrna_synthesis", "dephosphorylation"}
    assert info["quantities"] == list(ex.QUANTITIES)
    assert info["run"] == RUN and info["bundle"] is None


# ------------------------------------------------------------------------------------------- simulations

def test_a_timecourse_is_the_baseline_alone_and_starts_at_fold_change_one(explorer):
    key = run(explorer, preset="timecourse")
    info = explorer.result_info(key)
    assert info["scenarios"] == ["baseline"] and info["ready"] == ["baseline"]
    assert info["t_end"] == pytest.approx(GRID["t_end"])
    assert info["meta"]["family"] == "distributive" and info["meta"]["run"] == RUN
    assert info["meta"]["baseline_times"] == {"rna": 0.0, "protein": 0.0, "phospho": 0.0}

    (p,) = explorer.plot_data(key, ["P_EGFR"], "fold_change", [])
    assert p["var"] == "P_EGFR" and list(p["series"]) == ["baseline"]
    # the fold change is taken at the protein baseline time, 0 min, so the curve starts at exactly 1
    assert float(p["series"]["baseline"][0]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(p["time"]) > 0)


def _moved(explorer, fraction):
    """The variables an EGFR inhibition of ``fraction`` moves away from the prediction, and the quantity plots."""
    key = run(explorer, preset="inhibit", target="EGFR", fraction=fraction)
    info = explorer.result_info(key)
    assert info["scenarios"][0] == "baseline" and len(info["scenarios"]) == 2
    scenario = info["scenarios"][1]
    variables = [v for v in info["variables"] if v.startswith(("X_", "P_", "R_"))]
    plots = {q: {p["var"]: p for p in explorer.plot_data(key, variables, q, [scenario])} for q in ex.QUANTITIES}
    moved = [v for v in variables if np.nanmax(np.abs(plots["delta"][v]["series"][scenario])) > 1e-9]
    return moved, plots, variables


def test_an_inhibition_differs_from_the_baseline_and_the_quantities_mean_what_they_say(explorer):
    moved, plots, variables = _moved(explorer, 1.0)
    # the baseline against itself is no change: delta 0 and log2 ratio 0, at every time
    for v in variables:
        assert np.allclose(plots["delta"][v]["series"]["baseline"], 0.0)
        assert np.allclose(plots["log2_ratio"][v]["series"]["baseline"], 0.0)
    # EGFR phosphorylates all three sites (W_global's first column), so inhibiting it fully moves them
    assert {"X_EGFR_T_693", "X_EGFR_Y_1172", "X_MAPK1_T_185"} <= set(moved), moved


def test_fraction_is_the_part_inhibited_not_the_part_left(explorer):
    """``inhibit`` multiplies c_k by ``1 - fraction`` (sim/experiments.py): 0 inhibits nothing, 1 everything. Easy to
    read the other way round -- this test was first written that way -- so the meaning is pinned here."""
    none, _, _ = _moved(explorer, 0.0)
    assert none == [], f"an inhibition of 0 % changed {none}"


def test_every_preset_runs(explorer):
    for preset, target in (("d5", None), ("knockout", "MAPK1"), ("knockdown", "EGFR"), ("dose_response", "EGFR"),
                           ("pulse", "EGFR")):
        key = run(explorer, preset=preset, target=target, fraction=0.5, t_off=20.0)
        info = explorer.result_info(key)
        assert len(info["scenarios"]) >= 2, (preset, info["scenarios"])
        assert info["ready"] == info["scenarios"], preset


def test_a_custom_experiment_of_controls_and_a_removed_edge(explorer):
    spec = {"preset": "custom",
            "controls": [{"control": "kinase_activity", "targets": ["EGFR"], "scale": 0.2, "t_on": 10, "t_off": 40},
                         {"control": "mrna_synthesis", "targets": ["MAPK1"], "scale": 2.0}],
            "edges": [{"kinase": "EGFR", "site": "EGFR_T_693"}]}
    key = run(explorer, **spec)
    info = explorer.result_info(key)
    assert info["scenarios"] == ["baseline", "custom"]
    assert "EGFR" in info["meta"]["description"] and info["meta"]["abbr"]


def test_the_same_experiment_again_comes_from_memory(explorer):
    key = run(explorer, preset="knockout", target="EGFR")
    out = explorer.start({"project": PROJECT, "run": RUN, "grid": GRID, "preset": "knockout", "target": "EGFR"})
    assert out == {"key": key, "state": "finished"}
    assert explorer.status()["message"] == "from memory"


def test_plotted_variables_are_refined_on_the_fine_grid(explorer):
    grid = {"t_end": 60.0, "n": ex.COARSE_POINTS + 500, "spacing": "linear"}
    key = run(explorer, preset="timecourse", grid=grid, focus=["P_EGFR"])
    fine = explorer.result_info(key)["fine"]
    assert fine["n_times"] == grid["n"] and fine["variables"] == ["P_EGFR"]
    (p,) = explorer.plot_data(key, ["P_EGFR"], "value", [])
    assert p["source"] == "fine" and p["n_total"] == grid["n"]
    # asking for one more plotted variable adds it to the same result, without simulating everything again
    out = explorer.start({"project": PROJECT, "run": RUN, "grid": grid, "preset": "timecourse",
                          "focus": ["P_EGFR", "R_EGFR"]})
    assert out["key"] == key
    deadline = time.monotonic() + TIMEOUT
    while explorer.status()["state"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert set(explorer.result_info(key)["fine"]["variables"]) == {"P_EGFR", "R_EGFR"}


def test_observed_points_are_drawn_with_the_fold_change_only(explorer):
    key = run(explorer, preset="timecourse")
    (p,) = explorer.plot_data(key, ["X_EGFR_T_693"], "fold_change", [], observed=True)
    assert p["observed"]["time"] == [0.0, 5.0, 15.0, 30.0, 60.0]
    assert p["observed"]["fc"] == [1.0, 1.4, 1.6, 1.3, 1.1]
    (q,) = explorer.plot_data(key, ["X_EGFR_T_693"], "value", [], observed=True)
    assert q["observed"] is None                          # observations are fold changes: not drawn on amounts


def test_posterior_bands_bracket_the_prediction(explorer):
    key = run(explorer, preset="inhibit", target="EGFR", fraction=0.5, bands=True)
    info = explorer.result_info(key)
    assert info["bands"] is True
    scenario = info["scenarios"][1]
    (p,) = explorer.plot_data(key, ["P_EGFR"], "value", [scenario])
    hi, lo = p["bands"][scenario]
    assert np.all(hi >= lo - 1e-6)
    curve = p["series"][scenario]
    inside = np.mean((curve >= lo - 1e-6) & (curve <= hi + 1e-6))
    assert inside > 0.9, f"the prediction lies inside its own band at {inside:.0%} of the points"


@pytest.mark.parametrize("after, says", [
    ({"mode": "hold"}, None),
    ({"mode": "baseline", "tau": 30}, "returns to baseline"),
    ({"mode": "slope"}, "slope-matched"),
    ({"mode": "fit"}, "fitted to its last four"),
])
def test_what_the_drives_do_after_the_last_data_point(explorer, after, says):
    grid = {"t_end": 240.0, "n": 120, "spacing": "log"}
    key = run(explorer, preset="timecourse", grid=grid, after_data=after)
    meta = explorer.result_info(key)["meta"]
    assert meta["spec"]["after_data"]["mode"] == after["mode"]
    if says:
        assert says in meta["abbr_long"], meta["abbr_long"]


def test_the_uncertain_continuation_draws_a_band_around_the_prediction(explorer):
    grid = {"t_end": 240.0, "n": 120, "spacing": "log"}
    key = run(explorer, preset="timecourse", grid=grid, after_data={"mode": "gp", "draws": 6, "seed": 1},
              focus=["P_EGFR"])
    info = explorer.result_info(key)
    assert info["meta"]["spec"]["after_data"]["mode"] == "gp"
    assert "Gaussian process" in info["meta"]["abbr_long"]
    (p,) = explorer.plot_data(key, ["P_EGFR"], "value", [])
    if p["bands"]:                                         # the band of the continuation rides on the baseline
        hi, lo = p["bands"]["baseline"]
        assert np.all(hi >= lo - 1e-6)


# --------------------------------------------------------------------------------------------- the impact

@pytest.mark.parametrize("modality", ["mrna", "protein"])
def test_the_impact_table_ranks_genes_by_their_end_point_change(explorer, modality):
    key = run(explorer, preset="knockout", target="EGFR")
    scenario = explorer.result_info(key)["scenarios"][1]
    imp = explorer.impact_json(key, scenario, modality)
    assert imp["scenario"] == scenario and imp["modality"] == modality and "delta_full" not in imp
    genes = [row["gene"] for row in imp["rows"]]
    assert set(genes) <= set(GENES)
    ends = [abs(row["log2_end"] or 0.0) for row in imp["rows"]]
    assert ends == sorted(ends, reverse=True)
    # a scenario name it does not know falls back to the first perturbed one
    assert explorer.impact_json(key, "baseline", modality)["scenario"] == scenario


# --------------------------------------------------------------------------------------------- the exports

def test_the_table_exports_carry_every_quantity_of_every_scenario(explorer):
    key = run(explorer, preset="knockout", target="MAPK1")
    info = explorer.result_info(key)
    data, name, ctype = explorer.export_data(key, "csv", ["P_EGFR", "R_MAPK1"])
    assert name.endswith(".csv") and ctype.startswith("text/csv") and name.startswith(RUN)
    df = pd.read_csv(io.BytesIO(data))
    assert list(df.columns) == ["scenario", "time", "variable", "label", *ex.QUANTITIES]
    assert len(df) == len(info["scenarios"]) * info["n_times"] * 2
    assert set(df["scenario"]) == set(info["scenarios"]) and set(df["variable"]) == {"P_EGFR", "R_MAPK1"}

    data, name, _ = explorer.export_data(key, "parquet", ["P_EGFR", "R_MAPK1"])
    assert name.endswith(".parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(io.BytesIO(data)), df, check_dtype=False)

    data, name, _ = explorer.export_data(key, "npz")
    z = np.load(io.BytesIO(data))
    assert z["values"].shape == (len(info["scenarios"]), info["n_times"], len(info["variables"]))
    assert list(z["scenarios"]) == info["scenarios"] and json.loads(str(z["info_json"]))["run"] == RUN

    with pytest.raises(ValueError, match="csv, parquet or npz"):
        explorer.export_data(key, "xlsx")


def test_the_scenario_sbml_is_valid_and_names_the_change(explorer):
    import libsbml

    key = run(explorer, preset="inhibit", target="EGFR", fraction=0.25)
    scenario = explorer.result_info(key)["scenarios"][1]
    data, name, ctype = explorer.export_sbml(key, scenario)
    assert ctype == "application/xml" and name.endswith(".xml")
    doc = libsbml.readSBMLFromString(data.decode())
    assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0 and doc.getModel() is not None
    with pytest.raises(KeyError):
        explorer.export_sbml(key, "no such scenario")


@pytest.mark.parametrize("fmt, magic", [("png", b"\x89PNG"), ("pdf", b"%PDF")])
def test_every_figure_panel_renders(explorer, fmt, magic):
    key = run(explorer, preset="knockout", target="EGFR", bands=True)
    scenario = explorer.result_info(key)["scenarios"][1]
    base = {"key": key, "scenarios": [scenario], "scenario": scenario, "fmt": fmt}

    views = [
        {"panel": "trajectories", "vars": ["P_EGFR", "X_EGFR_T_693"], "quantity": "fold_change", "observed": True,
         "changepoints": {"P_EGFR": [{"curve": "baseline", "times": [2.0, 9.5]},
                                     {"curve": scenario, "times": [5.0]}]}},
        {"panel": "trajectories", "vars": ["P_EGFR"], "quantity": "value", "xscale": "log", "yscale": "log"},
        {"panel": "trajectories", "vars": ["R_EGFR"], "quantity": "delta", "xscale": "symlog", "yscale": "symlog",
         "xlim": [1.0, 50.0], "ylim": [-1.0, 1.0]},
        {"panel": "delta", "modality": "mrna"},
        {"panel": "impact", "modality": "protein"},
    ]
    for view in views:
        data, name, ctype = explorer.export_figure({**base, **view})
        assert data.startswith(magic), view["panel"]
        assert name.endswith(f".{fmt}") and ctype == ("image/png" if fmt == "png" else "application/pdf")

    with pytest.raises(ValueError, match="at least one variable"):
        explorer.export_figure({**base, "panel": "trajectories", "vars": ["no_such_variable"]})
    with pytest.raises(ValueError, match="trajectories, delta or impact"):
        explorer.export_figure({**base, "panel": "pie"})
    with pytest.raises(ValueError, match="png or pdf"):
        explorer.export_figure({**base, "panel": "impact", "fmt": "svg"})


def test_the_binary_plot_message_has_the_layout_the_page_reads(explorer):
    key = run(explorer, preset="knockout", target="EGFR")
    scenario = explorer.result_info(key)["scenarios"][1]
    msg = explorer.plot_binary(key, ["P_EGFR", "R_EGFR"], "value", [scenario])
    n = int.from_bytes(msg[:4], "little")
    assert msg[4:8] == b"\0\0\0\0" and n % 8 == 0
    head = json.loads(msg[8:8 + n].decode())
    assert [p["var"] for p in head["plots"]] == ["P_EGFR", "R_EGFR"]
    first = head["plots"][0]
    times = np.frombuffer(msg[8 + n:8 + n + 8 * first["n"]], dtype="<f8")
    assert times.size == first["n"] and np.all(np.diff(times) > 0)


# ----------------------------------------------------------------------------------------- refusals and state

@pytest.mark.parametrize("spec, error", [
    ({"preset": "no_such_preset"}, "unknown experiment"),
    ({"preset": "custom"}, "no perturbation"),
    ({"preset": "custom", "controls": [{"control": "nope"}]}, "unknown control"),
    ({"preset": "custom", "controls": [{"control": "kinase_activity", "targets": ["EGFR"], "scale": -1}]},
     "must be >= 0"),
    ({"preset": "custom", "controls": [{"control": "kinase_activity", "targets": ["EGFR"], "scale": 0.5,
                                        "t_on": 20, "t_off": 10}]}, "later than"),
    ({"preset": "custom", "controls": [{"control": "kinase_activity", "targets": ["EGFR"], "scale": 0.5,
                                        "t_on": -1}]}, ">= 0 min"),
    ({"preset": "custom", "controls": [{"control": "kinase_activity", "targets": ["NOPE"], "scale": 0.5}]},
     "no parameter"),
    ({"preset": "timecourse", "after_data": {"mode": "rewind"}}, "after the data"),
    ({"preset": "timecourse", "after_data": {"mode": "baseline", "tau": 0}}, "must be > 0"),
    ({"preset": "timecourse", "after_data": {"mode": "gp", "draws": 5000}}, "0 to 1000"),
])
def test_a_bad_experiment_is_refused_before_anything_runs(explorer, spec, error):
    with pytest.raises(Exception, match=error):
        explorer.start({"project": PROJECT, "run": RUN, "grid": GRID, **spec})


def test_the_request_must_be_an_experiment(explorer):
    with pytest.raises(ValueError, match="must be an experiment"):
        explorer.start(["not", "a", "dict"])


def test_a_second_experiment_waits_for_the_first(explorer, monkeypatch):
    monkeypatch.setitem(explorer._job, "state", "running")
    with pytest.raises(BusyError):
        explorer.start({"project": PROJECT, "run": RUN, "grid": GRID, "preset": "d5"})


def test_a_result_no_longer_in_memory_says_so(explorer):
    with pytest.raises(KeyError, match="no longer in memory"):
        explorer.result_info("0" * 16)


def test_stop_asks_the_running_job_and_leaves_an_idle_one_alone(explorer, monkeypatch):
    before = explorer.status()
    assert explorer.stop() == before                       # nothing is running: nothing changes
    monkeypatch.setitem(explorer._job, "state", "running")
    monkeypatch.setitem(explorer._job, "stop", False)
    killed = []
    monkeypatch.setattr(explorer, "_kill_if_running", lambda key: killed.append(key))
    explorer.stop()
    assert explorer._job["stop"] is True
    time.sleep(1.3)                                        # stop() ends the process a second later if it is still busy
    assert killed == [explorer._job.get("key")]


def test_a_variable_definition_is_offered_in_latex_or_says_why_not(explorer):
    out = explorer.latex(PROJECT, RUN, "P_EGFR")
    assert isinstance(out, dict) and "state" in out
    with pytest.raises(KeyError, match="no variable"):
        explorer.latex(PROJECT, RUN, "not_a_variable")


# --------------------------------------------------------------------------------------- the pure helpers

def test_the_time_grids():
    log = ex.dense_grid(960.0, 50, "log")
    lin = ex.dense_grid(960.0, 50, "linear")
    assert log[0] == 0.0 and log[-1] == pytest.approx(960.0) and lin[-1] == pytest.approx(960.0)
    assert np.all(np.diff(log) > 0) and np.all(np.diff(lin) > 0)
    assert np.diff(log)[0] < np.diff(lin)[0]               # a log grid is dense early


def test_m4_keeps_the_extremes_of_every_pixel_column():
    t = np.linspace(0.0, 100.0, 10_001)
    y = np.sin(t)
    y[5_000] = 9.0                                         # a one-sample spike must survive decimation
    idx = ex.m4(t, [y], px=50)
    assert len(idx) < t.size and 5_000 in set(int(i) for i in idx)
    assert ex.m4(t, [y], t0=10.0, t1=20.0, px=50).size > 0


def test_figure_names_and_labels():
    assert ex.site_label("EGFR_Y_1172") == "EGFR pY1172"
    assert ex._fmt_time(250.4) == "250" and ex._fmt_time(2.345) == "2.35"
    for spec in ({"preset": "inhibit", "target": "EGFR", "fraction": 0.5},
                 {"preset": "custom", "controls": [{"control": "kinase_activity", "targets": ["EGFR"],
                                                    "scale": 0.2}]}):
        assert ex.describe(spec) and ex.short_name(spec)
        abbr, long = ex.abbreviation(spec)
        assert abbr and long


# ---------------------------------------------------------------------------------- SBGN, timed changes, kill

@pytest.mark.parametrize("kind", ["pd", "af"])
def test_the_sbgn_maps_of_a_scenario(explorer, kind):
    key = run(explorer, preset="knockout", target="EGFR")
    scenario = explorer.result_info(key)["scenarios"][1]
    data, name, ctype = explorer.export_sbgn(key, scenario, kind)
    assert ctype == "application/xml" and name.endswith(f"_{kind}.sbgn") and b"<sbgn" in data
    view = explorer.sbgn_view(key, scenario, kind)
    assert view["kind"] == kind and view["scenario"] == scenario
    assert view["n_glyphs"] == len(view["glyphs"]) > 0 and view["n_arcs"] == len(view["arcs"])
    with pytest.raises(ValueError, match="pd .* or af"):
        explorer.export_sbgn(key, scenario, "xx")


def test_a_timed_change_is_written_as_sbml_events(explorer):
    import libsbml

    key = run(explorer, preset="custom", controls=[{"control": "kinase_activity", "targets": ["EGFR"], "scale": 0.1,
                                                    "t_on": 10, "t_off": 40}])
    data, _, _ = explorer.export_sbml(key, "custom")
    model = libsbml.readSBMLFromString(data.decode()).getModel()
    # switched on at 10 min and off at 40: the scenario's SBML carries the switches as events
    assert model.getNumEvents() >= 2


def test_preparing_the_uncertain_continuation_returns_at_once(explorer):
    out = explorer.prepare({"project": PROJECT, "run": RUN, "grid": {"t_end": 240.0},
                            "after_data": {"mode": "gp"}})
    assert out == {"state": "preparing", "t_end": 240.0}


def test_a_busy_simulation_process_is_ended_and_a_fresh_one_warmed(explorer, monkeypatch):
    """``_kill_if_running`` terminates the process if it has not stopped, kills it if terminate was not enough, and
    queues the open model on a new one."""
    class Proc:
        def __init__(self, survives_terminate):
            self.calls, self.alive = [], True
            self.survives = survives_terminate

        def terminate(self):
            self.calls.append("terminate")
            self.alive = self.survives

        def kill(self):
            self.calls.append("kill")
            self.alive = False

        def join(self, timeout=None):
            self.calls.append("join")

        def is_alive(self):
            return self.alive

    sent = []
    monkeypatch.setattr(explorer, "_send", lambda msg: sent.append(msg))
    monkeypatch.setitem(explorer._job, "state", "running")
    monkeypatch.setitem(explorer._job, "key", "k1")
    for survives, expected in ((False, ["terminate", "join"]), (True, ["terminate", "join", "kill", "join"])):
        proc = Proc(survives)
        monkeypatch.setattr(explorer, "_engine", (proc, None, None))
        explorer._kill_if_running("k1")
        assert proc.calls == expected
    # the fresh process is warmed half a second after each kill: wait for both, so no timer outlives the test (on a
    # slow runner one fired after it, when _send was the real one again and the engine still the fake)
    deadline = time.monotonic() + 10.0
    while sum(m[0] == "warm" for m in sent) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert sum(m[0] == "warm" for m in sent) == 2 and sent[-1][0] == "warm"
    # another key, or a finished job: nothing is ended
    proc = Proc(False)
    monkeypatch.setattr(explorer, "_engine", (proc, None, None))
    explorer._kill_if_running("another")
    assert proc.calls == []


# ---------------------------------------------------------------------------------------------- the web app

def _fake_build(monkeypatch, built: list):
    """Stand in for the sbmlsim-web export, which compiles the model to WebAssembly: the Explorer's own logic --
    its key, its cache, its rebuild of a half-written bundle, its pruning -- is what is under test here."""
    from phoskintime.networkmodel.sim import panels_bundle

    def export(run_dir, out_dir, genes=None, points=300, model=None):
        root = out_dir / panels_bundle.MODEL_ID
        (root / "web").mkdir(parents=True, exist_ok=True)
        (root / "index.html").write_text("<!DOCTYPE html><title>app</title>", encoding="utf-8")
        (root / "web" / "VERSION.json").write_text(json.dumps({"version": "test"}), encoding="utf-8")
        built.append((genes, points))

    def verify(root):
        if not (root / "index.html").is_file():
            raise ValueError("no bundle")
        return {"contract": "test", "title": "app", "pages": 1, "panels": 1, "bytes": 1, "seconds": 0.0,
                "files": 2}

    monkeypatch.setattr(panels_bundle, "export", export)
    monkeypatch.setattr(panels_bundle, "verify", verify)


def test_the_web_app_is_built_once_per_run_and_selection(explorer, monkeypatch):
    built = []
    _fake_build(monkeypatch, built)
    explorer._webapp.clear()
    first = explorer.webapp(PROJECT, RUN, genes=["EGFR"], points=150)
    assert built == [(["EGFR"], 150)] and first["run"] == RUN and first["web"] == {"version": "test"}
    assert explorer.webapp(PROJECT, RUN, genes=["EGFR"], points=150) is first      # from memory
    explorer._webapp.clear()
    assert explorer.webapp(PROJECT, RUN, genes=["EGFR"], points=150)["id"] == first["id"]
    assert len(built) == 1                                 # from disk: verified, not built again
    other = explorer.webapp(PROJECT, RUN, genes=["MAPK1"], points=150)
    assert other["id"] != first["id"] and len(built) == 2  # another selection is another bundle


def test_a_web_app_file_never_leaves_its_folder(explorer, monkeypatch, tmp_path):
    built = []
    _fake_build(monkeypatch, built)
    explorer._webapp.clear()
    token = explorer.webapp(PROJECT, RUN, genes=["EGFR"], points=120)["id"]
    data, ctype = explorer.webapp_file(token, "index.html")
    assert data.startswith(b"<!DOCTYPE html>") and ctype == "text/html"

    from phoskintime.networkmodel.sim import panels_bundle

    root = explorer.session.workspace / ex.WEBAPP_DIR / token / panels_bundle.MODEL_ID
    secret = tmp_path / "secret.txt"
    secret.write_text("outside", encoding="utf-8")
    (root / "link.txt").symlink_to(secret)                 # a link out of the folder is refused like a path is
    for name in ("../../../../etc/passwd", "../" + token + "/index.html", str(secret), "link.txt", "missing.js"):
        with pytest.raises(FileNotFoundError):
            explorer.webapp_file(token, name)


def test_old_web_app_builds_are_pruned_but_never_the_one_in_use(tmp_path):
    # an Explorer of its own: the module's shared one holds the builds of the tests before, which are newer than
    # anything made here and would rightly be the ones kept
    explorer = ex.Explorer(Session(tmp_path / "ws", max_upload_bytes=1 << 20))
    root = explorer.session.workspace / ex.WEBAPP_DIR
    root.mkdir(parents=True, exist_ok=True)
    tokens = [f"{i:012x}" for i in range(explorer.WEBAPP_CACHE + 3)]
    for i, tk in enumerate(tokens):
        (root / tk).mkdir(exist_ok=True)
        stamp = time.time() - 1000 + i                     # the later in the list, the newer
        __import__("os").utime(root / tk, (stamp, stamp))
    (root / "not-a-token").mkdir(exist_ok=True)            # not a bundle directory: never touched
    oldest = tokens[0]
    gone = explorer._prune_webapps(keep=oldest)
    assert oldest not in gone and (root / oldest).is_dir()
    left = {d.name for d in root.iterdir() if d.is_dir()}
    assert "not-a-token" in left
    assert set(tokens[-explorer.WEBAPP_CACHE:]) <= left    # the newest are kept
    assert gone and all(t not in left for t in gone)
