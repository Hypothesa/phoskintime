"""The Explorer on a model with generated forms (phase 3b): the species ``F_<gene>_<code>`` are listed by their SBML
names, each site's occupancy is the sum of the forms that name it (as the fit's ``sum(forms_with_site)``), and an
experiment simulates and draws them. The presets' variables, labels and occupancies are unchanged
(tests/test_explorer_pipeline.py, tests/test_app.py)."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from phoskintime.networkmodel.app import explorer as ex
from phoskintime.networkmodel.app.backend import Session
from tests.test_bundle_1_4 import _unfitted

PROJECT, RUN = "gen", "fit1"
GRID = {"t_end": 60.0, "n": 60, "spacing": "log"}
TIMEOUT = 300.0


@pytest.fixture(scope="module")
def model_xml(tmp_path_factory):
    folder, model = _unfitted(tmp_path_factory.mktemp("genmodel"))
    return (folder / "model.xml").read_text(), model


def test_form_names_and_site_carriers(model_xml):
    xml, model = model_xml
    names = ex.form_names(xml)
    assert names["F_H3_0"] == "H3 unmodified" and names["F_H3_9"] == "H3 K_4:me1 K_9:me2"
    assert len([k for k in names if k.startswith("F_H3_")]) == 16
    carriers = ex.site_carriers(xml)
    table = model.sys.idx.table(model.sys.idx.p2i["H3"])
    # K_4's marginal: every form with K_4 in me1, me2 or me3 (the fit's sum(forms_with_site))
    assert carriers[("H3", "K_4")] == [f"F_H3_{int(table.codes[k])}" for k in table.with_site(0)]
    assert not ex.site_is_its_own_state(carriers)


def test_with_site_occupancy_adds_the_marginals_and_changes_nothing_simulated(model_xml):
    from phoskintime.networkmodel.sim.model import FittedModel

    xml, _ = model_xml
    model = FittedModel.from_sbml(xml, "model.xml")
    out = ex.with_site_occupancy(model)
    rules = out.rules()
    assert set(out.species) == set(model.species) and out.parameters == model.parameters
    assert {k: v for k, v in rules.items() if not k.startswith("Xsite_")} == model.rules()
    assert rules["Xsite_B_K_1"].replace(" ", "") == "F_B_1+F_B_2+F_B_3"
    variables = ex.variables_of(out)
    names = ex.form_names(xml)
    assert ex.var_label("F_H3_9", set(variables), names) == "H3 K_4:me1 K_9:me2"
    assert ex.var_label("F_H3_9", set(variables)) == "H3 form 9"  # without the names: the code
    assert ex.label("X_EGFR_T_693") == "EGFR pT693" and ex.var_label("P_A", set()) == "A protein (unmodified)"


@pytest.fixture(scope="module")
def explorer(tmp_path_factory, model_xml):
    xml, _ = model_xml
    session = Session(tmp_path_factory.mktemp("explorer") / "ws", max_upload_bytes=1 << 20)
    session.create_example(PROJECT)
    folder = session.project_dir(PROJECT) / "runs" / RUN
    (folder / "model").mkdir(parents=True)
    (folder / "model" / "model.xml").write_text(xml, encoding="utf-8")
    (folder / "scalar_objective.csv").write_text("objective\n1.0\n", encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps({"effective_settings": {"model": "methylation_chain"}}),
                                          encoding="utf-8")
    x = ex.Explorer(session)
    yield x
    if x._engine is not None:
        proc = x._engine[0]
        proc.terminate()
        proc.join(5)


def test_the_explorer_lists_the_generated_forms(explorer):
    info = explorer.model_info(PROJECT, RUN)
    by_id = {v["id"]: v for v in info["variables"]}
    assert by_id["F_H3_9"]["label"] == "H3 K_4:me1 K_9:me2" and by_id["F_H3_9"]["group"] == "state"
    assert by_id["F_H3_9"]["gene"] == "H3" and by_id["F_H3_0"]["label"] == "H3 unmodified"
    assert by_id["Xsite_H3_K_4"]["group"] == "site" and info["family"] == "methylation_chain"


def test_an_experiment_simulates_the_forms_and_their_sites(explorer):
    out = explorer.start({"project": PROJECT, "run": RUN, "grid": GRID, "preset": "timecourse"})
    deadline = time.monotonic() + TIMEOUT
    while explorer.status()["state"] == "running":
        assert time.monotonic() < deadline, explorer.status()
        time.sleep(0.05)
    assert explorer.status()["state"] == "finished", explorer.status()
    plots = {p["var"]: p for p in explorer.plot_data(out["key"], ["F_H3_9", "Xsite_H3_K_4", "Ptotal_H3"], "value",
                                                     [])}
    for v in ("F_H3_9", "Xsite_H3_K_4", "Ptotal_H3"):
        assert np.isfinite(np.asarray(plots[v]["series"]["baseline"], dtype=float)).all(), v
    fc = explorer.plot_data(out["key"], ["Xsite_H3_K_4"], "fold_change", [])[0]
    assert float(fc["series"]["baseline"][0]) == pytest.approx(1.0, abs=1e-6)
