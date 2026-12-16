"""The sbmlsim-web declaration of a run (networkmodel.app.panels) and its enriched SBML copy."""
import hashlib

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
    knobs = P.experiment_knobs(["EGFR", "MAPK1"], ["EGFR"])
    by_id = {k.id: k for k in knobs}
    assert set(by_id) == {"inhibit_target", "inhibit_fraction", "knockdown_target", "knockdown_fraction"}
    assert by_id["inhibit_fraction"].min == 0.0 and by_id["inhibit_fraction"].max == 1.0
    # a choice knob carries a number: the index of the target, which the SBML copy switches on
    assert [(c.label, c.value) for c in by_id["inhibit_target"].choices] == [("EGFR", 0), ("MAPK1", 1)]
    assert by_id["inhibit_target"].default == 0
    assert all(k.target for k in knobs)
