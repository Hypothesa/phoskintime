"""phoskintime.networkmodel.exchange on the synthetic System of tests/test_export_petab: the checks of the COMBINE archive and of
the standards export fail when they should, and the tool citations."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.exchange import combine as cb
from phoskintime.networkmodel.exchange import credits as cr
from phoskintime.networkmodel.exchange import sbml_model as sm
from phoskintime.networkmodel.exchange import standards
from tests.test_export_petab import Sys

SBML_FORMAT = "http://identifiers.org/combine.specifications/sbml.level-3.version-2"
TIMES = [0.0, 5.0, 30.0]


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0)
    xml = tmp_path_factory.mktemp("sbml") / "m.xml"
    assert sm.write_sbml(plan, s, xml)["errors"] == 0
    return s, plan, xml


def _archive(path, content: list[tuple], files: dict, manifest=True):
    rows = "".join(f'<content location="{loc}" format="{fmt}" master="{str(master).lower()}"/>'
                   for loc, fmt, master in content)
    with zipfile.ZipFile(path, "w") as z:
        if manifest:
            z.writestr("manifest.xml", '<?xml version="1.0"?><omexManifest '
                       'xmlns="http://identifiers.org/combine.specifications/omex-manifest">'
                       '<content location="." format="http://identifiers.org/combine.specifications/omex"/>'
                       f"{rows}</omexManifest>")
        for name, text in files.items():
            z.writestr(name, text)
    return path


def test_an_archive_check_names_every_defect(tmp_path, written, capsys):
    _s, _plan, xml = written
    sbml = xml.read_text()
    (tmp_path / "x.omex").write_text("not a zip")
    assert "not a COMBINE archive" in cb.validate_omex(tmp_path / "x.omex")["errors"][0]
    bare = _archive(tmp_path / "bare.omex", [], {"model.xml": sbml}, manifest=False)
    assert cb.validate_omex(bare)["errors"]
    bad = _archive(tmp_path / "bad.omex",
                   [("./model.xml", SBML_FORMAT, True), ("./other.xml", SBML_FORMAT, True),
                    ("./gone.txt", "http://purl.org/NET/mediatypes/text/plain", False),
                    ("./odd.bin", "http://example.org/odd", False)],
                   {"model.xml": sbml, "other.xml": sbml.replace('level="3"', 'level="3" unknown="1"'),
                    "odd.bin": "x", "unlisted.txt": "x"})
    errors = "\n".join(cb.validate_omex(bad)["errors"])
    assert "file not in the manifest: unlisted.txt" in errors
    assert "manifest entry without a file: gone.txt" in errors
    assert "unknown format http://example.org/odd" in errors
    assert "the master entry must be one SBML file" in errors
    assert "./other.xml:" in errors and "SBML errors" in errors
    capsys.readouterr()
    assert cb.main([str(bad)]) == 1
    assert json.loads(capsys.readouterr().out)["errors"]
    good = cb.write_omex(tmp_path / "d" / "good.omex", [cb.Entry(xml, "./model.xml", master=True)])
    assert cb.main([str(good)]) == 0
    assert cb.write_omex(good, [cb.Entry(xml, "./model.xml", master=True)]) == good  # replaced


def test_formats_of_the_entries():
    assert cb.entry_format("a.sbgn") == cb.entry_format("x", "SBGN")
    assert cb.entry_format("x.bin", "https://example.org/f") == "https://example.org/f"
    with pytest.raises(ValueError, match="no COMBINE format"):
        cb.entry_format("a.bin")
    assert [cb._strip(s) for s in ("./a/b", ".", "./", "c")] == ["a/b", "", "", "c"]


def test_an_annotation_outside_its_collections_pattern_is_invalid(tmp_path, written):
    import libsbml

    _s, _plan, xml = written
    doc = libsbml.readSBMLFromFile(str(xml))
    model = doc.getModel()
    for element, qualifier in ((model, "model"), (model.getSpecies(0), "bio")):
        element.setMetaId(element.getMetaId() or f"meta_{qualifier}")
        cv = libsbml.CVTerm(libsbml.MODEL_QUALIFIER if qualifier == "model" else libsbml.BIOLOGICAL_QUALIFIER)
        if qualifier == "model":
            cv.setModelQualifierType(libsbml.BQM_IS_DERIVED_FROM)
        else:
            cv.setBiologicalQualifierType(libsbml.BQB_IS_VERSION_OF)
        cv.addResource("https://identifiers.org/uniprot/not-an-accession")
        assert element.addCVTerm(cv, True) == libsbml.LIBSBML_OPERATION_SUCCESS
    libsbml.writeSBMLToFile(doc, str(tmp_path / "a.xml"))
    report = cb.annotation_report(tmp_path / "a.xml")
    assert len(report["invalid"]) == 2 and report["valid"] == report["n"] - 2
    assert {r["qualifier"] for r in report["invalid"]} == {"isDerivedFrom", "isVersionOf"}


def test_citations_follow_the_installed_version(monkeypatch):
    pinned = cr.TOOLS["sbmlutils"]
    monkeypatch.setattr(cr, "installed", lambda dist: cr.TOOLS[dist]["version"])
    text = cr.cite("sbmlutils")
    assert pinned["doi"] in text and pinned["concept"] in text
    assert "no DOI published" in cr.cite("sbmlsim-core")
    monkeypatch.setattr(cr, "installed", lambda dist: "99.0")
    text = cr.cite("sbmlutils")
    assert pinned["doi"] not in text and pinned["concept"] in text and "version 99.0" in text
    assert cr.TOOLS["libroadrunner"]["doi"] in cr.cite("libroadrunner")  # no concept DOI: the publication
    table = cr.markdown_table()
    assert len(table.splitlines()) == 2 + len(cr.TOOLS)
    monkeypatch.undo()
    assert cr.installed("no-such-distribution-cov") == "not installed"


def test_missing_tools_are_reported_not_raised(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    def _version(name):
        if name == "petab":
            raise PackageNotFoundError(name)
        return "1"

    monkeypatch.setattr(standards, "version", _version)
    versions = standards.tool_versions()
    assert versions["petab"] == "not installed" and versions["sbmlutils"] == "1"


def test_the_standards_report_fails_when_the_petab_problem_cannot_be_read(tmp_path, written):
    s, plan, _xml = written
    broken = tmp_path / "petab"
    broken.mkdir()
    (broken / "problem.yaml").write_text("format_version: 2\nproblems: nonsense\n")
    out = tmp_path / "out"
    report = standards.write_bundle(plan, s, out, times=TIMES, sensitivity="sobol", sensitivity_n=2, seed=1,
                                    petab_dir=broken, dense=5)
    check = report["checks"]["petab_from_archive"]
    assert not check["ok"] and check["error"] and not report["ok"]
    assert report["sensitivity"]["method"] == "sobol"
    assert report["sensitivity"]["parameters"] == len(standards.kinetic_parameters(out / "model" / "model.xml"))
    with zipfile.ZipFile(report["archive"]) as z:
        names = z.namelist()
    assert "sensitivity/global_sobol.nc" in names and "petab/problem.yaml" in names
    assert report["sensitivity"]["indices"] == ["S1", "S1_conf", "ST", "ST_conf"]
    again = standards.write_bundle(plan, s, out, times=TIMES, sensitivity="none", dense=5)  # the folder is replaced
    assert again["ok"] and not (out / "model" / "sensitivity").exists()


def test_the_standards_command_exits_1_when_a_check_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(standards, "export", lambda run, out, **kw: {"archive": "a", "ok": False,
                                                                    "checks": {"sbml": {"ok": False}}, "kw": kw})
    assert standards.main(["--run", str(tmp_path), "--out", str(tmp_path), "--no-petab", "--sensitivity-n", "4"]) == 1
    assert json.loads(capsys.readouterr().out)["checks"] == {"sbml": False}


# ------------------------------------------------------------------------------------------------- the reaction plan
@pytest.mark.parametrize("break_system, message", [
    (lambda s: setattr(s.kin, "Kmat", s.kin.Kmat[:, :2]), "time grid does not match"),
    (lambda s: s.p.__setitem__("c_k", np.array([np.nan, 1.0])), "Nonfinite fitted site"),
    (lambda s: setattr(s, "_y0", s.y0()[:-1]), "state vector invalid"),
    (lambda s: setattr(s, "_y0", -s.y0()), "Negative initial state"),
])
def test_a_system_that_cannot_be_written_as_reactions_is_refused(break_system, message):
    s = Sys(0)
    s.kin = type(s.kin)()
    break_system(s)
    with pytest.raises(ValueError, match=message):
        ex.make_plan(s, s.p, model_code=0)


def test_negative_drives_are_noted():
    s = Sys(0)
    plain = ex.make_plan(s, s.p, model_code=0)
    s.W_global = -s.W_global
    plan = ex.make_plan(s, s.p, model_code=0)
    assert any("negative" in n for n in plan.notes) and not any("negative" in n for n in plain.notes)


def test_the_saved_kinase_input_is_checked_and_is_the_fits_drive():
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    grid, matrix = [0.0, 1.0, 5.0], [[1.0, 2.0, 1.5], [1.0, 0.5, 0.7]]
    kin = ex.SavedKinaseInput(grid, matrix)
    assert np.allclose(kin.eval(2.5), KinaseDrive(np.array(grid), np.array(matrix)).evaluate(2.5))
    for bad_grid, bad_matrix, message in (([], matrix, "time grid"), ([0.0, np.nan, 1.0], matrix, "time grid"),
                                          ([0.0, 0.0, 1.0], matrix, "strictly increasing"),
                                          (grid, [[1.0, 2.0]], "input matrix"),
                                          (grid, [[1.0, np.inf, 1.0]], "input matrix")):
        with pytest.raises(ValueError, match=message):
            ex.SavedKinaseInput(bad_grid, bad_matrix)


def test_a_plan_without_a_recorded_state_map_uses_the_distributive_layout(written):
    s, plan, _xml = written
    y = s.y0() + 0.1
    expected = ex.evaluate_reaction_plan_rhs(plan, s, 1.0, y)
    states, plan.state_map = plan.state_map, None
    try:
        assert np.allclose(ex.evaluate_reaction_plan_rhs(plan, s, 1.0, y), expected)
    finally:
        plan.state_map = states


@pytest.mark.parametrize("which", [("lambda_kin",), ("lambda_tf",), ("lambda_kin", "lambda_tf")])
def test_fitted_smoothing_weights_enter_the_rules_linearly(which):
    """weight_smoothing_estimate: with W = W0 + lambda (W1 - W0) the plan's right-hand side at lambda equals that of
    a system whose matrix is the blend itself."""
    from scipy.sparse import csr_matrix

    def blend(a, b, lam):
        return csr_matrix(a.toarray() + lam * (b.toarray() - a.toarray()))

    lam = 0.35
    s = Sys(0)
    W0, TF0 = s.W_global.copy(), s.tf_mat.copy()
    W1, TF1 = csr_matrix(W0.toarray() * [[2.0, 0.5]]), csr_matrix(TF0.toarray() * 3.0)
    s.smoothing_targets = {"W0": W0, "W1": W1, "TF0": TF0, "TF1": TF1}
    target = Sys(0)
    if "lambda_kin" in which:
        s.W_global = target.W_global = blend(W0, W1, lam)
    if "lambda_tf" in which:
        s.tf_mat = target.tf_mat = blend(TF0, TF1, lam)
        s.tf_deg = target.tf_deg = np.maximum(np.abs(s.tf_mat.toarray()).sum(axis=1), 1e-12)
    plan = ex.make_plan(s, {**s.p, **{k: lam for k in which}}, model_code=0)
    reference = ex.make_plan(target, target.p, model_code=0)
    assert all(plan.parameters[k] == lam for k in which)
    y = s.y0() + 0.2
    assert np.allclose(ex.evaluate_reaction_plan_rhs(plan, s, 2.0, y),
                       ex.evaluate_reaction_plan_rhs(reference, target, 2.0, y), rtol=1e-10)
