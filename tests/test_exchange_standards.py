"""R2/R6 (PHASE_FINAL_ADD4): the COMBINE archive (pymetadata), the sbmlsim experiments and global sensitivity, and the
``export standards`` command, on the synthetic networks of every model family; the command on a finished run end to
end (gated by PHOSKINTIME_E2E=1)."""
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.exchange import combine as cb
from phoskintime.networkmodel.exchange import experiments as E
from phoskintime.networkmodel.exchange import sbml_model as sm
from phoskintime.networkmodel.exchange import sedml as S
from phoskintime.networkmodel.exchange.standards import kinetic_parameters, write_bundle
from tests.test_export_petab import Sys

TIMES = [0.0, 5.0, 15.0, 30.0, 60.0, 120.0]


def _sbml(tmp_path, model=0):
    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    xml = tmp_path / f"m{model}.xml"
    assert sm.write_sbml(plan, s, xml)["errors"] == 0
    return s, plan, xml


def test_every_annotation_is_valid_in_the_identifiers_registry(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    rep = cb.annotation_report(xml)
    assert rep["n"] > 0 and rep["valid"] == rep["n"] and not rep["invalid"]
    assert {"go", "taxonomy"} <= set(rep["collections"])


def test_an_archive_is_written_and_read_back(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    (tmp_path / "README.md").write_text("# x\n")
    omex = cb.write_omex(tmp_path / "a.omex", [cb.Entry(xml, "./model.xml", master=True),
                                               cb.Entry(tmp_path / "README.md", "./README.md")])
    res = cb.validate_omex(omex)
    assert not res["errors"] and res["sbml"]["./model.xml"]["errors"] == 0
    with zipfile.ZipFile(omex) as zf:
        assert "manifest.xml" in zf.namelist()
    with pytest.raises(ValueError):
        cb.write_omex(tmp_path / "b.omex", [cb.Entry(tmp_path / "README.md", "./README.md", master=True)])


def test_a_file_outside_the_manifest_is_an_error(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    omex = cb.write_omex(tmp_path / "a.omex", [cb.Entry(xml, "./model.xml", master=True)])
    with zipfile.ZipFile(omex, "a") as zf:
        zf.writestr("extra.txt", "not listed")
    assert any("not in the manifest" in e for e in cb.validate_omex(omex)["errors"])


def test_experiments_round_trip_through_json_and_match_roadrunner(tmp_path):
    import roadrunner

    _s, _plan, xml = _sbml(tmp_path)
    path = E.write_simulation(E.timecourse(TIMES), tmp_path / "tc.json")
    cols, values = E.run_experiment(xml, path)
    rr = roadrunner.RoadRunner(str(xml))
    rr.integrator.relative_tolerance, rr.integrator.absolute_tolerance = 1e-10, 1e-12
    species = E.species_ids(xml)
    ref = np.asarray(rr.simulate(times=TIMES, selections=["time"] + species))
    got = values[:, [cols.index(c) for c in ["time"] + species]]
    assert np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-12)) < 1e-7


def test_design_d5_halves_one_parameter_per_simulation(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    sims = E.d5_simulations(xml, TIMES)
    vals = E.parameter_values(xml)
    expected = {f"d5_{p}" for p in vals if p.startswith(("ck_", "A_"))}
    assert set(sims) == expected
    for key, sim in sims.items():
        (target, value), = dict(sim.preinit_changes).items()
        assert key == f"d5_{target}" and float(getattr(value, "magnitude", value)) == pytest.approx(0.5 * vals[target])
    _c0, base = E.run_experiment(xml, E.write_simulation(E.timecourse(TIMES), tmp_path / "tc.json"))
    _c1, pert = E.run_experiment(xml, E.write_simulation(sims[sorted(sims)[0]], tmp_path / "d5.json"))
    assert not np.allclose(base, pert)


@pytest.mark.parametrize("method,n", [("morris", 4), ("sobol", 8)])
def test_global_sensitivity_gives_indices_per_species_parameter_and_time(tmp_path, method, n):
    _s, _plan, xml = _sbml(tmp_path)
    params = kinetic_parameters(xml)[:4]
    species = E.species_ids(xml)
    si, design = E.global_sensitivity(xml, params, TIMES, method=method, n=n)
    assert si.parameters == params and set(si.observables) == {f"y_{s}" for s in species}
    assert dict(si.ds.sizes) == {"parameter": len(params), "time": len(TIMES)}
    assert design["method"] == method
    df = E.sensitivity_frame(si)
    assert set(df["parameter"]) == set(params) and set(df["observable"]) == set(species)
    assert len(df) == sum(v.size for v in si.ds.data_vars.values())
    main = df[df["index"] == ("mu_star" if method == "morris" else "ST")]
    assert np.isfinite(main[main["time"] > 0]["value"]).any()
    # the table is the dataset's values, not a recomputation
    one = f"y_{species[0]}.{'mu_star' if method == 'morris' else 'ST'}"
    row = df[(df["observable"] == species[0]) & (df["index"] == one.rsplit(".", 1)[-1])
             & (df["parameter"] == params[0])].sort_values("time")["value"].to_numpy()
    assert np.allclose(row, si.ds[one].sel(parameter=params[0]).values, equal_nan=True)


def test_the_sensitivity_netcdf_round_trips_and_opens_without_sbmlsim(tmp_path):
    """The archive's sensitivity payload: the dense tensor as netCDF4 with its coordinate labels. It must come back
    value for value through sbmlsim (``SensitivityResult.from_netcdf``) and open in a process that has neither
    sbmlsim nor hdf5plugin - the whole point of netCDF over a bare array dump."""
    import subprocess
    import sys as _sys

    import xarray as xr
    from sbmlsim.sensitivity import SensitivityResult

    _s, _plan, xml = _sbml(tmp_path)
    params = kinetic_parameters(xml)[:4]
    si, _design = E.global_sensitivity(xml, params, TIMES, method="morris", n=4)
    path = E.write_sensitivity(si, tmp_path / "sensitivity" / "global_morris.nc")
    assert path.is_file() and path.stat().st_size > 0

    back = SensitivityResult.from_netcdf(path)
    assert back.method == "morris" and back.parameters == params
    # the provenance is there, minus the sampled points, which the design record reproduces (write_sensitivity)
    dim = back.ds.attrs["scan"]["dimensions"][0]
    assert dim["values"] == E.SAMPLED_POINTS_NOTE and dim["design"]["method"] == "morris"
    assert si.ds.attrs["scan"]["dimensions"][0]["values"] != E.SAMPLED_POINTS_NOTE  # the result itself is untouched
    assert back.units == si.units and back.ds.attrs["options"] == si.ds.attrs["options"]
    assert dict(back.ds.sizes) == dict(si.ds.sizes) == {"parameter": len(params), "time": len(TIMES)}
    assert list(back.ds.data_vars) == list(si.ds.data_vars)
    for name in si.ds.data_vars:
        assert np.array_equal(back.ds[name].values, si.ds[name].values, equal_nan=True), name

    # without sbmlsim: plain xarray, the variables gathered into one labelled array (sbmlsim.result.netcdf)
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        stack = ds["_sbmlsim_stack0"]
        assert stack.sizes == {"_sbmlsim_variable0": len(si.ds.data_vars), "parameter": len(params),
                               "time": len(TIMES)}
        labels = [str(v) for v in ds["_sbmlsim_variable0"].values]
        assert labels == list(si.ds.data_vars)
        for name in labels[:4]:
            assert np.array_equal(stack.sel(_sbmlsim_variable0=name).values, si.ds[name].values, equal_nan=True)

    # ... and in a process that never imports hdf5plugin: gzip is a filter of HDF5 itself, no plugin needed
    probe = ("import sys, xarray as xr, numpy as np\n"
             "ds = xr.open_dataset(sys.argv[1], engine='h5netcdf')\n"
             "assert 'hdf5plugin' not in sys.modules, 'the probe imported hdf5plugin after all'\n"
             "a = ds['_sbmlsim_stack0'].values\n"
             "print(a.shape, float(np.nansum(np.abs(a))))\n")
    out = subprocess.run([_sys.executable, "-c", probe, str(path)], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    total = sum(float(np.nansum(np.abs(v.values))) for v in si.ds.data_vars.values())
    shape, read = out.stdout.split(") ")
    assert shape == f"({len(si.ds.data_vars)}, {len(params)}, {len(TIMES)}"
    assert float(read) == pytest.approx(total, rel=1e-12)


SEDML_NS = {"sed": "http://sed-ml.org/sed-ml/level1/version4"}


def _sedml_tree(path):
    """The written SED-ML as an ElementTree.

    The tests never import libsedml: its extension module carries its own libSBML, which would take over libsbml's
    SWIG type table in this process and break sbmlode for every test after it (see the module docstring of
    ``phoskintime.networkmodel.exchange.sedml``). Validation runs in that module's child process instead.
    """
    import xml.etree.ElementTree as ET

    return ET.parse(path).getroot()


def test_the_sedml_of_the_experiments_validates_and_encodes_each_perturbation(tmp_path):
    """V37: the archive's experiments as SED-ML L1V4 - one model, one uniformTimeCourse, one task and one report per
    experiment; a D5 perturbation as the changeAttribute of the parameter it changes; libsedml reports no error and
    every reference resolves."""
    _s, _plan, xml = _sbml(tmp_path)
    (tmp_path / "model.xml").write_bytes(xml.read_bytes())
    sims = {"timecourse": E.timecourse(TIMES, dense=20), **E.d5_simulations(xml, TIMES)}
    species = E.species_ids(xml)
    res = S.write_sedml(sims, species, tmp_path / "experiments.sedml", tolerances=E.TOLERANCES)
    assert res["ok"], res["messages"]
    assert res["errors"] == 0 and not res["uncovered"]

    root = _sedml_tree(tmp_path / "experiments.sedml")
    assert root.tag == "{%s}sedML" % SEDML_NS["sed"]
    assert (root.get("level"), root.get("version")) == (str(S.LEVEL), str(S.VERSION))
    for tag, n in (("model", len(sims)), ("uniformTimeCourse", len(sims)), ("task", len(sims)),
                   ("report", len(sims))):
        assert len(root.findall(f".//sed:{tag}", SEDML_NS)) == n, tag
    assert {m.get("source") for m in root.findall(".//sed:model", SEDML_NS)} == {"./model.xml"}
    assert {m.get("language") for m in root.findall(".//sed:model", SEDML_NS)} == {S.LANGUAGE}

    vals = E.parameter_values(xml)
    models = {m.get("id"): m for m in root.findall(".//sed:model", SEDML_NS)}
    sedsims = {s.get("id"): s for s in root.findall(".//sed:uniformTimeCourse", SEDML_NS)}
    reports = {r.get("id"): r for r in root.findall(".//sed:report", SEDML_NS)}
    tasks = {t.get("id"): t for t in root.findall(".//sed:task", SEDML_NS)}
    for key, sim in sims.items():
        changes = {c.get("target"): float(c.get("newValue"))
                   for c in models[f"model_{key}"].findall(".//sed:changeAttribute", SEDML_NS)}
        assert changes == {S.parameter_target(p): pytest.approx(0.5 * vals[p])
                           for p in dict(sim.preinit_changes or {})}
        tc = sedsims[f"sim_{key}"]
        assert float(tc.get("outputEndTime")) == pytest.approx(max(sim.times))
        assert tc.find("sed:algorithm", SEDML_NS).get("kisaoID") == S.KISAO_CVODE
        # the uniform grid contains every output time of the experiment (SED-ML L1V4 has no irregular grid)
        step = float(tc.get("outputEndTime")) / int(tc.get("numberOfSteps"))
        assert all(abs(round(t / step) * step - t) < 1e-9 for t in sim.times)
        assert tasks[f"task_{key}"].get("modelReference") == f"model_{key}"
        assert tasks[f"task_{key}"].get("simulationReference") == f"sim_{key}"
        labels = [d.get("label") for d in reports[f"report_{key}"].findall(".//sed:dataSet", SEDML_NS)]
        assert labels == ["time"] + species


def test_an_irregular_grid_beyond_the_step_cap_names_the_times_it_omits():
    """V37, honestly: when no uniform grid within the cap holds every output time, ``uniform_grid`` says so and names
    the times the SED-ML grid leaves out rather than pretending to encode them."""
    covered = S.uniform_grid([0.0, 0.5, 0.75, 1.0, 2.0])
    assert covered["covers"] and covered["steps"] == 8 and not covered["missing"]
    coarse = S.uniform_grid([0.0, 1 / 3, 1.0], max_steps=2)
    assert not coarse["covers"] and coarse["missing"] == [pytest.approx(1 / 3, rel=1e-6)]


def test_a_sedml_file_whose_references_do_not_resolve_fails_validation(tmp_path):
    _s, _plan, xml = _sbml(tmp_path)
    (tmp_path / "model.xml").write_bytes(xml.read_bytes())
    path = tmp_path / "experiments.sedml"
    assert S.write_sedml({"timecourse": E.timecourse(TIMES)}, E.species_ids(xml), path,
                         tolerances=E.TOLERANCES)["ok"]
    path.write_text(path.read_text(encoding="utf-8").replace('modelReference="model_timecourse"',
                                                             'modelReference="gone"'), encoding="utf-8")
    res = S.validate_sedml(path)
    assert not res["ok"] and any("names no model" in m for m in res["messages"])


def test_libsedml_is_never_imported_in_the_caller_process(tmp_path):
    """V37: python-libsedml's extension module brings its own libSBML and takes over libsbml's SWIG type table, so
    the writer runs it in a child process; importing it here would break sbmlode for the rest of the session."""
    _s, _plan, xml = _sbml(tmp_path)
    (tmp_path / "model.xml").write_bytes(xml.read_bytes())
    S.write_sedml({"timecourse": E.timecourse(TIMES)}, E.species_ids(xml), tmp_path / "experiments.sedml")
    assert "libsedml" not in sys.modules


def _assert_sensitivity_netcdf(root, rep):
    """The archive's sensitivity payload is the netCDF of the indices, in the manifest with the netCDF media type,
    and it opens: the dimensions are the ones the report records and the values are the ones the file carries."""
    import xarray as xr
    from sbmlsim.sensitivity import SensitivityResult

    fmt = {e["location"]: e["format"] for e in rep["checks"]["omex"]["entries"]}["./sensitivity/global_morris.nc"]
    assert fmt == "https://purl.org/NET/mediatypes/application/x-netcdf"
    sens = rep["sensitivity"]
    assert sens["compression"] == E.SENSITIVITY_COMPRESSION and sens["file"] == "./sensitivity/global_morris.nc"
    assert sens["indices"] == ["mu", "mu_star", "mu_star_conf", "sigma"]

    path = Path(root) / "sensitivity" / "global_morris.nc"
    assert path.stat().st_size == sens["bytes"]
    si = SensitivityResult.from_netcdf(path)
    assert dict(si.ds.sizes) == sens["dimensions"]
    assert si.ds.sizes["parameter"] == sens["parameters"] and si.ds.sizes["time"] == len(TIMES)
    assert len(si.observables) == sens["observables"]
    assert sum(v.size for v in si.ds.data_vars.values()) == sens["values"]
    assert si.method == "morris" and np.isfinite(si.ds[f"{si.observables[0]}.mu_star"].values).any()
    # the file in the archive is the file on disk, byte for byte, and plain xarray opens it
    with zipfile.ZipFile(Path(rep["archive"])) as zf:
        assert zf.read("sensitivity/global_morris.nc") == path.read_bytes()
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        labels = [str(v) for v in ds["_sbmlsim_variable0"].values]
        assert labels == list(si.ds.data_vars)
        assert np.array_equal(ds["_sbmlsim_stack0"].sel(_sbmlsim_variable0=labels[0]).values,
                              si.ds[labels[0]].values, equal_nan=True)


@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_the_standards_archive_passes_every_check(tmp_path, model):
    s = Sys(model)
    plan = ex.make_plan(s, s.p, model_code=model)
    # uniprot/gene_ontology off: the suite must not query UniProt or download the Gene Ontology. The online
    # paths have their own tests (tests/test_uniprot_annotations.py, tests/test_gene_ontology.py).
    rep = write_bundle(plan, s, tmp_path, times=TIMES, name=f"m{model}", sensitivity="morris",
                       sensitivity_n=4, uniprot=False, gene_ontology=False)
    assert rep["ok"], json.dumps(rep["checks"], indent=1, default=str)[:3000]
    assert rep["checks"]["experiments_from_archive"]["max_rel_diff"] <= 1e-12
    locations = {e["location"] for e in rep["checks"]["omex"]["entries"]}
    for loc in ("./model.xml", "./equations.md", "./diagrams/model_pd.sbgn", "./diagrams/model_af.sbgn",
                "./cellml/model.cellml", "./experiments/timecourse.json", "./experiments.sedml",
                "./sensitivity/global_morris.nc", "./sensitivity/global_morris_design.json", "./README.md"):
        assert loc in locations, loc
    assert "./sensitivity/global_morris.csv" not in locations
    assert (tmp_path / f"m{model}_standards_report.json").is_file()
    _assert_sensitivity_netcdf(tmp_path / f"m{model}", rep)
    # V37: the SED-ML is in the manifest with the SED-ML L1V4 format URI, and libsedml found nothing wrong with it
    fmt = {e["location"]: e["format"] for e in rep["checks"]["omex"]["entries"]}["./experiments.sedml"]
    assert fmt == "http://identifiers.org/combine.specifications/sed-ml.level-1.version-4"
    assert rep["checks"]["sedml"]["errors"] == 0 and not rep["checks"]["sedml"]["uncovered_times"]
    assert rep["checks"]["sedml_from_archive"]["ok"], rep["checks"]["sedml_from_archive"]["messages"]
    # The archive's claim is that *every* experiment it carries is described in a standard format, so the SED-ML
    # and the JSON must name the same set, with nothing described that is not carried and nothing carried that is
    # not described. They are built from one dict, so this pins that they stay built from one dict.
    carried = {loc.rsplit("/", 1)[-1].removesuffix(".json")
               for loc in locations if loc.startswith("./experiments/") and loc.endswith(".json")}
    root = _sedml_tree(tmp_path / f"m{model}" / "experiments.sedml")
    described = {t.get("id").removeprefix("task_") for t in root.findall(".//sed:task", SEDML_NS)}
    assert carried and described == carried, (sorted(described - carried), sorted(carried - described))
    for tag in ("model", "simulation", "report"):
        found = root.findall(f".//sed:{tag}", SEDML_NS) or root.findall(".//sed:uniformTimeCourse", SEDML_NS)
        assert len(found) == len(carried), (tag, len(found), len(carried))


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_export_standards_end_to_end(tmp_path):
    """A finished synthetic run exports as one archive whose checks all pass, including its PEtab v2 problem read
    and simulated by sbmlsim from the extracted archive."""
    from phoskintime.networkmodel.exchange.standards import export
    from tests.synthetic_network import run_networkmodel

    out, _conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    rep = export(out, tmp_path / "std", sensitivity="morris", sensitivity_n=4)
    assert rep["ok"], json.dumps(rep["checks"], indent=1, default=str)[:3000]
    assert rep["checks"]["petab_from_archive"]["experiments"] >= 1


def test_the_model_carries_the_run_inputs_and_their_hashes(tmp_path):
    """R2: the archive's model says which files the run was fitted to, so the hashes travel with the model instead
    of only with the run folder (``metadata.json`` -> the model's provenance notes)."""
    from phoskintime.networkmodel.exchange.sbml_model import _provenance_notes
    from phoskintime.networkmodel.exchange.standards import _provenance

    run = tmp_path / "run"
    run.mkdir()
    (run / "metadata.json").write_text(json.dumps({"inputs": [
        {"path": "/d/input1.csv", "sha256": "a" * 64, "size_bytes": 1},
        {"path": "/d/input2.csv", "sha256": "b" * 64},
        {"path": "/d/gone.csv", "missing": True},  # never read: no hash to record
    ]}), encoding="utf-8")

    got = _provenance(run)
    assert got == {"run": str(run),
                   **{f"input input{i}.csv (sha256)": c * 64 for i, c in ((1, "a"), (2, "b"))}}

    # the hashes reach the notes libSBML writes into the model
    lines = _provenance_notes("CC-BY-4.0", got)
    assert f"input input1.csv (sha256): {'a' * 64}" in lines


def test_missing_or_unreadable_run_metadata_does_not_stop_the_export(tmp_path):
    """Provenance is reported, never fatal: a run without a readable ``metadata.json`` still exports."""
    from phoskintime.networkmodel.exchange.standards import _provenance

    assert _provenance(tmp_path) == {"run": str(tmp_path)}  # no metadata.json at all
    (tmp_path / "metadata.json").write_text("{ not json", encoding="utf-8")
    assert _provenance(tmp_path) == {"run": str(tmp_path)}
    (tmp_path / "metadata.json").write_text(json.dumps({"inputs": []}), encoding="utf-8")
    assert _provenance(tmp_path) == {"run": str(tmp_path)}
