"""S7 (GitHub issue #79): the one loader ``load_dataset``, the dataset manifest and the validation report.

The golden equality of the wrapper (``phoskintime.networkmodel.data.io.load_data``) with today's tables is tested in
tests/test_networkmodel_io.py (the snapshot in tests/fixtures/dataset_golden). Here: the spec and the Dataset, the
manifest and its hash, the per-run records, the strictness modes, and one fixture per rule of DATA_SCHEMA.md.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PT = [0.0, 2.5, 7.5]
RT = [4.0, 8.0]


@pytest.fixture(autouse=True)
def _quiet_logger(monkeypatch):
    import phoskintime.networkmodel.data.io as io_mod

    monkeypatch.setattr(io_mod, "logger", logging.getLogger("test_networkmodel_dataset"))


# --------------------------------------------------------------------------------------------------------------------
# a clean input set (no rule fires), and one fixture per rule: the same set with one file changed
# --------------------------------------------------------------------------------------------------------------------
def _base() -> dict:
    """The tables of a clean input set: three kinase edges with covered α summing to 1 per site, two TF edges, the
    protein/phospho/mRNA data of every entity the networks name, and no entity with data and no role."""
    return {
        "kin": {"GeneID": ["A", "A", "B"], "Psite": ["S_1", "S_2", "Y_4"],
                "Kinase": ["{K1}", "{K1, K2}", "{K1, K2}"]},
        "tf": {"Source": ["T1", "T1"], "Target": ["A", "B"]},
        "ms": {"GeneID": ["A", "B", "K1", "K2", "A", "A", "B"], "Psite": ["", "", "", "", "S_1", "S_2", "Y_4"],
               "x1": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], "x2": [3.0, 2.5, 2.2, 2.4, 3.0, 2.8, 2.6],
               "x3": [4.0, 3.0, 2.4, 2.8, 4.0, 3.6, 3.2]},
        "rna": {"GeneID": ["A", "B"], "x1": [3.0, 3.0], "x2": [4.0, 3.5]},
        "kinopt_alpha": {"Gene": ["A", "A", "A", "B", "B"], "Psite": ["S_1", "S_2", "S_2", "Y_4", "Y_4"],
                         "Kinase": ["K1", "K1", "K2", "K1", "K2"], "Alpha": [1.0, 0.6, 0.4, 0.5, 0.5]},
        "kinopt_beta": {"Kinase": ["K1", "K2"], "Psite": [None, None], "Beta": [0.7, 0.3]},
        "tfopt_alpha": {"mRNA": ["A", "B"], "TF": ["T1", "T1"], "Value": [1.0, 1.0]},
        "tfopt_beta": {"TF": ["T1"], "PSite": [None], "Value": [1.0]},
        # issue #82: no conditions file and no Condition column -- one implicit condition, as every input set was
        "conditions": None,
    }


def _named(table: dict, grid) -> dict:
    """``table`` with its columns x1, x2, ... named by their time on ``grid`` (N37: the tables above are written
    by position for brevity; the files name each column by its time)."""
    from phoskintime.networkmodel.data.time_columns import format_time

    return {(format_time(grid[int(k[1:]) - 1]) if k[:1] == "x" and k[1:].isdigit() else k): v
            for k, v in table.items()}


def _write(folder: Path, tables: dict) -> dict:
    """Write an input set (four CSVs and the two workbooks) and return the paths."""
    folder.mkdir(parents=True, exist_ok=True)
    tables = {**tables, "ms": _named(tables["ms"], PT), "rna": _named(tables["rna"], RT)}
    paths = {"kinase_net": folder / "kin.csv", "tf_net": folder / "tf.csv", "ms": folder / "ms.csv",
             "rna": folder / "rna.csv", "kinopt": folder / "kinopt.xlsx", "tfopt": folder / "tfopt.xlsx"}
    for key, name in (("kinase_net", "kin"), ("tf_net", "tf"), ("ms", "ms"), ("rna", "rna")):
        pd.DataFrame(tables[name]).to_csv(paths[key], index=False)
    for key, sheets in (("kinopt", {"Alpha Values": "kinopt_alpha", "Beta Values": "kinopt_beta"}),
                        ("tfopt", {"Alpha Values": "tfopt_alpha", "Beta Values": "tfopt_beta"})):
        with pd.ExcelWriter(paths[key]) as w:
            for sheet, name in sheets.items():
                pd.DataFrame(tables[name]).to_excel(w, sheet_name=sheet, index=False)
    if tables.get("conditions") is not None:  # issue #82
        paths["conditions"] = folder / "conditions.csv"
        pd.DataFrame(tables["conditions"]).to_csv(paths["conditions"], index=False)
    return {k: str(v) for k, v in paths.items()}


def _with_condition(tables: dict, *rows) -> None:
    """Give the observation files a ``Condition`` column (issue #82): ``rows`` is the condition of each MS row (one
    value repeats for every row); the mRNA rows take the first."""
    ms, rna = tables["ms"], tables["rna"]
    values = list(rows) if len(rows) > 1 else [rows[0]] * len(ms["GeneID"])
    ms["Condition"] = values
    rna["Condition"] = [values[0]] * len(rna["GeneID"])


def _append(table: dict, **row) -> dict:
    """``table`` with one row appended (missing columns get an empty value)."""
    out = {k: list(v) for k, v in table.items()}
    for col in out:
        out[col].append(row.get(col, "" if col in ("Psite", "PSite") else np.nan))
    return out


#: rule id -> what to change in the clean set so that exactly this rule fires.
FIXTURES = {
    "required_column_missing": lambda t: t.update(kin={k: v for k, v in t["kin"].items() if k != "Kinase"}),
    "time_columns_exceed_grid": lambda t: t["ms"].update({"99": [1.0] * 7}),
    "time_unit_assumed": lambda t: None,  # the tables are clean; the spec sets no time_unit (UNIT_RULES)  # t = 99 is not on the grid
    "time_columns_below_grid": lambda t: t["ms"].pop("x3"),
    "empty_identifier_cell": lambda t: t.update(kin=_append(t["kin"], GeneID=None, Psite="S_9", Kinase="{K1}")),
    "duplicate_observation_key": lambda t: t.update(
        ms=_append(t["ms"], GeneID="A", Psite="", x1=2.0, x2=3.0, x3=4.0)),
    "site_format": lambda t: t.update(ms=_append(t["ms"], GeneID="A", Psite="SER620", x1=2.0, x2=3.0, x3=4.0)),
    "site_case_collision": lambda t: t.update(ms=_append(t["ms"], GeneID="A", Psite="s_1", x1=2.0, x2=3.0, x3=4.0)),
    "nonpositive_value": lambda t: t["ms"].update(x2=[-3.0, 2.5, 2.2, 2.4, 3.0, 2.8, 2.6]),
    "alpha_out_of_range": lambda t: t["kinopt_alpha"].update(Alpha=[1.5, 0.6, 0.4, 0.5, 0.5]),
    "alpha_row_sum": lambda t: t["kinopt_alpha"].update(Alpha=[1.0, 0.6, 0.1, 0.5, 0.5]),
    "edge_without_alpha": lambda t: t.update(
        kinopt_alpha={k: v[1:] for k, v in t["kinopt_alpha"].items()}),  # edge A S_1 <- K1 loses its α
    "weights_without_edge": lambda t: t.update(
        kinopt_alpha=_append(t["kinopt_alpha"], Gene="Z", Psite="S_9", Kinase="K1", Alpha=1.0)),
    "network_entity_without_data": lambda t: t.update(
        ms={k: [v[i] for i in range(len(v)) if i != 3] for k, v in t["ms"].items()}),  # K2 has no protein data
    "kinase_value_missing": lambda t: t["ms"].update(x2=[3.0, 2.5, np.nan, 2.4, 3.0, 2.8, 2.6]),  # K1 at t2
    # T1 (an orphan TF) gets mRNA, so the drive reads it, and a protein row, which nothing then uses
    "driven_tf_data_unused": lambda t: t.update(
        rna=_append(t["rna"], GeneID="T1", x1=3.0, x2=3.2),
        ms=_append(t["ms"], GeneID="T1", Psite="", x1=2.0, x2=2.1, x3=2.2)),
    "data_without_network_role": lambda t: t.update(
        ms=_append(t["ms"], GeneID="Q", Psite="", x1=2.0, x2=3.0, x3=4.0)),
    "duplicate_edges_removed": lambda t: t.update(kin=_append(t["kin"], GeneID="A", Psite="S_1", Kinase="{K1}")),
    "site_level_beta_not_used": lambda t: t.update(
        kinopt_beta=_append(t["kinopt_beta"], Kinase="K1", Psite="T_3", Beta=0.2)),
    "values_dropped": lambda t: t["ms"].update(x3=[np.nan, 3.0, 2.4, 2.8, 4.0, 3.6, 3.2]),
    # --- conditions (issue #82) ---------------------------------------------------------------------------------
    "duplicate_condition_id": lambda t: (t.update(conditions={"condition": ["c1", "c1"], "stimulus": ["EGF", "EGF"]}),
                                         _with_condition(t, "c1")),
    "condition_not_declared": lambda t: (t.update(conditions={"condition": ["c1"], "stimulus": ["EGF"]}),
                                         _with_condition(t, "c2")),
    "condition_without_data": lambda t: (t.update(conditions={"condition": ["c1", "c2"], "stimulus": ["EGF", "NGF"]}),
                                         _with_condition(t, "c1")),
    "perturbation_target_unknown": lambda t: (
        t.update(conditions={"condition": ["c1"], "perturbation": ["inhibit:ZZZ@0.5"]}), _with_condition(t, "c1")),
}
#: the two rules the readers raise before a Dataset exists (strictness does not apply to them)
READER_RULES = ("required_column_missing", "time_columns_exceed_grid")


def _fixture(tmp_path: Path, rule: str | None = None) -> dict:
    """The clean input set, or the set that makes ``rule`` fire."""
    tables = _base()
    if rule is not None:
        FIXTURES[rule](tables)
    return _write(tmp_path / (rule or "base"), tables)


UNIT_RULES = {"time_unit_assumed"}  # fired by an unset time_unit, not by a table


def _spec(paths, unit="min", **extra):
    from phoskintime.networkmodel.data.dataset import DatasetSpec

    opts = {"missing_alpha_policy": "one", "tf_sign_source": "beta", **({"time_unit": unit} if unit else {})}
    return DatasetSpec(**paths, time_points={"protein": tuple(PT), "rna": tuple(RT)}, scaling_method="raw",
                       options=opts, **extra)


# --------------------------------------------------------------------------------------------------------------------
# the loader
# --------------------------------------------------------------------------------------------------------------------
def test_load_dataset_and_the_wrapper_agree(tmp_path):
    """``load_data(args)`` is ``load_dataset(spec).as_tuple()``: the same seven tables, value for value."""
    import phoskintime.networkmodel.data.io as io_mod
    from phoskintime.networkmodel.data.dataset import DatasetSpec, load_dataset

    paths = _fixture(tmp_path)
    args = SimpleNamespace(**paths, scaling_method="raw", time_points_protein=np.array(PT),
                           time_points_rna=np.array(RT), missing_alpha_policy="one", tf_sign_source="beta",
                           time_unit="min")
    wrapper = io_mod.load_data(args)
    direct = load_dataset(DatasetSpec.from_args(args)).as_tuple()
    for a, b in zip(wrapper[:5], direct[:5]):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert wrapper[5] == direct[5] and wrapper[6] == direct[6]
    assert io_mod.LAST_DATASET is not None and io_mod.LAST_DATASET.counts == dict(io_mod.INPUT_REPORT)


def test_the_module_reports_stay_filled(tmp_path):
    """The wrapper keeps filling INPUT_REPORT, SCALING_REPORT and EXTERNAL_RESULTS_PROVENANCE (the runner, the
    library and the notebooks read them) and the Dataset carries copies."""
    import phoskintime.networkmodel.data.io as io_mod

    args = SimpleNamespace(**_fixture(tmp_path), scaling_method="raw", time_points_protein=np.array(PT),
                           time_points_rna=np.array(RT), time_unit="min")
    io_mod.load_data(args)
    ds = io_mod.LAST_DATASET
    assert io_mod.INPUT_REPORT["ms"]["rows"] == 7 and ds.counts["ms"]["rows"] == 7
    assert set(io_mod.SCALING_REPORT) == set(ds.scaling)
    assert [p["tool"] for p in io_mod.EXTERNAL_RESULTS_PROVENANCE] == ["KinOpt", "TFOpt"]
    assert [p["tool"] for p in ds.provenance] == ["KinOpt", "TFOpt"]


# --------------------------------------------------------------------------------------------------------------------
# the rules
# --------------------------------------------------------------------------------------------------------------------
def test_the_clean_input_set_fires_no_rule(tmp_path):
    from phoskintime.networkmodel.data.dataset import load_dataset

    ds = load_dataset(_spec(_fixture(tmp_path)))
    assert ds.report.counts() == {}


@pytest.mark.parametrize("rule", sorted(FIXTURES))
def test_one_fixture_per_rule(tmp_path, rule):
    """Every rule of DATA_SCHEMA.md has a fixture that makes it fire -- and makes no other rule of a higher level
    fire by accident."""
    from phoskintime.networkmodel.data.dataset import BY_ID, load_dataset
    from phoskintime.networkmodel.data.io import InputError

    paths = _fixture(tmp_path, rule)
    if rule in READER_RULES:  # the reader refuses the file before a Dataset exists
        with pytest.raises(InputError):
            load_dataset(_spec(paths, strictness="lenient"))
        return
    ds = load_dataset(_spec(paths, strictness="lenient", unit=None if rule in UNIT_RULES else "min"))
    counts = ds.report.counts()
    assert rule in counts and counts[rule] > 0, counts
    finding = next(f for f in ds.report.findings if f.rule == rule)
    assert finding.level == BY_ID[rule].level and finding.detail
    if BY_ID[rule].level == "error":  # strict, the default (N37), stops at it
        with pytest.raises(InputError, match=rule):
            load_dataset(_spec(paths))


def test_an_unset_time_unit_stops_a_strict_load_and_is_reported_otherwise(tmp_path):
    """Round 4: no unit is assumed. Strict refuses an unset time_unit; lenient reads minutes and says so."""
    from phoskintime.networkmodel.data.dataset import load_dataset
    from phoskintime.networkmodel.data.io import InputError

    paths = _fixture(tmp_path, "time_unit_assumed")
    with pytest.raises(InputError, match="time_unit is not set"):
        load_dataset(_spec(paths, unit=None))
    assert load_dataset(_spec(paths, unit=None, strictness="lenient")).report.counts() == {"time_unit_assumed": 1}
    assert load_dataset(_spec(paths, unit="unset", strictness="lenient")).report.counts() == {"time_unit_assumed": 1}
    assert load_dataset(_spec(paths)).report.counts() == {}


def test_every_rule_has_a_fixture():
    """No rule is declared without a fixture, and no fixture without a rule."""
    from phoskintime.networkmodel.data.dataset import RULES

    assert sorted(FIXTURES) == sorted(r.id for r in RULES)


# --------------------------------------------------------------------------------------------------------------------
# strictness
# --------------------------------------------------------------------------------------------------------------------
def test_strict_raises_lenient_drops_legacy_counts(tmp_path):
    """DECISIONS_IO 3.9: strict (the default since N37) stops the run, lenient drops and counts; legacy, kept only
    for the rebuild of a run made with v0.7.2 or earlier, only counts."""
    from phoskintime.networkmodel.data.dataset import DatasetSpec, load_dataset
    from phoskintime.networkmodel.data.io import InputError

    assert DatasetSpec(kinase_net="", tf_net="", ms="").strictness == "strict"
    paths = _fixture(tmp_path, "site_format")
    legacy = load_dataset(_spec(paths, strictness="legacy"))
    assert legacy.report.counts()["site_format"] == 3  # the three times of the bad site
    assert len(legacy.phospho) == 9 + 3  # nothing dropped

    with pytest.raises(InputError, match="site_format"):
        load_dataset(_spec(paths))

    lenient = load_dataset(_spec(paths, strictness="lenient"))
    assert len(lenient.phospho) == 9
    assert next(f for f in lenient.report.findings if f.rule == "site_format").dropped == 3
    assert lenient.report.to_dict()["dropped_rows"] == 3
    assert "SER620" not in set(lenient.phospho["psite"])


def test_a_missing_kinase_value_stops_a_strict_run_and_is_reported_otherwise(tmp_path):
    """A blank cell in a kinase's protein row became a drive of 1.0 with only a log line; it is now an error."""
    from phoskintime.networkmodel.data.dataset import load_dataset
    from phoskintime.networkmodel.data.io import InputError

    paths = _fixture(tmp_path, "kinase_value_missing")
    legacy = load_dataset(_spec(paths, strictness="legacy"))
    finding = next(f for f in legacy.report.findings if f.rule == "kinase_value_missing")
    assert finding.level == "error" and finding.count == 1 and finding.examples == ["K1@2.5"]
    with pytest.raises(InputError, match="kinase_value_missing"):
        load_dataset(_spec(paths, strictness="strict"))
    lenient = load_dataset(_spec(paths, strictness="lenient"))  # nothing to drop: a missing value is not a row
    assert next(f for f in lenient.report.findings if f.rule == "kinase_value_missing").dropped == 0
    # a kinase without any protein data stays the warning it was, not this error
    none = load_dataset(_spec(_fixture(tmp_path / "n", "network_entity_without_data")))
    assert "kinase_value_missing" not in none.report.counts()


def test_strict_passes_on_a_clean_set_and_an_unknown_mode_is_refused(tmp_path):
    from phoskintime.networkmodel.data.dataset import load_dataset
    from phoskintime.networkmodel.data.io import InputError

    paths = _fixture(tmp_path)
    assert load_dataset(_spec(paths, strictness="strict")).report.counts() == {}
    with pytest.raises(InputError, match="input_strictness"):
        load_dataset(_spec(paths, strictness="sloppy"))


def test_warning_level_rules_never_stop_a_strict_run(tmp_path):
    """A warning (here: an α outside [0, 1]) is reported, not raised, whatever the strictness."""
    from phoskintime.networkmodel.data.dataset import load_dataset

    ds = load_dataset(_spec(_fixture(tmp_path, "alpha_out_of_range"), strictness="strict"))
    assert ds.report.counts()["alpha_out_of_range"] == 1 and not ds.report.errors


# --------------------------------------------------------------------------------------------------------------------
# the manifest
# --------------------------------------------------------------------------------------------------------------------
def test_manifest_records_every_file_the_grids_and_the_tools(tmp_path):
    from phoskintime.networkmodel.data.dataset import load_dataset, manifest_sha256

    ds = load_dataset(_spec(_fixture(tmp_path)))
    man = ds.manifest()
    assert man["schema"] == "phoskintime.dataset/1"
    assert set(man["files"]) == {"kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt"}
    for role, rec in man["files"].items():
        assert len(rec["sha256"]) == 64 and rec["bytes"] > 0 and rec["adapter"]
        assert Path(rec["resolved_path"]).is_absolute()
    assert man["files"]["ms"]["value_kind"] == "fold_change" and man["files"]["ms"]["reference"] == "control"
    assert man["time_grids"] == {"protein": PT, "rna": RT}
    assert man["scaling_method"] == "raw"
    assert man["tools"]["KinOpt"]["doi"] == "10.5281/zenodo.24676890"
    assert man["tools"]["TFOpt"]["status"] == "loaded"
    assert manifest_sha256(man) == manifest_sha256(ds.manifest())  # the same files give the same hash


def test_manifest_hash_follows_the_files(tmp_path):
    from phoskintime.networkmodel.data.dataset import load_dataset, manifest_sha256

    paths = _fixture(tmp_path)
    before = manifest_sha256(load_dataset(_spec(paths)).manifest())
    pd.DataFrame(_named(_base()["rna"], RT)).assign(**{"8": [4.5, 3.5]}).to_csv(paths["rna"], index=False)
    assert manifest_sha256(load_dataset(_spec(paths)).manifest()) != before


def test_a_dataset_can_be_read_back_from_its_manifest(tmp_path):
    """``spec_from_manifest`` gives the same tables, checks the files' sha256 and resolves relative paths against
    the manifest's own folder (not the working directory, N37)."""
    from phoskintime.networkmodel.data.dataset import load_dataset, manifest_sha256, spec_from_manifest, write_manifest
    from phoskintime.networkmodel.data.io import InputError

    paths = _fixture(tmp_path)
    ds = load_dataset(_spec(paths))
    man = ds.manifest()
    folder = Path(paths["ms"]).parent
    relative = {"schema": man["schema"], "time_grids": man["time_grids"], "scaling_method": man["scaling_method"],
                "options": man["options"], "tools": man["tools"],
                "files": {role: {**rec, "path": Path(rec["path"]).name} for role, rec in man["files"].items()}}
    p = write_manifest(folder / "dataset_manifest.json", relative)

    spec = spec_from_manifest(p, options={"missing_alpha_policy": "one", "time_unit": "min"})
    # the hash is of the input set, not of where its files are: the same files under other paths hash the same
    assert spec.manifest_sha256 == manifest_sha256(relative) == manifest_sha256(man)
    again = load_dataset(spec)
    for a, b in zip(ds.as_tuple()[:5], again.as_tuple()[:5]):
        pd.testing.assert_frame_equal(a, b, check_exact=True)

    Path(paths["rna"]).write_text(Path(paths["rna"]).read_text() + "C,1.0,2.0\n", encoding="utf-8")
    with pytest.raises(InputError, match="sha256 differs"):
        spec_from_manifest(p)


def test_a_run_from_a_manifest_records_its_hash(tmp_path):
    """The acceptance clause of issue #79: a run started from a manifest records the manifest's hash."""
    import phoskintime.networkmodel.data.io as io_mod
    from phoskintime.networkmodel.data.dataset import load_dataset, write_input_records, write_manifest

    paths = _fixture(tmp_path)
    man = load_dataset(_spec(paths)).manifest()
    p = write_manifest(tmp_path / "manifest" / "dataset_manifest.json", man)

    args = SimpleNamespace(**paths, scaling_method="raw", time_points_protein=np.array(PT),
                           time_points_rna=np.array(RT), dataset_manifest=str(p), input_strictness="strict")
    io_mod.load_data(args)
    ds = io_mod.LAST_DATASET
    assert ds.spec.manifest_path == str(p)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record = write_input_records(run_dir, ds)
    assert record["dataset_manifest_sha256"] == ds.spec.manifest_sha256
    assert record["dataset_manifest_source"] == str(p)


def test_write_input_records_writes_both_files_of_a_run(tmp_path):
    from phoskintime.networkmodel.data.dataset import load_dataset, write_input_records

    ds = load_dataset(_spec(_fixture(tmp_path, "site_format"), strictness="lenient"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record = write_input_records(run_dir, ds)
    folder = run_dir / "inputs"
    assert sorted(p.name for p in folder.iterdir()) == ["dataset_manifest.json", "validation_report.json"]
    report = json.loads((folder / "validation_report.json").read_text())
    assert report["strictness"] == "lenient" and report["counts"]["site_format"] == 3
    assert [f["rule"] for f in report["errors"]] == ["site_format"]
    assert len(report["rules_checked"]) == len(FIXTURES)
    assert record["validation_report"] == "inputs/validation_report.json"
    manifest = json.loads((folder / "dataset_manifest.json").read_text())
    assert manifest["schema"] == "phoskintime.dataset/1"


def test_the_runner_writes_the_input_records():
    """The runner writes them for every run (checked on its source: a run is not started in the test suite)."""
    import inspect

    import phoskintime.networkmodel.run.runner as runner

    src = inspect.getsource(runner)
    assert "write_input_records(args.output_dir" in src and '"dataset":' in src


def test_the_new_options_are_registered():
    from phoskintime.networkmodel.run.options import BY_KEY

    assert BY_KEY["input_strictness"].default == "strict"  # owner decision N37
    assert BY_KEY["input_strictness"].choices == ("strict", "lenient")
    assert BY_KEY["input_strictness"].assumed_for_old_runs() == "legacy"  # a run made with v0.7.2 or earlier
    # round 4: no unit is assumed; a run made before the option read minutes
    assert BY_KEY["time_unit"].default == "unset" and BY_KEY["time_unit"].choices == ("unset", "min", "h", "s")
    assert BY_KEY["time_unit"].assumed_for_old_runs() == "min"
    assert BY_KEY["dataset_manifest"].default == ""


def test_validate_reads_the_dataset_manifest(tmp_path):
    """`phoskintime validate` (api.validate_inputs) checks a config's dataset_manifest -- its files and their sha256
    -- instead of reporting the empty input keys as missing."""
    import re

    from phoskintime.networkmodel.data.dataset import DatasetSpec, load_dataset, write_manifest
    from phoskintime.networkmodel.run import api

    proj = api.write_example(tmp_path / "p", n_starts=1, cores=1)
    cfg = Path(proj) / "config.toml" if Path(proj).is_dir() else Path(proj)
    folder = cfg.parent
    import tomllib

    nm = tomllib.loads(cfg.read_text())["networkmodel"]
    spec = DatasetSpec(kinase_net=str(folder / nm["kinase_net"]), tf_net=str(folder / nm["tf_net"]),
                       ms=str(folder / nm["ms"]), rna=str(folder / nm["rna"]), kinopt=str(folder / nm["kinopt"]),
                       tfopt=str(folder / nm["tfopt"]), collectri="", conditions="",
                       time_points={k: tuple(float(x) for x in nm["timepoints"][g])
                                    for k, g in (("protein", "protein"), ("rna", "rna"))},
                       options={"time_unit": nm.get("time_unit", "min")})
    man = write_manifest(tmp_path / "dataset_manifest.json", load_dataset(spec).manifest())
    text = cfg.read_text()
    for k in ("kinase_net", "tf_net", "ms", "rna"):
        text = re.sub(rf'(?m)^{k}\s*=.*$', f'{k} = ""', text, count=1)
    text = text.replace("[networkmodel]\n", f'[networkmodel]\ndataset_manifest = "{man}"\n', 1)
    cfg.write_text(text)
    rep = api.validate_inputs(cfg)
    assert not any("file not found" in e for e in rep.errors), rep.errors
    Path(spec.rna).write_text(Path(spec.rna).read_text() + "\n", encoding="utf-8")
    rep = api.validate_inputs(cfg)
    assert not rep.ok and any(e.startswith("dataset_manifest:") and "sha256" in e for e in rep.errors), rep.errors
