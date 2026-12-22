"""KNOWN_ISSUES N37 (owner decision 2026-12-21): named time columns, the converter, strict by default, and relative
paths in config.toml resolved against the config file's folder. Synthetic tables only."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PT = [0.0, 0.5, 4.0, 960.0]
RT = [4.0, 60.0]


@pytest.fixture(autouse=True)
def _quiet_logger(monkeypatch):
    import phoskintime.networkmodel.data.io as io_mod

    monkeypatch.setattr(io_mod, "logger", logging.getLogger("test_time_columns"))


def _ms_positional(path: Path) -> Path:
    pd.DataFrame({"GeneID": ["A", "A", "K1"], "Psite": ["", "S_1", ""],
                  "x1": [2.0, 1.0, 3.0], "x2": [2.5, 1.5, 3.3], "x3": [3.0, 0.1234567890123, 3.9],
                  "x4": [4.0, 1.25, np.nan]}).to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------------------------------------------------
# the column rule
# --------------------------------------------------------------------------------------------------------------------
def test_format_time_reads_back_as_the_same_float():
    from phoskintime.networkmodel.data.time_columns import format_time, parse_time_header

    for t in (0.0, 0.5, 0.75, 4.0, 960.0, 1 / 3, 1e-7, 12345.678):
        assert parse_time_header(format_time(t)) == t
    assert format_time(4.0) == "4" and format_time(0.5) == "0.5"
    assert parse_time_header("GeneID") is None and parse_time_header("nan") is None and parse_time_header("x1") is None


def test_headers_are_matched_to_the_grid_numerically():
    from phoskintime.networkmodel.data.time_columns import time_columns

    got = time_columns(["GeneID", "960", "0", "0.50", "4.0"], PT)
    assert got == {"0": 0.0, "0.50": 0.5, "4.0": 4.0, "960": 960.0}  # in the order of the grid, grid values
    assert time_columns(["GeneID", "0", "1"], [0.0, 60.0], time_unit="h") == {"0": 0.0, "1": 60.0}
    assert time_columns(["GeneID", "0", "3600"], [0.0, 60.0], time_unit="s") == {"0": 0.0, "3600": 60.0}
    assert time_columns(["GeneID", "Psite"], PT) == {}


def test_positional_columns_are_refused_with_the_conversion_command():
    from phoskintime.networkmodel.data.time_columns import InputError, time_columns

    with pytest.raises(InputError) as err:
        time_columns(["GeneID", "x1", "x2"], PT, what="MS", path="data/ms.csv")
    msg = str(err.value)
    assert "phoskintime convert-times data/ms.csv --times 0,0.5 --out data/ms_times.csv" in msg
    assert "time_unit" in msg
    # the rebuild of a run made with v0.7.1 or earlier reads them by position
    assert time_columns(["GeneID", "x2", "x1"], PT, positional_ok=True) == {"x1": 0.0, "x2": 0.5}


@pytest.mark.parametrize("columns, kwargs, match", [
    (["GeneID", "0", "5"], {}, r"not on the input time grid: \['5'\]"),
    (["GeneID", "0", "4", "4.0"], {}, "same time"),
    (["GeneID", "0", "x1"], {}, "convert-times"),
    (["GeneID", "0.5", "4"], {"scale_method": "fc_start"}, "first time"),
    (["GeneID", "0"], {"time_unit": "days"}, "time_unit must be one of"),
])
def test_column_errors(columns, kwargs, match):
    from phoskintime.networkmodel.data.time_columns import InputError, time_columns

    with pytest.raises(InputError, match=match):
        time_columns(columns, PT, **kwargs)


def test_a_repeated_header_in_the_file_is_an_error(tmp_path):
    """pandas renames the second ``4`` to ``4.1``; the reader checks the header line itself."""
    from phoskintime.networkmodel.data.io import InputError, read_rna

    p = tmp_path / "rna.csv"
    p.write_text("GeneID,4,4\nA,1.0,2.0\n", encoding="utf-8")
    with pytest.raises(InputError, match="two columns of time 4"):
        read_rna(p, time_points=[4.0, 4.1], scaling_method="none")


def test_hours_are_converted_to_the_minutes_of_the_grid(tmp_path):
    from phoskintime.networkmodel.data.io import read_rna

    p = tmp_path / "rna.csv"
    pd.DataFrame({"GeneID": ["A"], "0.0666666666666667": [1.0], "1": [2.0]}).to_csv(p, index=False)
    df = read_rna(p, time_points=RT, scaling_method="none", time_unit="h")
    assert df["time"].tolist() == RT  # 4 min and 60 min, the grid's own values


# --------------------------------------------------------------------------------------------------------------------
# the converter
# --------------------------------------------------------------------------------------------------------------------
def test_the_converter_renames_only_the_x_headers(tmp_path):
    from phoskintime.networkmodel.data.time_columns import convert_file

    old = _ms_positional(tmp_path / "ms.csv")
    new = convert_file(old, PT)
    assert new == tmp_path / "ms_times.csv"
    assert new.read_text().splitlines()[0] == "GeneID,Psite,0,0.5,4,960"
    body_old = old.read_text().splitlines()[1:]
    assert new.read_text().splitlines()[1:] == body_old  # the values as written
    with pytest.raises(FileExistsError):
        convert_file(old, PT)
    assert convert_file(old, [*PT, 1920.0], new, overwrite=True) == new  # more times: the first ones, as before


def test_the_converted_file_reads_as_the_positional_one_did(tmp_path):
    """The tables of the converted file equal those the positional reader gave (the rebuild path), value for value."""
    from phoskintime.networkmodel.data.io import read_ms
    from phoskintime.networkmodel.data.time_columns import convert_file

    old = _ms_positional(tmp_path / "ms.csv")
    kw = dict(time_points=np.asarray(PT), scaling_method="fc_start")
    before = read_ms(old, positional_ok=True, **kw)
    after = read_ms(convert_file(old, PT), **kw)
    for a, b in zip(before, after):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize("columns, times, match", [
    (["GeneID", "x1", "x3"], [0, 1, 2], "without a gap"),
    (["GeneID", "x1", "x2"], [0], "2 x columns but 1 times"),
    (["GeneID", "x1", "x2"], [0, 0], "repeats"),
    (["GeneID", "a"], [0], "no time columns"),
    (["GeneID", "x1", "0"], [0], "already name other columns"),
])
def test_converter_errors(columns, times, match):
    from phoskintime.networkmodel.data.time_columns import InputError, convert_frame

    with pytest.raises(InputError, match=match):
        convert_frame(pd.DataFrame(columns=columns), times)


def test_the_converter_keeps_suffixed_columns_in_step():
    from phoskintime.networkmodel.data.time_columns import convert_frame

    df = pd.DataFrame(columns=["GeneID", "x1", "x2", "x1_std", "x2_std"])
    assert list(convert_frame(df, [0.0, 0.5]).columns) == ["GeneID", "0", "0.5", "0_std", "0.5_std"]


def test_the_convert_times_command(tmp_path):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app

    old = _ms_positional(tmp_path / "ms.csv")
    res = CliRunner().invoke(app, ["convert-times", str(old), "--times", "0, 0.5, 4, 960", "-o",
                                   str(tmp_path / "new.csv")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "new.csv").read_text().splitlines()[0] == "GeneID,Psite,0,0.5,4,960"
    conf = tmp_path / "config.toml"
    conf.write_text(f"[networkmodel.timepoints]\nprotein = {PT}\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["convert-times", str(old), "--grid", "protein", "--conf", str(conf)])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "ms_times.csv").read_text().splitlines()[0] == "GeneID,Psite,0,0.5,4,960"
    res = CliRunner().invoke(app, ["convert-times", str(old)])
    assert res.exit_code == 2 and "either --times or --grid" in res.output
    res = CliRunner().invoke(app, ["convert-times", str(old), "--times", "0,1"])
    assert res.exit_code == 2 and "4 x columns but 2 times" in res.output


# --------------------------------------------------------------------------------------------------------------------
# strictness: strict by default, legacy refused for a new run
# --------------------------------------------------------------------------------------------------------------------
def _config(folder: Path, body: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    conf = folder / "config.toml"
    conf.write_text("[networkmodel]\n" + body + "\n[networkmodel.timepoints]\nprotein = [0.0, 1.0]\nrna = [0.0, 1.0]\n",
                    encoding="utf-8")
    return conf


def test_legacy_strictness_is_refused_for_a_new_run(tmp_path):
    from phoskintime.config_loader import load_config_toml
    from phoskintime.networkmodel.run.options import BY_KEY, from_run

    assert load_config_toml(_config(tmp_path / "a")).options["input_strictness"] == "strict"
    with pytest.raises(ValueError, match='input_strictness = "legacy" was removed.*"strict".*"lenient"'):
        load_config_toml(_config(tmp_path / "b", 'input_strictness = "legacy"'))
    assert load_config_toml(_config(tmp_path / "c", 'time_unit = "h"')).options["time_unit"] == "h"
    with pytest.raises(ValueError, match="time_unit must be one of"):
        load_config_toml(_config(tmp_path / "d", 'time_unit = "days"'))
    # a run made with v0.7.1 or earlier is rebuilt as it was read
    assert from_run({})["input_strictness"] == "legacy" and from_run({})["time_unit"] == "min"
    assert BY_KEY["input_strictness"].default == "strict"


def test_legacy_strictness_is_refused_on_the_command_line():
    import argparse

    from phoskintime.networkmodel.run.options import OPTIONS, add_arguments

    parser = argparse.ArgumentParser()
    add_arguments(parser, {o.key: o.default for o in OPTIONS})
    assert parser.parse_args(["--input-strictness", "lenient"]).input_strictness == "lenient"
    with pytest.raises(SystemExit):
        parser.parse_args(["--input-strictness", "legacy"])


# --------------------------------------------------------------------------------------------------------------------
# relative paths in config.toml
# --------------------------------------------------------------------------------------------------------------------
def test_relative_paths_resolve_against_the_config_files_folder(tmp_path, monkeypatch):
    from phoskintime.config_loader import CONFIG_RELATIVE_KEYS, load_config_toml

    monkeypatch.chdir(tmp_path)  # the working directory must not matter
    folder = tmp_path / "project" / "configs"
    conf = _config(folder, 'ms = "../data/ms.csv"\nrna = ""\nkinopt = "-"\ntfopt = "/abs/tfopt.xlsx"\n'
                           'output_dir = "../results"\ncollectri = "raw/CollecTRI.csv"\nconditions = ""\n'
                           'kinopt_run_dir = "NA"\nmechanism = "mine.toml"\n')
    c = load_config_toml(Path("project/configs/config.toml"))
    root = (tmp_path / "project").resolve()
    assert c.ms_data == str(root / "data" / "ms.csv")
    assert c.kinase_net == str(folder.resolve() / "data" / "input2.csv")  # a default resolves the same way
    assert c.results_dir == str(root / "results")
    assert c.rna_data == "" and c.kinopt_results == "-" and c.tfopt_results == "/abs/tfopt.xlsx"
    assert c.options["collectri"] == str(folder.resolve() / "raw" / "CollecTRI.csv")
    assert c.options["conditions"] == "" and c.options["kinopt_run_dir"] == "NA"
    assert c.options["mechanism"] == "mine.toml"  # mechanism, bounds_table, prior_file: their own lookup
    assert {"kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt", "output_dir", "collectri", "conditions",
            "dataset_manifest", "kinopt_run_dir"} == set(CONFIG_RELATIVE_KEYS)
    assert conf.is_file()


def test_the_shipped_config_points_at_the_repository(tmp_path, monkeypatch):
    from phoskintime.config_loader import load_config_toml

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    c = load_config_toml(root / "configs" / "config.toml")
    assert c.ms_data == str(root / "data" / "input1.csv")
    assert c.kinase_net == str(root / "results_node_subnetworks" / "ABL2" / "ABL2_input2.csv")
    assert Path(c.results_dir).parent == root
    assert c.options["collectri"] == str(root / "processing" / "raw" / "CollecTRI.csv")


def test_the_example_project_uses_relative_paths_and_named_columns(tmp_path, monkeypatch):
    from phoskintime.config_loader import load_config_toml
    from phoskintime.networkmodel.run.example import PROTEIN_TIMES, write_example_project
    from phoskintime.networkmodel.data.time_columns import format_time

    conf = write_example_project(tmp_path / "proj", n_starts=1, cores=1)
    text = conf.read_text(encoding="utf-8")
    assert 'ms = "data/ms.csv"' in text and 'output_dir = "results"' in text and str(tmp_path) not in text
    monkeypatch.chdir(tmp_path)
    c = load_config_toml(conf)
    assert c.ms_data == str(tmp_path / "proj" / "data" / "ms.csv") and c.results_dir == str(tmp_path / "proj" /
                                                                                            "results")
    header = (tmp_path / "proj" / "data" / "ms.csv").read_text().splitlines()[0].split(",")
    assert header == ["GeneID", "Psite", *[format_time(t) for t in PROTEIN_TIMES]]


def test_load_data_reads_named_columns_strictly(tmp_path):
    """The one loader: named columns read, positional refused, unless the run is a rebuild of an older run."""
    import phoskintime.networkmodel.data.io as io_mod
    from phoskintime.networkmodel.data.time_columns import convert_file

    kin = tmp_path / "kin.csv"
    pd.DataFrame({"GeneID": ["A"], "Psite": ["S_1"], "Kinase": ["{K1}"]}).to_csv(kin, index=False)
    tf = tmp_path / "tf.csv"
    pd.DataFrame({"Source": ["T1"], "Target": ["A"]}).to_csv(tf, index=False)
    ms = _ms_positional(tmp_path / "ms.csv")
    args = dict(kinase_net=str(kin), tf_net=str(tf), rna="", kinopt="", tfopt="", scaling_method="none",
                time_points_protein=np.asarray(PT), time_points_rna=np.asarray(RT), missing_alpha_policy="one",
                input_strictness="lenient")
    with pytest.raises(io_mod.InputError, match="convert-times"):
        io_mod.load_data(SimpleNamespace(ms=str(ms), **args))
    old = io_mod.load_data(SimpleNamespace(ms=str(ms), **{**args, "input_strictness": "legacy"}))
    new = io_mod.load_data(SimpleNamespace(ms=str(convert_file(ms, PT)), **args))
    for a, b in zip(old[2:4], new[2:4]):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_the_check_is_a_dry_run_that_compares_every_value(tmp_path, monkeypatch):
    """Round 4: convert-times --check writes nothing and verifies the values before and after the conversion."""
    from typer.testing import CliRunner

    from phoskintime.config.cli import app
    from phoskintime.networkmodel.data import time_columns as TC

    old = _ms_positional(tmp_path / "ms.csv")
    report = TC.check_conversion(old, PT)
    assert report["identical"] and report["differences"] == []
    assert report["columns"] == {"x1": "0", "x2": "0.5", "x3": "4", "x4": "960"}
    assert report["values_compared"] == 4 * report["rows"]
    res = CliRunner().invoke(app, ["convert-times", str(old), "--times", "0,0.5,4,960", "--check"])
    assert res.exit_code == 0 and "identical" in res.output and not (tmp_path / "ms_times.csv").exists()

    # a round trip that changed a value (simulated) is reported and exits 2
    real = TC.convert_frame

    def broken(df, times):
        out = real(df, times)
        out.iloc[0, out.columns.get_loc("4")] = "999"
        return out

    monkeypatch.setattr(TC, "convert_frame", broken)
    bad = TC.check_conversion(old, PT)
    assert not bad["identical"] and "x3 -> 4" in bad["differences"][0]
    res = CliRunner().invoke(app, ["convert-times", str(old), "--times", "0,0.5,4,960", "--check"])
    assert res.exit_code == 2 and "NOT identical" in res.output
