"""The phoskintime command line (protwise and `all` removed in v0.7.0; KinOpt and TFOpt
are external tools and have no commands here)."""
from __future__ import annotations

import typer.main

import phoskintime.config.cli as cli


def test_cli_commands():
    group = typer.main.get_command(cli.app)
    assert set(group.commands) == {"prep", "run", "networkmodel", "validate", "example", "convert-times", "app", "analyze", "export", "mechanism", "build", "simulate",
                                   "bundle", "clean", "bounds", "compare", "study"}
    assert group.commands["networkmodel"].hidden  # former name of `run`
    assert set(group.commands["bundle"].commands) == {"create", "verify", "inspect"}
    assert set(group.commands["bounds"].commands) == {"show"}
    assert set(group.commands["study"].commands) == {"init", "map", "check", "run"}


def test_analyze_and_export_list_their_registries():
    from typer.testing import CliRunner

    from phoskintime.networkmodel.analysis import ANALYSES
    from phoskintime.networkmodel.exchange import EXPORTS

    out = CliRunner().invoke(cli.app, ["analyze", "--list"]).output
    assert all(name in out for name in ANALYSES)
    out = CliRunner().invoke(cli.app, ["export", "--list"]).output
    assert all(name in out for name in EXPORTS)
    res = CliRunner().invoke(cli.app, ["analyze", "no-such-analysis"])
    assert res.exit_code == 2


def test_example_writes_a_project(tmp_path):
    from typer.testing import CliRunner

    res = CliRunner().invoke(cli.app, ["example", str(tmp_path / "p"), "--n-starts", "2", "--cores", "1"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "p" / "config.toml").is_file() and (tmp_path / "p" / "data" / "kinopt_results.xlsx").is_file()
    assert CliRunner().invoke(cli.app, ["example", str(tmp_path / "p")]).exit_code == 2  # not empty
