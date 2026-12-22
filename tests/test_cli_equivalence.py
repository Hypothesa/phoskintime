"""Every command of the ``phoskintime`` command line has a function in ``phoskintime.networkmodel.run.api``, or a
recorded reason why not (``api.CLI_EQUIVALENTS``), and a command and its function give the same output.

- The table is complete: every command of the typer app (visible or hidden, with its sub-applications), every
  analysis of ``ANALYSES``, every format of ``EXPORTS`` and every subcommand of ``phoskintime simulate`` has an entry,
  and every entry names a function of the stable surface or gives a reason.
- Every command with a function is compared below, or ``NOT_COMPARED`` says why not.
- The comparisons run the command in-process (typer's ``CliRunner``; the commands that start a subprocess still
  start it) and the function on the same input, and compare the files written (byte for byte, after replacing the
  two output folders' paths with one placeholder) or the values printed and returned.
- Inputs: the synthetic example project (``phoskintime example``), the shipped and example mechanism files, the
  golden SBML models of ``phoskintime.networkmodel.sim``, the synthetic bundle run folder
  (``phoskintime.common.bundle.synthetic``) and one synthetic fit shared with the other tests of the process
  (``tests.cov_analysis_helpers.synthetic_run``). The comparison of ``run`` itself fits twice more and runs with
  ``PHOSKINTIME_E2E=1`` only, as the other end-to-end runner tests.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer.main
from typer.testing import CliRunner

from phoskintime.config import cli
from phoskintime.networkmodel.run import api

ROOT = Path(__file__).resolve().parents[1]
E2E = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1",
                         reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")

#: Commands with a function that this file does not run, and why.
NOT_COMPARED = {
    "networkmodel": "the former name of run: the same runner call (test_cli_commands checks that it is hidden)",
    "analyze summary": "analyze runs every analysis through the same run_analysis; compared on analyze counts",
    "analyze profiles": "as analyze summary (and a profile refits for minutes)",
    "analyze design": "as analyze summary",
    "analyze insights": "as analyze summary",
    "analyze temporal": "as analyze summary (Sobol sampling takes minutes)",
    "analyze ensemble": "as analyze summary (a dense posterior ensemble takes minutes)",
    "analyze kinopt-ensemble": "as analyze summary (one fit per KinOpt start)",
    "analyze similarity": "as analyze summary",
    "analyze kinopt-tables": "as analyze summary",
    "analyze subnetworks": "as analyze summary",
    "analyze accumulators": "as analyze summary (it prints only; the subprocess's stdout is not the runner's)",
    "export standards": "looks up UniProt accessions and Gene Ontology terms over the network, and runs a "
                        "sensitivity analysis",
    "export webapp": "export runs every format through the same run_export; compared on sbml and petab",
    "simulate web": "the browser engine's compile is tested in test_sim (skipped without Node.js there too)",
}


def command_paths() -> set[str]:
    """Every command of the command line, as typed after ``phoskintime``."""
    from phoskintime.networkmodel.analysis import ANALYSES
    from phoskintime.networkmodel.exchange import EXPORTS
    from phoskintime.networkmodel.sim.__main__ import _parser

    def walk(group, prefix=()):
        for name, cmd in group.commands.items():
            path = (*prefix, name)
            if hasattr(cmd, "commands"):
                yield from walk(cmd, path)
            else:
                yield " ".join(path)

    paths = set(walk(typer.main.get_command(cli.app)))
    sub = next(a for a in _parser()._actions if a.dest == "command")
    paths.remove("simulate")  # passes its arguments on: its subcommands are the commands
    paths |= {f"simulate {name}" for name in sub.choices}
    paths |= {f"analyze {name}" for name in ANALYSES} | {f"export {name}" for name in EXPORTS}
    return paths


def invoke(args, ok: bool = True):
    res = CliRunner().invoke(cli.app, [str(a) for a in args])
    if ok:
        assert res.exit_code == 0, (args, res.output, res.exception)
    return res


#: What differs between two writes of the same output: the time of writing, and the sha256 of a file that holds it
#: and the bundle id made from those (the files themselves are compared), and the temporary folders a writer
#: works in.
VOLATILE = (re.compile(re.escape(tempfile.gettempdir().encode()) + rb"/tmp\w+"),
            re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?"),
            re.compile(rb"\b[0-9a-f]{64}\b"), re.compile(rb"\bpkt-[0-9a-f]{16}\b"))


def _normalised(data: bytes, folder: Path) -> bytes:
    for path in {str(folder.resolve()), str(folder)}:
        data = data.replace(path.encode(), b"<out>")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    for pattern in VOLATILE:
        data = pattern.sub(b"<volatile>", data)
    return data


def _members(path: Path) -> dict:
    with zipfile.ZipFile(path) as zf:
        return {name: zf.read(name) for name in sorted(zf.namelist())}


def same_files(a: Path, b: Path) -> list[str]:
    """The files of two output folders, compared byte for byte after replacing each folder's path with one
    placeholder and the time of writing (``VOLATILE``) with another; a zip file is compared member by member.
    Returns the file names."""
    names = sorted(str(p.relative_to(a)) for p in a.rglob("*") if p.is_file())
    assert names == sorted(str(p.relative_to(b)) for p in b.rglob("*") if p.is_file())
    for name in names:
        if zipfile.is_zipfile(a / name):
            x, y = _members(a / name), _members(b / name)
            assert list(x) == list(y), name
            for member in x:
                assert _normalised(x[member], a) == _normalised(y[member], b), f"{name}:{member}"
        else:
            assert _normalised((a / name).read_bytes(), a) == _normalised((b / name).read_bytes(), b), name
    return names


# ---- the table --------------------------------------------------------------------------------------------------------
def test_every_command_has_a_function_or_a_reason():
    table = api.CLI_EQUIVALENTS
    assert command_paths() - set(table) == set(), "commands without an entry in api.CLI_EQUIVALENTS"
    assert set(table) - command_paths() - {"bundle create --synthetic-fixtures"} == set(), "entries of no command"
    for path, eq in table.items():
        if eq.function is None:
            assert len(eq.reason) > 40, path
        else:
            assert eq.function in api.__all__ and callable(getattr(api, eq.function)), path


def cli_table() -> str:
    """The table of ``api.CLI_EQUIVALENTS`` as the Library page shows it."""
    lines = ["| command | function | note |", "|---|---|---|"]
    for path, eq in api.CLI_EQUIVALENTS.items():
        fn = f"`{eq.function}`" if eq.function else "none"
        lines.append(f"| `phoskintime {path}` | {fn} | {eq.reason} |")
    return "\n".join(lines) + "\n"


def test_the_library_page_shows_the_table():
    page = (ROOT / "docs" / "Documentation" / "library.md").read_text(encoding="utf-8")
    assert cli_table() in page, "the table of CLI_EQUIVALENTS on the Library page: print(cli_table())"


def test_every_function_is_compared_or_says_why():
    with_function = {p for p, eq in api.CLI_EQUIVALENTS.items() if eq.function}
    assert set(NOT_COMPARED) <= with_function
    assert with_function - set(NOT_COMPARED) == COMPARED


#: The commands the tests below compare (each test adds its own); checked by the test above.
COMPARED = {"example", "validate", "mechanism check", "mechanism explain", "mechanism convert", "convert-times", "build",
            "bounds show", "bundle create", "bundle verify", "bundle inspect", "analyze", "analyze counts", "export",
            "export sbml", "export petab", "compare", "simulate run", "simulate show", "simulate conformance", "run"}


# ---- project, mechanism files and models without data -----------------------------------------------------------------
@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """The synthetic example project, written by the function (the command's twin is compared in test_example)."""
    return api.write_example(tmp_path_factory.mktemp("cli_eq") / "project", n_starts=2, cores=1)


def test_example(tmp_path):
    invoke(["example", tmp_path / "cli", "--n-starts", "2", "--cores", "1"])
    api.write_example(tmp_path / "api", n_starts=2, cores=1)
    assert "config.toml" in same_files(tmp_path / "cli", tmp_path / "api")
    assert invoke(["example", tmp_path / "cli"], ok=False).exit_code == 2  # the function raises FileExistsError
    with pytest.raises(FileExistsError):
        api.write_example(tmp_path / "api")


def printed(output: str) -> str:
    """The command's own lines: without the log records the run's loggers write to the same stream."""
    return "".join(line for line in output.splitlines(keepends=True) if not LOG_LINE.match(line))


LOG_LINE = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")


def test_validate(project):
    out = printed(invoke(["validate", "--conf", project, "--verbose"]).output)
    rep = api.validate_inputs(project)
    lines = [f"warning: {w}" for w in rep.warnings] + [f"error: {e}" for e in rep.errors]
    assert out == "\n".join([*lines, json.dumps(rep.counts, indent=2, default=str), "ok" if rep.ok else "INVALID"]) + "\n"
    assert rep.ok


@pytest.mark.parametrize("name", ["distributive", "saturation", "examples/activator_repressor_n2",
                                  "examples/kinase_complex"])
def test_mechanism_check_and_explain(name):
    path = ROOT / "models" / f"{name}.toml"
    check = api.check_mechanism(path)
    warnings = len(check.warnings)
    text = "".join(f"{f}\n" for f in check.findings) + f"{path}: ok ({len(check.mechanism.reactions)} reactions, " \
                                                       f"{warnings} warning(s))\n"
    assert invoke(["mechanism", "check", path]).output == text
    assert invoke(["mechanism", "check", path, "--strict"], ok=False).exit_code == (1 if warnings else 0)
    assert invoke(["mechanism", "explain", path]).output == api.explain_mechanism(path) + "\n"


def test_mechanism_check_of_a_broken_file(tmp_path):
    bad = tmp_path / "bad.toml"
    text = api.presets()["distributive"].read_text(encoding="utf-8")
    assert 'rate = "{E} * {X}"' in text  # the break must change the file (the shipped file is in skeleton form)
    bad.write_text(text.replace('rate = "{E} * {X}"', 'rate = "{E} * {Q}"'))
    check = api.check_mechanism(bad)
    assert not check.ok and check.mechanism is None
    res = invoke(["mechanism", "check", bad], ok=False)
    assert res.exit_code == 1 and res.output == "".join(f"{f}\n" for f in check.findings)


def test_mechanism_convert(tmp_path):
    from tests.test_api_examples import _format_1

    (tmp_path / "old.toml").write_text(_format_1(), encoding="utf-8")
    for w in ("cli", "api"):
        (tmp_path / w).mkdir()
    invoke(["mechanism", "convert", tmp_path / "old.toml", "-o", tmp_path / "cli" / "new.toml"])
    api.convert_mechanism(tmp_path / "old.toml", tmp_path / "api" / "new.toml")
    same_files(tmp_path / "cli", tmp_path / "api")


def test_convert_times(tmp_path):
    (tmp_path / "old.csv").write_text("GeneID,Psite,x1,x2,x3\nA,,1.0,2.5,0.125\nA,S_1,1,,3\n", encoding="utf-8")
    for w in ("cli", "api"):
        (tmp_path / w).mkdir()
    invoke(["convert-times", tmp_path / "old.csv", "--times", "0,0.5,4", "-o", tmp_path / "cli" / "ms.csv"])
    api.convert_times(tmp_path / "old.csv", [0.0, 0.5, 4.0], tmp_path / "api" / "ms.csv")
    same_files(tmp_path / "cli", tmp_path / "api")


def test_build(tmp_path):
    from tests.test_unfitted import VALUES, _example_edges, _mechanism

    kin, tf = _example_edges()
    kin.to_csv(tmp_path / "kin.csv", index=False)
    tf.to_csv(tmp_path / "tf.csv", index=False)
    (tmp_path / "p.toml").write_text('provenance = "placeholder"\n[values]\n'
                                     + "".join(f"{k} = {v}\n" for k, v in VALUES.items()))
    mech = _mechanism(tmp_path)
    base = ["build", "--mechanism", mech, "--kinase-edges", tmp_path / "kin.csv", "--tf-edges", tmp_path / "tf.csv",
            "--parameters", tmp_path / "p.toml"]
    invoke([*base, "--out", tmp_path / "cli"])
    values, prov = api.read_parameter_values(tmp_path / "p.toml")
    api.build_model(mech, tmp_path / "kin.csv", tmp_path / "tf.csv", parameters=values, provenance=prov,
                    out=tmp_path / "api")
    assert "model.xml" in same_files(tmp_path / "cli", tmp_path / "api")
    # a draw from the prior, with its seed
    partial = tmp_path / "partial.toml"
    partial.write_text('provenance = "placeholder"\n[values]\n'
                       + "".join(f"{k} = {v}\n" for k, v in VALUES.items() if k != "A_i"))
    base[-1] = partial
    invoke([*base, "--out", tmp_path / "cli_draw", "--draw-from-prior", "--seed", "3"])
    values, prov = api.read_parameter_values(partial)
    api.build_model(mech, tmp_path / "kin.csv", tmp_path / "tf.csv", parameters=values, provenance=prov,
                    draw_from_prior=True, seed=3, out=tmp_path / "api_draw")
    same_files(tmp_path / "cli_draw", tmp_path / "api_draw")


def test_bounds_show(project, tmp_path):
    for flags, kw in (([], {}), (["--changed"], {"changed": True})):
        res = invoke(["bounds", "show", project, *flags, "--out", tmp_path / "cli.csv"])
        df = api.resolved_bounds(project, **kw)
        df["fixed"] = df["fixed"].map(lambda v: "" if v != v else f"{v:g}")
        df.to_csv(tmp_path / "api.csv", index=False)
        assert (tmp_path / "cli.csv").read_bytes() == (tmp_path / "api.csv").read_bytes()
        assert f"wrote {tmp_path / 'cli.csv'}\n" in res.output
    assert len(api.resolved_bounds(project)) == len(api.problem(project).parameter_names)


# ---- bundles ------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_run_folder(tmp_path_factory):
    from phoskintime.common.bundle.synthetic import write_synthetic_run

    return write_synthetic_run(tmp_path_factory.mktemp("cli_eq_bundle") / "run")


def test_bundle_create_verify_inspect(synthetic_run_folder, tmp_path):
    run = synthetic_run_folder
    for zipped in (False, True):
        name = "b.pkt.zip" if zipped else "b.pkt"
        res = invoke(["bundle", "create", run, "--out", tmp_path / "cli" / name, *(["--zip"] if zipped else [])])
        out = api.make_bundle(run, tmp_path / "api" / name, zip=zipped)
        assert res.output == f"[bundle] wrote {tmp_path / 'cli' / name} (ok)\n" and api.check_bundle(out).ok
    same_files(tmp_path / "cli", tmp_path / "api")
    bundle = tmp_path / "api" / "b.pkt"
    check = api.check_bundle(bundle)
    lines = [f"warning: {w}" for w in check.warnings] + [f"error: {e}" for e in check.errors]
    assert invoke(["bundle", "verify", bundle]).output == "\n".join([*lines, "ok"]) + "\n"
    s = api.inspect_bundle(bundle)
    head = [f"{s['bundle_id']}  schema {s['schema']}  created {s['created_utc']}",
            f"producer: phoskintime {s['producer'].get('phoskintime_version')} @ {s['producer'].get('git_commit')}; "
            f"model {s['model'].get('model_id')} ({', '.join(s['workflows'])})"]
    rest = [f"  table  {t:<22} {rows} rows" for t, rows in s["tables"].items()]
    rest += [f"  array  {a:<22} shape {shape}" for a, shape in s["arrays"].items()]
    rest += [f"  {key:<8} {item.get('artifact'):<22} {item.get('reason')}" for key in ("missing", "skipped")
             for item in s[key]]
    rest += [f"  warning {w.get('code', '')}: {w.get('message')}" for w in s["warnings"]]
    lines = invoke(["bundle", "inspect", bundle]).output.splitlines()
    assert lines[:2] == head and sorted(lines[2:]) == sorted(rest)  # the command lists tables and arrays in file order


def test_bundle_create_synthetic_fixtures(tmp_path):
    res = invoke(["bundle", "create", "--synthetic-fixtures", "--out", tmp_path / "cli"])
    paths = api.write_synthetic_bundles(tmp_path / "api")
    assert res.output == "".join(f"[bundle] wrote {tmp_path / 'cli' / p.name} (ok)\n" for p in paths)
    same_files(tmp_path / "cli", tmp_path / "api")


# ---- analyses and exports ------------------------------------------------------------------------------------------------
def test_analyze_and_export_lists():
    out = invoke(["analyze", "--list"]).output
    assert all(f"  {name:<16} {desc}" in out for name, desc in api.analyses().items())
    out = invoke(["export", "--list"]).output
    assert all(f"  {name:<8} {desc}" in out for name, desc in api.exports().items())
    with pytest.raises(KeyError):
        api.analyze("no-such-analysis")
    with pytest.raises(KeyError):
        api.export("no-such-export")


def test_analyze_counts(project, tmp_path):
    data = project.parent / "data"
    args = ["--kinopt-xlsx", data / "kinopt_results.xlsx", "--tfopt-xlsx", data / "tfopt_results.xlsx"]
    res = CliRunner().invoke(cli.app, ["analyze", "counts", *map(str, args), "--out-dir", str(tmp_path / "cli")])
    assert res.exit_code == 0, res.output
    assert api.analyze("counts", [*args, "--out-dir", tmp_path / "api"]) == 0
    assert "per_gene_num_tfs_num_kinases.csv" in same_files(tmp_path / "cli", tmp_path / "api")


@pytest.fixture(scope="module")
def fitted_run():
    """The synthetic fit the other tests of the process share (log_fc_gaussian, a Laplace posterior)."""
    from tests.cov_analysis_helpers import run_mode, synthetic_run

    out, _conf = synthetic_run()
    with run_mode(out):
        yield out


def test_export_sbml_and_petab(fitted_run, tmp_path):
    invoke(["export", "sbml", "--run", fitted_run, "--out", tmp_path / "cli_sbml"])
    xml = api.export_sbml(fitted_run, tmp_path / "api_sbml")
    assert xml.name in same_files(tmp_path / "cli_sbml", tmp_path / "api_sbml")
    invoke(["export", "petab", "--run", fitted_run, "--out", tmp_path / "cli_petab"])
    ref = api.export_petab(fitted_run, tmp_path / "api_petab")
    assert "problem.yaml" in same_files(tmp_path / "cli_petab", tmp_path / "api_petab")
    assert ref == json.loads((tmp_path / "cli_petab" / "phoskintime_reference.json").read_text())


def test_compare(fitted_run, tmp_path):
    res = invoke(["compare", fitted_run, "--out", tmp_path / "cli.csv"])
    df = api.compare_runs([fitted_run])
    df.to_csv(tmp_path / "api.csv", index=False)
    assert (tmp_path / "cli.csv").read_bytes() == (tmp_path / "api.csv").read_bytes()
    with pd.option_context("display.max_colwidth", 60, "display.width", 200, "display.float_format", "{:.4g}".format):
        assert res.output.startswith(df.to_string(index=False) + "\n")


# ---- simulation -----------------------------------------------------------------------------------------------------------
GOLDEN = ROOT / "phoskintime" / "networkmodel" / "sim" / "golden" / "distributive.xml"


def test_simulate_run_and_show(tmp_path, fitted_run):
    opts = ["--preset", "knockout", "--target", "MAPK1", "--times", "0,10,60"]
    invoke(["simulate", "run", "--model", GOLDEN, *opts, "--out", tmp_path / "cli.pke.zip",
            "--write-spec", tmp_path / "cli.json"])
    result = api.simulate(GOLDEN, preset="knockout", target="MAPK1", times=[0.0, 10.0, 60.0],
                          out=tmp_path / "api.pke.zip")
    api.write_experiments(api.experiment_preset("knockout", GOLDEN, target="MAPK1", times=[0.0, 10.0, 60.0]),
                          tmp_path / "api.json")
    assert (tmp_path / "cli.json").read_bytes() == (tmp_path / "api.json").read_bytes()
    cli_b, api_b = (api.read_experiment_bundle(tmp_path / f"{w}.pke.zip") for w in ("cli", "api"))
    pd.testing.assert_frame_equal(cli_b["results"], api_b["results"])
    pd.testing.assert_frame_equal(api_b["results"], result.trajectories, check_dtype=False)
    keys = ("format", "lineage", "engine", "draws", "scenarios")
    assert {k: cli_b["manifest"][k] for k in keys} == {k: api_b["manifest"][k] for k in keys}
    # bands over the fitted run's Laplace draws (--draws is load_draws)
    args = ["--preset", "timecourse", "--times", "0,30", "--draws", fitted_run, "--n-draws", "8", "--seed", "1"]
    invoke(["simulate", "run", "--model", fitted_run, *args, "--out", tmp_path / "cli_bands.pke"])
    draws = api.load_draws(fitted_run, n=8, seed=1)
    api.simulate(fitted_run, preset="timecourse", times=[0.0, 30.0], draws=draws, out=tmp_path / "api_bands.pke")
    cli_b, api_b = (api.read_experiment_bundle(tmp_path / f"{w}_bands.pke") for w in ("cli", "api"))
    pd.testing.assert_frame_equal(cli_b["bands"], api_b["bands"])


def test_simulate_remove_edge_renormalise(tmp_path):
    """``remove_edge`` with and without ``renormalise`` (KNOWN_ISSUES V56): the command line reads it from the spec
    file, the library from the same experiments; the bundles agree, and their spec records the option."""
    from phoskintime.networkmodel import sim

    edge = {"kind": "remove_edge", "kinase": "MAPK1", "site": "EGFR_T_693"}
    spec = [{"format": sim.experiments.SPEC_FORMAT, "name": name, "times": [0.0, 10.0, 60.0],
             "perturbations": [{**edge, **extra}]}
            for name, extra in (("lost", {}), ("taken_over", {"renormalise": True}))]
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    invoke(["simulate", "run", "--model", GOLDEN, "--spec", tmp_path / "spec.json", "--out", tmp_path / "cli.pke.zip",
            "--write-spec", tmp_path / "cli.json"])
    experiments = api.read_experiments(tmp_path / "spec.json")
    assert [e.perturbations[0].renormalise for e in experiments] == [False, True]
    result = api.simulate(GOLDEN, experiments, out=tmp_path / "api.pke.zip")
    api.write_experiments(experiments, tmp_path / "api.json")
    assert (tmp_path / "cli.json").read_bytes() == (tmp_path / "api.json").read_bytes()
    cli_b, api_b = (api.read_experiment_bundle(tmp_path / f"{w}.pke.zip") for w in ("cli", "api"))
    pd.testing.assert_frame_equal(cli_b["results"], api_b["results"])
    pd.testing.assert_frame_equal(api_b["results"], result.trajectories, check_dtype=False)
    assert cli_b["experiments"] == api_b["experiments"] == experiments
    recorded = [e["perturbations"][0] for e in json.loads((tmp_path / "cli.json").read_text())]
    assert "renormalise" not in recorded[0] and recorded[1]["renormalise"] is True
    r = result.trajectories
    pick = lambda s: r[(r.scenario == s) & (r.variable == "X_EGFR_T_693") & (r.time > 0)]["value"].to_numpy()  # noqa: E731
    assert not np.allclose(pick("lost"), pick("taken_over"))


def test_simulate_show(tmp_path, capfd):
    api.simulate(GOLDEN, preset="timecourse", times=(0.0, 5.0), out=tmp_path / "x.pke.zip")
    capfd.readouterr()
    invoke(["simulate", "show", tmp_path / "x.pke.zip"])
    printed = json.loads(capfd.readouterr().out)  # the subprocess's stdout (the echoed command is the runner's)
    man = api.read_experiment_bundle(tmp_path / "x.pke.zip")["manifest"]
    assert printed == {k: man[k] for k in ("format", "created_utc", "lineage", "engine", "draws", "scenarios")}


def test_simulate_conformance(capfd):
    capfd.readouterr()
    invoke(["simulate", "conformance", "--runtimes", "roadrunner"])
    printed = capfd.readouterr().out
    table = api.conformance(["roadrunner"])
    assert printed == table.to_string(index=False) + "\n"
    assert not (table["ok"] == False).any()  # noqa: E712


# ---- the run ----------------------------------------------------------------------------------------------------------------
@E2E
def test_run(tmp_path):
    """``phoskintime run`` and ``api.run`` on the same synthetic inputs and settings fit the same θ̂."""
    from tests.cov_analysis_helpers import RUN_FLAGS
    from tests.synthetic_network import write_config, write_inputs

    p = write_inputs(tmp_path / "in")
    conf = write_config(tmp_path / "config.toml", n_starts=2)
    flags = [*RUN_FLAGS, "--posterior-method", "none", "--cores", "1", "--no-bundle",
             *[a for k, v in p.items() for a in (f"--{k.replace('_', '-')}", str(v))]]
    assert invoke(["run", "--conf", conf, *flags, "--output-dir", tmp_path / "cli"], ok=False).exit_code == 0
    out = api.run(conf, tmp_path / "api", flags, log=tmp_path / "api.log")
    assert out == (tmp_path / "api").resolve()
    for name in ("theta_hat.npy",):
        np.testing.assert_array_equal(np.load(tmp_path / "cli" / "model_spec" / name),
                                      np.load(tmp_path / "api" / "model_spec" / name))
    fit = [json.loads((tmp_path / w / "model_spec" / "fit.json").read_text()) for w in ("cli", "api")]
    assert {k: v for k, v in fit[0].items() if "time" not in k} == {k: v for k, v in fit[1].items() if "time" not in k}
