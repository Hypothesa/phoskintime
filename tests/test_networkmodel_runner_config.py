from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _write_network_config(path: Path, outdir: Path) -> None:
    path.write_text(
        f'''
[networkmodel]
kinase_net = "custom/kinase_network.csv"
tf_net = "custom/tf_network.csv"
ms = "custom/protein.csv"
rna = "custom/rna.csv"
kinopt = "custom/kinopt.xlsx"
tfopt = "custom/tfopt.xlsx"
output_dir = "{outdir.as_posix()}"
cores = 7
seed = 123
lambda_prior = 0.31
lambda_protein = 0.41
lambda_rna = 0.51
lambda_phospho = 0.61
normalize_fc_steady = true
initial_condition_policy = "model_defaults"
model = "sequential"
n_starts = 3
profile_likelihood = true
profile_indices = "1,2"
sensitivity_metric = "total_signal"

[networkmodel.timepoints]
protein = [0, 10, 20]
rna = [4, 14, 24]
phospho_protein = [0, 5, 15]

[networkmodel.solver]
absolute_tolerance = 1e-6
relative_tolerance = 1e-5
max_timesteps = 12345
''',
        encoding="utf-8",
    )


def test_importing_runner_does_not_import_networkmodel_config_eagerly(monkeypatch):
    # the module is put back afterwards, in sys.modules and on its package: a second copy imported by later tests
    # would hold its own current config (issue #115) beside the copy the modules imported before use
    import phoskintime.networkmodel.run as run_pkg

    name = "phoskintime.networkmodel.run.config"
    if name in sys.modules:
        monkeypatch.setattr(run_pkg, "config", sys.modules[name])
    monkeypatch.delitem(sys.modules, name, raising=False)

    import phoskintime.networkmodel.run.runner as runner

    assert runner.parse_config_path(["--conf", "custom.toml"]) == Path("custom.toml")
    assert "phoskintime.networkmodel.run.config" not in sys.modules


def test_custom_conf_is_used_for_networkmodel_defaults(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from phoskintime.networkmodel.run import runner

    conf = tmp_path / "custom_config.toml"
    outdir = tmp_path / "configured-output"
    _write_network_config(conf, outdir)

    args, _ = runner.parse_runtime_args(["--conf", str(conf)])

    assert args.config_source == "custom"
    assert Path(args.resolved_config_path) == conf.resolve()
    # N37: relative paths of the config resolve against the config file's folder
    assert args.kinase_net == str(conf.resolve().parent / "custom" / "kinase_network.csv")
    assert args.tf_net == str(conf.resolve().parent / "custom" / "tf_network.csv")
    assert args.output_dir == str(outdir)
    assert args.cores == 7
    assert args.lambda_prior == pytest.approx(0.31)
    assert args.lambda_protein == pytest.approx(0.41)
    assert args.lambda_rna == pytest.approx(0.51)
    assert args.lambda_phospho == pytest.approx(0.61)
    assert args.model_code == 1
    assert args.time_points_protein.tolist() == [0.0, 10.0, 20.0]
    assert args.time_points_rna.tolist() == [4.0, 14.0, 24.0]
    assert args.time_points_phospho.tolist() == [0.0, 5.0, 15.0]
    assert args.raw_config.ode_abs_tol == pytest.approx(1e-6)
    assert args.raw_config.ode_rel_tol == pytest.approx(1e-5)
    assert args.raw_config.ode_max_steps == 12345


def test_cli_flags_override_custom_conf(tmp_path):
    pytest.importorskip("numpy")
    from phoskintime.networkmodel.run import runner

    conf = tmp_path / "custom_config.toml"
    configured_outdir = tmp_path / "configured-output"
    cli_outdir = tmp_path / "cli-output"
    _write_network_config(conf, configured_outdir)

    args, _ = runner.parse_runtime_args([
        "--conf", str(conf),
        "--output-dir", str(cli_outdir),
        "--lambda-rna", "9.5",
        "--cores", "2",
    ])

    assert args.output_dir == str(cli_outdir)
    assert args.lambda_rna == pytest.approx(9.5)
    assert args.cores == 2
    assert args.kinase_net == str(conf.resolve().parent / "custom" / "kinase_network.csv")


def test_default_config_is_used_when_conf_is_omitted():
    pytest.importorskip("numpy")
    from phoskintime.networkmodel.run import runner

    args, _ = runner.parse_runtime_args([])

    assert args.config_source == "default"
    assert Path(args.resolved_config_path) == runner.DEFAULT_CONFIG_PATH.resolve()
    assert args.conf is None


def test_networkmodel_initialization_writes_resolved_config_and_metadata(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("numba")
    from phoskintime.networkmodel.run import runner

    conf = tmp_path / "custom_config.toml"
    outdir = tmp_path / "configured-output"
    _write_network_config(conf, outdir)

    args, _ = runner.parse_runtime_args(["--conf", str(conf)])
    runner.initialize_run_contract(args)

    metadata = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
    assert (outdir / "config_resolved.yaml").is_file()
    assert metadata["supplied_config_path"] == str(conf)
    assert metadata["resolved_config_path"] == str(conf.resolve())
    assert metadata["config_source"] == "custom"
    assert metadata["effective_inputs"]["kinase_net"] == str(conf.resolve().parent / "custom" / "kinase_network.csv")
    assert metadata["effective_settings"]["lambda_rna"] == pytest.approx(0.51)
    assert metadata["effective_settings"]["time_points_protein"] == [0.0, 10.0, 20.0]


def test_removed_phospho_key_warns_and_is_ignored(tmp_path):
    """A1: the separate phospho input was never read; the key warns (FutureWarning) and is ignored."""
    from phoskintime.config_loader import load_config_toml

    conf = tmp_path / "c.toml"
    _write_network_config(conf, tmp_path / "out")
    conf.write_text(conf.read_text(encoding="utf-8").replace('rna = "custom/rna.csv"\n',
                                                               'rna = "custom/rna.csv"\nphospho = "x.csv"\n'),
                    encoding="utf-8")
    with pytest.warns(FutureWarning, match="phospho is not an input"):
        cfg = load_config_toml(conf)
    assert not hasattr(cfg, "phospho_data")


def test_registered_options_reach_the_runner_arguments(tmp_path):
    """A1: every registered option (phoskintime.networkmodel.run.options) is a config key and a command-line flag."""
    from phoskintime.networkmodel.run import runner
    from phoskintime.networkmodel.run.options import OPTIONS

    conf = tmp_path / "c.toml"
    _write_network_config(conf, tmp_path / "out")
    conf.write_text(conf.read_text(encoding="utf-8").replace("[networkmodel]\n",
                                                               '[networkmodel]\nmissing_alpha_policy = "row_mean"\n'),
                    encoding="utf-8")
    args, _ = runner.parse_runtime_args(["--conf", str(conf), "--tf-sign-source", "none"])
    for o in OPTIONS:
        assert hasattr(args, o.key), o.key
    assert args.missing_alpha_policy == "row_mean"
    assert args.tf_sign_source == "none"
    assert args.ck_prior_centre == "kinopt_beta"  # legacy default


def test_unknown_option_value_is_rejected(tmp_path):
    from phoskintime.config_loader import load_config_toml

    conf = tmp_path / "c.toml"
    _write_network_config(conf, tmp_path / "out")
    conf.write_text(conf.read_text(encoding="utf-8").replace("[networkmodel]\n",
                                                               '[networkmodel]\ntf_sign_source = "maybe"\n'),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="tf_sign_source"):
        load_config_toml(conf)
