"""Owner decision 2026-12-03: profiles and similar parallel work use the machine's cores by default."""
from sbmlsim.fit.runner import resolve_n_cores


def test_profiles_default_to_the_machines_cores():
    import inspect

    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import resolve_cores, run_profiles

    assert inspect.signature(run_profiles).parameters["cores"].default is None
    assert resolve_cores(None) == resolve_n_cores(None)  # all available cores but one
    assert resolve_cores(0) == resolve_n_cores(None)
    assert resolve_cores(1) == 1


def test_the_apps_default_cores_follow_the_machine():
    from phoskintime.networkmodel.app.backend import settings_schema

    cores = next(o for o in settings_schema() if o["key"] == "cores")
    assert cores["default"] == 0 and cores["low"] == 0  # 0: all available cores but one


def test_the_shipped_config_scales_the_run_to_the_machine():
    import tomllib
    from pathlib import Path

    from phoskintime.networkmodel.run import runner

    root = Path(__file__).resolve().parents[1]
    assert tomllib.loads((root / "configs" / "config.toml").read_text(encoding="utf-8"))["networkmodel"]["cores"] == 0
    args, _ = runner.parse_runtime_args(["--conf", str(root / "configs" / "config.toml")])
    assert args.cores == resolve_n_cores(None)
    args, _ = runner.parse_runtime_args(["--conf", str(root / "configs" / "config.toml"), "--cores", "1"])
    assert args.cores == 1
