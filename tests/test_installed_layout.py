"""A5: the package works when installed as a wheel (no config.toml next to the code): the project root is the working
directory's, and a missing config.toml does not break the import of the command line."""
import pytest


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """config_loader as if it lived in site-packages, with an unrelated working directory."""
    from phoskintime import config_loader

    site = tmp_path / "site-packages"
    site.mkdir()
    monkeypatch.setattr(config_loader, "__file__", str(site / "phoskintime/config_loader.py"))
    work = tmp_path / "project"
    work.mkdir()
    monkeypatch.chdir(work)
    config_loader.load.cache_clear()
    yield config_loader, work
    config_loader.load.cache_clear()


def test_root_is_the_working_directory_with_a_config(installed):
    config_loader, work = installed
    (work / "config.toml").write_text("[paths]\ndata_dir = 'inputs'\n")
    sub = work / "sub"
    sub.mkdir()
    assert config_loader._project_root() == work
    assert config_loader.load("local", "paths")["_paths"] == {"data_dir": "inputs"}


def test_root_is_the_working_directory_without_a_config(installed):
    config_loader, work = installed
    assert config_loader._project_root() == work
    cfg = config_loader.load("local", "paths")
    assert cfg["_root"] == str(work) and cfg["_paths"] == {}


def test_the_clone_still_wins_over_the_working_directory(tmp_path, monkeypatch):
    """In a clone the config.toml next to the code is the project's, wherever the command runs from."""
    from phoskintime import config_loader

    monkeypatch.chdir(tmp_path)
    config_loader.load.cache_clear()
    root = config_loader._project_root()
    assert (root / "configs" / "config.toml").is_file() and root != tmp_path


def test_shipped_file_prefers_the_clone_then_the_installed_data(tmp_path, monkeypatch):
    import sysconfig

    from phoskintime import config_loader

    assert config_loader.shipped_file("priors_lognormal.toml").parent == config_loader._code_root() / "configs"
    site = tmp_path / "site-packages"
    site.mkdir()
    data = tmp_path / "venv"
    (data / "share" / "phoskintime").mkdir(parents=True)
    (data / "share" / "phoskintime" / "priors_lognormal.toml").write_text("x")
    monkeypatch.setattr(config_loader, "__file__", str(site / "phoskintime/config_loader.py"))
    monkeypatch.setattr(sysconfig, "get_path", lambda name, *a, **k: str(data))
    assert config_loader.shipped_file("priors_lognormal.toml") == data / "share" / "phoskintime" / "priors_lognormal.toml"
    with pytest.raises(FileNotFoundError, match="nothing.toml"):
        config_loader.shipped_file("nothing.toml")


def test_the_wheel_ships_the_default_files():
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    listed = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]["data-files"]["share/phoskintime"]
    assert {f"configs/{n}" for n in ("config.toml", "priors_lognormal.toml", "priors_likelihood.toml")} <= set(listed)
    assert all((root / f).is_file() for f in listed)


def test_validate_reads_the_given_config_from_any_folder(tmp_path):
    """validate_inputs sets the networkmodel config before importing the modules that read it: it works from a working
    directory without a config.toml."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    code = ("from phoskintime.networkmodel.run.api import validate_inputs; "
            f"r = validate_inputs({str(root / 'configs' / 'config.toml')!r}); print('REPORT', type(r).__name__)")
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=600,
                          env={**__import__("os").environ, "PYTHONPATH": str(root)})
    assert "networkmodel config not found" not in done.stderr, done.stderr[-800:]
    assert "REPORT ValidationReport" in done.stdout, done.stderr[-800:]
