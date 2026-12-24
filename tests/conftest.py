"""Shared pytest configuration."""

import os as _os
import tempfile as _tempfile
from pathlib import Path as _Path

import pytest as _pytest_env_guard


def _session_config() -> str:
    """The test session's default networkmodel config: the shipped config.toml with the example's time grids.

    The shipped config has empty grids (PhosKinTime ships no data); the synthetic inputs of
    ``phoskintime.networkmodel.run.example`` use PROTEIN_TIMES and RNA_TIMES, which the shipped config held up to
    v0.7.3, so every value a test reads is the one it read before. It lives in a temporary folder, so the module
    logs and outputs of an import (output_dir = "results", relative to the config's folder) never land in the
    repository.
    """
    from phoskintime.networkmodel.run.example import example_config_text

    folder = _Path(_tempfile.mkdtemp(prefix="phoskintime-tests-config-"))
    path = folder / "config.toml"
    path.write_text(example_config_text(), encoding="utf-8")
    return str(path)


SESSION_CONFIG = _os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG") or _os.environ.setdefault(
    "PHOSKINTIME_NETWORKMODEL_CONFIG", _session_config())


@_pytest_env_guard.fixture(autouse=True)
def _restore_phoskintime_env():
    """Restore PHOSKINTIME_* environment variables after every test: the runners export the selected config path
    (PHOSKINTIME_NETWORKMODEL_CONFIG, PHOSKINTIME_ODE_CONFIG), which otherwise leaks into later imports.

    phoskintime.networkmodel.run.config reads its config (the ODE tolerances among it) when it is imported or
    reloaded; a test that selected another config left those values for every later test of the process. When the
    selected config changed, the module is reloaded from the restored one, so a test does not depend on which tests
    ran before it in its process (pytest-xdist workers run other sequences than a serial run)."""
    import importlib
    import os
    import sys

    key = "PHOSKINTIME_NETWORKMODEL_CONFIG"
    saved = {k: v for k, v in os.environ.items() if k.startswith("PHOSKINTIME_")}
    yield
    changed = os.environ.get(key) != saved.get(key)
    for k in [k for k in os.environ if k.startswith("PHOSKINTIME_")]:
        if k not in saved:
            del os.environ[k]
    os.environ.update(saved)
    module = sys.modules.get("phoskintime.networkmodel.run.config")
    # also when another config than the restored one is selected: api.problem and api.validate_inputs select theirs
    # in the process (run.config.use) without the variable (issue #115). A Problem keeps its own (``run_config``),
    # so forgetting the selection here changes nothing for a module-scoped fixture's Problem.
    rc = module.selected() if module is not None and hasattr(module, "selected") else None
    held = None if rc is None else rc.path
    stale = held is not None and os.environ.get(key) and os.path.abspath(str(held)) != os.path.abspath(os.environ[key])
    if module is not None and (changed or stale):
        importlib.reload(module)
