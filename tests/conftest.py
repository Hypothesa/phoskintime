"""Shared pytest configuration."""


import pytest as _pytest_env_guard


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
    if changed and module is not None:
        importlib.reload(module)
