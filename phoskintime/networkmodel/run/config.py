"""The networkmodel settings of one config.toml, as a `RunConfig`, and the run's current one.

`RunConfig.from_path` reads a config with `phoskintime.config_loader.load_config_toml` and computes the settings every
module reads (input paths, time grids, the model code, the solver tolerances, the optimisation, regularisation,
inference and sensitivity options); each is commented where it is computed, in `_settings`.

The module's names (``ODE_REL_TOL``, ``MODEL``, ...) are the *current* config's (issue #115): they are looked up when
they are read, not copied at import. The current config is the one `use` selected, else the file named by
``$PHOSKINTIME_NETWORKMODEL_CONFIG`` (default ``configs/config.toml``, else ``config.toml``, in the working
directory), read on first use; ``FileNotFoundError`` if it does not exist. ``importlib.reload`` of this module forgets
the current config, so the next read takes the variable again (as before #115).

Code that holds a fitted System or a Problem reads that object's own config with `of` (the config it was built with,
``run_config``), so two problems of one process each solve with their own settings. The class is in
`phoskintime.networkmodel.run.run_config`, which a reload of this module leaves alone.
"""
import os
from pathlib import Path

from phoskintime.config_loader import find_config
from phoskintime.networkmodel.run.run_config import NAMES, RunConfig, _as_bool  # noqa: F401 (the module's names)

CONFIG_ENV_VAR = "PHOSKINTIME_NETWORKMODEL_CONFIG"


def default_path() -> str:
    """The file a process reads without `use`: ``$PHOSKINTIME_NETWORKMODEL_CONFIG``, else ``configs/config.toml`` or
    ``config.toml`` in the working directory."""
    return os.environ.get(CONFIG_ENV_VAR) or str(find_config(Path()) or "config.toml")


_CURRENT = None


def selected():
    """The current config if one is selected or loaded already, else None (reads no file)."""
    return _CURRENT


def current() -> RunConfig:
    """The current config: the one `use` selected, else `default_path` (read once, on first use)."""
    global _CURRENT
    if _CURRENT is None:
        _CURRENT = RunConfig.from_path(default_path())
    return _CURRENT


def use(config) -> RunConfig:
    """Make ``config`` (a RunConfig or a path) the current one, without touching the environment; returns it."""
    global _CURRENT
    _CURRENT = config if isinstance(config, RunConfig) else RunConfig.from_path(config)
    return _CURRENT


def of(obj=None) -> RunConfig:
    """The config ``obj`` was built with (its ``run_config``, or its System's), else the current one."""
    for holder in (obj, getattr(obj, "sys", None)):
        rc = getattr(holder, "run_config", None)
        if isinstance(rc, RunConfig):
            return rc
    return current()


def __getattr__(name):
    """The current config's setting ``name`` (PEP 562), and its ``cfg`` and ``CONFIG_PATH``."""
    if name in NAMES:
        return getattr(current(), name)
    if name == "cfg":
        return current().cfg
    if name == "CONFIG_PATH":
        return current().path
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
