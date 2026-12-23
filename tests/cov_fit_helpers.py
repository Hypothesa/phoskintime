"""Helpers of the tests/test_cov_fit_*.py files: in-process runs of the runner on the synthetic example inputs
(phoskintime.networkmodel.run.example), isolated from the rest of the test session.

``phoskintime.networkmodel.run.config`` reads PHOSKINTIME_NETWORKMODEL_CONFIG once per import and the runner reloads it for its own
config. ``isolated_runtime`` first imports the runtime modules under the repository's config.toml (so that no module
binds a constant of a temporary config) and afterwards restores the environment, the config module, the
parameterisation mode, the log redirections and numpy's global random state.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from phoskintime.networkmodel.run.example import write_inputs
from tests.synthetic_network import write_config

SESSION_CONFIG = os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"]  # tests/conftest.py: the example's grids

ROOT = Path(__file__).resolve().parents[1]
_RUNTIME = ("phoskintime.networkmodel.run.config", "phoskintime.networkmodel.utils", "phoskintime.networkmodel.data.io", "phoskintime.networkmodel.model.params",
            "phoskintime.networkmodel.model.network", "phoskintime.networkmodel.sim.trajectory", "phoskintime.networkmodel.fit.posterior_objective", "phoskintime.networkmodel.fit.problem",
            "phoskintime.networkmodel.run.export", "phoskintime.networkmodel.uncertainty.sensitivity", "phoskintime.networkmodel.run.runner")


@contextlib.contextmanager
def isolated_runtime():  # noqa: D401
    """Run code that selects its own networkmodel config; restore the process state afterwards."""
    from phoskintime.config import logconf
    from phoskintime.networkmodel.model import parameterisation

    saved = dict(os.environ)
    argv, cwd = list(sys.argv), os.getcwd()
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = SESSION_CONFIG
    for name in _RUNTIME:
        importlib.import_module(name)
    mode = parameterisation.get_mode()
    redirects = dict(logconf._LOG_DIR_REDIRECTS)
    rng = np.random.get_state()
    try:
        yield
    finally:
        sys.argv[:] = argv
        os.chdir(cwd)
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = SESSION_CONFIG
        importlib.reload(sys.modules["phoskintime.networkmodel.run.config"])
        os.environ.clear()
        os.environ.update(saved)
        parameterisation.set_mode(mode)
        logconf._LOG_DIR_REDIRECTS.clear()
        logconf._LOG_DIR_REDIRECTS.update(redirects)
        np.random.set_state(rng)
        zeus_module = sys.modules.get("phoskintime.networkmodel.uncertainty.posterior_zeus")
        if zeus_module is not None:
            zeus_module._CACHE.clear()


def small_walk():
    """The profile walk's settings, cut to a few refits (the walk's rules are unchanged)."""
    from phoskintime.networkmodel.uncertainty import profile_walk

    return functools.partial(profile_walk.WalkSettings, max_points=2, max_nfev=25, tolerance=1e-5)


def make_project(folder: Path, *, settings: dict, priors: str | Path = "priors_lognormal.toml", n_starts: int = 2,
                 profile: bool = False, profile_indices: str = "0"):
    """Synthetic inputs and a config with small run settings; returns (paths, config path)."""
    folder = Path(folder)
    paths = write_inputs(folder / "in")
    all_settings = {"output_dir": f'"{(folder / "default_results").as_posix()}"', **settings}
    conf = write_config(folder / "config.toml", n_starts=n_starts, profile=profile, profile_indices=profile_indices,
                        settings=all_settings)
    priors = Path(priors) if Path(priors).is_absolute() else ROOT / "configs" / priors
    text = conf.read_text(encoding="utf-8").replace((ROOT / "configs" / "priors_lognormal.toml").as_posix(), priors.as_posix())
    conf.write_text(text, encoding="utf-8")
    return paths, conf


def runner_argv(paths: dict, conf: Path, out: Path, *flags) -> list[str]:
    return ["phoskintime.networkmodel.run.runner", "--conf", str(conf), "--kinase-net", str(paths["kinase_net"]),
            "--tf-net", str(paths["tf_net"]), "--ms", str(paths["ms"]), "--rna", str(paths["rna"]),
            "--kinopt", str(paths["kinopt"]), "--tfopt", str(paths["tfopt"]), "--output-dir", str(out),
            "--cores", "1", "--seed", "3", *map(str, flags)]


def run_main(paths, conf, out, *flags):
    """``phoskintime.networkmodel.run.runner.main`` in this process (inside ``isolated_runtime``)."""
    from phoskintime.networkmodel.run import runner

    sys.argv[:] = runner_argv(paths, conf, out, *flags)
    runner.main()
    return Path(out)
