"""Issue #115: the run's config is an object, not a side effect of the environment.

- a RunConfig gives every setting the module gives, with the same values;
- `api.problem` and `api.validate_inputs` leave the process environment as it was;
- two problems of one process, from configs with other tolerances, each solve with their own (`run.config.of`);
- a reload of `run.config` forgets the current config but not a Problem's;
- a RunConfig survives pickling (a System sent to a worker);
- `single_threaded_children` caps the children's threads and restores the environment.
"""
from __future__ import annotations

import importlib
import os
import pickle
import re

import pytest

from phoskintime.networkmodel.run import api
from phoskintime.networkmodel.run import config as run_config


@pytest.fixture(autouse=True)
def _live_modules():
    """The modules as sys.modules holds them now: an earlier test of the same worker may have dropped and
    re-imported them, and a module object taken at import time is then a stale copy."""
    global run_config, api
    run_config = importlib.import_module("phoskintime.networkmodel.run.config")
    api = importlib.import_module("phoskintime.networkmodel.run.api")
    yield


@pytest.fixture(scope="module")
def two_configs(tmp_path_factory):
    """The example project twice: as written, and with relative and absolute tolerance 1e-6 instead of 1e-8."""
    root = tmp_path_factory.mktemp("two")
    a = api.write_example(root / "a", n_starts=2, cores=1)
    b = api.write_example(root / "b", n_starts=2, cores=1)
    text = b.read_text(encoding="utf-8")
    text, n = re.subn(r"(?m)^(absolute_tolerance|relative_tolerance)\s*=.*$", r"\1 = 1e-6", text)
    assert n == 2
    b.write_text(text, encoding="utf-8")
    return a, b


def test_a_run_config_has_every_setting_of_the_module():
    rc = run_config.current()
    for name in run_config.NAMES:
        assert getattr(run_config, name) is getattr(rc, name)
    with pytest.raises(AttributeError):
        rc.MODEL = 3
    with pytest.raises(AttributeError):
        run_config.NO_SUCH_SETTING  # noqa: B018


def test_the_api_leaves_the_environment_alone(two_configs, tmp_path):
    a, _ = two_configs
    before = dict(os.environ)
    assert api.validate_inputs(a).ok
    api.problem(a, work_dir=tmp_path / "w")
    assert dict(os.environ) == before


def test_two_problems_solve_with_their_own_tolerances(two_configs, tmp_path):
    a, b = two_configs
    pa = api.problem(a, work_dir=tmp_path / "a")
    pb = api.problem(b, work_dir=tmp_path / "b")
    assert run_config.current().ODE_REL_TOL == 1e-6  # the last one selected
    assert run_config.of(pa).ODE_REL_TOL == 1e-8 and run_config.of(pb).ODE_REL_TOL == 1e-6
    oa, ob = pa.numpy_objective(), pb.numpy_objective()
    assert (oa.tol["rtol"], oa.tol["atol"]) == (1e-8, 1e-8) and (ob.tol["rtol"], ob.tol["atol"]) == (1e-6, 1e-6)
    from phoskintime.networkmodel.sim.trajectory import solver_settings

    assert solver_settings(pa.sys)["rtol"] == 1e-8 and solver_settings(pb.sys)["rtol"] == 1e-6


def test_a_reload_keeps_a_problems_config(two_configs, tmp_path):
    a, _ = two_configs
    pa = api.problem(a, work_dir=tmp_path / "a")
    held = run_config.of(pa)
    importlib.reload(run_config)
    assert run_config.selected() is None
    assert run_config.of(pa) is held


def test_a_run_config_survives_pickling():
    rc = run_config.current()
    back = pickle.loads(pickle.dumps(rc))
    assert isinstance(back, run_config.RunConfig) and back.path == rc.path
    assert all(_same(getattr(back, n), getattr(rc, n)) for n in run_config.NAMES)


def test_pools_get_one_thread_and_the_environment_is_restored(monkeypatch):
    from phoskintime.common.workers import THREAD_VARS, single_threaded_children

    for v in THREAD_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")  # the user's own setting is kept
    before = dict(os.environ)
    with single_threaded_children():
        assert os.environ["OMP_NUM_THREADS"] == "4"
        assert all(os.environ[v] == "1" for v in THREAD_VARS if v != "OMP_NUM_THREADS")
    assert dict(os.environ) == before


def _same(x, y):
    import numpy as np

    if isinstance(x, np.ndarray):
        return np.array_equal(x, y)
    return x == y
