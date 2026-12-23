"""KNOWN_ISSUES V65 (owner decision 2026-12-20): v0.7.x's steady-state method ``newton`` (roadrunner's steadyState,
which resets the model time to 0) is kept only to rebuild old runs.

- A finished run that did not record ``steady_state_method`` rebuilds with ``newton``, exactly as it ran (a real run of
  the synthetic example, its record edited to the old form, rebuilt with ``load_problem``).
- A new run cannot select it: the config key, the command-line flag (the runner itself, before any work) and the
  library (``sim.steady.SteadyStateOptions``, ``run.options.effective``) refuse it with a message that names the
  default ``simulation`` and ``simulation+newton``.
"""
from __future__ import annotations

from phoskintime.networkmodel.run.example import example_config_text
import argparse
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.cov_fit_helpers import isolated_runtime, make_project, run_main

ROOT = Path(__file__).resolve().parents[1]
#: the refusal names the method, the default and the other method
MESSAGE = r'"newton".*new run.*"simulation" \(the default\) or "simulation\+newton"'


def test_the_library_refuses_newton_for_a_new_run():
    from phoskintime.networkmodel.run.options import OptionError, effective
    from phoskintime.networkmodel.sim import steady as S

    assert "newton" not in S.METHODS and S.LEGACY_METHOD == "newton"
    with pytest.raises(ValueError, match=MESSAGE):
        S.SteadyStateOptions(method="newton")
    with pytest.raises(ValueError, match=MESSAGE):  # a System whose options were not a finished run's
        S.SteadyStateOptions.of(SimpleNamespace(steady_state_options={"steady_state_method": "newton"}))
    assert S.SteadyStateOptions(method="newton", finished_run=True).method == "newton"
    with pytest.raises(OptionError, match=MESSAGE):  # a live run's options (live_settings, the run's metadata)
        effective(argparse.Namespace(steady_state_method="newton"))
    assert effective(argparse.Namespace(steady_state_method="simulation+newton"))["steady_state_method"] == \
        "simulation+newton"


def test_the_config_key_refuses_newton(tmp_path):
    from phoskintime.config_loader import load_config_toml

    text = example_config_text()
    (tmp_path / "c.toml").write_text(text.replace('initial_condition_policy = "per_layer"', 'initial_condition_policy = '
                                                  '"per_layer"\nsteady_state_method = "newton"', 1), encoding="utf-8")
    with pytest.raises(ValueError, match=MESSAGE):
        load_config_toml(tmp_path / "c.toml")


def test_the_flag_refuses_newton(capsys):
    from phoskintime.networkmodel.run.options import add_arguments

    p = argparse.ArgumentParser()
    add_arguments(p, {})
    assert p.parse_args(["--steady-state-method", "simulation+newton"]).steady_state_method == "simulation+newton"
    assert p.parse_args([]).steady_state_method == "simulation"
    with pytest.raises(SystemExit):
        p.parse_args(["--steady-state-method", "newton"])
    assert re.search(MESSAGE, capsys.readouterr().err)
    with pytest.raises(SystemExit):
        p.parse_args(["--steady-state-method", "nleq"])
    assert "must be one of ('simulation', 'simulation+newton')" in capsys.readouterr().err


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A real run of the synthetic example (one start, no posterior), then a refused run with the flag."""
    base = tmp_path_factory.mktemp("v65")
    with isolated_runtime():
        paths, conf = make_project(base, settings={}, n_starts=1)
        out = run_main(paths, conf, base / "out")
        refused = base / "refused"
        with pytest.raises(SystemExit):
            run_main(paths, conf, refused, "--steady-state-method", "newton")
    return {"out": out, "refused": refused}


def test_a_new_run_with_the_flag_is_refused_before_any_work(finished):
    assert not finished["refused"].exists()


def _rebuilt(run_dir: Path):
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.model import parameterisation
    from phoskintime.networkmodel.sim.steady import SteadyStateOptions

    with isolated_runtime():
        parameterisation.set_mode_from_run(run_dir)
        problem = load_problem(run_dir)  # check=True: the objective at θ̂ against fit.json
        return dict(problem.sys.steady_state_options), SteadyStateOptions.of(problem.sys)


def test_a_new_run_records_and_rebuilds_with_simulation(finished):
    meta = json.loads((finished["out"] / "metadata.json").read_text())
    assert meta["effective_settings"]["options"]["steady_state_method"] == "simulation"
    given, opts = _rebuilt(finished["out"])
    assert opts.method == "simulation" and not opts.finished_run and given["finished_run"] is False


def test_an_old_run_without_the_key_rebuilds_with_newton(finished, tmp_path):
    old = tmp_path / "old"
    shutil.copytree(finished["out"], old, ignore=shutil.ignore_patterns("*.zip", "plots"))
    # the recorded settings a rebuild reads (model_spec/spec.json; metadata.json holds the same), as a run before V57
    for path, at in ((old / "model_spec" / "spec.json", ("settings", "options")),
                     (old / "metadata.json", ("effective_settings", "options"))):
        rec = json.loads(path.read_text())
        opts = rec[at[0]][at[1]]
        for key in ("steady_state_method", "steady_state_max_time", "steady_state_wall_time"):
            opts.pop(key)
        path.write_text(json.dumps(rec, indent=1))
    given, opts = _rebuilt(old)
    assert given["steady_state_method"] == "newton" and given["finished_run"] is True
    assert opts.method == "newton" and opts.finished_run
