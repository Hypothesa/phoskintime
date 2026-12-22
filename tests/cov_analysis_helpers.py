"""Shared synthetic fit for the tests/test_cov_analysis_* files: one networkmodel run on the example inputs
(phoskintime.networkmodel.run.example, via tests.synthetic_network), made once per test process in a temporary folder.

The run is done in a subprocess (the runner); the rebuild and the post-run analyses are called in-process. Before the
rebuild, phoskintime.networkmodel.run.config is imported with the process's own (repository) configuration, whose model family is the
run's (distributive); only run settings (number of starts, prior file) differ, and those are read from the run's own
model_spec/.
"""
from __future__ import annotations

import atexit
import functools
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from tests.synthetic_network import ROOT, run_networkmodel

#: --fit-max-evaluations: on a CPU without AVX512 (GitHub's runners) both repeats of this fit reach sbmlsim's default
#: of 100 evaluations per parameter (3300) and stop with MaxEvaluations at the minimum's costs; with AVX512 they
#: converge after 151 and 205. numpy's exp and log differ in the last bit between the two (tests/golden/cpu.py), and
#: the fit's course turns on it. The helper alone raises the limit (owner decision 2026-12-21, PR #104's CI).
RUN_FLAGS = ["--seed", "3", "--observation-model", "log_fc_gaussian",
             "--prior-file", str(ROOT / "configs" / "priors_likelihood.toml"), "--posterior-method", "laplace",
             "--fit-max-evaluations", "20000"]


@functools.lru_cache(maxsize=1)
def synthetic_run() -> tuple[Path, Path]:
    """(run folder, its config.toml) of the shared synthetic fit with a Laplace posterior."""
    folder = Path(tempfile.mkdtemp(prefix="cov_analysis_run_"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    out, conf, rc = run_networkmodel(folder, flags=RUN_FLAGS, settings={"n_starts": 2, "laplace_draws": 20,
                                                                   "initial_condition_policy": '"data"'})
    assert rc == 0, (folder / "run.log").read_text()[-4000:]
    return out, conf


@contextmanager
def run_mode(run: Path):
    """Set the run's parameterisation mode and restore the process's previous mode afterwards."""
    import phoskintime.networkmodel.run.config  # noqa: F401  (loaded with the process's configuration before any analysis)
    from phoskintime.networkmodel.model import parameterisation as P

    previous = P._MODE
    P.set_mode_from_run(run)
    try:
        yield P
    finally:
        P._MODE = previous


@functools.lru_cache(maxsize=1)
def synthetic_problem():
    """The rebuilt problem of the shared run (do not leave its System's parameters changed: use ``at_theta_hat``)."""
    from phoskintime.networkmodel.fit.problem import load_problem

    out, _ = synthetic_run()
    with run_mode(out):
        return load_problem(out)


def at_theta_hat(problem) -> dict:
    """Set the problem's System to θ̂ and return the physical parameters."""
    from phoskintime.networkmodel.model.params import unpack_params

    params = unpack_params(problem.theta_hat[: problem.n_model], problem.slices)
    problem.sys.update(**params)
    return params


class SyncExecutor:
    """In-process stand-in for a pool executor (thread or process): every submitted task runs at once, in order."""

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        from concurrent.futures import Future

        fut = Future()
        try:
            fut.set_result(fn(*args))
        except Exception as exc:  # delivered through the future, as a pool does
            fut.set_exception(exc)
        return fut
