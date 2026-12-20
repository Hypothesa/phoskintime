"""KNOWN_ISSUES V63: a seeded MCMC run (``uncertainty.posterior_zeus.run_mcmc``) is reproducible.

The same seed twice gives the same chains, bit for bit (``np.array_equal``), on a small synthetic network
(``tests/synthetic_network.py``; the run's real objective in roadrunner), with both of zeus's move sets, whatever
state numpy's and Python's global streams are in; a run leaves those streams as it found them. Short chains: the point is the random streams, not the posterior.
"""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.uncertainty import posterior_zeus as pz


def _settings(**kw) -> dict:
    from phoskintime.networkmodel.run.sections import MCMC

    s = {k: v.default for k, v in MCMC.items()}
    s.update(scope="network", min_steps=10, max_steps=30, checkpoint_every=10, walkers_per_dim=2, chains=2,
             max_hours=1.0, seed=11)
    s.update(kw)
    return s


def _run_folder(path, problem):
    """A run folder ``run_mcmc`` accepts for ``problem``: the problem in the per-process cache, the fit's recorded
    objective at θ̂, and a Laplace posterior without entries (the walkers start in a small ball at θ̂)."""
    path.mkdir(parents=True)
    pz._CACHE[str(path.resolve())] = problem
    (path / "optimization").mkdir()
    f_hat = float(problem.value(np.asarray(problem.theta_hat, float)))
    pd.DataFrame({"selected_best": [True], "final_objective": [f_hat]}).to_csv(
        path / "optimization" / "multistart_summary.csv", index=False)
    (path / "posterior").mkdir()
    (path / "posterior" / "posterior.json").write_text(json.dumps({"pids": [], "values": [], "covariance": []}))
    return path


def _chains(run, settings) -> list[np.ndarray]:
    pz.run_mcmc(run, settings)
    job = "network" if settings["scope"] == "network" else settings["proteins"][0]
    out = []
    for k in range(int(settings["chains"])):
        x, z = pz.read_chain(run / "mcmc" / job, k)
        out += [x, z]
    return out


def _twice(tmp_path, problem, settings):
    a = _chains(_run_folder(tmp_path / "a", problem), settings)
    # the global streams in another state between the runs: a run must not depend on them
    np.random.seed(12345)
    random.seed(54321)
    np.random.random(7)
    random.random()
    b = _chains(_run_folder(tmp_path / "b", problem), settings)
    return a, b


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    from phoskintime.networkmodel.run import api
    from tests.synthetic_network import ROOT, write_network, write_network_config

    tmp = tmp_path_factory.mktemp("mcmc_net")
    paths = write_network(tmp / "net", 4, seed=1, sites_per_protein=(1, 2))
    conf = write_network_config(tmp / "net", paths)
    prob = api.problem(conf, ["--observation-model", "log_fc_gaussian", "--prior-file",
                              str(ROOT / "configs" / "priors_likelihood.toml")], work_dir=tmp / "work")
    prob.theta_hat = np.asarray(prob.theta_start, float).copy()
    yield prob
    for k in list(pz._CACHE):
        pz._CACHE.pop(k, None)


def _protein(problem, **kw) -> dict:
    return _settings(scope="protein", proteins=[str(problem.idx.proteins[0])], **kw)


@pytest.mark.parametrize("moves", ["differential", "differential+global"])
def test_the_same_seed_gives_the_same_chains(tmp_path, synthetic, moves):
    a, b = _twice(tmp_path, synthetic, _protein(synthetic, moves=moves, max_steps=20))
    assert all(x.size for x in a)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)), "the chains of two runs with seed 11 differ"


def test_another_seed_gives_other_chains(tmp_path, synthetic):
    a = _chains(_run_folder(tmp_path / "a", synthetic), _protein(synthetic, seed=11, chains=1, max_steps=10))
    b = _chains(_run_folder(tmp_path / "b", synthetic), _protein(synthetic, seed=12, chains=1, max_steps=10))
    assert not np.array_equal(a[0], b[0])


def test_a_run_leaves_the_global_streams_alone(tmp_path, synthetic):
    np.random.seed(3)
    random.seed(4)
    before = (np.random.get_state()[1].copy(), random.getstate())
    _chains(_run_folder(tmp_path / "a", synthetic), _protein(synthetic, chains=1, max_steps=10))
    assert np.array_equal(np.random.get_state()[1], before[0]) and random.getstate() == before[1]
