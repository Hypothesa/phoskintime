"""api.problem: the estimation problem of a config, built in this process without fitting (the tutorials' entry to the
model and the objective).

- on the synthetic example project: the θ layout is complete (names, bounds, start of one length), the objective at
  the start is finite and equals its data term plus its prior term, and the System's SBML model holds the built-in
  distributive reactions;
- ``--mechanism`` with another PTM type puts that file's reactions into the SBML model (and changes the objective);
- a config with network preprocessing is refused.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phoskintime.networkmodel.run import api

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "models" / "examples" / "acetylation_mm.toml"


@pytest.fixture(scope="module")
def conf(tmp_path_factory):
    return api.write_example(tmp_path_factory.mktemp("example") / "project", n_starts=2, cores=1)


def test_problem_of_the_example_project(conf, tmp_path):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    prob = api.problem(conf, work_dir=tmp_path / "work")
    n = len(prob.theta_start)
    assert n == len(prob.lower) == len(prob.upper) == len(prob.parameter_names) == len(prob.fixed_mask)
    assert prob.finalized and np.all(prob.lower <= prob.theta_start) and np.all(prob.theta_start <= prob.upper)
    t = prob.terms(prob.theta_start)
    assert np.isfinite(t["objective"])
    assert t["objective"] == pytest.approx(t["data_term"] + t["prior_term"], rel=1e-12)
    assert prob.sys.mechanism.name == "distributive"
    sbml = model_of(prob.sys).sbml
    assert "rx_dephosphorylation_" in sbml and "rx_deacetylation_" not in sbml
    assert (tmp_path / "work" / "priors_resolved.csv").is_file()

    other = api.problem(conf, ["--mechanism", EXAMPLE], work_dir=tmp_path / "work2")
    assert other.sys.mechanism.name == "acetylation_mm"
    assert "rx_deacetylation_" in model_of(other.sys).sbml
    assert other.value(other.theta_start) != pytest.approx(t["objective"], rel=1e-9)


def test_network_preprocessing_is_refused(conf, tmp_path):
    with pytest.raises(ValueError, match="load_problem"):
        api.problem(conf, ["--enable-network-preprocessing"], work_dir=tmp_path)
