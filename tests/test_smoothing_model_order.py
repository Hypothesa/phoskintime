"""A fitted weight-smoothing λ acts on a System's SBML model however early the model was built.

The runner reads the model's conservation laws before the first parameter update, and ``sim.simulate_sbml.model_of``
keeps that model on the System. Its plan used to carry λ only once ``System.update`` had set it, so in the run a
fitted λ had no effect and the rebuild (which compiles after its first update) disagreed with the recorded fit
(``tests/standards/test_sbml_gate1_runs.py`` [weight_smoothing_estimate]: 1.8e-6 relative at λ ≈ 1e-6).
"""
from __future__ import annotations

import math

import numpy as np

SMOOTHING = ["--weight-smoothing-estimate", "true", "--weight-smoothing-kin", "0.3", "--weight-smoothing-tf", "0.2"]


def _problem(root):
    from phoskintime.networkmodel.run import api

    conf = api.write_example(root / "project", n_starts=2, cores=1)
    return api.problem(conf, SMOOTHING, work_dir=root / "work")


def test_a_model_built_before_the_first_update_follows_the_fitted_lambda(tmp_path):
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    early = _problem(tmp_path / "early")
    names = list(early.parameter_names)
    assert {"lambda_kin", "lambda_tf"} <= set(names)
    sys_obj = early.numpy_objective().sys
    assert getattr(sys_obj, "smoothing_targets", None) is not None
    sys_obj._sbml_model = None
    model_of(sys_obj)  # built before any update, as the runner does

    theta = np.asarray(early.theta_start, float).copy()
    at = {}
    for lam in (1e-6, 0.5):
        for n in ("lambda_kin", "lambda_tf"):
            theta[names.index(n)] = math.log(lam)
        at[lam] = early.value(theta)

    late = _problem(tmp_path / "late")  # its model is built after the update with λ = 0.5
    assert math.isclose(at[0.5], late.value(theta), rel_tol=1e-12, abs_tol=0.0), (at[0.5], late.value(theta))
    assert abs(at[0.5] - at[1e-6]) > 1e-6 * abs(at[1e-6])  # λ acts on the early model
