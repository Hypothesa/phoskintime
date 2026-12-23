"""T1.2 (DECISIONS_M2 item 4; memo .mx/decisions/T1.2.md): pre-equilibration — all states at the steady state under
the pre-stimulus drive (held at its first knot) before t = 0. Option [networkmodel] initial_condition_policy =
"steady_state_all"; default "data" (unchanged).

Without JAX (PHASE_FINAL_ADD6/ADD7): the rest point is the SBML model's (phoskintime.networkmodel.sim.simulate_sbml.steady_state,
roadrunner's Newton solve accepted with PhosKinTime's residual, positivity and stability rule). The JAX Newton solve
phoskintime.common.initial_conditions.nonlinear_steady_state with implicit gradients, and steady_state_report, were removed, so
their tests (implicit gradient vs finite differences, the toy acceptance cases) are gone."""
from __future__ import annotations

import numpy as np
import pytest

from tests.small_systems import _make_sys, _random_params


@pytest.mark.parametrize("model_id", [0, 1, 2, 4], ids=["distributive", "sequential", "combinatorial", "saturation"])
def test_network_steady_state_is_a_rest_point_of_the_model(model_id):
    from phoskintime.common.initial_conditions import STEADY_STATE_TOL
    from phoskintime.networkmodel.sim.simulate_sbml import PARAM_KEYS, SbmlModel

    rng = np.random.default_rng(7 + model_id)
    sys = _make_sys(model_id, rng)  # the family's own forms (model.forms)
    idx = sys.idx
    idx.sites = [[f"S{j}" for j in range(int(n))] for n in idx.n_sites]
    idx.proxy_map = {}
    par = _random_params(sys, rng)
    par["tf_scale"] = 0.8
    for k in PARAM_KEYS:
        setattr(sys, k, np.atleast_1d(np.asarray(par[k], float)) if k != "tf_scale" else float(par[k]))
    sys.data_y0 = lambda: np.ones(idx.state_dim)
    sys.y0 = sys.data_y0
    sm = SbmlModel(sys, model_id)
    y = sm.steady_state(sys, t0=0.0, guess=np.ones(idx.state_dim), tol=STEADY_STATE_TOL)
    assert y is not None and np.all(np.isfinite(y))
    assert float(np.max(np.abs(sm.rates(sys, 0.0, y)))) <= 1e-8
    assert float(np.min(y)) >= -1e-8
    rep = sm.rest_report(sys, 0.0, y)
    assert rep["max_abs_rate"] <= 1e-8 and rep["min_state"] >= -1e-8 and rep["max_real_eigenvalue"] < 0.0


def test_config_key_and_default(monkeypatch):
    import importlib

    from tests.conftest import SESSION_CONFIG

    from phoskintime.config_loader import load_config_toml
    import phoskintime.networkmodel.run.config as nm_config

    # the module as the session config gives it, whatever an earlier test of this process loaded into it: a
    # module-scoped fixture that called api.problem ran before the per-test guard saved the environment, so the
    # variable itself may still name that fixture's config
    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", SESSION_CONFIG)
    nm_config = importlib.reload(nm_config)
    cfg = load_config_toml("configs/config.toml")
    assert cfg.initial_condition_policy == "per_layer" and cfg.steady_state_tol == 1e-8  # N18 (2026-12-21)
    assert nm_config.INITIAL_CONDITION_POLICY == "per_layer"


def test_config_rejects_an_unknown_policy(tmp_path):
    from pathlib import Path

    from phoskintime.config_loader import load_config_toml

    text = Path("configs/config.toml").read_text()
    bad = text.replace('initial_condition_policy = "per_layer"', 'initial_condition_policy = "pre"', 1)
    assert bad != text
    (tmp_path / "c.toml").write_text(bad)
    with pytest.raises(ValueError, match="initial_condition_policy"):
        load_config_toml(tmp_path / "c.toml")


def test_system_y0_follows_the_policy():
    from phoskintime.networkmodel.model.network import System

    class Stub:
        idx = None
        ic_policy = "data"
        custom_y0 = np.array([1.0, 2.0])

    np.testing.assert_array_equal(System.y0(Stub()), [1.0, 2.0])
    called = {}
    stub = Stub()
    stub.ic_policy = "steady_state_all"
    stub.data_y0 = lambda: np.array([1.0, 2.0])
    stub.steady_state_y0 = lambda: called.setdefault("y", np.array([3.0, 4.0]))
    np.testing.assert_array_equal(System.y0(stub), [3.0, 4.0])
