"""N17 (owner decision: PCHIP): the kinase drive is monotone cubic Hermite (Fritsch–Carlson), identical to scipy's
PchipInterpolator, homogeneous in K, positive for positive data; the model (the run's SBML model, dy/dt from roadrunner;
the JAX right-hand side was removed, PHASE_FINAL_ADD6) and the export use the same function."""
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.interpolate import PchipInterpolator

GRID = np.array([0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0])


def _K(seed=0):
    rng = np.random.default_rng(seed)
    K = rng.uniform(0.2, 3.0, (4, GRID.size))
    K[1] = np.linspace(1.0, 2.0, GRID.size)  # monotone
    K[2, 4:8] = 1.5  # flat stretch
    return K


def test_matches_scipy_pchip_and_is_homogeneous():
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    K = _K()
    t = np.unique(np.concatenate([np.linspace(0.0, 960.0, 5001), GRID]))
    got = KinaseDrive(GRID, K).evaluate_many(t)
    ref = PchipInterpolator(GRID, K, axis=1)(t)
    assert np.max(np.abs(got - ref)) <= 1e-12 * np.max(np.abs(ref))
    for c in (0.01, 2.7, 150.0):
        np.testing.assert_allclose(KinaseDrive(GRID, c * K).evaluate_many(t), c * got, rtol=1e-12, atol=0)


def test_positive_data_give_positive_drive_and_hold_after_last_knot():
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    K = _K(3)
    drv = KinaseDrive(GRID, K)
    t = np.linspace(0.0, 960.0, 20001)
    assert drv.evaluate_many(t).min() > 0.0
    np.testing.assert_array_equal(drv.evaluate(5000.0), K[:, -1])


class _OneSite(SimpleNamespace):
    def data_y0(self):
        return np.array([0.0, 1.0, 0.0])

    def y0(self):
        return self.data_y0()


def test_model_rhs_uses_the_pchip_drive():
    from phoskintime.networkmodel.sim.simulate_sbml import SbmlModel

    K = _K(1)
    ref = PchipInterpolator(GRID, K, axis=1)
    kinases = [f"K{i}" for i in range(K.shape[0])]
    for j in range(K.shape[0]):
        W = np.zeros((1, K.shape[0]))
        W[0, j] = 1.0
        idx = SimpleNamespace(N=1, proteins=["P"], kinases=kinases, sites=[["S_1"]], p2i={"P": 0},
                              k2i={k: i for i, k in enumerate(kinases)}, total_sites=1, offset_y=np.array([0]),
                              offset_s=np.array([0]), n_sites=np.array([1], dtype=np.int32),
                              n_states=np.array([2], dtype=np.int32), state_dim=3, proxy_map={})
        sysn = _OneSite(idx=idx, W_global=sp.csr_matrix(W), tf_mat=sp.csr_matrix(np.zeros((1, 1))),
                        tf_deg=np.ones(1), kin=SimpleNamespace(grid=GRID, Kmat=K), c_k=np.ones(K.shape[0]),
                        tf_scale=1.0, **{k: np.zeros(1) for k in ("A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i")})
        model = SbmlModel(sysn, 0)
        y = np.asarray([0.0, 1.0, 0.0])  # dy[site] = S * P = K_j(t)
        for t in (0.6, 3.0, 45.0, 700.0):
            np.testing.assert_allclose(model.rates(sysn, t, y)[2], ref(t)[j], rtol=1e-12)


def test_export_uses_the_same_drive():
    import phoskintime.networkmodel.run.export as ex

    src = inspect.getsource(ex.export_kinase_activities)
    assert "interp1d" not in src and "KinaseDrive" in src


def test_baseline_extrapolation_decays_to_one_and_hold_is_default():
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    K = _K(2)
    hold = KinaseDrive(GRID, K, extrapolation="hold", tau=60.0)
    base = KinaseDrive(GRID, K, extrapolation="baseline", tau=60.0)
    np.testing.assert_array_equal(hold.evaluate(2000.0), K[:, -1])
    t = 960.0 + 60.0
    np.testing.assert_allclose(base.evaluate(t), 1.0 + (K[:, -1] - 1.0) * np.exp(-1.0), rtol=1e-14)
    np.testing.assert_allclose(base.evaluate(960.0), K[:, -1], rtol=1e-14)  # continuous at the last knot
    inner = np.linspace(0, 960, 501)
    np.testing.assert_array_equal(base.evaluate_many(inner), hold.evaluate_many(inner))
    with pytest.raises(ValueError):
        KinaseDrive(GRID, K, extrapolation="linear", tau=1.0)


def test_simulation_past_last_knot_warns(caplog):
    import logging

    from phoskintime.networkmodel.sim.trajectory import _warn_past_last_knot

    sysn = SimpleNamespace(kin=SimpleNamespace(grid=GRID))
    with caplog.at_level(logging.WARNING, logger="phoskintime.networkmodel.sim.trajectory"):
        _warn_past_last_knot(sysn, np.array([0.0, 2000.0]))
    assert "drive_extrapolation" in caplog.text
