"""T1.1 (owner DECISIONS_M2 item 3): optimizer coordinate of the positive model parameters, "softplus" (θ = softplus⁻¹(k),
default, bit-identical to before) or "log" (θ = ln k). Bounds, starts, priors (hyperparameter tail), parameter_status
and the profile grid map consistently through phoskintime.networkmodel.model.parameterisation."""
import numpy as np
import pytest


DEFAULTS = {"c_k": np.array([0.3, 1.0]), "A_i": np.ones(2), "B_i": np.full(2, 0.05), "C_i": np.full(2, 0.5),
            "D_i": np.full(2, 0.05), "Dp_i": np.full(3, 0.1), "E_i": np.ones(2), "tf_scale": 1.0}
BOUNDS = {"c_k": (1e-4, 11.0), "A_i": (2e-5, 8.0), "B_i": (1e-4, 0.6), "C_i": (3e-5, 65.0), "D_i": (1e-4, 9.2),
          "Dp_i": (1e-4, 9.2), "E_i": (1e-4, 9.2), "tf_scale": (0.5, 5.0)}


@pytest.fixture(autouse=True)
def _mode():
    import phoskintime.networkmodel.model.parameterisation as P

    yield P
    P.set_mode("softplus")


def test_modes_and_validation(_mode):
    P = _mode
    assert P.MODES == ("softplus", "log")
    P.set_mode("log")
    assert P.get_mode() == "log" and P.is_log()
    with pytest.raises(ValueError, match="parameterisation"):
        P.set_mode("logit")


def test_softplus_mode_is_the_previous_transform(_mode):
    def _np_softplus(x):  # the former BayesianInference helper (removed with the pseudo-likelihood posterior)
        x = np.asarray(x, dtype=np.float64)
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)

    def _np_softplus_inv(y):
        y = np.asarray(y, dtype=np.float64)
        return y + np.log(-np.expm1(-y))

    P = _mode
    P.set_mode("softplus")
    x = np.linspace(-9.0, 4.0, 50)
    np.testing.assert_array_equal(P.to_physical_np(x), _np_softplus(x))
    k = np.exp(np.linspace(-9.0, 2.0, 50))
    np.testing.assert_array_equal(P.to_raw_np(k), _np_softplus_inv(k))


def test_log_mode_layout_unpack_and_prior_tail(_mode):
    from phoskintime.networkmodel.model.params import init_raw_params, unpack_params

    P = _mode
    P.set_mode("log")
    th0, slices, xl, xu = init_raw_params(DEFAULTS, custom_bounds=BOUNDS)
    np.testing.assert_allclose(th0[slices["B_i"]], np.log(0.05), rtol=1e-15)
    np.testing.assert_allclose(xl[slices["C_i"]], np.log(3e-5), rtol=1e-15)
    np.testing.assert_allclose(xu[slices["tf_scale"]], np.log(5.0), rtol=1e-15)
    u = unpack_params(th0, slices)
    np.testing.assert_allclose(u["c_k"], [0.3, 1.0], rtol=1e-14)
    assert np.isclose(u["tf_scale"], 1.0, rtol=1e-14)
    np.testing.assert_allclose(u["Dp_i"], 0.1, rtol=1e-14)  # (the JAX unpack backend._unpack_theta_jax was removed)
    assert P.to_physical_np(np.log(np.array([2.0])))[0] == pytest.approx(2.0, rel=1e-15)


def test_log_mode_parameter_status_and_profile_grid(_mode):
    from phoskintime.networkmodel.model.params import init_raw_params
    from phoskintime.networkmodel.utils import parameter_status

    P = _mode
    P.set_mode("log")
    th0, slices, xl, xu = init_raw_params(DEFAULTS, custom_bounds=BOUNDS)
    names = [f"{g}[{i}]" for g, sl in slices.items() for i in range(sl.stop - sl.start)]
    st = parameter_status(names, th0, xl, xu, slices, None)
    np.testing.assert_allclose(st["value"].to_numpy(), np.exp(th0), rtol=1e-14)
    np.testing.assert_allclose(st["lower"].to_numpy(), np.exp(xl), rtol=1e-14)
    assert float(P.to_physical_np(np.asarray([np.log(3.0)]))[0]) == pytest.approx(3.0, rel=1e-15)
    assert float(P.to_raw_np(np.asarray([3.0]))[0]) == pytest.approx(np.log(3.0), rel=1e-15)
