"""N8: pin the meaning of E_i, Dp_i and D_i in the networkmodel's SBML model (distributive, one protein, one site;
dy/dt from roadrunner, phoskintime.networkmodel.sim.simulate_sbml; the JAX right-hand side was removed, PHASE_FINAL_ADD6).
E_i returns the phospho form to P; Dp_i removes the phospho form only; D_i removes every state."""
from types import SimpleNamespace

import numpy as np
import pytest

RATES = ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i")


class _OneSite(SimpleNamespace):
    def data_y0(self):
        return np.ones(3)

    def y0(self):
        return self.data_y0()


@pytest.fixture(scope="module")
def one_site_rhs():
    import scipy.sparse as sp

    from phoskintime.networkmodel.sim.simulate_sbml import SbmlModel

    idx = SimpleNamespace(N=1, proteins=["P"], kinases=["K"], sites=[["S_1"]], p2i={"P": 0}, k2i={"K": 0},
                          total_sites=1, offset_y=np.array([0]), offset_s=np.array([0]),
                          n_sites=np.array([1], dtype=np.int32), n_states=np.array([2], dtype=np.int32), state_dim=3,
                          proxy_map={})
    sys = _OneSite(idx=idx, W_global=sp.csr_matrix(np.zeros((1, 1))), tf_mat=sp.csr_matrix(np.zeros((1, 1))),
                   tf_deg=np.ones(1), kin=SimpleNamespace(grid=np.array([0.0, 1.0]), Kmat=np.ones((1, 2))),
                   tf_scale=1.0, **{k: np.zeros(1) for k in RATES})
    model = SbmlModel(sys, 0)
    assert model.state_map == ["R_P", "P_P", "X_P_S_1"]  # R, P (unphosphorylated), X (phospho site)

    def f(**rates):
        for k in RATES:
            setattr(sys, k, np.asarray([rates.get(k, 0.0)], float))
        return model.rates(sys, 0.5, np.asarray([0.0, 2.0, 3.0]))

    return f


def test_E_returns_phospho_form_to_P(one_site_rhs):
    np.testing.assert_allclose(one_site_rhs(E_i=0.7), [0.0, 0.7 * 3.0, -0.7 * 3.0], atol=1e-15)


def test_Dp_removes_only_the_phospho_form(one_site_rhs):
    np.testing.assert_allclose(one_site_rhs(Dp_i=0.4), [0.0, 0.0, -0.4 * 3.0], atol=1e-15)


def test_D_degrades_every_protein_state(one_site_rhs):
    np.testing.assert_allclose(one_site_rhs(D_i=0.2), [0.0, -0.2 * 2.0, -0.2 * 3.0], atol=1e-15)
