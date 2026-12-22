"""Small synthetic Systems for SBML-model tests (formerly the fixtures of tests/test_rhs_parity.py, whose numba-kernel
parity check was removed with mechanism format 2): 5 proteins (0..3 sites), 3 kinases, kinase knots 0..16, random
weights and parameters from a seeded generator."""
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from phoskintime.networkmodel.model.forms import OF_FAMILY, Forms

N_SITES = [0, 1, 2, 3, 2]
PROTEINS = ["P0", "P1", "P2", "P3", "K1"]
KINASES = ["K0", "K1", "K2"]
KIN_GRID = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0])
def _make_sys(model_id, rng):
    n = len(PROTEINS)
    n_sites = np.asarray(N_SITES, dtype=np.int32)
    n_states = (2 ** n_sites).astype(np.int32)
    offset_y = np.zeros(n, dtype=np.int32)
    offset_s = np.zeros(n, dtype=np.int32)
    cy = cs = 0
    for i in range(n):
        offset_y[i], offset_s[i] = cy, cs
        cy += 1 + (n_states[i] if model_id == 2 else 1 + n_sites[i])
        cs += n_sites[i]
    n_tot_sites = int(n_sites.sum())
    W = rng.uniform(0.0, 1.0, size=(n_tot_sites, len(KINASES)))
    W[rng.uniform(size=W.shape) < 0.3] = 0.0
    TF = rng.uniform(-1.0, 1.0, size=(n, n))
    TF[rng.uniform(size=TF.shape) < 0.4] = 0.0
    idx = SimpleNamespace(
        N=n, proteins=PROTEINS, kinases=KINASES,
        p2i={p: i for i, p in enumerate(PROTEINS)}, k2i={k: i for i, k in enumerate(KINASES)},
        offset_y=offset_y, offset_s=offset_s, n_sites=n_sites, n_states=n_states, state_dim=cy,
        forms=Forms.of(OF_FAMILY[{0: "distributive", 1: "sequential", 2: "combinatorial", 4: "saturation"}[model_id]]),
    )
    kin = SimpleNamespace(grid=KIN_GRID.copy(), Kmat=rng.uniform(0.2, 3.0, size=(len(KINASES), KIN_GRID.size)))
    return SimpleNamespace(idx=idx, W_global=sp.csr_matrix(W), tf_mat=sp.csr_matrix(TF),
                           tf_deg=rng.uniform(0.5, 3.0, size=n), kin=kin)


def _random_params(sys, rng):
    n, n_tot = sys.idx.N, int(np.sum(sys.idx.n_sites))
    return {
        "c_k": rng.uniform(0.05, 3.0, len(KINASES)), "A_i": rng.uniform(0.01, 2.0, n),
        "B_i": rng.uniform(0.01, 1.0, n), "C_i": rng.uniform(0.01, 1.0, n), "D_i": rng.uniform(0.01, 0.5, n),
        "Dp_i": rng.uniform(0.01, 2.0, n_tot), "E_i": rng.uniform(0.0, 2.0, n), "tf_scale": rng.uniform(0.5, 5.0),
    }
