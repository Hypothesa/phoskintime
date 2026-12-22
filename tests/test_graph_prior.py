"""λ option 3: graph-Laplacian (GMRF) prior terms (fit.graph_prior, fit.priors [[laplacian]])."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse.csgraph import laplacian as csgraph_laplacian
from scipy.stats import multivariate_normal

from phoskintime.networkmodel.fit import priors as P

NAMES = ["c_k[K1]", "c_k[K2]", "c_k[K3]", "c_k[K4]", "A_i[X]"]
LO, HI = np.full(5, 1e-3), np.full(5, 1e3)
CENTRES = {"K1": 1.0, "K2": 2.0, "K3": 0.5, "K4": 1.5}


def _spec(tmp_path, edges=(("K1", "K2", 1.0), ("K2", "K3", 2.0), ("K3", "K4", 1.0), ("K1", "K3", 0.5)), lam=3.0,
          mode="likelihood", aggregation="sum", ck=None, extra=""):
    pd.DataFrame(edges, columns=["a", "b", "weight"]).to_csv(tmp_path / "g.csv", index=False)
    ck = ck or 'family = "lognormal"\ncenter = 1.0\nwidth = 0.8\nsource = "t"'
    ents = "\n".join(f'[entity."c_k:{k}"]\ncenter = {c}' for k, c in CENTRES.items())
    (tmp_path / "p.toml").write_text(f'''[global]
mode = "{mode}"
strength = 2.0
aggregation = "{aggregation}"
source = "t"

[group.c_k]
{ck}

[group.A_i]
family = "lognormal"
center = 1.0
width = 1.0
source = "t"

{ents}

[[laplacian]]
group = "c_k"
graph = "g.csv"
lam = {lam}
source = "test assumption"
{extra}''')
    return tmp_path / "p.toml"


def _prior(path):
    spec = P.load_spec(path)
    return P.resolve(spec, NAMES, LO, HI, spec_path=path)


def _blocks():
    D = np.diag(np.full(4, 1 / 0.8 ** 2))
    A = np.zeros((4, 4))
    for (a, b, w) in (("K1", "K2", 1.0), ("K2", "K3", 2.0), ("K3", "K4", 1.0), ("K1", "K3", 0.5)):
        i, j = int(a[1]) - 1, int(b[1]) - 1
        A[i, j] = A[j, i] = w
    mu = np.log([CENTRES[k] for k in ("K1", "K2", "K3", "K4")])
    return D, 3.0 * csgraph_laplacian(A), mu


def test_the_penalty_is_the_laplacian_quadratic_form(tmp_path):
    prior = _prior(_spec(tmp_path))
    x = np.array([1.3, 0.7, 2.2, 0.9, 1.1])
    r = prior.residuals(x)
    D, L, mu = _blocks()
    lx = np.log(x[:4])
    want = (lx - mu) @ D @ (lx - mu) + lx @ L @ lx + np.log(1.1) ** 2
    assert float(r @ r) == pytest.approx(want, rel=1e-12)


def test_the_density_is_the_multivariate_normal(tmp_path):
    prior = _prior(_spec(tmp_path))
    D, L, mu = _blocks()
    Q = 2.0 * (D + L)  # strength 2
    m = np.linalg.solve(D + L, D @ mu)
    for x in (np.array([1.3, 0.7, 2.2, 0.9, 1.1]), np.array([0.2, 5.0, 1.0, 1.0, 1.0])):
        want = -multivariate_normal(m, np.linalg.inv(Q)).logpdf(np.log(x[:4])) \
            - multivariate_normal(0.0, 1.0 / 2.0).logpdf(np.log(x[4]))
        assert prior.neg_log_density(x, strength=2.0) == pytest.approx(want, rel=1e-10)


@pytest.mark.parametrize("mode, aggregation", [("likelihood", "sum"), ("penalty", "sum"), ("penalty", "mean")])
def test_petab_marginals_and_correlation_are_the_term_s_gaussian(tmp_path, mode, aggregation):
    """The PEtab rows (parameterScaleNormal marginals) and petab_correlation give back the precision of the term."""
    prior = _prior(_spec(tmp_path, mode=mode, aggregation=aggregation))
    tab = prior.to_petab().set_index("parameterName")
    names = NAMES[:4]
    mean = np.array([float(tab.loc[n, "objectivePriorParameters"].split(";")[0]) for n in names])
    sd = np.array([float(tab.loc[n, "objectivePriorParameters"].split(";")[1]) for n in names])
    assert set(tab.loc[names, "objectivePriorType"]) == {"parameterScaleNormal"}
    corr = np.eye(4)
    for (a, b), rho in prior.petab_correlation().items():
        i, j = names.index(a), names.index(b)
        corr[i, j] = corr[j, i] = rho
    cov = corr * np.outer(sd, sd)
    # the term's Hessian in ln θ, by central differences
    x0 = np.log(np.array([1.3, 0.7, 2.2, 0.9, 1.1]))

    def f(z):
        return prior.term(np.exp(np.r_[z, x0[4]]))

    h, H = 1e-4, np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            e_i, e_j = np.eye(4)[i] * h, np.eye(4)[j] * h
            H[i, j] = (f(x0[:4] + e_i + e_j) - f(x0[:4] + e_i - e_j) - f(x0[:4] - e_i + e_j)
                       + f(x0[:4] - e_i - e_j)) / (4 * h * h)
    want = H if mode == "likelihood" else H  # term = -log p (likelihood) or the penalty: precision 2κQ = H
    assert np.allclose(np.linalg.inv(cov), want, rtol=1e-5, atol=1e-5)
    D, L, mu = _blocks()
    assert np.allclose(mean, np.linalg.solve(D + L, D @ mu), rtol=1e-12)


def test_the_resolved_prior_round_trips(tmp_path):
    prior = _prior(_spec(tmp_path))
    prior.to_csv(tmp_path / "priors_resolved.csv")
    back = P.Prior.from_csv(tmp_path / "priors_resolved.csv")
    x = np.array([1.3, 0.7, 2.2, 0.9, 1.1])
    assert back.laplacian == prior.laplacian and back.term(x) == pytest.approx(prior.term(x), rel=1e-15)
    assert prior.metadata()["laplacian"][0]["n_edges"] == 4
    assert prior.without_term().term(x) is None


@pytest.mark.parametrize("change, message", [
    (dict(lam=0), "lam must be"),
    (dict(ck='family = "flat"\nsource = "t"'), "proper prior"),
    (dict(ck='family = "normal"\ncenter = 1.0\nwidth = 0.1\nsource = "t"'), "proper prior"),
    (dict(edges=(("K1", "K9", 1.0),)), "not a fitted parameter"),
    (dict(edges=(("K1", "K1", 1.0),)), "joined to itself"),
    (dict(edges=(("K1", "K2", -1.0),)), "weight must be > 0"),
    (dict(extra='\n[[laplacian]]\ngroup = "c_k"\ngraph = "g.csv"\nlam = 1.0\nsource = "x"\n'), "two"),
])
def test_bad_entries_are_refused(tmp_path, change, message):
    with pytest.raises(P.PriorSpecError, match=message):
        _prior(_spec(tmp_path, **change))


def test_the_built_in_graphs_of_a_network(tmp_path):
    import scipy.sparse as sp

    from phoskintime.networkmodel.fit.graph_prior import LaplacianError, network_graphs
    from phoskintime.networkmodel.model import unfitted as U
    from tests.test_unfitted import VALUES, _example_edges, _mechanism

    kin, tf = _example_edges()
    model = U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    g = network_graphs(model.sys)
    idx = model.sys.idx
    A = (abs(sp.csr_matrix(model.sys.W_global)) > 0).astype(int)
    S = (A.T @ A).toarray()
    kins = list(map(str, idx.kinases))
    want = {(kins[i], kins[j]) for i in range(len(kins)) for j in range(i + 1, len(kins)) if S[i, j]}
    assert {tuple(sorted((a, b))) for a, b, _ in g["shared_substrates"]("c_k", "kinase")} == \
        {tuple(sorted(p)) for p in want}
    chain = g["site_chain"]("Dp_i", "site")
    full = g["same_protein"]("Dp_i", "site")
    n = [len(s) for s in idx.sites]
    assert len(chain) == sum(max(k - 1, 0) for k in n) and len(full) == sum(k * (k - 1) // 2 for k in n)
    with pytest.raises(LaplacianError, match="per-kinase"):
        g["shared_substrates"]("A_i", "protein")
