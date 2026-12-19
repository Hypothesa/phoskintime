"""λ option 4: the network weights of an edge set fitted on a simplex per row, with a Dirichlet prior centred on the
given weights and a fitted concentration κ (opt-in; owner decision 2026-12-19; no-hardcoding run, phase 4).

Declared in the mechanism file by redeclaring the edge set (``model.edges``)::

    [[edges]]
    id = "site_kinases"
    weights = "dirichlet"
    kappa = { start = 20.0, lower = 1.0, upper = 1000.0,
              prior = { family = "lognormal", center = 20.0, width = 1.0, source = "..." } }
    weight_bounds = [1e-4, 10.0]
    floor = 1e-3

**The weights.** A row r (a site; its kinases) with n_r >= 2 edges gets one positive parameter v_e per edge (θ group
``v_<set>``, per edge) and the weights

    w_e = v_e / Σ_{row} v,       W_e = s_r · sign_e · w_e,      s_r = Σ_{row} |W0|,

so the model's weight keeps the row's total and the edges' signs of the given network W0 (the run's: the external
tool's α, after any weight_smoothing), and the shares are fitted. A row with one edge is not fitted (its share is 1).

**The prior.** The centre is the row's given shares, w0 = |W0| / s_r, floored at ``floor`` and renormalised (so
every α > 0). The prior on ℓ = ln v (the coordinates of the MCMC, V28: densities on ℓ, no Jacobian) is the Gamma
representation of the Dirichlet: v_e ~ Gamma(α_e, rate κ) independently, α_e = κ w0_e, i.e.

    log p(ℓ) = Σ_e [ α_e log κ − log Γ(α_e) + α_e ℓ_e − κ e^{ℓ_e} ].

Then w = v / Σv ~ Dirichlet(α) exactly, and the row's scale t = Σv ~ Gamma(κ, rate κ) (mean 1, so v stays near w0
for any κ) is independent of w. The identity (tested against ``scipy.stats``):

    log p(ℓ) = log Dir(w; α) + log Gamma(t; κ, rate κ) + log t + Σ_e log w_e.

The data read w only; under MCMC t is integrated out, so the posterior of (w, κ) is the one of the Dirichlet model.
Under MAP the t term is profiled, not integrated (a caveat for κ's MAP, not for w's). κ → ∞ pins w to w0.
κ is a θ group ``kappa_<set>`` with the prior the file gives it (a priors-file [group] entry).

**Where it runs.** The numpy objective in mode "likelihood" (``Prior.neg_log_density``): MCMC (zeus) and MAP with it.
PEtab (and so the sbmlsim and pyPESTO fits) has no Dirichlet prior: those refuse a model with this term
(``refuse_petab``). The term is not scaled by the priors file's strength (strength must be 1).

Entry points: ``centre``, ``log_density``, ``prepare`` (the rows of a network), ``edge_weight_formulas`` (SBML),
``blocks`` (the terms of a resolved prior), ``neg_log_density``.
"""
from __future__ import annotations

import math

import numpy as np


class DirichletError(ValueError):
    """λ option 4 cannot be set up or evaluated."""


def centre(weights, floor: float) -> np.ndarray:
    """The centre shares of one row: |w| / Σ|w|, floored at ``floor`` and renormalised."""
    a = np.abs(np.asarray(weights, dtype=float))
    total = float(a.sum())
    if not total > 0.0 or not np.all(np.isfinite(a)):
        raise DirichletError(f"a row of the edge set has no positive weight to centre on: {a.tolist()}")
    w = np.maximum(a / total, float(floor))
    return w / w.sum()


def log_density(ell, w0, kappa: float) -> float:
    """log p(ℓ) of one row: v = exp(ℓ), v_e ~ Gamma(κ w0_e, rate κ) (the module docstring)."""
    ell = np.asarray(ell, dtype=float)
    alpha = float(kappa) * np.asarray(w0, dtype=float)
    lk = math.log(float(kappa))
    return float(np.sum(alpha * lk - np.array([math.lgamma(a) for a in alpha]) + alpha * ell
                        - float(kappa) * np.exp(ell)))


def shares(v) -> np.ndarray:
    """w = v / Σv."""
    v = np.asarray(v, dtype=float)
    return v / v.sum()


def prepare(W, entities_of_row, floor: float) -> dict:
    """The fitted rows of a network (sites × kinases, sparse).

    Args:
        W: The given network W0 (scipy.sparse), rows the targets, columns the sources.
        entities_of_row (Callable[[int, int], tuple]): (row, column) -> the edge's entity (row label, source name).
        floor (float): The smallest centre share.

    Returns:
        dict: ``entities`` (θ order), ``start`` (v at the start: the centre shares), and ``rows``: per fitted row
        ``{row, columns, entities, centre, scale, signs}``.
    """
    W = W.tocsr()
    rows, entities, start = [], [], []
    for r in range(W.shape[0]):
        lo, hi = W.indptr[r], W.indptr[r + 1]
        cols, vals = W.indices[lo:hi], W.data[lo:hi]
        keep = vals != 0
        cols, vals = cols[keep], vals[keep]
        if len(cols) < 2:
            continue
        w0 = centre(vals, floor)
        ents = [entities_of_row(r, int(c)) for c in cols]
        rows.append({"row": int(r), "columns": [int(c) for c in cols], "entities": ents, "centre": w0.tolist(),
                     "scale": float(np.abs(vals).sum()), "signs": np.sign(vals).astype(float).tolist()})
        entities.extend(ents)
        start.extend(w0.tolist())
    return {"entities": entities, "start": np.asarray(start, dtype=float), "rows": rows}


def weights_of(prepared: dict, v) -> dict:
    """{(row, column): W_e} at the per-edge parameters ``v`` (θ order of ``prepared["entities"]``)."""
    v = np.asarray(v, dtype=float)
    out, k = {}, 0
    for r in prepared["rows"]:
        n = len(r["columns"])
        w = shares(v[k:k + n])
        for c, s, x in zip(r["columns"], r["signs"], w):
            out[(r["row"], c)] = r["scale"] * s * float(x)
        k += n
    return out


def blocks(prepared_by_set: dict, names_of: dict) -> list:
    """The Dirichlet terms of a prior: per edge set, the κ parameter and per row its members and centre.

    Args:
        prepared_by_set (dict): edge set -> ``prepare``'s result.
        names_of (dict): edge set -> (the v parameter names in θ order, the κ parameter name).
    """
    out = []
    for eid, prep in prepared_by_set.items():
        v_names, kappa_name = names_of[eid]
        if len(v_names) != len(prep["entities"]):
            raise DirichletError(f"{eid}: {len(v_names)} parameters for {len(prep['entities'])} edges")
        k, rows = 0, []
        for r in prep["rows"]:
            n = len(r["columns"])
            rows.append({"members": list(v_names[k:k + n]), "centre": list(r["centre"])})
            k += n
        out.append({"edge_set": eid, "kappa": kappa_name, "rows": rows})
    return out


def neg_log_density(terms: list, value_of) -> float:
    """−Σ log p(ℓ) over the terms' rows; ``value_of``: parameter name -> physical value."""
    total = 0.0
    for t in terms:
        kappa = float(value_of(t["kappa"]))
        if not kappa > 0.0:
            return math.inf
        for r in t["rows"]:
            v = np.array([float(value_of(n)) for n in r["members"]])
            if np.any(v <= 0.0):
                return math.inf
            total -= log_density(np.log(v), r["centre"], kappa)
    return total


def refuse_petab(what: str) -> str:
    """The message of a path that cannot express the Dirichlet term."""
    return (f"{what}: the model fits network weights with a Dirichlet prior (λ option 4, [[edges]] weights = "
            "\"dirichlet\"); PEtab has no Dirichlet prior, so this path cannot express it. Use the numpy objective in "
            "prior mode \"likelihood\" (MCMC, phoskintime.networkmodel.uncertainty.posterior_zeus), or declare the "
            "edge set with weights = \"given\".")
