"""λ option 4: the network weights of an edge set fitted on a simplex per row, with a Dirichlet prior centred on the
given weights and a fitted concentration κ (opt-in; owner decision 2026-12-19; no-hardcoding run, phase 4). The kinase
network (``site_kinases``) and the TF network (``regulators``, round 2) take it.

Declared in the mechanism file by redeclaring the edge set (``model.edges``)::

    [[edges]]
    id = "site_kinases"
    weights = "dirichlet"
    kappa = { start = 20.0, lower = 1.0, upper = 1000.0,
              prior = { family = "lognormal", center = 20.0, width = 1.0, source = "..." } }
    weight_bounds = [1e-4, 10.0]
    floor = 1e-3

**The weights.** A row r (a site and its kinases; a target protein and its TFs) with n_r >= 2 edges gets one positive
parameter v_e per edge (θ group ``v_<set>``, per edge) and the weights

    w_e = v_e / Σ_{row} v,       W_e = s_r · sign_e · w_e,      s_r = Σ_{row} |W0|,

so the model's weight keeps the row's total and the edges' signs of the given network W0 (the run's: the external
tool's α, after any weight_smoothing), and the shares are fitted. A row with one edge is not fitted (its share is 1).

**The TF network** (``regulators``; owner decision, no-hardcoding run round 2: "extend it to the TF network"). The
same, with a row a target protein and its edges the TFs that regulate it. TF weights are signed (α·β: TFOpt's β may
be negative; or the network's mode of regulation), so the simplex is over the magnitudes: w0 = |W0| / s_r,
s_r = Σ_row |W0|, and each edge keeps the sign of its given weight (W_e = s_r · sign_e · w_e with w_e > 0: a sign
never flips, so an activator stays an activator and ``sum(regulators[w > 0], ...)`` keeps its edges). s_r is the
row's TF degree (``tf_deg``, Σ|w|), so the degree normalisation of the TF input is unchanged. κ is the set's own
(``kappa_regulators``). Choices, for both sets:

- an edge whose given weight is 0 is not fitted: it has no sign and no share, and keeps its 0 (the simplex is over
  the row's non-zero edges);
- a row with fewer than two non-zero edges (a target with one TF, a site with one kinase) is not fitted;
- the row's scale s_r is the given one, not fitted (the shares move, the row total stays).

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
(``refuse_petab``, naming the fitted sets). The term is not scaled by the priors file's strength (strength must be 1).

Entry points: ``centre``, ``log_density``, ``prepare`` (the rows of a network), ``edge_weight_formulas`` (SBML),
``blocks`` (the terms of a resolved prior), ``neg_log_density``.

References:
    - The Gamma representation of the Dirichlet distribution (independent Gamma(α_e, rate κ) variables normalised by
      their sum are Dirichlet(α), and the sum is Gamma(Σα, rate κ), independent of the shares): Devroye L. (1986)
      Non-Uniform Random Variate Generation. Springer, New York. https://doi.org/10.1007/978-1-4613-8643-8
"""
from __future__ import annotations

import math

import numpy as np


#: the built-in edge sets λ option 4 fits, and the network each one is (messages)
NETWORK = {"site_kinases": "the kinase network", "regulators": "the TF network"}


class DirichletError(ValueError):
    """λ option 4 cannot be set up or evaluated."""


def centre(weights, floor: float) -> np.ndarray:
    """The centre shares of one row: |w| / Σ|w|, floored at ``floor`` and renormalised.

    Args:
        weights (array-like): The row's given weights W0 (signed).
        floor (float): The smallest share before renormalising (so every Dirichlet α is > 0).

    Returns:
        numpy.ndarray: The shares w0, positive, summing to 1.

    Raises:
        DirichletError: The row has no positive total or a non-finite weight.

    Example:
        >>> centre([2.0, -1.0, 1.0], 1e-3).tolist()
        [0.5, 0.25, 0.25]
    """
    a = np.abs(np.asarray(weights, dtype=float))
    total = float(a.sum())
    if not total > 0.0 or not np.all(np.isfinite(a)):
        raise DirichletError(f"a row of the edge set has no positive weight to centre on: {a.tolist()}")
    w = np.maximum(a / total, float(floor))
    return w / w.sum()


def log_density(ell, w0, kappa: float) -> float:
    """log p(ℓ) of one row: v = exp(ℓ), v_e ~ Gamma(κ w0_e, rate κ) (the module docstring).

    The Gamma density of v carried to ℓ = ln v (hence α_e ℓ_e, not (α_e − 1) ℓ_e); nothing further is added for
    the coordinate (V28: priors are densities on ℓ).

    Args:
        ell (array-like): ℓ_e = ln v_e of the row's edges.
        w0 (array-like): The row's centre shares (`centre`).
        kappa (float): The concentration κ > 0.

    Returns:
        float: log p(ℓ).
    """
    ell = np.asarray(ell, dtype=float)
    alpha = float(kappa) * np.asarray(w0, dtype=float)
    lk = math.log(float(kappa))
    return float(np.sum(alpha * lk - np.array([math.lgamma(a) for a in alpha]) + alpha * ell
                        - float(kappa) * np.exp(ell)))


def shares(v) -> np.ndarray:
    """The shares w = v / Σv of one row.

    Args:
        v (array-like): The row's positive per-edge parameters.

    Returns:
        numpy.ndarray: The shares, summing to 1.
    """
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
    """The model's weights W_e = s_r · sign_e · w_e at the per-edge parameters ``v``.

    Args:
        prepared (dict): `prepare`'s result.
        v (array-like): The per-edge parameters, in the θ order of ``prepared["entities"]``.

    Returns:
        dict: (row, column) -> W_e, for the fitted rows only.
    """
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

    Returns:
        list[dict]: Per edge set: ``edge_set``, ``kappa`` (the κ name) and ``rows`` (``members``: the v names,
            ``centre``: the shares).

    Raises:
        DirichletError: A set whose names do not match its edges in number.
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
    """−Σ log p(ℓ) over the terms' rows (`log_density` of each row at ℓ = ln v).

    Args:
        terms (list): `blocks`'s result.
        value_of (Callable[[str], float]): Parameter name -> physical value.

    Returns:
        float: The term; ``inf`` for κ ≤ 0 or a v ≤ 0.
    """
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


def refuse_petab(what: str, edge_sets=()) -> str:
    """The message of a path that cannot express the Dirichlet term (PEtab has no Dirichlet prior).

    Args:
        what (str): The path refusing (an export or a fit engine).
        edge_sets (iterable): The edge sets whose weights are fitted (named in the message; ``regulators``: the TF
            network, whose signed weights are fitted as shares of |w|).

    Returns:
        str: The message, with what to use instead.

    Example:
        >>> "regulators (the TF network)" in refuse_petab("the PEtab export", ["regulators"])
        True
    """
    sets = ", ".join(f"{e} ({NETWORK[e]})" if e in NETWORK else str(e) for e in edge_sets)
    return (f"{what}: the model fits network weights with a Dirichlet prior (λ option 4, [[edges]] weights = "
            f"\"dirichlet\"{' on ' + sets if sets else ''}); PEtab has no Dirichlet prior, so this path cannot express "
            "it. Use the numpy objective in prior mode \"likelihood\" (MCMC, "
            "phoskintime.networkmodel.uncertainty.posterior_zeus), or declare the edge set with weights = \"given\".")
