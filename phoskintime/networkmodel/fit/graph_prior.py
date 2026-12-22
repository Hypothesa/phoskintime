"""Graph-Laplacian (Gaussian Markov random field) priors on per-entity parameters (λ option 3, opt-in; owner decision
2026-12-19).

A modelling assumption, never a default: parameters of entities that are neighbours in a graph are alike. A priors
file declares it::

    [[laplacian]]
    group = "c_k"                    # the parameter group (per kinase, protein or site)
    graph = "shared_substrates"      # or "same_protein", "site_chain", or "<edges.csv>" (relative to the priors file)
    lam = 4.0                        # precision of each neighbour log-ratio: ln θ_a − ln θ_b ~ N(0, 1/(lam·w))
    source = "kinases with common substrates have similar gains (assumption)"

Graphs:

- ``shared_substrates`` (a per-kinase group): two kinases are neighbours when they phosphorylate a common site of the
  model (the kinase-to-site matrix W), weight 1;
- ``same_protein`` (a per-site group): every two sites of one protein, weight 1;
- ``site_chain`` (a per-site group): consecutive sites of one protein in site order, weight 1 (a first-order random
  walk along the protein);
- a CSV file with columns ``a``, ``b`` and optionally ``weight`` (> 0): entity names (``ABL2``, ``TP53_S15``) or
  parameter names (``c_k[ABL2]``) of the group.

The penalty is λ Σ_edges w (ln θ_a − ln θ_b)² = λ ln θᵀ L ln θ, L = BᵀB the weighted graph Laplacian
(``scipy.sparse.csgraph.laplacian``); it enters the prior as residuals √(λ w) (ln θ_a − ln θ_b), with the strength
and aggregation of the other prior residuals. L is singular (a common shift of the group costs nothing), so every
member needs its own proper prior (``lognormal``, or ``normal`` on scale ``log``): together they are one multivariate
normal on ln θ with precision D + λL (D the members' diagonal precisions), which PEtab and sbmlsim express exactly as
normal marginals and a correlation (``Prior.to_petab``, ``Prior.petab_correlation``). Fixed parameters are left out
of the graph; a group cannot also be pooled.

Entry points: ``LaplacianError``, ``check_entries`` (the priors-file entries), ``edges`` (one entry's edges as
parameter-name pairs), ``network_graphs`` (the built-in graphs of a System).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

GRAPHS = ("shared_substrates", "same_protein", "site_chain")
KEYS = {"group", "graph", "lam", "source"}


class LaplacianError(ValueError):
    """A ``[[laplacian]]`` entry that cannot be used (the message says what and how to fix it)."""


def check_entries(entries, where) -> list:
    """Validate the ``[[laplacian]]`` entries of a priors file; return them as a list of dicts."""
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise LaplacianError(f"{where}: [[laplacian]] must be an array of tables")
    seen = set()
    for n, e in enumerate(entries, start=1):
        what = f"{where} [[laplacian]] #{n}"
        bad = sorted(set(e) - KEYS)
        if bad:
            raise LaplacianError(f"{what}: unknown keys {bad}; the keys are {sorted(KEYS)}")
        for k in ("group", "graph", "source"):
            if not isinstance(e.get(k), str) or not e[k]:
                raise LaplacianError(f"{what}: {k} = \"...\" is required (source: why neighbours should be alike)")
        lam = e.get("lam")
        if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not (lam > 0 and math.isfinite(lam)):
            raise LaplacianError(f"{what}: lam must be a finite number > 0 (the precision of a neighbour log-ratio), "
                                 f"got {lam!r}")
        if e["group"] in seen:
            raise LaplacianError(f"{what}: group {e['group']!r} has two [[laplacian]] entries; combine their graphs "
                                 "in one edges file")
        seen.add(e["group"])
    return [dict(e) for e in entries]


def network_graphs(sys) -> dict:
    """The built-in graphs of a System: graph -> function(group, per) -> [(entity a, entity b, weight)]."""
    idx = sys.idx

    def shared_substrates(group, per):
        if per != "kinase":
            raise LaplacianError(f"graph 'shared_substrates' is for a per-kinase group; {group!r} is per {per}")
        import scipy.sparse as sp

        W = sp.csr_matrix(sys.W_global)
        A = (abs(W) > 0).astype(np.int64)
        shared = (A.T @ A).tocoo()
        kin = list(map(str, idx.kinases))
        return sorted({(kin[min(i, j)], kin[max(i, j)], 1.0) for i, j in zip(shared.row, shared.col) if i != j})

    def _sites(group, per, chain):
        if per != "site":
            raise LaplacianError(f"graph {'site_chain' if chain else 'same_protein'!r} is for a per-site group; "
                                 f"{group!r} is per {per}")
        out = []
        for p, sites in zip(idx.proteins, idx.sites):
            names = [f"{p}_{s}" for s in sites]
            pairs = zip(names, names[1:]) if chain else ((a, b) for i, a in enumerate(names) for b in names[i + 1:])
            out += [(a, b, 1.0) for a, b in pairs]
        return out

    return {"shared_substrates": shared_substrates,
            "same_protein": lambda g, per: _sites(g, per, False),
            "site_chain": lambda g, per: _sites(g, per, True)}


def edges(entry, names, *, per=None, graphs=None, spec_path=None) -> list:
    """One ``[[laplacian]]`` entry's edges as (parameter a, parameter b, weight), both in ``names``.

    Args:
        entry (dict): The entry (``check_entries``).
        names (Sequence[str]): The fitted parameter names (θ order).
        per (str | None): The group's scope (``kinase``, ``protein``, ``site``), for the built-in graphs.
        graphs (dict | None): ``network_graphs`` of the model (needed for a built-in graph).
        spec_path (str | Path | None): The priors file (base folder of an edges CSV).

    Raises:
        LaplacianError: An unknown group, graph or entity, a self-loop, a weight <= 0, or no edge at all.
    """
    group, graph = entry["group"], entry["graph"]
    members = {n for n in names if n.startswith(f"{group}[") and n.endswith("]")}
    if not members:
        raise LaplacianError(f"[[laplacian]] group {group!r}: the model has no per-entity parameters of this group")
    if graph in GRAPHS:
        if graphs is None:
            raise LaplacianError(f"[[laplacian]] {group}: graph {graph!r} needs the model's network (pass graphs)")
        raw = graphs[graph](group, per)
        where = f"graph {graph!r}"
    else:
        import pandas as pd

        path = Path(graph)
        if not path.is_absolute() and spec_path is not None:
            path = Path(spec_path).parent / path
        if not path.is_file():
            raise LaplacianError(f"[[laplacian]] {group}: graph must be one of {list(GRAPHS)} or an edges CSV; "
                                 f"{path} not found")
        df = pd.read_csv(path, dtype={"a": str, "b": str})
        if not {"a", "b"} <= set(df):
            raise LaplacianError(f"{path}: an edges file needs the columns a and b (and optionally weight)")
        w = df["weight"].astype(float) if "weight" in df else pd.Series(1.0, index=df.index)
        raw = list(zip(df["a"], df["b"], w))
        where = str(path)
    out, seen = [], set()
    for k, (a, b, w) in enumerate(raw, start=1):
        pa = a if str(a).startswith(f"{group}[") else f"{group}[{a}]"
        pb = b if str(b).startswith(f"{group}[") else f"{group}[{b}]"
        for p in (pa, pb):
            if p not in members:
                if graph in GRAPHS:  # a built-in graph over an entity whose parameter is fixed: left out
                    break
                raise LaplacianError(f"{where} edge {k}: {p} is not a fitted parameter of group {group!r}")
        else:
            if pa == pb:
                raise LaplacianError(f"{where} edge {k}: {pa} is joined to itself")
            if not (float(w) > 0 and math.isfinite(float(w))):
                raise LaplacianError(f"{where} edge {k}: weight must be > 0, got {w!r}")
            key = tuple(sorted((pa, pb)))
            if key in seen:
                raise LaplacianError(f"{where} edge {k}: {key} is listed twice")
            seen.add(key)
            out.append((key[0], key[1], float(w)))
    if not out:
        raise LaplacianError(f"[[laplacian]] {group}: {where} has no edge between fitted parameters of the group")
    return out


def laplacian(members, edge_list, lam) -> np.ndarray:
    """λ L over ``members`` (in that order), L the weighted graph Laplacian (``scipy.sparse.csgraph.laplacian``)."""
    from scipy.sparse.csgraph import laplacian as _laplacian

    pos = {m: i for i, m in enumerate(members)}
    A = np.zeros((len(members), len(members)))
    for a, b, w in edge_list:
        A[pos[a], pos[b]] = A[pos[b], pos[a]] = w
    return float(lam) * np.asarray(_laplacian(A), dtype=float)
