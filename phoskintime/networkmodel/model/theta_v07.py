"""The θ layout of v0.7.x, and the mapping of an old θ to the named parameters of today's model.

Up to v0.7.x every model had the same eight parameter groups in the same order, so a θ vector was read by position.
Since named parameters (no-hardcoding run, phase 1) θ is ordered and named by the model's parameter table: the
shipped families (the presets) still have v0.7.x's groups in v0.7.x's order, so their θ is unchanged, but a mechanism
file may declare fewer groups, others, or another order. Old run folders and bundles are therefore read by **name**:

- `ORDER` is v0.7.x's layout, group by group (what each group is per, its SBML prefix);
- `names(proteins, sites, kinases, ...)` gives the parameter names of a v0.7.x θ in its order (the names every
  v0.7.x run recorded in ``model_spec/spec.json`` and ``parameter_status.csv``; for a θ saved without them);
- `remap(theta, old_names, new_names)` moves an old θ (or a stack of them: multistart solutions) to a new order by
  name, and says which old names the new model does not have (a placeholder group it no longer carries, such as T3's
  tf_scale) and which new names the old θ lacks.

The layout of v0.7.x, in θ order:

====================  ===========  ==========  =========================================
group                 per          SBML        what
====================  ===========  ==========  =========================================
``A_i``               protein      ``A``       mRNA synthesis
``B_i``               protein      ``B``       mRNA decay
``C_i``               protein      ``C``       translation
``D_i``               protein      ``D``       protein decay
``E_i``               protein      ``E``       dephosphorylation
``c_k``               kinase       ``ck``      kinase gain
``tf_scale``          global       ``tf_scale`` TF gain (one number)
``Dp_i``              site         ``Dp``      decay of a modified form (extra to D)
``lambda_kin``        global       (λ)         fitted weight smoothing of W (if fitted)
``lambda_tf``         global       (λ)         fitted weight smoothing of the TF matrix (if fitted)
====================  ===========  ==========  =========================================

then the prior's hyperparameters and the estimated noise σ (named in the run's spec, unchanged by this mapping).
A name is ``group[entity]``: ``A_i[EGFR]``, ``c_k[SRC]``, ``Dp_i[EGFR_Y_1068]``, ``tf_scale``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: v0.7.x's groups in θ order: (group, per, SBML prefix)
ORDER = (("A_i", "protein", "A"), ("B_i", "protein", "B"), ("C_i", "protein", "C"), ("D_i", "protein", "D"),
         ("E_i", "protein", "E"), ("c_k", "kinase", "ck"), ("tf_scale", "global", "tf_scale"),
         ("Dp_i", "site", "Dp"))
#: the fitted weight smoothing that follows them when it was estimated (weight_smoothing_estimate)
AUX = ("lambda_kin", "lambda_tf")


class ThetaMapError(ValueError):
    """An old θ that cannot be read by name (the message names the parameters)."""


def names(proteins, sites, kinases, *, lambdas=()) -> list[str]:
    """The parameter names of a v0.7.x θ, in its order.

    Args:
        proteins (Sequence[str]): The network's proteins, in index order.
        sites (Sequence[Sequence[str]]): Each protein's sites, in index order.
        kinases (Sequence[str]): The network's kinases, in index order.
        lambdas (Iterable[str]): The fitted λ groups (``AUX``) the run had.

    Returns:
        list[str]: ``A_i[P]`` ... ``Dp_i[P_S]`` then the λ.

    Raises:
        ThetaMapError: A λ group that v0.7.x did not have (not in ``AUX``).

    Example:
        >>> theta_names = names(["A"], [["S_1"]], ["K1"], lambdas=["lambda_kin"])
        >>> theta_names[-2], theta_names[-1]
        ('Dp_i[A_S_1]', 'lambda_kin')
    """
    out = []
    for gid, per, _ in ORDER:
        if per == "protein":
            out += [f"{gid}[{p}]" for p in proteins]
        elif per == "kinase":
            out += [f"{gid}[{k}]" for k in kinases]
        elif per == "site":
            out += [f"{gid}[{p}_{s}]" for p, ss in zip(proteins, sites) for s in ss]
        else:
            out.append(gid)
    bad = set(lambdas) - set(AUX)
    if bad:
        raise ThetaMapError(f"not a λ group of v0.7.x: {sorted(bad)}")
    return out + [k for k in AUX if k in set(lambdas)]


@dataclass(frozen=True)
class Mapped:
    """The result of `remap`."""

    theta: np.ndarray            # the values in the new order (rows: one θ each, when a stack was given)
    dropped: tuple               # old names the new model does not have
    missing: tuple               # new names the old θ lacks (filled with ``fill``)


def remap(theta, old_names, new_names, *, fill=None) -> Mapped:
    """Move an old θ (or a stack: rows) to the order of ``new_names``, by name.

    Args:
        theta (array-like): One θ (length ``len(old_names)``) or a stack (rows of that length).
        old_names (Sequence[str]): The names of the old θ, in its order.
        new_names (Sequence[str]): The names of today's θ, in its order.
        fill (float | array-like | None): The values of new names the old θ lacks (array: one per new name, the
            value at the missing ones is taken); None: a missing name is an error.

    Returns:
        Mapped: the values, and the names dropped and filled.

    Raises:
        ThetaMapError: Lengths that do not match, duplicate names, or a missing name without ``fill``.
    """
    old_names, new_names = [str(n) for n in old_names], [str(n) for n in new_names]
    for what, ns in (("old", old_names), ("new", new_names)):
        if len(set(ns)) != len(ns):
            dup = sorted({n for n in ns if ns.count(n) > 1})
            raise ThetaMapError(f"the {what} names repeat {dup[:5]}")
    a = np.asarray(theta, dtype=float)
    stack = a.ndim == 2
    rows = a if stack else a[None, :]
    if rows.shape[1] != len(old_names):
        raise ThetaMapError(f"θ has {rows.shape[1]} values but {len(old_names)} names")
    pos = {n: i for i, n in enumerate(old_names)}
    missing = tuple(n for n in new_names if n not in pos)
    if missing and fill is None:
        raise ThetaMapError(f"the old θ lacks {len(missing)} parameter(s) of today's model: {list(missing[:8])}; "
                            "give their values (fill=...) or rebuild the run")
    out = np.empty((rows.shape[0], len(new_names)), dtype=float)
    fill_v = None if fill is None else np.broadcast_to(np.asarray(fill, dtype=float), (len(new_names),))
    for j, n in enumerate(new_names):
        out[:, j] = rows[:, pos[n]] if n in pos else fill_v[j]
    dropped = tuple(n for n in old_names if n not in set(new_names))
    return Mapped(theta=out if stack else out[0], dropped=dropped, missing=missing)
