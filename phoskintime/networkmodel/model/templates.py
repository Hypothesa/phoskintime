"""Species templates: states outside a protein's block [R, forms...] (no-hardcoding phase 3c).

The state vector of v0.7.x is one block per protein, the mRNA and then the protein's forms (``model.forms``), and
``Index.offset_y`` is where each block starts. A species template adds states that are not in such a block. They come
after every protein's block, as one **extra block** at the end of the state vector:

    [R_0, forms_0...] [R_1, forms_1...] ... [R_{N-1}, forms_{N-1}...] | extra_0, extra_1, ...
                                                                        ^ Index.offset_c

so ``offset_y``, every block's size and the ``off + 1 + k`` arithmetic of the observables, the steady state, the
exports and the posterior stay as they are, also in a model that has extras. ``Index.offset_c`` is the first state
after the blocks (``state_dim`` without extras), and ``Index.extras`` describes each extra state:

- ``copy``: a copy of a protein's form in a second compartment (``[[compartments]]``, ``[[transport]]``);
- ``enzyme``: the free kinase of a kinase–substrate complex template (``[[complexes]]``);
- ``complex``: a kinase bound to a substrate form at one of its sites.

A model without templates has no extras (``offset_c == state_dim``): the presets' state vector is v0.7.1's.

What an observable sums: by default a protein's value is the sum over its forms in every compartment and in every
complex that carries the form (``Fold``: each copy and each complex adds its trajectory to the column of the form it
holds). ``fold_view`` returns that view of a trajectory, with the same columns, so the observables' positions read it
as before. A model without extras has no ``Fold`` and its trajectories are read as they are.

Entry points: ``Extra``, ``Fold``, ``fold_view``, ``blocks_end``, ``extras_of``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: the compartment of every species of a model without [[compartments]] (the SBML compartment "cell")
HOME = "cell"
#: the kinds of extra state
KINDS = ("copy", "enzyme", "complex")


@dataclass(frozen=True)
class Extra:
    """One state of the extra block (see the module docstring).

    Attributes:
        kind (str): ``copy`` | ``enzyme`` | ``complex``.
        protein (int): The protein whose form the state holds (``copy``, ``complex``); -1 for an enzyme.
        form (int): The position (0 = the first form) of that form in the protein's table; -1 for an enzyme.
        compartment (str): The compartment the state is in.
        kinase (str): The kinase (``enzyme``, ``complex``); "" for a copy.
        site (int): The site the kinase is bound at (its index in the protein's site order; ``complex``), else -1.
        to (int): The form the catalysis makes (``complex``: the position after the site's modification), else -1.
        template (int): The index of the template in its section of the file (``[[transport]]`` / ``[[complexes]]``).
    """

    kind: str
    protein: int = -1
    form: int = -1
    compartment: str = ""
    kinase: str = ""
    site: int = -1
    to: int = -1
    template: int = 0


@dataclass(frozen=True)
class Fold:
    """How the extras add to the forms an observable reads (``fold_view``).

    Attributes:
        cols (np.ndarray): State index of each extra that holds a form (copies and complexes).
        bases (np.ndarray): State index of the form each of them holds (in its protein's block).
        compartments (tuple[str, ...]): The compartment of each of them.
        home (str): The compartment of the protein blocks.
        form_cols (np.ndarray): The state indices of every form of every block (not the mRNA): what an observable
            of another compartment than ``home`` does not read.
    """

    cols: np.ndarray
    bases: np.ndarray
    compartments: tuple
    home: str
    form_cols: np.ndarray


def blocks_end(idx) -> int:
    """The first state after the protein blocks (``Index.offset_c``; ``state_dim`` for an index without extras)."""
    return int(getattr(idx, "offset_c", getattr(idx, "state_dim", 0)))


def extras_of(idx) -> tuple:
    """The extra states of an index (``Index.extras``; () for an index without them)."""
    return tuple(getattr(idx, "extras", None) or ())


def fold_view(Y, fold: Fold | None, compartment: str = ""):
    """The trajectory ``Y`` (times × states, or one state vector) as an observable reads it.

    - ``fold`` None (no extras): ``Y`` itself;
    - ``compartment`` "" (the default): each copy and complex added to the column of the form it holds, so a form's
      column is that form in every compartment and complex;
    - ``compartment`` = the home compartment: the forms of the blocks and the complexes (which are in the home
      compartment), not the copies;
    - another compartment: only that compartment's copies, each in the column of its form (the other forms read 0).

    The extra columns themselves are left as they are.
    """
    if fold is None:
        return Y
    Y = np.asarray(Y, dtype=float)
    out = np.array(Y, dtype=float, copy=True)
    one = out.ndim == 1
    if one:
        out, Y = out[None, :], Y[None, :]
    comps = np.asarray(fold.compartments, dtype=object)
    if not compartment:
        take = np.ones(fold.cols.size, dtype=bool)
    elif compartment == fold.home:
        take = comps == fold.home
    else:
        out[:, fold.form_cols] = 0.0
        take = comps == compartment
    cols, bases = fold.cols[take], fold.bases[take]
    for c, b in zip(cols, bases):  # in state order (deterministic sums)
        out[:, b] += Y[:, c]
    return out[0] if one else out


def fold_of(idx) -> Fold | None:
    """The Fold of an index with extras (``Index.fold``), None without them."""
    extras = extras_of(idx)
    if not extras:
        return None
    off = blocks_end(idx)
    cols, bases, comps = [], [], []
    for n, e in enumerate(extras):
        if e.kind in ("copy", "complex"):
            cols.append(off + n)
            bases.append(int(idx.offset_y[e.protein]) + 1 + int(e.form))
            comps.append(e.compartment)
    form_cols = [int(idx.offset_y[i]) + 1 + k for i in range(int(idx.N))
                 for k in range(int(idx.block(i).stop - idx.block(i).start) - 1)]
    templates = getattr(getattr(idx, "forms", None), "templates", None)
    home = templates.home if templates is not None else HOME
    return Fold(np.asarray(cols, dtype=np.int64), np.asarray(bases, dtype=np.int64), tuple(comps), home,
                np.asarray(form_cols, dtype=np.int64))


def initial_of(idx) -> np.ndarray:
    """The initial amounts of the extra states: 0 for copies and complexes, ``enzyme_initial`` for a free kinase."""
    extras = extras_of(idx)
    templates = getattr(getattr(idx, "forms", None), "templates", None)
    out = np.zeros(len(extras), dtype=np.float64)
    for n, e in enumerate(extras):
        if e.kind == "enzyme":
            out[n] = float(templates.complexes[e.template].enzyme_initial)
    return out


def extra_names(idx) -> list[str]:
    """Names of the extra states in state order, for the diagnostic tables (``<protein>:copy<form>@<compartment>``,
    ``<kinase>:free``, ``<protein>:complex<form>.<site>@<kinase>``)."""
    out = []
    for e in extras_of(idx):
        if e.kind == "copy":
            out.append(f"{idx.proteins[e.protein]}:state{e.form}@{e.compartment}")
        elif e.kind == "enzyme":
            out.append(f"{e.kinase}:free")
        else:
            out.append(f"{idx.proteins[e.protein]}:state{e.form}.{idx.sites[e.protein][e.site]}@{e.kinase}")
    return out
