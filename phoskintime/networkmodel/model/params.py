"""Build the raw optimizer vector with its layout and bounds, and unpack a raw vector into physical parameters.

θ is ordered and named by the model's parameter table (``model.parameter_table``, the mechanism file's
``[[parameters]]`` in file order; a file without the section takes its family's): the groups the model has, then the
fitted weight-smoothing λ, then any further group of ``defaults``. A group exists only if the file declares it (or, for
a file without ``[[parameters]]``, its family's file does): there are no placeholder groups. The shipped families
declare the eight groups of v0.7.x in v0.7.x order (``PRESET_GROUPS``), so their θ is unchanged.

`Layout` (group -> slice, in θ order) also knows which groups are scalars (a global group: one number, a float in
the System) and the table entry of each group, so the code reads groups by name and tag (`Layout.tagged`,
`Layout.one`), never by a fixed list.

Entry points: `init_raw_params` and `unpack_params`. Raw coordinates follow `phoskintime.networkmodel.model.parameterisation` (log or
softplus). Depends on `phoskintime.networkmodel.utils` (softplus) and `phoskintime.networkmodel.model.parameterisation`.
"""

import warnings

import numpy as np

from phoskintime.networkmodel.utils import inv_softplus, softplus

# Optional scalar groups: the weight-smoothing λ of W and of the TF matrix when they are fitted
# (weight_smoothing_estimate, LK-1), with their physical box.
AUX_SCALAR_GROUPS = ("lambda_kin", "lambda_tf")
#: the eight groups of v0.7.x, in v0.7.x θ order: the groups of the shipped families (the presets) and of every v0.7.x
#: run folder and bundle (``model.theta_v07``); no longer required of a mechanism file
PRESET_GROUPS = ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i")
#: deprecated name of ``PRESET_GROUPS`` (every model had these eight before named parameters)
SHIPPED_GROUPS = PRESET_GROUPS
#: slices that are not model parameters (the prior's hyperparameters, fit.problem.finalize)
_HYPER = ("sigma", "mu")
#: the scalar groups of a layout that is a plain dict (an older caller): v0.7.x's
_LEGACY_SCALARS = ("tf_scale", *AUX_SCALAR_GROUPS)


class Layout(dict):
    """θ's layout: group id -> slice, in θ order, plus which groups are scalars and their table entries.

    A dict, so ``layout["A_i"]`` and ``layout.items()`` work as the slices dict did.

    Attributes:
        scalars (frozenset): Groups held as one float (global groups whose start value is a scalar).
        groups (dict): group id -> ``parameter_table.Group`` (empty when the layout was built without a table).
    """

    def __init__(self, items=(), *, scalars=(), groups=None):
        super().__init__(items)
        self.scalars = frozenset(scalars)
        self.groups = dict(groups or {})

    def __reduce__(self):  # pickles with its attributes (workers, model_spec)
        return (_layout, (list(self.items()), sorted(self.scalars), self.groups))

    def copy(self) -> "Layout":
        return Layout(self.items(), scalars=self.scalars, groups=self.groups)

    def is_scalar(self, gid: str) -> bool:
        return gid in self.scalars

    def tagged(self, tag: str) -> list[str]:
        """The groups of θ with ``tag``, in θ order (groups without a table entry have no tags)."""
        return [g for g in self if g in self.groups and tag in self.groups[g].tags]

    def one(self, tag: str):
        """The group with ``tag`` (None when θ has none; an error when it has more than one)."""
        hits = self.tagged(tag)
        if len(hits) > 1:
            raise KeyError(f"θ has {len(hits)} groups tagged {tag!r} ({hits}); exactly one is needed here")
        return hits[0] if hits else None

    def model_groups(self) -> list[str]:
        """The groups of θ that are model parameters (not the prior's hyperparameters)."""
        return [g for g in self if g not in _HYPER]


def _layout(items, scalars, groups):
    return Layout(items, scalars=scalars, groups=groups)


def scalars_of(slices) -> frozenset:
    """The scalar groups of a layout (a plain dict: v0.7.x's tf_scale and λ)."""
    if isinstance(slices, Layout):
        return slices.scalars
    return frozenset(k for k in _LEGACY_SCALARS if k in slices)


def declared_groups(defaults) -> list:
    """The mechanism file's own parameter groups among ``defaults`` (model.mechanism ``declared``), in order."""
    return [k for k in defaults if k not in PRESET_GROUPS and k not in AUX_SCALAR_GROUPS]


class SlicesDeprecationWarning(DeprecationWarning):
    """``Problem.slices`` and a group literal such as ``slices["c_k"]``: use ``Problem.layout`` and its tags."""


def deprecated_slices(layout):
    """``Problem.slices``: the layout, with a DeprecationWarning (the changelog's "named parameters")."""
    warnings.warn("Problem.slices is deprecated: use Problem.layout (group -> slice, with tagged()/one()) and the "
                  "parameter names; a preset's groups keep their names", SlicesDeprecationWarning, stacklevel=3)
    return layout
LAMBDA_BOUNDS = (1e-6, 1.0)


def _to_raw(y, index=None):
    """Physical -> raw: ln (parameterisation "log", T1.1) or the previous numba inverse softplus (default); a
    parameter with its own coordinate (``parameterisation.Coordinates``, at θ positions ``index``) takes it."""
    from phoskintime.networkmodel.model import parameterisation as P

    out = np.log(np.asarray(y, dtype=float)) if P.is_log() else inv_softplus(y)
    return out if P.get_coordinates() is None else P._override(out, np.asarray(y, dtype=float), index, False)


def _to_phys(x, index=None):
    """Raw -> physical: exp (parameterisation "log", T1.1) or the previous numba softplus (default); a parameter with
    its own coordinate (at θ positions ``index``) takes it."""
    from phoskintime.networkmodel.model import parameterisation as P

    out = np.exp(np.asarray(x, dtype=float)) if P.is_log() else softplus(x)
    return out if P.get_coordinates() is None else P._override(out, np.asarray(x, dtype=float), index, True)


def coordinates_of(groups, sizes, entries):
    """The per-parameter coordinates of θ's model part (``parameterisation.Coordinates``): each position takes its
    group's ``parameterisation`` (``Group.parameterisation``; "" = the run's mode) and, for logit, ``interval``."""
    from phoskintime.networkmodel.model import parameterisation as P

    kinds, a, b = [], [], []
    for k in groups:
        g = entries.get(k)
        kind = getattr(g, "parameterisation", "") if g is not None else ""
        lo, hi = (tuple(getattr(g, "interval", ()) or ()) + (np.nan, np.nan))[:2] if g is not None else (np.nan,) * 2
        kinds += [kind] * sizes[k]
        a += [lo] * sizes[k]
        b += [hi] * sizes[k]
    return P.Coordinates(kinds, a, b)


def theta_order(defaults, table=None) -> list:
    """The groups of θ in order: the table's groups that ``defaults`` has (table order), then the fitted λ, then the
    rest of ``defaults`` in its order. Without a table: v0.7.x's rule (``PRESET_GROUPS`` present, λ, the rest)."""
    if table is not None:
        head = [g.id for g in table.groups if g.id in defaults and g.id not in AUX_SCALAR_GROUPS]
    else:
        head = [g for g in PRESET_GROUPS if g in defaults]
    aux = [k for k in AUX_SCALAR_GROUPS if k in defaults]
    rest = [k for k in defaults if k not in head and k not in aux]
    return head + aux + rest


def init_raw_params(defaults, custom_bounds=None, *, table=None):
    """Build the raw optimizer vector, the layout of the parameter groups and the raw bounds.

    The groups are those of ``defaults``, in `theta_order` (the parameter table's order, then ``lambda_kin`` /
    ``lambda_tf`` if present (weight_smoothing_estimate, LK-1), then the rest). For the shipped families this is
    v0.7.x's order: ``A_i``, ``B_i``, ``C_i``, ``D_i``, ``E_i``, ``c_k``, ``tf_scale``, ``Dp_i``, then λ. Physical
    values and bounds are converted to raw coordinates; every element of a group gets the group's bounds. The lambda
    groups default to ``LAMBDA_BOUNDS`` when ``custom_bounds`` has none. A group whose start value is a scalar is a
    scalar of the layout (``Layout.scalars``; tf_scale, λ).

    Args:
        defaults (dict): Physical starting values per group.
        custom_bounds (dict | None): Physical ``(min, max)`` per group, from the mechanism file's bound rules (utils.mechanism_bounds; N2).
        table (parameter_table.ParameterTable | None): The model's table (θ order and the groups' entries).

    Returns:
        tuple: (theta0, layout, xl, xu): raw start vector (np.ndarray), `Layout`, raw lower and upper bounds
            (np.ndarray).

    Raises:
        ValueError: A group has no bounds, the vector and bound shapes differ, or ``alpha``/``beta`` would be optimized.
    """
    if custom_bounds is None:
        custom_bounds = {}
    from phoskintime.networkmodel.model import parameterisation as P

    # the per-parameter coordinates first: the conversions below take them by θ position
    groups = theta_order(defaults, table)
    entries = {} if table is None else {g.id: g for g in table.with_aux(groups).groups if g.id in groups}
    sizes = {k: int(np.atleast_1d(np.asarray(defaults[k])).size) for k in groups}
    P.set_coordinates(coordinates_of(groups, sizes, entries))

    vecs = []  # List to hold flattened raw parameter arrays
    slices = {}  # Dictionary to store slice indices for retrieval
    bounds = []  # List of (min, max) tuples for every element
    curr = 0  # Current index pointer in the flat vector

    # 1. Iterate over array-based parameters (Genes/Proteins)
    # These are vectors of length N (number of proteins)
    for k in groups:
        # Transform Physical -> Raw
        raw = _to_raw(np.atleast_1d(np.asarray(defaults[k], dtype=float)), slice(curr, None))
        vecs.append(raw)

        # Record the slice for this parameter group
        length = len(raw)
        slices[k] = slice(curr, curr + length)
        curr += length

        # Physical bounds come from the mechanism file's bound rules (N2); there is no config fallback.
        if k in AUX_SCALAR_GROUPS and k not in custom_bounds:
            custom_bounds = {**custom_bounds, k: LAMBDA_BOUNDS}
        if k not in custom_bounds and length == 0:  # a group without an element (no kinase: no c_k) has no bounds
            continue
        if k not in custom_bounds:
            raise ValueError(f"No bounds for parameter group {k!r}: pass utils.mechanism_bounds(...)[0] as custom_bounds "
                             "(see KNOWN_ISSUES.md N2).")
        phys_min, phys_max = custom_bounds[k]

        # Convert physical bounds to raw (softplus-inverse) space
        # We assume bounds are uniform for all elements in the vector 'k'
        raw_min = _to_raw(np.array([phys_min]), [slices[k].start])[0]
        raw_max = _to_raw(np.array([phys_max]), [slices[k].start])[0]
        g = entries.get(k)
        if getattr(g, "parameterisation", "") and not (np.isfinite(raw_min) and np.isfinite(raw_max)):
            raise ValueError(f"parameter group {k!r}: its bounds [{phys_min:g}, {phys_max:g}] give raw bounds "
                             f"[{raw_min:g}, {raw_max:g}] in its coordinate "
                             f"({getattr(g, 'parameterisation', '') or P.get_mode()}"
                             + (f" on {list(g.interval)}" if getattr(g, "interval", ()) else "") + "); "
                             "a logit group's bounds must lie strictly inside its interval")

        # Extend bounds list for every element in this parameter vector
        bounds.extend([(raw_min, raw_max)] * length)

    # 2. Assemble final vectors
    theta0 = np.concatenate(vecs)
    xl = np.array([b[0] for b in bounds], dtype=float)
    xu = np.array([b[1] for b in bounds], dtype=float)

    if theta0.shape != xl.shape or theta0.shape != xu.shape:
        raise ValueError(f"theta0/xl/xu shape mismatch: {theta0.shape}, {xl.shape}, {xu.shape}")
    if "alpha" in slices or "beta" in slices:
        raise ValueError("alpha/beta are network construction weights and must not be optimized in theta.")

    layout = Layout(slices.items(), scalars=[k for k in groups if np.ndim(defaults[k]) == 0], groups=entries)
    return theta0, layout, xl, xu


def unpack_params(theta, slices):
    """Unpack a raw optimizer vector into physical parameter arrays.

    Args:
        theta (array): Raw optimizer vector.
        slices (Layout | dict): Group -> slice, from `init_raw_params`.

    Returns:
        dict: group -> physical values for every model group of the layout: an array, or a float for a scalar group
            (``Layout.scalars``; tf_scale and the fitted λ). The prior's hyperparameters are left out.
    """
    scalars = scalars_of(slices)
    out = {}
    for k, sl in slices.items():
        if k in _HYPER:
            continue
        v = _to_phys(theta[sl], sl)
        out[k] = v[0] if k in scalars else v
    return out
