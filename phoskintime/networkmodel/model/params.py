"""Build the raw optimizer vector with its slices and bounds, and unpack a raw vector into physical parameters.

Entry points: `init_raw_params` and `unpack_params`. Raw coordinates follow `phoskintime.networkmodel.model.parameterisation` (log or
softplus). Depends on `phoskintime.networkmodel.utils` (softplus) and `phoskintime.networkmodel.model.parameterisation`.
"""

import numpy as np

from phoskintime.networkmodel.utils import inv_softplus, softplus

# Optional scalar groups after Dp_i: the weight-smoothing λ of W and of the TF matrix when they are fitted
# (weight_smoothing_estimate, LK-1), with their physical box.
AUX_SCALAR_GROUPS = ("lambda_kin", "lambda_tf")
#: the eight groups of every model, in θ order
SHIPPED_GROUPS = ("A_i", "B_i", "C_i", "D_i", "E_i", "c_k", "tf_scale", "Dp_i")
#: slices that are not model parameters (the prior's hyperparameters, fit.problem.finalize)
_HYPER = ("sigma", "mu")


def declared_groups(defaults) -> list:
    """The mechanism file's own parameter groups among ``defaults`` (model.mechanism ``declared``), in order."""
    return [k for k in defaults if k not in SHIPPED_GROUPS and k not in AUX_SCALAR_GROUPS]
LAMBDA_BOUNDS = (1e-6, 1.0)


def _to_raw(y):
    """Physical -> raw: ln (parameterisation "log", T1.1) or the previous numba inverse softplus (default)."""
    from phoskintime.networkmodel.model import parameterisation as P

    return np.log(np.asarray(y, dtype=float)) if P.is_log() else inv_softplus(y)


def _to_phys(x):
    """Raw -> physical: exp (parameterisation "log", T1.1) or the previous numba softplus (default)."""
    from phoskintime.networkmodel.model import parameterisation as P

    return np.exp(np.asarray(x, dtype=float)) if P.is_log() else softplus(x)


def init_raw_params(defaults, custom_bounds=None):
    """Build the raw optimizer vector, the slice of every parameter group and the raw bounds.

    Groups, in order: ``A_i``, ``B_i``, ``C_i``, ``D_i``, ``E_i``, ``c_k``, ``tf_scale``, ``Dp_i``, then
    ``lambda_kin`` / ``lambda_tf`` if present in ``defaults`` (weight_smoothing_estimate, LK-1). Physical values and
    bounds are converted to raw coordinates; every element of a group gets the group's bounds. The lambda groups default
    to ``LAMBDA_BOUNDS`` when ``custom_bounds`` has none.

    Args:
        defaults (dict): Physical starting values per group.
        custom_bounds (dict | None): Physical ``(min, max)`` per group, from calculate_bio_bounds (N2).

    Returns:
        tuple: (theta0, slices, xl, xu): raw start vector (np.ndarray), group -> slice (dict), raw lower and upper
            bounds (np.ndarray).

    Raises:
        ValueError: A group has no bounds, the vector and bound shapes differ, or ``alpha``/``beta`` would be optimized.
    """
    if custom_bounds is None:
        custom_bounds = {}

    vecs = []  # List to hold flattened raw parameter arrays
    slices = {}  # Dictionary to store slice indices for retrieval
    bounds = []  # List of (min, max) tuples for every element
    curr = 0  # Current index pointer in the flat vector

    # 1. Iterate over array-based parameters (Genes/Proteins)
    # These are vectors of length N (number of proteins)
    groups = list(SHIPPED_GROUPS)
    groups += [k for k in AUX_SCALAR_GROUPS if k in defaults]  # weight_smoothing_estimate (LK-1): λ_kin, λ_tf
    groups += declared_groups(defaults)  # the mechanism file's own groups (after every shipped one)
    for k in groups:
        # Transform Physical -> Raw
        raw = _to_raw(np.atleast_1d(np.asarray(defaults[k], dtype=float)))
        vecs.append(raw)

        # Record the slice for this parameter group
        length = len(raw)
        slices[k] = slice(curr, curr + length)
        curr += length

        # Physical bounds come from calculate_bio_bounds (N2); there is no config fallback.
        if k in AUX_SCALAR_GROUPS and k not in custom_bounds:
            custom_bounds = {**custom_bounds, k: LAMBDA_BOUNDS}
        if k not in custom_bounds:
            raise ValueError(f"No bounds for parameter group {k!r}: pass calculate_bio_bounds(...) as custom_bounds "
                             "(see KNOWN_ISSUES.md N2).")
        phys_min, phys_max = custom_bounds[k]

        # Convert physical bounds to raw (softplus-inverse) space
        # We assume bounds are uniform for all elements in the vector 'k'
        raw_min = _to_raw(np.array([phys_min]))[0]
        raw_max = _to_raw(np.array([phys_max]))[0]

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

    return theta0, slices, xl, xu


def unpack_params(theta, slices):
    """Unpack a raw optimizer vector into physical parameter arrays.

    Args:
        theta (array): Raw optimizer vector.
        slices (dict): Group -> slice, from `init_raw_params`.

    Returns:
        dict: ``c_k``, ``A_i``, ``B_i``, ``C_i``, ``D_i``, ``Dp_i``, ``E_i`` (arrays), ``tf_scale`` and, when present,
            ``lambda_kin`` / ``lambda_tf`` (scalars).
    """
    return {
        "c_k": _to_phys(theta[slices["c_k"]]),
        "A_i": _to_phys(theta[slices["A_i"]]),
        "B_i": _to_phys(theta[slices["B_i"]]),
        "C_i": _to_phys(theta[slices["C_i"]]),
        "D_i": _to_phys(theta[slices["D_i"]]),
        "Dp_i": _to_phys(theta[slices["Dp_i"]]),
        "E_i": _to_phys(theta[slices["E_i"]]),
        "tf_scale": _to_phys(theta[slices["tf_scale"]])[0],
        **{k: _to_phys(theta[slices[k]])[0] for k in AUX_SCALAR_GROUPS if k in slices},
        **{k: _to_phys(theta[slices[k]]) for k in slices if k not in SHIPPED_GROUPS and k not in AUX_SCALAR_GROUPS
           and k not in _HYPER},
    }
