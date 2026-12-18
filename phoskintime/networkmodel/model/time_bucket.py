"""Numba kernels for a piecewise-constant (time-bucketed) kinase input.

`build_S_cache_into` fills the per-site, per-bucket weighted sum of kinase activities from a CSR weight matrix;
`kin_eval_step` returns the kinase input column of the bucket that contains a time point.

See Also:
    - [Numba](https://github.com/numba/numba) ([Lam et al. 2015](https://doi.org/10.1145/2833157.2833162)):
      [docs](https://numba.readthedocs.io/en/stable/), [tutorial](https://numba.readthedocs.io/en/stable/user/5minguide.html)
"""

import numpy as np
from numba import njit, prange


@njit(cache=True, nogil=True, parallel=True)
def build_S_cache_into(S_out, W_indptr, W_indices, W_data, kin_Kmat, c_k):
    """Fill ``S_out`` in place with the weighted kinase input per site and time bucket.

    For each row i (site) and bucket b: ``S_out[i, b] = sum_p W_data[p] * kin_Kmat[k, b] * c_k[k]`` over the
    stored entries p of row i of the CSR matrix W, with ``k = W_indices[p]``. Rows are processed in parallel (numba
    ``prange``).

    Args:
        S_out (np.ndarray): Output, shape (n_rows, n_bins); overwritten.
        W_indptr (np.ndarray): CSR row pointers of the site-by-kinase weight matrix.
        W_indices (np.ndarray): CSR column (kinase) indices.
        W_data (np.ndarray): CSR weights.
        kin_Kmat (np.ndarray): Kinase values per kinase and bucket, shape (n_kinases, n_bins).
        c_k (np.ndarray): Per-kinase multiplier, length n_kinases.
    """
    n_rows = S_out.shape[0]
    n_bins = S_out.shape[1]
    for i in prange(n_rows):
        row_start = W_indptr[i]
        row_end = W_indptr[i + 1]
        # For every time bucket b...
        for b in range(n_bins):
            s = 0.0
            # ...compute the weighted sum of kinase activities acting on site i
            for p in range(row_start, row_end):
                k = W_indices[p]
                s += W_data[p] * (kin_Kmat[k, b] * c_k[k])
            S_out[i, b] = s


@njit(cache=True, nogil=True)
def kin_eval_step(t, grid, Kmat):
    """Return the kinase input column of the time bucket that contains ``t`` (step interpolation).

    Times at or before ``grid[0]`` use the first column, times at or after ``grid[-1]`` the last; otherwise the column
    of the last grid point ``<= t``.

    Args:
        t (float): Time.
        grid (np.ndarray): Increasing bucket start times.
        Kmat (np.ndarray): Values per kinase and grid point, shape (n_kinases, len(grid)).

    Returns:
        np.ndarray: A copy of the selected column, length n_kinases.
    """
    if t <= grid[0]:
        return Kmat[:, 0].copy()
    if t >= grid[-1]:
        return Kmat[:, -1].copy()

    # Binary search to find the correct time bucket
    j = np.searchsorted(grid, t, side="right") - 1
    if j < 0:
        j = 0
    if j >= grid.size:
        j = grid.size - 1
    return Kmat[:, j].copy()
