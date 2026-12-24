"""Build the kinase-to-site weight matrix W and the TF regulatory matrix from interaction tables and the network index.

Entry points: `build_W_parallel` (sites × kinases, alpha-weighted), `tf_edge_weights` and `build_tf_matrix`
(targets × TFs). Depends on `phoskintime.networkmodel.run.config` (``RESULTS_DIR`` for the logger).

See Also:
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
"""

import re
import multiprocessing as mp

import pandas as pd
from scipy import sparse

from sbmlsim.progress import activity
from phoskintime.config.logconf import setup_logger

logger = setup_logger()


def site_key(site: str) -> int:
    """Return the residue number of a phosphorylation site label (the first integer in it), used to sort sites.

    Args:
        site (str): Site label, e.g. ``"S_15"``.

    Returns:
        int: The first run of digits in ``site``.

    Raises:
        ValueError: ``site`` contains no digits.
    """
    m = re.search(r"\d+", site)
    if m is None:
        raise ValueError(f"Invalid site format: {site}")
    return int(m.group())


def _build_single_W(args):
    """Build one protein's block of W: rows are its sites sorted by `site_key` (the list is sorted in place), columns
    kinases, entries the ``alpha`` of each (site, kinase) interaction (1.0 if absent). Interactions with a site or
    kinase not in the index are skipped.
    """
    p, interactions, sites_i, k2i, n_kinases = args

    # Sort sites for consistent row ordering
    sites_i.sort(key=site_key)

    # Filter interactions for this protein
    sub = interactions[interactions["protein"] == p]

    # Map site name -> local row index
    site_map = {s: r for r, s in enumerate(sites_i)}

    rows, cols, data = [], [], []

    for _, r in sub.iterrows():
        # Only add if site and kinase are valid in our index
        if r["psite"] in site_map and r["kinase"] in k2i:
            rows.append(site_map[r["psite"]])
            cols.append(k2i[r["kinase"]])

            # --- CRITICAL FIX: Use the 'alpha' column ---
            # Default to 1.0 if missing, but it should be there from load_data
            # Weight represents the base catalytic efficiency or affinity.
            weight = float(r.get("alpha", 1.0))
            data.append(weight)

    # Use the 'data' list instead of np.ones
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(sites_i), n_kinases))


def build_W_parallel(interactions: pd.DataFrame, idx, n_cores=4) -> sparse.csr_matrix:
    """Build the global kinase-to-site weight matrix W, one protein block at a time, in a process pool.

    Args:
        interactions (pd.DataFrame): Kinase-site interactions (``protein``, ``psite``, ``kinase``, ``alpha``).
        idx (Index): Network index (``proteins``, ``sites``, ``k2i``, ``kinases``).
        n_cores (int): Worker processes; <= 1 builds serially.

    Returns:
        sparse.csr_matrix: Sites (all proteins stacked in index order, sites sorted by `site_key`) × kinases.
    """
    logger.info(f"[Model] Building W matrices in parallel using {n_cores} cores...")

    # Prepare tasks
    # interactions df now contains the 'alpha' column from load_data
    tasks = [
        (p, interactions, idx.sites[i], idx.k2i, len(idx.kinases))
        for i, p in enumerate(idx.proteins)
    ]

    # One activity over the protein blocks, advanced as each comes back. `imap` rather than `map` so the parent
    # sees them arrive instead of waiting for the whole pool; it keeps the order of the tasks, which `vstack`
    # below depends on (`imap_unordered` would scramble the row blocks).
    with activity("matrix", f"W blocks of {len(tasks)} proteins", total=len(tasks),
                  workers=max(1, int(n_cores))) as act:
        W_list = []
        blocks = map(_build_single_W, tasks) if n_cores <= 1 else None
        if blocks is None:
            from phoskintime.common.workers import require_importable_main, single_threaded_children

            require_importable_main()
            with single_threaded_children(), mp.Pool(n_cores) as pool:
                for block in pool.imap(_build_single_W, tasks):
                    W_list.append(block)
                    act.advance()
        else:
            for block in blocks:
                W_list.append(block)
                act.advance()

    logger.info("[Model] Stacking Global W matrix...")
    return sparse.vstack(W_list).tocsr()


def tf_edge_weights(tf_net, tf_beta_map=None):
    """Return the weight of every TF edge (row order of ``tf_net``).

    This is the one rule build_tf_matrix and the weight smoothing share.

    Without a ``sign`` column (tf_sign_source "beta", the legacy reading): α·β(TF), signed by the TF-level β
    (.mx/reports/ALPHA_BETA_review.md: β is a share inside TFOpt's TF activity, so its sign as a mode of regulation is
    an assumption). With a ``sign`` column (tf_sign_source "network" / "none"): sign·α·|β(TF)|, the sign of the edge
    (CollecTRI's mode of regulation, or +1). β of the TF named on the edge; 1.0 for a TF without a TF-level β. α is
    1.0 when ``tf_net`` has no ``alpha`` column.

    Args:
        tf_net (pd.DataFrame | None): TF edges (``tf``, ``target``, optional ``alpha`` and ``sign``).
        tf_beta_map (dict | None): TF -> TF-level β.

    Returns:
        np.ndarray: One weight per edge (empty for no edges).
    """
    import numpy as np

    tf_beta_map = tf_beta_map or {}
    if tf_net is None or len(tf_net) == 0:
        return np.zeros(0)
    alpha = (tf_net["alpha"].to_numpy(float) if "alpha" in tf_net.columns else np.ones(len(tf_net)))
    beta = np.array([float(tf_beta_map.get(t, 1.0)) for t in tf_net["tf"]], dtype=float)
    if "sign" in tf_net.columns:
        return tf_net["sign"].to_numpy(float) * alpha * np.abs(beta)
    return alpha * beta


def build_tf_matrix(tf_net, idx, tf_beta_map=None, kin_beta_map=None):
    """Build the TF regulatory matrix (targets × TFs, both indexed by idx.p2i) with weights from tf_edge_weights.

    Edges whose TF or target is not in the index are skipped; a negative weight acts as repression in the RHS.
    ``kin_beta_map`` is accepted for older callers and unused.

    Args:
        tf_net (pd.DataFrame | None): TF edges.
        idx (Index): Network index (``p2i``, ``N``).
        tf_beta_map (dict | None): TF -> TF-level β.
        kin_beta_map (Any): Unused.

    Returns:
        sparse.csr_matrix: Shape (idx.N, idx.N).
    """
    rows, cols, data = [], [], []
    if tf_net is not None and len(tf_net):
        weights = tf_edge_weights(tf_net, tf_beta_map)
        for (tf, target), weight in zip(zip(tf_net["tf"], tf_net["target"]), weights):
            if tf in idx.p2i and target in idx.p2i:
                rows.append(idx.p2i[target])
                cols.append(idx.p2i[tf])
                data.append(float(weight))  # signed: a negative weight acts as repression in the RHS
    return sparse.csr_matrix((data, (rows, cols)), shape=(idx.N, idx.N))
