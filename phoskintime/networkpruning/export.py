"""Export of a network-pruning result to CSV, JSON and ``.npz`` files (``export_preprocessing_result``)."""
from __future__ import annotations
import logging
from pathlib import Path
import json
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _base(output_dir, subdir="networkpruning"):
    """``<output_dir>/tables/<subdir>`` via the result-directory contract, else ``<output_dir>/<subdir>`` (created)."""
    try:
        from phoskintime.common.results import ensure_result_dir
        paths = ensure_result_dir(output_dir)
        root = paths["tables"] / subdir
    except Exception as exc:  # noqa: BLE001 - the tables still go somewhere, said in the log
        root = Path(output_dir) / subdir
        logger.warning("[networkpruning] no result-directory layout in %s (%s): tables go to %s", output_dir, exc, root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def export_preprocessing_result(result, output_dir, *, labels=None, output_subdir="networkpruning", include_csv=True,
                                include_sparse_tensor=True):
    """Write the tables of a pruning result.

    With ``include_csv``: ``discovered_hyperedges.csv``, ``retained_triplets.csv``, ``motif_table.csv`` and
    ``identifiability_diagnostics.csv`` (when present) and ``summary_statistics.json``. With
    ``include_sparse_tensor``: ``sparse_theta_indices_values.csv`` and ``sparse_theta.npz``.

    Args:
        result (NetworkPreprocessingResult): Pruning result.
        output_dir (str | Path): Result directory; files go to ``<output_dir>/tables/<output_subdir>``.
        labels: Accepted, not used.
        output_subdir (str): Subfolder name.
        include_csv (bool): Write the CSV tables and the summary.
        include_sparse_tensor (bool): Write the sparse tensor.

    Returns:
        dict: Output name to written path.
    """
    root = _base(output_dir, output_subdir);
    enc = result.encoded;
    paths = {}

    def trip_df(t):
        alpha_by_key = {(int(k), int(s), int(sub)): float(a) for k, s, sub, a in
                        zip(enc.kinase_ids, enc.site_ids, enc.substrate_ids, enc.edge_weight)}
        return pd.DataFrame({"kinase_id": np.asarray(t.kinase_ids), "site_id": np.asarray(t.site_ids),
                             "substrate_id": np.asarray(t.substrate_ids),
                             "kinase": [enc.kinase_labels[int(i)] for i in np.asarray(t.kinase_ids)],
                             "site": [enc.site_labels[int(i)] for i in np.asarray(t.site_ids)],
                             "substrate": [enc.substrate_labels[int(i)] for i in np.asarray(t.substrate_ids)],
                             "alpha": [alpha_by_key[(int(k), int(s), int(sub))] for k, s, sub in
                                       zip(np.asarray(t.kinase_ids), np.asarray(t.site_ids),
                                           np.asarray(t.substrate_ids))], "score": np.asarray(t.score),
                             "support_count": np.asarray(t.support_count), "flags": np.asarray(t.flags)})

    if include_csv:
        for name, t in [("discovered_hyperedges", result.discovered), ("retained_triplets", result.pruned)]:
            p = root / f"{name}.csv";
            trip_df(t).to_csv(p, index=False);
            paths[name] = p
    if include_sparse_tensor:
        p = root / "sparse_theta_indices_values.csv";
        trip_df(result.pruned).assign(theta_value=np.asarray(result.theta.values)).to_csv(p, index=False);
        paths["theta_csv"] = p
        p = root / "sparse_theta.npz";
        np.savez_compressed(p, indices=np.asarray(result.theta.indices), values=np.asarray(result.theta.values),
                            shape=np.asarray(result.theta.shape));
        paths["theta_npz"] = p
    if include_csv and result.motifs is not None:
        m = result.motifs;
        p = root / "motif_table.csv"
        motif_data = {"motif_type": np.asarray(m.motif_type), "node_a": np.asarray(m.node_a),
                      "node_b": np.asarray(m.node_b), "node_c": np.asarray(m.node_c),
                      "edge_mask": np.asarray(m.edge_mask), "score": np.asarray(m.score)}
        if getattr(m, "node_labels", ()):
            motif_data.update({
                "node_a_label": [m.node_labels[int(i)] for i in np.asarray(m.node_a)],
                "node_b_label": [m.node_labels[int(i)] for i in np.asarray(m.node_b)],
                "node_c_label": [m.node_labels[int(i)] for i in np.asarray(m.node_c)],
            })
        pd.DataFrame(motif_data).to_csv(p, index=False);
        paths["motifs"] = p
    if include_csv and result.identifiability is not None:
        d = result.identifiability;
        p = root / "identifiability_diagnostics.csv";
        pd.DataFrame({"retained_param_mask": np.asarray(d.retained_param_mask), "group_id": np.asarray(d.group_id),
                      "redundancy_score": np.asarray(d.redundancy_score),
                      "design_column_norm": np.asarray(d.design_column_norm)}).to_csv(p, index=False);
        paths["identifiability"] = p
    if include_csv:
        p = root / "summary_statistics.json";
        p.write_text(json.dumps(result.summary, indent=2, sort_keys=True) + "\n");
        paths["summary"] = p
    return paths
