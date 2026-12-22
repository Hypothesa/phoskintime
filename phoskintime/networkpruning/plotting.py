"""Summary plots of a network-pruning result (``plot_preprocessing_result``)."""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


def _plot_dir(output_dir, subdir="networkpruning"):
    """``<output_dir>/plots/<subdir>`` via the result-directory contract, else ``<output_dir>/<subdir>/plots``."""
    try:
        from phoskintime.common.results import ensure_result_dir
        root = ensure_result_dir(output_dir)["plots"] / subdir
    except Exception as exc:  # noqa: BLE001 - the plots still go somewhere, said in the log
        root = Path(output_dir) / subdir / "plots"
        logger.warning("[networkpruning] no result-directory layout in %s (%s): plots go to %s", output_dir, exc, root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def plot_preprocessing_result(result, output_dir, *, style="paper", output_subdir="networkpruning"):
    """Write PNG summary plots of a pruning result (200 dpi).

    Plots: score histogram of the discovered triplets, retained vs removed counts, kinase degree histogram of the
    retained triplets, tensor nonzeros vs dense size, motif count and (if present) the redundancy histogram.

    Args:
        result (NetworkPreprocessingResult): Pruning result.
        output_dir (str | Path): Result directory; plots go to ``<output_dir>/plots/<output_subdir>``.
        style (str): Accepted, not used.
        output_subdir (str): Subfolder name.

    Returns:
        dict: Plot name to written path.
    """
    import matplotlib.pyplot as plt
    root = _plot_dir(output_dir, output_subdir);
    paths = {}
    scores = np.asarray(result.discovered.score)
    fig, ax = plt.subplots();
    ax.hist(scores, bins=min(30, max(1, len(scores))));
    ax.set_title("Hyperedge score distribution");
    ax.set_xlabel("score");
    ax.set_ylabel("count");
    p = root / "hyperedge_score_distribution.png";
    fig.savefig(p, dpi=200, bbox_inches="tight");
    plt.close(fig);
    paths["scores"] = p
    fig, ax = plt.subplots();
    ax.bar(["retained", "removed"], [result.summary["n_retained"], result.summary["n_pruned"]]);
    ax.set_title("Retained vs removed triplets");
    p = root / "retained_vs_removed_triplets.png";
    fig.savefig(p, dpi=200, bbox_inches="tight");
    plt.close(fig);
    paths["retained_removed"] = p
    deg = np.bincount(np.asarray(result.pruned.kinase_ids),
                      minlength=len(result.encoded.kinase_labels)) if result.pruned.kinase_ids.size else np.array([])
    fig, ax = plt.subplots();
    ax.hist(deg, bins=min(20, max(1, len(deg))));
    ax.set_title("Kinase degree distribution");
    p = root / "degree_distribution.png";
    fig.savefig(p, dpi=200, bbox_inches="tight");
    plt.close(fig);
    paths["degree"] = p
    fig, ax = plt.subplots();
    ax.bar(["nnz", "dense size"], [result.summary["tensor_nnz"], np.prod(result.theta.shape)]);
    ax.set_title("Sparse tensor summary");
    p = root / "sparse_tensor_summary.png";
    fig.savefig(p, dpi=200, bbox_inches="tight");
    plt.close(fig);
    paths["tensor"] = p
    fig, ax = plt.subplots();
    ax.bar(["motifs"], [result.summary["n_motifs"]]);
    ax.set_title("Motif count summary");
    p = root / "motif_count_summary.png";
    fig.savefig(p, dpi=200, bbox_inches="tight");
    plt.close(fig);
    paths["motifs"] = p
    if result.identifiability is not None:
        fig, ax = plt.subplots();
        ax.hist(np.asarray(result.identifiability.redundancy_score), bins=10);
        ax.set_title("Identifiability diagnostics");
        p = root / "identifiability_diagnostics.png";
        fig.savefig(p, dpi=200, bbox_inches="tight");
        plt.close(fig);
        paths["identifiability"] = p
    return paths
