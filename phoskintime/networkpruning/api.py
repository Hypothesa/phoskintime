"""Pipeline of the network pruning: encode, score, prune, sparse tensor, motifs, identifiability, export.

numpy throughout (``phoskintime.networkpruning.kernels``). Entry points: ``preprocess_network`` (one call for
the whole pipeline) and ``preprocess_networkmodel_frames`` (the form the network model uses).
"""
from __future__ import annotations
from pathlib import Path
import logging

import numpy as np
import pandas as pd
from .dataclasses import (
    EncodedNetwork,
    IdentifiabilityDiagnostics,
    MotifTable,
    NetworkPreprocessingConfig,
    NetworkPreprocessingResult,
    SparseThetaTensor,
    TripletTable,
)
from .io_adapters import encode_kinase_network
from .kernels import (feed_forward_motifs, identifiability_kernel, pruning_flags, score_triplets,
                      sparse_indices_values, top_k_keep)


def discover_hyperedges(encoded: EncodedNetwork, config: NetworkPreprocessingConfig) -> TripletTable:
    """Score every encoded kinase -> (substrate, site) triplet (``kernels.score_triplets``).

    Args:
        encoded (EncodedNetwork): Encoded kinase network.
        config (NetworkPreprocessingConfig): Settings (not used by this step).

    Returns:
        TripletTable: All triplets with their scores and support counts; flags are zero.
    """
    score = score_triplets(encoded.edge_weight, encoded.support_count, encoded.site_observed, encoded.kinase_observed,
                           encoded.kinase_node_ids, encoded.substrate_node_ids)
    return TripletTable(encoded.kinase_ids, encoded.site_ids, encoded.substrate_ids, score, encoded.support_count,
                        np.zeros_like(encoded.support_count, dtype=np.uint32))


def prune_triplets(triplets: TripletTable, encoded: EncodedNetwork, config: NetworkPreprocessingConfig) -> TripletTable:
    """Keep the triplets without pruning flags (``kernels.pruning_flags``).

    The score threshold is ``max(discovery_threshold, min_triplet_score)``. If more than ``max_triplets`` remain,
    only that many with the highest scores are kept.

    Args:
        triplets (TripletTable): Scored triplets.
        encoded (EncodedNetwork): Encoded network (observation masks and node ids).
        config (NetworkPreprocessingConfig): Thresholds and switches.

    Returns:
        TripletTable: The retained triplets (their ``flags`` are all zero).
    """
    flags = pruning_flags(triplets.score, triplets.support_count, encoded.site_observed, encoded.kinase_observed,
                          encoded.kinase_node_ids, encoded.substrate_node_ids,
                          float(max(config.discovery_threshold, config.min_triplet_score)),
                          int(config.min_support_count), bool(config.prune_self_loops),
                          bool(config.prune_missing_observations))
    keep = top_k_keep(flags == 0, triplets.score, config.max_triplets)
    return TripletTable(triplets.kinase_ids[keep], triplets.site_ids[keep], triplets.substrate_ids[keep],
                        triplets.score[keep], triplets.support_count[keep], flags[keep])


def build_sparse_theta(triplets: TripletTable, shape: tuple[int, int, int]) -> SparseThetaTensor:
    """Sparse (kinase, site, substrate) tensor of the triplet scores.

    Args:
        triplets (TripletTable): Retained triplets.
        shape (tuple[int, int, int]): Number of kinases, sites and substrates.

    Returns:
        SparseThetaTensor: COO indices (n, 3) and score values.
    """
    idx, val = sparse_indices_values(triplets.kinase_ids, triplets.site_ids, triplets.substrate_ids, triplets.score)
    return SparseThetaTensor(idx, val, shape)


def _common_node_edges(triplets: TripletTable, encoded: EncodedNetwork) -> tuple[
    list[int], list[int], list[float], tuple[str, ...]]:
    """Map motif edges from independent kinase/substrate IDs into one protein namespace.

    Args:
        triplets (TripletTable): Triplets whose kinase -> substrate edges are mapped.
        encoded (EncodedNetwork): Encoded network with the label tuples.

    Returns:
        tuple: Source node ids, target node ids, scores and the sorted node labels.
    """
    node_labels = tuple(sorted(set(encoded.kinase_labels) | set(encoded.substrate_labels)))
    node_id = {label: i for i, label in enumerate(node_labels)}
    src = [node_id[encoded.kinase_labels[int(k)]] for k in np.asarray(triplets.kinase_ids)]
    dst = [node_id[encoded.substrate_labels[int(s)]] for s in np.asarray(triplets.substrate_ids)]
    score = list(map(float, np.asarray(triplets.score)))
    return src, dst, score, node_labels


def detect_motifs(triplets: TripletTable, config: NetworkPreprocessingConfig,
                  encoded: EncodedNetwork | None = None) -> MotifTable:
    """Feed-forward triangles a -> b -> c with a -> c among the kinase -> substrate edges of the triplets.

    Self-edges are ignored, edges repeated over sites count once (last score wins), and the search stops after
    ``config.max_motifs`` motifs. Each motif has type 1, edge mask ``0b111`` and the geometric mean of its three edge
    scores. Without ``encoded``, kinase and substrate ids are used as node ids as they are (two separate namespaces).

    Args:
        triplets (TripletTable): Retained triplets.
        config (NetworkPreprocessingConfig): Settings (``max_motifs``).
        encoded (EncodedNetwork | None): Encoded network, to map kinases and substrates into one protein namespace.

    Returns:
        MotifTable: The motifs (empty arrays if there are none) and the node labels.
    """
    if encoded is None:
        src = list(map(int, np.asarray(triplets.kinase_ids)))
        dst = list(map(int, np.asarray(triplets.substrate_ids)))
        node_labels = ()
    else:
        src, dst, _, node_labels = _common_node_edges(triplets, encoded)
    sc = list(map(float, np.asarray(triplets.score)))
    rows = feed_forward_motifs(src, dst, sc, config.max_motifs)
    if not rows:
        return MotifTable(np.empty(0, np.int16), np.empty(0, np.int32), np.empty(0, np.int32),
                          np.empty(0, np.int32), np.empty(0, np.uint8), np.empty(0, np.float64), node_labels)
    arr = np.asarray(rows, dtype=np.float64)
    n = len(rows)
    return MotifTable(np.ones(n, np.int16), arr[:, 0].astype(np.int32), arr[:, 1].astype(np.int32),
                      arr[:, 2].astype(np.int32), np.full(n, 0b111, np.uint8), arr[:, 3], node_labels)


def preprocess_identifiability(theta: SparseThetaTensor,
                               config: NetworkPreprocessingConfig) -> IdentifiabilityDiagnostics:
    """Simple diagnostics of the sparse tensor's entries (``kernels.identifiability_kernel``).

    Args:
        theta (SparseThetaTensor): Sparse tensor.
        config (NetworkPreprocessingConfig): Settings (not used by this step).

    Returns:
        IdentifiabilityDiagnostics: Retained mask (|value| > machine epsilon), group id per distinct index, the
        number of groups as ``local_rank_estimate``, redundancy score (1 − retained) and absolute values.
    """
    retained, gid, norms, red = identifiability_kernel(theta.indices, theta.values)
    rank = int(np.unique(gid).size) if gid.size else 0
    return IdentifiabilityDiagnostics(retained, gid, rank, red, norms)


def preprocess_network(kinase_network: pd.DataFrame, *, phospho_observations=None, protein_observations=None,
                       rna_observations=None, tf_network=None, config=None, output_dir=None, logger=None):
    """Run the whole pruning pipeline on a kinase network and optionally write its outputs.

    Args:
        kinase_network (pd.DataFrame): Edges with columns ``protein``, ``psite``, ``kinase`` (optional ``alpha``).
        phospho_observations (pd.DataFrame | None): Observed sites (``protein``, ``psite``).
        protein_observations (pd.DataFrame | None): Observed proteins (``protein``); marks kinases as observed.
        rna_observations: Accepted, not used.
        tf_network: Accepted, not used.
        config (NetworkPreprocessingConfig | None): Settings (default: ``NetworkPreprocessingConfig()``).
        output_dir (str | Path | None): If given, CSV/tensor exports and plots (as configured) are written under it.
        logger (logging.Logger | None): Logger (default: this module's).

    Returns:
        NetworkPreprocessingResult: Encoded network, discovered and retained triplets, tensor, motifs (if enabled),
        identifiability diagnostics (if enabled) and summary counts.
    """
    config = config or NetworkPreprocessingConfig();
    logger = logger or logging.getLogger(__name__)
    encoded, grouped = encode_kinase_network(kinase_network, phospho_observations, protein_observations)
    discovered = discover_hyperedges(encoded, config);
    pruned = prune_triplets(discovered, encoded, config)
    theta = build_sparse_theta(pruned,
                               (len(encoded.kinase_labels), len(encoded.site_labels), len(encoded.substrate_labels)))
    motifs = detect_motifs(pruned, config, encoded) if config.enable_motifs else None
    ident = preprocess_identifiability(theta, config) if config.enable_identifiability else None
    summary = {"n_discovered": int(discovered.score.size), "n_retained": int(pruned.score.size),
               "n_pruned": int(discovered.score.size - pruned.score.size),
               "n_motifs": int(0 if motifs is None else motifs.score.size), "tensor_nnz": int(theta.values.size)}
    res = NetworkPreprocessingResult(encoded, discovered, pruned, theta, motifs, ident, summary)
    if output_dir is not None:
        if config.export_csv or config.export_sparse_tensor:
            from .export import export_preprocessing_result
            export_preprocessing_result(
                res, output_dir, output_subdir=config.output_subdir,
                include_csv=config.export_csv, include_sparse_tensor=config.export_sparse_tensor,
            )
        if config.generate_plots:
            from .plotting import plot_preprocessing_result
            plot_preprocessing_result(res, output_dir, output_subdir=config.output_subdir)
        logger.info("[NetworkPreprocessing] outputs saved under %s", Path(output_dir) / config.output_subdir)
    return res


def _pruned_networkmodel_frame(result: NetworkPreprocessingResult) -> pd.DataFrame:
    """Retained triplets as a ``protein, psite, kinase, alpha, support_count`` table (upper-cased names)."""
    enc = result.encoded
    retained = {
        (int(k), int(s), int(sub))
        for k, s, sub in zip(result.pruned.kinase_ids, result.pruned.site_ids, result.pruned.substrate_ids)
    }
    rows = []
    for k, s, sub, alpha, support in zip(
            enc.kinase_ids, enc.site_ids, enc.substrate_ids, enc.edge_weight, enc.support_count
    ):
        key = (int(k), int(s), int(sub))
        if key not in retained:
            continue
        site_label = enc.site_labels[key[1]]
        protein, psite = site_label.split(":", 1)
        rows.append({
            "protein": protein,
            "psite": psite,
            "kinase": enc.kinase_labels[key[0]],
            "alpha": float(alpha),
            "support_count": int(support),
        })
    return pd.DataFrame(rows, columns=["protein", "psite", "kinase", "alpha", "support_count"])


def preprocess_networkmodel_frames(df_kin, df_tf, df_prot, df_pho, df_rna, *, config=None, output_dir=None,
                                   logger=None):
    """Prune the network model's kinase network and return it in the network model's column layout.

    Args:
        df_kin (pd.DataFrame): Kinase network (``protein``, ``psite``, ``kinase``, optional ``alpha``).
        df_tf: TF network (passed on, not used).
        df_prot (pd.DataFrame | None): Protein observations.
        df_pho (pd.DataFrame | None): Phosphosite observations.
        df_rna: mRNA observations (passed on, not used).
        config (NetworkPreprocessingConfig | None): Settings.
        output_dir (str | Path | None): Output folder for exports and plots.
        logger (logging.Logger | None): Logger.

    Returns:
        tuple: The retained edges (``protein``, ``psite``, ``kinase``, ``alpha``, ``support_count``; names upper-cased)
        and the full ``NetworkPreprocessingResult``.
    """
    res = preprocess_network(df_kin, phospho_observations=df_pho, protein_observations=df_prot, rna_observations=df_rna,
                             tf_network=df_tf, config=config, output_dir=output_dir, logger=logger)
    return _pruned_networkmodel_frame(res), res
