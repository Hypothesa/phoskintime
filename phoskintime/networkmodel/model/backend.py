"""The loss data of the network model: which layers a run fits (``DataMode``, ``detect_data_mode``), their validation
(``validate_loss_data``) and the rows of the log_fc_gaussian likelihood (``likelihood_rows``); numpy only.

The model, its simulation and its objective are the run's SBML model (``phoskintime.networkmodel.exchange``,
``phoskintime.networkmodel.sim.simulate_sbml``, ``phoskintime.networkmodel.fit.objective_np``); the former JAX right-hand side, solver, objective and
optimizer were removed in v0.7.0 (PHASE_FINAL_ADD6 D).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

import numpy as np

logger = logging.getLogger("phoskintime.networkmodel.model.backend")

LAYERS = ("mrna", "protein", "phospho")
ALIASES = {"rna": "mrna", "mrna": "mrna", "protein": "protein", "prot": "protein", "phospho": "phospho",
           "pho": "phospho"}


@dataclass(frozen=True)
class DataMode:
    """Describe which data layers contribute to the scalar loss.

    Attributes:
        available_layers (tuple[str, ...]): The layers with data, in the order mrna, protein, phospho.
        data_mode (str): The layers joined by "+".
        fit_mrna (bool): mRNA data are fitted.
        fit_protein (bool): Protein data are fitted.
        fit_phospho (bool): Phosphosite data are fitted.
    """
    available_layers: tuple[str, ...]
    data_mode: str
    fit_mrna: bool
    fit_protein: bool
    fit_phospho: bool

    @property
    def active_loss_terms(self) -> tuple[str, ...]:
        """Return names of active loss terms.

        Returns:
            tuple[str, ...]: ``"<layer>_loss"`` for every available layer.
        """
        return tuple(f"{layer}_loss" for layer in self.available_layers)

    @property
    def skipped_loss_terms(self) -> tuple[str, ...]:
        """Return names of skipped loss terms.

        Returns:
            tuple[str, ...]: ``"<layer>_loss"`` for every layer of ``LAYERS`` without data.
        """
        return tuple(f"{layer}_loss" for layer in LAYERS if layer not in self.available_layers)


def detect_data_mode(*, mrna=None, protein=None, phospho=None, loss_data: Mapping | None = None,
                     logger_obj=None) -> DataMode:
    """Detect which observed data layers are available.

    With ``loss_data``, a layer is available when its count (n_r, n_p, n_ph) and its observation array (obs_rna,
    obs_prot, obs_pho) are non-empty; otherwise when the given table or array is non-empty. The result is logged.

    Args:
        mrna (pd.DataFrame | array-like | None): mRNA data (used without ``loss_data``).
        protein (pd.DataFrame | array-like | None): Protein data (used without ``loss_data``).
        phospho (pd.DataFrame | array-like | None): Phosphosite data (used without ``loss_data``).
        loss_data (Mapping | None): The precomputed loss arrays; takes precedence over the tables.
        logger_obj (logging.Logger | None): Logger; None uses this module's logger.

    Returns:
        DataMode: The detected mode.

    Raises:
        ValueError: If no layer has data.
    """

    def has_frame(x) -> bool:
        """True for a non-empty DataFrame or array."""
        if x is None:
            return False
        if hasattr(x, "empty"):
            return not bool(x.empty)
        arr = np.asarray(x)
        return arr.size > 0

    if loss_data is not None:
        mrna_on = int(loss_data.get("n_r", len(loss_data.get("obs_rna", [])))) > 0 and len(
            loss_data.get("obs_rna", [])) > 0
        protein_on = int(loss_data.get("n_p", len(loss_data.get("obs_prot", [])))) > 0 and len(
            loss_data.get("obs_prot", [])) > 0
        phospho_on = int(loss_data.get("n_ph", len(loss_data.get("obs_pho", [])))) > 0 and len(
            loss_data.get("obs_pho", [])) > 0
    else:
        mrna_on = has_frame(mrna)
        protein_on = has_frame(protein)
        phospho_on = has_frame(phospho)

    active = tuple(layer for layer, on in (("mrna", mrna_on), ("protein", protein_on), ("phospho", phospho_on)) if on)
    if not active:
        raise ValueError(
            "No PhosKinTime data layers were detected. Provide at least one of mRNA, protein, or phospho data.")
    mode = DataMode(active, "+".join(active), mrna_on, protein_on, phospho_on)
    log = logger_obj or logger
    log.info("[DataMode] Detected data mode: %s", mode.data_mode)
    log.info("[DataMode] Available layers: %s", ", ".join(mode.available_layers))
    log.info("[Objective] Active loss terms: %s", ", ".join(mode.active_loss_terms))
    log.info("[Objective] Skipped loss terms: %s", ", ".join(mode.skipped_loss_terms) or "none")
    return mode


def validate_loss_data(loss_data: Mapping, mode: DataMode) -> None:
    """Validate loss-array presence, shape, and finiteness.

    For every available layer the arrays p_*, t_*, obs_*, w_* (and s_pho for phospho) must exist, be 1-D, finite
    and of equal length.

    Args:
        loss_data (Mapping): The loss arrays.
        mode (DataMode): The fitted layers.

    Raises:
        ValueError: If an array is missing, not 1-D, not finite, or the lengths of a layer differ.
    """
    required = {
        "protein": ("p_prot", "t_prot", "obs_prot", "w_prot"),
        "mrna": ("p_rna", "t_rna", "obs_rna", "w_rna"),
        "phospho": ("p_pho", "s_pho", "t_pho", "obs_pho", "w_pho"),
    }
    for layer in mode.available_layers:
        lengths = []
        for key in required[layer]:
            if key not in loss_data:
                raise ValueError(f"Missing required {layer} loss array '{key}'.")
            arr = np.asarray(loss_data[key])
            if arr.ndim != 1:
                raise ValueError(f"Loss array '{key}' must be one-dimensional, got shape {arr.shape}.")
            if np.any(~np.isfinite(arr.astype(float, copy=False))):
                raise ValueError(f"Loss array '{key}' contains NaN or infinite values.")
            lengths.append(arr.shape[0])
        if len(set(lengths)) != 1:
            raise ValueError(f"{layer} loss arrays have mismatched lengths: {dict(zip(required[layer], lengths))}.")


OBS_KEYS = {"protein": "prot", "mrna": "rna", "phospho": "pho"}


#: linear_fc_mse: Σ λ_m MSE_m; log_fc_gaussian: normal on ln FC; likelihood: each layer's PEtab noise model
#: (fit.noise.LayerNoise; the defaults are log_fc_gaussian's)
OBSERVATION_MODELS = ("linear_fc_mse", "log_fc_gaussian", "likelihood")



def likelihood_rows(loss_data: Mapping, mode: DataMode, weights: Mapping[str, float] | None = None,
                    noise: Mapping | None = None) -> dict:
    """Static row selection of the log_fc_gaussian likelihood, per modality with data and λ_m > 0: the rows with
    weight > 0, without baseline rows whose observed fold change is exactly 1 (the model observable is 1 there by
    construction; the n_eff rule, utils.n_eff_per_modality). {modality: {"index", "z" = ln obs, "w", "n",
    "sum_log_w"}}. An observed value <= 0 or not finite on a kept row is an error (a log fold change needs obs > 0).

    Args:
        loss_data (Mapping): The loss arrays.
        mode (DataMode): The fitted layers.
        weights (Mapping[str, float] | None): The λ_m (keys "protein", "rna", "phospho").
        noise (Mapping | None): modality -> fit.noise.LayerNoise (observation model "likelihood"): "z" is the
            layer's transformation of obs, and only a log transformation needs obs > 0. None: ln obs (log_fc_gaussian).

    Returns:
        dict: The selection per modality as above.

    Raises:
        ValueError: If a kept observed value is <= 0 or not finite.
    """
    weights = weights or {}
    out = {}
    for m, key, base, wkey in (("protein", "prot", "prot_base_idx", "protein"), ("mrna", "rna", "rna_base_idx", "rna"),
                               ("phospho", "pho", "pho_base_idx", "phospho")):
        if not getattr(mode, f"fit_{m}", False) or float(weights.get(wkey, weights.get(m, 1.0))) == 0.0:
            continue
        t = np.asarray(loss_data[f"t_{key}"])
        obs = np.asarray(loss_data[f"obs_{key}"], dtype=float)
        w = np.asarray(loss_data.get(f"w_{key}", np.ones_like(obs)), dtype=float)
        keep = (w > 0) & ~((t == int(loss_data.get(base, 0))) & (obs == 1.0))
        observables = loss_data.get("observables") if hasattr(loss_data, "get") else None
        layer_obs = getattr(observables, "by_layer", {}).get(m) if observables is not None else None
        if layer_obs is not None and (layer_obs.normalise != "fold_change" or layer_obs.has_scale_offset):
            keep = w > 0  # only a plain fold change is 1 by construction at its baseline
        own = loss_data.get("state_ref_pho") if m == "phospho" and hasattr(loss_data, "get") else None
        if own is not None:  # State rows with their own reference ([[observables.states]]: never a fold change)
            keep = np.where(np.asarray(own) >= 0, w > 0, keep)
        idx = np.flatnonzero(keep)
        layer = None if noise is None else noise.get(m)
        if layer is None:  # log_fc_gaussian, as before
            if np.any(~np.isfinite(obs[idx]) | (obs[idx] <= 0.0)):
                raise ValueError(f"observation_model 'log_fc_gaussian': modality {m} has observed fold changes <= 0 or "
                                 "not finite; a log fold change needs positive values.")
            z = np.log(obs[idx])
        else:
            bad = ~np.isfinite(obs[idx]) | ((obs[idx] <= 0.0) if layer.needs_positive else False)
            if np.any(bad):
                raise ValueError(f"observation_model 'likelihood': modality {m} has observed values that are not "
                                 f"finite{' or <= 0' if layer.needs_positive else ''}; transformation "
                                 f"{layer.transformation!r} needs {'positive' if layer.needs_positive else 'finite'} "
                                 "values.")
            z = layer.transform(obs[idx])
        out[m] = {"index": idx, "z": z, "w": w[idx], "n": int(idx.size),
                  "sum_log_w": float(np.sum(np.log(w[idx])))}
    return out
