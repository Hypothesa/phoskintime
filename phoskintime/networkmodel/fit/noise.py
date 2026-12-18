"""The noise treatment of each observation model, defined once (owner decision 2026-12-02, PHASE_FINAL_ADD3).

- ``linear_fc_mse`` (default): no noise parameter. The data term is Σ_m λ_m MSE_m with fixed weights; the PEtab export
  states it as a normal noise with the fixed σ_m = sqrt(N_m / (2 λ_m)).
- ``log_fc_gaussian``: z_r = ln obs_r ~ N(ln pred_r(θ), σ_m² / w_r) with one σ_m per modality that has likelihood rows.
  ``noise_sigma = "estimated"`` (default): σ_m is a parameter of the problem, on the tail of θ after the model block
  and any prior hyperparameters, in the same raw coordinate as the other positive parameters (softplus, or ln under
  ``parameterisation = "log"``), with LK-2's prior ln σ_m ~ N(ln δ_m, sd) (δ_m = ``noise_delta_<m>``, sd =
  ``sigma_prior_sd``; the normal density on ln σ_m, no Jacobian, as for every lognormal prior since V28). The
  fit and the profiles optimise σ_m jointly with θ, PEtab estimates it with that prior, LK-2 samples it. The σ prior is
  part of the prior term: the data-only objective (profiles) has none, so its minimum over σ_m is the closed-form
  profiled likelihood (σ̂_m² = RSS_m / n_m) and the exact χ² profile threshold keeps its meaning, with σ_m as nuisance
  parameters optimised at each profile point. Bounds: σ_m in [δ_m e^(−5 sd), δ_m e^(5 sd)] (±5 prior sd on ln σ_m).
  Start: σ_m = δ_m (multistart start 0; the other starts draw σ_m log-uniformly in its bounds, as every parameter).
  ``noise_sigma = "fixed"``: σ_m = δ_m, no parameter.

This module imports nothing heavy at import time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NOISE_SIGMA_MODES = ("estimated", "fixed")
NOISE_MODALITIES = ("protein", "mrna", "phospho")
BOUND_PRIOR_SDS = 5.0  # σ_m bounds: ±5 prior sd around ln δ_m


@dataclass(frozen=True)
class NoiseModel:
    """The noise treatment of a problem (see the module docstring).

    Attributes:
        observation_model (str): "linear_fc_mse" or "log_fc_gaussian".
        treatment (str): "fixed weights" (linear_fc_mse), "estimated" or "fixed" (log_fc_gaussian).
        modalities (tuple[str, ...]): The modalities with an estimated σ_m, in θ order.
        offset (int): θ index of the first σ_m (-1 without).
        delta (dict): δ_m per modality (prior centre; the fixed σ_m).
        prior_sd (float): sd of the ln σ_m prior.
    """
    observation_model: str = "linear_fc_mse"
    treatment: str = "fixed weights"
    modalities: tuple = ()
    offset: int = -1
    delta: dict = field(default_factory=dict)
    prior_sd: float = 1.0

    @classmethod
    def linear(cls) -> "NoiseModel":
        """The linear_fc_mse treatment (no noise parameter)."""
        return cls()

    @classmethod
    def from_options(cls, opts: dict, modalities, offset: int) -> "NoiseModel":
        """The treatment of a run's options.

        Args:
            opts (dict): The run's options (observation_model, noise_sigma, noise_delta_<m>, sigma_prior_sd).
            modalities (Iterable[str]): The modalities with likelihood rows (``backend.likelihood_rows``).
            offset (int): θ index where the σ_m would start.

        Returns:
            NoiseModel: The treatment.

        Raises:
            ValueError: If ``noise_sigma`` is not one of ``NOISE_SIGMA_MODES``.
        """
        if str(opts.get("observation_model", "linear_fc_mse")) != "log_fc_gaussian":
            return cls.linear()
        mode = str(opts.get("noise_sigma", "estimated"))
        if mode not in NOISE_SIGMA_MODES:
            raise ValueError(f"noise_sigma must be one of {NOISE_SIGMA_MODES}, got {mode!r} (the former 'profiled' "
                             "closed form is replaced by 'estimated': σ_m are parameters with LK-2's prior)")
        delta = {m: float(opts.get(f"noise_delta_{m}", 0.1)) for m in NOISE_MODALITIES}
        mods = tuple(m for m in NOISE_MODALITIES if m in set(modalities)) if mode == "estimated" else ()
        return cls(observation_model="log_fc_gaussian", treatment=mode, modalities=mods,
                   offset=int(offset) if mods else -1, delta=delta,
                   prior_sd=float(opts.get("sigma_prior_sd", 1.0)))

    @property
    def n(self) -> int:
        """Number of σ parameters on θ."""
        return len(self.modalities)

    @property
    def names(self) -> list[str]:
        """Parameter names ``sigma[<modality>]``."""
        return [f"sigma[{m}]" for m in self.modalities]

    @property
    def index(self) -> list[int]:
        """θ indices of the σ parameters."""
        return [self.offset + k for k in range(self.n)]

    def centre(self) -> list[float]:
        """ln δ_m of the estimated modalities (prior centres on ln σ_m)."""
        return [math.log(self.delta[m]) for m in self.modalities]

    def start_physical(self) -> list[float]:
        """Start values σ_m = δ_m."""
        return [float(self.delta[m]) for m in self.modalities]

    def bounds_physical(self) -> tuple[list[float], list[float]]:
        """Bounds of σ_m: δ_m e^(∓5 sd)."""
        k = BOUND_PRIOR_SDS * self.prior_sd
        return ([float(self.delta[m]) * math.exp(-k) for m in self.modalities],
                [float(self.delta[m]) * math.exp(k) for m in self.modalities])

    def neg_log_prior(self, sigma):
        """−Σ_m log N(ln σ_m; ln δ_m, sd²) (normalized, the density on ln σ_m as LK-2 samples it).

        Args:
            sigma (array-like): σ_m of the estimated modalities, in order.

        Returns:
            Array: The scalar term.
        """
        r = (np.log(np.asarray(sigma)) - np.asarray(self.centre())) / self.prior_sd
        return 0.5 * np.sum(r * r) + self.n * (math.log(self.prior_sd) + 0.5 * math.log(2.0 * math.pi))

    def record(self) -> dict:
        """The treatment as recorded in model_spec/spec.json and metadata."""
        if self.observation_model != "log_fc_gaussian":
            return {"observation_model": "linear_fc_mse", "treatment": "fixed weights",
                    "rule": "sum_m lambda_m * MSE_m; no noise parameter (PEtab: fixed sigma_m = "
                            "sqrt(N_m / (2 lambda_m)))"}
        out = {"observation_model": "log_fc_gaussian", "treatment": self.treatment, "delta": dict(self.delta)}
        if self.treatment == "estimated":
            lo, hi = self.bounds_physical()
            out.update(parameters=self.names, theta_index=self.index, prior_sd=self.prior_sd,
                       prior="ln sigma_m ~ N(ln delta_m, prior_sd) (sigma_prior_sd); part of the prior term",
                       bounds={n: [a, b] for n, a, b in zip(self.names, lo, hi)},
                       coordinate="the parameterisation's raw coordinate of the positive parameters")
        return out
