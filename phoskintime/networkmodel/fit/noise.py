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

- ``likelihood`` (no-hardcoding phase 2): the same σ_m treatment, with each layer's noise model a PEtab v1 one:
  ``distribution`` normal or laplace on the ``transformation`` lin, log or log10 of the observable (``LayerNoise``).
  A layer takes its ``[[observables]]`` entry's ``noise`` / ``transformation``, else the run's ``noise_distribution``
  / ``noise_transformation`` (defaults normal, log: ``likelihood`` with the defaults is ``log_fc_gaussian``'s data
  term bit for bit). σ_m is the standard deviation (normal) or the scale b (laplace) of the transformed observable,
  as PEtab's noiseFormula; a row's scale is σ_m / sqrt(w_r). The data term, per layer with rows r:

      normal:  Σ_r [ln σ_r + ½ ln 2π + (z_r − ẑ_r)² / (2 σ_r²)]
      laplace: Σ_r [ln σ_r + ln 2 + |z_r − ẑ_r| / σ_r]

  with z = T(obs), ẑ = T(max(pred, fc_floor)) (lin: ẑ = pred). PEtab v1's −log likelihood is this plus
  Σ_r ln obs_r (log) or Σ_r ln(obs_r ln 10) (log10): the Jacobian of the transformation, a constant. PEtab v2 (and
  sbmlsim) have normal, log-normal, laplace and log-laplace; log10 is log-<distribution> with σ·ln 10
  (``LayerNoise.petab_v2``), which is exact.

This module imports nothing heavy at import time.

References:
    - PEtab v1 (``noiseDistribution`` normal / laplace on ``observableTransformation`` lin / log / log10):
      Schmiester L. et al. (2021) PEtab—Interoperable specification of parameter estimation problems in systems
      biology. PLoS Comput Biol 17(1): e1008646. https://doi.org/10.1371/journal.pcbi.1008646
    - PEtab v2 (``noiseDistribution`` normal, log-normal, laplace, log-laplace; no ``observableTransformation``):
      the PEtab data format specification 2.0,
      https://petab.readthedocs.io/en/latest/v2/documentation_data_format.html (a standard, no DOI).
    - Laplace noise as a robust alternative to normal noise for ODE models: Maier C., Loos C., Hasenauer J. (2017)
      Robust parameter estimation for dynamical systems from outlier-corrupted data. Bioinformatics 33(5):
      718–725. https://doi.org/10.1093/bioinformatics/btw703
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NOISE_SIGMA_MODES = ("estimated", "fixed")
NOISE_MODALITIES = ("protein", "mrna", "phospho")
BOUND_PRIOR_SDS = 5.0  # σ_m bounds: ±5 prior sd around ln δ_m
#: the observation models whose data term is a −log likelihood (nats): σ_m, PEtab noise, the posterior
LIKELIHOOD_MODELS = ("log_fc_gaussian", "likelihood")
#: PEtab v1 noise distributions and observable transformations (``LayerNoise``)
DISTRIBUTIONS = ("normal", "laplace")
TRANSFORMATIONS = ("lin", "log", "log10")
LN10 = math.log(10.0)


def is_likelihood(observation_model) -> bool:
    """True for an observation model whose data term is a −log likelihood (``LIKELIHOOD_MODELS``).

    Args:
        observation_model (str): ``linear_fc_mse``, ``log_fc_gaussian`` or ``likelihood``.

    Returns:
        bool: True for ``log_fc_gaussian`` and ``likelihood`` (σ_m, PEtab noise, the posterior apply).
    """
    return str(observation_model) in LIKELIHOOD_MODELS


@dataclass(frozen=True)
class LayerNoise:
    """The noise model of one layer: a PEtab v1 ``noiseDistribution`` on an ``observableTransformation``.

    The default (normal on log) is ``log_fc_gaussian``'s.

    Attributes:
        distribution (str): ``normal`` or ``laplace`` (``DISTRIBUTIONS``).
        transformation (str): ``lin``, ``log`` or ``log10`` (``TRANSFORMATIONS``).

    Raises:
        ValueError: A distribution or transformation outside those lists.

    Example:
        >>> LayerNoise("laplace", "log10").petab_v2()[0]
        'log-laplace'
    """

    distribution: str = "normal"
    transformation: str = "log"

    def __post_init__(self):
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError(f"noise distribution must be one of {DISTRIBUTIONS}, got {self.distribution!r}")
        if self.transformation not in TRANSFORMATIONS:
            raise ValueError(f"noise transformation must be one of {TRANSFORMATIONS}, got {self.transformation!r}")

    @property
    def is_default(self) -> bool:
        """True for normal noise on log, the noise of ``log_fc_gaussian``.

        Returns:
            bool: Whether this is ``DEFAULT_NOISE``.
        """
        return self == DEFAULT_NOISE

    @property
    def needs_positive(self) -> bool:
        """True for a log transformation (log, log10): the observed values must be > 0.

        Returns:
            bool: Whether the observed values must be positive.
        """
        return self.transformation != "lin"

    def transform(self, x):
        """T(x) of observed values (no floor: they are checked positive under a log transformation).

        Args:
            x (array-like): Observed values.

        Returns:
            numpy.ndarray: x (lin), ln x (log) or log10 x (log10).
        """
        x = np.asarray(x, dtype=float)
        if self.transformation == "lin":
            return x
        return np.log(x) if self.transformation == "log" else np.log10(x)

    def transform_model(self, pred, floor: float):
        """T(max(pred, floor)) of model values (lin: pred itself).

        Args:
            pred (array-like): Model predictions.
            floor (float): The fold-change floor (``fc_floor``) below which a log is not taken.

        Returns:
            numpy.ndarray: The transformed predictions.
        """
        if self.transformation == "lin":
            return np.asarray(pred, dtype=float)
        x = np.maximum(pred, floor)
        return np.log(x) if self.transformation == "log" else np.log10(x)

    def jacobian(self, obs) -> float:
        """Σ_r of the transformation's Jacobian term in PEtab v1's −log likelihood: ln obs (log), ln(obs ln 10)
        (log10), 0 (lin).

        The density of an observation y with z = T(y) is p(z) |dz/dy|; PEtab v1 states the −log likelihood on y, so
        it adds −ln|dz/dy| = ln y (log) or ln(y ln 10) (log10) per row. The term does not depend on θ.

        Args:
            obs (array-like): The observed values of the layer's rows.

        Returns:
            float: The sum over the rows.
        """
        obs = np.asarray(obs, dtype=float)
        if self.transformation == "lin":
            return 0.0
        return float(np.sum(np.log(obs))) + (obs.size * math.log(LN10) if self.transformation == "log10" else 0.0)

    def petab_v1(self) -> tuple[str, str]:
        """The PEtab v1 columns of this noise model.

        Returns:
            tuple[str, str]: (``observableTransformation``, ``noiseDistribution``).
        """
        return self.transformation, self.distribution

    def petab_v2(self) -> tuple[str, float]:
        """The PEtab v2 / sbmlsim form of this noise model: log10 is log-<distribution> with σ·ln 10.

        log10 y = ln y / ln 10, so a scale σ on log10 y is the scale σ·ln 10 on ln y: exact, not an approximation.

        Returns:
            tuple[str, float]: (``noiseDistribution``, the factor on σ).
        """
        if self.transformation == "lin":
            return self.distribution, 1.0
        return f"log-{self.distribution}", (LN10 if self.transformation == "log10" else 1.0)

    def record(self) -> dict:
        """The noise model as recorded in ``model_spec/spec.json``.

        Returns:
            dict: ``{"distribution": ..., "transformation": ...}``.
        """
        return {"distribution": self.distribution, "transformation": self.transformation}


DEFAULT_NOISE = LayerNoise()


def nll_rows(resid, w, sigma: float, noise: LayerNoise, sum_log_w: float) -> tuple[float, float]:
    """(−log likelihood, the sufficient statistic) of one layer's rows without the transformation's Jacobian.

    normal: n ln σ + RSS / (2σ²) + ½ n ln 2π − ½ Σ ln w, RSS = Σ w r²; laplace: n ln σ + SAD / σ + n ln 2 − ½ Σ ln w,
    SAD = Σ √w |r| (a row's scale is σ / √w). The normal form is ``objective_np.log_fc_gaussian``'s, term for term.
    The Laplace density (1 / 2b) exp(−|r| / b) is the robust noise model of Maier et al. (2017, module docstring).

    Args:
        resid (array-like): Residuals T(obs) − T(pred) of the rows.
        w (array-like): The rows' weights.
        sigma (float): σ_m (normal: standard deviation; laplace: scale b).
        noise (LayerNoise): The layer's noise model.
        sum_log_w (float): Σ ln w over the rows.

    Returns:
        tuple[float, float]: The −log likelihood and RSS (normal) or SAD (laplace).
    """
    resid = np.asarray(resid, dtype=float)
    w = np.asarray(w, dtype=float)
    n = float(resid.size)
    sig = float(sigma)
    if noise.distribution == "normal":
        rss = float(np.sum(w * resid ** 2))
        return n * math.log(sig) + rss / (2.0 * sig * sig) + 0.5 * n * math.log(2.0 * math.pi) - 0.5 * sum_log_w, rss
    sad = float(np.sum(np.sqrt(w) * np.abs(resid)))
    return n * math.log(sig) + sad / sig + n * math.log(2.0) - 0.5 * sum_log_w, sad


def layer_noise(observables=None, opts: dict | None = None) -> dict:
    """{modality: LayerNoise} of a ``likelihood`` run: a layer's ``[[observables]]`` ``noise`` / ``transformation``,
    else the run's ``noise_distribution`` / ``noise_transformation`` (defaults normal, log).

    Args:
        observables: ``model.observables.Observables`` (None: the defaults).
        opts (dict | None): The run's options.

    Returns:
        dict: modality ("protein", "mrna", "phospho") -> LayerNoise.
    """
    opts = opts or {}
    dist = str(opts.get("noise_distribution", "normal") or "normal")
    trans = str(opts.get("noise_transformation", "log") or "log")
    by_layer = getattr(observables, "by_layer", None) or {}
    out = {}
    for m in NOISE_MODALITIES:
        o = by_layer.get(m)
        out[m] = LayerNoise(str(getattr(o, "noise", "") or dist), str(getattr(o, "transformation", "") or trans))
    return out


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
    #: modality -> LayerNoise (observation model "likelihood"; empty: every layer normal on log)
    layers: dict = field(default_factory=dict)

    def layer(self, modality: str) -> LayerNoise:
        """The noise model of one modality (``DEFAULT_NOISE`` unless ``layers`` says otherwise).

        Args:
            modality (str): ``protein``, ``mrna`` or ``phospho``.

        Returns:
            LayerNoise: Its noise model.
        """
        return self.layers.get(modality, DEFAULT_NOISE)

    @property
    def gaussian_log(self) -> bool:
        """Every layer normal on log: the noise of log_fc_gaussian (what the Fisher-information analyses assume).

        Returns:
            bool: True when no layer has another noise model.
        """
        return all(v.is_default for v in self.layers.values())

    @classmethod
    def linear(cls) -> "NoiseModel":
        """The linear_fc_mse treatment (no noise parameter).

        Returns:
            NoiseModel: The default instance.
        """
        return cls()

    @classmethod
    def from_options(cls, opts: dict, modalities, offset: int, *, observables=None) -> "NoiseModel":
        """The treatment of a run's options.

        Args:
            opts (dict): The run's options (observation_model, noise_sigma, noise_delta_<m>, sigma_prior_sd,
                noise_distribution, noise_transformation).
            modalities (Iterable[str]): The modalities with likelihood rows (``backend.likelihood_rows``).
            offset (int): θ index where the σ_m would start.
            observables: The model's ``model.observables.Observables`` (a layer's own noise; observation model
                "likelihood").

        Returns:
            NoiseModel: The treatment.

        Raises:
            ValueError: If ``noise_sigma`` is not one of ``NOISE_SIGMA_MODES``, or a layer declares a noise model
                other than normal on log under an observation model other than "likelihood".
        """
        om = str(opts.get("observation_model", "linear_fc_mse"))
        if om != "likelihood":
            check_default_noise(om, observables, opts)
        if not is_likelihood(om):
            return cls.linear()
        mode = str(opts.get("noise_sigma", "estimated"))
        if mode not in NOISE_SIGMA_MODES:
            raise ValueError(f"noise_sigma must be one of {NOISE_SIGMA_MODES}, got {mode!r} (the former 'profiled' "
                             "closed form is replaced by 'estimated': σ_m are parameters with LK-2's prior)")
        delta = {m: float(opts.get(f"noise_delta_{m}", 0.1)) for m in NOISE_MODALITIES}
        mods = tuple(m for m in NOISE_MODALITIES if m in set(modalities)) if mode == "estimated" else ()
        return cls(observation_model=om, treatment=mode, modalities=mods,
                   offset=int(offset) if mods else -1, delta=delta,
                   prior_sd=float(opts.get("sigma_prior_sd", 1.0)),
                   layers=layer_noise(observables, opts) if om == "likelihood" else {})

    @property
    def n(self) -> int:
        """Number of σ parameters on θ.

        Returns:
            int: The count (0 without estimated σ).
        """
        return len(self.modalities)

    @property
    def names(self) -> list[str]:
        """Parameter names ``sigma[<modality>]``.

        Returns:
            list[str]: One name per estimated modality, in θ order.
        """
        return [f"sigma[{m}]" for m in self.modalities]

    @property
    def index(self) -> list[int]:
        """θ indices of the σ parameters.

        Returns:
            list[int]: ``offset``, ``offset + 1``, ...
        """
        return [self.offset + k for k in range(self.n)]

    def centre(self) -> list[float]:
        """ln δ_m of the estimated modalities (prior centres on ln σ_m).

        Returns:
            list[float]: One centre per estimated modality.
        """
        return [math.log(self.delta[m]) for m in self.modalities]

    def start_physical(self) -> list[float]:
        """Start values σ_m = δ_m.

        Returns:
            list[float]: One start per estimated modality.
        """
        return [float(self.delta[m]) for m in self.modalities]

    def bounds_physical(self) -> tuple[list[float], list[float]]:
        """Bounds of σ_m: δ_m e^(∓5 sd).

        Returns:
            tuple[list[float], list[float]]: Lower and upper bounds, one per estimated modality.
        """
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
        """The treatment as recorded in model_spec/spec.json and metadata.

        Returns:
            dict: The observation model, the treatment and, when σ is estimated, its names, θ indices, prior and
                bounds.
        """
        if not is_likelihood(self.observation_model):
            return {"observation_model": "linear_fc_mse", "treatment": "fixed weights",
                    "rule": "sum_m lambda_m * MSE_m; no noise parameter (PEtab: fixed sigma_m = "
                            "sqrt(N_m / (2 lambda_m)))"}
        out = {"observation_model": self.observation_model, "treatment": self.treatment, "delta": dict(self.delta)}
        if self.observation_model == "likelihood":  # recorded only for the new model (log_fc_gaussian's is unchanged)
            out["noise"] = {m: v.record() for m, v in self.layers.items()}
        if self.treatment == "estimated":
            lo, hi = self.bounds_physical()
            out.update(parameters=self.names, theta_index=self.index, prior_sd=self.prior_sd,
                       prior="ln sigma_m ~ N(ln delta_m, prior_sd) (sigma_prior_sd); part of the prior term",
                       bounds={n: [a, b] for n, a, b in zip(self.names, lo, hi)},
                       coordinate="the parameterisation's raw coordinate of the positive parameters")
        return out


def gaussian_log_model(problem, what: str) -> bool:
    """True when the problem's data term is normal on the ln fold change (log_fc_gaussian, or "likelihood" with every
    layer normal on log), False for linear_fc_mse; the analyses that assume one of the two read this.

    Args:
        problem: The problem (its ``sys.observation_model`` and ``noise``).
        what (str): The analysis asking, named in the error.

    Returns:
        bool: True for normal noise on the ln fold change.

    Raises:
        NotImplementedError: observation model "likelihood" with a layer of another noise model (``what`` names the
            analysis that cannot use it).
    """
    om = str(getattr(getattr(problem, "sys", None), "observation_model", "linear_fc_mse"))
    if om == "likelihood":
        nz = getattr(problem, "noise", None)
        if nz is not None and not nz.gaussian_log:
            other = {m: v.record() for m, v in nz.layers.items() if not v.is_default}
            raise NotImplementedError(f"{what} assumes normal noise on the ln fold change; this run's observation "
                                      f"model 'likelihood' has {other}")
        return True
    return om == "log_fc_gaussian"


def check_default_noise(observation_model, observables=None, opts: dict | None = None) -> None:
    """Under an observation model other than "likelihood", every layer must have the default noise (normal on log).

    Args:
        observation_model (str): The run's observation model.
        observables: The model's ``model.observables.Observables`` or None.
        opts (dict | None): The run's options (``noise_distribution``, ``noise_transformation``).

    Raises:
        ValueError: A layer's ``[[observables]]`` entry, or the run's ``noise_distribution`` / ``noise_transformation``,
            names another noise model.
    """
    opts = opts or {}
    bad = []
    if str(opts.get("noise_distribution", "normal") or "normal") != "normal":
        bad.append(f"noise_distribution = {opts['noise_distribution']!r}")
    if str(opts.get("noise_transformation", "log") or "log") != "log":
        bad.append(f"noise_transformation = {opts['noise_transformation']!r}")
    for o in getattr(observables, "entries", ()) or ():
        if str(getattr(o, "noise", "") or "normal") != "normal" or \
                str(getattr(o, "transformation", "") or "log") != "log":
            bad.append(f"[[observables]] {o.layer!r} noise = {getattr(o, 'noise', '')!r}, transformation = "
                       f"{getattr(o, 'transformation', '')!r}")
    if bad:
        raise ValueError(f"observation_model {observation_model!r} has its own noise model; {', '.join(bad)} need "
                         "observation_model = 'likelihood' (fit.noise)")
