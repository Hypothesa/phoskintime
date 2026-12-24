"""Information criteria of finished runs (``phoskintime compare``): AIC, AICc and BIC from each run's
``model_spec/`` (owner decision T3, 2026-12-19: compare the n = 1 and n = 2 activator/repressor files).

From a run's files alone, without a rebuild:

- the negative log-likelihood ``nll``: fit.json's data term at θ̂ (observation_model ``log_fc_gaussian``: −log p of
  the ln fold changes, constants included; ``fit.objective_np.log_fc_gaussian``). A run under ``linear_fc_mse`` has
  no likelihood and is refused;
- ``n``: the likelihood's rows (fit.json's ``n_<modality>``), the raw count; a run with several conditions counts
  the rows of every condition (fit.json's ``per_condition``; its data term is already their sum). Under n_eff_rule
  "autocorrelation" the profiles use a smaller effective n; the criteria here do not;
- ``k``: the estimated parameters, θ's entries that are free (not fixed, lower < upper), the estimated σ_m included.

AIC = 2k + 2 nll, AICc = AIC + 2k(k + 1)/(n − k − 1), BIC = k ln n + 2 nll; Δ to the best run and the Akaike
weights. θ̂ is the posterior mode when the run has a prior, so nll is not the maximum likelihood there: the table says
so per run. The criteria compare runs on the same data only: runs whose ``n`` differ are an error.

Entry points: ``criteria(run_dir)`` (one run) and ``compare(run_dirs)`` (the table).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


class CompareError(ValueError):
    """A run that cannot be compared (no fit, no likelihood, other data)."""


def criteria(run_dir) -> dict:
    """The information criteria of one finished run (see the module docstring)."""
    from phoskintime.networkmodel.fit.problem import ARRAY_FILES, FIT_FILE, SPEC_FILE, spec_dir

    d = spec_dir(run_dir)
    for f in (SPEC_FILE, FIT_FILE):
        if not (d / f).is_file():
            raise CompareError(f"{run_dir}: no {d.name}/{f} (a finished run of phoskintime run is needed)")
    spec = json.loads((d / SPEC_FILE).read_text(encoding="utf-8"))
    fit = json.loads((d / FIT_FILE).read_text(encoding="utf-8"))
    obs = spec.get("observation_model")
    from phoskintime.networkmodel.fit.noise import is_likelihood

    if not is_likelihood(obs):
        raise CompareError(f"{run_dir}: observation_model {obs!r} has no likelihood; AIC and BIC need "
                           "observation_model = \"log_fc_gaussian\" or \"likelihood\"")
    br = fit.get("breakdown") or {}
    n = int(sum(v for key, v in br.items() if key.startswith("n_")))
    per = fit.get("per_condition") or {}
    if n <= 0 and per:  # several conditions: the counts are per condition, the data term is their sum (P-22)
        n = int(sum(v for terms in per.values() for key, v in terms.items() if key.startswith("n_")))
    if n <= 0:
        raise CompareError(f"{run_dir}: fit.json records no likelihood rows")
    lower = np.load(d / ARRAY_FILES["lower"])
    upper = np.load(d / ARRAY_FILES["upper"])
    fixed = np.load(d / ARRAY_FILES["fixed_mask"])
    k = int(np.count_nonzero(~fixed & (lower < upper)))
    nll = float(fit["data_term"])
    aic = 2.0 * k + 2.0 * nll
    aicc = aic + (2.0 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf)
    mech = (spec.get("inputs") or {}).get("mechanism") or {}
    has_prior = bool((spec.get("prior") or {}).get("file")) and float(fit.get("prior_term") or 0.0) != 0.0
    return {"run": str(run_dir), "mechanism": Path(str(mech.get("path", ""))).name or "(the shipped file)",
            "conditions": max(1, len(per)), "n": n, "k": k, "nll": nll, "AIC": aic, "AICc": aicc, "BIC": k * math.log(n) + 2.0 * nll,
            "theta_hat": "posterior mode (prior on)" if has_prior else "maximum likelihood"}


def compare(run_dirs):
    """The table of ``criteria`` over the runs, with ΔAIC, ΔBIC and the Akaike weights (sorted by AIC)."""
    import pandas as pd

    rows = [criteria(r) for r in run_dirs]
    if len({r["n"] for r in rows}) > 1:
        raise CompareError("the runs have different data (likelihood rows n: "
                           + ", ".join(f"{r['run']}: {r['n']}" for r in rows) + "); AIC and BIC compare runs on the "
                           "same data only")
    df = pd.DataFrame(rows)
    df["dAIC"] = df["AIC"] - df["AIC"].min()
    df["dBIC"] = df["BIC"] - df["BIC"].min()
    w = np.exp(-0.5 * df["dAIC"].to_numpy())
    df["akaike_weight"] = w / w.sum()
    return df.sort_values("AIC", kind="stable").reset_index(drop=True)
