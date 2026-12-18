"""Owner DECISIONS_S2 item 2: the pseudo-observation weight kappa_1 without the B4-calibrated default.
noise_var per modality: "design_delta" (default; delta² on the fold-change scale, delta = the design-bound relative noise,
DESIGN_DELTA_ASSUMED = 0.1 unless replicate-derived) or an explicit table; "pilot", which never ran, is refused. kappa_1 = mean over modalities with data and lambda_m > 0 of lambda_m·noise_var_m/N_m.
Rule and values are recorded (metadata, priors_resolved.csv)."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
N_OBS = {"protein": 28, "mrna": 18, "phospho": 56}


def _spec():
    from phoskintime.networkmodel.fit.priors import load_spec

    return load_spec(ROOT / "configs" / "priors_lognormal.toml")


def test_default_file_uses_the_design_delta_rule():
    spec = _spec()
    assert spec["global"]["noise_var"] == "design_delta"


def test_design_delta_rule_and_lambda_weighted_kappa():
    from phoskintime.networkmodel.fit.priors import pseudo_observation_weight, resolve_noise_var
    from phoskintime.networkmodel.utils import DESIGN_DELTA_ASSUMED

    nv = resolve_noise_var(_spec())
    assert nv["rule"] == "design_delta" and nv["delta"] == DESIGN_DELTA_ASSUMED
    assert nv["values"] == {m: DESIGN_DELTA_ASSUMED ** 2 for m in ("protein", "mrna", "phospho")}
    lam = {"protein": 1.0, "mrna": 2.0, "phospho": 0.5}
    k = pseudo_observation_weight(nv["values"], N_OBS, lam)
    expect = (1.0 * 0.01 / 28 + 2.0 * 0.01 / 18 + 0.5 * 0.01 / 56) / 3
    assert math.isclose(k, expect, rel_tol=1e-15)
    # a modality with lambda 0 or without data does not count
    k2 = pseudo_observation_weight(nv["values"], {"protein": 28, "mrna": 0, "phospho": 56},
                                   {"protein": 1.0, "mrna": 1.0, "phospho": 0.0})
    assert math.isclose(k2, 0.01 / 28, rel_tol=1e-15)
    assert resolve_noise_var(_spec(), delta=0.2)["values"]["protein"] == pytest.approx(0.04)


def test_explicit_table_and_the_removed_pilot_rule():
    from phoskintime.networkmodel.fit.priors import PriorSpecError, resolve_noise_var

    spec = _spec()
    spec["global"]["noise_var"] = {"protein": 0.02, "mrna": 0.03, "phospho": 0.01}
    nv = resolve_noise_var(spec)
    assert nv["rule"] == "table" and nv["values"]["mrna"] == 0.03
    spec["global"]["noise_var"] = "pilot"
    with pytest.raises(PriorSpecError, match="removed in v0.7.0"):
        resolve_noise_var(spec)
    spec["global"]["noise_var"] = "sometimes"
    with pytest.raises(PriorSpecError, match="noise_var"):
        resolve_noise_var(spec)


def test_n_eff_per_modality_sums_to_n_eff():
    from phoskintime.networkmodel.utils import n_eff_from_loss_data, n_eff_per_modality

    ld = {"t_prot": np.array([0, 1, 2, 0, 1]), "obs_prot": np.array([1.0, 1.2, 0.9, 1.0, 1.1]),
          "w_prot": np.ones(5), "prot_base_idx": 0,
          "t_rna": np.array([1, 2, 3]), "obs_rna": np.array([1.0, 0.8, 1.3]), "w_rna": np.ones(3), "rna_base_idx": 1,
          "t_pho": np.array([0, 1]), "obs_pho": np.array([1.0, 1.5]), "w_pho": np.array([1.0, 0.0]), "pho_base_idx": 0}
    mode = SimpleNamespace(fit_protein=True, fit_mrna=True, fit_phospho=True)
    per = n_eff_per_modality(ld, mode)
    assert per == {"protein": 3, "mrna": 2, "phospho": 0}
    assert sum(per.values()) == n_eff_from_loss_data(ld, mode)
    assert n_eff_per_modality(ld, mode, {"rna": 0.0})["mrna"] == 0


def test_calibration_is_recorded(tmp_path):
    from phoskintime.networkmodel.fit.priors import Prior, resolve

    names = ["c_k[K0]", "A_i[P0]", "tf_scale"]
    cal = {"noise_var_rule": "design_delta", "noise_var": {"protein": 0.01, "mrna": 0.01, "phospho": 0.01},
           "delta": 0.1, "n_obs": N_OBS, "lambdas": {"protein": 1.0, "mrna": 1.0, "phospho": 1.0},
           "kappa_1": 3.6e-4}
    pr = resolve(_spec(), names, np.array([1e-4, 2e-5, 0.5]), np.array([11.0, 8.0, 5.0]), kinopt_beta={"K0": 0.3},
                 pseudo_observation_weight=3.6e-4, calibration=cal)
    assert pr.metadata("x")["calibration"] == cal
    pr.to_csv(tmp_path / "p.csv")
    import pandas as pd

    df = pd.read_csv(tmp_path / "p.csv")
    assert (df["noise_var_rule"] == "design_delta").all() and np.allclose(df["kappa_1"], 3.6e-4)
    assert np.allclose(df["noise_var_mrna"], 0.01)
    assert Prior.from_csv(tmp_path / "p.csv").strength == pr.strength
