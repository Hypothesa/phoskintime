"""PRIOR-B (owner DECISIONS_M2 item 1): KinOpt β centre with a design-middle fallback for β ≤ 0 / missing, the
c_k pooling toggle (now pooling = "none" | "fixed_tau"; see tests/test_pooling_fixed_tau.py), and
priors_lognormal.toml as the shipped default.

Without JAX (PHASE_FINAL_ADD6/ADD7): backend.prior_term_from_theta was removed; the split of θ into model coordinates
and the hyper tail is checked on phoskintime.networkmodel.fit.objective_np.Objective."""
import math
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
NAMES = ["c_k[K0]", "c_k[K1]", "c_k[K2]", "A_i[P0]", "B_i[P0]", "C_i[P0]", "D_i[P0]", "Dp_i[P0_S1]", "E_i[P0]",
         "tf_scale"]
LO = np.array([1e-4, 1e-4, 1e-4, 2e-5, 1e-4, 3e-5, 1e-4, 1e-4, 1e-4, 0.5])
HI = np.array([11.0, 11.0, 11.0, 8.0, 0.6, 65.0, 9.2, 9.2, 9.2, 5.0])
BETA = {"K0": 0.3, "K1": -1.73}  # K1: β ≤ 0; K2: missing


def _lognormal(pooling="none", extra=""):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    spec = load_spec(ROOT / "configs" / "priors_lognormal.toml")
    if pooling != "none":
        spec["group"]["c_k"]["pooling"] = pooling
    return resolve(spec, NAMES, LO, HI, kinopt_beta=BETA, pseudo_observation_weight=5.6e-4,
                   spec_path=ROOT / "configs" / "priors_lognormal.toml")


def test_lognormal_file_is_the_shipped_default():
    from phoskintime.networkmodel.fit.priors import default_prior_file, resolve_prior_path

    assert default_prior_file().name == "priors_lognormal.toml"
    assert resolve_prior_path("").name == "priors_lognormal.toml"
    import tomllib

    cfg = tomllib.loads((ROOT / "configs" / "config.toml").read_text())
    assert cfg["networkmodel"]["prior_file"] == "priors_lognormal.toml"


def test_lognormal_spec_values():
    pr = _lognormal()
    assert pr.mode == "penalty" and pr.aggregation == "sum" and pr.n_hyper == 0
    rows = {r["parameter"]: r for r in pr.rows}
    for name, r in rows.items():
        if name == "tf_scale":
            assert r["family"] == "flat"
            continue
        k = NAMES.index(name)
        assert r["family"] == "lognormal"
        quarter = (math.log(HI[k]) - math.log(LO[k])) / 4.0
        if name.startswith("c_k"):  # design_range/4_within_bounds (owner decision 2026-12-22, V73 (3))
            d = min(math.log(HI[k]) - math.log(r["center"]), math.log(r["center"]) - math.log(LO[k]))
            quarter = min(quarter, d / 1.96)
        assert math.isclose(r["width"], quarter, rel_tol=1e-15)
        if not name.startswith("c_k"):
            assert math.isclose(r["center"], math.sqrt(LO[k] * HI[k]), rel_tol=1e-15)


def test_ck_centre_beta_or_design_middle_fallback():
    pr = _lognormal()
    rows = {r["parameter"]: r for r in pr.rows}
    assert rows["c_k[K0]"]["center"] == 0.3 and "KinOpt" in rows["c_k[K0]"]["source"]
    for k in ("c_k[K1]", "c_k[K2]"):
        assert math.isclose(rows[k]["center"], math.sqrt(1e-4 * 11.0), rel_tol=1e-15)
        assert rows[k]["source"].startswith("KinOpt β ≤ 0: not usable as centre")
    assert pr.fallback_entities() == ["c_k[K1]", "c_k[K2]"]


def test_strength_is_one_pseudo_observation_sum():
    """strength = 1 pseudo-observation per parameter: the runner passes kappa_1 (objective weight of one observation);
    the file says strength = "pseudo_observation" with n = 1."""
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    spec = load_spec(ROOT / "configs" / "priors_lognormal.toml")
    assert spec["global"]["strength"] == "pseudo_observation" and spec["global"].get("pseudo_observations") == 1.0
    pr = resolve(spec, NAMES, LO, HI, kinopt_beta=BETA, pseudo_observation_weight=5.6e-4)
    assert pr.strength == 5.6e-4
    with pytest.raises(ValueError, match="pseudo_observation"):
        resolve(spec, NAMES, LO, HI, kinopt_beta=BETA)


def _prior_term(prior, raw, slices):
    """The prior term of objective_np.Objective at raw θ (the data term is not used: a fixed trajectory)."""
    from types import SimpleNamespace

    from phoskintime.networkmodel.fit.objective_np import Objective

    problem = SimpleNamespace(sys=SimpleNamespace(), prior=prior, lambdas={}, loss_data={}, data_mode=SimpleNamespace(),
                              slices=slices, solver_times=np.zeros(1), noise=None)
    ob = Objective(problem)
    ob.trajectory = lambda theta: (ob.time_grid, np.ones((1, 1)))
    return ob.terms(raw)["prior_term"]


def test_prior_term_from_theta_splits_the_hyper_tail():
    """objective_np.Objective: model coordinates via the slices (softplus), hyper tail softplus as well."""
    from phoskintime.networkmodel.model.parameterisation import to_physical_np

    pr = _lognormal("fixed_tau")
    slices = {"c_k": slice(0, 3), "A_i": slice(3, 4), "B_i": slice(4, 5), "C_i": slice(5, 6), "D_i": slice(6, 7),
              "Dp_i": slice(7, 8), "E_i": slice(8, 9), "tf_scale": slice(9, 10)}
    raw = np.linspace(-2.0, 1.0, 11)
    sp = to_physical_np(raw)
    order = ["c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"]
    phys = np.concatenate([sp[slices[k]] for k in order])
    assert float(_prior_term(pr, raw, slices)) == float(pr.term(phys, sp[10:]))
    ind = _lognormal()
    assert float(_prior_term(ind, raw[:10], slices)) == float(ind.term(phys))


def test_positive_beta_outside_the_design_box_falls_back():
    """Review M4: a KinOpt β > 0 outside the c_k design box is not usable as a centre either (no abort)."""
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    spec = load_spec(ROOT / "configs" / "priors_lognormal.toml")
    pr = resolve(spec, NAMES, LO, HI, kinopt_beta={"K0": 1e-6, "K1": 20.0, "K2": 0.5}, pseudo_observation_weight=5e-4)
    rows = {r["parameter"]: r for r in pr.rows}
    for k in ("c_k[K0]", "c_k[K1]"):
        assert math.isclose(rows[k]["center"], math.sqrt(1e-4 * 11.0), rel_tol=1e-15)
        assert "outside the design box" in rows[k]["source"]
    assert rows["c_k[K2]"]["center"] == 0.5
    assert pr.fallback_entities() == ["c_k[K0]", "c_k[K1]"]
