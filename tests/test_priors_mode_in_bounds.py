"""V28 (owner decision 2026-12-02): one prior density everywhere, the normal density on ln θ (no 1/θ Jacobian).

The likelihood-mode lognormal prior lognormal(ln c, w²), c the geometric middle of the bounds and w = (ln max −
ln min)/4, is a density on ln θ: its mode is the centre c, inside the bounds, and the optimiser's estimate is the MAP
in log coordinates. The objective (`Prior.neg_log_density`) and the PEtab export (`to_petab`) use this one density
(the NumPyro translation and LK-2 were removed with JAX, PHASE_FINAL_ADD6/ADD7).
"""
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["A_i[X]", "B_i[X]", "C_i[X]", "D_i[X]", "E_i[X]", "c_k[K]", "tf_scale", "Dp_i[X_S_1]", "lambda_kin"]


def _prior(decades=(3, 2)):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    spec = load_spec(ROOT / "configs" / "priors_likelihood.toml")
    lo = np.full(len(NAMES), 10.0 ** -decades[0])
    hi = np.full(len(NAMES), 10.0 ** decades[1])
    hi[-1], lo[-1] = 1.0, 1e-6
    return resolve(spec, NAMES, lo, hi, kinopt_beta={"K": 0.5}), lo, hi


def test_every_prior_mode_on_the_log_scale_lies_within_its_bounds():
    prior, lo, hi = _prior()
    rows = [r for r in prior.rows if r["family"] == "lognormal"]
    assert rows
    for r in rows:
        j = NAMES.index(r["parameter"])
        assert lo[j] <= r["center"] <= hi[j], r["parameter"]


def test_the_likelihood_density_is_the_normal_density_on_log_theta():
    """−log p equals Σ (ln θ − ln c)²/(2 w²) + ln w + ½ ln 2π over the lognormal rows: no + ln θ term."""
    prior, lo, hi = _prior()
    theta = np.sqrt(lo * hi) * 1.7
    expected = 0.0
    for j, r in enumerate(prior.rows):
        if r["family"] == "lognormal":
            w = r["width"]
            expected += (math.log(theta[j]) - math.log(r["center"])) ** 2 / (2 * w * w) + math.log(w) \
                + 0.5 * math.log(2 * math.pi)
    got = float(prior.neg_log_density(theta))
    assert got == pytest.approx(expected, rel=1e-12)


def test_the_map_of_a_lone_prior_is_its_centre():
    """With the prior alone, the minimiser over ln θ is ln c (the density on ln θ has its mode at the centre): the
    gradient in u = ln θ, strength · r / w (r the standardized residual (u − ln c)/w), is 0 there, and moving any
    lognormal coordinate away from ln c raises −log p."""
    prior, lo, hi = _prior()
    centre = np.array([r["center"] for r in prior.rows])
    lognormal = np.array([r["family"] == "lognormal" for r in prior.rows])
    assert all(r["scale"] == "log" or r["family"] != "lognormal" for r in prior.rows)
    u = np.log(centre)
    w = np.array([r["width"] for r in prior.rows])
    grad = (np.log(np.exp(u)) - np.log(centre)) / w ** 2
    assert np.allclose(grad[lognormal], 0.0, atol=1e-12)
    f0 = float(prior.neg_log_density(centre))
    for j in np.flatnonzero(lognormal):
        for h in (-1e-3, 1e-3):
            v = u.copy()
            v[j] += h
            assert float(prior.neg_log_density(np.exp(v))) > f0


def test_petab_uses_the_same_density():
    pytest.importorskip("pandas")
    prior, lo, hi = _prior()
    table = prior.to_petab().set_index("parameterName")
    for r in prior.rows:
        if r["family"] != "lognormal":
            continue
        row = table.loc[r["parameter"]]
        assert row["objectivePriorType"] == "parameterScaleNormal" and row["parameterScale"] == "log"
        mean, sd = (float(x) for x in row["objectivePriorParameters"].split(";"))
        assert mean == math.log(r["center"]) and sd == pytest.approx(r["width"])
