"""λ option 2: the smoothing_spline kinase drive (scipy.interpolate.make_smoothing_spline, λ by GCV or fixed)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import make_smoothing_spline

from phoskintime.networkmodel.model.inputs import InputError, parse_inputs, record, smoothing_spline
from phoskintime.networkmodel.model.network import KinaseDataError, KinaseInput

T = np.array([0.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0])


def _y(seed=0):
    rng = np.random.default_rng(seed)
    return 1.0 + 0.8 * np.exp(-T / 120.0) * (1 - np.exp(-T / 10.0)) + rng.normal(0, 0.05, T.size)


def _inp(**extra):
    return parse_inputs([{"id": "kinase_drive", "kind": "smoothing_spline", **extra}], "test")["kinase_drive"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gcv_lambda_gives_scipy_s_own_gcv_spline(seed):
    """λ chosen here by GCV reproduces make_smoothing_spline(lam=None), which picks λ by GCV but does not return it."""
    y = _y(seed)
    spline, lam, edf = smoothing_spline(T, y)
    ref = make_smoothing_spline(T, y)
    tt = np.linspace(T[0], T[-1], 200)
    assert lam > 0 and 2.0 <= edf <= T.size
    assert np.allclose(spline(tt), ref(tt), rtol=1e-4, atol=1e-4)


def test_a_fixed_lambda_is_used_as_given():
    y = _y()
    spline, lam, edf = smoothing_spline(T, y, lam=50.0)
    assert lam == 50.0
    assert np.allclose(spline(T), make_smoothing_spline(T, y, lam=50.0)(T), rtol=0, atol=1e-14)
    # λ → ∞ is the least-squares line (2 degrees of freedom)
    assert smoothing_spline(T, y, lam=1e15)[2] == pytest.approx(2.0, abs=0.05)


def test_the_drive_knots_are_the_spline_at_the_protein_grid(caplog):
    y = _y()
    prot = pd.DataFrame({"protein": ["K"] * T.size + ["L"] * T.size, "time": [*T, *T], "fc": [*y, *(y * 0 + 2)]})
    with caplog.at_level(logging.INFO):
        kin = KinaseInput(["K", "L"], prot, grid=T, inputs=_inp(kinases=["K"]), log=logging.getLogger("t"))
    spline, lam, _ = smoothing_spline(T, y)
    assert np.allclose(kin.Kmat[0], np.maximum(spline(T), 1e-6), rtol=1e-12)
    assert np.array_equal(kin.Kmat[1], np.full(T.size, 2.0))  # not covered: the data drive
    assert set(kin.smoothing) == {"K"} and kin.smoothing["K"]["lam"] == pytest.approx(lam, rel=1e-12)
    assert kin.smoothing["K"]["lam_by"] == "gcv" and kin.smoothing["K"]["n_points"] == T.size
    assert "λ =" in caplog.text and "unreliable" not in caplog.text


def test_few_points_warn_and_fewer_than_five_fail(caplog):
    t = T[:6]
    prot = pd.DataFrame({"protein": ["K"] * t.size, "time": t, "fc": _y()[:6]})
    with caplog.at_level(logging.WARNING):
        KinaseInput(["K"], prot, grid=t, inputs=_inp(), log=logging.getLogger("t"))
    assert "GCV is unreliable with few time points" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        KinaseInput(["K"], prot, grid=t, inputs=_inp(lam=10.0), log=logging.getLogger("t"))
    assert "unreliable" not in caplog.text  # a fixed λ is not chosen by GCV
    with pytest.raises(KinaseDataError, match="at least 5"):
        KinaseInput(["K"], prot.iloc[:4], grid=t[:4], inputs=_inp())


def test_parse_errors_and_record():
    with pytest.raises(InputError, match="lam must be"):
        _inp(lam=-1.0)
    with pytest.raises(InputError, match="for kind 'smoothing_spline' only"):
        parse_inputs([{"id": "kinase_drive", "kind": "data", "lam": 1.0}], "test")
    with pytest.raises(InputError, match="takes no value"):
        _inp(knots=[0.0, 1.0])
    assert record(_inp(lam=3.0))["lam"] == 3.0 and "lam" not in record(_inp())
