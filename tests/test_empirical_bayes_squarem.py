"""KNOWN_ISSUES N33: SQUAREM acceleration of the empirical-Bayes outer loop (Varadhan & Roland 2008).

The inner fit is replaced by the exact normal-normal hierarchical model: y_k ~ N(θ_k, s²), θ_k ~ N(mu, tau²). Its
posterior mode and variance given (mu, tau) are closed-form, so the outer loop is the EM algorithm of that model
(with the module's ln tau hyperprior), which contracts linearly when s² is large against tau². SQUAREM must reach
the same fixed point as plain EM, in fewer inner fits.
"""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.uncertainty import empirical_bayes as EB

Y = np.array([-2.3, -1.1, -0.4, 0.2, 0.9, 1.7, -0.8, 0.5, -1.6, 2.4])
S2 = 4.0  # measurement variance: much information missing, slow EM


def _inner(groups):
    def inner(values, theta_start):
        out = {"theta": np.zeros(1), "objective": 0.0, "ln_members": {}, "V": {}}
        for g, y in groups.items():
            mu, tau = values[g]
            prec = 1.0 / S2 + 1.0 / tau ** 2
            out["ln_members"][g] = (y / S2 + mu / tau ** 2) / prec
            out["V"][g] = np.full(y.size, 1.0 / prec)
        out["objective"] = float(sum(np.sum(out["ln_members"][g] ** 2) for g in groups))
        return out
    return inner


def _run(acceleration, groups, tol=1e-9, max_iter=2000):
    initial = {g: (0.0, 1.0) for g in groups}
    return EB.run_empirical_bayes(initial, _inner(groups), theta0=np.zeros(1), tol=tol, max_iter=max_iter,
                                  acceleration=acceleration)


@pytest.mark.parametrize("groups", [{"c_k": Y}, {"c_k": Y, "D_i": 0.5 * Y[::-1] + 1.0}])
def test_squarem_reaches_the_plain_em_fixed_point_in_fewer_fits(groups):
    plain, fast = _run("none", groups), _run("squarem", groups)
    assert plain["status"] == fast["status"] == "converged"
    for g in groups:
        assert fast["values"][g][0] == pytest.approx(plain["values"][g][0], rel=1e-6, abs=1e-7)
        assert fast["values"][g][1] == pytest.approx(plain["values"][g][1], rel=1e-6)
    assert fast["iterations"] < plain["iterations"] / 2, (fast["iterations"], plain["iterations"])
    assert any(h.get("squarem", {}).get("extrapolated") for h in fast["history"])


def test_the_fixed_point_is_one_of_the_map():
    """At the result, one more map step changes nothing: it is F's fixed point, not an artefact of extrapolation."""
    groups = {"c_k": Y}
    res = _run("squarem", groups)
    out = _inner(groups)(res["values"], None)
    mu, tau, _ = EB.pool_update(out["ln_members"]["c_k"], out["V"]["c_k"])
    assert mu == pytest.approx(res["values"]["c_k"][0], abs=1e-7)
    assert tau == pytest.approx(res["values"]["c_k"][1], rel=1e-7)


def test_squarem_step():
    x0, x1 = np.array([0.0, 0.0]), np.array([1.0, 0.5])
    xs, alpha = EB.squarem_step(x0, x1, 2 * x1 - x0)  # v = 0: no curvature, the plain second step
    assert alpha == -1.0 and np.allclose(xs, 2 * x1 - x0)
    # a linear map x -> a x (fixed point 0): S3 lands on the fixed point
    a = 0.9
    xs, alpha = EB.squarem_step(np.array([1.0]), np.array([a]), np.array([a * a]))
    assert alpha <= -1.0 and abs(xs[0]) < 1e-12


def test_an_unknown_acceleration_is_an_error():
    with pytest.raises(ValueError, match="acceleration"):
        _run("anderson", {"c_k": Y})


def test_plain_em_unchanged_by_the_new_argument():
    """acceleration = "none" is the loop of before: the same history, iteration by iteration."""
    groups = {"c_k": Y}
    a = EB.run_empirical_bayes({"c_k": (0.0, 1.0)}, _inner(groups), theta0=np.zeros(1), max_iter=7)
    b = _run("none", groups, tol=EB.TOL, max_iter=7)
    assert [h["mu"] for h in a["history"]] == [h["mu"] for h in b["history"]]
    assert [h["tau"] for h in a["history"]] == [h["tau"] for h in b["history"]]
    assert all("squarem" not in h for h in a["history"])


@pytest.mark.parametrize("options, want", [
    ({"empirical_bayes_acceleration": "squarem", "empirical_bayes_max_iter": 7}, ("squarem", 7)),
    ({}, ("none", 50)),
])
def test_the_runs_recorded_options_reach_the_loop(tmp_path, monkeypatch, options, want):
    """fit_pools_sbmlsim reads the acceleration and the limit from the run's effective_settings, where the options
    are recorded under "options" (a top-level read missed them, and a B5 run with squarem ran the plain loop)."""
    from types import SimpleNamespace

    from phoskintime.networkmodel.uncertainty import empirical_bayes_sbmlsim as eb

    class Prior:
        mode, aggregation, strength, calibration = "likelihood", "sum", 1.0, {}
        rows = [{"parameter": "D_i[A]"}, {"parameter": "D_i[B]"}]

        def pools(self, kind):
            return {"D_i": [0, 1]}

        def independent(self):
            return "independent"

        def initial_pool_values(self):
            return {"D_i": (0.0, 1.0)}

        def with_pool_values(self, values, **kw):
            return ("pooled", values)

    problem = SimpleNamespace(prior=Prior(), idx=SimpleNamespace(kinases=[], proteins=["A", "B"], sites=[[], []]),
                              lower=np.full(2, -50.0), upper=np.full(2, 50.0), set_prior=lambda p: None)
    monkeypatch.setattr(eb, "_fit_and_laplace", lambda *a, **k: (np.zeros(2), 1.0, {}, None))
    seen = {}

    class Stop(Exception):
        pass

    def loop(*a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(eb, "run_empirical_bayes", loop)
    from phoskintime.networkmodel.uncertainty.empirical_bayes import EmpiricalBayesError

    with pytest.raises(EmpiricalBayesError):  # the loop's failure, wrapped; the call itself is what is checked
        eb.fit_pools_sbmlsim(problem, theta0=np.zeros(2), output_dir=tmp_path, eff={"options": options},
                             rtol=1e-8, atol=1e-10)
    assert (seen["acceleration"], seen["max_iter"]) == want
