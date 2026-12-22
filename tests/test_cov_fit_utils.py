"""Pure helpers of the fit: phoskintime.networkmodel.utils (scaling of the raw tables, transforms, design bounds, which parameters
are free), the profile walk's refits and the Laplace summaries' building blocks."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.uncertainty import posterior_sbmlsim as ps
from phoskintime.networkmodel.uncertainty import posterior_zeus as pz
from phoskintime.networkmodel.uncertainty import profile_walk as W
from phoskintime.networkmodel import utils as U


def test_column_helpers_and_the_nearest_time():
    df = pd.DataFrame(columns=[" Gene ID ", "Fold Change"])
    assert list(U.normcols(df).columns) == ["gene_id", "fold_change"]
    assert U.find_col(U.normcols(df), ["x", "gene_id", "fold_change"]) == "gene_id"
    assert U.find_col(df, ["zz"]) is None
    assert U._base_idx(np.array([0.0, 4.0, 8.0]), 5.0) == 1


@pytest.mark.parametrize("psite", [False, True])
def test_fold_changes_are_divided_by_the_series_value_at_time_zero(psite):
    rows = [("A", "S_1", 0, 2.0), ("A", "S_1", 5, 4.0), ("B", "S_2", 5, 1.0), ("C", "S_3", 0, 0.0),
            ("C", "S_3", 5, 1.0), ("A", "S_1", "x", 1.0), ("D", None, 0, 5.0), ("D", "nan", 5, 10.0)]
    df = pd.DataFrame(rows, columns=["protein", "psite", "time", "fc"])
    if not psite:
        df = df.drop(columns="psite")
    out = U.normalize_fc_to_t0(df)
    assert set(out["protein"]) == {"A", "D"}  # B has no value at time 0, C a zero one
    got = {(r.protein, r.time): r.fc for r in out.itertuples()}
    assert got == {("A", 0): 1.0, ("A", 5): 2.0, ("D", 0): 1.0, ("D", 5): 2.0}
    assert len(df) == len(rows)  # the input is not changed


def _wide():
    return pd.DataFrame({"protein": [" a ", "b", "c"], "psite": [" S_1", None, "T_2"],
                         "5": [4.0, 3.0, 0.0], "0": [2.0, 0.0, 0.0], "10": [6.0, 9.0, 0.0], "20": [1.0, 1.0, 1.0]})


@pytest.mark.parametrize("method, first_row", [
    ("raw", [2.0, 4.0, 6.0]),
    ("none", [2.0, 4.0, 6.0]),
    ("fc_start", [1.0, 2.0, 3.0]),
    ("robust_fc", [2 / 2.5, 4 / 2.5, 6 / 2.5]),
    ("max_scale", [2 / 6, 4 / 6, 1.0]),
    ("mean_scale", [0.5, 1.0, 1.5]),
    ("l2_norm", list(np.array([2.0, 4.0, 6.0]) / math.sqrt(56))),
])
def test_scaling_methods_of_the_wide_tables(method, first_row):
    report = {}
    out = U.process_and_scale_raw_data(_wide().drop(columns="20"), [0.0, 5.0, 10.0], ["protein", "psite"],
                                       scale_method=method, epsilon=0.5, report=report)
    assert list(out.columns) == ["protein", "psite", "time", "fc"] and set(out["time"]) == {0.0, 5.0, 10.0}
    a = out[out["protein"] == "A"].sort_values("time")
    assert np.allclose(a["fc"], first_row) and set(a["psite"]) == {"S_1"}
    assert np.isfinite(out["fc"]).all()  # zero denominators are replaced or the series skipped
    if method == "fc_start":
        assert report == {"scale_method": "fc_start", "baseline_time": 0.0, "series_total": 3, "skipped_series": 2}
        assert set(out["protein"]) == {"A"}
    else:
        assert set(out["protein"]) == {"A", "B", "C"} and set(out.loc[out["protein"] == "B", "psite"]) == {""}


def test_scaling_of_empty_and_unusable_tables():
    assert list(U.process_and_scale_raw_data(None, [0], ["protein"]).columns) == ["protein", "time", "fc"]
    assert U.process_and_scale_raw_data(pd.DataFrame({"protein": []}), [0], ["protein"]).empty
    out = U.process_and_scale_raw_data(pd.DataFrame({"protein": ["a"], "y": [1]}), [0], ["protein"])
    assert out.empty and not len(out.columns)


def test_softplus_and_its_inverse():
    x = np.array([-30.0, -1.0, 0.0, 3.0, 25.0, 800.0])
    y = U.softplus(x)
    assert np.allclose(y[:4], np.log1p(np.exp(x[:4]))) and y[4] == 25.0 and y[5] == 800.0
    assert np.allclose(U.inv_softplus(y[1:4]), x[1:4])
    assert np.isfinite(U.inv_softplus(np.array([0.0, -1.0]))).all()  # floored at 1e-12


def test_design_bounds_follow_the_grids_and_refuse_what_has_none():
    grids = {"protein": [0, 1, 11], "rna": [0, 2, 22], "phospho": [0, 0.5, 5.5]}
    d = U.design_rate_bounds(grids, delta=0.2)
    assert d["delta_source"] == "given"
    assert d["grids"]["rna"] == pytest.approx({"T_min": 22.0, "dt_min_min": 2.0, "k_min": -math.log(0.8) / 22,
                                               "k_max": -math.log(0.2) / 2})
    assert d["groups"]["B_i"]["k_max"] == d["grids"]["rna"]["k_max"]
    default = U.design_rate_bounds()
    assert default["delta"] == U.DESIGN_DELTA_ASSUMED and "assumption" in default["delta_source"]
    for bad in (0.0, 0.5):
        with pytest.raises(ValueError, match="delta must lie"):
            U.design_rate_bounds(grids, delta=bad)
    with pytest.raises(ValueError, match="two distinct points"):
        U.design_rate_bounds({**grids, "rna": [1, 1]})


def test_optimized_sets_are_the_parameters_with_a_box():
    idx = SimpleNamespace(N=2, proteins=["A", "B"], kinases=["K1", "K2"], sites=[["S_1", "S_2"], ["Y_3"]])
    slices = {"A_i": slice(0, 2), "c_k": slice(2, 4), "Dp_i": slice(4, 7)}
    xl = np.zeros(7)
    xu = np.array([1.0, 0, 0, 1, 0, 1, 0])
    assert U.get_optimized_sets(idx, slices, xl, xu) == ({"A"}, {"A_S_2"}, {"K2"})
    assert U.get_optimized_sets(idx, {}, xl, xu) == (set(), set(), set())
    with pytest.raises(ValueError, match="A_i slice size 1"):
        U.get_optimized_sets(idx, {"A_i": slice(0, 1)}, xl, xu)
    with pytest.raises(ValueError, match="Dp_i slice size 2"):
        U.get_optimized_sets(idx, {"Dp_i": slice(0, 2)}, xl, xu)


# ------------------------------------------------------------------------------------------------- Laplace and zeus
@pytest.mark.parametrize("c, label", [(0.95, "data-determined"), (0.9, "partly determined"),
                                      (0.3, "weakly determined"), (-3.0, "prior-dominated"),
                                      (float("nan"), "not assessed"), (-np.inf, "not assessed")])
def test_contraction_bands(c, label):
    assert ps.contraction_label(c) == label


def test_the_rank_tolerance_accepts_what_a_normal_prior_constrains():
    table = pd.DataFrame({"estimate": [1, 1, 0], "objectivePriorType": ["normal", "uniform", "normal"],
                          "objectivePriorParameters": ["0;2", "0;1", "0;0.001"]})
    tol, rule = ps.rank_tolerance(table, 1e12, 1e-8)
    assert tol == pytest.approx(0.5 * 0.25 / (1e12 + 0.25)) and "smallest prior precision" in rule
    assert ps.rank_tolerance(table, 1.0, 1e-8)[0] == 1e-8  # never larger than the default
    tol, rule = ps.rank_tolerance(table.assign(estimate=0), 1e12, 1e-8)
    assert tol == 1e-8 and "no normal prior" in rule


def test_the_prior_variance_is_that_of_the_truncated_prior():
    from scipy.stats import truncnorm

    row = pd.Series({"lowerBound": -1.0, "upperBound": 2.0, "objectivePriorType": "uniform",
                     "objectivePriorParameters": "-1;2"})
    assert ps._prior_variance(row) == pytest.approx(9 / 12)
    row["objectivePriorType"], row["objectivePriorParameters"] = "normal", "0.5;1.0"
    assert ps._prior_variance(row) == pytest.approx(truncnorm(-1.5, 1.5, loc=0.5, scale=1.0).var())


def _problem(obs="log_fc_gaussian", **prior):
    return SimpleNamespace(sys=SimpleNamespace(observation_model=obs),
                           prior=SimpleNamespace(**{"active": True, "mode": "likelihood", "n_hyper": 0, **prior}))


def test_mcmc_is_only_allowed_for_a_log_density():
    pz.check_allowed(_problem())
    with pytest.raises(ValueError, match="log_fc_gaussian"):
        pz.check_allowed(_problem(obs="linear_fc_mse"))
    with pytest.raises(ValueError, match="penalty"):
        pz.check_allowed(_problem(mode="penalty"))
    with pytest.raises(ValueError, match="hyperparameters"):
        pz.check_allowed(_problem(n_hyper=1))


def _layout(n=3):
    return pz.Layout([f"A_i[{i}]" for i in range(n)], np.array([0.3, -0.2, 0.1]), np.full(n, -5.0), np.full(n, 5.0),
                     np.ones(n, bool), np.zeros(n))


def test_the_conditional_laplace_normal_is_the_gaussian_conditional():
    lay = _layout()
    mean = np.array([0.0, 0.1, 0.2])
    L = np.array([[1.0, 0, 0], [0.5, 0.8, 0], [0.2, -0.3, 0.9]])
    cov = L @ L.T
    m, c, form = pz.conditional_laplace(mean, cov, [0], lay)
    K = [1, 2]
    A = cov[np.ix_([0], K)] @ np.linalg.inv(cov[np.ix_(K, K)])
    assert form == "conditional"
    assert m == pytest.approx(mean[[0]] + A @ (lay.ell_hat[K] - mean[K]))
    assert c == pytest.approx(cov[np.ix_([0], [0])] - A @ cov[np.ix_(K, [0])])
    assert c[0, 0] == pytest.approx(1.0 / np.linalg.inv(cov)[0, 0])


def test_a_protein_outside_the_network_is_refused():
    idx = SimpleNamespace(proteins=["A"], sites=[["S_1"]], kinases=[])
    with pytest.raises(ValueError, match="protein 'Z' is not in the run's network"):
        pz.job_index(_layout(), idx, "Z", "protein")


def test_protein_without_estimated_parameters_is_skipped():
    lay = pz.Layout(["A_i[A]", "A_i[B]"], np.zeros(2), np.zeros(2), np.ones(2), np.array([True, False]), np.zeros(2))
    problem = SimpleNamespace(idx=SimpleNamespace(proteins=["A", "B"], sites=[[], []], kinases=[]))
    assert pz.jobs(problem, lay, {"scope": "protein", "proteins": "all"}) == {"A": [0]}


def test_start_walkers_have_a_finite_density_inside_the_bounds():
    rng = np.random.default_rng(0)
    target = lambda x: -float(x @ x) if x[0] > 0 else -np.inf  # noqa: E731
    X, Z = pz.start_ball(target, np.zeros(2), np.eye(2), np.full(2, -0.5), np.full(2, 0.5), 6, 1.0, rng)
    assert np.all(X[:, 0] > 0) and np.all(np.abs(X) <= 0.5) and np.allclose(Z, -(X ** 2).sum(axis=1))
    with pytest.raises(RuntimeError, match="could not draw starting walkers"):
        pz.start_ball(lambda x: -np.inf, np.zeros(2), np.eye(2), np.full(2, -0.5), np.full(2, 0.5), 2, 1.0, rng)


def test_split_rhat_separates_agreeing_from_disagreeing_chains(tmp_path):
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(200, 4, 2)), rng.normal(size=(200, 4, 2))
    assert np.all(np.abs(pz.split_rhat([a, b]) - 1) < 0.05)
    b[..., 1] += 5.0
    r = pz.split_rhat([a, b])
    assert abs(r[0] - 1) < 0.05 and r[1] > 2
    assert np.isnan(pz.split_rhat([a[:3]])).all()  # too short to split
    x, y = pz.read_chain(tmp_path, 0)
    assert x.size == 0 and y.size == 0


def test_a_failed_simulation_has_zero_density(monkeypatch, tmp_path):
    def value(raw):
        if raw[0] > 0:
            raise RuntimeError("solver")
        return float("nan") if raw[1] > 0 else 2.0

    from phoskintime.networkmodel.model import parameterisation as P

    monkeypatch.setattr(pz, "_CACHE", {str(tmp_path): SimpleNamespace(value=value)})
    monkeypatch.setattr(pz, "layout", lambda problem: _layout())
    monkeypatch.setattr(pz, "_problem", lambda run: pz._CACHE[run])
    monkeypatch.setattr(P, "to_raw_np", lambda k, index=None: np.log(k))
    target = pz.LogPosterior(tmp_path, [0, 1])
    assert target([-1.0, -1.0]) == -2.0
    assert target([1.0, -1.0]) == -np.inf and target([-1.0, 1.0]) == -np.inf


# ------------------------------------------------------------------------------------------------- profile refits
def test_walk_settings_refuse_nonsense_and_serialise():
    for bad in ({"max_nfev": 0}, {"restarts": -1}, {"jitter": ()}, {"jitter": (0.0,)}, {"min_step": 0.5}):
        with pytest.raises(ValueError):
            W.WalkSettings(**bad)
    assert W.WalkSettings(restarts=0, jitter=()).to_dict()["jitter"] == []


def test_a_jittered_start_keeps_the_held_parameter_and_the_box():
    u = np.zeros(3)
    lo, hi = np.full(3, -1.0), np.full(3, 1.0)
    for jitter in ((50.0,), (math.inf,)):
        out = W.jitter_start(u, lo, hi, 1, jitter, seed=1, key=(1, 0, 1, 1))
        assert out[1] == 0.0 and np.all(out >= lo) and np.all(out <= hi) and np.any(out != 0)
        assert np.array_equal(out, W.jitter_start(u, lo, hi, 1, jitter, seed=1, key=(1, 0, 1, 1)))
    assert not np.array_equal(out, W.jitter_start(u, lo, hi, 1, (math.inf,), seed=1, key=(1, 1, 1, 1)))


class _Quadratic:
    """A stand-in for sbmlsim's problem: residuals of a linear least-squares problem."""

    def __init__(self, fail=False):
        self._last_evaluation_failed = False
        self.fail = fail

    def residuals(self, u):
        if self.fail:
            raise RuntimeError("solver")
        return np.array([u[0] - 1.0, u[1] - u[0]])


@pytest.mark.parametrize("fail", [False, True])
def test_a_refit_holds_the_profiled_parameter_and_reports_a_failure(monkeypatch, fail):
    monkeypatch.setattr(W, "_PROBLEM", {"problem": _Quadratic(fail), "lower": np.full(2, -5.0),
                                        "upper": np.full(2, 5.0), "tolerance": 1e-12, "rtol": 1e-10,
                                        "max_nfev": 100})
    res = W._refit(W.Task(0, 3.0, np.array([3.0, -2.0])))
    if fail:
        assert not res.ok and math.isnan(res.cost) and np.array_equal(res.u, [3.0, -2.0])
    else:
        assert res.ok and res.u[0] == 3.0 and res.u[1] == pytest.approx(3.0, abs=1e-6)
        assert res.cost == pytest.approx(2.0, abs=1e-9)


def test_more_time_columns_than_time_points_is_an_error():
    """KNOWN_ISSUES V14 and N37: a time column whose time is not on the grid is refused, as the readers do; a grid
    time without a column has no values; positional x1.. columns are refused with the conversion command."""
    from phoskintime.networkmodel.data.io import InputError

    with pytest.raises(InputError, match=r"1 time column\(s\) not on the input time grid: \['20'\]"):
        U.process_and_scale_raw_data(_wide(), [0.0, 5.0, 10.0], ["protein", "psite"])
    out = U.process_and_scale_raw_data(_wide().drop(columns="20"), [0.0, 5.0, 10.0, 20.0], ["protein", "psite"],
                                       scale_method="raw")
    assert set(out["time"]) == {0.0, 5.0, 10.0}  # a grid time without a column has no values
    positional = pd.DataFrame({"protein": ["a"], "x1": [1.0], "x2": [2.0]})
    with pytest.raises(InputError, match="phoskintime convert-times"):
        U.process_and_scale_raw_data(positional, [0.0, 5.0], ["protein"])
    out = U.process_and_scale_raw_data(positional, [0.0, 5.0], ["protein"], scale_method="raw", positional_ok=True)
    assert out["time"].tolist() == [0.0, 5.0]  # the rebuild of a run made with v0.7.1 or earlier
