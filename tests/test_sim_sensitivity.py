"""phoskintime.networkmodel.sim.sensitivity: designs, scans, indices and the per-observable Morris table, in sbmlsim.

The model is the synthetic two-gene system of ``tests.test_export_petab.Sys`` (EGFR, MAPK1), written as SBML once
per module. The scans are kept small -- a few Morris trajectories, a dozen output steps -- because what is under test
is this module's own logic: what it refuses, how it wires a design to a scan and a scan to its indices, and the shape
of what it writes. The numerics of the indices are sbmlsim's and are tested there.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.sim import sensitivity as S

#: the two kinase gains: positive, and every site depends on at least one of them
PARAMS = ["ck_EGFR", "ck_MAPK1"]
SCAN = {"start": 0.0, "end": 30.0, "steps": 12}


def _members(draw):
    """The population's parameters from its covariate, for every member at once (sbmlsim calls it vectorised, so
    every value has the population's length). Module level: sbmlsim pickles it for its workers."""
    weight = np.asarray(draw["weight"], dtype=float)
    return {"ck_EGFR": 0.06 * weight, "ck_MAPK1": np.full_like(weight, 0.5)}


@pytest.fixture(scope="module")
def sbml(tmp_path_factory):
    """The synthetic model as an SBML file."""
    import phoskintime.networkmodel.exchange.sbml as sx
    from phoskintime.networkmodel.exchange.sbml_model import write_sbml
    from tests.test_export_petab import Sys

    s = Sys(0)
    path = tmp_path_factory.mktemp("sens") / "model.xml"
    assert write_sbml(sx.make_plan(s, s.p, model_code=0), s, path)["errors"] == 0
    return path


@pytest.fixture(scope="module")
def model(sbml):
    from phoskintime.networkmodel.sim.model import load

    return load(sbml)


@pytest.fixture(scope="module")
def morris(sbml):
    """One small per-observable Morris analysis: (table, result)."""
    return S.by_observable(sbml, PARAMS, observables=["P_EGFR", "P_MAPK1"], trajectories=4, seed=3,
                           num_resamples=20, **SCAN)


# ---------------------------------------------------------------------------------------- distributions

def test_without_bounds_a_parameter_varies_by_the_spread_around_its_fitted_value(model):
    dist = S.bound_distributions(model, PARAMS, spread=4.0)
    for pid in PARAMS:
        value = float(model.parameters[pid])
        assert dist[pid].lower == pytest.approx(value / 4.0) and dist[pid].upper == pytest.approx(value * 4.0)


def test_given_bounds_win_over_the_spread(model):
    dist = S.bound_distributions(model, PARAMS, lower={"ck_EGFR": 0.01}, upper={"ck_EGFR": 0.2})
    assert (dist["ck_EGFR"].lower, dist["ck_EGFR"].upper) == (0.01, 0.2)
    value = float(model.parameters["ck_MAPK1"])           # the other one still takes the spread
    assert dist["ck_MAPK1"].upper == pytest.approx(value * S.SPREAD)


@pytest.mark.parametrize("kwargs, message", [
    ({"parameters": ["no_such_parameter"]}, "has no parameter"),
    ({"parameters": ["ck_EGFR"], "lower": {"ck_EGFR": 0.5}, "upper": {"ck_EGFR": 0.1}}, "0 < lower < upper"),
    ({"parameters": ["ck_EGFR"], "lower": {"ck_EGFR": 0.0}}, "0 < lower < upper"),
])
def test_a_range_a_log_uniform_cannot_take_is_refused(model, kwargs, message):
    with pytest.raises(S.SensitivityError, match=message):
        S.bound_distributions(model, **kwargs)


# ---------------------------------------------------------------------------------------------- designs

@pytest.mark.parametrize("kind, n", [("morris", 8), ("sobol", 8), ("fast", 65), ("lhs", 8), ("random", 8)])
def test_every_named_design_is_built(model, kind, n):
    dist = S.bound_distributions(model, PARAMS)
    built = S.design(kind, dist, n, seed=1)          # FAST needs more than 4 M^2 = 64 points
    assert built is not None


def test_the_local_design_steps_each_parameter_and_needs_the_model(model, sbml):
    dist = S.bound_distributions(model, PARAMS)
    assert S.design("local", dist, 0, delta=0.05, model=sbml) is not None
    with pytest.raises(S.SensitivityError, match="needs the model"):
        S.design("local", dist, 0)


def test_an_unknown_design_is_refused(model):
    with pytest.raises(S.SensitivityError, match="unknown design"):
        S.design("grid", S.bound_distributions(model, PARAMS), 4)


# ------------------------------------------------------------------------------------- scans and indices

@pytest.mark.parametrize("kind, n", [("sobol", 16), ("fast", 65)])
def test_a_variance_based_design_gives_first_and_total_order_indices(model, sbml, kind, n):
    dist = S.bound_distributions(model, PARAMS)
    built = S.design(kind, dist, n, seed=2)
    obs = S.scalar_observables(model, ["P_EGFR"])     # one index per parameter needs a scalar observable
    result = S.run_design(sbml, built, keep=[o.id for o in obs], observables=obs, **SCAN)
    si = S.indices(kind, result, num_resamples=10)
    s1 = si.index("S1")
    assert tuple(s1.dims) == ("parameter", "observable")
    assert set(map(str, s1.coords["parameter"].values)) == set(PARAMS)
    assert np.isfinite(np.asarray(s1.values, float)).all()
    charts = S.charts(si, "P_EGFR__mean", index="S1")
    assert set(charts) == {"heatmap", "indices"}       # S1/ST to draw; no mu/sigma scatter for this design


def test_local_sensitivities_from_the_local_design(model, sbml):
    built = S.design("local", S.bound_distributions(model, PARAMS), 0, delta=0.05, model=sbml)
    result = S.run_design(sbml, built, keep=["P_EGFR"], **SCAN)
    si = S.indices("local", result, observables=["P_EGFR"])
    assert si is not None


@pytest.mark.parametrize("kind, message", [("grid", "unknown design"), ("lhs", "is a sample"),
                                           ("random", "is a sample")])
def test_indices_of_a_sample_or_an_unknown_design_are_refused(kind, message):
    with pytest.raises(S.SensitivityError, match=message):
        S.indices(kind, result=None)


def test_a_population_is_a_design_like_any_other(sbml):
    from sbmlsim.simulation.sampling import LogUniform

    built = S.population_design(_members, {"weight": LogUniform(lower=0.5, upper=2.0)}, 5, seed=4)
    result = S.run_design(sbml, built, keep=["P_EGFR"], **SCAN)
    assert result is not None


# ----------------------------------------------------------------------------------- scalar observables

@pytest.mark.parametrize("reduce, expect", [("mean", "mean(P_EGFR)"), ("max", "max(P_EGFR)"),
                                            ("min", "min(P_EGFR)"), ("last", "at(P_EGFR, 30.0)")])
def test_each_reduction_names_its_observable_and_writes_its_formula(model, reduce, expect):
    (obs,) = S.scalar_observables(model, ["P_EGFR"], reduce=reduce, end=30.0)
    assert obs.id == f"P_EGFR__{reduce}" and obs.formula == expect


def test_a_mapping_gives_one_observable_per_expression(model):
    obs = S.scalar_observables(model, {"EGFR_total": "P_EGFR + X_EGFR_T_693 + X_EGFR_Y_1172"})
    assert [o.id for o in obs] == ["EGFR_total"] and obs[0].formula == "mean(P_EGFR + X_EGFR_T_693 + X_EGFR_Y_1172)"


def test_without_names_every_state_is_an_observable(model):
    obs = S.scalar_observables(model)
    assert {o.id for o in obs} == {f"{s}__mean" for s in model.species}


@pytest.mark.parametrize("kwargs, message", [
    ({"names": ["P_EGFR"], "reduce": "median"}, "unknown reduction"),
    ({"names": ["P_EGFR"], "reduce": "last"}, "needs the last output time"),
    ({"names": []}, "no observable"),
])
def test_an_observable_that_cannot_be_reduced_is_refused(model, kwargs, message):
    with pytest.raises(S.SensitivityError, match=message):
        S.scalar_observables(model, **kwargs)


# ------------------------------------------------------------------------------- the per-observable table

def test_the_table_is_one_row_per_parameter_and_observable(morris):
    table, _ = morris
    assert list(table.columns) == ["Parameter", "observable", *S.MORRIS_INDICES]
    assert len(table) == len(PARAMS) * 2
    assert set(table["Parameter"]) == set(PARAMS)
    assert set(table["observable"]) == {"P_EGFR__mean", "P_MAPK1__mean"}
    # sorted by observable, then by mu_star from the largest down
    for _, part in table.groupby("observable", sort=False):
        assert list(part["mu_star"]) == sorted(part["mu_star"], reverse=True)
    assert (table["mu_star"] >= 0).all() and np.isfinite(table[list(S.MORRIS_INDICES)].to_numpy(float)).all()


def test_ready_made_observables_are_taken_as_they_are(sbml, model):
    obs = S.scalar_observables(model, ["P_EGFR"], reduce="max")
    table, _ = S.by_observable(sbml, PARAMS, observables=obs, trajectories=3, num_resamples=10, **SCAN)
    assert set(table["observable"]) == {"P_EGFR__max"}


def test_no_parameter_to_vary_is_refused(sbml):
    with pytest.raises(S.SensitivityError, match="no parameter"):
        S.by_observable(sbml, [], **SCAN)


def test_a_timecourse_index_has_no_one_row_table(model, sbml):
    """Without a scalar reduction an index is spread over time; the table refuses rather than average it away."""
    built = S.design("morris", S.bound_distributions(model, PARAMS), 3, seed=1)
    result = S.run_design(sbml, built, keep=["P_EGFR"], **SCAN)
    si = S.indices("morris", result, observables=["P_EGFR"], num_resamples=10)
    with pytest.raises(S.SensitivityError, match="no scalar observable with the index"):
        S.morris_table(si)


def test_the_table_refuses_an_index_spread_over_more_than_parameter_and_observable():
    """sbmlsim's ``index`` refuses a timecourse itself today, so this guard of ``morris_table`` is reached only if a
    result hands back an index with a time axis; a stand-in result checks that it still refuses rather than flatten."""
    import xarray as xr

    class Spread:
        def index(self, name):
            return xr.DataArray(np.zeros((2, 1, 3)), dims=("parameter", "observable", "time"))

    with pytest.raises(S.SensitivityError, match="spread over"):
        S.morris_table(Spread(), indices=("mu_star",))


def test_an_index_the_result_lacks_is_refused(morris):
    _, si = morris
    with pytest.raises(S.SensitivityError, match="no scalar observable with the index"):
        S.morris_table(si, indices=("mu_star", "S1"))


def test_the_table_is_written_beside_the_run(morris, tmp_path):
    table, _ = morris
    path = S.write_by_observable(table, tmp_path / "sensitivity")
    assert path.name == S.BY_OBSERVABLE_CSV and path.is_file()
    pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)


# --------------------------------------------------------------------------------------------- the charts

def test_the_morris_charts_and_their_files(morris, tmp_path):
    _, si = morris
    charts = S.morris_charts(si, "P_EGFR__mean", title="test")
    assert set(charts) == {"heatmap", "morris"}
    assert set(S.morris_charts(si)) == {"heatmap"}         # without an observable, no mu/sigma scatter
    paths = S.save_charts(charts, tmp_path / "charts", prefix="p")
    assert {p.name for p in paths.values()} == {"p_heatmap.json", "p_morris.json"}
    for p in paths.values():
        json.loads(p.read_text(encoding="utf-8"))          # the figure contract's spec is JSON


def test_the_generic_charts_of_a_morris_result(morris):
    """``charts`` called ``plot_indices`` unconditionally, which sbmlsim refuses for a Morris result, so it raised for
    every Morris result although its docstring promised a Morris scatter for one. Both plots are now optional."""
    _, si = morris
    assert set(S.charts(si, "P_EGFR__mean", index="mu_star")) == {"heatmap", "morris"}
