"""A mechanism file's own parameter groups (KNOWN_ISSUES V50 (a), owner decision 2026-12-19: with priors in the file).

A ``[[parameters]]`` entry after the eight shipped groups declares a new group with its scope, SBML name, bounds,
start ``value`` and ``prior``. It joins θ after every shipped group (and the weight-smoothing λ), the System carries
it like the eight, the SBML model has one parameter per entity, and the prior is the file's.
"""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.model import mechanism as M
from tests.mechanism_files import written_out

RHO = '''
[[parameters]]
id = "rho"
per = "protein"
sbml = "rho"
unit = "dimensionless"
tags = ["saturation"]
label = "saturation of the kinase inflow by the unmodified form"
bounds = { lower = "1e-6", upper = "10" }
value = 0.1
prior = { family = "lognormal", center = 0.1, width = 2.0, source = "test: a broad prior" }
'''
S_SHIPPED = 'formula = "sum(site_kinases, ({w}) * {K})"'
S_SATURATING = 'formula = "sum(site_kinases, ({w}) * {K}) / (1 + {rho} * {P})"'


def _text(extra=RHO, s=S_SATURATING):
    return written_out("distributive").replace(S_SHIPPED, s) + extra  # A_i written out (a shipped group)


def _file(tmp_path, text=None):
    path = tmp_path / "saturating.toml"
    path.write_text(text if text is not None else _text(), encoding="utf-8")
    return path


def test_the_loader_reads_a_declared_group(tmp_path):
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = M.load(_file(tmp_path))
    assert list(mech.declared) == ["k_basal", "rho"]  # k_basal: the shipped file's own group (N32)
    assert mech.declared["rho"]["value"] == 0.1 and mech.declared["rho"]["prior"]["family"] == "lognormal"
    table = ParameterTable.of(mech)
    assert table.ids[-1] == "rho" and len(table.ids) == 10
    assert "rho" in mech.bounds
    assert list(M.load(M.MODELS_DIR / "distributive.toml").declared) == ["k_basal"]


@pytest.mark.parametrize("change, message", [
    (lambda t: t.replace("value = 0.1\n", ""), "needs value"),
    (lambda t: t.replace('prior = { family = "lognormal", center = 0.1, width = 2.0, source = "test: a broad prior" }\n',
                         ""), "needs prior"),
    (lambda t: t.replace('id = "rho"', 'id = "lambda_kin"'), "not \\['lambda_kin'"),
    (lambda t: t.replace('sbml = "rho"', 'sbml = "A"'), "share an sbml name"),
])
def test_bad_declared_groups_are_refused(tmp_path, change, message):
    with pytest.raises(M.MechanismError, match=message):
        M.load(_file(tmp_path, change(_text())))


def test_a_shipped_group_takes_a_start_value_but_no_prior(tmp_path):
    """v0.7.4: the eight groups' start values are the file's (``value``); their prior is still the run's."""
    import re

    base = re.sub(r'(id = "A_i"\n)value = [^\n]*\n', r"\1", _text(), count=1)
    text = base.replace('id = "A_i"\n', 'id = "A_i"\nvalue = 2.5\n', 1)
    assert M.load(_file(tmp_path, text)).starts["A_i"] == {"value": 2.5, "source": None}
    for bad in ("0.0", '"kinopt_beta"', "true"):
        with pytest.raises(M.MechanismError, match="value must be a number > 0"):
            M.load(_file(tmp_path, base.replace('id = "A_i"\n', f'id = "A_i"\nvalue = {bad}\n', 1)))
    with pytest.raises(M.MechanismError, match="kinase's start"):
        M.load(_file(tmp_path, base.replace('id = "A_i"\n', 'id = "A_i"\nvalue = "kinopt_beta_or_one"\n', 1)))
    prior = base.replace('id = "A_i"\n', 'id = "A_i"\nprior = { family = "lognormal", center = 1.0, width = 2.0 }\n', 1)
    with pytest.raises(M.MechanismError, match="prior is for a file's own groups"):
        M.load(_file(tmp_path, prior))


#: the start values of the eight groups in v0.7.3, where they were Python constants (fit.posterior_objective)
V073_STARTS = {"A_i": 1.0, "B_i": 0.05, "C_i": 0.5, "D_i": 0.05, "Dp_i": 0.1, "E_i": 1.0, "tf_scale": 1.0}


@pytest.mark.parametrize("family", ["distributive", "sequential", "combinatorial", "saturation"])
def test_the_shipped_files_give_the_v073_start_values(family):
    mech = M.load(M.MODELS_DIR / f"{family}.toml")
    starts = M.start_values_of(mech)
    groups = {g.id for g in M.parameter_groups_of(mech)} & set(M.PARAMETER_GROUPS)
    assert set(starts) == groups
    for gid, s in starts.items():
        if gid == "c_k":
            assert s == {"value": None, "source": "kinopt_beta_or_one"}
        else:
            assert s == {"value": V073_STARTS[gid], "source": None}, gid
    assert M.KINASE_START_FLOOR == 0.01


def test_a_family_of_its_own_must_give_each_start(tmp_path):
    import re

    text = re.sub(r'(?m)^value = [0-9.]+  # start value of the fit\n', "", _text())
    text = re.sub(r'family = "[a-z]+"', 'family = "my_model"', text, count=1)
    mech = M.load(_file(tmp_path, text))
    with pytest.raises(M.MechanismError, match="no shipped file to take a start from"):
        M.start_values_of(mech)


def test_theta_layout_and_unpack():
    from phoskintime.networkmodel.model.params import SHIPPED_GROUPS, init_raw_params, unpack_params

    defaults = {"A_i": np.ones(2), "B_i": np.ones(2), "C_i": np.ones(2), "D_i": np.ones(2), "E_i": np.ones(2),
                "c_k": np.ones(1), "tf_scale": 1.0, "Dp_i": np.ones(3), "rho": np.full(2, 0.1)}
    bounds = {k: (1e-6, 10.0) for k in defaults}
    theta, slices, lo, hi = init_raw_params(defaults, bounds)
    assert list(slices) == [*SHIPPED_GROUPS, "rho"] and slices["rho"] == slice(15, 17)
    p = unpack_params(theta, slices)
    np.testing.assert_allclose(p["rho"], [0.1, 0.1], rtol=1e-12)
    # with the weight-smoothing λ, a declared group comes after it (the shipped θ positions do not move)
    theta2, slices2, *_ = init_raw_params({**defaults, "lambda_kin": 0.5}, {**bounds, "lambda_kin": (1e-6, 1.0)})
    assert list(slices2)[-2:] == ["lambda_kin", "rho"]


def test_the_prior_comes_from_the_file(tmp_path):
    from phoskintime.networkmodel.fit.priors import PriorSpecError, with_declared

    mech = M.load(_file(tmp_path))
    spec = {"global": {"mode": "penalty", "source": "x"}, "group": {"A_i": {"family": "flat", "source": "x"}}}
    out = with_declared(spec, mech)
    assert out["group"]["rho"]["family"] == "lognormal" and "rho" not in spec["group"]
    bad = M.load(_file(tmp_path, _text().replace('source = "test: a broad prior"', 'source = "x", colour = 1')))
    with pytest.raises(PriorSpecError, match="unknown keys"):  # the prior's keys are checked by the fit
        with_declared(spec, bad)
    with pytest.raises(PriorSpecError, match="names 'rho'"):
        with_declared({**spec, "group": {**spec["group"], "rho": {"family": "flat", "source": "x"}}}, mech)


def test_the_model_without_data_compiles_and_reads_the_group(tmp_path):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    values = {**VALUES, "rho": 0.5}
    model = U.build(_file(tmp_path, _text() + EXPR), kin, tf, parameters=values,
                    provenance={g: "estimate" for g in values})
    import roadrunner

    rr = roadrunner.RoadRunner(str(model.write(tmp_path / "out")))
    assert rr["rho_A"] == 0.5
    expected = (rr["Kt_K1"] + rr["Kt_K2"]) / (1 + 0.5 * rr["P_A"])  # A's site S_2: kinases K1 and K2, weight 1
    assert rr["S_A_S_2"] == pytest.approx(expected, rel=1e-12)
    assert np.isfinite(np.asarray(rr.simulate(0.0, 30.0, 7))).all()


def test_the_problem_fits_the_group_with_the_file_prior(tmp_path):
    """The example project with the saturating file: θ ends with rho per protein, its prior rows are the file's,
    and the objective is finite at θ_start."""
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(_file(tmp_path))], work_dir=tmp_path / "work")
    names = list(prob.parameter_names)
    rho = [n for n in names if n.startswith("rho[")]
    assert rho and names[-len(rho):] == rho
    rows = [r for r in prob.prior.rows if r["group"] == "rho"]
    assert len(rows) == len(rho) and all(r["family"] == "lognormal" for r in rows)
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))


def test_the_petab_export_carries_the_group(tmp_path):
    """The PEtab problem of that run has one parameter per rho, with the file's prior, and passes its self-check."""
    import pandas as pd

    from phoskintime.networkmodel.exchange import petab
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(_file(tmp_path))], work_dir=tmp_path / "work")
    ref = petab.export_problem(prob, prob.theta_start, tmp_path / "petab", eff=prob.settings)
    par = pd.read_csv(next((tmp_path / "petab").glob("parameters*.tsv")), sep="\t")
    rows = par[par["parameterId"].str.startswith("rho_")]
    assert len(rows) == sum(1 for n in prob.parameter_names if n.startswith("rho["))
    assert (rows["estimate"] == 1).all()
    assert ref  # the export's record (its self-check raises on a mismatch)
