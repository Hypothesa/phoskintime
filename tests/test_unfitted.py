"""A model without data (mechanism v2 step 6, owner decision 4): [[inputs]], model.unfitted, phoskintime build.

The synthetic example's network (phoskintime.networkmodel.run.example) with constant weights and an ``expr`` kinase
input compiles and simulates from an empty data folder; what needs data refuses with an error naming it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.inputs import InputError, levels, parse_inputs, sbml_formula

FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")
EXPR = '''
[[inputs]]
id = "kinase_drive"
kind = "expr"
value = "1 + 2 * exp(-0.1 * t)"
grid = [0, 5, 10, 30, 60]
source = "user"
'''
VALUES = {"A_i": 0.1, "B_i": 0.1, "C_i": 0.1, "D_i": 0.05, "E_i": 0.2, "c_k": 0.5, "tf_scale": 1.0, "Dp_i": 0.05}


def _example_edges():
    """The synthetic example's kinase and TF edges (run.example.write_inputs), every weight 1 (uniform)."""
    kin = pd.DataFrame({"protein": ["A", "A", "A", "B", "B", "K1"], "psite": ["S_1", "S_2", "S_2", "Y_4", "Y_4", "T_3"],
                        "kinase": ["K1", "K1", "K2", "K1", "K2", "K2"], "alpha": 1.0})
    tf = pd.DataFrame({"tf": ["T1", "T1", "T2", "T3", "A"], "target": ["A", "B", "A", "K1", "B"], "alpha": 1.0})
    return kin, tf


def _mechanism(tmp_path, family="distributive", inputs=EXPR):
    path = tmp_path / f"{family}_input.toml"
    path.write_text((M.MODELS_DIR / f"{family}.toml").read_text(encoding="utf-8") + inputs, encoding="utf-8")
    return path


# ---- [[inputs]] -----------------------------------------------------------------------------------------------------
def test_expr_input_levels_and_sbml():
    inp = parse_inputs([{"id": "kinase_drive", "kind": "expr", "value": "1 + 2 * exp(-0.1 * t)",
                         "grid": [0, 10]}], "x")["kinase_drive"]
    t = np.array([0.0, 10.0, 30.0])
    assert np.allclose(levels(inp, "K1", t), 1 + 2 * np.exp(-0.1 * t), rtol=1e-15)
    assert "exp(" in sbml_formula(inp, "K1") and "time" in sbml_formula(inp, "K1")


def test_table_and_pchip_inputs_per_kinase():
    entries = [{"id": "kinase_drive", "kind": "table", "knots": [0, 10, 20], "values": {"K1": [1, 3, 2], "K2": [1, 1, 1]}}]
    inp = parse_inputs(entries, "x")["kinase_drive"]
    assert np.allclose(levels(inp, "K1", [0, 5, 10, 15, 20, 99]), [1, 2, 3, 2.5, 2, 2])
    assert sbml_formula(inp, "K1").startswith("piecewise(")
    with pytest.raises(InputError, match="no values for kinase 'K3'.*never 1"):
        levels(inp, "K3", [0.0])
    p = parse_inputs([{"id": "kinase_drive", "kind": "pchip", "knots": [0, 10, 20], "values": [1, 3, 2]}],
                     "x")["kinase_drive"]
    assert np.allclose(levels(p, "K9", [0, 10, 20]), [1, 3, 2])  # one list: every kinase


@pytest.mark.parametrize("entry, message", [
    ({"id": "kinase_drive", "kind": "table", "knots": [0, 10], "values": [1, float("nan")]}, "never 1"),
    ({"id": "kinase_drive", "kind": "table", "knots": [0, 10], "values": [1]}, "1 values for 2 knots"),
    ({"id": "kinase_drive", "kind": "table", "knots": [10, 0], "values": [1, 1]}, "strictly increasing"),
    ({"id": "kinase_drive", "kind": "expr", "value": "x * t", "grid": [0, 1]}, "may only read t"),
    ({"id": "kinase_drive", "kind": "expr", "value": "log(t - 5)", "grid": [0, 10]}, "#1.*expected a positive input"),
    ({"id": "kinase_drive", "kind": "spline", "knots": [0, 1], "values": [1, 1]}, "kind must be"),
    # another id is a global input (no-hardcoding run, phase 4): it needs per = "global"
    ({"id": "ligand_drive", "kind": "expr", "value": "1", "grid": [0, 1]}, "is a global input"),
    ({"id": "1x", "kind": "expr", "value": "1", "grid": [0, 1]}, "id must be"),
    ({"id": "kinase_drive", "kind": "data", "grid": [0, 1]}, "takes no"),
])
def test_bad_inputs_are_errors(entry, message):
    with pytest.raises((InputError, ValueError), match=message):
        parse_inputs([entry], "x")


def test_the_shipped_mechanisms_read_the_data_drive():
    for fam in FAMILIES:
        assert M.load(M.MODELS_DIR / f"{fam}.toml").inputs == {}


def test_a_mechanism_file_reads_its_inputs(tmp_path):
    mech = M.load(_mechanism(tmp_path))
    assert mech.inputs["kinase_drive"].kind == "expr"
    bad = _mechanism(tmp_path, inputs=EXPR.replace('kind = "expr"', 'kind = "nope"'))
    with pytest.raises(M.MechanismError, match="kind must be"):
        M.load(bad)


# ---- model.unfitted -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILIES)
def test_the_example_network_compiles_and_simulates_without_data(tmp_path, family, monkeypatch):
    """§6.4.1: the synthetic example's mechanism, constant weights and an expr input, from an empty data folder."""
    from phoskintime.networkmodel import sim
    from phoskintime.networkmodel.model import unfitted as U

    empty = tmp_path / "data"
    empty.mkdir()
    monkeypatch.chdir(empty)
    kin, tf = _example_edges()
    model = U.build(_mechanism(tmp_path, family), kin, tf, parameters=VALUES,
                    provenance={g: "estimate" for g in VALUES}, kinase_source="uniform", tf_source="uniform")
    xml = model.write(tmp_path / "out")
    assert list(empty.iterdir()) == []  # nothing read from or written to the data folder
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert man["fitted"] is False and man["observations"] == 0
    assert man["inputs"][0]["role"] == "input" and man["inputs"][0]["observed"] is False
    n = len(pd.read_csv(tmp_path / "out" / "parameters.tsv", sep="\t"))
    assert man["parameters"]["provenance"] == {"estimate": n}
    prov = pd.read_csv(tmp_path / "out" / "parameter_provenance.csv")
    assert len(prov) == n and set(prov["provenance"]) == {"estimate"}
    rows = pd.read_csv(tmp_path / "out" / "parameters.tsv", sep="\t")
    assert len(rows) == len(model.sys.idx.kinases) + int((rows["group"] != "c_k").sum())
    fm = sim.load(xml)
    res = sim.simulate(fm, sim.preset("timecourse", fm, times=(0, 10, 60)))
    traj = res.trajectories
    assert np.isfinite(traj["value"]).all() and len(traj)
    t0 = traj[traj["time"] == 0.0]
    assert np.allclose(t0[t0.variable.str.startswith("R_")]["value"], 1.0)  # model_defaults


def test_the_kinase_drive_follows_the_expression(tmp_path):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    model = U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    formulas = dict(model.plan.assignments)
    assert formulas["K_K1"].startswith("ck_K1 * (") and "exp(" in formulas["K_K1"]


TABLE = """
[[inputs]]
id = "kinase_drive"
kind = "table"
knots = [0, 10, 30]
values = { K1 = [1, 3, 2], K2 = [1, 1, 1] }
"""


@pytest.mark.parametrize("inputs, expected", [
    (EXPR, lambda t: 1 + 2 * np.exp(-0.1 * t)),
    (TABLE, lambda t: np.interp(t, [0, 10, 30], [1, 3, 2])),
])
def test_the_sbml_model_computes_the_declared_input(tmp_path, inputs, expected):
    """The SBML model's kinase drive is the declared input itself (not a PCHIP through its grid values)."""
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    model = U.build(_mechanism(tmp_path, inputs=inputs), kin, tf, parameters=VALUES,
                    provenance={g: "estimate" for g in VALUES})
    xml = model.write(tmp_path / "out")
    t = np.array([0.0, 2.5, 7.0, 13.0, 21.0, 45.0])  # between the grid points too
    import roadrunner

    rr = roadrunner.RoadRunner(str(xml))
    k1 = []
    for ti in t:  # the rule's value at each time (it depends on time only)
        rr.model.setTime(float(ti))
        k1.append(rr["K_K1"])
    np.testing.assert_allclose(k1, expected(t), rtol=1e-12)
    assert "exp(" in rr.getCurrentSBML() or inputs is TABLE


def test_steady_state_initial_state(tmp_path):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    flat = EXPR.replace("1 + 2 * exp(-0.1 * t)", "1.5")
    model = U.build(_mechanism(tmp_path, inputs=flat), kin, tf, parameters=VALUES,
                    provenance={g: "estimate" for g in VALUES}, initial_state="steady_state")
    y = model.sys.y0()
    assert np.isfinite(y).all() and not np.allclose(y, model.sys.data_y0())


@pytest.mark.parametrize("change, message", [
    (lambda v, p: v.pop("E_i"), "no value for parameter group 'E_i'"),
    (lambda v, p: p.update(E_i="guess"), "provenance of 'E_i'"),
    (lambda v, p: p.pop("E_i"), "no provenance label"),
    (lambda v, p: v.update(A_i={"A": 1.0}), "no value for"),
    (lambda v, p: v.update(A_i=[1.0, 2.0]), "values for"),
])
def test_a_missing_value_or_provenance_is_an_error(tmp_path, change, message):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    vals, prov = dict(VALUES), {g: {"label": "literature", "reference": "10.1000/xyz"} for g in VALUES}
    change(vals, prov)
    with pytest.raises(U.UnfittedError, match=message):
        U.build(_mechanism(tmp_path), kin, tf, parameters=vals, provenance=prov)


def test_missing_edge_weights_and_a_data_drive_are_errors(tmp_path):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    prov = {g: "estimate" for g in VALUES}
    with pytest.raises(U.UnfittedError, match="missing column"):
        U.build(_mechanism(tmp_path), kin.drop(columns="alpha"), tf, parameters=VALUES, provenance=prov)
    kin.loc[0, "alpha"] = np.nan
    with pytest.raises(U.UnfittedError, match="never 1"):
        U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance=prov)
    with pytest.raises(U.UnfittedError, match="reads data"):
        U.build(M.MODELS_DIR / "distributive.toml", _example_edges()[0], tf, parameters=VALUES, provenance=prov)


def test_the_fit_refuses_a_problem_without_observations():
    from phoskintime.networkmodel.fit.problem import NoDataError, require_data

    with pytest.raises(NoDataError, match="the fit, profiles, the posterior, empirical Bayes"):
        require_data({"n_p": 0, "n_r": 0, "n_ph": 0})
    require_data({"n_p": 0, "n_r": 3, "n_ph": 0})


def test_phoskintime_build_command(tmp_path):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app

    kin, tf = _example_edges()
    kin.to_csv(tmp_path / "kin.csv", index=False)
    tf.to_csv(tmp_path / "tf.csv", index=False)
    (tmp_path / "p.toml").write_text("provenance = \"placeholder\"\n[values]\n"
                                     + "".join(f"{k} = {v}\n" for k, v in VALUES.items()))
    args = ["build", "--mechanism", str(_mechanism(tmp_path)), "--kinase-edges", str(tmp_path / "kin.csv"),
            "--tf-edges", str(tmp_path / "tf.csv"), "--parameters", str(tmp_path / "p.toml"),
            "--out", str(tmp_path / "m")]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 0, res.output
    assert (tmp_path / "m" / "model.xml").exists()
    bad = CliRunner().invoke(app, args[:-2] + ["--out", str(tmp_path / "n")] + ["--initial-state", "x"])
    assert bad.exit_code == 1 and "initial_state" in bad.output


def test_global_sensitivity_without_data(tmp_path):
    """Morris indices per observable on the SBML model of a model without data (sim.sensitivity.by_observable)."""
    from phoskintime.networkmodel.model import unfitted as U
    from phoskintime.networkmodel.sim import sensitivity as S

    kin, tf = _example_edges()
    model = U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    xml = model.write(tmp_path / "out")
    table, _ = S.by_observable(xml, ["ck_K1", "ck_K2"], observables=["X_A_S_1"], trajectories=2, levels=4, end=60.0,
                            steps=12, num_resamples=10, workers=1, progress=False)
    assert len(table) and np.isfinite(table.select_dtypes("number").to_numpy()).all()


# ---- value provenance (owner decision Q7): per parameter with fields, no default, prior_draw only from a draw -------
SHA = "a" * 64


def _rows(model):
    import pandas as pd

    from phoskintime.networkmodel.model import provenance as V
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    from phoskintime.networkmodel.model.unfitted import _rows as rows_of

    return pd.DataFrame(rows_of(ParameterTable.of(model.mechanism), model.sys.idx, model.provenance),
                        columns=list(V.COLUMNS)).set_index("parameter")


def test_provenance_per_parameter_with_fields(tmp_path):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    prov = {g: "estimate" for g in VALUES}
    prov["c_k"] = {"K1": {"label": "from_tool", "tool": "KinOpt", "sha256": SHA, "sheet": "Beta Values"},
                   "K2": {"label": "literature", "reference": "doi:10.1000/xyz", "note": "converted from 1/s"}}
    prov["D_i"] = {"label": "from_run", "source_run": "run-1", "source_bundle_sha256": SHA, "source_parameter": "same"}
    prov["E_i"] = "placeholder"
    model = U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance=prov)
    t = _rows(model)
    assert t.loc["c_k[K1]", "provenance"] == "from_tool" and t.loc["c_k[K1]", "sheet"] == "Beta Values"
    assert t.loc["c_k[K2]", "reference"] == "doi:10.1000/xyz"
    assert t.loc["D_i[A]", "source_parameter"] == "D_i[A]"  # "same": the parameter's own name
    assert model.manifest["parameters"]["provenance"]["placeholder"] == len([n for n in t.index if n.startswith("E_i[")])
    model.write(tmp_path / "out")
    assert (tmp_path / "out" / "parameter_provenance.csv").is_file()


@pytest.mark.parametrize("bad, message", [
    (None, "no provenance label"),
    ("user", "'user' is not a label"),
    ("prior_draw", "--draw-from-prior"),
    ("derived", "set by PhosKinTime"),
    ({"label": "literature"}, "needs \\['reference'\\]"),
    ({"label": "literature", "reference": "a paper"}, "neither a DOI"),
    ({"label": "from_tool", "tool": "KinOpt", "sha256": "x", "sheet": "Beta Values"}, "64 lowercase hex"),
    ({"label": "estimate", "colour": "red"}, "unknown field"),
])
def test_what_a_label_needs(tmp_path, bad, message):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    prov = {g: "estimate" for g in VALUES}
    prov["A_i"] = bad
    with pytest.raises(U.UnfittedError, match=message):
        U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance=prov)
    with pytest.raises(U.UnfittedError, match="no label for"):
        U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES, provenance={**prov, "A_i": "estimate",
                                                                               "c_k": {"K1": "estimate"}})


def test_draw_from_prior(tmp_path):
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    given = {g: v for g, v in VALUES.items() if g not in ("A_i", "D_i")}
    prov = {g: "estimate" for g in given}
    with pytest.raises(U.UnfittedError, match="no value for parameter group"):
        U.build(_mechanism(tmp_path), kin, tf, parameters=given, provenance=prov)
    a = U.build(_mechanism(tmp_path), kin, tf, parameters=given, provenance=prov, draw=U.Draw(seed=7))
    b = U.build(_mechanism(tmp_path), kin, tf, parameters=given, provenance=prov, draw=U.Draw(seed=7))
    c = U.build(_mechanism(tmp_path), kin, tf, parameters=given, provenance=prov, draw=U.Draw(seed=8))
    assert np.array_equal(a.parameters["A_i"], b.parameters["A_i"])  # the seed fixes the draw
    assert not np.array_equal(a.parameters["A_i"], c.parameters["A_i"])
    rec = a.manifest["parameters"]["draw"]
    assert rec["seed"] == 7 and set(rec["groups"]) == {"A_i", "D_i"} and len(rec["priors_sha256"]) == 64
    for g in ("A_i", "D_i"):  # inside the bounds without data
        lo, hi = rec["groups"][g]["lower"], rec["groups"][g]["upper"]
        assert np.all((a.parameters[g] >= lo) & (a.parameters[g] <= hi))
    t = _rows(a)
    drawn = t[t["provenance"] == "prior_draw"]
    assert set(n.split("[")[0] for n in drawn.index) == {"A_i", "D_i"}
    assert (drawn["seed"] == 7).all() and drawn["draw_index"].tolist() == list(range(len(drawn)))
    assert drawn["prior"].str.contains("truncated to").all()
    assert t.loc["B_i[A]", "provenance"] == "estimate"


def test_the_build_command_draws_with_a_seed_only(tmp_path):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app

    kin, tf = _example_edges()
    kin.to_csv(tmp_path / "kin.csv", index=False)
    (tmp_path / "p.toml").write_text("provenance = \"estimate\"\n[values]\n"
                                     + "".join(f"{k} = {v}\n" for k, v in VALUES.items() if k != "A_i"))
    args = ["build", "--mechanism", str(_mechanism(tmp_path)), "--kinase-edges", str(tmp_path / "kin.csv"),
            "--parameters", str(tmp_path / "p.toml"), "--out", str(tmp_path / "m")]
    assert CliRunner().invoke(app, args).exit_code == 1  # A_i has no value
    res = CliRunner().invoke(app, args + ["--draw-from-prior"])
    assert res.exit_code == 1 and "--seed" in res.output
    res = CliRunner().invoke(app, args + ["--draw-from-prior", "--seed", "3"])
    assert res.exit_code == 0, res.output
    man = json.loads((tmp_path / "m" / "manifest.json").read_text())
    assert man["parameters"]["draw"]["seed"] == 3
