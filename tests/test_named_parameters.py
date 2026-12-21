"""Named parameters (no-hardcoding run, phase 1): θ is ordered and named by the model's parameter table, a group
exists only if the mechanism file declares it, the code reads groups by name and tag, and an old θ maps by name.

Parity: the shipped families keep v0.7.x's θ (tests/test_golden_mechanism.py, tests/test_golden_exports.py); here the
layout itself, the System, the mechanism-file rules, the v0.7.x mapping table and T3 without its placeholder tf_scale.
"""
from __future__ import annotations

import pickle
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model import theta_v07 as V
from phoskintime.networkmodel.model.parameter_table import ParameterTable
from phoskintime.networkmodel.model.params import (PRESET_GROUPS, Layout, SlicesDeprecationWarning, init_raw_params,
                                                   theta_order, unpack_params)
from tests.mechanism_files import written_out
from tests.policy_pin import pin_data

EXAMPLES = M.MODELS_DIR / "examples"
IDX = SimpleNamespace(proteins=["A", "B", "K1"], sites=[["S_1", "S_2"], ["Y_4"], ["T_3"]], kinases=["K1", "K2"],
                      tfs=["A"], N=3)


def _defaults(table, idx=IDX):
    n_sites = sum(len(s) for s in idx.sites)
    size = {"protein": len(idx.proteins), "kinase": len(idx.kinases), "site": n_sites}
    # k_basal (where = "no_kinase", N32): no site of IDX lacks kinase weight, so the group has no parameter
    return {g.id: (1.0 if g.per == "global" else np.linspace(0.1, 0.9, size[g.per])) for g in table.groups
            if g.where != "no_kinase"}


def _bounds(defaults):
    return {k: (1e-3, 10.0) for k in defaults}


# ---- the layout ------------------------------------------------------------------------------------------------------
def test_the_presets_keep_the_order_and_names_of_v0_7():
    table = ParameterTable.default()
    assert table.ids == [*PRESET_GROUPS, "k_basal"]  # N32: the basal rate, empty without a site lacking kinase weight
    d = _defaults(table)
    theta, lay, lo, hi = init_raw_params(d, _bounds(d), table=table)
    assert list(lay) == list(PRESET_GROUPS)
    assert table.names(lay, IDX) == V.names(IDX.proteins, IDX.sites, IDX.kinases)
    # the λ follow the table's groups, as in v0.7.x
    d2 = {**d, "lambda_kin": 0.5, "lambda_tf": 0.5}
    _, lay2, *_ = init_raw_params(d2, _bounds(d2), table=table)
    assert list(lay2) == [*PRESET_GROUPS, "lambda_kin", "lambda_tf"]
    assert table.with_aux(lay2).names(lay2, IDX) == V.names(IDX.proteins, IDX.sites, IDX.kinases,
                                                            lambdas=("lambda_kin", "lambda_tf"))


def test_without_a_table_the_order_is_v0_7s_rule():
    d = _defaults(ParameterTable.default())
    own = {"rho": np.ones(3), **{k: d[k] for k in reversed(list(d))}}
    assert theta_order(own) == [*PRESET_GROUPS, "rho"]


def test_the_layout_knows_scalars_tags_and_pickles():
    table = ParameterTable.default()
    d = _defaults(table)
    theta, lay, *_ = init_raw_params(d, _bounds(d), table=table)
    assert isinstance(lay, Layout) and lay.scalars == {"tf_scale"}
    assert lay.one("kinase_gain") == "c_k" and lay.one("dephosphorylation") == "E_i"
    assert lay.tagged("decay") == ["B_i", "D_i", "Dp_i"] and lay.one("no_such_tag") is None
    back = pickle.loads(pickle.dumps(lay))
    assert back == lay and back.scalars == lay.scalars and back.groups == lay.groups
    p = unpack_params(theta, lay)
    assert isinstance(p["tf_scale"], (float, np.floating)) and p["A_i"].shape == (3,)
    assert unpack_params(theta, dict(lay)).keys() == p.keys()  # a plain dict: v0.7.x's scalars


def test_a_table_with_fewer_groups_in_another_order():
    table = ParameterTable(groups=tuple(g for g in reversed(ParameterTable.default().groups)
                                        if g.id not in ("tf_scale", "E_i")))
    d = _defaults(table)
    theta, lay, *_ = init_raw_params(d, _bounds(d), table=table)
    assert list(lay) == ["Dp_i", "c_k", "D_i", "C_i", "B_i", "A_i"]
    assert "tf_scale" not in unpack_params(theta, lay) and lay.scalars == frozenset()
    assert lay.one("dephosphorylation") is None


def test_problem_slices_is_deprecated():
    from phoskintime.networkmodel.fit.problem import Problem

    prob = Problem.__new__(Problem)
    prob.layout = Layout({"A_i": slice(0, 1)}.items())
    with pytest.warns(SlicesDeprecationWarning, match="Problem.layout"):
        assert prob.slices is prob.layout


# ---- the System ------------------------------------------------------------------------------------------------------
def _system(defaults):
    from phoskintime.networkmodel.model.network import System

    sys = System.__new__(System)
    # only the parameter part of __init__ (the network part needs an index and matrices)
    from phoskintime.networkmodel.model.params import AUX_SCALAR_GROUPS

    sys.parameter_groups = tuple(k for k in defaults if k not in AUX_SCALAR_GROUPS)
    sys.scalar_groups = frozenset(k for k in sys.parameter_groups if np.ndim(defaults[k]) == 0)
    for k in sys.parameter_groups:
        setattr(sys, k, float(defaults[k]) if k in sys.scalar_groups else np.array(defaults[k], dtype=float))
    sys.declared_groups = tuple(k for k in sys.parameter_groups if k not in PRESET_GROUPS)
    sys.tf_deg = np.ones(3)
    return sys


def test_system_update_is_generic_and_private_copies_every_group():
    d = {"A_i": np.ones(3), "tf_scale": 1.0, "rho": np.ones(2)}
    sys = _system(d)
    sys.update(A_i=np.full(3, 2.0), tf_scale=np.float64(3.0), rho=np.array([4.0, 5.0]))
    assert sys.tf_scale == 3.0 and isinstance(sys.tf_scale, float) and list(sys.rho) == [4.0, 5.0]
    with pytest.raises(TypeError, match="unknown parameter group.*'c_k'"):
        sys.update(c_k=np.ones(2))
    twin = sys.private()
    twin.update(rho=np.array([9.0, 9.0]))
    assert list(sys.rho) == [4.0, 5.0], "a private System shares no parameter array (a file's own group too)"


def test_the_real_system_holds_only_the_tables_groups(tmp_path):
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    new = tmp_path / "t3.toml"
    new.write_text((EXAMPLES / "activator_repressor.toml").read_text(encoding="utf-8"), encoding="utf-8")
    prob = api.problem(conf, ["--mechanism", str(new)], work_dir=tmp_path / "w")
    assert "tf_scale" not in prob.sys.parameter_groups and not hasattr(prob.sys, "tf_scale")
    assert "tf_scale" not in prob.layout and not any(n == "tf_scale" for n in prob.parameter_names)


# ---- mechanism files -------------------------------------------------------------------------------------------------
def _drop_entry(text: str, gid: str) -> str:
    out, n = re.subn(rf'\n\[\[parameters\]\]\nid = "{gid}"\n(?:(?!\[).*\n?)*', "\n", text)
    assert n == 1, gid
    return out


def test_a_file_declares_any_subset_of_groups(tmp_path):
    text = (EXAMPLES / "activator_repressor.toml").read_text(encoding="utf-8")
    assert 'id = "tf_scale"' not in text, "T3 no longer carries the placeholder tf_scale"
    m = M.load(EXAMPLES / "activator_repressor.toml")
    assert "tf_scale" not in [g.id for g in m.groups] and M.unused_groups(m) == []


def test_a_file_that_reads_a_group_it_does_not_declare_is_refused(tmp_path):
    text = _drop_entry(written_out("distributive"), "tf_scale")  # A_i written out: its bounds are edited below
    bad = tmp_path / "no_tf_scale.toml"
    # A's bounds read tf_scale.upper: replace by the value the rule evaluates to, so only the synthesis reads it
    bad.write_text(text.replace("tf_scale.upper", "(if_else(tf_density < 2, 5.0, 2.5))"), encoding="utf-8")
    with pytest.raises(M.MechanismError, match=r"built-in assignment 'synth'.*\{tf_scale\} \(tf_scale\).*does not "
                                               r"declare.*\[\[assignments\]\] entry with id = 'synth'"):
        M.load(bad)
    text = _drop_entry((M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8"), "E_i")
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(M.MechanismError, match=r":\d+: \[\[reactions\]\] #6 \(dephosphorylation\): rate reads \{E\}"):
        M.load(bad)


def test_the_file_order_is_the_theta_order(tmp_path):
    text = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    entry = re.search(r'\n\[\[parameters\]\]\nid = "tf_scale"\n(?:(?!\[).*\n?)*', text).group(0)
    moved = tmp_path / "moved.toml"
    moved.write_text(text.replace(entry, "\n") + entry, encoding="utf-8")
    m = M.load(moved)
    assert [g.id for g in m.groups][-1] == "tf_scale"
    t = ParameterTable.of(m)
    d = _defaults(t)
    _, lay, *_ = init_raw_params(d, _bounds(d), table=t)
    assert list(lay)[-1] == "tf_scale"


# ---- the v0.7.x mapping ----------------------------------------------------------------------------------------------
def test_remap_moves_by_name_and_reports_what_it_dropped():
    old = V.names(IDX.proteins, IDX.sites, IDX.kinases)
    theta = np.arange(len(old), dtype=float)
    new = [n for n in reversed(old) if n != "tf_scale"]
    r = V.remap(theta, old, new)
    assert r.dropped == ("tf_scale",) and r.missing == ()
    assert [old[int(v)] for v in r.theta] == new
    stack = V.remap(np.vstack([theta, theta + 100]), old, new)
    assert stack.theta.shape == (2, len(new)) and np.array_equal(stack.theta[1], r.theta + 100)
    with pytest.raises(V.ThetaMapError, match="lacks 1 parameter.*'rho\\[A\\]'"):
        V.remap(theta, old, [*new, "rho[A]"])
    assert V.remap(theta, old, [*new, "rho[A]"], fill=7.0).theta[-1] == 7.0
    with pytest.raises(V.ThetaMapError, match="values but"):
        V.remap(theta[:-1], old, new)


def test_the_presets_map_to_themselves():
    old = V.names(IDX.proteins, IDX.sites, IDX.kinases, lambdas=("lambda_kin",))
    theta = np.linspace(-1, 1, len(old))
    r = V.remap(theta, old, old)
    assert np.array_equal(r.theta, theta) and r.dropped == () and r.missing == ()


# ---- T3 without the placeholder: the data term is unchanged ----------------------------------------------------------
def test_t3_without_tf_scale_has_the_same_data_term(tmp_path):
    """The T3 file as it was (with the unread tf_scale) and as it is: the same data term at the same θ, mapped by
    name. tf_scale was held at its start value and read by no formula, so the model is the same; its prior term
    goes with it (a constant of the fit)."""
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    from tests.mechanism_files import t3_with_unread_group

    with_placeholder = t3_with_unread_group(tmp_path)
    new = tmp_path / "t3.toml"
    new.write_text((EXAMPLES / "activator_repressor.toml").read_text(encoding="utf-8"), encoding="utf-8")
    old_p = api.problem(conf, ["--mechanism", str(with_placeholder)], work_dir=tmp_path / "w1")
    new_p = api.problem(conf, ["--mechanism", str(new)], work_dir=tmp_path / "w2")
    assert set(old_p.parameter_names) - set(new_p.parameter_names) == {"tf_scale"}
    th_old = np.asarray(old_p.theta_start, float)
    mapped = V.remap(th_old, old_p.parameter_names, new_p.parameter_names)
    assert mapped.dropped == ("tf_scale",)
    assert np.array_equal(mapped.theta, np.asarray(new_p.theta_start, float))
    t_old, t_new = old_p.terms(th_old), new_p.terms(mapped.theta)
    assert t_new["data_term"] == t_old["data_term"]
    lo = V.remap(np.asarray(old_p.lower), old_p.parameter_names, new_p.parameter_names).theta
    assert np.array_equal(lo, np.asarray(new_p.lower))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SlicesDeprecationWarning)
        assert "tf_scale" in old_p.slices


# ---- priors and SBML units by the table ------------------------------------------------------------------------------
def test_a_priors_file_names_own_groups_and_global_entities(tmp_path):
    from phoskintime.networkmodel.fit.priors import PriorSpecError, load_spec, resolve

    names = ["A_i[P1]", "rho[P1]", "gain"]
    lo, hi = np.array([0.1, 0.1, 0.1]), np.array([10.0, 10.0, 10.0])
    flat = 'family = "flat"\nsource = "s"\n'
    text = ('[global]\nmode = "penalty"\nsource = "s"\n'
            f'[group.A_i]\n{flat}[group.rho]\n{flat}[group.tf_scale]\n{flat}[group.gain]\n{flat}'
            '[entity.gain]\nfamily = "lognormal"\ncenter = 1.0\nwidth = 1.0\nsource = "entity"\n')
    (tmp_path / "p.toml").write_text(text)
    pr = resolve(load_spec(tmp_path / "p.toml"), names, lo, hi)
    by = {r["parameter"]: r for r in pr.rows}
    assert set(by) == set(names) and by["gain"]["family"] == "lognormal"  # tf_scale: a preset group, ignored
    (tmp_path / "typo.toml").write_text(text + f"[group.rh0]\n{flat}")
    with pytest.raises(PriorSpecError, match=r"unknown group\(s\) \['rh0'\]"):
        resolve(load_spec(tmp_path / "typo.toml"), names, lo, hi)
    pool = text.replace('[group.gain]\nfamily = "flat"', '[group.gain]\nfamily = "lognormal"\ncenter = 1.0\n'
                        'width = 1.0\npooling = "fixed_tau"\ntau = 0.5')
    (tmp_path / "pool.toml").write_text(pool.replace("[entity.gain]", "[entity.unused]"))
    with pytest.raises(PriorSpecError, match="gain is a single \\(global\\) parameter and cannot be pooled"):
        resolve(load_spec(tmp_path / "pool.toml"), names, lo, hi)


def test_sbml_units_come_from_the_table(tmp_path):
    from tests.test_examples_t1_t3 import _rr

    import libsbml

    rr = _rr(tmp_path, "activator_repressor")
    doc = libsbml.readSBMLFromString(rr.getCurrentSBML())
    units = {p.getId(): p.getUnits() for p in doc.getModel().getListOfParameters()}
    rho = [k for k in units if k.startswith("rho_tx_")]
    assert rho and {units[k] for k in rho} == {"dimensionless"}  # declared dimensionless (was per_min by name)
    assert {units[k] for k in units if k.startswith("B_") and not k.startswith("B_i")} == {"per_min"}


# ---- consumers: bundle entities, posterior jobs, report names --------------------------------------------------------
def test_the_bundle_reads_entities_from_the_runs_parameter_table(tmp_path):
    import pandas as pd

    from phoskintime.common.bundle.build import _entities_of_run, split_parameter_name

    assert _entities_of_run(tmp_path) is split_parameter_name  # a v0.7.0 run: no parameter table
    (tmp_path / "model_spec").mkdir()
    pd.DataFrame([{"parameter": "beta_site[K1_T_3]", "group": "beta_site", "per": "site", "protein": "K1",
                   "psite": "T_3", "kinase": ""}]).to_csv(tmp_path / "model_spec" / "parameter_table.tsv", sep="\t",
                                                          index=False)
    split = _entities_of_run(tmp_path)
    assert split("beta_site[K1_T_3]") == {"protein": "K1", "psite": "T_3", "kinase": None}
    assert split("c_k[K1]") == split_parameter_name("c_k[K1]")


def test_a_posterior_job_takes_every_group_of_its_protein():
    from phoskintime.networkmodel.uncertainty import posterior_zeus as Z

    names = ["A_i[A]", "rho[A]", "Dp_i[A_S_1]", "beta_site[A_S_2]", "A_i[B]", "c_k[K1]", "tf_scale", "sigma[A]"]
    lay = SimpleNamespace(names=names, free=[True] * len(names))
    assert [names[i] for i in Z.job_index(lay, IDX, "A", "protein")] == ["A_i[A]", "rho[A]", "Dp_i[A_S_1]",
                                                                         "beta_site[A_S_2]"]
    assert [names[i] for i in Z.job_index(lay, IDX, "K1", "protein")] == ["c_k[K1]"]


def test_report_names_follow_the_layouts_table():
    from phoskintime.networkmodel.insights import _parameter_labels, build_parameter_names

    t = ParameterTable(groups=(*ParameterTable.default().groups,
                               ParameterTable.default().group("Dp_i").__class__(id="beta_site", per="site",
                                                                                sbml="beta_site")))
    d = _defaults(t)
    _, lay, *_ = init_raw_params(d, _bounds(d), table=t)
    names = build_parameter_names(IDX, lay)
    assert names == t.names(lay, IDX)
    assert _parameter_labels("beta_site", np.ones(4), IDX, lay)[1:] == (["A:S_1", "A:S_2", "B:Y_4", "K1:T_3"],
                                                                         "phosphosite")


# ---- per-parameter parameterisations ---------------------------------------------------------------------------------
@pytest.fixture
def _mode():
    from phoskintime.networkmodel.model import parameterisation as P

    keep_mode, keep_coords = P.get_mode(), P.get_coordinates()
    yield P
    P.set_mode(keep_mode)
    P.set_coordinates(keep_coords)


def test_without_overrides_the_conversions_are_the_modes(_mode):
    P = _mode
    P.set_coordinates(P.Coordinates(["", ""]))
    assert P.get_coordinates() is None  # nothing overrides: the mode's own code path
    x = np.linspace(-3, 3, 7)
    for mode in P.MODES:
        P.set_mode(mode)
        assert np.array_equal(P.to_physical_np(x, index=[0] * 7), P.to_physical_np(x))


def test_each_parameter_takes_its_groups_coordinate(_mode):
    P = _mode
    P.set_mode("softplus")
    P.set_coordinates(P.Coordinates(["", "log", "logit"], [np.nan, np.nan, 0.0], [np.nan, np.nan, 2.0]))
    raw = np.array([0.3, 0.3, 0.3])
    phys = P.to_physical_np(raw)
    assert phys[0] == pytest.approx(np.log1p(np.exp(0.3)), rel=1e-15)
    assert phys[1] == pytest.approx(np.exp(0.3), rel=1e-15)
    assert phys[2] == pytest.approx(2.0 / (1.0 + np.exp(-0.3)), rel=1e-15)
    assert np.allclose(P.to_raw_np(phys), raw, rtol=1e-12)
    # positions: an element, the tail (the mode's), a stack
    assert P.to_physical_np(np.array([0.3]), index=[2])[0] == phys[2]
    assert P.to_physical_np(np.array([0.3]), index=slice(5, None))[0] == pytest.approx(phys[0], rel=1e-15)
    assert np.array_equal(P.to_physical_np(np.vstack([raw, raw]))[1], phys)
    rec = P.get_coordinates().record()
    assert P.Coordinates.from_record(rec).record() == rec


def test_a_file_declares_a_groups_parameterisation(tmp_path, _mode):
    P = _mode
    text = (EXAMPLES / "saturating_drive.toml").read_text(encoding="utf-8")
    anchor = 'id = "rho"\n'
    assert text.count(anchor) == 1
    f = tmp_path / "logit.toml"
    f.write_text(text.replace(anchor, anchor + 'parameterisation = "logit"\ninterval = [0.0, 1.0]\n'), encoding="utf-8")
    g = ParameterTable.of(M.load(f)).group("rho")
    assert (g.parameterisation, g.interval) == ("logit", (0.0, 1.0))
    for bad, msg in (('parameterisation = "logit"\n', "needs interval"), ('parameterisation = "probit"\n', "one of"),
                     ('parameterisation = "logit"\ninterval = [-1.0, 1.0]\n', "0 <= a < b"),
                     ('interval = [0.0, 1.0]\n', "interval is for")):
        f.write_text(text.replace(anchor, anchor + bad), encoding="utf-8")
        with pytest.raises(M.MechanismError, match=msg):
            M.load(f)
    # init_raw_params: the logit group's raw bounds and start in its coordinate, the rest in the mode's
    f.write_text(text.replace(anchor, anchor + 'parameterisation = "logit"\ninterval = [0.0, 1.0]\n'), encoding="utf-8")
    t = ParameterTable.of(M.load(f))
    P.set_mode("log")
    d = _defaults(t)
    b = {k: (1e-3, 0.9) for k in d}
    theta, lay, lo, hi = init_raw_params(d, b, table=t)
    sl = lay["rho"]
    assert np.allclose(lo[sl], np.log(1e-3 / (1 - 1e-3))) and np.allclose(hi[sl], np.log(0.9 / 0.1))
    assert np.allclose(P.to_physical_np(theta)[sl], d["rho"]) and np.allclose(P.to_physical_np(theta), np.concatenate(
        [np.atleast_1d(d[k]) for k in lay]))
    with pytest.raises(ValueError, match="strictly inside its interval"):
        init_raw_params(d, {**b, "rho": (1e-3, 1.0)}, table=t)


def test_a_logit_group_gives_the_same_model_at_the_same_values(tmp_path, _mode):
    """T2 with rho on logit over [0, 200] (its bounds [1e-8, 1e2] inside): the same physical start, bounds and data
    term as the file in the run's mode; only rho's raw coordinate differs. Building the plain file again clears the
    coordinates."""
    from phoskintime.networkmodel.run import api

    P = _mode
    conf = pin_data(api.write_example(tmp_path / "proj"))
    text = (EXAMPLES / "saturating_drive.toml").read_text(encoding="utf-8")
    plain, logit = tmp_path / "plain.toml", tmp_path / "logit.toml"
    plain.write_text(text, encoding="utf-8")
    logit.write_text(text.replace('id = "rho"\n', 'id = "rho"\nparameterisation = "logit"\ninterval = [0.0, 200.0]\n'),
                     encoding="utf-8")
    pl = api.problem(conf, ["--mechanism", str(logit)], work_dir=tmp_path / "w2")
    assert P.get_coordinates() is not None
    lg = {"start": P.to_physical_np(pl.theta_start), "lower": P.to_physical_np(pl.lower),
          "upper": P.to_physical_np(pl.upper), "data": pl.terms(pl.theta_start)["data_term"],
          "raw_rho": np.asarray(pl.theta_start)[pl.layout["rho"]]}
    pp = api.problem(conf, ["--mechanism", str(plain)], work_dir=tmp_path / "w1")
    assert P.get_coordinates() is None
    assert list(pp.parameter_names) == list(pl.parameter_names)
    for key, raw in (("start", pp.theta_start), ("lower", pp.lower), ("upper", pp.upper)):
        assert np.allclose(lg[key], P.to_physical_np(raw), rtol=1e-12), key
    assert lg["data"] == pytest.approx(pp.terms(pp.theta_start)["data_term"], rel=1e-12)
    assert not np.allclose(lg["raw_rho"], np.asarray(pp.theta_start)[pp.layout["rho"]])


def test_a_problem_built_later_does_not_change_an_earlier_objective(tmp_path, _mode):
    """Per-group coordinates belong to their problem: building a logit problem after a plain one leaves the plain
    objective's value at the same θ unchanged (bit for bit), and both stay right in either order of evaluation."""
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    text = (EXAMPLES / "saturating_drive.toml").read_text(encoding="utf-8")
    plain, logit = tmp_path / "plain.toml", tmp_path / "logit.toml"
    plain.write_text(text, encoding="utf-8")
    logit.write_text(text.replace('id = "rho"\n', 'id = "rho"\nparameterisation = "logit"\ninterval = [0.0, 200.0]\n'),
                     encoding="utf-8")
    pp = api.problem(conf, ["--mechanism", str(plain)], work_dir=tmp_path / "w1")
    obj_plain = pp.numpy_objective()
    before = obj_plain.terms(pp.theta_start)["objective"]
    pl = api.problem(conf, ["--mechanism", str(logit)], work_dir=tmp_path / "w2")
    obj_logit = pl.numpy_objective()
    assert obj_plain.terms(pp.theta_start)["objective"] == before
    assert obj_logit.terms(pl.theta_start)["data_term"] == pytest.approx(
        obj_plain.terms(pp.theta_start)["data_term"], rel=1e-12)
    assert obj_plain.terms(pp.theta_start)["objective"] == before
