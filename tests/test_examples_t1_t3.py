"""The example mechanisms T1-T3 of the format-2 brief (models/examples/): each compiles, simulates and computes its
formula on the synthetic network, as a model without data and as the example project's fit problem.

- T1 ``site_weighted_activity``: S = sum_k w K_k a_k, a_k the kinase's activity from its own forms (1 at t0; 1 for a
  kinase that is not a protein of the model).
- T2 ``saturating_drive``: a non-negative, saturating drive; rho, sigma_e -> 0 give the distributive model.
- T3 ``activator_repressor``: synthesis from activators and repressors without the abs()/piecewise kink.
- ``tf_site_weighted_activity`` (#87): a TF's activity from its own forms, read by its targets as ``{tf.tfact}``.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from phoskintime.networkmodel.model import mechanism as M
from tests.policy_pin import pin_data

EXAMPLES = M.MODELS_DIR / "examples"
DECLARED = {"site_weighted_activity": {"beta0": 1.0, "beta_site": 1.0},
            "site_weighted_activity_fit_beta": {"beta0": 1.0, "beta_site": 1.0},
            "saturating_drive": {"rho": 1e-3, "sigma_e": 1e-3},
            "activator_repressor": {"rho_tx": 2.0, "Ktf": 1.0},
            "activator_repressor_n2": {"rho_tx": 2.0, "Kd": 1.0},
            "activator_repressor_hill": {"rho_tx": 2.0, "Kd": 1.0, "n_tf": 2.0},
            "tf_site_weighted_activity": {"beta_tf": 1.0},
            "tf_site_weighted_activity_tfopt_beta": {"beta0_tf": 1.0, "beta_tf": 1.0}}
#: groups of the shipped files an example keeps (k_basal: only sites without a kinase have one; none here)
SHIPPED = {"tf_site_weighted_activity": {"k_basal": 0.01}, "tf_site_weighted_activity_tfopt_beta": {"k_basal": 0.01}}


def _rr(tmp_path, name, **values):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    path = tmp_path / f"{name}.toml"
    text = (EXAMPLES / f"{name}.toml").read_text(encoding="utf-8")
    # no data here: the file's own kinase_drive (T1: kinopt_activity) is replaced by the expression input
    text = re.sub(r"\n\[\[inputs\]\]\n(?:(?!\[).*\n?)*", "\n", text)
    path.write_text(text + EXPR, encoding="utf-8")
    vals = {**VALUES, **(DECLARED.get(name) or {}), **SHIPPED.get(name, {}), **values}
    kin, tf = _example_edges()
    model = U.build(path, kin, tf, parameters=vals, provenance={g: "estimate" for g in vals})
    import roadrunner

    return roadrunner.RoadRunner(str(model.write(tmp_path / f"out_{name}")))


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_the_example_loads_and_declares_its_groups(name):
    mech = M.load(EXAMPLES / f"{name}.toml")
    assert set(mech.declared) == set(DECLARED[name]) | set(SHIPPED.get(name, {}))
    assert mech.forms.sets == "singletons"


def test_t1_a_modelled_kinase_is_driven_by_its_activity(tmp_path):
    # KinOpt-like signed β of K1 (the example workbook's: -0.4 for the protein level, 1.4 for its site T_3)
    rr = _rr(tmp_path, "site_weighted_activity", beta0={"K1": -0.4}, beta_site={"K1_T_3": 1.4})
    ids = set(rr.model.getGlobalParameterIds())
    # where = "kinase": act and β exist for K1 (a protein and a kinase), not for A, B (proteins only)
    assert {"act_K1", "beta0_K1", "beta_site_K1_T_3"} <= ids
    assert not {i for i in ids if i.startswith(("act_A", "act_B", "beta0_A", "beta0_B", "beta_site_A"))}
    assert rr["act_K1"] == pytest.approx(1.0, rel=1e-12)  # 1 at t0: Ptotal0 and x0 are the initial state
    for _ in range(2):
        # K1 is a protein of the model: K = c_k act (its drive is not read); K2 is not: c_k drive
        assert rr["Kt_K1"] == pytest.approx(rr["ck_K1"] * rr["act_K1"], rel=1e-12)
        assert rr["Kt_K2"] == pytest.approx(rr["ck_K2"] * rr["K_K2"], rel=1e-12)
        assert rr["S_A_S_2"] == pytest.approx(rr["Kt_K1"] + rr["Kt_K2"], rel=1e-12)
        assert np.isfinite(np.asarray(rr.simulate(0.0, 30.0, 7))).all()
    assert rr["act_K1"] != pytest.approx(1.0, rel=1e-9)  # it moves with K1's own states


def test_t1_the_initial_amounts_follow_the_initial_state(tmp_path):
    rr = _rr(tmp_path, "site_weighted_activity")
    assert rr["Ptotal0_K1"] == pytest.approx(rr["P_K1"] + rr["X_K1_T_3"], rel=1e-15)
    assert rr["x0_K1_T_3"] == pytest.approx(rr["X_K1_T_3"], rel=1e-15)
    # another initial state (the SBML initial assignments are evaluated from it): act is again 1 at t0
    rr.model.setFloatingSpeciesInitAmounts(np.asarray(rr.model.getFloatingSpeciesAmounts()) * 1.7)
    rr.resetAll()
    assert rr["act_K1"] == pytest.approx(1.0, rel=1e-12)


def test_a_tf_is_driven_by_its_own_sites(tmp_path):
    """#87, the model side: a TF's activity from its own forms, read by its targets as {tf.tfact}."""
    rr = _rr(tmp_path, "tf_site_weighted_activity", beta_tf={"A_S_1": 0.5, "A_S_2": 2.0})
    ids = set(rr.model.getGlobalParameterIds())
    # where = "tf": tfact and beta_tf exist for A (a protein of the model and a TF of B), not for B or K1
    assert {"tfact_A", "beta_tf_A_S_1", "beta_tf_A_S_2"} <= ids
    assert not {i for i in ids if i.startswith(("tfact_B", "tfact_K1", "beta_tf_B", "beta_tf_K1"))}
    assert rr["tfact_A"] == pytest.approx(1.0, rel=1e-12)  # 1 at t0: Ptotal0 and x0 are the initial state
    for _ in range(2):
        own = (rr["Ptotal_A"] / rr["Ptotal0_A"] + 0.5 * rr["X_A_S_1"] / rr["x0_A_S_1"]
               + 2.0 * rr["X_A_S_2"] / rr["x0_A_S_2"]) / 3.5
        assert rr["tfact_A"] == pytest.approx(own, rel=1e-12)
        assert np.isfinite(np.asarray(rr.simulate(0.0, 30.0, 7))).all()
    assert rr["tfact_A"] != pytest.approx(1.0, rel=1e-9)  # it moves with A's own sites
    # B's TF input reads A's site-weighted activity, not A's total protein (the shipped files' driver)
    tf_b = rr["TFinput_B"]
    rr["beta_tf_A_S_2"] = 20.0
    assert rr["TFinput_B"] != pytest.approx(tf_b, rel=1e-9)


def test_tf_reads_a_parameter_and_an_assignment_of_one_id_only_once(tmp_path):
    path = tmp_path / "clash.toml"
    text = (EXAMPLES / "tf_site_weighted_activity.toml").read_text(encoding="utf-8")
    path.write_text(text + '''
[[parameters]]
id = "tfact_i"
per = "protein"
where = "tf"
sbml = "tfact"
unit = "dimensionless"
tags = ["shape"]
label = "clash"
bounds = { lower = "1e-3", upper = "1e3" }
value = 1.0
''', encoding="utf-8")
    with pytest.raises(Exception, match="tfact"):
        _rr_path(tmp_path, path)


def _rr_path(tmp_path, path):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    full = tmp_path / f"{path.stem}_expr.toml"
    full.write_text(path.read_text(encoding="utf-8") + EXPR, encoding="utf-8")
    kin, tf = _example_edges()
    vals = {**VALUES, "beta_tf": 1.0, "tfact_i": 1.0}
    return U.build(full, kin, tf, parameters=vals, provenance={g: "estimate" for g in vals}).write(tmp_path / "o")


def test_t2_reduces_to_the_distributive_model(tmp_path):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    t2 = _rr(tmp_path, "saturating_drive", rho=1e-12, sigma_e=1e-12)
    path = tmp_path / "distributive.toml"
    path.write_text((M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8") + EXPR, encoding="utf-8")
    kin, tf = _example_edges()
    base = U.build(path, kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    import roadrunner

    rd = roadrunner.RoadRunner(str(base.write(tmp_path / "out_d")))
    a, b = np.asarray(t2.simulate(0.0, 60.0, 13)), np.asarray(rd.simulate(0.0, 60.0, 13))
    cols = list(rd.timeCourseSelections)
    assert list(t2.timeCourseSelections) == cols
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-12)  # every weight of the example is positive


def test_t2_the_drive_is_never_negative(tmp_path):
    rr = _rr(tmp_path, "saturating_drive")
    sids = [p for p in rr.model.getGlobalParameterIds() if p.startswith("S_")]
    assert sids
    out = rr.simulate(0.0, 60.0, 13, ["time"] + sids)
    assert (np.asarray(out)[:, 1:] >= 0).all()


def test_t3_synthesis_from_activators_and_repressors(tmp_path):
    rr = _rr(tmp_path, "activator_repressor")
    out = np.asarray(rr.simulate(0.0, 60.0, 13))
    assert np.isfinite(out).all()
    synth = [p for p in rr.model.getGlobalParameterIds() if p.startswith("synth_")]
    assert synth
    # every TF weight of the example is positive (no repressors): synth = A (1 + rho_tx a) / (1 + a) with a >= 0,
    # so A <= synth <= rho_tx A (A = 0.1, rho_tx = 2): smooth and bounded, no piecewise branch
    for s in synth:
        assert 0.1 * (1 - 1e-12) <= rr[s] <= 0.2 * (1 + 1e-12), (s, rr[s])


@pytest.mark.parametrize("name", sorted(DECLARED))
def test_the_example_project_builds_the_fit_problem(tmp_path, name):
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(EXAMPLES / f"{name}.toml")], work_dir=tmp_path / "work")
    names = list(prob.parameter_names)
    held = prob.zero_influence["held_by_mechanism"]
    for g in DECLARED[name]:
        # a held group (estimate = false) is a model constant, not a parameter of the fit
        assert any(n.startswith(f"{g}[") for n in names) == (g not in held), g
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))


def test_t1_takes_kinopts_beta_and_holds_it(tmp_path):
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(EXAMPLES / "site_weighted_activity.toml")], work_dir=tmp_path / "w")
    sys_ = prob.sys
    # the example workbook: K1's protein row -0.4 and its site T_3 1.4 (signed, as KinOpt writes them)
    assert prob.zero_influence["held_by_mechanism"] == ["beta0", "beta_site"]
    assert np.array_equal(sys_.beta0, [-0.4]) and np.array_equal(sys_.beta_site, [1.4])
    m = model_of(sys_)
    for policy in ("data", "steady_state_all"):
        sys_.ic_policy = policy
        y0 = sys_.y0()
        assert m.values(sys_, 0.0, y0, ["act_K1"])[0] == pytest.approx(1.0, rel=1e-9), policy
        m.start(sys_, 0.0, y0)
        assert m.rr["act_K1"] == pytest.approx(1.0, rel=1e-12), policy
    sys_.ic_policy = "data"

    fit = api.problem(conf, ["--mechanism", str(EXAMPLES / "site_weighted_activity_fit_beta.toml")],
                      work_dir=tmp_path / "w2")
    assert fit.zero_influence["held_by_mechanism"] == ["beta0"]
    assert np.array_equal(fit.sys.beta0, [-0.4]) and np.allclose(fit.sys.beta_site, [1.4])
    assert "beta_site[K1_T_3]" in fit.parameter_names


def test_a_tf_takes_tfopts_beta(tmp_path):
    """#87: value = "tfopt_beta", TFOpt's TF-level β held and its TF-site β the start of the fitted weights."""
    from phoskintime.networkmodel.fit.problem import value_provenance
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(EXAMPLES / "tf_site_weighted_activity_tfopt_beta.toml")],
                       work_dir=tmp_path / "w")
    sys_ = prob.sys
    # the example workbook: TF-level rows A -0.7, T1 0.6 (signed, as TFOpt writes them) and A's site S_1 1.7; A's
    # site S_2 has no row, so its fitted weight starts at the floor
    assert prob.zero_influence["held_by_mechanism"] == ["beta0_tf"]
    assert np.array_equal(sys_.beta0_tf, [-0.7, 0.6])
    assert np.allclose(sys_.beta_tf, [1.7, 1e-12], rtol=1e-12)
    assert {"beta_tf[A_S_1]", "beta_tf[A_S_2]"} <= set(prob.parameter_names)
    m = model_of(sys_)
    for policy in ("data", "steady_state_all"):
        sys_.ic_policy = policy
        m.start(sys_, 0.0, sys_.y0())
        assert m.rr["tfact_A"] == pytest.approx(1.0, rel=1e-12), policy
    sys_.ic_policy = "data"
    held = [r for r in value_provenance(prob) if r["group"] == "beta0_tf"]
    assert held and all(r["provenance"] == "from_tool" and r["tool"] == "TFOpt" for r in held)


def test_tfopt_beta_without_a_tfopt_workbook_is_refused(tmp_path):
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    text = conf.read_text(encoding="utf-8")
    conf.write_text(re.sub(r'(?m)^tfopt\s*=.*$', 'tfopt = ""', text, count=1), encoding="utf-8")
    with pytest.raises(Exception, match="no TFOpt workbook"):
        api.problem(conf, ["--mechanism", str(EXAMPLES / "tf_site_weighted_activity_tfopt_beta.toml")],
                    work_dir=tmp_path / "w")


def test_t3_inputs_are_degree_normalised(tmp_path):
    rr = _rr(tmp_path, "activator_repressor")
    rr.simulate(0.0, 20.0, 5)
    ptot = [rr[p] for p in rr.model.getGlobalParameterIds() if p.startswith("Ptotal_")]
    kts = [rr[p] for p in rr.model.getGlobalParameterIds() if p.startswith("Kt_")]
    drivers = ptot + kts + [rr[k] for k in rr.model.getFloatingSpeciesIds() + rr.model.getGlobalParameterIds()
                            if k.startswith("K_")]
    for p in [p for p in rr.model.getGlobalParameterIds() if p.startswith("ACT_")]:
        gene = p[len("ACT_"):]
        act, rep, ktf = rr[p], rr[f"REP_{gene}"], rr[f"Ktf_{gene}"]
        assert rep == 0  # the example's TF weights are all positive
        a, rho = rr[f"A_{gene}"], rr[f"rho_tx_{gene}"]
        assert rr[f"synth_{gene}"] == pytest.approx(a * (1 + rho * act) / (1 + act + rep), rel=1e-12)
        if act:  # sum(w x) / deg with every w > 0: a weighted mean of the TFs' activities
            assert min(drivers) * (1 - 1e-12) <= act * ktf <= max(drivers) * (1 + 1e-12)


def test_no_shipped_file_leaves_a_group_unread(tmp_path):
    from tests.mechanism_files import t3_with_unread_group

    for name in ("distributive", "sequential", "combinatorial", "saturation"):
        assert M.unused_groups(M.load(M.MODELS_DIR / f"{name}.toml")) == []
    for name in ("site_weighted_activity", "saturating_drive", "activator_repressor"):
        assert M.unused_groups(M.load(EXAMPLES / f"{name}.toml")) == []
    # T3 up to phase 1 of the no-hardcoding run carried the placeholder tf_scale
    assert M.unused_groups(M.load(t3_with_unread_group(tmp_path))) == ["tf_scale"]


def test_the_fit_holds_an_unread_group_at_its_start(tmp_path):
    from phoskintime.networkmodel.run import api

    from tests.mechanism_files import t3_with_unread_group

    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(t3_with_unread_group(tmp_path))], work_dir=tmp_path / "w")
    sl = prob.layout["tf_scale"]
    assert prob.fixed_mask[sl].all()
    assert np.array_equal(prob.lower[sl], prob.upper[sl]) and np.array_equal(prob.lower[sl], prob.theta_start[sl])
    assert prob.zero_influence["unused_by_mechanism"] == ["tf_scale"] and "tf_scale" in prob.zero_influence["names"]


# ---- T3: A computed at t0 (initial = "..."), and the n = 2 companion -------------------------------------------------
def _rates(rr) -> dict:
    return dict(zip(rr.model.getFloatingSpeciesIds(), rr.getRatesOfChange()))


@pytest.mark.parametrize("name", ["activator_repressor", "activator_repressor_n2"])
def test_t3_a_puts_the_mrna_at_rest_at_t0(tmp_path, name):
    rr = _rr(tmp_path, name)
    genes = [s[2:] for s in rr.model.getFloatingSpeciesIds() if s.startswith("R_")]
    rates = _rates(rr)
    for g in genes:  # dR/dt = A f - B R = 0 at t0 for every gene, with and without TF edges
        assert abs(rates[f"R_{g}"]) < 1e-12 * max(1.0, rr[f"B_{g}"] * rr[f"R_{g}"]), g
    # A follows θ: a new B (set as its initial value, as SbmlModel.start does) gives a new A, still at rest
    g = genes[0]
    a0, b0 = rr[f"A_{g}"], rr[f"B_{g}"]
    rr.model[f"init(B_{g})"] = 2 * b0
    rr.resetAll()
    assert rr[f"A_{g}"] == pytest.approx(2 * a0, rel=1e-12)
    assert abs(_rates(rr)[f"R_{g}"]) < 1e-12


def test_t3_n2_has_one_kd_per_tf(tmp_path):
    from tests.test_unfitted import _example_edges

    rr = _rr(tmp_path, "activator_repressor_n2")
    _, tf = _example_edges()
    kd = {i[3:] for i in rr.model.getGlobalParameterIds() if i.startswith("Kd_")}
    assert kd == set(map(str, tf["tf"].unique()))
    assert not any(i.startswith("Ktf_") for i in rr.model.getGlobalParameterIds())


@pytest.mark.parametrize("name", ["activator_repressor", "activator_repressor_n2"])
def test_t3_the_fit_does_not_estimate_a(tmp_path, name):
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(EXAMPLES / f"{name}.toml")], work_dir=tmp_path / "w")
    assert prob.zero_influence["derived_by_mechanism"] == ["A_i"]
    sl = prob.layout["A_i"]
    assert prob.fixed_mask[sl].all() and np.array_equal(prob.lower[sl], prob.upper[sl])
    # the objective reads the model's A (the initial assignment), not θ's: moving θ's A changes nothing
    th = np.array(prob.theta_start, dtype=float)
    f0 = prob.value(th)
    th[sl] = th[sl] + 0.5
    assert prob.value(th) == pytest.approx(f0, rel=1e-12)


def test_the_value_provenance_of_a_fit(tmp_path):
    """Per parameter (owner decision Q7): fitted, placeholder (held at the start: unused / no influence), derived
    (initial = ...), from_tool (KinOpt's β held), estimate (a [[bounds]] fix, with its reason)."""
    from phoskintime.networkmodel.fit.problem import parameter_rows, value_provenance
    from phoskintime.networkmodel.model.provenance import LABELS as VALUE_PROVENANCE
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(tmp_path / "proj"))
    from tests.mechanism_files import t3_with_unread_group

    t3 = api.problem(conf, ["--mechanism", str(t3_with_unread_group(tmp_path))], work_dir=tmp_path / "w3")
    rows = value_provenance(t3)
    assert {r["provenance"] for r in rows} <= set(VALUE_PROVENANCE)
    label = {r["parameter"]: r["provenance"] for r in rows}
    assert label["tf_scale"] == "placeholder" and label["B_i[A]"] == "fitted"
    assert {v for k, v in label.items() if k.startswith("A_i[")} == {"derived"}
    assert next(r for r in rows if r["parameter"] == "A_i[A]")["rule"].startswith("initial = {B} * {R0}")
    assert parameter_rows(t3)["provenance"].tolist() == [label[n] for n in parameter_rows(t3)["parameter"]]

    t1 = api.problem(conf, ["--mechanism", str(EXAMPLES / "site_weighted_activity.toml")], work_dir=tmp_path / "w1")
    held = [r for r in value_provenance(t1) if r["group"] in ("beta0", "beta_site")]
    assert held and {r["provenance"] for r in held} == {"from_tool"}
    assert {(r["tool"], r["sheet"]) for r in held} == {("KinOpt", "Beta Values")} and len(held[0]["sha256"]) == 64

    fixed = tmp_path / "fix.toml"
    fixed.write_text((EXAMPLES / "activator_repressor.toml").read_text()
                     + '\n[[bounds]]\nsymbol = "B"\nselect = { protein = "A" }\nfix = 0.05\nreason = "test"\n')
    tb = api.problem(conf, ["--mechanism", str(fixed)], work_dir=tmp_path / "wb")
    fixed_row = next(r for r in value_provenance(tb) if r["parameter"] == "B_i[A]")
    assert fixed_row["provenance"] == "estimate" and fixed_row["reason"] == "test"


# ---- T2.4 (#83): the Hill exponent n as a model constant -------------------------------------------------------------
def _n_in_file(text: str, n: str) -> str:
    out = re.sub(r'(id = "n_tf"(?:(?!\[\[).)*?\nvalue = )2\.0', rf"\g<1>{n}", text, flags=re.S)
    assert out != text
    return out


def test_t2_4_n_is_a_model_constant():
    n = M.load(EXAMPLES / "activator_repressor_hill.toml").declared["n_tf"]
    assert (n["value"], n["estimate"], n["prior"]) == (2.0, False, None)
    assert n["value_source"]["provenance"] == "estimate"


def test_t2_4_n_2_gives_the_n2_file(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    hill = _rr(tmp_path / "a", "activator_repressor_hill", Kd=0.7, n_tf=2.0)
    n2 = _rr(tmp_path / "b", "activator_repressor_n2", Kd=0.7)
    assert hill.timeCourseSelections == n2.timeCourseSelections
    np.testing.assert_allclose(np.asarray(hill.simulate(0.0, 60.0, 13)), np.asarray(n2.simulate(0.0, 60.0, 13)),
                               rtol=1e-10, atol=1e-14)


def test_t2_4_another_n_changes_the_regulation(tmp_path):
    runs = []
    for n in (2.0, 3.0):
        (tmp_path / str(n)).mkdir()
        rr = _rr(tmp_path / str(n), "activator_repressor_hill", Kd=0.7, n_tf=n)
        assert rr["n_tf"] == n
        runs.append(np.asarray(rr.simulate(0.0, 60.0, 13)))
    assert np.isfinite(runs[1]).all()
    assert not np.allclose(runs[0], runs[1], rtol=1e-6)


def test_t2_4_the_run_holds_n_at_the_files_value(tmp_path):
    from phoskintime.networkmodel.run import api

    path = tmp_path / "hill.toml"
    path.write_text(_n_in_file((EXAMPLES / "activator_repressor_hill.toml").read_text(encoding="utf-8"), "3.0"),
                    encoding="utf-8")
    conf = pin_data(api.write_example(tmp_path / "proj"))
    prob = api.problem(conf, ["--mechanism", str(path)], work_dir=tmp_path / "w")
    assert "n_tf" not in prob.layout  # not in θ: a model constant
    assert prob.zero_influence["held_by_mechanism"] == ["n_tf"]
    assert prob.net.sys.mechanism.declared["n_tf"]["value"] == 3.0


@pytest.mark.parametrize("bad", ["0.0", "-1.0"])
def test_t2_4_n_must_be_positive(tmp_path, bad):
    path = tmp_path / "bad.toml"
    path.write_text(_n_in_file((EXAMPLES / "activator_repressor_hill.toml").read_text(encoding="utf-8"), bad),
                    encoding="utf-8")
    with pytest.raises(M.MechanismError, match="n_tf"):
        M.load(path)
