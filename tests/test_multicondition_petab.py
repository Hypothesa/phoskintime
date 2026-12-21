"""The PEtab export of a multi-condition problem (issue #82, no-hardcoding phase 5: ``exchange.petab_conditions``).

Parity, on the synthetic two-condition network of ``tests/test_multicondition.py``:

- sbmlsim's −log likelihood of the exported problem (PEtab v1 -> v2 by ``petab1to2``, validated) equals the
  multi-condition objective's data term times the export's ``data_term_factor`` plus its ``constant_offset``, to
  1e-7 relative -- the tolerance of the one-condition check in ``tests/test_export_petab.py``. The two sides solve
  the ODEs with different integrators, so they agree to the solver tolerances, not bit for bit.
- petab's v1 linter accepts the problem.
- One-condition exports are unchanged: ``tests/test_golden_exports.py`` (bit-identical).
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_multicondition import _write_two_condition_inputs
from tests.policy_pin import pin_data

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "conditions_example"
#: The relative tolerance of sbmlsim's −llh against PhosKinTime's data term + the PEtab constant (the solvers').
LLH_RTOL = 1e-7


def _problem(root: Path, perturbation=None, flags=()):
    """The two-condition problem; ``perturbation``: the "inh" cell (None: the example conditions file)."""
    from phoskintime.networkmodel.run import api

    conf = pin_data(api.write_example(root / "project", n_starts=2, cores=1))
    paths = _write_two_condition_inputs(root / "data")
    if perturbation is None:
        shutil.copyfile(EXAMPLE / "conditions.csv", paths["conditions"])
    else:
        pd.DataFrame({"condition": ["ctrl", "inh"], "perturbation": ["", perturbation]}).to_csv(
            paths["conditions"], index=False)
    args = list(flags) + [a for key, path in paths.items() for a in (f"--{key.replace('_', '-')}", str(path))]
    return api.problem(conf, args, work_dir=root / "work")


def _export(problem, out: Path, **kw):
    from phoskintime.networkmodel.exchange import petab

    eff = {**problem.settings, "baseline_times": dict(problem.sys.baseline_times), "model_code": 0}
    return petab.export_problem(problem, np.asarray(problem.theta_start, float), out, eff=eff, **kw)


def _lint(yaml_file: Path) -> bool:
    """True when petab's v1 linter finds no error."""
    import petab.v1 as pv1

    return not pv1.lint_problem(pv1.Problem.from_yaml(str(yaml_file)))


def _sbmlsim_nllh(v1: Path, v2: Path) -> float:
    """sbmlsim's −log likelihood of the problem at the parameter table's nominal values."""
    from sbmlsim.fit.petab_v2.conversion import convert_v1
    from sbmlsim.fit.petab_v2.likelihood import log_likelihood

    convert_v1(v1 / "problem.yaml", v2)
    par = pd.read_csv(v1 / "parameters.tsv", sep="\t")
    values = {r.parameterId: float(r.nominalValue) for r in par.itertuples() if int(r.estimate) == 1}
    return -float(log_likelihood(v2 / "problem.yaml", values))


CASES = {
    # the example conditions file: every perturbation kind at once, log parameters (as the sbmlsim fit exports)
    "example_all_kinds": dict(perturbation=None, flags=(), log_parameters=True),
    "inhibit": dict(perturbation="inhibit:K2@0.6", flags=(), log_parameters=False),
    "pulse_log_model": dict(perturbation="pulse:K1@30/60; knockdown:A@0.3",
                            flags=("--observation-model", "log_fc_gaussian", "--prior-file",
                                   str(ROOT / "configs" / "priors_likelihood.toml")), log_parameters=False),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_multi_condition_export_is_the_objective(case, tmp_path):
    """sbmlsim's cost of the export = the multi-condition data term (× data_term_factor) + the PEtab constant; the
    problem lints; every condition has its row, its measurements and its perturbations."""
    spec = CASES[case]
    problem = _problem(tmp_path, spec["perturbation"], spec["flags"])
    assert [c.id for c in problem.conditions] == ["ctrl", "inh"]
    ref = _export(problem, tmp_path / "v1", log_parameters=spec["log_parameters"])
    objective = problem.numpy_objective()
    terms = objective.terms(np.asarray(problem.theta_start, float))
    assert ref["data_term"] == terms["data_term"] and ref["objective_at_theta_hat"] == terms["objective"]
    assert sum(r["data_term"] for r in ref["per_condition"].values()) == pytest.approx(ref["data_term"], rel=1e-12)
    assert ref["rhs_check"]["max_abs_rhs_error"] < 1e-8 and ref["observable_self_check_max_rel"] <= 1e-10
    assert _lint(tmp_path / "v1" / "problem.yaml")

    conditions = pd.read_csv(tmp_path / "v1" / "conditions.tsv", sep="\t")
    assert list(conditions["conditionId"]) == ["ctrl", "inh"] and list(conditions["condition_index"]) == [0.0, 1.0]
    meas = pd.read_csv(tmp_path / "v1" / "measurements.tsv", sep="\t")
    assert set(meas["simulationConditionId"]) == {"ctrl", "inh"} and len(meas) == ref["n_measurements"]
    for cid, part, overrides in objective.parts:  # the condition's own rows (its residual table's likelihood rows)
        n = sum(int(df["in_likelihood"].sum()) for df in part.residual_table(problem.theta_start).values())
        assert (meas["simulationConditionId"] == cid).sum() == n, cid
        if overrides:
            assert ref["perturbed_parameters"]
    inh = conditions.set_index("conditionId").loc["inh"]
    if spec["perturbation"] is None or "inhibit:K2" in spec["perturbation"]:
        assert inh["pf_ck_K2"] == pytest.approx(0.4) and inh["pa_ck_K2"] == 0.0
    if spec["perturbation"] is None:
        assert inh["pf_D_A"] == 0.0 and inh["pa_D_A"] == 0.3  # set:D_i@A=0.3
        assert inh["pf_A_B"] == 0.5                            # knockdown:B@0.5

    nllh = _sbmlsim_nllh(tmp_path / "v1", tmp_path / "v2")
    expected = ref["data_term_factor"] * ref["data_term"] + ref["constant_offset"]
    assert abs(nllh - expected) <= LLH_RTOL * max(1.0, abs(expected)), (nllh, expected)


def test_per_condition_initial_states_are_condition_columns(tmp_path, monkeypatch):
    """A species' initial amount and a parameter value that differ between the conditions' models become columns
    of the conditions table, which the linter accepts. (The synthetic inputs give both conditions the same initial
    state, fold changes start at 1, so the difference is put into the second condition's plan here.)"""
    from phoskintime.networkmodel.exchange import petab_conditions as pc

    merge = pc.merge_plans

    def merged(plans, drives):
        plans = [plans[0], copy.deepcopy(plans[1])]
        plans[1].species["R_A"] = float(plans[1].species["R_A"]) * 1.5
        plans[1].parameters["R4_A"] = plans[1].species["R_A"]
        return merge(plans, drives)

    monkeypatch.setattr(pc, "merge_plans", merged)
    problem = _problem(tmp_path, "inhibit:K2@0.6")
    ref = _export(problem, tmp_path / "v1")
    assert ref["condition_overrides"] == ["R4_A", "R_A"]
    table = pd.read_csv(tmp_path / "v1" / "conditions.tsv", sep="\t").set_index("conditionId")
    assert table.loc["inh", "R_A"] == pytest.approx(1.5 * table.loc["ctrl", "R_A"])
    assert _lint(tmp_path / "v1" / "problem.yaml")


def test_a_one_condition_problem_keeps_its_export(tmp_path):
    """The one-condition export writes "c0" and no condition columns (the golden exports pin every byte)."""
    from phoskintime.networkmodel.run import api

    problem = api.problem(pin_data(api.write_example(tmp_path / "project", n_starts=2, cores=1)),
                          work_dir=tmp_path / "w")
    ref = _export(problem, tmp_path / "v1")
    assert "per_condition" not in ref
    assert (tmp_path / "v1" / "conditions.tsv").read_text() == "conditionId\nc0\n"
    assert set(pd.read_csv(tmp_path / "v1" / "measurements.tsv", sep="\t")["simulationConditionId"]) == {"c0"}


# --------------------------------------------------------------------------------------------------------------------
# the pieces
# --------------------------------------------------------------------------------------------------------------------
def test_merged_plans_select_each_conditions_own_formulas():
    """A formula that differs becomes a piecewise on condition_index whose value is each condition's own; a value
    that differs is a condition column; a reaction that exists differently is refused."""
    import phoskintime.networkmodel.exchange.sbml as ex
    from phoskintime.networkmodel.exchange import petab_conditions as pc
    from tests.test_export_petab import Sys

    s = Sys(0)
    one = ex.make_plan(s, s.p, model_code=0)
    two = copy.deepcopy(one)
    key = next(k for k in two.assignments if k.startswith("S_"))
    two.assignments[key] = f"0.5 * ({two.assignments[key]})"
    two.species["R_EGFR"] = 2.0
    merged, drives, overrides = pc.merge_plans([one, two], [{}, {}])
    assert merged.assignments[key].startswith("piecewise(") and "condition_index" in merged.assignments[key]
    assert overrides == {"R_EGFR": [float(one.species["R_EGFR"]), 2.0]}
    y = np.maximum(s.y0(), 0.0) + 0.123
    for k, plan in enumerate((one, two)):
        merged.parameters["condition_index"] = float(k)
        assert np.array_equal(ex.evaluate_reaction_plan_rhs(merged, s, 1.0, y),
                              ex.evaluate_reaction_plan_rhs(plan, s, 1.0, y))
    three = copy.deepcopy(one)
    r = three.reactions[0]
    three.reactions[0] = type(r)(**{**r.__dict__, "products": r.products + ("R_MAPK1",)})
    with pytest.raises(SystemExit, match="reaction"):
        pc.merge_plans([one, three], [{}, {}])


def test_observable_numbers_that_differ_become_placeholders():
    from phoskintime.networkmodel.exchange import petab_conditions as pc

    forms = {"a": "max((P_A + X_A_S_1), 1e-12) / 0.25", "b": "max((P_A + X_A_S_1), 1e-12) / 0.5"}
    formula, values = pc.placeholders("obs_protein_A", forms, "observable")
    assert formula == "max((P_A + X_A_S_1), 9.9999999999999998e-13) / observableParameter1_obs_protein_A"
    assert values == {"a": [0.25], "b": [0.5]}
    same, none = pc.placeholders("obs_mrna_A", {"a": "R_A / R4_A", "b": "R_A / R4_A"}, "noise")
    assert same == "R_A / R4_A" and none == {"a": [], "b": []}
    with pytest.raises(SystemExit, match="more than its numbers"):
        pc.placeholders("o", {"a": "x / 2", "b": "y / 2"}, "observable")
    obs = {"a": pd.DataFrame({"observableId": ["o"], "time": [1.0], "measurement": [1.1]}),
           "b": pd.DataFrame({"observableId": ["o"], "time": [1.0], "measurement": [0.9]})}
    meas = pc.condition_measurements(obs, {("a", "o"): [0.25], ("b", "o"): [0.5]}, {("a", "o"): [], ("b", "o"): []})
    assert list(meas["simulationConditionId"]) == ["a", "b"] and list(meas["observableParameters"]) == ["0.25", "0.5"]
    assert "noiseParameters" not in meas


def test_condition_ids_and_refusals():
    from types import SimpleNamespace

    from phoskintime.networkmodel.exchange import petab_conditions as pc

    conds = [SimpleNamespace(id="ctrl"), SimpleNamespace(id="EGF 10 nM"), SimpleNamespace(id="2")]
    assert pc.petab_condition_ids(conds) == ["ctrl", "c_EGF_10_nM", "c_2"]
    with pytest.raises(SystemExit, match="not unique"):
        pc.petab_condition_ids([SimpleNamespace(id="a b"), SimpleNamespace(id="a_b"), SimpleNamespace(id="c_a_b")])
    assert pc.refused_conditions({"initial_condition_policy": "data"}, conds) == []
    assert pc.refused_conditions({"initial_condition_policy": "steady_state_all"}, conds) == []  # V62, fixed
    assert pc.pre_id("ctrl") == "pre_ctrl"


def test_the_fit_engines_take_several_conditions(tmp_path):
    """The export takes several conditions and so do the fit engines (V49, fixed; the runner's run is
    tests/test_multicondition_run.py), steady_state_all too (KNOWN_ISSUES V62, fixed)."""
    from phoskintime.networkmodel.exchange import petab
    from phoskintime.networkmodel.fit import fit_sbmlsim

    problem = _problem(tmp_path, "inhibit:K2@0.6")
    assert petab.refused_settings(problem.settings, {}, problem.prior, conditions=problem.conditions) == []
    assert fit_sbmlsim.unsupported(problem, problem.settings) == []
    steady = {**problem.settings, "initial_condition_policy": "steady_state_all"}
    assert fit_sbmlsim.unsupported(problem, steady) == []


STEADY = ("--initial-condition-policy", "steady_state_all")


@pytest.mark.parametrize("perturbation", [None, "pulse:K1@30/60; knockdown:A@0.3"], ids=["example_all_kinds", "pulse"])
def test_each_condition_starts_from_its_own_rest_point(perturbation, tmp_path):
    """KNOWN_ISSUES V62: under steady_state_all every condition is pre-equilibrated in its own ``pre_<id>`` condition
    (its drives held at t0, its perturbations applied), and sbmlsim's cost of the export equals the multi-condition
    objective, whose conditions each start at their own rest point."""
    from phoskintime.networkmodel.exchange import petab_conditions as pc

    problem = _problem(tmp_path, perturbation, STEADY)
    assert problem.sys.ic_policy == "steady_state_all"
    ref = _export(problem, tmp_path / "v1", log_parameters=True)
    terms = problem.numpy_objective().terms(np.asarray(problem.theta_start, float))
    assert ref["data_term"] == terms["data_term"]
    assert ref["rhs_check"]["max_abs_rhs_error"] < 1e-8 and ref["observable_self_check_max_rel"] <= 1e-10
    assert _lint(tmp_path / "v1" / "problem.yaml")
    table = pd.read_csv(tmp_path / "v1" / "conditions.tsv", sep="\t").set_index("conditionId")
    assert list(table.index) == ["pre_ctrl", "pre_inh", "ctrl", "inh"]
    assert list(table["preeq_flag"]) == [1.0, 1.0, 0.0, 0.0]
    for cid in ("ctrl", "inh"):  # the pre-equilibration has the condition's own drives and perturbations
        same = [c for c in table.columns if c not in ("conditionName", "preeq_flag")]
        assert table.loc[pc.pre_id(cid), same].equals(table.loc[cid, same]), cid
    meas = pd.read_csv(tmp_path / "v1" / "measurements.tsv", sep="\t")
    assert (meas["preequilibrationConditionId"] == "pre_" + meas["simulationConditionId"]).all()

    nllh = _sbmlsim_nllh(tmp_path / "v1", tmp_path / "v2")
    expected = ref["data_term_factor"] * ref["data_term"] + ref["constant_offset"]
    assert abs(nllh - expected) <= LLH_RTOL * max(1.0, abs(expected)), (nllh, expected)


def test_a_conditions_initial_state_is_its_pre_equilibrations_start(tmp_path, monkeypatch):
    """Under steady_state_all a species whose initial amount differs between the conditions is set in the
    pre-equilibration condition and left empty (NaN, the rest point is kept) in the condition's own row."""
    from phoskintime.networkmodel.exchange import petab_conditions as pc

    merge = pc.merge_plans

    def merged(plans, drives):
        plans = [plans[0], copy.deepcopy(plans[1])]
        plans[1].species["R_A"] = float(plans[1].species["R_A"]) * 1.5
        return merge(plans, drives)

    monkeypatch.setattr(pc, "merge_plans", merged)
    problem = _problem(tmp_path, "inhibit:K2@0.6", STEADY)
    ref = _export(problem, tmp_path / "v1")
    assert ref["condition_overrides"] == ["R_A"]
    table = pd.read_csv(tmp_path / "v1" / "conditions.tsv", sep="\t").set_index("conditionId")
    assert table.loc["pre_inh", "R_A"] == pytest.approx(1.5 * table.loc["pre_ctrl", "R_A"])
    assert table.loc[["ctrl", "inh"], "R_A"].isna().all()
    assert _lint(tmp_path / "v1" / "problem.yaml")
