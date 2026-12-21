"""Multi-condition fits (GitHub issue #82): the two entry checks and the layers under them.

The issue's acceptance clause, in the owner's words: *a synthetic two-condition case recovers its shared parameters,
and a single-condition run is bit-identical to the pre-phase result*. Both live here.

1. **Bit-identity.** ``tests/fixtures/multicondition_golden/single_condition.json`` was recorded from the code before
   this work, on the example project (``api.problem``): the objective, the data and prior terms, the per-modality
   breakdown at θ_start, the observation counts and the solver grid. Every number is compared exactly (``==``): the
   values round-trip through JSON without loss and the ODE solve is deterministic in one environment (checked: two
   processes give the same bits). **This snapshot must not be regenerated to make a test pass.** A difference means
   the single-condition numbers moved, which issue #82 forbids.
   The same rail at the code level: the multi-condition objective over the one implicit condition of an input set
   without a conditions table returns exactly -- bit for bit -- what ``Objective`` returns, for several θ. That
   assertion needs no snapshot and holds on any platform.
2. **Recovery.** A synthetic two-condition case: observations generated from the model itself at a known θ, two
   conditions that differ in their kinase drive and in a declared perturbation, fitted through the multi-condition
   objective, with the shared parameters recovered to a stated tolerance (see the test).

Scope (owner's decision of 2026-12-02, recorded on the issue): every kinetic parameter is **shared**; a condition has
its own data, its own kinase drive and its own declared perturbations, which are known changes, not fitted. So there
is no condition-specific parameter in θ and the θ layout is the single-condition one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tests.policy_pin import pin_data

from phoskintime.networkmodel.data.time_columns import format_time

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "multicondition_golden" / "single_condition.json"


@pytest.fixture(scope="module")
def example_problem(tmp_path_factory):
    """The estimation problem of the example project, built in this process (``api.problem``)."""
    from phoskintime.networkmodel.run import api

    root = tmp_path_factory.mktemp("mc")
    conf = pin_data(api.write_example(root / "project", n_starts=2, cores=1))
    return api.problem(conf, work_dir=root / "work")


# --------------------------------------------------------------------------------------------------------------------
# ENTRY CHECK 1: a single-condition run is bit-identical to the pre-phase result
# --------------------------------------------------------------------------------------------------------------------
def test_single_condition_objective_is_the_recorded_one(example_problem):
    """The objective of the example project at θ_start, bit for bit, against the snapshot taken before this work."""
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    prob = example_problem
    assert len(prob.theta_start) == want["n_theta"]
    assert [float(t) for t in prob.solver_times] == want["solver_times"]
    assert {m: int(len(prob.loss_data[f"obs_{k}"]))
            for m, k in (("protein", "prot"), ("rna", "rna"), ("phospho", "pho"))} == want["n_obs"]
    got = prob.terms(prob.theta_start)
    assert float(got["objective"]) == want["objective"]
    assert float(got["data_term"]) == want["data_term"]
    assert float(got["prior_term"]) == want["prior_term"]
    assert {k: float(v) for k, v in got["breakdown"].items()} == want["breakdown"]


def test_the_multi_condition_objective_over_one_condition_is_bit_identical(example_problem):
    """The rail that needs no snapshot and holds on any machine: over the one implicit condition of an input set
    that declares none, ``MultiConditionObjective`` returns bit for bit what ``Objective`` returns -- the same time
    axis, the same loss arrays, the same solve, the same sum -- at θ_start and at perturbed θ."""
    from phoskintime.networkmodel.data.conditions import DEFAULT_CONDITION, MultiConditionObjective, conditions_of
    from phoskintime.networkmodel.fit.objective_np import Objective

    prob = example_problem
    assert [c.id for c in prob.conditions] == [DEFAULT_CONDITION]
    assert isinstance(prob.numpy_objective(), Objective)  # one condition keeps the single-condition objective
    one = Objective(prob)
    many = MultiConditionObjective(prob, conditions_of(None))
    assert len(many.parts) == 1
    (cid, part, overrides), = many.parts
    assert cid == DEFAULT_CONDITION and overrides == ()
    assert np.array_equal(part.time_grid, one.time_grid)
    for key in ("obs_prot", "obs_rna", "obs_pho", "t_prot", "t_rna", "t_pho", "p_prot", "s_pho", "w_pho"):
        assert np.array_equal(np.asarray(part.loss_data[key]), np.asarray(one.loss_data[key])), key
    for key in ("prot_base_idx", "rna_base_idx", "pho_base_idx"):
        assert part.loss_data[key] == one.loss_data[key]
    for scale in (1.0, 0.97, 1.05):
        theta = np.asarray(prob.theta_start, float) * scale
        want, got = one.terms(theta), many.terms(theta)
        assert got["objective"] == want["objective"]
        assert got["data_term"] == want["data_term"]
        assert got["prior_term"] == want["prior_term"]
        assert {k: v for k, v in got["breakdown"].items() if not isinstance(v, dict)} == want["breakdown"]


def test_single_condition_tables_keep_their_columns(tmp_path):
    """An input set without a conditions table is read exactly as before: no ``condition`` column anywhere (the
    golden tables of issue #79, tests/fixtures/dataset_golden, pin their values; this pins the columns)."""
    from types import SimpleNamespace

    import phoskintime.networkmodel.data.io as io_mod
    from phoskintime.networkmodel.run import example
    from phoskintime.networkmodel.run.options import OPTIONS

    example.write_example_project(tmp_path / "project")
    data = tmp_path / "project" / "data"
    args = SimpleNamespace(kinase_net=str(data / "kinase_net.csv"), tf_net=str(data / "tf_net.csv"),
                           ms=str(data / "ms.csv"), rna=str(data / "rna.csv"),
                           kinopt=str(data / "kinopt_results.xlsx"), tfopt=str(data / "tfopt_results.xlsx"),
                           scaling_method="fc_start", time_points_protein=example.PROTEIN_TIMES,
                           time_points_rna=example.RNA_TIMES,
                           **{**{o.key: o.default for o in OPTIONS}, "time_unit": "min"})
    kin, tf, prot, pho, rna, _kb, _tb = io_mod.load_data(args)
    assert list(prot.columns) == ["protein", "time", "fc"]
    assert list(pho.columns) == ["protein", "psite", "time", "fc"]
    assert list(rna.columns) == ["protein", "time", "fc"]
    assert list(kin.columns) == ["protein", "psite", "kinase", "alpha"]
    assert "condition" not in set(tf.columns)
    ds = io_mod.LAST_DATASET
    assert ds.conditions is None or len(ds.conditions) == 1


# --------------------------------------------------------------------------------------------------------------------
# ENTRY CHECK 2: a synthetic two-condition case recovers its shared parameters
# --------------------------------------------------------------------------------------------------------------------
# A small network, so the fit finishes in a minute: the kinases K1 and K2 (drives only, never model species) act on
# the sites of A and B, and A is the transcription factor of B. Two conditions: "ctrl" and "inh", with different
# kinase drives and, in "inh", a declared perturbation (K2 inhibited to 40 % of its catalytic gain) -- and "inh" is
# measured at fewer times, so the two conditions are solved on different time axes.
#
# The observations are generated by the model itself at a known θ (``SHARED_TRUE``, the same values for both
# conditions: they are shared), so the data term at that θ is exactly zero and a fit must come back to it. The
# generation is run twice: the first pass writes the model's own fold changes, the second regenerates them with the
# initial state those values imply, which is the fixed point (the check ``data term at θ_true == 0`` proves it).
SHARED_TRUE = {"A_i[A]": 0.075, "A_i[B]": 0.06, "B_i[A]": 0.05, "B_i[B]": 0.04, "C_i[A]": 0.15, "C_i[B]": 0.18,
               "D_i[A]": 0.05, "D_i[B]": 0.06, "E_i[A]": 0.2, "E_i[B]": 0.25, "c_k[K1]": 0.2, "c_k[K2]": 0.3,
               "tf_scale": 1.0, "Dp_i[A_S_1]": 0.1, "Dp_i[A_S_2]": 0.12, "Dp_i[B_Y_4]": 0.08}
#: tf_scale is held at its value: in this small network (one TF edge) the data term changes by ~3e-6 over a 1.6-fold
#: change of it, so it is not identified by these data and a fit wanders along it for minutes without moving the
#: others. The claim under test is about the parameters the two conditions' data do constrain.
HELD = ("tf_scale",)
#: The condition's own kinase drives (fold change of the kinase's protein): "inh" drives K1 weakly and K2 strongly.
DRIVE_SHAPE = {"ctrl": {"K1": (1.0, 8.0), "K2": (0.5, 4.0)}, "inh": {"K1": (0.2, 8.0), "K2": (2.0, 4.0)}}
#: Time columns missing at the tail of condition "inh" (it is measured at fewer times than "ctrl").
MISSING_TAIL = {"inh": 2}
#: Relative tolerance of the recovery. The data are noise-free and come from the same model, so the only errors are
#: the ODE tolerances (1e-8) and where the optimizer stops; 1 % is far above those and far below the 25-60 % the fit
#: starts away from the truth, so it fails if a condition's drive, time axis or perturbation is wired wrongly.
RECOVERY_RTOL = 0.01


def _curve(amp, tau, times):
    """A saturating fold-change curve, 1 at the first time."""
    return [1.0 + amp * (1.0 - np.exp(-float(t) / tau)) for t in times]


def _write_two_condition_inputs(folder, *, values=None):
    """Write the synthetic two-condition input set; ``values`` replaces the generated series (see above)."""
    import pandas as pd

    from phoskintime.networkmodel.run.example import PROTEIN_TIMES as PT, RNA_TIMES as RT

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"GeneID": ["A", "A", "B"], "Psite": ["S_1", "S_2", "Y_4"],
                  "Kinase": ["{K1}", "{K1, K2}", "{K2}"]}).to_csv(folder / "kinase_net.csv", index=False)
    pd.DataFrame({"Source": ["A"], "Target": ["B"]}).to_csv(folder / "tf_net.csv", index=False)
    ms, rna = [], []
    for cond, drives in DRIVE_SHAPE.items():
        keep_ms = len(PT) - MISSING_TAIL.get(cond, 0)
        keep_rna = len(RT) - MISSING_TAIL.get(cond, 0)
        for kinase, (amp, tau) in drives.items():  # the drive is data, never a model observable: never regenerated
            ms.append({"GeneID": kinase, "Psite": "", "Condition": cond,
                       **{format_time(t): v for t, v in zip(PT, _curve(amp, tau, PT))}})
        for gene, psite, amp, tau in (("A", "", 0.4, 30.0), ("B", "", -0.2, 60.0), ("A", "S_1", 1.1, 4.0),
                                      ("A", "S_2", 0.6, 16.0), ("B", "Y_4", 0.8, 8.0)):
            v = (values or {}).get((cond, gene, psite), _curve(amp, tau, PT))
            ms.append({"GeneID": gene, "Psite": psite, "Condition": cond,
                       **{format_time(t): (v[i] if i < keep_ms else np.nan) for i, t in enumerate(PT)}})
        for gene, amp, tau in (("A", 0.5, 60.0), ("B", 0.3, 120.0)):
            v = (values or {}).get((cond, gene, "rna"), _curve(amp, tau, RT))
            rna.append({"GeneID": gene, "Condition": cond,
                        **{format_time(t): (v[i] if i < keep_rna else np.nan) for i, t in enumerate(RT)}})
    pd.DataFrame(ms).to_csv(folder / "ms.csv", index=False)
    pd.DataFrame(rna).to_csv(folder / "rna.csv", index=False)
    with pd.ExcelWriter(folder / "kinopt_results.xlsx") as w:
        pd.DataFrame({"Gene": ["A", "A", "A", "B"], "Psite": ["S_1", "S_2", "S_2", "Y_4"],
                      "Kinase": ["K1", "K1", "K2", "K2"], "Alpha": [1.0, 0.6, 0.4, 1.0]}
                     ).to_excel(w, sheet_name="Alpha Values", index=False)
        pd.DataFrame({"Kinase": ["K1", "K2"], "Psite": [None, None], "Beta": [0.5, 0.5]}
                     ).to_excel(w, sheet_name="Beta Values", index=False)
    with pd.ExcelWriter(folder / "tfopt_results.xlsx") as w:
        pd.DataFrame({"mRNA": ["B"], "TF": ["A"], "Value": [1.0]}).to_excel(w, sheet_name="Alpha Values", index=False)
        pd.DataFrame({"TF": ["A"], "PSite": [None], "Value": [1.0]}).to_excel(w, sheet_name="Beta Values", index=False)
    pd.DataFrame({"condition": ["ctrl", "inh"], "stimulus": ["EGF", "EGF"],
                  "perturbation": ["", "inhibit:K2@0.6"], "dose": [np.nan, np.nan],
                  "description": ["control", "K2 inhibited to 40 % of its catalytic gain"]}
                 ).to_csv(folder / "conditions.csv", index=False)
    return {"kinase_net": folder / "kinase_net.csv", "tf_net": folder / "tf_net.csv", "ms": folder / "ms.csv",
            "rna": folder / "rna.csv", "kinopt": folder / "kinopt_results.xlsx",
            "tfopt": folder / "tfopt_results.xlsx", "conditions": folder / "conditions.csv"}


def _generated_series(problem, theta):
    """{(condition, gene, site|""|"rna"): {time: fold change}} the model predicts at ``theta``, per condition."""
    idx, out = problem.idx, {}
    for cid, part, _overrides in problem.numpy_objective(prior_off=True).parts:
        for modality, df in part.residual_table(theta).items():
            for row in df.itertuples():
                t = float(part.time_grid[int(row.time_index)])
                if modality == "phospho":
                    p, s = (int(x) for x in str(row.series).split("|"))
                    key = (cid, idx.proteins[p], idx.sites[p][s])
                else:
                    key = (cid, idx.proteins[int(row.series)], "rna" if modality == "mrna" else "")
                out.setdefault(key, {})[t] = float(row.pred)
    return out


@pytest.fixture(scope="module")
def two_condition_case(tmp_path_factory):
    """(problem, θ_true) of the synthetic two-condition case, its observations generated by the model at θ_true."""
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.run.example import PROTEIN_TIMES as PT, RNA_TIMES as RT

    root = tmp_path_factory.mktemp("two_condition")
    conf = pin_data(api.write_example(root / "project", n_starts=2, cores=1))
    paths = _write_two_condition_inputs(root / "data")
    flags = [a for key, path in paths.items() for a in (f"--{key.replace('_', '-')}", str(path))]
    theta_true = None
    for _pass in range(2):  # generate, then regenerate with the initial state the generated values imply
        problem = api.problem(conf, flags, work_dir=root / f"gen{_pass}")
        if theta_true is None:
            theta_true = np.asarray(P.to_raw_np(np.array([SHARED_TRUE[n] for n in problem.parameter_names])), float)
        series = _generated_series(problem, theta_true)
        _write_two_condition_inputs(root / "data", values={
            k: [v.get(float(t), np.nan) for t in (RT if k[2] == "rna" else PT)] for k, v in series.items()})
    return api.problem(conf, flags, work_dir=root / "fit"), theta_true


def test_the_two_conditions_are_what_the_table_declares(two_condition_case):
    """Each condition carries its own time axis, its own drive and its own declared perturbation."""
    problem, _theta = two_condition_case
    assert [c.id for c in problem.conditions] == ["ctrl", "inh"]
    inh = problem.conditions[1]
    assert [(p.kind, p.target, p.fraction) for p in inh.perturbations] == [("inhibit", "K2", 0.6)]
    objective = problem.numpy_objective(prior_off=True)
    axes = {cid: part.time_grid for cid, part, _ov in objective.parts}
    assert axes["inh"].size < axes["ctrl"].size  # "inh" is measured at fewer times
    assert set(axes["inh"]) < set(axes["ctrl"])
    drives = {cid: part.sys.kin_Kmat for cid, part, _ov in objective.parts}
    assert not np.allclose(drives["ctrl"], drives["inh"])  # one drive per condition
    overrides = {cid: ov for cid, part, ov in objective.parts}
    assert overrides["ctrl"] == () and overrides["inh"] == (("c_k", 1, pytest.approx(0.4), None),)
    report = objective.report()
    assert report["shared_parameters"] == problem.n_model and report["condition_specific_parameters"] == 0


def test_two_condition_fit_recovers_the_shared_parameters(two_condition_case):
    """ENTRY CHECK: the shared parameters of a synthetic two-condition case are recovered from its pooled data.

    The data term at θ_true is exactly zero (the model generated the data), the fit starts 25-60 % away from it in
    every coordinate, and every fitted parameter comes back within ``RECOVERY_RTOL``. Takes about a minute and a
    half (16 parameters, two ODE solves per evaluation, finite-difference gradients).
    """
    from scipy.optimize import minimize

    from phoskintime.networkmodel.model import parameterisation as P

    problem, theta_true = two_condition_case
    objective = problem.numpy_objective(prior_off=True)
    assert objective.value(theta_true) == 0.0, "the generated data are not the model's own prediction at θ_true"

    physical_true = np.asarray(P.to_physical_np(theta_true), float)
    factors = np.array([1.25 if i % 2 == 0 else 0.6 for i in range(physical_true.size)])
    held = np.array([n in HELD for n in problem.parameter_names])
    factors[held] = 1.0
    start = np.clip(np.asarray(P.to_raw_np(physical_true * factors), float), problem.lower + 1e-9,
                    problem.upper - 1e-9)
    assert objective.value(start) > 0.0
    free = ~held
    lower, upper = problem.lower[free], problem.upper[free]

    def value(x):
        theta = start.copy()
        theta[free] = x
        return objective.value(theta)

    result = minimize(value, start[free], method="L-BFGS-B", bounds=list(zip(lower, upper)),
                      options={"maxiter": 2000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-12})
    fitted = start.copy()
    fitted[free] = result.x
    physical = np.asarray(P.to_physical_np(fitted), float)
    recovered = {n: (float(a), float(b)) for n, a, b, f in zip(problem.parameter_names, physical_true, physical, free)
                 if f}
    worst = max(recovered, key=lambda n: abs(recovered[n][1] - recovered[n][0]) / recovered[n][0])
    assert objective.value(fitted) < 1e-6, f"the fit did not reach the truth's data term (worst {worst})"
    for name, (want, got) in recovered.items():
        assert got == pytest.approx(want, rel=RECOVERY_RTOL), f"{name}: {got} is not {want} (worst {worst})"


# --------------------------------------------------------------------------------------------------------------------
# the schema: the conditions table and the observations' condition key (DATA_SCHEMA v1.1)
# --------------------------------------------------------------------------------------------------------------------
def test_the_conditions_table_is_read_and_recorded(tmp_path):
    """``read_conditions`` fills the five columns, keeps the file's own ones, and the manifest gains the file."""
    import pandas as pd

    from phoskintime.networkmodel.data.io import read_conditions

    path = tmp_path / "conditions.tsv"
    pd.DataFrame({"Condition": ["ctrl", "inh"], "Stimulus": ["EGF", "EGF"],
                  "Perturbation": ["", "inhibit:MAPK1@0.5"], "Dose": [None, 0.5],
                  "Description": ["control", "inhibitor"], "replicate": [1, 2]}
                 ).to_csv(path, sep="\t", index=False)
    report = {}
    table = read_conditions(path, report)
    assert list(table.columns) == ["condition", "stimulus", "perturbation", "dose", "description", "replicate"]
    assert list(table["condition"]) == ["ctrl", "inh"]
    assert report["conditions"] == 2 and report["duplicate_ids"] == 0 and report["extra_columns"] == ["replicate"]
    assert report["sha256"]
    assert read_conditions("", {}) is None and read_conditions(None, {}) is None


@pytest.mark.parametrize("cell, expected", [
    ("inhibit:MAPK1@0.5", [("inhibit", "MAPK1", 0.5, None)]),
    ("knockout:MAPK1", [("knockout", "MAPK1", 1.0, None)]),
    ("knockdown:ABL2@0.7", [("knockdown", "ABL2", 0.7, None)]),
    ("set:D_i@ABL2=0.3", [("set", "D_i@ABL2", None, 0.3)]),
    ("inhibit:MAPK1@0.5; knockdown:ABL2@0.2", [("inhibit", "MAPK1", 0.5, None), ("knockdown", "ABL2", 0.2, None)]),
    ('[{"kind": "inhibit", "target": "MAPK1", "fraction": 0.25}]', [("inhibit", "MAPK1", 0.25, None)]),
])
def test_perturbations_are_read_in_the_experiment_vocabulary(cell, expected):
    """A condition's perturbation is a ``sim.experiments.Perturbation``, in the compact form or as JSON."""
    from phoskintime.networkmodel.data.conditions import parse_perturbations

    got = [(p.kind, p.target, p.fraction, p.value) for p in parse_perturbations(cell)]
    assert got == expected


def test_perturbations_reuse_the_panels_parser_for_the_structural_forms():
    """``pulse:`` and ``->`` are read by the parser the Explorer's panels use, not by a second vocabulary."""
    from phoskintime.networkmodel.data.conditions import parse_perturbations

    pulse, = parse_perturbations("pulse:EGFR@30/60")
    assert (pulse.kind, pulse.target, pulse.t_off, pulse.tau) == ("pulse", "EGFR", 30.0, 60.0)
    with pytest.raises(ValueError, match="no default time scale"):
        parse_perturbations("pulse:EGFR@30")  # round 4: no time scale is built in
    edge, = parse_perturbations("MAPK1->EGFR_T_693")
    assert (edge.kind, edge.kinase, edge.site) == ("remove_edge", "MAPK1", "EGFR_T_693")
    tf_edge, = parse_perturbations("tf:MYC->ABL2")
    assert (tf_edge.kind, tf_edge.tf, tf_edge.gene) == ("remove_edge", "MYC", "ABL2")


def test_a_timed_perturbation_is_refused_and_says_where_it_belongs():
    """A condition holds for the whole time course; a drug added and washed out is an experiment bundle."""
    from phoskintime.networkmodel.data.conditions import parse_perturbations
    from phoskintime.networkmodel.sim.experiments import SpecError

    with pytest.raises(SpecError, match="experiment bundle"):
        parse_perturbations('[{"kind": "inhibit", "target": "MAPK1", "fraction": 0.5, "t_on": 10, "t_off": 20}]')
    with pytest.raises(SpecError, match="not a perturbation"):
        parse_perturbations("whatever")


def test_the_conditions_file_is_in_the_dataset_manifest(two_condition_case):
    """The manifest names the conditions file with its sha256, so the input set's hash covers it."""
    from phoskintime.networkmodel.data.dataset import manifest_sha256

    problem, _theta = two_condition_case
    import phoskintime.networkmodel.data.io as io_mod

    manifest = io_mod.LAST_DATASET.manifest()
    assert manifest["files"]["conditions"]["adapter"] == "conditions_csv"
    assert manifest["files"]["conditions"]["sha256"]
    assert manifest_sha256(manifest)


# --------------------------------------------------------------------------------------------------------------------
# the fit engines take several conditions (V49, fixed): the runner fits them (tests/test_multicondition_run.py)
# --------------------------------------------------------------------------------------------------------------------
def test_the_fit_engines_take_a_multi_condition_problem(two_condition_case):
    """The PEtab export writes several conditions (no-hardcoding phase 5) and the fit engines fit them: nothing in
    ``unsupported`` is about conditions (the runner's own steps after the fit are per condition or refused by
    ``run.conditions_run.refused_steps``)."""
    from phoskintime.networkmodel.fit import fit_sbmlsim
    from phoskintime.networkmodel.exchange import petab

    problem, _theta = two_condition_case
    assert petab.refused_settings(problem.settings, {}, problem.prior, conditions=problem.conditions) == []
    assert fit_sbmlsim.unsupported(problem, problem.settings) == []


def test_a_removed_edge_leaves_the_conditions_own_network(two_condition_case):
    """``remove_edge`` acts on the condition's own matrices, before its SBML model is written, so the condition's
    model is the one without that edge and the fit's own network is untouched."""
    from phoskintime.networkmodel.data.conditions import structural_setup
    from phoskintime.networkmodel.sim.experiments import Perturbation, SpecError

    problem, _theta = two_condition_case
    shared = problem.net.sys
    private = shared.private()
    site = int(private.idx.offset_s[private.idx.p2i["A"]]) + list(private.idx.sites[private.idx.p2i["A"]]).index("S_2")
    k2 = list(private.idx.kinases).index("K2")
    assert private.W_global[site, k2] != 0.0
    report = structural_setup(private, [Perturbation("remove_edge", kinase="K2", site="A_S_2")])
    assert report == {"edges_removed": 1, "entries": ["K2->A_S_2"]}
    assert private.W_global[site, k2] == 0.0
    assert shared.W_global[site, k2] != 0.0  # the fit's own network is untouched
    assert private._sbml_model is None  # the condition's model is rebuilt from the changed matrices
    tf = shared.private()
    assert tf.tf_mat[tf.idx.p2i["B"], tf.idx.p2i["A"]] != 0.0
    structural_setup(tf, [Perturbation("remove_edge", tf="A", gene="B")])
    assert tf.tf_mat[tf.idx.p2i["B"], tf.idx.p2i["A"]] == 0.0
    with pytest.raises(SpecError, match="no edge"):
        structural_setup(shared.private(), [Perturbation("remove_edge", kinase="K1", site="B_Y_4")])
