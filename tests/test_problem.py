"""phoskintime.networkmodel.fit.problem: one problem definition for the fit and every rebuild; the model specification written once
(D1, D2 P2). Synthetic data only (phoskintime.networkmodel.run.example)."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from phoskintime.networkmodel.fit import problem as pm


# ---- files ------------------------------------------------------------------------------------------------------------
def test_write_once_accepts_the_same_bytes_and_refuses_other_content(tmp_path):
    p = tmp_path / "a" / "x.json"
    assert pm.write_once(p, b"one") is True
    assert pm.write_once(p, b"one") is False  # a resumed run writes the same content: nothing is replaced
    with pytest.raises(pm.ModelSpecError, match="written once"):
        pm.write_once(p, b"two")
    assert p.read_bytes() == b"one"
    assert not list(p.parent.glob(".*tmp"))


def test_paths_into_the_run_are_relative(tmp_path):
    run = tmp_path / "run"
    (run / "in").mkdir(parents=True)
    inside, outside = run / "in" / "k.csv", tmp_path / "other.csv"
    inside.write_text("x")
    outside.write_text("y")
    assert pm.relative_to_run(inside, run) == "in/k.csv"
    assert pm.relative_to_run(outside, run) == outside.resolve().as_posix()
    assert pm.resolve_in_run("in/k.csv", tmp_path / "moved") == tmp_path / "moved" / "in" / "k.csv"
    assert pm.resolve_in_run(outside.resolve().as_posix(), run) == outside.resolve()


def test_verify_files_reports_a_changed_or_missing_input(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    f, g = run / "a.csv", run / "b.csv"
    f.write_text("1")
    g.write_text("2")
    spec = {"inputs": {"ms": {"path": "a.csv", "sha256": pm.sha256(f)},
                       "rna": {"path": "b.csv", "sha256": pm.sha256(g)}}}
    assert pm.verify_files(spec, run) == {"ms": run / "a.csv", "rna": run / "b.csv"}
    f.write_text("changed")
    g.unlink()
    with pytest.raises(pm.ModelSpecError) as err:
        pm.verify_files(spec, run)
    assert "input ms" in str(err.value) and "changed" in str(err.value) and "missing" in str(err.value)


def test_an_old_run_with_only_posterior_payload_is_refused(tmp_path):
    (tmp_path / "posterior_payload").mkdir()
    with pytest.raises(pm.ModelSpecError, match="re-run its fit"):
        pm.read_spec(tmp_path)
    with pytest.raises(FileNotFoundError):
        pm.read_spec(tmp_path / "nothing")


def test_check_rebuild_uses_the_documented_relative_tolerance():
    from phoskintime.networkmodel.utils import REBUILD_TOLERANCE_REL

    assert REBUILD_TOLERANCE_REL == 1e-8
    pm.check_rebuild(100.0 * (1 + 0.5e-8), 100.0, what="x")
    pm.check_rebuild(0.5 + 0.9e-8, 0.5, what="x")  # max(1, |f|): absolute 1e-8 below 1
    with pytest.raises(pm.ModelSpecError, match="Rebuild check failed"):
        pm.check_rebuild(100.0 * (1 + 2e-8), 100.0, what="x")
    with pytest.raises(pm.ModelSpecError):
        pm.check_rebuild(float("nan"), 1.0, what="x")


# ---- the synthetic problem ------------------------------------------------------------------------------------------
def build_synthetic(tmp_path, monkeypatch, *, extra=(), prior_file="priors_lognormal.toml"):
    """The synthetic network's problem made in this process the way the runner makes it (build_run_system ->
    build_problem -> fit_prior -> write_model_spec), inputs inside the run folder. Returns (run, problem, args)."""
    import logging

    from phoskintime.networkmodel.fit.posterior_objective import build_run_system, live_settings
    from phoskintime.networkmodel.run.example import write_inputs
    from phoskintime.networkmodel.run.run_settings import load_run_settings
    from phoskintime.networkmodel.run.runner import _record_effective_settings, initialize_run_contract, parse_runtime_args
    from tests.synthetic_network import ROOT

    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", str(ROOT / "configs" / "config.toml"))
    run = tmp_path / "run"
    p = write_inputs(run / "in")
    argv = ["--conf", str(ROOT / "configs" / "config.toml"), "--output-dir", str(run), "--cores", "1",
            *[x for k in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt")
              for x in (f"--{k.replace('_', '-')}", str(p[k]))], *extra]
    args, _ = parse_runtime_args(argv)
    args.prior_file = str(ROOT / "configs" / prior_file)
    args = initialize_run_contract(args)
    log = logging.getLogger("test_problem")
    net = build_run_system(args, {}, live_settings(args), log=log)
    prob = pm.build_problem(net, live_settings(args), lambdas={"protein": args.lambda_protein, "rna": args.lambda_rna,
                                                               "phospho": args.lambda_phospho,
                                                               "prior": args.lambda_prior},
                            optimizer="sbmlsim least_squares", max_iter=0, seed=args.seed, log=log)
    args.baseline_times = dict(net.sys.baseline_times)
    _record_effective_settings(args, prob.custom_bounds, prob.slices, prob.lower, prob.upper, net.weight_cfg)
    pm.fit_prior(prob, args, output_dir=run, log=log)
    pm.write_model_spec(prob, run, inputs={k: getattr(args, k) for k in pm.INPUT_KEYS if getattr(args, k, None)},
                        switches={"normalize_fc_steady": args.normalize_fc_steady,
                                  "use_initial_condition_from_data": args.use_initial_condition_from_data},
                        settings=load_run_settings(run), prior_file=args.prior_file)
    return run, prob, args


@pytest.fixture
def fitted_run(tmp_path, monkeypatch):
    """The synthetic problem's model specification with fit.json at θ_start (no optimisation)."""
    run, prob, _ = build_synthetic(tmp_path, monkeypatch)
    fit = pm.write_fit(prob, run, prob.theta_start)
    return run, prob, fit


def test_the_rebuild_is_the_fitted_problem_and_follows_a_moved_folder(fitted_run, tmp_path):
    run, prob, fit = fitted_run
    spec = json.loads((run / "model_spec" / "spec.json").read_text())
    assert spec["inputs"]["ms"]["path"].startswith("in/")  # inside the run: relative
    assert spec["prior"]["resolved"]["path"] == "priors_resolved.csv"
    assert spec["parameterisation"] == prob.parameterisation and spec["noise"]["observation_model"] == "linear_fc_mse"
    assert fit["objective"] == pytest.approx(fit["data_term"] + fit["prior_term"], rel=1e-14)
    moved = tmp_path / "moved"
    shutil.move(str(run), moved)
    rb = pm.load_problem(moved)  # P2 check inside
    assert rb.parameter_names == prob.parameter_names
    assert np.array_equal(rb.lower, prob.lower) and np.array_equal(rb.upper, prob.upper)
    assert np.array_equal(rb.theta_hat, prob.theta_start)
    assert rb.value(rb.theta_hat) == fit["objective"]  # the same constructor: bit for bit
    rb_data = pm.load_problem(moved, prior_off=True)
    assert rb_data.value(rb_data.theta_hat, prior_off=True) == fit["data_term"]


def test_a_changed_input_or_a_different_objective_fails_the_rebuild(fitted_run):
    run, _prob, fit = fitted_run
    rec = json.loads((run / "model_spec" / "fit.json").read_text())
    rec["objective"] = rec["objective"] * (1 + 1e-6)
    (run / "model_spec" / "fit.json").write_text(json.dumps(rec))
    with pytest.raises(pm.ModelSpecError, match="Rebuild check failed"):
        pm.load_problem(run)
    ms = next((run / "in").glob("*ms*"))
    ms.write_text(ms.read_text() + "\n")
    with pytest.raises(pm.ModelSpecError, match="changed"):
        pm.load_problem(run, check=False)


def test_the_specification_is_written_once(fitted_run):
    run, prob, _ = fitted_run
    with pytest.raises(pm.ModelSpecError, match="written once"):
        pm.write_fit(prob, run, prob.theta_start + 0.1)
