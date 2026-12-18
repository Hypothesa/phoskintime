"""N7 (6a): a posterior/profile rebuild reads the run's own effective settings (metadata.json, copied into
model_spec/spec.json by the fit)."""
import json

import pytest


def test_load_run_settings_reads_metadata(tmp_path):
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    eff = {"scaling_method": "raw", "time_points": {"protein": [0, 1], "rna": [1], "phospho": [0, 1]},
           "baseline_times": {"protein": 0.0, "rna": 1.0, "phospho": 0.0},
           "solver_fit": {"solver": "roadrunner CVODE (SBML model)", "rtol": 1e-6, "atol": 1e-6,
                          "max_steps": 1000}}
    (tmp_path / "metadata.json").write_text(json.dumps({"effective_settings": eff}))
    got = load_run_settings(tmp_path)
    assert got["scaling_method"] == "raw" and got["solver_fit"]["rtol"] == 1e-6


def test_runs_without_recorded_settings_are_refused(tmp_path):
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    (tmp_path / "metadata.json").write_text(json.dumps({"effective_settings": {"scaling_method": "fc_start"}}))
    with pytest.raises(ValueError, match="N7"):
        load_run_settings(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_run_settings(tmp_path / "missing")


def test_rebuild_uses_run_settings_not_config():
    import inspect

    import phoskintime.networkmodel.fit.problem as pm

    # load_problem rebuilds with the run's recorded settings (model_spec/spec.json, the copy of its effective
    # settings).
    src = inspect.getsource(pm.load_problem)
    assert 'settings = dict(spec["settings"])' in src and "build_run_system(args, cfg, settings" in src
    assert "TIME_POINTS_PROTEIN" not in src


def test_rebuild_refuses_a_different_model():
    import inspect

    import phoskintime.networkmodel.fit.posterior_objective as po
    import phoskintime.networkmodel.fit.problem as pm

    # The check lives in build_run_system (DECISIONS_S6 3c), which the rebuild calls.
    assert "build_run_system(args, cfg, settings" in inspect.getsource(pm.load_problem)
    src = inspect.getsource(po.build_run_system)
    assert 'run_eff["model_code"]' in src and "raise ValueError" in src
