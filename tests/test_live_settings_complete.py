"""The settings the runner fits with (PosteriorObjective.live_settings) carry every setting the problem builder reads.

The rebuild (phoskintime.networkmodel.fit.problem.load_problem) builds the problem from the run's recorded effective settings; the fit
builds it from live_settings(args). A setting the builder reads that live_settings does not carry is recorded but
not applied to the fit (found for observable_scaling: the fit optimised the fold-change objective while the run
recorded and rebuilt the analytic scaling, and the rebuild check failed).
"""
import re
from pathlib import Path

def _keys_read(path: Path) -> set[str]:
    """Top-level settings keys read in a module (``settings.get("k"``, ``settings["k"]``, ``eff.get``/``eff[``)."""
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r'\b(?:settings|eff)(?:\.get\(|\[)"([a-z_]+)"', text))


def test_live_settings_carry_every_setting_the_builder_reads(monkeypatch):
    import phoskintime.networkmodel.run.runner as runner
    from phoskintime.networkmodel.fit.posterior_objective import live_settings

    args, _ = runner.parse_runtime_args([])
    live = live_settings(args)
    options = live.get("options", {})
    from phoskintime.networkmodel.fit import posterior_objective, problem

    # the files of the modules themselves, not a path spelled out: a path written as joined parts survived the
    # v0.7.1 reorganisation's import rewrite and pointed at files that no longer existed
    read = _keys_read(Path(problem.__file__)) | _keys_read(Path(posterior_objective.__file__))
    # optimizer_criteria: copied from the recorded settings into model_spec (write_model_spec), not read to build the
    # problem; it belongs to the JAX optimizer (PHASE_FINAL_ADD6 D: removed). observable_scaling: read only to refuse
    # rebuilding runs made with T1.3 (dropped in v0.7.0).
    missing = sorted(k for k in read - {"optimizer_criteria", "observable_scaling"} if k not in live and k not in options)
    assert missing == [], f"read by the problem builder but not carried by live_settings: {missing}"


def test_retired_flags_are_gone():
    """The command-line flags of the options removed in v0.7.0 no longer exist."""
    import pytest

    import phoskintime.networkmodel.run.runner as runner

    for flag in (["--observable-scaling", "analytic_scale"], ["--optimizer", "lbfgsb"], ["--max-iter", "5"],
                 ["--multistart-parallel", "threads"], ["--bayes-pooling", "none"], ["--profile-method", "legacy"]):
        with pytest.raises(SystemExit):
            runner.parse_runtime_args(flag)


def test_a_run_made_with_observable_scaling_is_not_rebuilt():
    import inspect

    import phoskintime.networkmodel.fit.problem as pm

    assert "removed in v0.7.0" in inspect.getsource(pm.build_problem)
