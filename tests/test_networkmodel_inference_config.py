from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

from phoskintime.config_loader import load_config_toml
import phoskintime.networkmodel.run.config as config
import phoskintime.networkmodel.run.runner as runner

REPO_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_KEYS_TOML = REPO_ROOT / "tests" / "fixtures" / "networkmodel_inference_keys.toml"


def test_loader_reads_inference_keys_from_given_toml():
    """load_config_toml reads the inference keys from the [networkmodel] table of the given TOML file."""
    cfg = load_config_toml(str(INFERENCE_KEYS_TOML))

    assert cfg.n_starts == 1
    assert cfg.profile_likelihood is False
    assert cfg.sections["posterior"] == {"method": "laplace", "laplace_draws": 30}
    assert cfg.sections["mcmc"]["chains"] == 2  # defaults filled in


def test_networkmodel_config_module_reads_inference_keys_from_given_toml(tmp_path):
    """phoskintime.networkmodel.run.config exposes the inference keys of the TOML named by PHOSKINTIME_NETWORKMODEL_CONFIG.

    The module reads its TOML at import time, so it is imported in a fresh subprocess
    (cwd = tmp_path) to keep the module already imported by this test session untouched.
    """
    probe = (
        "import json, phoskintime.networkmodel.run.config as c; print(json.dumps({k: getattr(c, k) for k in ("
        "'N_STARTS', 'PROFILE_LIKELIHOOD', 'POSTERIOR_METHOD', 'SENSITIVITY_ANALYSIS')}))"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), PHOSKINTIME_NETWORKMODEL_CONFIG=str(INFERENCE_KEYS_TOML))
    out = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=True).stdout
    values = json.loads(out.strip().splitlines()[-1])

    assert values["N_STARTS"] == 1
    assert values["PROFILE_LIKELIHOOD"] is False
    assert values["POSTERIOR_METHOD"] == "laplace"
    assert values["SENSITIVITY_ANALYSIS"] is False


def test_legacy_networkmodel_config_fields_are_not_exported():
    cfg = load_config_toml("configs/config.toml")

    for field in (
            "population_size",
            "use_custom_solver",
            "study_name",
            "sampler",
            "pruner",
            "n_trials",
            "refine",
            "num_refine",
    ):
        assert not hasattr(cfg, field)

    for constant in (
            "POPULATION_SIZE",
            "USE_CUSTOM_SOLVER",
            "STUDY_NAME",
            "SAMPLER",
            "PRUNER",
            "N_TRIALS",
            "REFINE",
            "NUM_REFINE",
    ):
        assert not hasattr(config, constant)


def test_runner_fits_profiles_and_samples_in_sbmlsim():
    """PHASE_FINAL_ADD4/ADD6: the runner's fit, profiles and posterior are the sbmlsim modules; nothing of the former
    JAX engine is imported."""
    source = inspect.getsource(runner)

    assert "_run_fit_sbmlsim" in source and "profiles_sbmlsim" in source and "posterior_sbmlsim" in source
    for gone in ("BayesianInference", "run_multistart", "run_profile_likelihood_standalone_processes",
                 "configure_jax_parallelism", "bayes_run", "OptimizationProblem", "JaxoptResult"):
        assert gone not in source, gone
    assert "parser.add_argument(\"--pop\"" not in source
    assert "parser.add_argument(\"--refine\"" not in source


