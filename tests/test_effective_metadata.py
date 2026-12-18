"""META: metadata.json records the effective settings used by the run, not the requested config values."""
import json
from types import SimpleNamespace

import numpy as np


def test_networkmodel_effective_settings_written(tmp_path):
    from phoskintime.common.results import write_metadata
    from phoskintime.networkmodel.run.runner import _record_effective_settings

    write_metadata(tmp_path, workflow="test", extra={"effective_settings": {"cores": 80, "model": "distributive"}})
    args = SimpleNamespace(output_dir=str(tmp_path), lambda_protein=1.0, lambda_rna=1.0, lambda_phospho=1.0,
                           lambda_prior=0.1, seed=42, model_code=0)
    slices = {"A_i": slice(0, 2), "c_k": slice(2, 3)}
    xl, xu = np.array([-1.0, -2.0, -3.0]), np.array([1.0, 2.0, 3.0])
    _record_effective_settings(args, {"A_i": (0.1, 2.0), "c_k": (0.01, 5.0)}, slices, xl, xu,
                               {"protein": "uniform", "rna": "uniform"})
    eff = json.loads((tmp_path / "metadata.json").read_text())["effective_settings"]
    # Values are checked against the real config.toml in a clean process (tests/test_solver_config_single.py);
    # here other tests may have imported phoskintime.networkmodel.run.config with a fixture config.
    for key in ("solver_fit", "solver_export_observation_times", "solver_steady_state"):
        assert set(eff[key]) == {"solver", "rtol", "atol", "max_steps"}
    assert set(eff["time_points"]) == {"protein", "rna", "phospho"} and "baseline_times" in eff
    assert eff["bounds"]["A_i"] == {"raw_lower_min": -2.0, "raw_upper_max": 2.0, "physical_lower": 0.1,
                                    "physical_upper": 2.0}
    assert eff["weighting"] == {"protein": "uniform", "rna": "uniform"}
    assert eff["seeds"]["seed"] == 42 and "kinase_drive" in eff and "scaling_method" in eff
    assert "weighted mean squared error" in eff["loss_function"]
    assert eff["cores"] == 80 and eff["model"] == "distributive"  # existing block is merged, not replaced


