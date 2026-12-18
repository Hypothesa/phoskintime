"""The import surface other projects build on: a name listed here may not move or disappear without an alias.

A project kit (phoskintime-models) and the viewer (phoskintime-vis) import these. v0.7.1 moved
``phoskintime.networkmodel.api`` to ``phoskintime.networkmodel.run.api`` with no alias, which broke them; from now
on a moved name keeps an alias that warns (DeprecationWarning) for one minor release. If this test fails, either
restore the name or add the alias, and say so in the CHANGELOG.
"""
import importlib
import inspect

import pytest

STABLE = {
    "phoskintime.networkmodel.run.api": ["ValidationReport", "bundle_path", "check_bundle", "default_config",
                                         "load_config", "make_bundle", "problem", "read_results", "run",
                                         "simulate", "validate_inputs", "write_example"],
    "phoskintime.networkmodel.run.example": ["config_text", "write_example_project", "write_inputs"],
    "phoskintime.config_loader": ["INITIAL_CONDITION_POLICIES", "PhosKinConfig", "check_retired_keys",
                                  "find_config", "load", "load_config_toml", "project_info", "shipped_file"],
}

#: The parameters a caller passes today; adding an optional one is fine, removing or renaming one is not.
SIGNATURES = {
    ("phoskintime.networkmodel.run.api", "run"): ["config", "output_dir", "extra_args", "log"],
    ("phoskintime.networkmodel.run.api", "validate_inputs"): ["config", "extra_args"],
    ("phoskintime.networkmodel.run.api", "make_bundle"): ["run_dir", "out", "zip", "max_input_mb"],
    ("phoskintime.networkmodel.run.api", "check_bundle"): ["path"],
    ("phoskintime.networkmodel.run.api", "read_results"): ["run_dir"],
    ("phoskintime.networkmodel.run.api", "bundle_path"): ["run_dir"],
    ("phoskintime.networkmodel.run.api", "write_example"): ["folder"],
    ("phoskintime.networkmodel.run.example", "config_text"): ["template", "settings"],
    ("phoskintime.config_loader", "shipped_file"): ["name"],
}


@pytest.mark.parametrize("module", sorted(STABLE))
def test_the_stable_names_are_where_they_were(module):
    mod = importlib.import_module(module)
    for name in STABLE[module]:
        assert hasattr(mod, name), f"{module}.{name} moved or disappeared: restore it or alias it"
    assert sorted(mod.__all__) == sorted(STABLE[module]), "__all__ and the pinned list differ"


@pytest.mark.parametrize("where", sorted(SIGNATURES), ids=lambda w: f"{w[0].rsplit('.', 1)[1]}.{w[1]}")
def test_the_stable_parameters_are_still_accepted(where):
    module, name = where
    params = inspect.signature(getattr(importlib.import_module(module), name)).parameters
    for p in SIGNATURES[where]:
        assert p in params, f"{module}.{name} no longer takes {p!r}"
