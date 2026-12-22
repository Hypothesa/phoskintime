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
                                         "simulate", "validate_inputs", "write_example",
                                         # the interface of a project kit (phoskintime-models)
                                         "MechanismCheck", "build_model", "bundle_contract", "check_mechanism",
                                         "convert_mechanism", "convert_times", "experiment_preset", "explain_mechanism",
                                         "export_petab", "export_sbml", "inspect_bundle", "load_mechanism",
                                         "load_model", "load_problem", "model_parameters", "parameter_provenance",
                                         "parameter_table", "presets", "read_bundle", "read_experiments",
                                         "read_parameter_values", "remap_theta", "skeleton_presets",
                                         "theta_v07_names", "write_experiments",
                                         # the rest of the command line (CLI_EQUIVALENTS, tests/test_cli_equivalence.py)
                                         "CLI_EQUIVALENTS", "CliEquivalent", "analyses", "analyze", "compare_runs",
                                         "compile_web", "conformance", "export", "export_standards", "exports",
                                         "load_draws", "read_experiment_bundle", "resolved_bounds",
                                         "write_synthetic_bundles"],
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
    ("phoskintime.networkmodel.run.api", "problem"): ["config", "extra_args", "work_dir"],
    ("phoskintime.networkmodel.run.api", "simulate"): ["model", "experiments", "preset", "draws", "out"],
    ("phoskintime.networkmodel.run.api", "load_config"): ["path"],
    ("phoskintime.networkmodel.run.api", "load_mechanism"): ["path"],
    ("phoskintime.networkmodel.run.api", "check_mechanism"): ["path"],
    ("phoskintime.networkmodel.run.api", "explain_mechanism"): ["path"],
    ("phoskintime.networkmodel.run.api", "convert_mechanism"): ["src", "out", "overwrite"],
    ("phoskintime.networkmodel.run.api", "convert_times"): ["src", "times", "out", "overwrite"],
    ("phoskintime.networkmodel.run.api", "parameter_table"): ["mechanism", "kinase_edges", "tf_edges"],
    ("phoskintime.networkmodel.run.api", "presets"): [],
    ("phoskintime.networkmodel.run.api", "skeleton_presets"): [],
    ("phoskintime.networkmodel.run.api", "read_parameter_values"): ["path"],
    ("phoskintime.networkmodel.run.api", "build_model"): ["mechanism", "kinase_edges", "tf_edges", "parameters",
                                                          "provenance", "kinase_source", "tf_source",
                                                          "initial_state", "draw_from_prior", "seed", "priors",
                                                          "out"],
    ("phoskintime.networkmodel.run.api", "model_parameters"): ["model"],
    ("phoskintime.networkmodel.run.api", "load_problem"): ["run_dir"],
    ("phoskintime.networkmodel.run.api", "load_model"): ["source"],
    ("phoskintime.networkmodel.run.api", "experiment_preset"): ["name", "model"],
    ("phoskintime.networkmodel.run.api", "read_experiments"): ["path"],
    ("phoskintime.networkmodel.run.api", "write_experiments"): ["experiments", "path"],
    ("phoskintime.networkmodel.run.api", "export_sbml"): ["source", "out", "theta", "overwrite"],
    ("phoskintime.networkmodel.run.api", "export_petab"): ["source", "out", "theta", "overwrite", "log_parameters"],
    ("phoskintime.networkmodel.run.api", "bundle_contract"): ["version"],
    ("phoskintime.networkmodel.run.api", "read_bundle"): ["path"],
    ("phoskintime.networkmodel.run.api", "inspect_bundle"): ["path"],
    ("phoskintime.networkmodel.run.api", "parameter_provenance"): ["source"],
    ("phoskintime.networkmodel.run.api", "theta_v07_names"): ["proteins", "sites", "kinases", "lambdas"],
    ("phoskintime.networkmodel.run.api", "remap_theta"): ["theta", "old_names", "new_names", "fill"],
    ("phoskintime.networkmodel.run.api", "resolved_bounds"): ["config", "extra_args", "mechanism", "bounds_table",
                                                              "changed"],
    ("phoskintime.networkmodel.run.api", "compare_runs"): ["runs"],
    ("phoskintime.networkmodel.run.api", "write_synthetic_bundles"): ["out"],
    ("phoskintime.networkmodel.run.api", "analyses"): [],
    ("phoskintime.networkmodel.run.api", "analyze"): ["name", "args"],
    ("phoskintime.networkmodel.run.api", "exports"): [],
    ("phoskintime.networkmodel.run.api", "export"): ["name", "args"],
    ("phoskintime.networkmodel.run.api", "export_standards"): ["run_dir", "out", "sensitivity", "sensitivity_n",
                                                               "petab", "overwrite", "uniprot", "gene_ontology"],
    ("phoskintime.networkmodel.run.api", "load_draws"): ["run_dir", "source", "n", "seed", "protein"],
    ("phoskintime.networkmodel.run.api", "read_experiment_bundle"): ["path"],
    ("phoskintime.networkmodel.run.api", "compile_web"): ["model", "out", "check"],
    ("phoskintime.networkmodel.run.api", "conformance"): ["runtimes"],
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
