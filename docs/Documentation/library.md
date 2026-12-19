# Library (`phoskintime.networkmodel.run.api`)

The third way to use PhosKinTime, next to the [command line](cli.md) and the [app](app.md). Every function works on
files: a `config.toml`, a mechanism file, a run folder or a bundle. Nothing here changes the model or its numbers;
each function wraps the one the command line uses, and a run is the same `python -m phoskintime.networkmodel.run.runner`
the command line starts.

This one module is also the interface of a project kit or model registry built on PhosKinTime (phoskintime-models):
mechanism files, models without data, problems and fits, simulation, SBML and PEtab exports, bundles and the θ of
v0.7.x runs. None of it needs `data/`.

```python
from phoskintime.networkmodel.run import api

if __name__ == "__main__":  # needed: a run starts worker processes that import your script
    conf = api.write_example("my-project")       # a synthetic example project; or your own config.toml
    report = api.validate_inputs(conf)            # what a run would read, checked without fitting
    assert report.ok, report.errors

    run_dir = api.run(conf, log="run.log")        # one network-model run (a subprocess); returns the run folder
    tables = api.read_results(run_dir)            # the run's tables as pandas DataFrames
    print(tables["parameters"].query("sample_id == 'best'")[["name", "value", "identifiability_label"]])
    print(tables["missing"])                      # tables the run does not have, with the reason

    bundle = api.bundle_path(run_dir)             # <run>/<run name>.pkt.zip, written by the run
    check = api.check_bundle(bundle)              # the bundle against its contract
```

## The functions

| function | returns |
|---|---|
| **mechanism files** | |
| `load_mechanism(path)` | the validated `Mechanism`; `MechanismError` with `file:line:` otherwise |
| `check_mechanism(path)` | `MechanismCheck(ok, mechanism, findings)` with `.errors` and `.warnings`, as `phoskintime mechanism check` |
| `explain_mechanism(path)` | the text of `phoskintime mechanism explain` |
| `convert_mechanism(src, out=None, overwrite=False)` | the format-2 file written from a format-1 file (`phoskintime mechanism convert`) |
| `parameter_table(mechanism, kinase_edges=None, tf_edges=None)` | one row per group (`group`, `per`, `sbml`, `unit`, `tags`, `label`, `where`, `parameterisation`, `interval`); with a network one row per parameter, with `parameter` and `sbml_id` |
| `presets()` / `skeleton_presets()` | name → file of the four shipped families / of the skeleton presets (`mrna_protein`) |
| **models without data** | |
| `read_parameter_values(path)` | `(values, provenance)` of a `--parameters` file |
| `build_model(mechanism, kinase_edges, tf_edges=None, parameters=…, provenance=…, draw_from_prior=False, seed=None, priors=None, out=None, …)` | the model (`Unfitted`), as `phoskintime build`; with `out` also written there |
| `model_parameters(model)` | its parameters with value, unit, SBML id and provenance (`parameters.tsv`) |
| **problems and fits** | |
| `validate_inputs(config=None, extra_args=())` | `ValidationReport(ok, errors, warnings, counts)`: input files, the KinOpt/TFOpt file contract, time columns and the network build of a run, without fitting |
| `problem(config=None, extra_args=(), work_dir=None)` | the estimation problem a run fits (`Problem`), built in this process |
| `run(config=None, output_dir=None, extra_args=(), log=None)` | the run folder (the fit); raises `subprocess.CalledProcessError` if the run fails |
| `load_problem(run_dir)` | a finished run's problem, rebuilt from `model_spec/` (with `theta_hat`) |
| `read_results(run_dir)` | the tables of the [run bundle](bundle.md) as DataFrames, plus `missing` and `conditions` |
| **simulation and experiments** | |
| `load_model(source)` | a run folder, bundle, COMBINE archive, SBML file or model folder, ready to simulate |
| `simulate(model, experiments=None, preset=…, draws=…, out=…)` | [in-silico experiments](experiments.md) |
| `experiment_preset(name, model, **options)` | the experiments of a preset (`timecourse`, `d5`, `knockout`, `inhibit`, `knockdown`, `dose_response`, `pulse`) |
| `read_experiments(path)` / `write_experiments(experiments, path)` | an experiment file (`phoskintime.experiment/1`) |
| **exports** | |
| `export_sbml(source, out, theta=None, overwrite=False)` | the SBML Level 3 file of a run folder (at θ̂) or a problem (at `theta`) |
| `export_petab(source, out, theta=None, overwrite=False, log_parameters=False)` | the PEtab v1 problem of a run folder or a problem, one PEtab condition per experimental condition; returns `phoskintime_reference.json` |
| **bundles** | |
| `make_bundle(run_dir, out=None, zip=False, max_input_mb=50)` / `check_bundle(path)` / `bundle_path(run_dir)` | the run bundle of a run or a model without data (`phoskintime.common.bundle`) |
| `read_bundle(path)` | `manifest`, `schema`, `tables` (DataFrames) and `arrays` of a bundle |
| `inspect_bundle(path)` | the summary `phoskintime bundle inspect` prints, as a dict (with `fitted` and `value_provenance`) |
| `parameter_provenance(source)` | where every value comes from (the table `parameter_provenance`), from a bundle or a model/run folder |
| `bundle_contract(version=None)` | the contract of a schema (1.0–1.4; default 1.3, which `make_bundle` writes unless the model has generated forms: 1.4) |
| **θ of v0.7.x** | |
| `theta_v07_names(proteins, sites, kinases, lambdas=())` | the names of a v0.7.x θ in its order |
| `remap_theta(theta, old_names, new_names, fill=None)` | `Mapped(theta, dropped, missing)`: an old θ (or a stack) moved to today's order by name |
| **other** | |
| `write_example(folder, n_starts=4, cores=None)` | the example project's config.toml |
| `load_config(path=None)` / `default_config()` | the `[networkmodel]` table of a config.toml / PhosKinTime's own config.toml |

Every function has its full docstring (arguments, return value, errors) in the [API Reference](../reference.md).

## Examples

The examples below run in an empty folder, in order (they share their variables), and
`tests/test_api_examples.py` runs every one of them (the run example on its own). The first writes the inputs the others read: the synthetic
example's network and the distributive preset with a prescribed kinase drive.

<!-- api-example -->
```python
from pathlib import Path

import pandas as pd

from phoskintime.networkmodel.run import api

pd.DataFrame({"protein": ["A", "A", "A", "B", "B", "K1"], "psite": ["S_1", "S_2", "S_2", "Y_4", "Y_4", "T_3"],
              "kinase": ["K1", "K1", "K2", "K1", "K2", "K2"], "alpha": 1.0}).to_csv("kin.csv", index=False)
pd.DataFrame({"tf": ["T1", "T1", "T2", "T3", "A"], "target": ["A", "B", "A", "K1", "B"],
              "alpha": 1.0}).to_csv("tf.csv", index=False)
Path("drive.toml").write_text(api.presets()["distributive"].read_text() + '''
[[inputs]]
id = "kinase_drive"
kind = "expr"
value = "1 + 2 * exp(-0.1 * t)"
grid = [0, 5, 10, 30, 60]
source = "user"
''')
Path("values.toml").write_text('provenance = "estimate"\n[values]\n'
                               'A_i = 0.1\nB_i = 0.1\nC_i = 0.1\nD_i = 0.05\nE_i = 0.2\n'
                               'c_k = 0.5\ntf_scale = 1.0\nDp_i = 0.05\n')
```

### Mechanism files

`old.toml` stands for a format-1 file of your own (as v0.7.1 wrote them).

<!-- api-example -->
```python
mech = api.load_mechanism("drive.toml")
check = api.check_mechanism("drive.toml")
assert check.ok, [str(f) for f in check.errors]
print(api.explain_mechanism("drive.toml")[:400])

groups = api.parameter_table("drive.toml")                 # one row per group: per, unit, tags, ...
params = api.parameter_table("drive.toml", "kin.csv", "tf.csv")  # one row per parameter of this network
print(params[["parameter", "group", "unit", "sbml_id"]].head())

new = api.convert_mechanism("old.toml", "new.toml")        # format 1 -> 2, comments kept
print(sorted(api.presets()), sorted(api.skeleton_presets()))
```

### A model without data

As `phoskintime build`: a mechanism file with a prescribed kinase drive, the network with its edge weights, and a
value with its provenance for every parameter group. `draw_from_prior` draws the groups without a value from their
prior (label `prior_draw`, with the seed).

<!-- api-example -->
```python
values, provenance = api.read_parameter_values("values.toml")
model = api.build_model("drive.toml", "kin.csv", "tf.csv", parameters=values, provenance=provenance,
                        kinase_source="uniform", tf_source="uniform", out="model")
print(api.model_parameters(model)[["parameter", "value", "unit", "provenance"]].head())

partial = {g: v for g, v in values.items() if g != "A_i"}
drawn = api.build_model("drive.toml", "kin.csv", "tf.csv", parameters=partial, provenance=provenance,
                        draw_from_prior=True, seed=7, out="drawn")
assert drawn.manifest["parameters"]["draw"]["seed"] == 7

bundle = api.make_bundle("model")                          # schema 1.3: fitted false, no observations
summary = api.inspect_bundle(bundle)
assert summary["fitted"] is False and summary["observations"] == 0
print(summary["value_provenance"])                         # counts per label
print(api.parameter_provenance(bundle).head())             # one row per parameter
tables = api.read_bundle(bundle)["tables"]                 # the bundle's tables as DataFrames
contract = api.bundle_contract(summary["schema"])
```

See [Mechanism files](mechanisms.md#a-model-without-data). Data are needed only for the fit and what follows it.

### Simulation and experiments

<!-- api-example -->
```python
fm = api.load_model("model")
timecourse = api.simulate(fm, preset="timecourse", times=(0, 10, 60))
knockout = api.experiment_preset("knockout", fm, target="K1", times=(0, 10, 60))
api.write_experiments(knockout, "experiments.json")
result = api.simulate(fm, api.read_experiments("experiments.json"))
print(result.trajectories.head())
```

### A problem and its exports

`problem` builds what a run fits, in this process. Its SBML model and PEtab problem are written at θ (default: the
start θ); a problem with several experimental conditions (the `conditions` input of the
[configuration](configuration.md#inputs)) is written as one PEtab condition each. A finished run folder is exported
the same way, at its θ̂ (`api.export_petab(run_dir, "petab")`).

<!-- api-example -->
```python
conf = api.write_example("project", n_starts=2, cores=1)
prob = api.problem(conf, work_dir="work")
print(prob.parameter_names[:3], prob.value(prob.theta_start))
xml = api.export_sbml(prob, "sbml")
reference = api.export_petab(prob, "petab")
print(xml, reference["n_measurements"])
```

The model layer reads its settings (model family, solver tolerances) from the first config.toml a process uses
(see `problem`); build problems of different projects in separate processes.

### A run and its folder

A fit runs as a subprocess, as `phoskintime run` does (the synthetic project takes about two minutes). Its folder is
read, rebuilt and exported without fitting again.

<!-- api-example: run -->
```python
from phoskintime.networkmodel.run import api

if __name__ == "__main__":  # needed: a run starts worker processes that import your script
    conf = api.write_example("fit-project", n_starts=2, cores=1)
    assert api.validate_inputs(conf).ok
    run_dir = api.run(conf, log="run.log")
    tables = api.read_results(run_dir)
    fitted = api.load_problem(run_dir)                 # the run's problem, with theta_hat
    xml = api.export_sbml(run_dir, "run-sbml")         # at θ̂
    reference = api.export_petab(run_dir, "run-petab")
    assert api.check_bundle(api.bundle_path(run_dir)).ok
    print(api.load_config(conf)["output_dir"], api.default_config())
```

### The θ of a v0.7.x run

v0.7.x read θ by position, in one fixed order of eight groups; today θ follows the model's parameter table. An old θ
is moved by name; a group the new model lacks is dropped (here `tf_scale`, as in a file that does not declare it).

<!-- api-example -->
```python
old_names = api.theta_v07_names(["A"], [["S_1"]], ["K1"])
old_theta = [0.1, 0.1, 0.1, 0.05, 0.2, 0.5, 1.0, 0.05]
mapped = api.remap_theta(old_theta, old_names, [n for n in old_names if n != "tf_scale"])
assert mapped.dropped == ("tf_scale",) and len(mapped.theta) == 7
```

The post-run analyses and exports are importable too: `phoskintime.networkmodel.analysis.ANALYSES` and
`run_analysis(name, argv)`, `phoskintime.networkmodel.exchange.EXPORTS` and `run_export(name, argv)` (the same as
`phoskintime analyze` / `export`).

The model itself (data loading, the network, the mechanism file and SBML model, the objective, the fit engines,
profiles, posterior) is documented in the [API Reference](../reference.md) and on the
[Global Network Model](global/README.md) page.

## What stays put

These names are the **stable surface**. Other projects import them (a project kit, the viewer), so within a minor
series they keep their module and their parameters; new optional parameters may be added.

| module | names |
|---|---|
| `phoskintime.networkmodel.run.api` | `validate_inputs`, `problem`, `run`, `load_problem`, `read_results`, `simulate`, `load_model`, `experiment_preset`, `read_experiments`, `write_experiments`, `make_bundle`, `check_bundle`, `bundle_path`, `read_bundle`, `inspect_bundle`, `parameter_provenance`, `bundle_contract`, `load_mechanism`, `check_mechanism`, `explain_mechanism`, `convert_mechanism`, `parameter_table`, `presets`, `skeleton_presets`, `build_model`, `read_parameter_values`, `model_parameters`, `export_sbml`, `export_petab`, `theta_v07_names`, `remap_theta`, `write_example`, `default_config`, `load_config`, `MechanismCheck`, `ValidationReport` |
| `phoskintime.networkmodel.run.example` | `config_text` (fills a config template), `write_example_project`, `write_inputs` |
| `phoskintime.config_loader` | `shipped_file`, `load_config_toml`, `PhosKinConfig`, `find_config`, `load`, `project_info`, `check_retired_keys`, `INITIAL_CONDITION_POLICIES` |

Each module's `__all__` lists them, and `tests/test_stable_api.py` fails if one moves or loses a parameter. **A name
that moves keeps an alias at its old path that raises a `DeprecationWarning`, for one minor release**, before the
old path goes.

v0.7.1 is the exception this rule was written after: it moved `phoskintime.networkmodel.api` to
`phoskintime.networkmodel.run.api` and `phoskintime.networkmodel.example` to `phoskintime.networkmodel.run.example`
with no alias. Import the new paths.
