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
| `convert_times(src, times, out=None, overwrite=False)` | an MS or RNA file with positional columns `x1`, `x2`, ... written with its time columns named by the given times (`phoskintime convert-times`; KNOWN_ISSUES N37) |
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
| **the rest of the command line** | |
| `resolved_bounds(config=None, extra_args=(), mechanism=None, bounds_table=None, changed=False)` | the resolved bounds of every parameter (`phoskintime bounds show`), a DataFrame |
| `compare_runs(runs)` | AIC, AICc, BIC, their Δ and the Akaike weights of finished runs (`phoskintime compare`) |
| `analyses()` / `analyze(name, args=(), **kwargs)` | the post-run analyses / one analysis run with its options; returns its exit code (`phoskintime analyze`) |
| `exports()` / `export(name, args=(), **kwargs)` | the export formats / one export run with its options (`phoskintime export`; `webapp` has only this form) |
| `export_standards(run_dir, out, sensitivity="morris", …)` | the COMBINE archive of a run (`phoskintime export standards`) |
| `load_draws(run_dir, source="laplace", n=200, seed=0, protein=None)` | posterior draws for `simulate(draws=…)` (`simulate run --draws`) |
| `read_experiment_bundle(path)` | an experiment bundle, checked (`phoskintime simulate show`) |
| `compile_web(model, out, check=False)` | the model for the browser engine (`phoskintime simulate web`) |
| `conformance(runtimes=…)` | every runtime against the golden trajectories (`phoskintime simulate conformance`) |
| `write_synthetic_bundles(out=None)` | the synthetic fixture bundles (`phoskintime bundle create --synthetic-fixtures`) |
| `CLI_EQUIVALENTS` | every command and its function, or why it has none ([below](#the-command-line-and-its-functions)) |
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
with open("old_ms.csv", "w", encoding="utf-8") as f:       # an MS file in the layout up to v0.7.2
    f.write("GeneID,Psite,x1,x2\nA,,1.0,1.5\n")
ms = api.convert_times("old_ms.csv", [0.0, 0.5], "ms.csv")  # x1, x2 -> 0, 0.5 (time columns named by time, N37)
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
from pathlib import Path

fm = api.load_model(Path("model").resolve())
timecourse = api.simulate(fm, preset="timecourse", times=(0, 10, 60))
knockout = api.experiment_preset("knockout", fm, target="K1", times=(0, 10, 60))
api.write_experiments(knockout, "experiments.json")
result = api.simulate(fm, api.read_experiments("experiments.json"), out="knockout.pke.zip")
print(result.trajectories.head())
print(api.read_experiment_bundle("knockout.pke.zip")["manifest"]["format"])   # the experiment bundle, checked
print(api.conformance(runtimes=("roadrunner",)))                             # the runtime against the golden models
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

The bounds `phoskintime bounds show` prints, and the analyses and exports the command line runs:

<!-- api-example -->
```python
bounds = api.resolved_bounds(conf)                       # parameter, lower, upper, fixed, level, source, reason
print(bounds.head())
print(sorted(api.analyses()), sorted(api.exports()))     # the names phoskintime analyze / export take
assert api.analyze("counts", ["--kinopt-xlsx", "project/data/kinopt_results.xlsx",
                              "--tfopt-xlsx", "project/data/tfopt_results.xlsx", "--out-dir", "counts"]) == 0
fixtures = api.write_synthetic_bundles("fixtures")       # the bundles phoskintime-vis tests with
```

`compile_web(model, out)` (`simulate web`) needs Node.js; `load_draws(run_dir)` needs a run with a posterior
(`[networkmodel.posterior] method = "laplace"` or `"mcmc"`); `compare_runs(runs)` needs runs with a likelihood
(`observation_model = "log_fc_gaussian"` or `"likelihood"`; the example project fits `linear_fc_mse`); `export_standards(run_dir, out)` looks names up in UniProt
and the Gene Ontology over the network unless `uniprot=False, gene_ontology=False`. Each is compared with its command
in `tests/test_cli_equivalence.py` or `tests/test_sim.py`.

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
    assert api.export("petab", ["--run", run_dir, "--out", "run-petab-cli"]) == 0   # as phoskintime export petab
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

## The command line and its functions

Every command of the [command line](cli.md) has a function here, or a reason why it has none. The table is
`api.CLI_EQUIVALENTS`; `tests/test_cli_equivalence.py` fails when a command (visible or hidden, every analysis,
export format and `simulate` subcommand) is missing from it, and it runs each command and its function on the same
input (the synthetic example, the shipped mechanism files, the golden SBML models, a synthetic bundle run and one
synthetic fit) and compares the files written or the values printed. The comparison of `run` fits twice and runs
with `PHOSKINTIME_E2E=1`, as the other end-to-end runner tests.

| command | function | note |
|---|---|---|
| `phoskintime example` | `write_example` |  |
| `phoskintime validate` | `validate_inputs` | the command prints the report's warnings, errors and ok/INVALID |
| `phoskintime run` | `run` |  |
| `phoskintime networkmodel` | `run` | networkmodel is the former, hidden name of run |
| `phoskintime build` | `build_model` |  |
| `phoskintime mechanism check` | `check_mechanism` |  |
| `phoskintime mechanism explain` | `explain_mechanism` |  |
| `phoskintime mechanism convert` | `convert_mechanism` |  |
| `phoskintime convert-times` | `convert_times` | --grid takes the times from a list of the config's [networkmodel.timepoints] |
| `phoskintime bounds show` | `resolved_bounds` |  |
| `phoskintime compare` | `compare_runs` |  |
| `phoskintime study init` | none | the study folders' own package: phoskintime.study.init(path, network=...) writes the folder and returns its config.toml |
| `phoskintime study map` | none | the study folders' own package: phoskintime.study.map_ids(path) runs ptmweave map and returns the counts the command prints |
| `phoskintime study check` | none | the study folders' own package: phoskintime.study.check(path) returns the report the command prints (study record, validation) |
| `phoskintime study run` | none | the study folders' own package: phoskintime.study.run(path) writes the inputs and calls run; it returns the run folder |
| `phoskintime bundle create` | `make_bundle` | --synthetic-fixtures is write_synthetic_bundles |
| `phoskintime bundle verify` | `check_bundle` |  |
| `phoskintime bundle inspect` | `inspect_bundle` | the command prints the summary; the function returns it |
| `phoskintime analyze` | `analyses` | analyze --list |
| `phoskintime analyze summary` | `analyze` |  |
| `phoskintime analyze profiles` | `analyze` |  |
| `phoskintime analyze design` | `analyze` |  |
| `phoskintime analyze insights` | `analyze` |  |
| `phoskintime analyze temporal` | `analyze` |  |
| `phoskintime analyze ensemble` | `analyze` |  |
| `phoskintime analyze kinopt-ensemble` | `analyze` |  |
| `phoskintime analyze counts` | `analyze` |  |
| `phoskintime analyze similarity` | `analyze` |  |
| `phoskintime analyze kinopt-tables` | `analyze` |  |
| `phoskintime analyze subnetworks` | `analyze` |  |
| `phoskintime analyze accumulators` | `analyze` |  |
| `phoskintime export` | `exports` | export --list |
| `phoskintime export sbml` | `export_sbml` |  |
| `phoskintime export petab` | `export_petab` |  |
| `phoskintime export standards` | `export_standards` |  |
| `phoskintime export webapp` | `export` | the web app export is a command only: export('webapp', [...]) |
| `phoskintime simulate run` | `simulate` | --draws is load_draws, --write-spec is write_experiments |
| `phoskintime simulate show` | `read_experiment_bundle` |  |
| `phoskintime simulate web` | `compile_web` |  |
| `phoskintime simulate conformance` | `conformance` |  |
| `phoskintime app` | none | starts a local web server (127.0.0.1) and a browser and serves until stopped: a program, not a function. What it shows is here: load_model and simulate (the Explorer's experiments), export('webapp', ...) (the web app). |
| `phoskintime prep` | none | the owner's preprocessing script: importing phoskintime.processing.cleanup changes the working directory, reads the raw files in the git-ignored processing/raw/, queries MyGene.info over the network and moves input1-4 into data/. It has fixed paths and no inputs of a caller's own. |
| `phoskintime clean` | none | deletes Python and Numba caches and build artifacts of the repository checkout (developer housekeeping, not part of a model's workflow); phoskintime.config.cli.clean_targets(root) lists what it would remove. |

`analyze` and `export` take the same options as the command line (`phoskintime analyze <name> --help`); the
registries behind them are `phoskintime.networkmodel.analysis.ANALYSES` and `phoskintime.networkmodel.exchange.EXPORTS`.

The model itself (data loading, the network, the mechanism file and SBML model, the objective, the fit engines,
profiles, posterior) is documented in the [API Reference](../reference.md) and on the
[Global Network Model](global/README.md) page.

## What stays put

These names are the **stable surface**. Other projects import them (a project kit, the viewer), so within a minor
series they keep their module and their parameters; new optional parameters may be added.

| module | names |
|---|---|
| `phoskintime.networkmodel.run.api` | `validate_inputs`, `problem`, `run`, `load_problem`, `read_results`, `simulate`, `load_model`, `experiment_preset`, `read_experiments`, `write_experiments`, `make_bundle`, `check_bundle`, `bundle_path`, `read_bundle`, `inspect_bundle`, `parameter_provenance`, `bundle_contract`, `load_mechanism`, `check_mechanism`, `explain_mechanism`, `convert_mechanism`, `convert_times`, `parameter_table`, `presets`, `skeleton_presets`, `build_model`, `read_parameter_values`, `model_parameters`, `export_sbml`, `export_petab`, `theta_v07_names`, `remap_theta`, `write_example`, `default_config`, `load_config`, `MechanismCheck`, `ValidationReport`, `resolved_bounds`, `compare_runs`, `analyses`, `analyze`, `exports`, `export`, `export_standards`, `load_draws`, `read_experiment_bundle`, `compile_web`, `conformance`, `write_synthetic_bundles`, `CLI_EQUIVALENTS`, `CliEquivalent` |
| `phoskintime.networkmodel.run.example` | `config_text` (fills a config template), `write_example_project`, `write_inputs` |
| `phoskintime.config_loader` | `shipped_file`, `load_config_toml`, `PhosKinConfig`, `find_config`, `load`, `project_info`, `check_retired_keys`, `INITIAL_CONDITION_POLICIES` |

Each module's `__all__` lists them, and `tests/test_stable_api.py` fails if one moves or loses a parameter. **A name
that moves keeps an alias at its old path that raises a `DeprecationWarning`, for one minor release**, before the
old path goes.

v0.7.1 is the exception this rule was written after: it moved `phoskintime.networkmodel.api` to
`phoskintime.networkmodel.run.api` and `phoskintime.networkmodel.example` to `phoskintime.networkmodel.run.example`
with no alias. Import the new paths.

## What phoskintime-models needs

phoskintime-models (the project kit and model registry) should use PhosKinTime only through this module and the
files it writes. This section lists that interface: what the kit calls, which format
versions it reads, what it pins, and what PhosKinTime does not give it yet. There is no checkout of phoskintime-models
here; the list follows the kit's proposal (models without data and value provenance, owner decisions Q6 and Q7) and
this module.

### The functions it calls

| step of the kit | functions |
|---|---|
| a new project | `write_example`, `default_config`, `load_config`, `validate_inputs` |
| the model's mechanism | `load_mechanism`, `check_mechanism` (`MechanismCheck`), `explain_mechanism`, `parameter_table`, `presets`, `skeleton_presets`; `convert_mechanism` for a file of format 1 |
| a design (a model without data) | `build_model` (with `draw_from_prior` and `seed` for a prior draw), `model_parameters`, `read_parameter_values`, `parameter_provenance` |
| a fitted model | `run`, `read_results`, `resolved_bounds`, `compare_runs`, `load_draws` |
| registration | `make_bundle`, `check_bundle`, `bundle_path`, `read_bundle`, `inspect_bundle`, `bundle_contract`, `parameter_provenance` |
| exchange | `export_sbml`, `export_petab`, `export_standards`, `export("webapp", ...)` |
| a model's card and its experiments | `simulate`, `experiment_preset`, `read_experiments`, `write_experiments`, `read_experiment_bundle` |
| older registrations | `theta_v07_names`, `remap_theta` (the θ of v0.7.x bundles) |
| the kit's own tests | `write_synthetic_bundles` (the fixture bundles), `CLI_EQUIVALENTS` (when the kit offers a command for one) |

All of them are on the stable surface above, pinned by `tests/test_stable_api.py`.

### Versions

| what | version | where it is defined |
|---|---|---|
| PhosKinTime | 0.7.1 released; this branch's changes are listed for 0.7.2 in the changelog | `phoskintime.__version__`, `pyproject.toml` |
| run bundle, written | 1.3 (shipped forms, no State series); 1.4 (generated forms or State series) | `phoskintime.common.bundle.contract`: `BUNDLE_SCHEMA`, `LATEST_SCHEMA` |
| run bundle, checked | 1.0, 1.1, 1.2, 1.3, 1.4 | `SUPPORTED_SCHEMAS`; the published contracts in `contracts/phoskintime/<version>/` |
| value provenance | the table `parameter_provenance` and the manifest's `value_provenance` counts, since bundle 1.3 | [Run bundle](bundle.md) |
| a model without data | `phoskintime.unfitted/1` (its `manifest.json`: `fitted: false`, `observations: 0`) | `model.unfitted.MANIFEST_FORMAT` |
| mechanism file | `phoskintime-mechanism/2`; format 1 is no longer read, `convert_mechanism` rewrites it | `model.mechanism.FORMAT`, `FORMAT_1` |
| experiment spec / experiment bundle | `phoskintime.experiment/1` / `phoskintime.experiment_bundle/1` | `sim.experiments.SPEC_FORMAT`, `sim.bundle.FORMAT` |

### What to pin

- `phoskintime ==0.7.1` until the release with the mechanism-v2 changes (bundle 1.3 and 1.4, value provenance,
  `build_model`, the functions of this page) is tagged; then `~=` that release. Within a minor series the stable
  surface keeps its names and parameters.
- The bundle schemas the registry accepts: check each bundle's `schema_version` against its own list, not against
  "the newest", since a minor release can add a schema (1.4 came with generated forms).
- The mechanism format string `phoskintime-mechanism/2`: refuse other formats with the message `check_mechanism`
  gives.

### What is missing in PhosKinTime

Each line is written as an issue for this repository.

- **The sha256 that `source_bundle_sha256` names is not defined.** A `from_run` value cites its source bundle by a
  sha256, but neither the bundle page nor `model.provenance` says of what: the `.pkt.zip` file, `manifest.json`, or
  the files' sha256s behind `bundle_id`. A registry cannot check it. Define it, and give `api.bundle_sha256(path)`.
- **No supported-versions function.** `SUPPORTED_SCHEMAS`, `BUNDLE_SCHEMA`, `LATEST_SCHEMA` and the mechanism
  `FORMAT` are module constants outside `run.api`. Give `api.versions()` (package, bundle schemas written and
  checked, mechanism, unfitted, experiment formats) so a kit does not import internals.
- **Registration rules are the kit's to write.** The bundle's `value_provenance` counts are there, but there is no
  check such as `check_bundle(path, public=True)` that fails on `placeholder > 0`. Decide whether this check belongs
  in PhosKinTime (one rule for every registry) or in the kit.
- **`literature` references are checked for syntax only.** A DOI or PMID in `parameter_provenance` is not resolved.
  The verified-reference set of the code (`docs/references.toml`) is for docstrings, not for parameter values.
- **The webapp export has no function of its own.** `export("webapp", args)` passes command-line arguments; a
  typed `export_webapp(run_dir, out, ...)` would match `export_sbml` and `export_petab`.
- **`run` starts a subprocess.** A kit that runs a fit gets a run folder, not Python objects; progress and errors
  come back as the subprocess's exit code and log.
- **sbmlsim-core has no DOI.** A registry card that cites the simulator cannot cite it by DOI. (`exchange.credits`
  names one version of it, the pinned one, in `TOOLS` and `REFERENCES`.)
