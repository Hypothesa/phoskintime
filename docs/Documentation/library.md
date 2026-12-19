# Library (`phoskintime.networkmodel.run.api`)

The third way to use PhosKinTime, next to the [command line](cli.md) and the [app](app.md). Every function works on
files: a `config.toml` and a run folder. Nothing here changes the model or its numbers; a run is the same
`python -m phoskintime.networkmodel.run.runner` the command line starts.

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
    check = api.check_bundle(bundle)              # the bundle against contracts/phoskintime/1.3
```

| function | returns |
|---|---|
| `load_config(path=None)` | the `[networkmodel]` table of a config.toml (default: the repository's `configs/config.toml`) |
| `validate_inputs(config=None, extra_args=())` | `ValidationReport(ok, errors, warnings, counts)`: input files, the KinOpt/TFOpt file contract, time columns and the network build of a run (`phoskintime.networkmodel.fit.posterior_objective.build_run_system`), without fitting |
| `run(config=None, output_dir=None, extra_args=(), log=None)` | the run folder; raises `subprocess.CalledProcessError` if the run fails |
| `read_results(run_dir)` | the tables of the [run bundle](bundle.md) (`trajectories`, `parameters`, `state_index`, `metrics`, `multistart`, `profile_likelihood`, `kinase_activity`, `matrix_labels`) as DataFrames, plus `missing` |
| `make_bundle(run_dir, out=None, zip=False, max_input_mb=50)` / `check_bundle(path)` / `bundle_path(run_dir)` | the run bundle (`phoskintime.common.bundle`) |
| `write_example(folder, n_starts=4, cores=None)` | the example project's config.toml |
| `simulate(model, experiments=None, preset=…, draws=…, out=…)` | [in-silico experiments](experiments.md) on a fitted model |

### A model without data

```python
from phoskintime.networkmodel import sim
from phoskintime.networkmodel.model import unfitted
from phoskintime.networkmodel.run import api

model = unfitted.build("m.toml", "kin.csv", "tf.csv",          # a mechanism file with an [[inputs]] kinase drive
                       parameters={"A_i": 0.1, "c_k": 0.5, ...},  # every group of the parameter table
                       provenance={"A_i": "literature", ...})     # prior_draw | literature | user, per group
xml = model.write("model")                                        # model.xml, parameters.tsv, manifest.json, ...
fm = sim.load(xml)
result = sim.simulate(fm, sim.preset("timecourse", fm, times=(0, 10, 60)))
bundle = api.make_bundle("model")                                 # schema 1.3: fitted false, no observations
```

See [Mechanism files](mechanisms.md#a-model-without-data). Data are needed only for the fit and what follows it.

The post-run analyses and exports are importable too: `phoskintime.networkmodel.analysis.ANALYSES` and `run_analysis(name, argv)`,
`phoskintime.networkmodel.exchange.EXPORTS` and `run_export(name, argv)` (the same as `phoskintime analyze` / `export`).

The model itself (data loading, the network, the mechanism file and SBML model, the objective, the fit engines,
profiles, posterior) is documented in the [API Reference](../reference.md) and on the
[Global Network Model](global/README.md) page.

## What stays put

These names are the **stable surface**. Other projects import them (a project kit, the viewer), so within a minor
series they keep their module and their parameters; new optional parameters may be added.

| module | names |
|---|---|
| `phoskintime.networkmodel.run.api` | `validate_inputs`, `problem`, `run`, `read_results`, `simulate`, `make_bundle`, `check_bundle`, `write_example`, `bundle_path`, `default_config`, `load_config`, `ValidationReport` |
| `phoskintime.networkmodel.run.example` | `config_text` (fills a config template), `write_example_project`, `write_inputs` |
| `phoskintime.config_loader` | `shipped_file`, `load_config_toml`, `PhosKinConfig`, `find_config`, `load`, `project_info`, `check_retired_keys`, `INITIAL_CONDITION_POLICIES` |

Each module's `__all__` lists them, and `tests/test_stable_api.py` fails if one moves. **A name that moves keeps an
alias at its old path that raises a `DeprecationWarning`, for one minor release**, before the old path goes.

v0.7.1 is the exception this rule was written after: it moved `phoskintime.networkmodel.api` to
`phoskintime.networkmodel.run.api` and `phoskintime.networkmodel.example` to `phoskintime.networkmodel.run.example`
with no alias. Import the new paths.

