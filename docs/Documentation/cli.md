# Command line

PhosKinTime is used in three ways: this command line, the [app](app.md) in the browser (a finished run in the Experiment Explorer and as a web app), and the
[library](library.md) (`phoskintime.networkmodel.run.api`). All three run the same code on the same files: a `config.toml` and a run
folder.

From a clone of the repository, with [Pixi](https://pixi.sh):

```bash
pixi install
pixi run phoskintime example my-project                       # a synthetic example project
pixi run phoskintime validate --conf my-project/config.toml   # what a run would read, checked without fitting
pixi run phoskintime run --conf my-project/config.toml        # one network-model run
pixi run phoskintime bundle inspect my-project/results/results.pkt.zip
```

`pixi run phoskintime <command>` runs `python -m phoskintime.config.cli <command>`; inside `pixi shell` call
`python -m phoskintime.config.cli <command>` directly. `pixi run phoskintime --help` lists the commands and
`pixi run phoskintime <command> --help` their options.

| command | what it does |
|---|---|
| `example <folder>` | Writes a synthetic example project: `data/` (kinase and TF networks, MS and RNA series, KinOpt and TFOpt workbooks; invented curves, not data), `config.toml`, `README.md`. `--n-starts`, `--cores`. |
| `validate --conf <config.toml>` | Reads everything a run would read and builds the network, without fitting: input files, the [KinOpt/TFOpt file contract](external_tools.md), time columns against the time grids. Prints errors and warnings; `--verbose` also what was read, dropped or defaulted. Exit code 1 when a run could not start. |
| `run --conf <config.toml> [options]` | One network-model run (`python -m phoskintime.networkmodel.run.runner`); every runner option can follow (`phoskintime run --help`). The run folder is `[networkmodel] output_dir` or `--output-dir`. The run ends by writing its [run bundle](bundle.md) `<run>/<run name>.pkt.zip` (`--no-bundle` skips it). |
| `bundle create <run> [--zip] [--out PATH]` | Writes the run bundle of a finished run (the run folder is not changed). `--synthetic-fixtures --out DIR` writes test bundles from a synthetic run. |
| `bundle verify <bundle>` | Checks a bundle (folder or `.pkt.zip`) against the contract. |
| `bundle inspect <bundle>` | Summarises a bundle: producer, model, tables, arrays, missing artifacts. |
| `analyze <name> [options]` | Post-run analyses (below); `analyze --list`, `analyze <name> --help`. |
| `export sbml\|petab\|standards [options]` | The fitted model as SBML, a PEtab v1 problem for AMICI/pyPESTO ([validation](https://github.com/bibymaths/phoskintime/tree/develop/validation/petab)), or one COMBINE archive with the SBML model, its equations, SBGN maps, CellML, sbmlsim experiments and the same experiments as SED-ML, a global sensitivity and the PEtab v2 problem ([Standards and tools](standards.md)). |
| `build --mechanism FILE --kinase-edges CSV [--tf-edges CSV] --parameters FILE --out DIR` | A [model without data](mechanisms.md#a-model-without-data): the SBML model from a mechanism file, the network with its weights and a value for every parameter, with their provenance (`--draw-from-prior --seed N` draws the missing ones); no data, no config. |
| `mechanism check <file> [--strict]` | Loads a [mechanism file](mechanisms.md) as a run would and lists what is wrong, as `file:line: what`, with a fix, and the warnings a run would log: a parameter group no rate law reads, a group the file derives or holds. Exit code 1 on an error (with `--strict` also on a warning). |
| `mechanism explain <file>` | Describes a mechanism file: the states of a protein, the reactions and their rate laws, the parameters with their bounds, where their values come from and whether they are fitted, the layers and observables, the inputs and the experimental conditions. |
| `mechanism convert <file> [-o new.toml] [--overwrite]` | Rewrites a format-1 mechanism file as format 2 ([Converting a format-1 file](mechanisms.md#converting-a-format-1-file)). |
| `convert-times <file> --times 0,0.5,... \| --grid protein [--conf config.toml] [-o new.csv] [--overwrite]` | Converts an MS or RNA file with positional time columns `x1`, `x2`, … (the layout up to v0.7.2) into one whose time columns are named by their time: `x<i>` becomes the i-th time (also `x<i>_std`), every value is copied as written. Give the times in the unit of `time_unit` ([Configuration reference: time columns](configuration.md#time-columns-of-the-ms-and-rna-files); KNOWN_ISSUES N37). |
| `bounds show <config.toml> [--mechanism FILE] [--bounds-table FILE] [--changed] [--out table.csv]` | The resolved bounds of every parameter, without fitting: lower, upper, fixed, the level that set them (rule, `[[bounds]]` selector, symbol or instance, the bounds table) and the reason ([Per-parameter bounds](mechanisms.md#per-parameter-bounds-bounds)). `--changed`: only the parameters `[[bounds]]` or the table change. |
| `compare <run> <run> ... [--out table.csv]` | AIC, AICc and BIC of finished runs on the same data (`phoskintime.networkmodel.analysis.compare`), from each run's `model_spec/`: the likelihood rows n, the free parameters k (estimated σ included), the negative log-likelihood at θ̂, the criteria, their Δ and the Akaike weights. Needs `observation_model = "log_fc_gaussian"`; runs on different data are refused. With a prior, θ̂ is the posterior mode, and the table says so. n is the raw row count, not the autocorrelation n_eff. |
| `simulate run\|show\|web\|conformance` | [In-silico experiments](experiments.md) on a fitted model: interventions, bands, the experiment bundle, the browser engine and its conformance suite. |
| `app [RUN_FOLDER \| RUN.pkt.zip] [--port 8765] [--no-browser] [--workspace DIR]` | A finished run in the [app](app.md) in the browser: the Experiment Explorer and the web app (local only). |
| `clean` | Removes Python/Numba caches and build artifacts (never `.pixi/` or `.git/`). |

Pixi shortcuts: `pixi run run …` (= `phoskintime run`), `pixi run app`, `pixi run bundle …`. The
former name `networkmodel` (`pixi run networkmodel`, `phoskintime networkmodel`) still runs the model.

## Analyses (`phoskintime analyze`)

Every analysis reads finished runs or the KinOpt/TFOpt workbooks and writes into the folder you give it.

An analysis of a run rebuilds it from the config the run was made with: the `--conf` in the run's `command.txt`
(for a study run, `<run>/study/config.toml`). Runs made with different configs in one call need
`PHOSKINTIME_NETWORKMODEL_CONFIG`, which always takes precedence.

| name | input | output |
|---|---|---|
| `summary` | `--runs NAME=RUN …` | one row per run: objective, convergence, accepted starts, KKT, wall time, labels (`--out STEM`: .md and .csv) |
| `profiles` | `--runs RUN …` | data-only profile likelihoods of every free parameter, labels, intervals and the fit-inside verdict (`--out DIR`; default `<run>/analysis/profiles/`; `--cores`, default all available cores but one; `--walk restarts|legacy`, `--restarts`) |
| `design` | `--runs RUN …` | experiment-design report: local Fisher information, near-null directions, designs D1–D6 (`--out DIR`); `--design FILE` also scores a declared plan ([design file](mechanisms.md#experiment-design-from-a-design-file)) |
| `insights` | `--output-dir RUN [--out DIR]` | mechanistic discovery on the fitted run (default `<run>/analysis/insights/`) |
| `temporal` | `--results-dir RUN [--samples 128] [--seed 0]` | Sobol indices of every protein over time, in sbmlsim (`<run>/analysis/temporal/gsa_<protein>.csv` and `.html`) |
| `kinopt-ensemble` | `--conf`, `--kinopt`, `--kinopt-run-dir`, `--out` | one fit per accepted KinOpt start and the spread of parameters and labels |
| `counts` | `--kinopt-xlsx`, `--tfopt-xlsx` | kinase and TF counts and weights from the workbooks |
| `similarity` | `--kinopt-xlsx`, `--tfopt-xlsx` | Fréchet distance between the workbooks' Observed and Estimated curves |
| `kinopt-tables` | `<kinopt_results.xlsx> [--outdir]` | per-site LaTeX/CSV α/β tables |
| `subnetworks` | `--input2`, `--input4`, `--outdir` | per-node subnetworks in the input layouts |
| `accumulators` | `--trajectories RUN/model_trajectories.csv` | proteins whose predicted level rises while their mRNA does not |

The time-resolved export of a finished run (every model quantity on a continuous grid, no refit) is
`pixi run time-resolved --run-dir <run> [--t-end] [--export-fluxes]` (written to `<run>/analysis/time_resolved/`), or
`--export-time-resolved` on the run (written to `<run>/time_resolved/`).

## Exit codes

0 success; 1 a check failed (`validate`, `bundle verify`, an analysis); 2 a usage error (unknown name, existing
output, missing folder). A failed run returns the runner's exit code.
