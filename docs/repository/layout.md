# Repository layout

The library is the package `phoskintime/` at the repository root; its modules are imported as `phoskintime.networkmodel`,
`phoskintime.common`, and so on. pixi puts the root on the Python path.

| Path | Contents |
|---|---|
| `models/` | Mechanism files (`*.toml`, format `phoskintime-mechanism/2`): the reactions, forms, rate laws and parameters of each model family; `examples/` holds an acetylation example. |
| `phoskintime/networkmodel/` | The network model, in subpackages by what they do (below), with `utils.py` and `insights.py` beside them. |
| `phoskintime/networkmodel/data/` | Reading an input set: the file readers (`io.py`), the one loader and its manifest (`dataset.py`), the experimental conditions of a multi-condition input set (`conditions.py`), the baseline each fold change is taken against (`baselines.py`), the orphan-TF fallbacks (`tf_orphans.py`) and the arrays the objective reads on every evaluation (`cache.py`). |
| `phoskintime/networkmodel/model/` | The model itself: the `System` every fit is built on (`network.py`), the mechanism files' reader (`mechanism.py`: reactions, rate laws; `forms.py`; `parameter_table.py`, `bound_rules.py`, `expressions.py`), the kinase weight matrices (`build_matrix.py`), the kinase drive (`kinase_drive.py`), the starting state (`initial_conditions.py`) and the map between the raw vector and the physical parameters (`backend.py`, `params.py`, `parameterisation.py`). |
| `phoskintime/networkmodel/fit/` | The estimation problem (`problem.py`), the objective on the SBML trajectory (`objective_np.py`), the two engines (`fit_sbmlsim.py`, `fit_pypesto.py`), the prior and the measurement-noise model (`priors.py`, `noise.py`) and the objective a posterior sampler reads (`posterior_objective.py`). |
| `phoskintime/networkmodel/uncertainty/` | What is known about the parameters once fitted: profile likelihoods (`profiles_sbmlsim.py`, `profile_walk.py`), posterior samples (`posterior_sbmlsim.py`, `posterior_zeus.py`), empirical Bayes, global and local sensitivity (`sensitivity.py`, `sensitivity_matrix.py`), the steady state (`steady_state_analysis.py`) and the designs that would tell the parameters apart (`experiment_design.py`). |
| `phoskintime/networkmodel/sim/` | Simulating a fitted model (`simulate.py`, `simulate_sbml.py`, `time_resolved.py`) and the in-silico experiments (`phoskintime simulate`), with the experiment bundle, the browser engine and the golden files of the conformance suite. |
| `phoskintime/networkmodel/run/` | A run and everything it writes: the run itself (`runner.py`, `phoskintime run`), its settings (`config.py`, `options.py`, `run_settings.py`), the library interface (`api.py`), the example project (`example.py`) and the result files and report sections (`export.py`, `mode_outputs.py`, `sections.py`). |
| `phoskintime/networkmodel/analysis/`, `phoskintime/networkmodel/exchange/`, `phoskintime/networkmodel/app/` | Post-run analyses (`phoskintime analyze`), the exchange formats (SBML, PEtab, SBGN, CellML, SED-ML, COMBINE archives; `phoskintime export`) and the app (`phoskintime app`: the Experiment Explorer and the web app of a finished run). |
| `phoskintime/common/` | Shared code: run provenance and result folders (`results.py`), the KinOpt/TFOpt file contract (`external_results.py`), the run bundle (`bundle/`, contract 1.0), Fréchet distance, steady states, table tools. |
| `phoskintime/config/` | The `phoskintime` command line (`cli.py`), paths (`constants.py`), logging (`logconf.py`). |
| `phoskintime/config_loader.py`, `configs/config.toml` | The configuration loader and the single configuration file (`[paths]`, `[networkmodel]`). |
| `configs/priors_*.toml` | Prior specifications (`priors_lognormal.toml` is the default). |
| `phoskintime/processing/` | Preprocessing of the raw inputs (`phoskintime prep`) and result mapping (`map.py`). Raw inputs go in `processing/raw/` at the repository root, which is not in the repository. |
| `phoskintime/networkpruning/` | Network preprocessing and pruning used by the network model. |
| `contracts/phoskintime/1.0/` | The published run-bundle contract (`manifest.schema.json`, `tables.json`), written by `pixi run build-contract`. |
| `tools/` | Developer tools: `build_contract.py`, `build_brand.py`, the tutorial builder (`build_tutorials.py`), the release checks (`check_release.py`), the CBC Dec 2026 poster figures (`cbc_dec_26.py`), the equation pages (`build_equations.py`), the golden files of the experiment conformance suite (`build_sim_golden.py`). |
| `validation/petab/` | A separate pixi environment with AMICI and pyPESTO for cross-validating exported PEtab problems. |
| `notebooks/` | The tutorial notebook (network model on dummy data). |
| `tests/` | Test suite (`pixi run -e dev test`). |
| `docs/` | Documentation sources (Zensical, `zensical.toml`); `docs/assets/brand/` holds the logo and wordmarks. |

Root files: `pixi.toml` / `pixi.lock` (environments), `pyproject.toml` (metadata, packaging, pytest, coverage and
ruff settings), `zensical.toml`, `CHANGELOG.md`, `KNOWN_ISSUES.md`, `DATA_SCHEMA.md` (the input schema, its rules and the
dataset manifest), `ROADMAP.md`, `CITATION.cff`, `LICENSE`,
`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `TERMS_OF_USE.md`.

Not in the repository (git-ignored): `data/` (processed inputs written by `phoskintime prep`, and the KinOpt/TFOpt
workbooks and run bundles), `processing/` (the raw inputs and intermediate files of preprocessing), `results*/` (run folders), `site/` (the built documentation).
