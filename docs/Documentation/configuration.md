# Configuration reference

One file, `config.toml` (the repository's is `configs/config.toml`), configures a network-model run. `phoskintime run --conf <file>` reads it, and so do
`phoskintime validate`, `phoskintime example`, the library (`phoskintime.networkmodel.run.api`) and every rebuild of a finished run.
The comments in the repository's `configs/config.toml` explain each key; this page lists them by section.

## How the file is read

- **`phoskintime/config_loader.py`** parses and checks the `[networkmodel]` table (`load_config_toml`). It refuses keys that were
  removed in v0.7.0 (see [Removed keys](#removed-keys)) and warns about a known key placed in a sub-table, where it is
  never read.
- **`phoskintime/networkmodel/run/config.py`** holds the settings of one config file as a `RunConfig`
  (`phoskintime/networkmodel/run/run_config.py`), and its names (`ODE_REL_TOL`, `MODEL`, ...) are the *current*
  config's, read when they are used (v0.7.6, issue #115). See [Which config a process reads](#which-config-a-process-reads).
- **`phoskintime/networkmodel/run/options.py`** declares every run option added in v0.7.0 once: key, type, allowed values, default and
  help. The command-line flag of an option is `--<key-with-dashes>`. The values used are recorded in `metadata.json`
  `effective_settings`, and a rebuild of the run reads them back from there.
- **`[analysis.*]`** sections are read by the analyses on a finished run (`phoskintime analyze ...`).

### Which config a process reads

- **A run** (`phoskintime run`, `phoskintime study run`) reads its `--conf`. It also sets
  `PHOSKINTIME_NETWORKMODEL_CONFIG`, so the processes it starts read the same file.
- **The library** (`api.problem`, `api.validate_inputs`, `study.check`, `api.build_model`) selects its config in
  the calling process only (`run.config.use`). It leaves the environment as it was.
- **Each System and Problem keeps the config it was built with** (`sys.run_config`), and its solves, fits and
  exports read their tolerances, time grids and model from there (`run.config.of(problem)`). Two problems of one
  process, from configs with other tolerances, each solve with their own.
- **Without a selection**, the current config is `PHOSKINTIME_NETWORKMODEL_CONFIG`, else `configs/config.toml` or
  `config.toml` in the working directory, read on first use. `importlib.reload` of `run.config` forgets the
  selection; a Problem keeps its own.
- **`phoskintime analyze`** rebuilds a run from the config in the run's `command.txt`.

### Environment variables

| Variable | Set by | Meaning |
|---|---|---|
| `PHOSKINTIME_NETWORKMODEL_CONFIG` | you, or a run for the processes it starts | the config read when none is selected; the library never writes it |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `RAYON_NUM_THREADS` | you; otherwise PhosKinTime sets 1 in a run's own process and in the worker processes it starts | one thread per process, so n workers use n cores. A value you set is kept. Importing PhosKinTime sets none |
| `MPLBACKEND` | you; otherwise `Agg` in the posterior-ensemble analysis's own process | the plotting backend |
| `PHOSKINTIME_LOG_DIR` | you | the folder of the file log without a run |

KinOpt and TFOpt are separate tools with their own configuration; PhosKinTime reads only their result workbooks
([External tools](external_tools.md)).

## `[paths]`

| key | default | meaning |
|---|---|---|
| `data_dir` | `"data"` when empty | input data folder |

A network-model run writes into its own `output_dir` (below), its logs included; the stand-alone tools write to
`results/` and log to `results/logs/`.

## `[networkmodel]`

### Inputs

| key | meaning |
|---|---|
| `kinase_net` | kinase–site network (input2) |
| `tf_net` | TF–target network (input4) |
| `ms` | mass-spectrometry table (input1): rows with an empty `Psite` are protein observations, rows with a site are phosphosite observations; one column per time, named by the time ([time columns](#time-columns-of-the-ms-and-rna-files)) |
| `rna` | mRNA table (input3); `""` when there are no mRNA data |
| `kinopt`, `tfopt` | KinOpt and TFOpt result workbooks (the fixed network weights α and β) |
| `mechanism` | mechanism file of the model's reactions; empty: `models/<default_model>.toml` ([Mechanism files](mechanisms.md)) |
| `bounds_table` | CSV of per-parameter bounds and fixed values (`id, lower, upper, fix, reason`) over the mechanism file's; empty: none ([Mechanism files](mechanisms.md#per-parameter-bounds-bounds)) |

The run records every input with its sha256 in `model_spec/spec.json`; a rebuild of the run refuses changed inputs.

#### How relative paths are resolved

One rule since N37 (owner decision 2026-12-21): **a relative path in `config.toml` is relative to the folder of that
config file**, not to the working directory. Absolute paths are used as they are; `""`, `"NA"`, `"-"` and the other
markers of an absent input stay what they are.

| keys | a relative path is taken from |
|---|---|
| `kinase_net`, `tf_net`, `ms`, `rna`, `kinopt`, `tfopt`, `output_dir`, `collectri`, `conditions`, `dataset_manifest`, `kinopt_run_dir`, `[paths] data_dir` | the config file's folder (`phoskintime.config_loader.CONFIG_RELATIVE_KEYS`; the loader makes them absolute, given or default) |
| `mechanism`, `bounds_table`, `prior_file` | the config file's folder first, then PhosKinTime's own files (`models/`, `configs/`) |
| `--kinase-net`, `--ms`, `--output-dir`, ... on the command line | the runner's working directory (`phoskintime run` starts it in the code root) |
| the paths of a dataset manifest | the manifest's folder |

`output_dir` follows the same rule as the inputs, so a project folder can be moved as a whole: `config.toml` with
`ms = "data/ms.csv"` and `output_dir = "results"` reads and writes inside its own folder wherever it is run from
(`phoskintime example` writes such a project). The shipped `configs/config.toml` lies in `configs/`, so it names the
repository's files `../data/input1.csv` and its run folder `../results_ABL2_network_hybrid`.

#### Time columns of the MS and RNA files

Each time column of `ms` and `rna` is **named by its time**: `0`, `0.5`, `4`, `960` (KNOWN_ISSUES N37). A header is a
time column when it reads as a number; the numbers are in `time_unit` and are converted to minutes, the model's unit.

| key | default | values |
|---|---|---|
| `time_unit` | none (must be set) | `min` \| `h` \| `s`: the unit of the time headers of `ms` and `rna`. No unit is assumed: under `input_strictness = "strict"` a config without it stops with an error; under `lenient` the headers are read as minutes and the report says so (rule `time_unit_assumed`). Runs made before round 4 are rebuilt as minutes. The grids in `[networkmodel.timepoints]` are always in minutes. |

- Each time column must be a time of its layer's grid (`[networkmodel.timepoints]`, compared numerically: `4`, `4.0`
  and, with `time_unit = "h"`, `0.0666666666666667` all name 4 min). The value's time is the grid's own value.
- A column whose time is not on the grid, two columns of one time, and (with `scaling_method = "fc_start"` or
  `"robust_fc"`) no column for the grid's first time are errors. A grid time without a column has no data (validation
  rule `time_columns_below_grid`, a warning).
- The grids stay the declaration of what the model simulates and fits (the rate bounds, the kinase drive and the
  baselines read them before any file is loaded); the headers say which column is which time. They are not derived
  from the files.
- Columns named `x1`, `x2`, ... (by position, the layout up to v0.7.2) are refused. The error names the command that
  converts the file once: `phoskintime convert-times old.csv --times 0,0.5,... --out new.csv` (or
  `--grid protein --conf config.toml` to take the config's list; [command line](cli.md)). The rebuild of a run made
  with v0.7.1 or earlier still reads its original files by position.

#### Migrating a config and its inputs from v0.7.1

1. **Paths.** Rewrite every relative path of the keys above relative to the config file's folder. A config in
   `configs/` that named `data/input1.csv` (from the repository root) names `../data/input1.csv`; a config at the
   project root keeps its paths. Do the same for `output_dir`, or the run folder moves next to the config.
2. **Time columns.** Convert each MS and RNA file once: `phoskintime convert-times data/input1.csv --grid protein
   --out data/input1_times.csv` (then `--grid rna` for input3), check the new header against how the data were
   measured, and point `ms` and `rna` at the new files. Declare `time_unit` (`"min"`, `"h"` or `"s"`): no unit
   is assumed.
3. **Strictness.** Remove `input_strictness = "legacy"`: it is refused. The default is now `strict` (an error-level
   input rule stops the run); `lenient` drops and counts the rows such a rule names. `phoskintime validate` shows which
   rules fire.
4. **Unknown and misplaced keys.** Under `strict`, a `[networkmodel]` key the engine does not read, or a key in a
   sub-table where it is not read (`n_starts` under `[networkmodel.hyperedge_preprocessing]`), stops the run with
   the list of such keys and the nearest known name. Such a key was ignored before. Under `lenient` each is a warning.
   The constants `output_subdir`, `batch_size`, `plot_generation` and `csv_export` of
   `[networkmodel.hyperedge_preprocessing]` (fixed since v0.7.0) count as unknown: delete them.

### Network weights and regulators

| key | default | values |
|---|---|---|
| `missing_alpha_policy` | `one` | `one` \| `row_mean` \| `drop`: an edge without a KinOpt/TFOpt α (KNOWN_ISSUES N35) |
| `kinopt_alpha_source` | `workbook` | `workbook` \| `ensemble_mean` (recommended, with `kinopt_run_dir`: [External tools](external_tools.md#weight-smoothing-weight_smoothing_kin-weight_smoothing_tf)) \| `ensemble_member` |
| `kinopt_run_dir` | `""` | KinOpt run folder with the per-start results (for the ensemble sources) |
| `kinopt_ensemble_tol` | `0.01` | relative objective window of the KinOpt ensemble |
| `kinopt_ensemble_member` | `-1` | KinOpt start used by `ensemble_member` |
| `tf_sign_source` | `beta` | `beta` \| `network` (CollecTRI) \| `none` |
| `tf_sign_policy_missing` | `activating` | `activating` \| `drop` \| `error` |
| `collectri` | `processing/raw/CollecTRI.csv` (relative to the config file's folder) | CollecTRI file for `tf_sign_source = "network"` |
| `conditions` | `""` | conditions table of a multi-condition input set (`condition`, `stimulus`, `perturbation`, `dose`, `description`); empty means the observations form one implicit condition ([DATA_SCHEMA.md](https://github.com/bibymaths/phoskintime/blob/develop/DATA_SCHEMA.md) v1.1, [#82](https://github.com/bibymaths/phoskintime/issues/82)); with several conditions the run fits them with shared kinetics, runs the parameter steps on the joint objective and the prediction steps per condition, and refuses `steady_state_all` ([a run over several conditions](metrics.md#a-run-over-several-conditions-phoskintime-run)) |
| `input_strictness` | `strict` | `strict` \| `lenient`: what the input rules of [DATA_SCHEMA.md](https://github.com/bibymaths/phoskintime/blob/develop/DATA_SCHEMA.md) do when they fire (stop the run, or drop and count the offending rows). `legacy` (count only, the default up to v0.7.2) is refused; runs made with it are rebuilt with it (N37) |
| `dataset_manifest` | `""` | a dataset manifest to read the input set from instead of the six input keys; the run records its hash |
| `ck_prior_centre` | `kinopt_beta` | `kinopt_beta` \| `design` |
| `tf_orphan_policy` | `data_drive` | `data_drive`, the only policy since v0.7.0 (KNOWN_ISSUES N31) |
| `data_drive_fallback` | `drop` | `drop` \| `state` \| `latent`: a TF without the chosen data loses its edges (each listed with its reason in `regulators_dropped_edges.csv`) or becomes its own state. `state` needs at least one regulating edge into the TF; without one the run is refused, since the state would start at rest and stay a constant (V29). Its parameters that are flat from the start (the data-only objective does not move when one alone goes to either bound) are fixed at their start values, not fitted. `latent` (opt-in, V71) keeps its edges and fits its activity as a PCHIP curve, labelled "unobserved (latent)" ([Latent TFs](global/README.md#latent-tfs)) |
| `latent_tf_max_knots` | `6` | `latent`: the most knots of a latent TF's curve, t₀ included; the knots are its targets' measured times |
| `latent_tf_smoothness` | `10.0` | `latent`: s, the precision of the second-order random walk on the ln knot values; recorded in the manifest |
| `latent_tf_knot_lower`, `latent_tf_knot_upper` | `0.01`, `100.0` | `latent`: the bounds of a knot value (fold change; the start value 1 must be inside) |
| `latent_shared_across_conditions` | `false` | `latent`: one curve for all conditions (`true`) or one per condition (`false`) |
| `unobserved_rate_prior` | `measured` | `measured` \| `file`: the A–D priors of a TF in `data_drive_fallback = "state"`, from a pilot fit's rates of the measured proteins (lognormal, width at least 0.25; KNOWN_ISSUES V29), or the prior file's |
| `tf_kinase_input` | `drive` | `drive` \| `activity` (the former default): how a TF that is a kinase enters the TF input (KNOWN_ISSUES V33) |
| `tf_data_drive_measurement` | `mrna` | `mrna` \| `protein` \| `phospho` |
| `tf_data_drive_site` | `{}` | a table TF → site (`[networkmodel.tf_data_drive_site]` `SMAD3 = "S_423"`; flag `--tf-data-drive-site SMAD3:S_423`): the one phosphosite that drives the TF under `phospho`; a TF not listed is driven by the mean over its sites (#85) |
| `weight_smoothing_kin`, `weight_smoothing_tf` | `0.0` | λ in [0, 1] |
| `weight_smoothing_signed` | `groups` | `groups` (activators and repressors smoothed within their own sign group; signs never flip) \| `exclude` (the former default) \| `magnitude` |
| `weight_smoothing_estimate` | `false` | fit λ_kin and λ_tf as parameters |
| `weight_smoothing_kin_source` | `fixed` | `fixed` (`weight_smoothing_kin`) \| `data`: λ per site from the spread of KinOpt's α across its starts (needs `kinopt_run_dir`) |
| `weight_smoothing_tf_source` | `fixed` | `fixed`; `data` is refused (TFOpt publishes no per-start results) |
| `negative_kinase_weights` | `drop` | `drop` (edge removed and listed) \| `inhibit` (divides the site's drive; needs a mechanism such as T2) \| `keep` (the former behaviour) |
| `sites_without_kinase` | `basal` | `basal` (a fitted basal rate `k_basal` per site whose kinase weights are all zero) \| `exclude` (the site and its observations leave the model, listed) \| `keep` (the former behaviour) |

[Network model options](global/options_v0_7.md) explains each option.

### Run

| key | default in `config.toml` | meaning |
|---|---|---|
| `output_dir` | — | the run folder |
| `cores` | `0` | worker processes and sbmlsim-core threads; `0`: all cores available to the process but one (results do not depend on it) |
| `seed` | `42` | seed of the start values and other random steps |
| `fit_engine` | `sbmlsim` | `sbmlsim`: sbmlsim's least-squares fit (trust-region reflective) \| `pypesto`: AMICI sensitivities with pyPESTO's fides optimizer; needs the `amici` environment (`pixi run -e amici ...`) \| `scipy`: SciPy's `least_squares` (trust-region reflective, LAPACK) on the same problem, residuals, Jacobian, start values and tolerances as `sbmlsim`; faster on large networks (#109), repeats in `optimization/scipy_runs`; `fit_algorithm` must be `least_square` and `fit_timeout` does not apply |
| `fit_tolerance` | `1e-12` | `ftol`, `xtol` and `gtol` of sbmlsim's least squares in every fit (main fit, profile reference refits, empirical Bayes); sbmlsim's own default (1e-8) stops above the minimum (KNOWN_ISSUES V40) |
| `fit_evaluations_per_parameter` | `100` | the evaluation budget of one least-squares fit per estimated parameter (sbmlsim's own rule, the budget earlier runs had): the budget scales with the problem, never one global number |
| `fit_max_evaluations` | `0` | a fixed budget instead (0: the per-parameter rule). A start that uses up its budget has the status `budget_exhausted` ("budget exhausted, not converged") in `optimization/multistart_summary.csv`, `metadata.json` (`multistart.budget_exhausted`, `multistart.evaluation_budget`) and the console; it is never selected as a fit |
| `n_starts` | `20` | multistart repeats; the start values are drawn log-uniformly in the bounds (Latin hypercube in ln θ) |
| `empirical_bayes_acceleration` | `none` | the empirical-Bayes outer loop (a prior group with `pooling = "empirical_bayes"`): `none`, plain EM-style updates \| `squarem`, SQUAREM extrapolation ([Varadhan & Roland 2008](https://doi.org/10.1111/j.1467-9469.2007.00585.x), scheme S3): the same fixed point in fewer inner fits (KNOWN_ISSUES N33) |
| `empirical_bayes_tol` | `1e-3` | stop rule of the outer loop: μ and τ change by less than this (relative; μ absolute while \|μ\| < 1) in two consecutive iterations |
| `empirical_bayes_max_iter` | `50` | inner fits the outer loop may take; a loop that has not settled by then is recorded and flagged as `empirical_bayes_not_converged` |

Either engine scores every repeat with PhosKinTime's own objective, and the repeat with the lowest objective among the
successful ones is kept. Profiles, the posterior and empirical Bayes run in sbmlsim with either engine.

### Objective

| key | default | meaning |
|---|---|---|
| `observation_model` | `linear_fc_mse` | `linear_fc_mse`: Σ_m λ_m·MSE_m of the fold changes \| `log_fc_gaussian`: −log likelihood of ln fold changes, z ~ N(ẑ, σ_m²) \| `likelihood`: each layer's PEtab noise model (Mechanism files, Observables: noise models) |
| `noise_distribution` | `normal` | `likelihood` only: the distribution of a layer whose `[[observables]]` entry names none: `normal` \| `laplace`. Not in `config.toml` |
| `noise_transformation` | `log` | `likelihood` only: the scale of that noise: `log` \| `log10` \| `lin`. Not in `config.toml` |
| `noise_sigma` | `estimated` | `log_fc_gaussian` and `likelihood`: σ_m is fitted with the prior ln σ_m ~ N(ln δ_m, `sigma_prior_sd`) \| `fixed` at δ_m |
| `noise_delta_protein`, `noise_delta_mrna`, `noise_delta_phospho` | `0.1` | δ_m: the fixed σ_m and the centre of the σ_m prior |
| `sigma_prior_sd` | `1.0` | sd of the σ_m prior |
| `observable_reference` | `baseline_time` | `baseline_time` \| `control` |
| `stimulus_time` | `""` | time (min, ≥ 0) of the stimulus when the data start after it (#112), e.g. fold changes against a time-matched control without a t = 0 sample. It heads every time grid: the solver starts there from the steady state, every data drive (kinase and TF) is 1 there, the control's fold change (recorded in `metadata.json` `effective_settings.stimulus` as an assumption, not data), and no observation is added, so the first sample is an ordinary observation. Needs `observable_reference = "control"`. Empty: the first time of each grid. A drive the mechanism file prescribes (`[[inputs]]`) keeps its own value there. `study check` warns when the data start after 0 and this is empty. Not in `config.toml` |
| `fc_floor` | `1e-12` | floor of every model fold change, `max(x, fc_floor) / max(x_ref, fc_floor)`, and of a prediction under a log transformation. Not in `config.toml`; the default is the value in use since N7 |
| `rna_reference_time` | `""` | time (min) the model's mRNA fold change is taken against. Empty: the first RNA time (the first protein time under `observable_reference = "control"`). A number must be a time of the observation grids, and with `scaling_method = "fc_start"` the first RNA time (the data are scaled to it). The PEtab export's `R4_<gene>` event fires at this time. Not in `config.toml` |
| `lambda_protein`, `lambda_rna`, `lambda_phospho` | `1.0` | weight of each modality; `0` leaves it out (under `log_fc_gaussian` they only select modalities) |
| `lambda_prior` | `0.1` | strength of the prior when the priors file says `strength = "regularization_lambda"` |
| `prior_file` | `priors_lognormal.toml` | priors file (schema in `phoskintime/networkmodel/fit/priors.py`); `log_fc_gaussian` needs one in mode `likelihood` (`priors_likelihood.toml`) or `none` |

### Data handling

| key | default in `config.toml` | meaning |
|---|---|---|
| `scaling_method` | `fc_start` | `fc_start` (each series divided by its value at the baseline time), `robust_fc`, `max_scale`, `mean_scale`, `l2_norm`, `raw` / `none` |
| `normalize_fc_steady` | `false` | re-normalise protein and phospho series to t = 0 after loading |
| `initial_condition_policy` | `per_layer` | the initial state: `per_layer` (a layer measured at the first time starts there, the others at their steady state under the current parameters; KNOWN_ISSUES N18) \| `data` (from the baseline observations, v0.7.1's default) \| `steady_state_all` (the pre-stimulus steady state of the parameters) \| `model_defaults` (the fixed default state: mRNA and the unmodified protein 1.0, every other state 0.01) |
| `drive_extrapolation` | `hold` | kinase drive after the last measured time: `hold` \| `baseline` (decay to 1 with `drive_baseline_tau` minutes) |
| `max_pho_frac` | `0.3` | v0.7.1. `initial_condition_policy = "data"`: the largest phosphorylated fraction of a protein's initial amount; the site masses at the baseline are scaled to at most this share of the total protein. In (0, 1]. Also the starting guess of the steady-state search under `steady_state_all` |
| `prescribed` | `""` | v0.7.1. Series that are model inputs, not observations, comma-separated: `protein:<gene>`, `rna:<gene>`, `phospho:<gene>:<site>`. They are marked `prescribed` in the bundle and left out of its metrics and of the goodness-of-fit plot. The fit itself is not changed. The series of a data-driven regulator are marked so without being listed |

**`steady_state_all` and an inhibitor chase.** Under `steady_state_all` every solve starts at the rest point of the
current parameters with the kinase drives held at their **first** knot value (the drive holds that value before its
first knot). The data's baseline is not imposed. For a series that starts high -- a cell stimulated before t = 0,
then chased with an inhibitor -- this is the right start **if** the cell was at rest under the t = 0 drive when the
chase began: the steady state is then computed under that high drive. It is not right when the pre-treatment had not
settled (a stimulus a few minutes before t = 0), because the start would be an equilibrium the cell never reached;
use `data` there, and raise `max_pho_frac` if the measured baseline is mostly phosphorylated (the default caps it at
30 %). `observable_reference = "control"` requires `steady_state_all`.

`parameterisation` (`softplus` \| `log`) and `steady_state_tol` are also read from `[networkmodel]`; `config.toml`
leaves them at their defaults (`softplus`, `1e-8`). The loss is the weighted mean squared error per modality and the
time-point weighting is uniform (KNOWN_ISSUES N3, N4); a fold-change series whose baseline is below 1e-12 in
magnitude is skipped and counted. These are not configurable.

#### Steady states

How a steady state is computed under `steady_state_all` (and for a model without data that starts at its steady
state). None of these keys is in `config.toml`; the defaults apply. How the methods work, the error and the record:
[Run settings: Initial state](global/README.md#initial-state-initial_condition_policy).

| key | default | meaning |
|---|---|---|
| `steady_state_method` | `simulation` | `simulation`: the model held at t0 integrated forward until max \|dy/dt\| ≤ `steady_state_tol` \| `simulation+newton`: the same, then a Newton polish on the conservation-reduced system, kept only if it lowers max \|dy/dt\| \| `newton` (v0.7.x's roadrunner Newton solver alone) is not accepted for a new run: a finished run that did not record the key is rebuilt with it, exactly as it ran (KNOWN_ISSUES V65) |
| `steady_state_max_time` | `1e7` | simulated-time limit, minutes of model time after t0 (about 19 years) |
| `steady_state_wall_time` | `60` | wall-time limit of one steady state, seconds: the simulation, the polish and the stability check together |

Each has a command-line flag: `--steady-state-method`, `--steady-state-max-time`, `--steady-state-wall-time`.

### Bundle and result files (v0.7.1)

| key | default | meaning |
|---|---|---|
| `portable_paths` | `false` | write the run bundle with the absolute paths in its provenance replaced: the project folder by `.`, the code root by `phoskintime==<version>`, the home folder by `~`. The manifest then records `portable_paths: true`. `phoskintime bundle create` and `make_bundle(portable=...)` can override it |
| `dense_trajectory_points` | `0` | write `model_trajectories_dense.csv`: the fitted model at this many evenly spaced times from the first to the last observation time, plus the observation times; the bundle's `trajectories_dense` table. `0`: not written |

### `[provenance]` (top level)

An optional table of your own, outside `[networkmodel]`: any keys and values (a study name, a sample sheet, a
protocol id). The run copies it into `metadata.json` and the run bundle's manifest as `provenance`, unchanged; no key
of it is read by PhosKinTime.

```toml
[provenance]
study = "EGF chase"
operator = "lab A"
```

### Profiles

| key | default | meaning |
|---|---|---|
| `profile_likelihood` | `false` | profile the parameters in `profile_indices` after the fit |
| `profile_indices` | `""` | comma-separated parameter indices, e.g. `"0,1,5"`, or `"all"` (the app's projects use it) |
| `n_eff_rule` | `rows` | effective sample size behind the profile threshold: `rows` \| `autocorrelation` |
| `profile_walk` | `restarts` | `restarts`: every profile step is re-optimised from the previous point and from jittered copies of it (V44) \| `legacy`: sbmlsim's walk, previous point only (intervals can be too narrow) |
| `profile_restarts` | `8` | jittered restarts per step (sd 0.5, 2, 6 in ln θ) |

The profiles (`phoskintime.networkmodel.uncertainty.profiles_sbmlsim`) choose their own steps; the refits run in parallel over parameters and
restarts, and the results do not depend on the number of workers.

### Sensitivity analysis

| key | default in `config.toml` | meaning |
|---|---|---|
| `sensitivity_analysis` | `false` | run the Morris sensitivity analysis after the fit |
| `sensitivity_perturbation` | `0.05` | relative perturbation |
| `sensitivity_trajectories` | `100` | Morris trajectories |
| `sensitivity_levels` | `40` | Morris grid levels |
| `sensitivity_metric` | `l2_norm` | `total_signal` \| `mean` \| `variance` \| `l2_norm` |
| `sensitivity_by_observable` | `false` | also run sbmlsim's own Morris design over the kinase scales and write `sensitivity_indices_by_observable.csv` (a row per parameter and observable); a second set of simulations, and `sensitivity_indices.csv` is unchanged |

### Metadata

The run records PhosKinTime's name, version, citation, DOI and URLs from the installed package and CITATION.cff
(`phoskintime.config_loader.project_info`); they are not configurable.

## `[networkmodel.posterior]` and `[networkmodel.posterior.mcmc]`

The posterior needs `observation_model = "log_fc_gaussian"` and a priors file in mode `likelihood` or `none`.

| key | default | meaning |
|---|---|---|
| `method` | `none` | `none` \| `laplace` (sbmlsim's Laplace approximation at the MAP; `posterior/`) \| `mcmc` (Laplace, then the zeus ensemble slice sampler started from it; `mcmc/<protein>/`) |
| `laplace_draws` | `1000` | independent draws from the Laplace normal |

The `mcmc` sub-table (used only with `method = "mcmc"`):

| key | default in `config.toml` | meaning |
|---|---|---|
| `proteins` | `["EGFR"]` | gene symbols, or `"all"` |
| `scope` | `protein` | `protein`: the protein's own rates, the rest fixed at the fit \| `network`: every estimated parameter |
| `walkers_per_dim` | `4` | walkers = max(2, this) × dimension, rounded up to even |
| `chains` | `2` | independent chains |
| `processes` | `1` | worker processes for walker evaluations (without MPI) |
| `start_scale` | `0.1` | start ball: Laplace mean ± this × Laplace sd |
| `light_mode` | `true` | zeus light mode |
| `moves` | `differential` | `differential` \| `differential+global` |
| `min_steps`, `max_steps` | `1000`, `20000` | no stop before / hard stop |
| `convergence_act`, `convergence_act_change`, `convergence_split_r` | `50`, `0.01`, `0.01` | stop rule: chain length in autocorrelation times, its change, and the split-R̂ across chains |
| `burn_in`, `thin` | `0.5`, `1` | discarded fraction and thinning in the summaries |
| `checkpoint_every` | `100` | steps between saves |
| `seed` | `0` | chain k on MPI rank r uses seed + 1000 k + r |
| `max_hours` | `24.0` | refuse to start when the measured cost projects past this |

Long chains on a finished fit run over MPI: `MCMC_NP=8 pixi run posterior-mcmc --run <run folder>`.

## `[networkmodel.hyperedge_preprocessing]`

Optional network pruning before the model is built (`phoskintime/networkpruning/`, [Network pruning](pruning/README.md)). Off by
default (`enable_hyperedge_preprocessing = false`). Keys: `hyperedge_discovery_threshold`,
`hyperedge_pruning_threshold`, `motif_detection`, `sparse_tensor_export`, `identifiability_preprocessing`,
`max_triplets`. The output folder (`network_preprocessing`), batch size (65536), plots and tables are fixed.

## `[networkmodel.timepoints]`

| key | meaning |
|---|---|
| `protein` | protein observation times (minutes); every time column of `ms` is one of them |
| `phospho_protein` | phosphosite observation times |
| `rna` | mRNA observation times (minutes); every time column of `rna` is one of them |

The time headers of the files are in `time_unit`; these grids are always minutes ([time columns](#time-columns-of-the-ms-and-rna-files)).

## Parameter bounds

There is no bounds table: a `[networkmodel.bounds]` table is refused (KNOWN_ISSUES N2). The bounds of A_i, B_i, C_i,
D_i, E_i, Dp_i, c_k and `tf_scale` are computed from the time grids and the data by the bound rules of the mechanism
file (`[[parameters]] bounds`; `phoskintime.networkmodel.utils.mechanism_bounds`), logged at the start of the run and recorded in `metadata.json`
`effective_settings.bounds`. The rule is in the comments of `config.toml`.

## `[networkmodel.models]`

| key | values |
|---|---|
| `default_model` | the model family of the run: `distributive` (default), `sequential`, `combinatorial` or `saturation` |

## `[networkmodel.solver]`

The SBML model is solved by libroadrunner (CVODE) for every evaluation.

| key | default | meaning |
|---|---|---|
| `absolute_tolerance` | `1e-8` | absolute tolerance |
| `relative_tolerance` | `1e-8` | relative tolerance |
| `max_timesteps` | `200000` | maximum internal steps per solve |

## `[analysis.ensemble]`

Read by `phoskintime analyze ensemble --run <run folder>` (or `pixi run ensemble`): the posterior draws simulated on a
dense time grid.

| key | default in `config.toml` | meaning |
|---|---|---|
| `proteins` | `["EGFR"]` | gene symbols, or `"all"` |
| `source` | `mcmc` | `mcmc` \| `laplace` |
| `horizon_h` | `72.0` | hours simulated |
| `n_points`, `spacing` | `10000`, `log` | grid points, `log` \| `linear` |
| `n_draws` | `500` | posterior draws simulated |
| `quantiles` | `[0.025, 0.5, 0.975]` | band quantiles |
| `sites` | `"all"` | sites, or `"all"` |
| `outputs` | all five | any of `bands`, `phase`, `flux`, `smoothing`, `equations` |
| `chunk_points` | `10000` | points per simulation chunk |
| `seed` | `0` | seed of the draw selection |

## `[analysis.design]`

Read by `phoskintime analyze design --runs <run folder>` (and `.lab.next_experiment()`): the candidate designs of the
experiment-design report (#84). Without `--conf` each run's own config is used (a study's `config.toml`), else the
defaults below.

| key | default in `config.toml` | meaning |
|---|---|---|
| `designs` | all six | the designs scored, any of `D1` (denser early sampling), `D2` (later times), `D3` (RNA at t = 0), `D4` (absolute levels), `D5` (a perturbation as a second condition), `D6` (replicates) |
| `early_times` | `"auto"` | D1's extra protein and phospho times (min); `"auto"`: the midpoints of the first half of the intervals between the measured protein and phospho times (√(a·b) when both ends are > 0, else (a + b)/2) |
| `late_times` | `"auto"` | D2's extra times of every series (min); `"auto"`: 2 and 4 times the last measured time |
| `perturbation_factor` | `0.5` | D5: a kinase gain c_k or a basal transcription A_i times this factor |

The report lists the times it used and where they came from (`settings` in `experiment_design.json`). Until v0.7.6
D1 was 1.5, 3, 6, 12, 20 and 45 min and D2 1440 and 2880 min, the times of one study: set those lists to score the
same designs.

## CBC December 2026 poster figures

`pixi run cbc-dec-26 --run <run folder>` (`tools/cbc_dec_26.py`) draws the poster figures for any protein of a run.
Its settings are command-line options (`--proteins`, `--sites`, `--dense-points`, `--output`, `--figures`,
`--preview-png`; defaults the EGFR protein, all sites, 10000 points, `cbc_dec_26`, all figures, no PNG); a config file given with
`--conf` may still hold an `[analysis.cbc_dec_26]` section with the same keys.

## Removed keys

A `[networkmodel]` table that sets one of these keys is refused, with the reason (`phoskintime.config_loader.RETIRED_KEYS`). Delete
them from older config files.

| keys | why |
|---|---|
| `optimizer`, `lbfgsb_*`, `slsqp_*`, `kkt_stationarity_tol`, `max_iter`, `n_gen`, `fit_engine = "jax"` | the JAX backend was removed; the fit runs in sbmlsim or pyPESTO |
| `multistart_parallel` | sbmlsim runs the repeats on `cores` threads |
| `hyperparam_scan` | the hyperparameter scan was removed |
| `posterior_sampling`, `posterior_num_samples`, `posterior_num_warmup`, `bayes_chains`, `bayes_target_accept`, `bayes_max_tree_depth`, `bayes_pooling`, `bayes_tau_scale` | the NUTS posterior was replaced by `[networkmodel.posterior]` |
| `bayes_sigma_prior_sd` | renamed `sigma_prior_sd` |
| `profile_method`, `profile_stop_after`, `profile_grid_size` | the profiles are sbmlsim's |
| `observable_scaling` | observable scaling (T1.3) was dropped; the observable is the fold change |

The `[ode]` section of the removed protein-wise workflow is ignored.
