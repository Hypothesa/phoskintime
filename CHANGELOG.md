# Changelog

All notable changes to this project are documented here.

## [Unreleased]

- **A declared drive for TFs without data (`[[inputs]] tf_drive`; TFOpt#31, #87 task 4; owner decision
  2026-12-24).** A TF without data of the chosen measurement keeps its edges and follows the declared curve, in
  place of `data_drive_fallback`. The input takes `per = "tf"`, the kinds `expr`, `table`, `pchip` or `ptmcurve`, and
  `tfs` (else a table's keys, else every TF without data). It has no gain: the curve is divided by its value at the
  run's reference time (`stimulus_time`, else the first time point), so it is 1 there, as TFOpt scales it. A named TF
  with data, a modelled protein or a name outside the network is refused. Every condition reads the same curve. The
  SBML species is `TFD_<tf>` with the input's formula (named "TF declared drive", SBGN "ct:declared drive"). The
  record is `metadata.json` `regulators.declared_drive`, and a bundle marks the TF's protein rows `prescribed`. A run
  without the input fits as before. `CONTRACTS.md` §5: TFOpt's proposal becomes the decided contract.

## [0.8.0] - 2026-12-24 - Findings of a full example study (#118, #119); model extensions (#83, #84, #85)

From phoskintime-models' report of a study built and fitted end to end on 0.7.6, and the model extensions the
owner chose for this release (2026-12-24). Every extension is opt-in: a run that does not use one fits as before.

- **A finished run is rebuilt with its own config (P-21).** `api.run_config_of(run)` is a block in which the config
  named by the run's `command.txt` (`--conf`) is the current one; the selection before it is restored afterwards. A
  run is only reproduced by its own config, so it wins over an earlier selection and
  `PHOSKINTIME_NETWORKMODEL_CONFIG`. `api.export_sbml`, `api.export_petab` and `api.export_standards` (on a run
  folder) and `Model.webapp` use it, so `.equations()`, `.sbml()`, `.sbgn()` and the exports work in a new Python
  process. Reading a run's files (`.tables()`, `.parameters()`, ...) loads no config.
- **`compare_runs` over several conditions (P-22, approved).** A run with several experimental conditions has its
  likelihood rows per condition (`fit.json` `per_condition`), and its data term is already their sum. `n` now counts
  the rows of every condition, where such a run was refused before ("records no likelihood rows"). The table has a
  `conditions` column.
- **A study's own priors file (P-23, approved).** `[networkmodel] prior_file` names a file in the study folder; the
  run reads the run's copy of it (`<run>/study/folder/`, recorded in `study.json` `config_set`). Before, a relative
  name was looked up next to the run config and then among PhosKinTime's shipped files, so an edited
  `priors_lognormal.toml` in the folder was ignored. A name that is not in the folder still falls back to the shipped
  file, and `study check` now warns about it; so does a path that leaves the folder, or a file under a dot folder or
  a top-level `results*` folder, which a run does not copy.
- **A draw from the prior without data (P-24).** `api.build_model(..., draw_from_prior=True, time_points={"protein":
  [...], "rna": [...], "phospho": [...]})` and `unfitted.Draw(time_points=...)` take the planned observation grids
  (minutes) that set the bounds the draw is truncated to. They are recorded in the manifest's `draw`. Without them,
  the selected config's `[networkmodel.timepoints]` are used, and a grid with fewer than two distinct points is
  refused by name, where a deep `design_rate_bounds` error was raised before. `phoskintime build --draw-from-prior`
  takes them as `--time-points protein=0,10,60 --time-points rna=... --time-points phospho=...`.
- **The draw's default priors file in a wheel (P-26).** `draw_from_prior` reads `priors_lognormal.toml` with
  `config_loader.shipped_file`, which finds it in a clone and in an installed wheel.
- **`Model.sensitivity(site, reduction=None)` (P-27).** The per-observable table names its observables
  `<state>__<reduction>` (`X_P10001_S_5__mean`); a site, its state or the full id match. `reduction` picks `mean`,
  `max`, `min` or `last`; the default is the only one the table has, else `mean`. `plot_sensitivity` takes it too.
- **`Model.fit(**settings)`.** Runner options by name (`cores=2`, `fit_evaluations_per_parameter=500`,
  `sensitivity=True`, `sensitivity_by_observable=True`), mapped by the runner's own parser
  (`phoskintime.facade.runner_settings`). A switch (`sensitivity`) takes only True: it cannot turn off what the
  config turns on, so False is refused with a pointer to config.toml. An unknown name, or one the study folder sets,
  is a `TypeError`. `extra_args` is unchanged.
- **`Model.explore(block=False)`** serves the run's app in a background thread and returns a `phoskintime.facade.Served`
  (`.url`, `.stop()`, a context manager). `block=True`, the default, is unchanged.
- **A script read from standard input (P-8).** The multistart, the profiles and the network build start worker
  processes that run the main script again; from `python - < script.py` they failed with only
  `ConnectionResetError`. That is now refused up front with a message: run the script as a file, its code under
  `if __name__ == "__main__":` (`common.workers.require_importable_main`; a zipapp is not refused).
- **Portable bundles of a study run (P-9, P-13).** With `portable_paths = true`, the paths of a study run are relative
  to the study folder (`results/<run>/...`, `data.xlsx`), or `<study>/...` when the run lies outside it. The study's
  own records in `provenance/study/` (`config.toml`, `study.json`) are rewritten too. The folder copy and the inputs
  keep their bytes, since their sha256 are in `study.json`. A new study's README names no absolute path.
- **A network by reference keeps its edges out of `provenance/metadata.json` (P-16).** The edge lists of the
  `regulators` record (`dropped_edges`, `kinases_without_data.dropped_edges`, `zero_weight_edges`,
  `negative_kinase_weights`) and of the KinOpt/TFOpt comparisons in `inputs_report` (`kinases_without_data`,
  `kinopt_kinase_fallback`, `tfopt_tf_edges`) become `{"n_edges", "regulators"}` in the bundle, and the bundle's
  warnings are written from that summary. The run folder is not changed. `console.log` still carries the run's log
  lines, which name up to ten such edges per warning.
  **For readers of `provenance/metadata.json`:** in the bundle of a by-reference run these keys change from a list
  to `{"n_edges": int, "regulators": [ids]}`, so `len()` of one of them is no longer the edge count and an empty
  record is a truthy dict. `regulators.dropped_edges`, `regulators.kinases_without_data.dropped_edges`,
  `regulators.zero_weight_edges.kinase`, `regulators.zero_weight_edges.tf`, `regulators.negative_kinase_weights.edges`,
  `regulators.negative_kinase_weights.kept_at_zero`, `inputs_report.kinases_without_data.dropped_edges`,
  `inputs_report.kinopt_kinase_fallback.only_kinopt`, `.only_phoskintime` and `.expected`,
  `inputs_report.tfopt_tf_edges.only_tfopt` and `.only_phoskintime`. Unchanged: `sites_without_any_kinase` (sites,
  not edges), `study.network_record` (`edges_left_out` included) and every key of a run stored by copy.
- **`--rebuild-network` accepts an identical rebuild (P-19).** A rebuilt `manifest.json` that differs from the
  reference only in its build time (`created`) is accepted. The manifest the folder held before the build must have
  the reference's sha256, and it is put back, so the folder matches its reference on the next check too.
- **`study check` with no KinOpt or TFOpt (P-15).** A KinOpt/TFOpt input that is not named is not checked, since
  both are optional. One that is named and missing still warns.
- **`study init` writes `exports = "all"`** with the choices in a comment (P-10); the default is unchanged.
- **Migration note for mechanism files of their own family (P-25).** Since 0.7.4 (the mechanism file gives the start
  values, owner decision 2026-12-23), a mechanism file whose family is not one of the four shipped ones needs a
  `value =` per `[[parameters]]` entry (a number, or one of the start sources). A file that worked on 0.7.2 without
  them is refused by `study check` with a message that names the groups. Take the values from
  `models/examples/primed_site.toml` or from the shipped family closest to yours.
- **The TF Hill exponent set by the user (#83 T2.4).** `models/examples/activator_repressor_hill.toml` is
  `activator_repressor_n2.toml` with the exponent as a parameter, `n_tf` (one for every TF edge, `per = "global"`,
  `value = 2.0`, `estimate = false`). Set `value` in a copy of the file; `n_tf = 2` gives the n2 model exactly. It is
  a model constant (provenance `estimate`), not fitted.
- **Delays by the linear chain trick (#83 T2.3).** An `[[assignments]]` entry takes `delay = { mean = "<expr>",
  stages = N }` (N from 1 to 50): the value reaches the model through N first-order stages with total mean delay
  `mean` (a gamma-distributed delay), as rate rules and initial assignments in the SBML model; libroadrunner does not
  support SBML `delay()`. The stages start at the assignment's value at t0. The assignment's record has
  `delay {mean, stages}`; a parameter in `mean` is fitted like any other. The unit `min` is allowed for parameters.
  Example: `models/examples/delayed_transcription.toml` (transcription delayed by `tau_tx`).
- **A kinase drive from a ptmcurve bundle (#83 T2.2; CONTRACTS.md §3).** `[[inputs]] id = "kinase_drive" kind =
  "ptmcurve"` with `bundle`, `series = { <kinase> = "<site_id>" }`, `condition` and `draw`. It reads the mean curve
  of `curves.csv`, or with `draw` one posterior sample of `samples.csv` (format 3, ptmcurve >= 0.5.0), as fold
  changes by the bundle's value type, with PCHIP between the curve's times. The curve is a prescribed input, never
  data: the fit reads the raw observations only. `metadata.json` `kinase_drive_input` records it (`role = "input"`,
  `observed = false`, and `origin`: the bundle, its version and format, the files' sha256, the series, the curve or
  draw, and the 95 % band of the mean curve).
- **The phosphosite that drives a TF (#85).** `tf_data_drive_site = { SMAD3 = "S_423" }` (`[networkmodel]`; on the
  command line `--tf-data-drive-site SMAD3:S_423`) chooses the one site whose phospho series drives an orphan TF
  under `tf_data_drive_measurement = "phospho"`; before, every measured site of the TF was used. A site without data,
  a TF that is not an orphan, or another measurement is refused. Recorded as `regulators.data_driven.<TF>.site`.
- **The experiment-design candidates from the study (#84).** The design report's times were one study's, built into
  the code (D1 at 1.5, 3, 6, 12, 20, 45 min; D2 at 1440 and 2880 min). They now come from `[analysis.design]`
  (`designs`, `early_times`, `late_times`, `perturbation_factor`) of `--conf` or of the config the run was made with.
  `"auto"`, the default, takes them from the run's own grid: D1 the midpoints of the first half of the measured
  intervals, D2 2 and 4 times the last measured time. **Changed results:** with the defaults, D1's and D2's scores
  change; give the old lists to reproduce them. `experiment_design.json` records the settings and each design's
  times, and `.lab.next_experiment()` has a `times` column. A synthetic validation checks that a design's predicted
  information equals that of the problem with the design's data.
- Bundles made by 0.7.x still pass `check_bundle` unchanged; the bundle schema is unchanged.

## [0.7.6] - 2026-12-24 - phoskintime.Model from Python, the run config as an object, release assets

- **`phoskintime.Model`: PhosKinTime from Python in a few lines** (docs: Use it from Python). `Model(study_folder)`
  opens a study folder and its newest finished run; `.fit(likelihood=, posterior=, priors=)` runs it
  (`study.run`). `.explain()`, `.equations()`, `.parameters()`, `.trajectories()`, `.sensitivity()`,
  `.steady_state()`, `.tables()` and `.plot_fit()` / `.plot_sensitivity()` read the run. `Model.lab` runs the
  in-silico experiments (`knockout`, `inhibit`, `knockdown`, `dose_response`, `pulse`, `cut`, `next_experiment`).
  `.export()`, `.make_bundle()`, `.explore()` and `phoskintime.compare(models)` complete it. Every method calls the
  existing function; nothing new is computed. `import phoskintime` stays light (the facade loads on first use).
- **`phoskintime.Model`, round 2: the rest of a run by name.** Tables (`.activity()`, `.starts()`, `.quality()`,
  `.dense()`, `.forms()`), the run's files (`.rates()`, `.bounds()`, `.coverage()`, `.figures()`), the analyses
  (`.profiles()`, `.ensemble()` with `.phase()` and `.flux()`, `.temporal()`, `.insights()`, `.accumulators()`,
  `.subnetworks()`, `.motifs()`), `.posterior()`, `.check()`, `.verify()`, the single exports (`.sbml()`, `.petab()`,
  `.sbgn()`, `.webapp()`), `Model.lab.interventions()`, `.timecourse()`, `.run(file)`, `.write()`, and
  `phoskintime.overview(models)`. Each calls the existing function or analysis and returns what it wrote.
- **A study uses the KinOpt/TFOpt result it holds** (approved change). When `[study]` names no `kinopt` or `tfopt`,
  the newest result in the folder's `results_kinopt/` or `results_tfopt/` is used, with the same network check,
  and recorded as found (`study.json` `tools_found`, and a warning). A named result always wins.
- **The run's config is an object (#115).** `run.config` holds the settings of one file as a `RunConfig`
  (`run/run_config.py`), and its names (`ODE_REL_TOL`, `MODEL`, ...) are the current config's, read when they are
  used. Six modules copied them when they were imported (`sim/trajectory.py`, `data/baselines.py`,
  `model/network.py`, `uncertainty/sensitivity.py`, `uncertainty/steady_state_analysis.py`, `run/export.py`), so a
  second config in the same process did not reach them (KNOWN_ISSUES V75); they now read at call time.
  `EXPORT_SOLVER_SETTINGS`, `STEADY_STATE_SOLVER_SETTINGS` and `BASELINE_TIMES` stay importable.
- **Every System keeps the config it was built with** (`sys.run_config`). Its fits, solves and exports read their
  tolerances and model from there (`run.config.of`), and so do the Laplace posterior, the profiles, the posterior
  ensemble and the mechanistic insights of a rebuilt run. Two problems of one process, from configs with other
  tolerances, each solve with their own.
- **`api.problem`, `api.validate_inputs`, `study.check` and `api.build_model` leave the environment alone.** They
  select their config in the calling process (`run.config.use`) instead of writing `PHOSKINTIME_NETWORKMODEL_CONFIG`
  and reloading the module. A run (`phoskintime run`) still sets the variable for the processes it starts. A caller
  that relied on the variable left behind by `api.problem` should pass its config explicitly.
- **Importing PhosKinTime sets no thread variable.** The runner sets `OMP_NUM_THREADS` and the other BLAS thread
  counts to 1 only in its own process (`python -m ...runner`), as before. The process pools PhosKinTime starts (the
  W blocks, the SciPy fit, the MCMC) give their workers one thread each, keeping any value you set, and restore the
  environment (`common.workers.single_threaded_children`). `XLA_FLAGS`, left from the former JAX engine, is no
  longer set. No result changes: the goldens and objective rows are bit-identical.
- **Release assets.** A GitHub release now carries the wheel and sdist (the files uploaded to PyPI, built once), the
  run-bundle contract, the documentation site and the synthetic example project as zips, a CycloneDX SBOM and
  `SHA256SUMS`. The wheel and sdist have GitHub build provenance (`gh attestation verify <file> --repo
  bibymaths/phoskintime`) and PyPI attestations. The PyPI "Changelog" link points to `main`.

## [0.7.5] - 2026-12-23 - Data without a t = 0 sample, a SciPy fit engine, TF activity from its sites, fast SBGN

- `lxml` is a declared dependency (`exchange.sbgn_rules` imports it; before, it came only through libsbgnpy).

- **`value = "tfopt_beta"` (#87):** a mechanism file's group can take TFOpt's β as KinOpt's (`kinopt_beta`): the
  TF-level row per protein, the row of the TF's own phosphosite per site, signed when held, at least 1e-12 as a
  fitted start, recorded `from_tool` TFOpt. The TFOpt reader now keeps the TF-site rows; the file contract is
  unchanged. New example `models/examples/tf_site_weighted_activity_tfopt_beta.toml`. KinOpt and TFOpt need no
  change for #87: a kinase → TF-site edge is an ordinary kinase → site edge, and TFOpt already weights a TF by its
  sites.

- **`stimulus_time` (#112, owner decision 2026-12-23): data without a t = 0 sample.** Fold changes against a
  time-matched control usually start at, say, 5 min. Before, the first sample became the reference and the model's
  start, so its measured change was lost. `[networkmodel] stimulus_time` (minutes, empty by default) puts the stimulus
  in front of every time grid. The solver starts there from the steady state; every data drive (kinase and TF) is 1
  there, recorded in `effective_settings.stimulus` as an assumption; no observation is added. It needs
  `observable_reference = "control"`. On synthetic data, a study without its t = 0 column and with
  `stimulus_time = 0` predicts what the study with a typed t = 0 column of 1 predicts, within 3e-8. Its PEtab problem
  has no t = 0 measurement, and sbmlsim's cost and PhosKinTime's objective agree to one constant. `study check` warns
  when the data start after 0 and no stimulus time is set. Without the setting nothing changes.

- **A TF's activity from its own phosphosites (#87, the model side).** In `sum(regulators, ...)`, `{tf.<id>}` reads the
  regulator's own per-protein assignments too (before: its parameters only), as `{kinase.<id>}` does in
  `site_kinases`. The new example `models/examples/tf_site_weighted_activity.toml` computes each TF's activity from its
  protein level and its sites (β-weighted, fitted, 1 at t0) and writes TFinput from it, so kinases drive
  transcription through the TF's forms. The shipped files are unchanged. The kinase → TF-site network (#87 tasks 1,
  2 and 4) is open.

- **`fit_engine = "scipy"` (#109):** SciPy's `least_squares` (trust-region reflective, LAPACK) on the sbmlsim
  engine's problem: the same PEtab problem, residuals, sbmlsim-core Jacobian, start values (start k is sbmlsim's start
  k), bounds and tolerances. Only the optimizer differs; sbmlsim-core's single-threaded Jacobi SVD dominated a fit of
  100 proteins. The starts are stored as sbmlsim runs in `optimization/scipy_runs` (resumable) and scored like every
  engine's (`multistart_summary.csv`, `best_fit.csv`). sbmlsim stays the default. On the synthetic network scipy
  reached a lower optimum than sbmlsim from the same four starts, about 10× faster per start. The engines are one
  registry now (`phoskintime.networkmodel.fit.ENGINES`, `fit.engine(name)`), in place of three if/else branches.

- **The SBGN check of a run is linear in the size of the map.** libsbgnpy's schematron check is quadratic: its rules
  scan the whole document for every arc (`//sbgn:glyph[@id = $source]`), and libxslt matches a rule context with a
  predicate by walking the siblings of every node. A protein with 116 sites spent 9 of its run's 16 minutes there.
  `exchange/sbgn_rules.validate_schematron` checks libsbgnpy's own rules, changed in memory: the lookups go through
  XSLT keys and the predicates of the rule contexts move into the assertions (every pattern has one rule, so the
  check is the same). 100× faster on a 0.7 MB map, linear above (the 116-site run: 16 → 7.5 minutes, both maps in 13 s); the issues are libsbgnpy's, compared on 600 mutated
  maps that break 35 rules (`tests/test_sbgn_rules.py` keeps 80).

- **A protein with 64 or more sites no longer stops the study** (#111). Site j's code is 2^j, which past 63 sites
  does not fit an int64, so `study check` and `study run` failed with "Python int too large to convert to C long"
  and no protein name, even under `distributive`. The codes are now Python integers when they need it
  (`form_table.code_array`); state ids, forms and initial states of proteins with up to 63 sites are unchanged.
  `subsets` with 63 or more sites is refused with the protein's name.

- **`phoskintime analyze` rebuilds a run from the config the run was made with.** `profiles`, `temporal`, `design` and
  `insights` used the repository's `configs/config.toml`, which names no data since v0.7.4, so on a study run they
  stopped at once ("index 0 is out of bounds"). Without `PHOSKINTIME_NETWORKMODEL_CONFIG`, an analysis now takes the
  `--conf` of the analysed run's `command.txt` (`phoskintime.networkmodel.analysis.analysed_run_config`); `ensemble`
  already did. Runs made with different configs still need the variable.
- `tests/test_pre_equilibration.py::test_config_key_and_default` reloads `run.config` itself; it failed in the v0.7.4
  release job after an earlier test left another config loaded.

## [0.7.4] - 2026-12-23 - Data- and model-agnostic: no shipped dataset; assumptions in the mechanism file

- **A study whose network has no TF edges runs with `tf_sign_source = "network"`.** The study wrote no sign table
  then, and the run asked for a CollecTRI file; it now writes the empty table (no edge to sign).
- **PhosKinTime ships no dataset** (owner decision 2026-12-23: data- and model-agnostic). `configs/config.toml` no
  longer names the files of the earlier TNBC study: the inputs (`kinase_net`, `tf_net`, `ms`, `rna`, `kinopt`, `tfopt`,
  `collectri`) are empty, the time grids `[networkmodel.timepoints]` are empty, `output_dir = "results"`, and the
  analysis sections take every protein (`proteins = "all"` in `[networkmodel.posterior.mcmc]`, `[analysis.ensemble]`,
  `[analysis.cbc_dec_26]`; the code's defaults too). A study folder sets all of these itself.
- **An input key that is absent has no default file.** The loader used to fall back to `data/input1.csv` …
  `data/input4.csv`, `data/kinopt_results.xlsx`, `data/tfopt_results.xlsx` and `results_global`; an absent key is
  now `""`. A run refuses `kinase_net`, `tf_net` or `ms` when not set, an empty protein grid, and an empty RNA grid
  when `rna` is set, each with the key's name (`phoskintime.networkmodel.data.dataset.REQUIRED_INPUTS`). `rna`,
  `kinopt` and `tfopt` stay optional. The default output folder is `results` (was `results_global`).
- **An unknown model name is refused.** `default_model = "distributiv"` used to become the saturation model
  (code 4) without a message; it is now an error naming the file and key. The four families, their codes and the
  accepted aliases (`successive`, `saturating`) are in one place, `phoskintime.networkmodel.model.families` (six
  copies before). A config without `default_model` takes `distributive`, as the shipped config always did; the
  loader's own default was `combinatorial`.
- **Importing PhosKinTime writes no file.** Modules set up their file logs at import in `<checkout>/results/logs`
  or the default config's output folder. A file log now waits for the run's output folder (`redirect_file_logs`,
  as every run calls it) and writes nothing before; `PHOSKINTIME_LOG_DIR` names a folder for logs without a run.
  The console shows every record as before. `phoskintime.config.constants` (`DATA_DIR`, `RESULTS_DIR`, `LOG_DIR`,
  `OUT_DIR`, all inside the checkout) and the `[paths]` table are removed; a config that still has `[paths]` gets a
  `FutureWarning`. `phoskintime analyze kinopt-tables` writes to `results` in the working directory by default.
- **The TNBC preprocessing is removed**: `phoskintime prep`, `pixi run prep`, `phoskintime/processing/` (`cleanup.py`,
  the study's raw files into `data/input1-4.csv`, and `map.py`, its Cytoscape tables from `data/*opt_results.xlsx`)
  and their docs page. A study folder (`phoskintime study init / check / run`) is the way in. `phoskintime analyze
  counts` and `similarity` need `--kinopt-xlsx` and `--tfopt-xlsx` (their default was `data/*opt_results.xlsx`).
- The example project writes its own time grids (`example.example_config_text`, the grids the shipped config held up
  to v0.7.3), so its runs and every golden record are unchanged.
- **Worker processes exit when their parent dies** (`phoskintime.common.workers`). A multiprocessing worker of
  phoskintime (process pools, pyPESTO's engine, the profile walk, the posterior sampler, the tutorial builder) used to
  outlive a killed run and keep the pixi environment open for days. Each worker now checks its parent every 2 s and
  exits once it is gone. Results do not change.
- **The mechanism file gives the start values of the eight groups** (owner decision 2026-12-23: modelling
  assumptions in the files, not in Python). `A_i`, `B_i`, `C_i`, `D_i`, `E_i`, `Dp_i` and `tf_scale` take `value = <number>`
  in their `[[parameters]]` entry, `c_k` takes `value = "kinopt_beta_or_one"` (KinOpt's β of the kinase, 1.0 without
  one, at least 0.01), and any of them may take `"design_geomean"`. The shipped files write v0.7.3's numbers (1, 0.05,
  0.5, 0.05, 1, 0.1, 1), so every run starts where it did. An entry without `value` takes its family's shipped file's;
  a file with a family label of its own gives each group a `value`. Their prior is still the run's.
- **A mechanism file named by the run is the model.** `default_model` only chooses PhosKinTime's own file when
  `mechanism` is empty. A file with a shipped family label sets the run's family (a `default_model` naming another
  family is ignored with a warning, it was an error); a file with a label of its own runs as before.
- **The bounds come from the mechanism file only.** Every run until v0.7.3 also computed v0.7.1's
  `utils.calculate_bio_bounds` and logged where the file's rules differed (`metadata.json` bounds record `check`).
  The rules of the shipped files equal it bit for bit, so the bounds of a run do not change; the function, with its
  model-code branches, is now the tests' parity reference (`tests/reference_bounds.py`), and the record has no
  `check`. `utils.mechanism_bounds` has no `check` argument.
- The four family files changed (their start values); a run that recorded an earlier file rebuilds from the current
  one (`fit.problem.SHIPPED_FILE_SHA256`):

  | File | Recorded sha256 | Current sha256 |
  |---|---|---|
  | `models/combinatorial.toml` | `19a2f0a64c9be1f81303527f1b889c5e55208f6660b3a4f07994e30fd47db340` | `a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b` |
  | `models/combinatorial.toml` | `45dfc31aab2b5a1da5be56e8d05efdfbfb871bc868c68d7ea6da9c4a9ef8b994` | `a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b` |
  | `models/combinatorial.toml` | `d919c6806cd1f6fe2fc7db00a1c2ad0214d47241db39acdd3a19be53c53b6157` | `a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b` |
  | `models/combinatorial.toml` | `e78a8f227e3fe3d6043b47555355e76b62619a7ee57b1e31bacefea0db05147e` | `a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b` |
  | `models/distributive.toml` | `887f2fa1df6d0fdaa2f51342d5fb4b425f22a9b9649662709ff77986bd2b32f8` | `e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0` |
  | `models/distributive.toml` | `a699ca3954533e35f0a1cd974466510da940a06375ccdd6a416fcccfbb30f540` | `e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0` |
  | `models/distributive.toml` | `bf5d1ffd59f7d872ace660796da460f5ef772c1a76e372f23e6768b74714cb30` | `e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0` |
  | `models/distributive.toml` | `e9af5d5729500f0d4228967c8741cc83eb4e3f4c1066000a1165be37392e45fe` | `e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0` |
  | `models/saturation.toml` | `532c84ebf6df12086bc6ca4b168a73c26910294810707707ff5579bf4e553c79` | `d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a` |
  | `models/saturation.toml` | `88e88e7136f75926b9b60f8cbfde57ce0d6d86cc2d763b83c899f1482e17e39c` | `d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a` |
  | `models/saturation.toml` | `aea966a8a8ecbf6eb9dd5a91ac07826c6fd204f79080d3146d432c0c8b18f5ba` | `d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a` |
  | `models/saturation.toml` | `e1de9828128776f16649edbd3b49e473d0efb81240bfb6b011a99f3074dc069d` | `d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a` |
  | `models/sequential.toml` | `36fad44ac4b3ffc1d4a9a5a9a4e01ff8702ecf366f082ed15fcc825dfbada0ed` | `de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc` |
  | `models/sequential.toml` | `54985d4e4261ffa8f6d97a2099df75fb293c3371e77897f0d4c328add19b7154` | `de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc` |
  | `models/sequential.toml` | `9cc6fc7b7359ea38f60f326f5e438e348aab2d034f9793b7ae7ba7557e101d56` | `de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc` |
  | `models/sequential.toml` | `b41aa9117f4ba55d4dc7b1cb06357a7dcb2f0fb71a16fa425650de60447ed7d8` | `de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc` |
- The comments and docstrings no longer name the earlier TNBC study; its benchmark numbers are kept as "the
  206-gene benchmark run (v0.7.x)". `tools/build_kinase_tf_sites.py` (an archived one-off for #87 that read the
  study's `data/input1-4.csv`) is removed; networks come from ptmweave. Tutorials 03 and 05 no longer import the
  removed `config.constants` and `calculate_bio_bounds`.
- Tests: the environment guard reloads `phoskintime.networkmodel.run.config` whenever it holds another config than
  the session's (a caller that restored the variable itself left it stale, so a test depended on the order).

## [0.7.3] - 2026-12-23 - TF edge comparison with TFOpt; faster CI

- **A TFOpt run bundle must fit the same TF edges as the run** (issue #107, owner decision 2026-12-22). On the
  targets in its `edge_weights`, the network's TF edges TFOpt left out must be the ones the run drops; a difference
  is refused unless `allow_network_mismatch = true` (recorded in `inputs_report.tfopt_tf_edges`, bundle warning
  `tf_edges_mismatch_allowed`), as for KinOpt's kinase edges. Typical case: a TF with protein or site data only,
  which TFOpt fits and the run drops by default. `tf_orphans.compare_tfopt_edges`; CONTRACTS §5. The bundle's
  metadata warnings are built by one function, `bundle.build.metadata_warnings` (same warnings, same order).
  Reported for the owner: KNOWN_ISSUES V77 (a TF without a TF-level β takes β = 1.0).
- **CI runs the tests in parallel and no longer hangs.** Coverage's SIGTERM handler (`sigterm = true`) deadlocked in
  process-pool workers ended while saving their data, so CI hung for hours in a different test each time; it is off
  now (a child ended by SIGTERM loses its coverage data). `tests.yml` and `publish.yml` run pytest-xdist
  (`-n auto --dist loadfile`) with pytest-timeout (15 min per test) and job limits (45 and 60 min); both plugins
  are in the dev environment. Locally on 4 CPUs the coverage run takes 14.6 min instead of about 27.
- **Cleanup without a change of result:** unused imports and variables removed; two broad `except` narrowed
  (`package_version`, the runner's `set_start_method`); networkpruning logs when it writes outside the result
  layout (tested) and imports its data classes by name; the Contributing and Roadmap pages include
  `CONTRIBUTING.md` and `ROADMAP.md` instead of copies (the roadmap copy was the newer one and is now
  `ROADMAP.md`). Reported, not changed (owner-only): KNOWN_ISSUES V75 and V76.
- **Tests no longer depend on the tests before them in their process:** `tests/conftest.py` reloads
  `networkmodel/run/config.py` after a test that selected another config (its ODE tolerances had stayed for
  later tests). The library side of this is KNOWN_ISSUES V75 (owner's decision).

## [0.7.2] - 2026-12-22 - study folders and mechanism format 2

Release notes: `release-notes/v0.7.2.md` (breaking changes and the migration from v0.7.1 are there).

### Owner decisions before the release (2026-12-22, second review)

- **ptmcurve bundles, two fixes from the ecosystem log** (owner decision 2026-12-22):
  - Per-series reference times of `contrasts.csv` are keyed by `site_id`; they are now looked up by the canonical id.
    An intensity bundle whose series have different reference times and whose `site_id`s are not canonical lost
    every series before.
  - A site on a numbered isoform, `ACC-1` included, is unresolved (status `isoform`) also when `ptmweave map` 0.2.1
    answers `ok`, as in ptmcurve 0.5.0. Format 2 with `ids.csv` now reads the same rows as format 3.
- **`study check` and `phoskintime validate` read KinOpt/TFOpt run bundles** (found by TFOpt and KinOpt): they read
  `kinopt` / `tfopt` only as a workbook, so every `*.kinopt.zip` / `*.tfopt.zip` was "not an Excel workbook".
- **A tool bundle whose members differ from its manifest is refused** (an altered `provenance/network/edges.parquet` was
  accepted, because a run checks only the tables it reads).
- **A kinase with data is one whose protein or any phosphosite is measured** (owner decision 2026-12-22, KinOpt's
  definition; option `kinase_has_data`, `"protein"` for runs made before it). A kinase with phosphosite data only is
  driven by KinOpt's β-weighted mean of its own sites (T1); without KinOpt's site β it is dropped with the reason
  "phosphosite data only; no drive", listed apart.
- **A KinOpt run bundle must fit the same kinase edges** (owner decision 2026-12-22): its `kinase_data.dropped_edges`
  against the run's, on the sites KinOpt fitted; refused unless `allow_network_mismatch`, recorded. A "phosphosite
  data only" drop is an expected difference; a kinase with a declared `kinase_drive` is exempt and listed.
- **A site whose KinOpt α leave out a kinase with a declared drive** takes the default weights (α = 1.0), listed;
  `use_kinopt_weights_with_declared_drives = true` keeps KinOpt's α (owner decision 2026-12-22).
- **The shipped `k_basal` prior and start come from the design bounds** (owner decision 2026-12-22, finding D of
  the second shared study): `center = "design_geomean"`, `width = "design_range/4"` and `value = "design_geomean"`
  (new value source: the geometric middle of the group's bounds) in the four family files and
  `models/examples/fitted_mrna_start.toml` (the study template copies `distributive.toml`). The former prior
  (centre 0.1, width 2.0) held too little mass inside the bounds of grids such as 0-240 min, and its start 0.1
  lay outside the bounds of any grid whose shortest step exceeds about 23 min. The bounds and the 0.95 mass check are
  unchanged. Runs that recorded the former files rebuild (table above). `tests/test_shipped_priors_grids.py` checks
  every shipped prior on nine grids.
- **`study check` and `phoskintime validate` build the problem and resolve its prior**, so a prior that a run would
  refuse (too little mass inside the bounds, a start outside them) is reported by the check.
- **A start value outside its bounds is moved to the nearer edge** (owner decision 2026-12-22, KNOWN_ISSUES V74):
  the shipped starts are constants while the bounds follow the time grids and the data (`A_i` starts at 1.0; its upper bound,
  from the mRNA grid and the mRNA data's range, is about 0.15 in a synthetic study and 0.929 in the second shared
  study). `build_problem` clamps the free parameters' starts, as `_bound_overrides` does for narrowed boxes;
  recorded in `metadata.json` `start_clamped` (parameter, old, new), the log and the bundle warning
  `start_values_clamped`; `study check` warns with the count. Nothing is refused. The multistart never starts there,
  so ordinary fits are unchanged (goldens and the 27 old-run rebuilds checked); `fit_once`, the PEtab export (its
  nominal values) and empirical-Bayes pooling now start inside the bounds.
- **A run bundle built outside git is valid**: `known_issues_source.commit` is left out, not written as null.
- **A KinOpt or TFOpt result fitted on another network is refused** (owner decision 2026-12-22,
  `phoskintime/study/tool_network.py`): `edges_sha256` (bundle `network_provenance`, workbook Metadata
  `network_edges_sha256`) against the study's `edges.parquet` / `edges.csv` (by reference: `network_reference.json`).
  `[study] allow_network_mismatch` / `study run --allow-network-mismatch` overrides it, recorded in `study.json`
  `tool_networks`, the run log and the bundle warning `network_mismatch_allowed`. A result without the record:
  warning `network_not_compared`. CONTRACTS.md section 8 states the definition.
- **V71: a time course for TFs without data** (opt-in, `data_drive_fallback = "latent"`; the default stays `"drop"`).
  - The model: a PCHIP curve through knots at the TF's targets' measured times (at most `latent_tf_max_knots`, 6).
    Its value at t₀ is fixed at 1, and the others are fitted on the log scale (`tf_latent[...]`).
  - The prior: an RW2 smoothness prior on the ln knots (`latent_tf_smoothness`, 10, recorded in the manifest),
    truncated to `latent_tf_knot_lower`/`upper` (0.01, 100). These defaults are owner-approved (2026-12-22).
  - Conditions: one curve per condition, or one shared (`latent_shared_across_conditions`).
  - The parameter diagnostics label the knots (`<tf>|k<i>`, entity type `latent_tf_knot`) and the per-edge groups
    (`row|source`); a latent run no longer stops there after its fit (`KeyError: 'knot'`, found by phoskintime-vis).
  - In the SBML model the Fritsch–Carlson slopes are assignment rules of the knot parameters.
  - Refused: no target with data, and identical target sets (named).
  - Outputs: `latent_tfs/knots.csv` and `latent_tfs/curves.csv` (posterior or profile bands, per-knot
    identifiability), and `metadata.json` `latent_tfs`. Labelled "unobserved (latent)" in the log, the SBML species
    name, the app and the SBGN export.
  - Docs: Global network model, Latent TFs (the model, its assumptions and limits).
  - Tests: `tests/test_latent_tf.py`, synthetic recovery included.
- **N18 closed: R(0) comes from the steady state.** `per_layer` stays the default: a layer measured at t₀ starts
  there, and every other layer, mRNA included, starts at its pre-stimulus steady state. Fitted R(0)
  (`models/examples/fitted_mrna_start.toml`) stays opt-in and is documented as such; it is never a default and never
  chosen silently. The reference configuration's comment no longer recommends it.
- **Pooled priors whose hyperparameters are fitted: the truncation's normaliser is in the objective** (V73).
  - `fixed_tau`: the pooled term adds Σ_k log Z_k(μ), and `conditional_mu` minimises it numerically.
  - `empirical_bayes`: the M-step includes log Z_k(μ, τ).
  - Far from the bounds (8.3 sd), the results are exactly the earlier ones.
  - Tested against numerical integrals (`tests/test_pooled_truncation.py`).
  - Golden re-recorded: `tests/golden/prior_groups/distributive.json`, its `fixed_tau` variant only. Its 22 terms
    changed; its residuals and every other variant are unchanged. Two tests that computed the `fixed_tau` term by
    hand now include the normaliser.
- **`noise = "data"`: the delta method is kept and documented.** A row whose sd exceeds 0.5 on the log2 scale
  warns, in the log and the study's warnings, and points to fitting in log space (`observation_model =
  "likelihood"`, `transformation = "log"`). The conversion record has `log2_sd_max` and
  `rows_log2_sd_above_limit`.

### Ecosystem contracts before the release (2026-12-22)

- **ptmcurve bundles, formats 2 and 3.** The study reader takes a row's canonical id from `ptm_id` (format 3,
  ptmcurve 0.5.0; `protein` for a protein or mRNA layer), from `ids.csv` in the bundle folder (format 2:
  `ptmweave map --key site_id` output, ptmweave ≥ 0.2.1), or from a canonical `site_id`. A row without an id is left
  out and listed under `ids.unmapped`, two `site_id`s with one `ptm_id` are an error, and any other
  `format_version` is refused. It is tested on a format 2 bundle written by ptmcurve 0.4.0, a format 3 bundle
  written by ptmcurve 0.5.0 (`feat/bundle-format-3`) and the output of ptmweave 0.2.1 `map --key site_id`
  (`tests/fixtures/ptmcurve_bundles/`, `tests/test_ptmcurve_bundle_contract.py`).
- **ptmweave statuses are part of the contract** (`study.mapping.STATUSES`, ptmweave 0.2.1's five). An `ids.csv`
  with any other status is refused until it is added. This covers a possible `mapped_from_isoform` (CONTRACTS.md,
  "Isoforms").
- ptmweave 0.2.1's `example_network` is byte-identical to the copy in `tests/fixtures/ptmweave_example_network/`.
  The `ids.csv` columns are unchanged: `map --key` only adds the key column first, and `study.mapping` reads it.
- `docs/ecosystem/VIS_PROPOSAL.md`: what phoskintime-vis needs in order to read bundle schemas 1.3 to 1.6.
- Texts that named "v0.7.2 or earlier" or "v0.7.3" for this round's changes now name v0.7.1 and v0.7.2, because the
  changes ship in 0.7.2. Only wording changed: docstrings, messages, docs and a comment in `configs/config.toml`.

### Study folders, inputs, priors and V29 (rounds 4 and 5, 2026-12-21 to 2026-12-22)

- **Kinases without data (owner decision 2026-12-22, the rule of V29).** New option `kinase_data_fallback`. The
  default `drop` removes the edges of a kinase that has neither protein data nor a declared drive, and lists them
  in `kinases_dropped_edges.csv` and `regulators.kinases_without_data`. Its sites without any kinase left take the
  N32 basal rate. `error` gives the former V52 error, and runs made before the option rebuild with it.
- **V29 merged:** `data_drive_fallback` defaults to `drop`. Its refusal of `"state"` for a TF without data and
  without a regulator is a rule for new runs. A finished run made before it still rebuilds as it ran
  (`load_problem`, `load_run_system`: `finished_run`), with a warning, as `steady_state_method = "newton"` does.
- **Golden records regenerated (owner approval 2026-12-22, accepted only because V29's default changes the example on
  purpose).** Records changed:
  - mechanism records `tests/golden/v0_7_1/<family>/`: `sbml.json`, `rhs.json`, `objective.json`, `observables.json`,
    `bounds.json`, `s_rates.json`, for each of combinatorial, distributive, saturation and sequential;
  - exports `tests/golden/exports/<family>/petab.json`;
  - likelihood `tests/golden/likelihood/<family>/likelihood_{estimated,fixed}.json`;
  - refactor records `tests/golden/objective_rows/*.json` and `tests/golden/prior_groups/distributive.json`;
  - recorded objectives in tests: `tests/fixtures/multicondition_golden/single_condition.json`,
    `test_state_reference.BEFORE` and `test_dirichlet_weights.KINASE_ONLY_AT_C68487B`. Each earlier value is
    reproduced bit for bit with `data_drive_fallback = "state"` and the V29 refusal lifted; the dirichlet record
    also needs the old c_k width, because its likelihood prior reads the width at the centre too.

  Tests that named T2 or T3 now use T1, which also has no sites and no regulator; A ← T1 is now the single-TF
  row. The conservation laws go from 6 to 4.

  The only model difference is that the example's TFs T2 and T3 leave the model. They have no data and no
  regulator. In the SBML record, 66 references to T2/T3 are gone, and the only lines added are the TF inputs
  rewritten without them (for example `TFinput_T1`). The second change in the same records is c_k's prior width
  (V73 (3), below), which moves only the prior term. The old behaviour stays checkable:
  `tests/golden/pre_v29/` holds the records as committed at 04aa93f, and
  `test_state_fallback_reproduces_the_pre_v29_record` captures with `data_drive_fallback = "state"` and the V29
  refusal lifted by the test-only `PHOSKINTIME_TEST_PRE_V29`. It compares every number except the prior term.
- **Study folders:** `[study] network_storage = "reference"` with `network_build`, for networks that may not be
  redistributed. `study run --rebuild-network` builds such a network and checks it against the reference.
  The bundle copies none of the network's edge files: the run's edge inputs are listed by sha256 with
  `copied: false` and the warning `input_by_reference` (ecosystem log conflict 4).
  `[study] kinopt`, `tfopt` and `kinopt_run_dir` are optional study inputs.
- `phoskintime validate` reads a config's `dataset_manifest` (its files and sha256s) instead of reporting the
  empty input keys. `models/examples/fitted_mrna_start.toml` gains the `k_basal` group (N32); its sha256 is mapped
  so that old runs rebuild.
- **V73, owner decisions 2026-12-22.** Parameter groups with no parameter in the network are removed before the
  bound rules are evaluated (no evaluation after a failure). A group with no structural effect is not estimated and
  is listed as `removed_parameters` in metadata.json and the bundle manifest (`c_k` without kinases; `tf_scale`
  without TF edges, kept as a constant). Every prior is truncated to its bounds and must keep 95 % of its mass
  inside them, the shipped priors included (no exemption), and `waiver` is now an error (breaking for priors files
  with a waiver). The shipped c_k prior failed that check for any KinOpt β away from the box's middle
  (`design_range/4` makes the box ±2 sd). Its width is now `"design_range/4_within_bounds"`:
  `min(range/4, distance to the nearer bound / 1.96)`. The prior files' sha256s are mapped, so old runs rebuild
  from their own `priors_resolved.csv`. New opt-in option `noise = "data"` (with `noise_sd_file`, written by a study):
  observations weighed by 1/sd² from the data's own sd; the default `uniform` is unchanged.
- **Study folders** (`phoskintime.study`; `phoskintime study init|check|run`; owner decisions 2026-12-21). One
  folder holds `config.toml` (with a `[study]` table), `mechanism.toml`, `data.xlsx` (and/or ptmcurve bundles) and a
  ptmweave network, and paths are relative to the folder. Docs: Documentation, "Study folders".
  - Sources:
    - Sheets are mapped through `[[observables]] sheet / bundle / where` (new keys, read only by the study).
    - Each layer has one source; ambiguity is an error.
    - Each source declares `time_unit` and `value_type` (the `meta` sheet, a bundle's `metadata.json`,
      `[study.sources]`). A missing or conflicting declaration is an error, and every conversion is recorded.
  - Raw data only: every replicate and condition. A ptmcurve bundle contributes its `observations.csv` rows with
    `used = true`. An intensity bundle's fold changes are taken over the same replicate's observation at the
    reference time (`contrasts.csv` `ref_time`, else `statistics.ref_time`). `curves.csv` and `series.csv` are not
    read.
  - Identifiers: data and network are joined only on ptmweave's canonical id (`P04637-S-15-phospho`). A `ptm_id`
    wins over the readable columns; a mismatch is an error. Gene names are display only.
  - The ptmweave adapter takes the kinase → phospho-site and TF → gene edges. It reports phosphatase edges, other
    PTM types and protein–protein edges, and it lists unmatched entities and the network files' sha256.
    Ids from gene symbols come from `phoskintime study map` (ptmweave map ≥ 0.2.0, run as a command): unmapped
    entities are listed with ptmweave's status and reason, two entities with one id are an error.
    Scores are read with the manifest's `score_kind` per source (a source without one is an error) and are never
    weights. The adapter is tested against ptmweave 0.2.0's example network (copied into
    `tests/fixtures/ptmweave_example_network`).
  - A study without a network (`network = "none"`) is labelled "no network". Its entities come from the data (new
    option `entities_from = "data"`). Its dynamics are written in the mechanism file: `study init --no-network`
    writes constant synthesis and the per-site basal inflow, and the engine adds neither.
  - The run records the study in `metadata.json` (`study`, `run_label`). The bundle carries the folder under
    `provenance/study/`, and its manifest has a `study` entry with the sha256 of every file. This fits bundle
    schema 1.6, so there is no contract change.
- **Replicates.**
  - An optional `Replicate` column in the MS and RNA inputs: each replicate is an observation of its own (the
    duplicate-key rule includes it).
  - The initial state, the drives and the bounds take the replicate means, and the loss uses every replicate row.
  - Inputs without the column are unchanged.
- **A model without kinases** builds and runs: a parameter group with no element needs no bounds, and the kinase
  drive, the parameter table and the steady-state tables accept none. Runs with kinases are unchanged (KNOWN_ISSUES
  V73).
- Proposals, with no change to those tools: ptmcurve canonical ids, phoskintime-models on study folders, KinOpt and
  TFOpt reading ptmweave networks (`docs/Documentation/decisions/study/`).

- **Round 4 (owner review 2026-12-21).**
  - The evaluation budget scales with the estimated parameters (`fit_evaluations_per_parameter`, 100: sbmlsim's own
    rule, so earlier fits are unchanged; `fit_max_evaluations` sets a fixed budget). A start that uses it up has the
    status `budget_exhausted` ("budget exhausted, not converged") in `multistart_summary.csv`, `metadata.json`
    (`multistart.budget_exhausted`, `multistart.evaluation_budget`) and the console, and is never selected.
  - `phoskintime convert-times --check`: a dry run that writes nothing and checks that every value is identical
    before and after the conversion.
  - A mechanism file may declare `[mechanism] initial_condition_policy`, the start its formulas need. It is used
    when the run leaves the policy at its default. Both `activator_repressor` examples declare `"data"`, so they run
    with the default `per_layer`. Their sha256 changed; a run that recorded the earlier file rebuilds from the
    current one (`fit.problem.SHIPPED_FILE_SHA256`):

    | File | sha256 recorded by the run | sha256 now |
    |---|---|---|
    | `models/examples/activator_repressor.toml` | `a7db6224992fb2015f02a2a2b88b95b767cb16280bfba5ec7233fc67767774b4` | `9b1956fe2776b62b6d206e43d3bfdf7cda8c8c9777f7d5c44e265c9c98f98c27` |
    | `models/examples/activator_repressor_n2.toml` | `5f373f3043a6f37649b1a78a9617c519079e2d7cac0460382f69fa2be5661ca3` | `477988c1e872c7deaa16876f382edba47e50bd943ac889cedb293f37f0bd587e` |

  - Docs: when to try fitted R(0), and which configs and examples are reference-dataset specific
    (Run settings, "Reference-dataset and generic settings"); round-4 records in `docs/Documentation/decisions/round4/`.

- **The initial state is set per layer** (`initial_condition_policy = "per_layer"`, the new default; KNOWN_ISSUES
  N18, owner decision 2026-12-21). A layer measured at the first time starts at its measurement; a layer without one
  starts at its steady state under the current parameters at t₀ (the other states held). No later measurement is
  copied to t₀: the mRNA start used to be the 4-min value. The steady states are SBML initial assignments, solved
  symbolically per group of coupled free species (`exchange.rest_start`, SymPy), so both fit engines, the PEtab
  export and the simulator use the same start at every θ. A mechanism that computes a parameter from a free species'
  own initial amount (`models/examples/activator_repressor*.toml`) is refused under this policy, with an error naming
  `data` and `steady_state_all`. Opt-in: the per-protein group of SBML name `Rstart` fits R(0) of each gene without
  an mRNA point at t₀ (`models/examples/fitted_mrna_start.toml`). `initial_condition_policy = "data"` gives v0.7.1's
  start; a finished run rebuilds with its own policy. Bundles of per-layer runs are schema **1.6** (1.5 with the
  value `per_layer` of `initial_state.policy`); other runs keep their schema.
- **TFs without data in their own state get rate priors from the measured proteins** (`data_drive_fallback =
  "state"`, KNOWN_ISSUES V29, owner decision 2026-12-21). A pilot fit, then per group A_i..D_i a lognormal centred
  at the geometric mean of the fitted rates of the proteins with data (not the data-driven TFs), with width their
  ln-sd (at least 0.25); the main fit starts at the pilot's optimum. The rule, the groups and the priors are in
  `metadata.json` (`unobserved`), the parameters are labelled "unobserved" in `parameter_status.csv` and the
  bundle's parameter tables, and their profile widths are recorded. `unobserved_rate_prior = "file"` keeps the
  prior file's priors. They start at rest (per-layer rule).
- **SQUAREM acceleration of the empirical-Bayes outer loop** (`empirical_bayes_acceleration = "squarem"`, opt-in;
  KNOWN_ISSUES N33, owner decision 2026-12-21; Varadhan & Roland 2008, scheme S3): on the synthetic
  normal-normal test the plain loop needs 173 inner fits, SQUAREM 12, to the same fixed point.
  `empirical_bayes_max_iter` (default 50) sets the outer loop's limit.
- **KinOpt/TFOpt edge weights: the N32 rules** (owner decision 2026-12-21). Default λ stays 0, and every zero-weight
  edge is listed with its row (`metadata.json` `regulators.zero_weight_edges`). A negative kinase weight never makes
  a negative phosphorylation flux: `negative_kinase_weights = "drop"` (default; the edge is removed and listed),
  `"inhibit"` (it divides the site's drive; needs a mechanism such as T2) or `"keep"` (the former behaviour).
  Negative TF weights are repressors: `weight_smoothing_signed = "groups"` (new default) smooths activators and
  repressors within their own sign group, signs never flip. `weight_smoothing_kin_source = "data"` (opt-in) sets λ
  per site from the spread of KinOpt's α across its starts, λ_r = v_r / (v_r + d_r); the TF side refuses it (TFOpt
  has no per-start results). A site whose kinase weights are all zero gets a fitted basal rate of an unknown kinase,
  `k_basal[<site>]` (`sites_without_kinase = "basal"`, default; a new group in the four shipped mechanism files, per
  site with `where = "no_kinase"`), or is excluded with its observations (`"exclude"`); its weights no longer become
  uniform. `kinopt_alpha_source = "ensemble_mean"` is the recommended setting (docs). A network without a negative
  kinase weight or an all-zero site computes what it did (goldens unchanged); runs made before the options rebuild
  with the former behaviour. The four files' sha256 changed; a run that recorded an earlier file (v0.7.x, or the
  skeleton-preset file) rebuilds from the current one (`fit.problem.SHIPPED_FILE_SHA256`):

  | File | sha256 recorded by the run | sha256 now |
  |---|---|---|
  | `models/distributive.toml` | `a699ca3954533e35f0a1cd974466510da940a06375ccdd6a416fcccfbb30f540` | `e9af5d5729500f0d4228967c8741cc83eb4e3f4c1066000a1165be37392e45fe` |
  | `models/distributive.toml` | `bf5d1ffd59f7d872ace660796da460f5ef772c1a76e372f23e6768b74714cb30` | `e9af5d5729500f0d4228967c8741cc83eb4e3f4c1066000a1165be37392e45fe` |
  | `models/sequential.toml` | `9cc6fc7b7359ea38f60f326f5e438e348aab2d034f9793b7ae7ba7557e101d56` | `b41aa9117f4ba55d4dc7b1cb06357a7dcb2f0fb71a16fa425650de60447ed7d8` |
  | `models/sequential.toml` | `54985d4e4261ffa8f6d97a2099df75fb293c3371e77897f0d4c328add19b7154` | `b41aa9117f4ba55d4dc7b1cb06357a7dcb2f0fb71a16fa425650de60447ed7d8` |
  | `models/combinatorial.toml` | `e78a8f227e3fe3d6043b47555355e76b62619a7ee57b1e31bacefea0db05147e` | `d919c6806cd1f6fe2fc7db00a1c2ad0214d47241db39acdd3a19be53c53b6157` |
  | `models/combinatorial.toml` | `45dfc31aab2b5a1da5be56e8d05efdfbfb871bc868c68d7ea6da9c4a9ef8b994` | `d919c6806cd1f6fe2fc7db00a1c2ad0214d47241db39acdd3a19be53c53b6157` |
  | `models/saturation.toml` | `aea966a8a8ecbf6eb9dd5a91ac07826c6fd204f79080d3146d432c0c8b18f5ba` | `532c84ebf6df12086bc6ca4b168a73c26910294810707707ff5579bf4e553c79` |
  | `models/saturation.toml` | `88e88e7136f75926b9b60f8cbfde57ce0d6d86cc2d763b83c899f1482e17e39c` | `532c84ebf6df12086bc6ca4b168a73c26910294810707707ff5579bf4e553c79` |
  | `models/examples/fitted_mrna_start.toml` | `14229763e0ca239838885aa53178ac66530fcfa58322e4bbac6d7ba07f436b1a` | `f2117d8a21a7a8eb6be25fd3db716fe73ee576c5765c7bb5d7dd3b94ac845a10` |
  | `models/distributive.toml` (k_basal prior, 2026-12-22) | `887f2fa1df6d0fdaa2f51342d5fb4b425f22a9b9649662709ff77986bd2b32f8` | `e9af5d5729500f0d4228967c8741cc83eb4e3f4c1066000a1165be37392e45fe` |
  | `models/sequential.toml` (k_basal prior, 2026-12-22) | `36fad44ac4b3ffc1d4a9a5a9a4e01ff8702ecf366f082ed15fcc825dfbada0ed` | `b41aa9117f4ba55d4dc7b1cb06357a7dcb2f0fb71a16fa425650de60447ed7d8` |
  | `models/saturation.toml` (k_basal prior, 2026-12-22) | `e1de9828128776f16649edbd3b49e473d0efb81240bfb6b011a99f3074dc069d` | `532c84ebf6df12086bc6ca4b168a73c26910294810707707ff5579bf4e553c79` |
  | `models/combinatorial.toml` (k_basal prior, 2026-12-22) | `19a2f0a64c9be1f81303527f1b889c5e55208f6660b3a4f07994e30fd47db340` | `d919c6806cd1f6fe2fc7db00a1c2ad0214d47241db39acdd3a19be53c53b6157` |
  | `models/examples/fitted_mrna_start.toml` (k_basal prior, 2026-12-22) | `0aad199451ba7956453a004358303f0d609b4861267da85ae05a36b3af2940e0` | `f2117d8a21a7a8eb6be25fd3db716fe73ee576c5765c7bb5d7dd3b94ac845a10` |
  | `configs/priors_lognormal.toml` (d2ad0a9) | `e92aac5896150e7ee934d8fc74de601c8cbab400be142eabf1936430284d00b2` | `3717444967d913974ea832841b21c4c86e0e4ce8cc29215ca1f1f8d75c95d3e2` |
  | `configs/priors_likelihood.toml` (d2ad0a9) | `42c74145fc7794acf91ec329e65fda029dd874b67f2059c1b46f33d6b6c85543` | `0584f9bb73a05343424ac7995462067603e8505a5ad5f95494207678be25fdbe` |
  | `configs/priors_lognormal.toml` | `b043607cc940593368a0edd8a73baaaef075d2f2de8e158b58128b14b824e98b` | `3717444967d913974ea832841b21c4c86e0e4ce8cc29215ca1f1f8d75c95d3e2` |
  | `configs/priors_likelihood.toml` | `59ba1dab2b404cf3b5ece19972c8bcdc290834cd7ba166e6161294deea268a14` | `0584f9bb73a05343424ac7995462067603e8505a5ad5f95494207678be25fdbe` |
- **Input handling, owner decision N37 (2026-12-21); breaking, see "Migrating from v0.7.1" below.**
  - **Time columns are named by their time** (`0`, `0.5`, `4`, `960`) in the MS and RNA files, in the unit of the new
    key `[networkmodel] time_unit` (`min`, the default, `h` or `s`; also `--time-unit`). Each header is matched to a
    time of its layer's grid in `[networkmodel.timepoints]` (minutes); the grids stay the declaration of what is
    simulated. A column off the grid, two columns of one time, and (under `fc_start`/`robust_fc`) no column for the
    first grid time are errors; a grid time without a column is a warning. Columns named `x1`, `x2`, ... are refused,
    with the command that converts the file.
  - **`phoskintime convert-times FILE --times 0,0.5,... | --grid protein [--conf] [-o] [--overwrite]`** (and
    `api.convert_times`) converts a file in the old layout once: `x<i>` (and `x<i>_<suffix>`) becomes the i-th time,
    every value copied as written. Read back, the converted file gives the same tables as the old file read by
    position.
  - **`input_strictness` defaults to `strict`** and `legacy` is removed: the config key and the flag refuse it. The
    rebuild of a run made with v0.7.1 or earlier still reads its inputs with `legacy` (positional `x` columns
    included), so old runs rebuild unchanged.
  - **Relative paths in `config.toml` resolve against the config file's folder**, `output_dir` included
    (`config_loader.CONFIG_RELATIVE_KEYS`; `[paths] data_dir` too). Paths on the command line stay relative to the
    working directory. The shipped `configs/config.toml` now names `../data/...`, `../results_...`; the example
    project and tutorial 12 write paths relative to the project.
  - `phoskintime prep` writes `input1.csv` (and the `_wstd` file) with the protein grid's times as headers (`0_std`,
    ... for the deviations) and `input3.csv` with the contrast's minutes (`Hr8vsCtrl` → `480`).
  - Results are unchanged: the tidy time of a value is the grid's own float, so the golden numbers are bit-identical.
    KinOpt reads `x1`..`x14` by name and does not read the new prep files yet; TFOpt reads by position and does
    (proposals in `docs/Documentation/decisions/N37_proposals.md`).
- **Migrating from v0.7.1.** (1) Rewrite relative paths in your `config.toml` relative to its folder (a config in
  `configs/` names `../data/input1.csv`); (2) convert each MS and RNA file once with
  `phoskintime convert-times data/input1.csv --grid protein --out data/input1_times.csv` (`--grid rna` for input3)
  and point `ms`/`rna` at the new files; (3) delete `input_strictness = "legacy"`. `phoskintime validate` reports
  what is left. Details: Configuration reference, "Migrating a config and its inputs from v0.7.1".
- **A mechanism file declares species of its own** (`[[species]]`, KNOWN_ISSUES V51, owner decision 2026-12-21):
  a drug, a ligand, a scaffold, one state per model with an initial amount (SBML species `sp_<id>`). Reactions of
  every scope list them among their reactants, products and modifiers; the new scope `per = "global"` runs a
  reaction once per model; rates and assignments read them as `{<id>}` (a rate that reads one without listing it
  gets it as a modifier). SBML, PEtab, SBGN (a simple chemical) and the Explorer (group "Declared species") carry
  them. Example `models/examples/drug_inhibitor.toml`: a kinase inhibitor cleared over time that inhibits every
  kinase and speeds the decay of the unmodified form. The shipped files are unchanged.
- **`process_and_scale_raw_data` refuses more time columns than time points** (KNOWN_ISSUES V14, owner decision
  2026-12-21): an `InputError`, as the readers raise, where the surplus columns were dropped silently. The readers
  already refused such files, so runs are unchanged.

### Mechanism format 2 and multi-condition fits (prepared as 0.7.2 on 2026-12-20, not released then)

### Multi-condition runs after the fit (no-hardcoding round 3)

- **Every step after the fit runs with several experimental conditions** (KNOWN_ISSUES V58, owner decision "finish
  multi-condition after the fit"). The kinetics are shared, so profiles, the Laplace posterior, MCMC and
  empirical-Bayes pooling run on the joint objective, the sum over the conditions the fit minimised (no condition is
  fitted on its own); the sensitivity analysis, the time-resolved export and the exports after the run run per
  condition, each with that condition's drive, initial state and perturbations at θ̂, into `conditions/<id>/`.
  `normalize_fc_steady` divides each condition's series by its own t = 0 value, and a data-driven TF follows each
  condition's own data (`model_inputs.csv` gets a `condition` column; a condition without the TF's data is refused
  at build, naming it). A single-condition run is unchanged, file for file.
- **`initial_condition_policy = "steady_state_all"` with several conditions** (KNOWN_ISSUES V62, fixed; owner
  decision 2026-12-20): every condition starts from its own rest point, its own drive held at t0 and its
  perturbations applied, as each condition's objective does. The run's PEtab problem has a pre-equilibration
  condition `pre_<id>` per condition (`preeq_flag` 1, the condition's drives, perturbations and initial state), named
  by its measurements' `preequilibrationConditionId`; a species whose initial amount differs between the conditions
  is set there and left empty (NaN) in the condition's own row. sbmlsim's cost of the exported problem equals the
  multi-condition objective to 1.6e-11 relative (`tests/test_multicondition_petab.py`). The run records each
  condition's rest point (`conditions/<id>/initial_conditions_steady_state.csv`, metadata
  `pre_equilibration.conditions`).
- **`phoskintime export webapp --condition <id>`**: the web app of one condition of a multi-condition run (default
  folder `<run>/conditions/<id>/webapp`); without it such a run is refused, naming its conditions.
- **Bundle contract 1.5**: `kinase_activity` and `steady_state` have a nullable `condition` column. Only a run over
  several conditions is written as 1.5 (its rows carry their condition); every other run is written as 1.3 or 1.4,
  byte-identical. `bundle verify` and `api.read_bundle` read 1.0 to 1.5. Published by `pixi run build-contract`.
- **The State-reference check (V55) runs for every condition at build** (KNOWN_ISSUES V59): each condition's State
  rows against its own data initial state; the error starts with the condition's id.
- **A condition's `remove_edge` has `phoskintime simulate`'s meaning** (KNOWN_ISSUES V61, owner decision): the
  removed edge's contribution is lost and a TF input keeps its degree (before, a condition recomputed the degree, so
  the remaining TFs took over the removed one's share); `renormalise = true` is accepted in a condition with the
  experiment's meaning (refused on a λ-4 fitted row). Under λ option 4 a parameter update no longer writes a removed
  edge back. This changes the objective of a multi-condition fit whose conditions remove a TF edge (new in this
  branch, in no release).
- New library entry points: `sim.time_resolved.load_run_conditions`, `run.conditions_run.sensitivity`,
  `data.tf_orphans.condition_drive`, `data.conditions.per_condition`,
  `fit.problem.refuse_unreferenced_state_rows_per_condition`; `uncertainty.sensitivity.run_sensitivity_analysis`
  takes `hook=None` (today's behaviour when omitted).

### Removing an interaction: lost or taken over (no-hardcoding round 3; KNOWN_ISSUES V56 fixed)

- **`remove_edge` keeps its meaning, and says so** (owner decision, 2026-12-20): by default the removed kinase's
  (or TF's) contribution is lost, the knockout meaning. The other edges of the row keep their weights exactly as the
  model has them, under λ option 4 too (their `v / Σ_row v` still counts the removed edge's v, which keeps them at
  their fitted values), and a TF input keeps its degree. Unchanged results: the default SBML is the text the code
  wrote before, bit for bit (`tests/test_remove_edge_renormalise.py`).
- **New option `renormalise = true`** (`Perturbation("remove_edge", ..., renormalise=True)`, `"renormalise": true`
  in an experiment spec): the other edges of the row (the site's kinases, the gene's TFs) take over the removed
  edge's share. Each remaining weight is multiplied by `Σ_row |w| / Σ_rest |w|` (signs kept), so the row keeps its
  total Σ|w| (a TF input's degree; under λ option 4 the row's scale s, i.e. the shares renormalised over the edges
  that remain). The factor is an assignment rule of its own (`renormalise_<rule>`), so it follows posterior draws.
  An edge that is the only one of its row (or whose other edges all have weight 0) is refused with renormalise.
  Available in the spec file (`phoskintime simulate run --spec`), the library (`sim.experiments`,
  `api.simulate`), the Explorer (an "others take over" box beside each removed interaction) and the web app's
  structural variants (`--remove-edge renormalise:K->site`, `renormalise:tf:T->gene`). The spec and the experiment
  bundle record it when it is true; a spec written before reads and writes back to the same text. A condition of a
  multi-condition fit refuses it (KNOWN_ISSUES V61). Docs: [In-silico experiments](docs/Documentation/experiments.md).

### The objective's rows (no-hardcoding round 3; KNOWN_ISSUES V60 fixed)

- **PhosKinTime's own objective computes the structure of its data rows once** (owner decision, 2026-12-20).
  `fit.objective_np.RowPlan` holds, per layer, each row's state positions, mask, reference and normalisation;
  an `Objective` computes it at its first evaluation and reuses it (`Objective.row_plans`; each condition of a
  `MultiConditionObjective` has its own). It is computed again when the loss data's structure changes: an entry
  replaced, or an index array or list changed in place. The arithmetic is the same operations in the same order, so
  every number is bit-identical: `tests/test_objective_rows_bit_identical.py` compares `float.hex` of the objective,
  its terms and breakdown, and the predictions, at 22 θ per case (θ_start, the golden θ, 20 seeded draws inside the
  bounds) for the four families, the State-pattern and `[[observables.states]]` paths, observation scale and offset,
  species templates and two conditions, against records captured at 9818788 (`tests/golden/objective_rows/`). The
  golden records, a profile walk, the Laplace posterior, the MCMC target at 700 chain points and the rebuild check of a
  run folder made at 9818788 are unchanged (`==`).
- One evaluation (`Problem.value`, synthetic network, busy machine, load 4–13 on 48 cores; not the release
  benchmark): 25 proteins 0.050 → 0.013 s (`tools/bench_network.py --shape B`), 100 proteins 0.22 → 0.058 s; the
  simulation is now most of it. The sbmlsim fit does not use this objective.

### Steady states by simulation to rest (no-hardcoding round 3; KNOWN_ISSUES V57 fixed)

- **A steady state is now simulated to rest by default** (owner decision 2026-12-20). Under
  `initial_condition_policy = "steady_state_all"` (and for a model without data that starts at its steady state)
  the SBML model, held at t0, is integrated forward until max |dy/dt| <= `steady_state_tol` (the absolute maximum
  norm of the right-hand side, the acceptance rule of v0.7.x, default 1e-8, unchanged). New `[networkmodel]` keys,
  each with a command-line flag; none is in `config.toml`:
  - `steady_state_method`: `simulation` (default) | `simulation+newton` (then a Newton polish on the
    conservation-reduced system, kept only if it lowers max |dy/dt|, stays non-negative and keeps the conserved
    totals) | `newton` (roadrunner's Newton solver alone, v0.7.x). A finished run that did not record the key is
    rebuilt with `newton`, as it ran.
  - `steady_state_max_time` (default 1e7 min of model time) and `steady_state_wall_time` (default 60 s): a model
    that does not come to rest is refused with an error naming the model, the method, the limit, the time reached,
    the last max |dy/dt| and the key to raise, instead of stalling. `System.steady_state_y0` raises
    `SteadyStateError` (a `RuntimeError`) with that message.
- **No call of roadrunner's full Jacobian.** The stability check of a steady state and the rest report
  (`metadata.json` `pre_equilibration`) use a central-difference Jacobian of the SBML rates, of the
  conservation-reduced system with conservation laws, up to 1000 states and within the wall-time limit; past either
  it is skipped and the record says so (`eigenvalues`). `getFullJacobian` did not return within 4 minutes on the
  116-state combinatorial benchmark model with libroadrunner 2.12.0.dev757; with the current 2.12.0.post0.dev793 it
  returned in under a second on the same model.
- **The method of each steady state is recorded:** `SbmlModel.last_steady_state` (method in words, final max
  |dy/dt|, model time reached, wall time, steps, the polish, the stability check), `metadata.json`
  `pre_equilibration.steady_state`, `model.steady_state_method` (now the configured method, for example
  `simulation, full system (no conservation laws)`), and the run log (INFO at a model's first steady state and when
  the method changes). The steady-state summary has a `method` column in `steady_state_protein_summary.csv` and its
  record in `steady_state_summary/steady_state_method.json`, with the convergence check of the 14-day simulation's
  end against `steady_state_tol`.
- **What moved:** on the synthetic example under `steady_state_all` at θ_start, the rest point moved by at most
  1.8e-7 (saturation; 1.4e-8 to 5.9e-8 for the other families) and the objective by at most 3.2e-9 relative. Every
  golden test is unchanged (none of them computes a steady state).
- New module `phoskintime.networkmodel.sim.steady`; tests `tests/test_steady_state_v57.py` (a 116-state
  combinatorial model under each method, the time limits on a model that never comes to rest, the polish on and off,
  the record, the options) and the conserved-pool tests of `tests/test_conservation.py` (every method; a naive
  Newton step is singular there).

### Round-3 fixes: MCMC seeds, the prior's structure, the Newton steady state (KNOWN_ISSUES V63, V64, V65 fixed)

- **A seeded MCMC run is reproducible** (V63). zeus draws from numpy's global stream and, in `DifferentialMove`,
  from Python's `random.sample`, which the run never seeded, so two runs with one seed gave different chains. Each
  chain now seeds both global streams from its own `numpy.random.Generator` (seed + 1000 k + rank, the one that
  draws its start) and the number of saved steps, and restores them after the chain
  (`uncertainty.posterior_zeus.zeus_streams`). The chains for a given seed differ from before; the target
  (`LogPosterior`) is unchanged. `tests/test_mcmc_reproducible.py`.
- **The prior's group structure is built once per prior** (V64). `fit.priors.PriorPlan` holds the rows per family,
  scale and group with their centre and width arrays, `n_free` and the constant of `neg_log_density` per strength; it
  is built again when the rows change (a new prior from `replace`, `with_pool_values` or `independent`, as empirical
  Bayes makes; `Prior.forget_plan` after an in-place edit). Every number is bit-identical: `float.hex` of the term,
  the density, the residuals and the objective's terms over 14 priors at 22 θ (`tests/golden/prior_groups/`,
  `tests/test_prior_groups_bit_identical.py`). The prior term at 100 proteins: 1.9 → 0.24 ms per evaluation (one
  evaluation 57 → 55 ms; load 2.5–3 on 48 cores; not a benchmark).
- **`steady_state_method = "newton"` only rebuilds old runs** (V65, owner decision 2026-12-20). A run that did not
  record the key still rebuilds with v0.7.x's roadrunner Newton solve, exactly as it ran; a new run cannot select it:
  the config key, `--steady-state-method` and the library (`sim.steady.SteadyStateOptions`, `run.options.effective`)
  refuse it with a message that names the default `"simulation"` and `"simulation+newton"`.
  `tests/test_steady_state_v65.py`.

### Round-3 fixes from the full suite (KNOWN_ISSUES V67–V70 fixed)

- **A fitted weight-smoothing λ acts in the run** (V67). Since the runner reads the model's conservation laws before
  the first parameter update, the SBML model it kept had no λ parameter, so `weight_smoothing_estimate` fitted with
  the unsmoothed weights and the rebuild (which applied λ) disagreed. λ is now in the model whenever the smoothing
  targets are, 0 until the first update. Fits with `weight_smoothing_estimate` change; no release had the bug.
  `tests/test_smoothing_model_order.py`.
- **Models built in threads keep the process's locale** (V68). libSBML and roadrunner switch to the C locale while
  they build; two threads building at once (the sensitivity pool) could leave the process in it, so later text was
  decoded as ASCII. Every build in `sim.simulate_sbml` holds one lock. `tests/test_sbml_build_locale.py`.
- A test asked a solve from the rest point to stay within 1e-6 of it, Newton's precision (V69). Under the default
  `steady_state_method = "simulation"` the rest point is accepted at max |dy/dt| <= `steady_state_tol`, about
  1.1e-6 from the exact one on that network; `tests/test_s6_end_to_end.py` now takes the bound from the run's own
  record. The library is unchanged.
- **New `[networkmodel]` key `fit_max_evaluations`** (`--fit-max-evaluations`; V70): the evaluations one
  least-squares fit may take (`max_nfev`), 0 (the default) for sbmlsim's 100 per estimated parameter. The library's
  behaviour is unchanged; the shared synthetic test fit (`tests/cov_analysis_helpers.py`) sets 20000 (owner decision
  2026-12-21).
- **The golden and bit-identical records hold on every CPU** (V70). numpy's `exp` and `log` differ in the last bit
  between AVX512 and AVX2 CPUs, so on GitHub's runners a start value of 1.0 came out as 1.0 where the records, made on
  an AVX512 machine, hold 0.9999999999999999. The export and likelihood goldens now compare numbers within 1e-12
  relative or 1e-15 absolute, as the mechanism golden does (text stays exact; TSV cells and `;` lists are compared
  number by number). The two bit-identical refactor records (prior groups, objective rows) are checked at the CPU
  dispatch target they were captured at (numpy's highest, `tests/golden/cpu.py`: a newer AVX512 CPU runs numpy's
  `AVX512_ICL`/`AVX512_SPR` loops and gives other start values) and skipped on others: there `two_conditions` differs by up to
  1.7e-10 relative at random θ. The synthetic network's MS file is checked by a hash of its values rounded to 12
  digits. The help-text checks strip the colour codes typer adds on GitHub Actions. A capture that times out (600 s,
  was 1800 s) reports the child's whole output: on CI every objective-rows capture printed a traceback and hung, which
  did not happen here.

### SBML ecosystem update (no-hardcoding round 2)

- **The SBML ecosystem moves to its latest releases** (PyPI and the roadrunner-wheels index, 2026-12-20), in
  `pixi.toml`, `pyproject.toml` and `pixi.lock`: sbmlsim 0.81.0 → 0.84.0, sbmlsim-core 0.93.0 → 0.99.0, sbmlutils
  0.24.0 → 0.28.0, sbml2cellml 0.6.0 → 0.7.2, libsbgnpy 0.7.3 → 0.8.0, libroadrunner 2.12.0.dev757 →
  2.12.0.post0.dev793 and, in the `amici` feature and extra, amici 1.2.0 → 1.3.0. New in the lock: sbml4humans
  0.20.0 and defusedxml 0.7.1 (sbmlutils); libsbgnpy uses httpx2 instead of requests. The other pins (libSBML
  5.22.0, libSEDML 2.0.34, pymetadata 0.10.0, sbmlode 0.3.4, libCellML 0.7.2, PEtab 0.11.0, pyPESTO 0.8.0, fides
  0.8.2) were already the latest.
- **The exported SBML is written by sbmlsim-core's Rust writer** (owner decision, 2026-12-20). From sbmlutils 0.26
  on (with sbmlsim-core 0.97 or later) `create_model` writes through it: each number is written with its shortest
  round-trip representation (0.10000000000000002, 0.009999999999999998), where libSBML wrote 15 significant digits
  (0.1, 0.01). Every model, and every simulation of it, changes in the last digits; no text changes. The golden
  records were re-recorded with `python -m tests.golden.capture`, `capture_exports` and `capture_likelihood` (two
  captures byte-identical). Largest relative difference, old → new, over the four families:

  | Golden record | Changed | Max relative difference |
  |---|---|---|
  | `v0_7_1/*/sbml.json` (parameter values read back from the SBML) | 17 of ~780 numbers per family | 1.7e-16 |
  | `v0_7_1/*/rhs.json` (y, dy/dt, Jacobian) | y, dy/dt and the Jacobian | 5.2e-15, 5.9e-14, 1.4e-12 |
  | `v0_7_1/*/objective.json` | 10 of 88 | 9.3e-14 |
  | `v0_7_1/*/observables.json` | 114–125 of 432 | 4.5e-12 |
  | `exports/*/petab.json`: `model.xml` | 17 (linear) and 22 (log) numbers | 1.9e-15 |
  | `exports/*/petab.json`: `phoskintime_reference.tsv` | 114–125 of 483 | 4.5e-12 |
  | `exports/*/petab.json`: `phoskintime_reference.json` | objective, data term, breakdown | 9.3e-14; `rhs_check.max_abs_rhs_error` 2.2e-16 → 0 |
  | `likelihood/*/likelihood_*.json` | objective and breakdown at both θ, and the PEtab files as above | 2.4e-13 (objective), 4.5e-12 (files) |

  Unchanged: `bounds.json`, `s_rates.json`, and the PEtab tables, YAML and conditions. The sim conformance records
  (`phoskintime/networkmodel/sim/golden`) pass unchanged and were not re-recorded. Three objective values pinned in
  tests were re-recorded for the same reason (each reproduced bit for bit with libSBML's writer):
  `tests/fixtures/multicondition_golden/single_condition.json` (objective 19042.84092144981 → 19042.840921448445,
  7.2e-14), the kinase-only pins of `tests/test_dirichlet_weights.py` (1.1e-14 and 2.7e-15) and the State-reference
  pins of `tests/test_state_reference.py` (1.7e-14).
- **The design-file parity test takes 1e-9 with the new writer** (owner decision, 2026-12-20).
  `tests/test_design_file.py::test_parity_with_score_designs` asks the design-file scorer (`design_file.score`,
  central differences on the design's simulation grid) and `experiment_design.score_designs` (central differences
  on the solver times) for the same Δ log det F to 1e-10 relative. With libSBML's numbers they agree to 1.1e-11; with
  the Rust writer's, 4.9e-10 at the same θ̂ and 5.7e-10 at the new θ̂ (5.316174766660424 against
  5.316174763622932). Bisected: sbmlsim-core 0.99 alone keeps 1.1e-11; sbmlutils 0.28 with it (the writer) gives
  4.9e-10; sbmlsim 0.84 and libRoadRunner change nothing. The owner accepts the difference: the test's tolerance
  is 1e-9 relative (it was 1e-10), with these numbers in its docstring.
- **The two fit engines are compared from the same starts** (owner decision, 2026-12-20).
  `tests/test_fit_pypesto.py::test_pypesto_fit_records_resumes_and_matches_sbmlsim` (`PHOSKINTIME_E2E=1`, amici
  environment) compared the best objectives of a 2-start pyPESTO fit and a 2-start sbmlsim fit, whose starts differ
  (pyPESTO 0.1026 and 0.1079, sbmlsim 0.1077 and 0.0790). It now starts pyPESTO (fides) from each start of the
  sbmlsim fit (`set_x_guesses`; the problem's tables and model math are the same in both runs) and compares start by
  start, with the same tolerance, 1e-3: start 0 reaches 0.10794482 in pyPESTO and 0.10772628 in sbmlsim, start 1
  0.07899341 and 0.07899100. No library change.
- **sbmlsim-core 0.94 changed the course of the shared synthetic test fit; the writer change brings it back.**
  CVODES's first automatic step no longer depends on the output grid (sbmlsim-core 0.94.0). With libSBML's numbers,
  both repeats of `tests/cov_analysis_helpers.synthetic_run` (`log_fc_gaussian`, `priors_likelihood.toml`, seed 3)
  ran into sbmlsim's 3300-evaluation limit (100 per parameter, sbmlsim's default) and the run stopped with "All 2
  sbmlsim repeats failed" (62 setup errors in the suite). With the Rust writer's numbers both converge, at the
  default limit: repeat 0 RelativeParamTolerance after 151 evaluations, cost -109.6893721907; repeat 1
  RelativeCostTolerance after 205, cost -152.2013634081 (sbmlsim-core 0.93 with libSBML's numbers: MaxEvaluations at
  3300, -109.6901075298; RelativeParamTolerance after 802, -152.2013926817). The test helper is unchanged; limits of
  5000, 10000 and 20000 give the same repeats, so no evaluation limit was raised (owner decision, 2026-12-20).
  Such fits turn on the last digits of the model's numbers.
- **libRoadRunner's full Jacobian changes where a state is zero; the combinatorial golden is re-recorded** (owner
  decision, 2026-12-20). Its 4th-order finite differences used the absolute step 0.02 when the state is zero; the
  new build (roadrunner PRs #1495/#1496) uses a small near-zero step. In `v0_7_1/combinatorial/rhs.json`, the one
  entry of that kind, `J[5][4]` = ∂(dR_B/dt)/∂M_A_3 at M_A_3 = 0, moves from -0.4044442476816235 to
  -0.4044444384337315 (4.7e-7 relative); a converged central difference gives -0.40444444444472555, so the new value
  is 33 times closer. PhosKinTime reads that Jacobian for the stability of steady states and in the golden record;
  the fit does not use it.
- The `amici` environment installs conda's `binutils` on linux-64: CMake takes `ar` and `ranlib` from the
  compiler's folder before the system's, and AMICI 1.3.0 did not build with a system whose `/usr/bin/ranlib` does
  not run. AMICI 1.3.0 builds in `pixi install -e amici`.
- **`validation/petab/` moves to the main environment's AMICI versions** (owner decision, 2026-12-20; no-hardcoding
  round 3): amici 1.2.0 → 1.3.0, petab 0.10.0 → 0.11.0, python-libsbml 5.21.2 → 5.22.0 (now pinned there),
  pyPESTO 0.8.0 and fides 0.8.2 unchanged, Python 3.12 kept; conda `binutils ==2.46.1` added on linux-64, as in
  the `amici` feature (amici 1.2.0 from the old lock could not build a model on a machine whose `/usr/bin/ranlib`
  does not run). Its lock was regenerated; no other package changed. `smoke_test.py` and `compare_amici.py` needed
  no change. The smoke test gives the 2026-11-28 numbers (status 0, max |y − analytic| 1.2071007970959613e-08,
  f −12.460762442095907; k1 0.30000000151, from a random start). On a synthetic example run, the compare's forward
  check (max relative difference 1.02e-7) and objective at θ̂ (difference 4.9e-9 to PhosKinTime's data term) are
  identical to every digit under amici 1.2.0 and 1.3.0; README and `smoke_test_result.json` updated.
- The Explorer's scenario check (`app.explorer`) asks sbmlutils for libSBML's full verdict
  (`ValidationOptions(backend="libsbml")`): sbmlutils 0.27 made a partial Rust check the default.
- Tutorial 12 counts the model's elements with `sbmlutils.native.inspect_document` (`sbmlutils.report` was removed
  in sbmlutils 0.25).
- Credits: `exchange.credits` names the new versions and their release DOIs (sbmlutils 0.28.0, libsbgnpy 0.8.0,
  sbml2cellml 0.7.2, sbmlsim 0.84.0, and libSBML 5.22.0, the pinned version, where it still named 5.21.2), each
  checked on Zenodo and DataCite. sbmlsim-core is named in one version, the pinned one, in `TOOLS` and `REFERENCES`
  (it said 0.58.0 in one and 0.93.0 in the other). The docstrings, `cite.md`, `standards.md`, `index.md`, the
  README, THIRD_PARTY.md, `docs/references.toml` and the References page follow.

### Library interface

- `phoskintime.networkmodel.run.api` has 24 new names, all wrappers of existing functions (no behaviour change):
  mechanism files (`load_mechanism`, `check_mechanism` with `MechanismCheck`, `explain_mechanism`,
  `convert_mechanism` 1 -> 2, `presets`, `skeleton_presets`, `parameter_table` with names, groups, units and tags),
  models without data (`build_model`, as `phoskintime build`, with `draw_from_prior`, `seed`, `priors`;
  `model_parameters`, `read_parameter_values`, `parameter_provenance`), problems and simulations (`load_problem`,
  `load_model`, `experiment_preset`, `read_experiments`, `write_experiments`), exports (`export_sbml`,
  `export_petab` of a run folder or of a problem, one or several conditions), bundles (`read_bundle`,
  `inspect_bundle`, `bundle_contract`) and the θ of v0.7.x (`theta_v07_names`, `remap_theta`). Every name is pinned
  in `tests/test_stable_api.py` (names and parameters).
- The Library page (`docs/Documentation/library.md`) shows every function in an example; `tests/test_api_examples.py`
  runs the examples (without `data/`) and the docstring examples of the interface and of `fit.noise`,
  `fit.dirichlet`, `model.parameterisation`, `model.form_table` and `model.theta_v07`.
- Docstrings: complete Args/Returns/Raises in `fit.noise`, `fit.dirichlet`, `model.parameterisation`,
  `model.conservation`, `model.edges`, `model.templates`, `model.form_table`, `exchange.petab`,
  `exchange.petab_conditions`, `model.explain`, `model.provenance`, `model.unfitted` and `model.theta_v07`, with
  references by DOI (PEtab, SBML Level 3, Dirichlet and Gamma sampling, mass action, Michaelis-Menten and the
  quasi-steady-state assumption, conservation laws, Laplace noise, softplus and logit coordinates, PCHIP, D- and
  Ds-optimal design). Docstrings only: the code is unchanged.
- `docs/reference.md` lists `model.explain`, `model.provenance`, `model.theta_v07`, `exchange.petab_conditions`,
  `model.form_table`, `model.templates`, `model.edges`, `model.conservation` and `fit.dirichlet`.
- Every command has a function: `run.api` gains `resolved_bounds` (`bounds show`), `compare_runs` (`compare`),
  `analyses` and `analyze`, `exports`, `export` and `export_standards`, `load_draws`, `read_experiment_bundle`,
  `compile_web` and `conformance` (`simulate`) and `write_synthetic_bundles` (`bundle create --synthetic-fixtures`),
  all wrappers of what the command runs. `api.CLI_EQUIVALENTS` maps each command (visible or hidden, every
  analysis, export format and `simulate` subcommand) to its function, or records why it has none (`app`, `prep`,
  `clean`). `tests/test_cli_equivalence.py` fails when a command is missing from it, and runs each command and its
  function on the same input and compares the files written or the values printed; the `run` comparison runs with
  `PHOSKINTIME_E2E=1`. The Library page shows the table and a section on what phoskintime-models needs.
- References: every DOI the code cites (65 works) was resolved in OpenAlex, DataCite for the Zenodo releases, and
  checked against its citation; the set is `docs/references.toml`, rendered as the page References in the code
  (`docs/Documentation/references.md`), with four citations that have no DOI and why. `tests/test_references.py`
  fails when the code cites a DOI that is not in the file. The docstrings, `cite.md`, `index.md` and the README now
  cite the pinned releases of sbmlsim (0.81.0), sbmlutils (0.24.0), pymetadata (0.10.0) and sbmlode (0.3.4), as
  `exchange.credits` does, instead of older ones.
- `model.templates`: the saturation family's rate laws S·P/(1 + P) and C·R/(1 + R) are named as what they are,
  rectangular hyperbolas in the dimensionless amount with the half-saturation fixed at one unit, not
  Michaelis-Menten kinetics with a Km of its own (docstring only).

### Named parameters (no-hardcoding run, phase 1)
- **θ is ordered and named by the model's parameter table.** A mechanism file declares the groups it has, in any
  order and any subset; a group exists only if the file declares it (T3 no longer carries the placeholder
  `tf_scale`). A file whose rate, assignment or initial formula reads a preset group it does not declare is refused
  with the line and a fix. The four shipped families keep v0.7.x's groups and order, so their θ, names, bounds,
  SBML, objective and exports are bit-identical (golden tests).
- `params.Layout` (group → slice, with `scalars`, `tagged()`, `one()`); `System.update` and `System.private` work
  for any group; the zero-influence mask, the result tables, insights, posterior jobs, the bundle and the sampling
  gains read groups by name, tag and what they are per.
- **Deprecated:** `Problem.slices`. Use `Problem.layout`; `slices` returns the same object with a
  `params.SlicesDeprecationWarning`. `params.SHIPPED_GROUPS` is an alias of `PRESET_GROUPS`.
- `model.theta_v07`: v0.7.x's θ layout (`names`) and `remap` by name; `fit.problem.load_problem` reads a run's
  recorded arrays by name when only the order differs, and names the parameters when the sets differ.
- Priors files name any group the model has (a file's own groups, a global group by its id); an entry for a preset
  group the model lacks is ignored, any other unknown group is refused; pooling is refused for any global group.
- SBML units come from the table: the parameters of a dimensionless group are dimensionless (before: only
  `tf_scale` and λ, by name; the examples' own dimensionless groups were `per_min`).
- **Per-parameter parameterisation:** a `[[parameters]]` group may set `parameterisation = "log"`, `"softplus"` or
  `"logit"` (with `interval = [a, b]`, 0 ≤ a < b, bounds strictly inside); the others follow
  `[networkmodel] parameterisation`. Recorded in `model_spec/spec.json` (`coordinates`, only when a group sets one).
  `model.parameterisation.to_physical_np` / `to_raw_np` take the θ positions (`index=`).
- Insights name the fitted λ `lambda_kin`, not `lambda_kin[0]`.

### Layers and observation (no-hardcoding run, phase 2)
- **The fold-change floor and the mRNA reference are run settings**, defaulting to today's values:
  `[networkmodel] fc_floor` (1e-12, `data.baselines.FC_FLOOR`) and `rna_reference_time` (empty: the first RNA time,
  or the first protein time under `observable_reference = "control"`). The objective, the PEtab export (its
  formulas and the `R4_<gene>` event), the posterior ensemble, the experiment design, the sensitivity matrix and
  `model_trajectories.csv` read the run's values. A reference time that is not on the grids, or that contradicts
  `scaling_method = "fc_start"`, is refused. Models without data keep `FC_FLOOR`.
- **PEtab noise models: observation model `likelihood`.** Each layer's data have a noise distribution (`normal`,
  `laplace`) on a transformation (`lin`, `log`, `log10`), from its `[[observables]]` entry's `noise` /
  `transformation` or the run's `noise_distribution` / `noise_transformation` (defaults normal, log: then it is
  `log_fc_gaussian` bit for bit). σ_m is estimated or fixed as before. The PEtab export writes each layer's
  `observableTransformation` and `noiseDistribution` (`exchange.petab.noise_columns`) and the Jacobian constant
  (`likelihood_offset`); sbmlsim's −log likelihood of the export equals the objective plus it (relative ~5e-9 on
  the synthetic network). Parity tests against petab's `calculate_single_llh` and sbmlsim's `log_density`
  (`tests/test_noise_models.py`). Profiles, AIC/BIC (`compare`), the posterior and MCMC accept `likelihood`; the
  Fisher-information analyses (experiment design, sensitivity matrix, design report) accept it with normal-on-log
  noise only and stop otherwise; a design file still names `log_fc_gaussian` or `linear_fc_mse`. A noise model
  other than normal on log under `log_fc_gaussian` or `linear_fc_mse` is refused. Example:
  `models/examples/observation_noise.toml`. `phoskintime mechanism explain` shows a layer's noise model.
- **Normalisation, scale and offset of an observable** (`[[observables]]`): `normalise = "fold_change"`
  (default; `baseline = <time>` chooses the layer's time), `"relative"` (over `reference`, e.g. a site's occupancy
  fraction), `"absolute"` (needs unscaled data) or `"none"`; `scale` / `offset` name the file's own parameter
  groups (per global, protein or site), fitted like any group, so the observable is `scale · h + offset`. The
  objective, the likelihood rows (only a plain fold change drops its baseline rows), the PEtab export
  (`exchange.petab.declared_formula`, self-checked), the residual table and `model_trajectories.csv` follow it;
  `predict_observables` and `measure_trajectory` take `params` for the scale and offset. The posterior ensemble and
  the experiment design refuse what they cannot compute. A group the observables read is not "unused".
  Example: `models/examples/observation_scale.toml`; tests: `tests/test_observation_normalise.py`.
- **Each layer is optional (mRNA optional):** a file whose `[[observables]]` leaves a layer out does not observe
  it; its data are not fitted, exported or written to the trajectories (before: an incomplete `[[observables]]` was
  an error). Example: `models/examples/no_mrna_layer.toml`; `phoskintime mechanism explain` lists the layers not
  observed.
- **MS input: an optional `State` column** (KNOWN_ISSUES V51): empty is the site's marginal and reads bit-identical
  to a file without it; a row with a state (a pattern such as `S15:p+T18:p`) was refused here, until the state
  generator (phase 3a, below) fitted it.
- New golden record `tests/golden/likelihood/` (`tests/test_golden_likelihood.py`): `log_fc_gaussian` of the four
  families, both `noise_sigma` modes, objective and PEtab export, captured before phase 2 and kept bit-identical.

### Inputs and edges (no-hardcoding run, phase 4)
- **Edge sets in the mechanism file (`[[edges]]`).** A file declares named, weighted edge sets (source `input`,
  `kinase` or `protein`; target `kinase`, `protein` or `site`; inline or a CSV). Formulas of the target's scope read
  them with `sum(<id>, ({w}) * {source})`. v0.7.x's two networks are the built-in sets `site_kinases` (W) and
  `regulators` (the TF network), and every model has them without declaring them. The shipped files declare none, so
  their tables, SBML and golden records are unchanged. Example: `models/examples/ligand_receptor.toml`.
- **Global inputs:** `[[inputs]]` with `per = "global"` (kind `expr`, `table` or `pchip`) is one series for the
  model, the SBML boundary species `U_<id>`, read as `{input.<id>}` and usable as an edge set's source.
- **The drive's gain belongs to its input:** `[[inputs]] kinase_drive` takes `gain = "<per-kinase group>"` or
  `gain = "none"` (default: the group tagged `kinase_gain`, as before). A drive without a gain has no `c_k`, and the SBML
  export no longer refuses it. Example: `models/examples/drive_without_gain.toml`. Inhibit and knockout experiments
  still need a gain.
- **One adapter for the external network weights:** `data.weight_adapter` gives each built-in edge set's
  source-level and site-level β and their provenance. The tool names come from the file contract
  (`common/external_results.py`, unchanged). `build_run_system` and the prior's `c_k` centre read β through it, with
  the same values. The config keys (`kinopt`, `tfopt`, `weight_smoothing_*`, `lambda_kin`, `lambda_tf`) are unchanged.
- **λ option 4 (opt-in):** `[[edges]] id = "site_kinases"` with `weights = "dirichlet"` fits each site's kinase
  shares on a simplex (θ groups `v_site_kinases` per edge, `kappa_site_kinases`). The Dirichlet prior is centred on the
  given weights (floored), and the concentration κ is fitted with the file's prior (`fit.dirichlet`; the Gamma
  representation on ln v, checked against `scipy.stats.dirichlet`). It needs a priors file in mode `"likelihood"`
  with strength 1 and runs on the numpy objective (MCMC, MAP). The PEtab fits and export refuse it, and so do
  weight_smoothing_estimate and models without data. Example: `models/examples/dirichlet_weights.toml`.
  Today's λ options are unchanged and stay the default.
  - On the TF network too (owner decision, round 2): `[[edges]] id = "regulators"` with `weights = "dirichlet"` fits
    each gene's TF shares on a simplex over |w|, with its own κ (θ groups `v_regulators`, `kappa_regulators`). Each
    edge keeps the sign of its given weight and each gene its total |w| (its TF degree), so the TF input's
    normalisation is unchanged. An edge of weight 0 and a gene with one TF are not fitted. The PEtab refusals name
    the fitted sets. Example: `models/examples/dirichlet_tf_weights.toml`. Kinase-only λ option 4 and the presets
    are unchanged (objective bit-identical to c68487b; golden files).
- `[[inputs]]` ids other than `kinase_drive` are global inputs and need `per = "global"` (before: refused as an
  unknown id).

### Runs over several conditions (no-hardcoding round 2; KNOWN_ISSUES V49 fixed)
- **`phoskintime run` fits a multi-condition input set** (#82): `fit_sbmlsim.unsupported` no longer refuses several
  conditions, so both engines (sbmlsim and pyPESTO) fit the run's multi-condition PEtab problem, every kinetic
  parameter shared (owner's decision of 2026-12-02), and score every repeat with `MultiConditionObjective`.
- **The steps after the fit are per condition or refused** (`run/conditions_run.py`, new). Per condition, from the
  condition's own System at θ̂ and on its own time axis: `model_trajectories.csv` and
  `model_trajectories_dense.csv` (first column `condition`, the bundle's condition columns), the Fréchet distances
  (`conditions/frechet_by_condition.csv`; the selection row is their sum), residuals, goodness of fit, kinase
  activities, `diagnostics/`, S rates, trajectory features, the 14-day steady state, and before the fit the drive
  knots, initial state and network diagnostics (`conditions/<id>/`). `model/model.xml` is the merged SBML of the
  PEtab export at θ̂, with `model/conditions.tsv` (also copied into the bundle's provenance). `fit.json` and
  `Problem.terms` gain `per_condition`; `metadata.json` gains `conditions_run`. Refused before the fit, each naming
  the setting to turn off: profiles, the Laplace posterior and MCMC, empirical-Bayes pooling, sensitivity, the
  time-resolved export, the exports after the run, `normalize_fc_steady`, `initial_condition_policy =
  "steady_state_all"` and data-driven TFs. The bundle lists `kinase_activity` and `steady_state` (no condition
  column) in `missing` with the per-condition files named. The list is in `docs/Documentation/metrics.md`.
- Tests: `tests/test_multicondition_run.py` (PHOSKINTIME_E2E=1): an e2e run on the synthetic two-condition set; the
  reported objective at θ̂ and θ_start equals the multi-condition objective, and sbmlsim's −llh of the run's PEtab
  export equals its data term × `data_term_factor` + `constant_offset` (rel ≤ 1e-7; observed 3e-9 and 1e-12); the
  bundle passes `bundle verify` with its conditions; the refusals name their settings. The pyPESTO variant needs the
  amici environment.
- **Single-condition runs are unchanged**: the runner takes its old path (a few blocks moved into helpers,
  `_drive_outputs`, `_goodness_of_fit`, `_steady_state_outputs`, `frechet_by_series`, `dense_trajectory_table`, with
  the same calls); golden tests bit-identical. `export_results` takes an optional `trajectories=` (default: built
  as before).

### Conditions in PEtab and in design files (no-hardcoding run, phase 5)
- **The PEtab export writes several conditions** (#82; `exchange/petab_conditions.py`, new): one SBML model, one
  conditions-table row per condition. `condition_index` selects each condition's kinase drive and removed edges;
  initial amounts that differ are condition columns; `inhibit`/`knockout`/`knockdown`/`set` act through
  `eff_<id> = <id> * pf_<id> + pa_<id>` on the shared estimated parameter; per-condition fold-change denominators
  and noise are observable/noise placeholders; the measurement table has each condition's
  `simulationConditionId`. The merged model is checked against every condition's own model. On the synthetic
  two-condition network sbmlsim's −llh equals the multi-condition data term plus the PEtab constant (1e-7 relative)
  and petab lints the problem. Refused with several conditions: `initial_condition_policy = "steady_state_all"`.
  The runner's fit engines still refuse a multi-condition input set (`fit_sbmlsim.unsupported`). One-condition
  exports are byte-identical (golden tests).
- **A design file takes several conditions** (`conditions = "conditions.tsv"`: `conditionId`, `conditionName`,
  `baseCondition`, `perturbation`): each is solved as its base condition of the run plus its own perturbations,
  and the rows of all conditions form one Fisher information. Without the table, scores are unchanged.
  `sensitivity_matrix.solve` and `experiment_design.design_rows_function` take an optional `hook` (default none).
- Examples: `tests/fixtures/conditions_example/` (an input conditions table and a three-condition design).

### Compartments, transport and kinase-substrate complexes (no-hardcoding run, phase 3c)
- **An extra block of states after the protein blocks** (`Index.offset_c`, `Index.extras`, `model.templates`),
  empty by default: copies in a second compartment, free kinases and complexes go there, so `offset_y` and every
  per-protein position stay as they are. The initial state, the dense state names, the steady-state table and the
  objective cover it. The simulator refuses an SBML model whose floating species lack a state index (before: such a
  species was integrated from `np.empty`). The shipped files have no templates: golden tests bit-identical.
- **`[[compartments]]` and `[[transport]]`** (opt-in): compartments with sizes (the first is home), and per
  protein a copy of the chosen forms in another compartment with import and export rates of the file's own groups,
  and the file's reactions that also act there. SBML compartments with sizes, species as amounts. Each layer sums
  a form over the compartments by default; `[[observables]] compartment` observes one. Example
  `models/examples/nuclear_transport.toml`; with the transport rates at 0 its cytoplasm is the distributive model.
- **`[[complexes]]`** (opt-in): for an edge set (`site_kinases` or a file's own kinase -> site set), the
  kinase-driven modification of each site with an edge becomes Kfree + from <-> complex -> Kfree + to by mass
  action, with the file's bind / unbind / catalysis rates (`kon`, `koff`, `kcat` per kinase in the example) and a
  free kinase per kinase (`enzyme_initial`). `model.conservation` finds total kinase and total substrate without
  synthesis and decay; with little kinase the example follows Michaelis-Menten within 1 % (tests). Example
  `models/examples/kinase_complex.toml`. A file's own per-kinase groups other than the drive's gain are now SBML
  parameters.
- Exports: libsbml-valid SBML, PEtab self-checks pass, SBGN compartment and complex glyphs, Explorer labels and
  groups ("Free kinase", "Kinase-substrate complexes"; a site's occupancy sums its compartment copies). The bundle
  stays contract 1.3: its trajectories and state_index carry observable series, which fold the new states in.
- Benchmarks `benchmarks/phase3c-before-distributive-25.json`, `phase3c-after-distributive-25.json`.

### Ids, bundle contract 1.4, consumers and species templates (no-hardcoding run, phase 3b; V51 step 8)
- **Bundle contract 1.4** (`contracts/phoskintime/1.4`, published by `pixi run build-contract`): the table `forms`
  (one row per generated form and site: species id `F_<gene>_<code>`, code, position, SBML name, site, PTM type,
  state, digit), the nullable column `state_pattern` of `trajectories`, `trajectories_dense` and `state_index` (a
  State series has the state `<protein>_<psite>|<pattern>`), and the manifest fields `forms` and `state_patterns`.
  The writer writes 1.4 only for a model with generated forms or State series; every other run is written as 1.3,
  exactly as before. Phase 3a's refusal is lifted. A 1.4 bundle relabelled 1.3 still checks.
- A model with generated forms writes `forms.tsv` beside its `model.xml` (the run's `model/` folder, a model
  without data's folder); the bundle reads it, or the SBML species' names for a folder without it (warning
  `forms_from_sbml`).
- `model_trajectories.csv` carries the State series after the marginal rows, with a `state_pattern` column, when
  the data have State rows; the predictions are the objective's own (`sim.trajectory.measure_state_series`). The
  marginal rows and a file without State rows are unchanged. Residuals, Fréchet distances and the goodness of fit
  still cover the marginals only.
- **Generated forms in the consumers:** the SBGN maps (a state variable per site with its state, `me2`; from a plan
  or from the SBML read back by the app), the time-resolved export (the move reactions' sites, the flux cap for
  generated tables), the posterior ensemble's series (`state_value` reads the protein's form table and a State
  pattern), the steady-state summaries (tail report and unmodified/modified split over the table) and design files
  (the loss data carry the form tables). Tests: `tests/test_generated_consumers.py`.
- **Explorer and web app on generated forms:** `F_<gene>_<code>` species are listed by their SBML names in the
  States group, each site's occupancy `Xsite_<gene>_<site>` is the sum of the forms that name it, and total protein
  counts every form. Shipped families are read as before. Tests: `tests/test_explorer_generated.py` and a browser
  check in `tests/test_webapp_browser.py`.
- **Skeleton preset:** `skeleton = "mrna_protein"` takes the mRNA → protein skeleton (transcription, mRNA decay,
  translation, protein decay; `A_i`..`D_i`) from `models/skeletons/mrna_protein.toml`; the file's own reaction of a
  preset kind or group of a preset id replaces it in place, `[skeleton] without` leaves reactions out. Opt-in: the
  four shipped files are unchanged, and written with the preset they load to the same mechanism. Example
  `models/examples/constant_mrna.toml`. Tests: `tests/test_skeleton.py`.

### The state generator (no-hardcoding run, phase 3a; KNOWN_ISSUES V51 steps 1-7)
- **A form table behind `Forms`** (`model.form_table`): a protein's forms, their codes (mixed radix, the first site
  the lowest digit) and the moves between them. The shipped sets are tables of this kind with v0.7.1's ids
  (`P_`, `X_`, `M_`), positions and moves; reactions and the initial state are built from the table. The four
  families' SBML, θ, objective, exports and `state_order_sha256` are bit-identical (golden tests).
- **Generated forms** (`[[site_groups]]` in place of `[forms] sets`): PTM types with several states
  (`[ptm.<type>] states = [...]`, `moves = "star"` or `"chain"`), site groups by `sites` or `residues` with
  `order = exclusive | sequential | combinatorial | independent` (several groups per protein) and an initial
  rule `single_site | chain | independent_product` (default by order). Generated forms are the species
  `F_<gene>_<code>`, named by their modified sites. Size caps `[forms] max_forms_per_protein` (default 4096)
  and `max_states` (default 100000); the error names the protein, the group and an order that would shrink it.
- **Reactions per form and per move**: scopes `form` (`{form}`, `{code}`, `{D_form}`) and `move` (`move =
  "modify" | "demodify"`, optional `ptm`, `from_state`, `to_state`; `{from}`, `{to}`, the site's `{S}`, `{Dp}`),
  for generated tables and the shipped sets alike. Written with them, each shipped family gives its own right-hand
  side (symbolic check).
- **Crosstalk** (`[[crosstalk]]`): `requires` (priming) and `forbid` conditions on other sites' states, and a
  move's own `rate`; the forms are the ones reachable from the unmodified form (breadth first).
- **Observing a state**: the phospho value `sum(forms where site == <state>)` (the state checked at load);
  `sum(forms_with_site)` stays, bit-identical, as `sum(forms where site == modified)`.
- **MS input `State` rows are fitted** (replaces phase 2's refusal): a row with a State (`me2`, `K_4:me2`,
  `S_15:modified+T_18:modified`) is its own series, fitted to the forms of its pattern (objective, residual
  table, PEtab observable `obs_state_*`). An empty State is the site's marginal, bit-identical. The State rows do
  not set the initial state; the trajectory, residual, Fréchet and goodness-of-fit outputs cover the marginal
  rows only.
- `phoskintime bundle create` refused a run with generated forms (lifted in phase 3b: contract 1.4).
- Examples: `models/examples/methylation_chain.toml`, `primed_site.toml`, `two_site_groups.toml`; docs: Mechanism
  files, "Generated forms". Tests: `tests/test_form_table.py`, `tests/test_form_generator.py`,
  `tests/test_state_column.py`.

### Documentation and tutorials (no-hardcoding run)
- **Tutorials 13 and 14** (`notebooks/13_model_structure.ipynb`, `notebooks/14_observation_parameters_conditions.ipynb`),
  on the synthetic example and `models/examples/`. 13 covers model structure: the skeleton preset, generated forms
  with their PTM types, site groups, per-form and per-move reactions, crosstalk and observing a state, then bundle 1.4
  with `forms.tsv`, SBGN and Explorer read-back, compartments and transport, complexes and conservation laws, edge
  sets, global inputs and a drive without gain, all as models without data. 14 covers observation, parameters and
  conditions on `api.problem`: the parameter table, per-group coordinates and priors, `fc_floor` and
  `rna_reference_time`, noise models, normalisation with scale and offset, optional layers, `State` rows, the weight
  adapter, Dirichlet weights, and the PEtab export and a design file with several conditions.
- **Tutorial tables:** the tutorials overview has two tables, rendered by `tools/build_tutorials.py` through
  `tools/tutorial_tables.py` from `notebooks/tutorials.toml`. The first lists every tutorial; the second maps every
  feature of this run to its tutorial section, example file and docs section. `tests/test_tutorial_tables.py` checks
  each row against the notebooks, the CHANGELOG, `models/examples/` and the docs.
- **Tutorial pages:** the site-wide tabs (`navigation.tabs`) are gone again. A tutorial page hides the left
  navigation and the table of contents (front matter written by `tools/build_tutorials.py`); the overview keeps the
  normal layout. A link to a tutorial opens it in a new tab with `rel="noopener"`, from the overview, the navigation
  and every other page (`docs/js/tutorial-links.js`, checked in headless Firefox by
  `tests/test_tutorial_links_browser.py`).
- **One table helper:** `phoskintime.common.utils.display.markdown_table` and `show_table` write a DataFrame, Series
  or list of rows as a Markdown table, rounded to significant digits, with the columns asked for and at most
  `max_rows` rows ("showing N of M rows"). Every table of the tutorials 00-14 is shown with it, and so are the
  overview's and the A–Z page's tables; `tests/test_notebook_tables.py` fails when a notebook shows a table any
  other way. A table wider than the page scrolls inside itself (`docs/styles/overrides.css`).
- **Tutorial 09 runs in about five minutes** (it took more than the 900 s limit): one profile without restarts, two
  chains of 50 steps and no exports; the text says what each shortcut costs.
- **A–Z index** (`docs/Documentation/a_to_z.md`, linked from the nav and the home page): every concept, config key
  (the `[networkmodel]` registry and loader), mechanism-file table and key, command and bundle table, with one line
  and a link each. `tools/build_a_to_z.py` generates it from the code, and `tests/test_a_to_z.py` fails when the
  page is stale, a key is missing or a link names no heading. The Command line page gains a row for
  `phoskintime build`.
- **A–Z examples, tested:** every entry but a concept has an example: a config key its TOML line with the default, a
  mechanism-file key a line of a model file or a small fragment, a command an invocation, a bundle table how to read
  it. `tests/test_a_to_z.py` runs each through the config loader, the mechanism loader, the command line (and its
  `--help`) or `api.read_bundle` on a synthetic bundle.
- **The docs' code examples are tested** (`tests/test_docs_examples.py`, `tools/docs_examples.py`): every TOML
  example through its loader (mechanism fragments, config, priors, design file), every JSON example parsed, every
  `phoskintime` line against its command and options, `pixi run` tasks and environments, Python examples parsed with
  their `phoskintime` names resolved. Fixed on the way: a code fence on the Mechanism files page that swallowed a
  heading, two multi-line inline tables (not TOML 1.0) and an incomplete parameterisation example.

### Owner decisions, round 2 (changed results)
- **KNOWN_ISSUES V54 fixed: the combinatorial family's steady-state phospho total.** `P_phos_ss` in
  `steady_state_summary/steady_state_protein_summary.csv` now sums every form in which a site is modified, read from
  the form table (`FormTable.with_site`; `steady_state_analysis.phospho_positions`). For `[forms] sets = "subsets"`
  with ns >= 2 sites, v0.7.x summed the masks 1 .. ns only and left out forms with more than one modified site
  (ns = 2: mask 3). **Changed output (combinatorial, proteins with ns >= 2 only):** the columns `P_phos_ss`,
  `P_total_ss` and `phos_fraction` of that file, the figure `steady_state_top_phos_fraction.png`, and the states
  `P_phos` and `P_total` of the run bundle's `steady_state` table for a new run (a bundle of an old run folder reads
  the old file). The objective, the fit and every other output are unchanged; distributive, sequential and
  saturation give the same numbers (`==`), and no golden file covers the summary. `tests/test_steady_state_phospho.py`.
- **KNOWN_ISSUES V55 fixed: a measured State with no mass at its reference is refused when the problem is built.**
  A row of the MS input's State column whose reference has no mass under the data initial state (at most
  `fc_floor`: `me2` under `initial = "single_site"`, at the phospho baseline time) used to be divided by the floor
  and predicted about 1e10. `fit.problem.build_problem` now raises `StateReferenceError` (a ValueError) naming each
  protein, site, State and pattern with the reference time, and the fixes (`fit.objective_np.unreferenced_state_rows`).
  No warning-only path. The check reads the data initial state (the phospho baseline at the first time, policy
  `data`); under `initial_condition_policy = "steady_state_all"` the start is the rest point of θ and is not checked.
- **`[[observables.states]]`** (phospho, new and opt-in): the rows of one State get another reference: `state`
  (as the MS input writes it), `normalise = "relative"` with `reference = "sum(forms)"` or `"R"` (another layer's value
  at the same time), or `normalise = "absolute"` / `"none"`. The objective, the likelihood's row selection, the
  residual table, the State series of `model_trajectories.csv` and the PEtab export read it. Without an entry
  nothing changes: the shipped files, files without State rows and the `me1` case of the example give the same
  objective (`==`). Docs: Mechanism files, "A State with no mass at its reference". `tests/test_state_reference.py`.
- **No default initial rule for `[[site_groups]] order = "independent"`** (owner decision: no defaults). Such a group
  must state `initial`; a file without it is refused at the line of its `order`, with the allowed values and the line
  to add. The Python API (`model.form_table.SiteGroup.initial_rule`) has no default for it either. The other orders
  keep the shipped sets' rules, so the presets are unchanged; `models/examples/two_site_groups.toml` now states
  `initial = "single_site"` (the rule it had by default), and `methylation_chain.toml` already did.
- **`[protein_total]`, required with `[[compartments]]`** (owner decision: no defaults). A file with compartments
  states which of them a protein's total reads: `compartment = "<home>"` (the forms of the protein blocks, the model
  before this key), `"all"` (each form and its copies) or another compartment (its copies only). It sets the forms of
  `Ptotal`, of every `sum(forms, ...)` of an assignment and of `Ptotal0`, and so the TF activity of a TF and the
  transcription's modifiers. A file with compartments and without the table is refused at its first
  `[[compartments]]` entry with the table to add and the allowed values; a file without compartments must not have
  it. `models/examples/nuclear_transport.toml` states `compartment = "cyt"`: its SBML model is unchanged (compared
  with the code before this change; only the commit line differs). The presets and every file without compartments
  are unchanged. `tests/test_templates.py`.
- **The four shipped family files take the skeleton preset** (owner decision: switch if a test shows identical
  compiled SBML math). `models/{distributive,sequential,saturation,combinatorial}.toml` now start with
  `skeleton = "mrna_protein"` (combinatorial: `[skeleton] without = ["protein_decay"]`) and no longer write out the
  preset's blocks; saturation and combinatorial keep their own `translation` and `C_i`. No model changed:
  `tests/test_skeleton_equivalence.py` compiles each family from the written-out file and from the new one, without
  data, on the synthetic example's network and on `tools/bench_network.py`'s at 12 proteins, and finds the same SBML
  math (species, parameters, initial assignments, rules, reactions, kinetic laws), state order, parameter table,
  right-hand side and Jacobian at two states (`==`); the three golden tests are bit-identical. The files' sha256
  changed (`sha256sum`):

  | File | sha256 before (written out, as of 1693900) | sha256 after |
  |---|---|---|
  | `models/distributive.toml` | `a699ca3954533e35f0a1cd974466510da940a06375ccdd6a416fcccfbb30f540` | `bf5d1ffd59f7d872ace660796da460f5ef772c1a76e372f23e6768b74714cb30` |
  | `models/sequential.toml` | `9cc6fc7b7359ea38f60f326f5e438e348aab2d034f9793b7ae7ba7557e101d56` | `54985d4e4261ffa8f6d97a2099df75fb293c3371e77897f0d4c328add19b7154` |
  | `models/combinatorial.toml` | `e78a8f227e3fe3d6043b47555355e76b62619a7ee57b1e31bacefea0db05147e` | `45dfc31aab2b5a1da5be56e8d05efdfbfb871bc868c68d7ea6da9c4a9ef8b994` |
  | `models/saturation.toml` | `aea966a8a8ecbf6eb9dd5a91ac07826c6fd204f79080d3146d432c0c8b18f5ba` | `88e88e7136f75926b9b60f8cbfde57ce0d6d86cc2d763b83c899f1482e17e39c` |
  | `models/skeletons/mrna_protein.toml` (comment only) | `9ead93ab0f4a55fd64a3518054528b1ffc87293d645ca91a31981695d7c40b71` | `cf5380c0b663c505f67ea3c3ba17b59ee9ab77eeabeed2b9c7e8087d2c262572` |

  An error in a file with a skeleton preset now has its line: `[[reactions]] #n` and `[[parameters]] #n` still
  count over the merged list (the preset's entries first), and `file:line:` is the file's own entry, or the
  `skeleton` line for a preset entry (`mechanism._file_entry`); before, an error in the file's own entries came
  without a line. Tests that edit the text of a skeleton reaction or group now edit the written-out form
  (`tests/mechanism_files.written_out`).

  Where a recorded sha256 is read: a run's bounds record and `phoskintime mechanism explain` show it (informational),
  and the SBML notes carry its first 12 characters. A run on the shipped file without `--mechanism` records no
  mechanism input, so it rebuilds as before. A run started with `--mechanism models/<family>.toml` recorded the file
  as an input: loading it (`fit.problem.load_problem`) accepts the new file for the old sha256 of the table above
  (`fit.problem.SHIPPED_FILE_SHA256`; the two compile to the same model, and the rebuild still checks the objective
  at θ̂ against `fit.json`; `tests/test_shipped_file_sha.py`). Any other change is refused as before. A bundle made
  from such a run references the file by its recorded sha256 instead of copying it (warning `input_changed`); the
  written-out files are in the history, e.g. `git show 1693900:models/distributive.toml`. Bundles already made are unaffected (`bundle verify` checks their own
  copies). The conformance files in `phoskintime/networkmodel/sim/golden/` keep the old sha256 in their notes.

### Fixed (no-hardcoding run)

- The docs deploy installed the latest pixi (`pixi-version: latest`), which warns that `[system-requirements]` is
  deprecated and that the lock file has an older format. It now pins v0.67.2, like the test and publish workflows and
  `docs/Learn/install.md`; `tests/test_ci_pixi.py` keeps every workflow on one pinned pixi. Moving to a newer pixi
  (the `platforms` syntax, lock format v7) is a separate step for all workflows at once.
- **A pyPESTO fit of a PEtab that fixes parameters failed at its first start** ("The dimension of individual
  x_guesses must be dim_full"): the starts are drawn for the free parameters, and `set_x_guesses` takes full
  vectors. `fit.fit_pypesto.full_guesses` fills `x_free_indices` with each start and the fixed parameters with their
  values (owner decision, 2026-12-20); `tests/test_fit_pypesto.py` checks it where pyPESTO is installed.
- IPython, which `phoskintime.common.utils.display.show_table` imports for a notebook cell, is declared: the new
  optional extra `notebooks` (`pip install "phoskintime[notebooks]"`); `markdown_table` needs nothing extra.
- `tests/test_cli_equivalence.py::test_mechanism_check_of_a_broken_file` broke a rate line the skeleton-form
  `models/distributive.toml` no longer holds, so its file was not broken; it now breaks one the file holds, and checks
  that the edit changed the file.
- **A simulation of a model read as a relative `model/model.xml` crashed** while looking for its run bundle (`sim.bundle._parent` took `parents[2]` of the unresolved path: IndexError). The path is resolved first; `tests/test_sim_bundle_parent.py`.
- A group's own `parameterisation` belongs to its problem. Before, building a second problem in the same process
  (another mechanism file, other per-group coordinates) changed the value of an objective built earlier at the
  same θ. A run builds one problem per process and was not affected; the library, the app and notebooks were.
  `Problem.coordinates` records them, and every public `objective_np.Objective` method converts with them
  (`parameterisation.using_coordinates`). The run's mode (`[networkmodel] parameterisation`) is still one per
  process, as in v0.7.x. Found by the docs agent.
- `phoskintime export sbml` (`python -m phoskintime.networkmodel.exchange.sbml`) failed with a NameError: the
  module's `__main__` block stood above `dirichlet_weights` and `smoothing_expressions`. The block is now at the end of
  the file. On `develop`, the same applied to `smoothing_expressions` with a fitted λ.
  `tests/test_main_blocks.py` checks every module. Found by the docs agent.
- `model.mechanism.unused_groups` reads the groups behind `{D_form}`, `[[crosstalk]]` rates and dotted placeholders
  (`{tf.Kd}`). Before, the fit held D_i and Dp_i of `methylation_chain` and `two_site_groups`, also `k_prime` of
  `primed_site`, and Kd of `activator_repressor_n2` at their start values, and `mechanism check` warned about them.
  The shipped files were not affected. `tests/test_unused_groups.py` pins the result for every shipped and example
  file. Found by the docs agent.
- The Explorer's toolbar showed the word "null" before the quantity when a run had one scenario, and the changepoint
  table showed it under the table when no curve changed: `replaceChildren` writes a null child as text. Both now
  leave the absent element out (in v0.7.1 too). Found by the app video's recording; `tests/test_app_browser.py`
  checks it.

### Changed
- **The app video was re-recorded with the reduced app** (`docs/assets/video/phoskintime-app.{webm,mp4}`): the app
  started without a run, a run bundle dragged onto the page, the Explorer's features (presets, the uncertain drives'
  band, variables, changepoints, observed points, a LaTeX formula, a plot covering the window, the SBGN map, a PDF
  figure, a knockout and its impact panels) and the web app, on the synthetic example only.
  `tools/record_app_video.cjs` records it and writes the title, console and closing cards that
  `tools/video_terminal.cjs` draws; `tools/video_assemble.py` joins intro, app and outro. The library and
  command-line parts of the earlier video went with `tools/video_capture.py` and `docs/assets/video/example_library.py`
  (they showed the removed panels and ran a fit through `phoskintime run`).
- **The app is the Experiment Explorer and the web app of one finished run** (`phoskintime app RUN_FOLDER` or
  `phoskintime app RUN.pkt.zip`; a bundle can also be dropped on the page). Started without a run, the page says how
  to open one and lists the commands for everything else (`app.backend.CLI_COMMANDS`). The Explorer reads the run
  and writes nothing into it; the browser names a run by name and never by path. The Explorer's methods take the run
  name or a bundle id and no project any more (`Explorer.model_info(run, bundle)`, `latex`, `webapp`, a spec
  without `project`); `Session(workspace, token=None)` holds the opened runs (`open_run`, `run_folder`) and bundles.
  Docs: The PhosKinTime app, The interactive web app of a run.
- **A kinase without protein data is an error** unless the mechanism file declares an input for it (owner decision,
  KNOWN_ISSUES V52): `model.network.KinaseDataError` names the kinases. v0.7.1 set their drive to 1 with a warning.
  `[[inputs]] kinase_drive` takes `kinases = [...]` (or a table input's rows) and then drives only those kinases;
  the others read their data, in the run and in the SBML model.
- `S_rates_picked.csv` reads the SBML model's site-drive assignment rules through roadrunner
  (`run.export.export_assignments`) for every family, instead of the numba time-bucket kernel (model 2) or the dense
  `W · (c_k · K)` product. At the knots the values agree with v0.7.1's file to at most 4.9e-15 relative on the
  synthetic network (39 of 112 values not bit-identical: roadrunner evaluates the PCHIP formula and the W-row sum in
  its own order). Between knots the same function is correct, which an interpolation of the knot values is not.
- `export_S_rates` raises when a site of the index has no site drive in the model (it used to check the row count of
  its own matrix, which can no longer disagree).

### Added
- **Parameter bounds in the mechanism file** (`[[parameters]]`): every group's lower and upper bound as an expression
  -- constant, data-derived or coupled to another group's bound (`B_i.lower`), with optional `bounds_without_data`.
  A fixed vocabulary computed by PhosKinTime (`model.bound_rules`: sampling-design rate bounds, network counts, the
  data's fold-change ranges, the kinase drive) and a checked expression language that is never executed as Python
  (`model.expressions`). The four shipped files carry v0.7.1's rules as text; they give the same bounds bit for bit
  on every branch of `utils.calculate_bio_bounds` (`tests/test_bound_rules.py`) and on the golden record. Runs use
  the file's rules (`utils.mechanism_bounds`), compare them with `calculate_bio_bounds`, warn on any difference and
  record rules, values and comparison in `model_spec/spec.json` (`bounds`). `calculate_bio_bounds` stays as the
  reference until the owner has checked the real inputs (B4–B7).

- **The parameter table** (`model.parameter_table`): a mechanism file's `[[parameters]]` entries also declare `per`
  (protein, kinase, site, global), the SBML id or prefix, the unit, tags and a label, in θ order. The group lists, the
  group-to-SBML-id maps and the entity rules that were written out separately in `exchange.sbml`, `exchange.petab`
  (`name_map`), `exchange.standards` (`KINETIC_PREFIXES`), `exchange.experiments`, `fit.problem`
  (`parameter_names`), `sim.simulate_sbml`, `sim.run`, `sim.bands`, `sim.experiments`, `sim.time_resolved`,
  `data.conditions` (`SET_GROUPS`), `uncertainty.sensitivity` and `common.bundle.build` (`split_parameter_name`) now
  read the table. Inhibit, knockout and knockdown find their target through the tags `kinase_gain` and `synthesis`.
  Every name, id and entity is the same as before (`tests/test_parameter_table.py` compares them with v0.7.1's
  copies), and the golden record is unchanged.
- `model_spec/parameter_table.tsv`: one row per model parameter (group, entity, SBML id, unit, tags, physical bounds,
  start, estimated or fixed); `spec.json` names it (`parameter_table`).
- **Mechanism format 2** (`phoskintime-mechanism/2`, the only format the library reads): `[forms] sets`
  (`singletons`, `prefixes`, `subsets`) declares which sets of modified sites a protein can be in.
  `model.forms` answers every state-layout question from it: block sizes, the states of a protein's total and of a
  site's signal, the SBML species, the initial state from site occupancies, the objective's layout name. The family
  switches (`MODEL == 2`, `model_code == 1`, ... in `model.network`, `model.initial_conditions`, `data.cache`,
  `sim.trajectory`, `sim.time_resolved`, `exchange.sbml`, `exchange.petab`, `exchange.sbgn`,
  `uncertainty.steady_state_analysis` and the runner's log) now read the forms of the run's mechanism file, which the
  `Index` receives (`build_run_system` loads the file before the network). `[mechanism] family` is a label for the
  records: the model code of a shipped label is still written to the run settings and the bundle (`MODEL_CODES`,
  formerly `FAMILIES`), and a file with its own label must declare `[[parameters]]`. The four shipped files and the
  acetylation example are format 2. Golden record unchanged.
- `phoskintime mechanism convert` (`model.mechanism.convert`): rewrites a format-1 file as format 2. Comments are kept,
  `[forms]` comes from the family, the shipped `[[parameters]]` are appended when missing, and the result is checked
  by loading it. A format-1 file given to the library is refused with this command in the message.
- **Inputs in the mechanism file** (`[[inputs]]`, `model.inputs`): the kinase drive as a prescribed input of kind
  `expr` (an expression in `t`, written into the SBML model as the expression itself), `table` (linear) or `pchip`,
  each on its own grid. A missing value is an error, never 1. Without an entry the drive is the data's, as before
  (golden record unchanged).
- **Example mechanisms T1–T3** (`models/examples/`): kinase activity weighted by its own phosphosites
  (`site_weighted_activity.toml`), a non-negative saturating phosphorylation drive (`saturating_drive.toml`) and
  synthesis from separate activators and repressors (`activator_repressor.toml`). Not defaults. For them the
  assignments gained `{kinase.<id>}` in `site_kinases`, the per-protein `sites` set (`{x}`, `{x0}`) and `{R0}`,
  `{P0}`; rate laws may read the file's own parameter groups and assignments.
- **A mechanism file's own parameter groups**: a `[[parameters]]` entry after the eight declares a new group with
  its scope, SBML name, bounds, start `value` and `prior` (the priors-file schema). It is fitted after the shipped
  groups (their θ positions do not change), read by the rate laws and assignments as `{sbml}`, and exported to SBML
  and PEtab with the file's prior.
- **Derived quantities in the mechanism file** (`[[assignments]]`, `model.assignments`): S, Ptotal, TFinput, q and
  synth are SBML assignment rules the file declares, with `sum(<set>, <term>)` / `prod(...)` over the network's
  edges (`site_kinases`, `regulators`, `forms`, `site_forms`) and sign filters (`[w > 0]`). The shipped files write
  v0.7.1's formulas (golden record unchanged); a file can replace them or add new ones, which the rate laws read as
  `{id}`.
- **Observables in the mechanism file** (`[[observables]]`, `model.observables`): what each data layer measures
  (mRNA `R`, protein `sum(forms)`, phospho `sum(forms_with_site)`, fold changes), declared in the four shipped files
  and the default for files without the section. The objective, the posterior ensemble, the experiment design, the
  PEtab observables, the models without data and `model_trajectories.csv` read the states to sum from it instead
  of their own position arithmetic; bit-identical to v0.7.1 (golden record, `tests/test_observables.py`).
- **A model without data** (`model.unfitted`, `phoskintime build`): mechanism file + network with weights and edge
  source + parameter values with provenance (`prior_draw`, `literature`, `user`) -> validated SBML, `parameters.tsv`
  and `manifest.json` (`fitted: false`, `observations: 0`). It compiles and simulates from an empty folder, with no
  config.toml, no data and no run output folder (the model layer's file logs go to the model folder). Steady states and
  the Morris sensitivity per observable work on it.
- **Bundle schema 1.3** (`contracts/phoskintime/1.3`, written by `pixi run build-contract`): required manifest
  fields `fitted` and `observations`, optional `model_inputs` (role `input`, never observed) and `value_provenance`
  (`fitted`, `prior_draw`, `literature`, `user` per group), and the file kind `petab`: a run's PEtab problem
  (`problem/petab_v1`, `petab_v2`) now travels in its bundle under `petab/`. The folder of a model without data makes
  a bundle (`fitted: false`, `observations: 0`, predictions as scenario `prediction`, the fit's tables listed in
  `missing`), with a PEtab problem that has the given values (`estimate` 0) and no measurements. A 1.3 bundle of a
  fitted run without PEtab files checks as 1.2; 1.0–1.2 bundles are still checked.
- `fit.problem.NoDataError`: `build_problem` refuses a problem with no observations, naming what needs data (the
  fit, profiles, the posterior, empirical Bayes, identifiability labels, goodness of fit).

### Removed
- **The guided panels of the app** (owner plan: the app reduced to the Explorer and the web app). Each has a command:
  - Project (the example or an empty project): `phoskintime example FOLDER`; your own data in `config.toml`;
  - Data and settings (uploads, the settings form): edit `config.toml`; `phoskintime validate --conf CONFIG -v`;
  - Check the data: `phoskintime validate --conf CONFIG`;
  - Run the model (start, live log, stop): `phoskintime run --conf CONFIG`;
  - Results and bundle (summary, parameter table, bundle create and download):
    `phoskintime bundle create RUN_FOLDER --zip`, `phoskintime bundle verify|inspect BUNDLE`;
  - Analyses and exports: `phoskintime analyze NAME ...`, `phoskintime export sbml|petab|standards|webapp ...`;
  - Experiments (with an experiment bundle): `phoskintime simulate run --model RUN_FOLDER --preset ... --out OUT`.

  With them went their routes (`/api/project`, `/api/project/input`, `/api/upload`, `/api/settings`, `/api/config`,
  `/api/validate`, `/api/run`, `/api/stop`, `/api/runs`, `/api/job`, `/api/results`, `/api/bundle`,
  `/api/analysis`, `/api/experiment`, `/api/experiments`, `/api/experiment-bundle`; now 404), the workspace
  projects, `app.help`, `app.validate`, every `Session` method behind them (`resolve`, `project_dir`, `run_dir`,
  `projects`, `project`, `create_example`, `create_project`, `set_input`, `check_upload`, `save_upload`,
  `update_settings`, `config_text`, `validate`, `start_run`, `start_analysis`, `analyses`, `experiments`,
  `start_experiment`, `experiment_bundle`, `stop`, `stop_all`, `job_status`, `runs`, `results`, `make_bundle`,
  `bundle_path`) and `Session(max_upload_bytes=)`, the backend's `runner_command`, `module_command`,
  `subprocess_env`, `validation_report`, `settings_schema`, `write_settings`, `RUN_ANALYSES`, `analysis_argv`,
  `INPUT_ROLES`, `INPUT_LABELS`, `REQUIRED_INPUTS`, `MAIN_SETTINGS`, `MODELS`, `DEFAULT_MAX_UPLOAD_BYTES`, `CONSOLE`,
  `RUN_RECORD`, `JOB_RECORD`, `EXPERIMENT_JOB`, `server.VIS_URL` and `serve(max_upload_bytes=)`, `/api/state`'s
  project, settings and input fields, the steps bar with its ☰ toggle and the project and run chips, the runs list
  that chose the Explorer's run (now `phoskintime app RUN_FOLDER`, or a bundle dropped on the page), the
  `--max-upload-mb` option of `python -m phoskintime.networkmodel.app`, and their tests. Not removed: every control,
  plot and export of the Explorer and the web app (`tests/test_app_browser.py` exercises them).
- `model.time_bucket.kin_eval_step`: a step interpolation of the kinase drive that no code called and that
  contradicted the PCHIP drive.
- The numba right-hand-side kernels of the four families (`model.models`: `distributive_rhs`, `sequential_rhs`,
  `combinatorial_rhs`, `saturating_rhs`, `calculate_synthesis_rate`, the transition builders), `System.odeint_args`
  and its combinatorial work buffers, and `model.time_bucket` (`build_S_cache_into`). They were kept as frozen
  oracles until the format-2 files matched v0.7.1, which the golden record now pins (owner decision 3). Their tests
  went with them: `tests/test_rhs_parity.py`, `tests/test_cov_analysis_models.py`, the kernel half of
  `test_per_state_decay_rate`, and the transition-builder tests. numba stays a dependency (`common.frechet`,
  `utils`).
- `model.mechanism.FAMILIES` (now the records-only `MODEL_CODES`) and its copy in `app.sbgn`.

### Tests
- `tests/test_app_browser.py`: the app's own server in headless Firefox, with no page error:
  - a run bundle dropped on the page (`dragover` and `drop` events whose `DataTransfer` holds the bundle file) opens
    in the Explorer and simulates; a file that is not a zip is refused with a message; another bundle from the file
    chooser replaces it;
  - on a run folder, the Explorer's top features: Ctrl+K, presets, the uncertain drives' band, changepoints
    (`cpdust.wasm`), a variable added from the search, observed points, a formula typeset with KaTeX and its
    clickable symbols, a plot covering the window, saving CSV, PDF, SBML and SBGN, the SBGN map in the page, a
    knockout with posterior bands and the impact panels, the theme, and the web app its button opens (curves drawn by
    sbmlsim-web). `tests/test_app.py` and `tests/test_cov_fit_app.py`: the page's commands are commands of the CLI, the
  removed routes answer 404, a run folder is opened from the command line only.
- `tests/test_golden_mechanism.py` with `tests/golden/v0_7_1/`: v0.7.1's record of the four families on the
  synthetic network (SBML math, dy/dt and Jacobian, objective, observables, bounds, S rates); text identical,
  numbers within 1e-12 relative.

## [0.7.1] - 2026-12-16

The Experiment Explorer release: experiments on a fitted model in the app, run bundles opened by drag and drop, SBGN
maps of a scenario, the run as an sbmlsim-web app, and a correctness fix for the phosphosites of the sequential and
combinatorial models.

**New fits give different values.** sbmlsim 0.81.0 and sbmlsim-core 0.93.0 replace the solver (a sparse LU of their
own in place of KLU), the math of the native target and the stopping rule of the trust region, so a fit run on this
version ends at another point than on v0.7.0. Nothing in PhosKinTime's own model, objective, priors or tolerances
changed. Runs made with v0.7.0 are **not** refitted (owner decision) and stay readable: they open in the app, in the
Explorer and in every analysis, and their recorded numbers are untouched.

### Added

- Monitoring of a run through sbmlsim's own progress (`config/progress.py`, new): `--progress auto|bar|log|none`
  (run option `progress`, overridden by `SBMLSIM_PROGRESS`) resolves one reporter per run -- bars on a console, a
  line per phase without one, and in every case the events as `progress.jsonl` in the run directory. PhosKinTime's
  own phases report into the same tree with `sbmlsim.progress.activity`: the PEtab v1 problem and the v2
  conversion, the profile walk's refits, the Laplace posterior, the W blocks of the network, a band's ensemble, the
  steady-state check and the run bundle. `run_optimization` and `Simulator.run` are given the setting instead of
  `show_progress=False`.
- `progressbar2[fast]` bars where sbmlsim is not the one working: the GeneID mapping of `processing/cleanup.py` and
  the Morris samples. `progressbar.streams.wrap_stderr` plus `wrap_logging` keep a logged line above a live bar.
- **One ingestion path** (#79, `networkmodel/dataset.py`, new): `load_dataset(spec) -> Dataset` replaces the
  orchestration inside `io.load_data`, which is now a thin wrapper. The readers and their order are untouched, so
  every table is unchanged value for value -- held by a golden snapshot taken from the pre-refactor code
  (`tests/fixtures/dataset_golden/`) covering the example project, the synthetic inputs and, as hashes and shapes
  only, the reference inputs.
- **A dataset manifest and a validation report.** A run writes `inputs/dataset_manifest.json` (per input role the
  path, size, sha256, adapter and value kind; the wide files' time grids; the scaling method; the ingestion
  options; and each external tool's version, sha256 and DOI) and `inputs/validation_report.json` (17 rules, with
  counts and examples). The manifest's hash covers an identity projection -- roles to sha256, grids, scaling,
  options -- and deliberately not paths or tool versions, so the same inputs hash the same on another machine.
  `metadata.json` gains a `dataset` key. New options `input_strictness` (`legacy` default, `strict`, `lenient`)
  and `dataset_manifest`; `DATA_SCHEMA.md` v1 documents the files, the canonical tables and every rule.
- **KinOpt and TFOpt run bundles** can be read where their workbook was: `read_kinopt` and `read_tfopt` take a
  `*.kinopt.zip` or `*.tfopt.zip`, and `common/external_results.read_external_bundle` checks every member it
  reads against the sha256 the bundle's own manifest records. Nothing from a bundle is imported or executed.
- The standards archive's global sensitivity is **netCDF** (`sensitivity/global_<method>.nc`) instead of a long
  CSV. The data is a dense `observable x index x parameter x time` tensor, and the CSV repeated four label
  columns for all 22 million values: 982,610,180 B became 124,648,112 B while carrying *more* (29,406,720 values
  including `mu_star_conf`, which the CSV dropped). The archive went from 228.6 to 121.5 MiB and the export from
  24.4 to 18.5 minutes, the time coming mostly from deleting a 22-million-dict flattening loop rather than from
  the format. Compressed with gzip rather than sbmlsim's default zstd, both its own options: zstd is HDF5 filter
  32015 and a reader without `hdf5plugin` cannot open it, while deflate is built into HDF5 — measured, not
  assumed. `exchange.experiments.global_sensitivity` now returns the `SensitivityResult` and the design;
  `sensitivity_frame` builds the long table for anyone who wants one.
- **SED-ML in the standards archive** (`exchange/sedml.py`, new; KNOWN_ISSUES V37): `experiments.sedml`, a
  SED-ML L1V4 document built from the same `Simulation` objects the JSON experiments come from, registered in the
  OMEX manifest with the L1V4 format URI and validated on write and again from the extracted archive. A D5
  perturbation is one constant parameter set before initialisation, so it encodes exactly as `changeAttribute`.
  Two limits, stated in the document's own notes, the README and the docs: L1V4's only time course is uniform, so
  each task carries the coarsest uniform grid containing every output time of its experiment (a strict superset,
  exact `Fraction` arithmetic; the omitted times are named if no grid fits under 50 000 steps), and the report
  lists time plus species amounts, since a reaction flux has no portable SED-ML target. `python-libsedml` runs in
  a child process: its extension statically links libSBML 5.21.1 while the environment has 5.22.0, and SWIG's
  shared type table takes whichever registers last, so importing it in-process breaks libsbml's downcasts.
- **A finished run writes every export it can**: the COMBINE archive and the portable web app are written after
  the run bundle, alongside the fitted SBML and the PEtab problems the run already wrote. The run option
  `exports` takes `all` (default), a comma-separated subset, or `none`; an export that fails is reported and
  never fails the run.
- A structure picker in the exported web app: an export can carry variants of the model with an interaction
  removed (`--remove-edge`, `--pulse`, or `PHOSKINTIME_WEBAPP_VARIANTS`), and the page offers a "Structure"
  select beside the experiment sub-tabs. Switching hands sbmlsim-web its own `variant` prop and re-creates the
  page's panels; the in-page endpoint resolves the variant and simulates that variant's compiled model. About
  28 s and 31 MB an extra variant (measured: 51.3 s / 31.2 MB with none, 107.3 s / 92.8 MB with two).
- `sensitivity_by_observable` (opt-in, off by default): a second Morris analysis through sbmlsim's own design,
  written beside the run's table as `sensitivity_indices_by_observable.csv`, a row per parameter **and**
  observable with mu, mu_star, sigma and mu_star_conf. The run's `sensitivity_indices.csv` keeps its one row per
  parameter and is not changed: an elementary effect is linear in the observable, so signed effects add exactly,
  but `mu_star` obeys only a triangle inequality and `sigma` would need the covariance across observables, and
  sbmlsim exposes the indices rather than the effects -- so per-observable indices cannot be collapsed into that
  table correctly. The observable of a row is a scalar reduction of a trajectory (`mean` by default, also `max`,
  `min`, `last`), because an index per time point has no single row to go in.
- `steady_state_summary/steady_state_convergence.csv`: per protein `reached`, `rel_tail_change` and
  `final_total_protein` from the post-fit steady-state check, which were previously only log lines.
- `System.hold()` and `System.private()` (`networkmodel/network.py`): a System is one mutable parameter vector, and
  `update` writes it in place, so two threads that each update and then integrate both read whichever wrote last.
  `hold` makes the update and the simulation that reads it one critical section; `private` gives a worker a System
  of its own, sharing the topology and copying the parameters.
- **Experiment Explorer** (the app's Explorer step) on a run's fitted SBML model: presets (time course, D5, inhibit,
  knockout, knockdown, dose response, stimulus withdrawal) and custom experiments, plots of any variable with bands
  over posterior draws, CSV/NPZ exports and PDF figures. Nothing is written into the run folder.
- **Uncertain continuation after the last data point**: "follow the trend (fitted to the last points)" and two
  Gaussian-process options, one with a shared GP for the TF drives (experimental); the band spans drawn
  continuations.
- **Changepoints** of every plotted curve: the exact optimum of a Gaussian change-in-mean model with an MBIC penalty,
  optimal partitioning with DUST pruning, computed in the page by `cpdust.wasm` (built from `rust/cpdust`). Dashed
  lines, shading and a table in the page, the same changes in the PDF, and Save CSV for all rows. Benchmarked
  against augurs 0.10.3: more accurate on noisy and smooth series and 6–240 times faster.
- **Run bundles in the Explorer** (#101): a `.pkt.zip` dropped on the page, or chosen in step 6, opens without a
  project. The zip is checked (size, compression, schema, every file's sha256) and unpacked into
  `<workspace>/.explorer_bundles/`. Checked against the same run in a workspace: model info, observed points,
  baseline times, draws, plot data, exports and figures are identical.
- **SBGN maps of a scenario** (Save → SBGN of that scenario): the scenario's model as the Explorer simulated it, as
  an SBGN Process Description and an Activity Flow map, drawn in the page (pan, zoom, search, neighbours) and saved
  as `.sbgn`. Drawn by the existing writer (`phoskintime.networkmodel.exchange.sbgn`, libsbgnpy), unchanged.
- **Definitions typeset in LaTeX**: SBML2LaTeX (GPL-3.0, external, built into the user cache by
  `tools/install_sbml2latex.sh`, never vendored) converts the model once in the background; KaTeX 0.16.47 (MIT) is
  bundled.
- Tutorial **12. Build your own model** (`notebooks/12_build_your_own_model.ipynb`): the model files, a `config.toml`,
  a mechanism file with new kinetics, synthetic data from known parameters, fit and identifiability labels, and the
  SBML ecosystem on the result (libSBML, sbmlutils, sbmlode, libroadrunner, sbmlsim scans, in-silico experiments,
  sensitivity, COMBINE/PEtab/SBGN export).
- `notebooks/analysis/gp_extrapolation.ipynb`.

- **The run as an sbmlsim-web app** (Save → Web app of the run): the model of a run as interactive panels, built
  into a static bundle (`panelbundle/8`) with its SBML, the model compiled to WebAssembly, the engine, the renderer
  and the custom elements of sbmlsim-web, which the installed sbmlsim ships. A page per gene (mRNA, total protein,
  phosphosites with their observed points), a page of the kinase and TF drives, and an Experiment page whose knobs
  inhibit a kinase or reduce a gene's transcription by the same arithmetic as the Explorer's presets. Everything is
  simulated in the page; nothing is fetched from the network and nothing is sent anywhere.

  The app opens in **a tab of its own** (`/webapp`, the toolbar's "Web app ↗"), in the app's own light and dark
  theme: a style sheet maps the page's colours onto the `--sbmlsim-*` tokens the elements read, with a colour ramp
  whose dark variant stays legible on a dark card. **Export ↓** downloads the built folder as one zip; every path
  in it is relative and carries no token, and its solver is WebAssembly, so the unpacked copy simulates exactly as
  the served page does from any static file server (`phoskintime export webapp` writes the same folder).

  A page lays its panels out by how many it has: three or four abreast, more than that as a matrix, and a page of
  one panel stacks its knobs above a figure the width of the window. The drives are **one panel per entity** rather
  than twenty-seven curves in one frame, and only the first few panels of a page simulate by themselves — the rest
  carry a button, so a page does not queue twenty-seven runs at the engine the moment it opens. The experiments are
  **a page each** under one tab (inhibit, knockout, knockdown, dose‑response, design D5), every one a single panel
  of the gene's sites with one set of knobs; dose‑response runs the Explorer's own doses as a scan the reader
  switches on. Under the panels, a table of what each curve does — peak fold change, time to peak, time to half the
  response, response area, plateau and settling time — computed in the page from the curves the panels drew, in one
  pass, with no fit and no extra simulation.

  Curves carry the **band of the fit** where the panel has no knobs: the export writes the converged members of the
  run's multistart into the bundle as the vectors to draw, so the band is the ensemble's own spread rather than a
  product of independent marginals, which on a correlated fit was 59 to 120 times too wide. It is the spread of the
  optimiser's endpoints and not a credible interval; a panel with knobs declares none, because those draws are run
  once at the knob defaults and the band would not follow a knob (KNOWN_ISSUES V48).

- **Fits across experimental conditions** (#82; `data/conditions.py`, new). An input set may declare its conditions:
  a conditions table (run option `conditions`, `--conditions`; columns `condition`, `stimulus`, `perturbation`,
  `dose`, `description`, more kept as given) and a `Condition` column in the MS and RNA files, which `read_ms` and
  `read_rna` carry through the melt so each condition is scaled by its own first sample (`DATA_SCHEMA.md` v1.1;
  four new validation rules). `MultiConditionObjective` holds one ordinary `Objective` per condition, each on that
  condition's own time axis, kinase drive, initial state and declared perturbations (parsed in the one experiment
  vocabulary, `sim.experiments.Perturbation`), sums the data terms and adds the parameter and sigma priors once.
  Every kinetic parameter is shared (owner's decision of 2026-12-02): `report()` states
  `condition_specific_parameters: 0`. Under `linear_fc_mse` each condition contributes its own mean. `objective_np`
  gains only `Objective.param_hook` (None by default) and `prior_terms`, the prior block of `terms` extracted
  unchanged. Single-condition input sets are bit-identical, asserted two ways in `tests/test_multicondition.py`:
  against `tests/fixtures/multicondition_golden/single_condition.json`, recorded before the work and reproduced
  from a clean checkout of c73019a, and against `Objective` itself. A synthetic two-condition case recovers its 16
  shared parameters to 1 % from a 25-60 % offset. **The PEtab export refuses a multi-condition problem**, so
  `phoskintime run` does too (`KNOWN_ISSUES` V49).
- **UniProt accessions in the exported model** (`exchange/uniprot.py`, new). `build_model` has taken `uniprot=` since
  R2, but no caller passed one, so no run had written an accession. The symbols are resolved through pymetadata --
  its HTTP client, its disk cache, and `UniprotQuery` to confirm the entry is active and lists the symbol --
  against UniProtKB's search, which pymetadata does not wrap, restricted to reviewed human entries and the exact
  primary gene name. A symbol with several such entries is left unresolved. A symbol UniProt does not know is
  cached too, so it is asked for once. Verified live: EGFR -> P00533, MAPK1 -> P28482.
- **GO terms checked against the Gene Ontology** (`exchange/gene_ontology.py`, new; archive check
  `gene_ontology`). Through pymetadata's `OLSQuery` against EBI OLS4: the term exists, is not obsolete (reporting
  `term_replaced_by` or `consider`), is not a secondary id (obsolescence reason `IAO_0000227`, terms merged), is a
  `biological_process`, and `is_defining_ontology`. A term OLS does not know is a warning and fails the check; a
  service that cannot answer is an error and leaves the term `unchecked` with the check passing. All 8 GO ids in
  the tree pass.
- **The model names its inputs** (`exchange/standards.py`, `_provenance`): the SBML notes list every input the run
  recorded in `metadata.json`, with its SHA-256.
- `phoskintime export standards --no-uniprot --no-gene-ontology`, threaded through `export()` to `write_bundle`.
- **Run bundle schema 1.2** (additive; `bundle verify` still checks 1.0 and 1.1, and a 1.2 bundle passes the 1.1
  contract with its version set to 1.1 -- not the reverse: every 1.2 bundle has `trajectories.role` and
  `.condition` and has or lists `trajectories_dense`; [Run bundle](docs/Documentation/bundle.md)):
    - manifest `provenance`: a top-level `[provenance]` table of config.toml is copied into `metadata.json` and the
      manifest unchanged;
    - `portable_paths` (run option, default `false`; `make_bundle(portable=...)`): the bundle's provenance copies and
      `inputs[].source_path` lose their absolute paths (`.`, `phoskintime==<version>`, `~`), manifest
      `portable_paths: true`;
    - manifest `initial_state` `{policy, max_pho_frac}` and `input_strictness` (when not `legacy`);
    - `trajectories.role` `observed` | `prescribed` | `unobserved`: run option `prescribed` (`protein:<gene>`,
      `rna:<gene>`, `phospho:<gene>:<site>`) and the series of data-driven regulators are `prescribed`, a state
      without any observation is `unobserved`; metrics and the goodness-of-fit plot count observed rows only. The
      fit is unchanged;
    - table `trajectories_dense`: run option `dense_trajectory_points` (default `0`, off) writes
      `model_trajectories_dense.csv`, the fitted model on an even grid plus the observation times;
    - conditions (#82): a `condition` column in `trajectories`, `trajectories_dense` and `metrics` (null for one
      implicit condition; metrics pooled and per condition), manifest `conditions`, and `read_results(...)
      ["conditions"]`. `bundle create --synthetic-fixtures` also writes `network_multicondition.pkt`. A
      multi-condition input set still cannot be fitted by `phoskintime run` (V49).
- Run option `max_pho_frac` (default `0.3`, the value that was fixed in the code): the cap on the phosphorylated
  fraction of the data-built initial state. Owner-approved; the default leaves every run unchanged.
- **The data a data-driven TF reads are written** (`model_inputs.csv`: `fc_obs`, and `fc_input`, the drive's knot):
  in the bundle they replace that TF's own simulated state of the layer as `prescribed` rows with `value_obs` set
  (an input without a model state, a site under `phospho`, is left out with the warning `input_without_state`).
  New info rule `driven_tf_data_unused`: the driven TF's data in other layers, which nothing uses (the example's
  T1 S_9). Reported by phoskintime-vis; `model_trajectories.csv` is unchanged.
- Validation rule `kinase_value_missing` (error): a kinase with protein data has no value at a protein time point,
  so its drive would be 1.0 there. Reported under `legacy`, raised under `strict`.
- `__all__` in `phoskintime.networkmodel.run.api`, `run.example` and `phoskintime.config_loader`, pinned by
  `tests/test_stable_api.py`, and a deprecation policy for the library interface (one minor release with an alias;
  [Library](docs/Documentation/library.md)).
- **Rust API in the documentation** (API Reference → Rust (cpdust)): the changepoint crate of the Explorer laid out
  as rustdoc shows it -- crate docs, enums, structs with fields and methods, functions, and the WebAssembly C ABI --
  generated from the doc comments of `rust/cpdust/src/lib.rs` by `pixi run build-rust-api`
  (`tools/build_rust_api.py`); `tests/test_rust_api_docs.py` fails when page and source disagree. Every public
  item now has a doc comment (`cargo doc` with `missing-docs` is clean); no Rust code changed.
- Configuration reference: how relative paths in config.toml are resolved, and when `steady_state_all` suits an
  inhibitor chase.

### Fixed

- **The web app's Experiment view always showed the first gene.** A gene clicked in the diagram opened the right
  panels, but the Experiment view went back to the first protein: the export built the experiments of the first gene
  only, and the page kept no chosen gene. Every gene with phosphosites now gets its experiments
  (`experiment_<kind>__<gene>`; on the TNBC run, twelve such genes made 60 panels, 0.5 MB of a 10 MB bundle, and the
  export took no longer). The gene is now one choice shared by every view and kept in the URL (`?gene=`). The
  Experiment view draws the diagram too, and a click there switches the experiment to that gene. The row of a tab
  per page (up to 50) is now three lists: **View** (Model, Gene, Drives, Experiment), **Gene** and **Experiment**.
  An export built before this change still opens, showing the one gene it carries.
  When no genes are named, the export now takes the genes with phosphosites first (each group in the model's
  order), because only they have experiments: on the TNBC run all 17 now come before the first gene without.

- **The exported web app could not render at all.** `webapp-shell.js` looped over an undeclared `handles`
  inside `show_page`, which `mount` calls for its first page, so `mount` raised `ReferenceError` before a single
  panel existed and the page showed only its error line. A revert had removed the handle map's declaration and
  left its use behind. Nothing disposed anything, so the loop is gone, and a node test now mounts the shell
  against a DOM stub so this cannot return unnoticed.
- A variant of the model was built from the run's SBML rather than the enriched copy the panels run on, so every
  experiment panel of a variant would have returned null; `seed_ensemble_draws` re-seeded only the default
  variant's draws, leaving a variant with the independent marginals; `report()["bytes"]` summed a dict keyed by
  file name, collapsing one `model.wasm` per variant into one entry (92.8 MB reported as 64.7 MB); and the
  standalone page loaded only the first compiled directory, so a variant's model would have 404'd.
- **A shared `System` could be updated by one thread and integrated by another.** `System.update` writes the
  parameters in place and rebuilds `W_global`, `tf_mat` and `tf_deg` on the object, so two threads that each update
  and then integrate both read whatever was written last and each returns a trajectory of the other's parameters,
  with nothing raised. Ten call sites update a shared System. `sensitivity_matrix.solve`, `objective_np.trajectory`,
  the runner's Fréchet and post-fit blocks and `posterior_ensemble`'s per-draw loop now hold the System across the
  update and the read (`System.hold`); the PEtab and SBML exports take a copy instead (`System.private`), since they
  read it throughout and the state they left behind was dead. `posterior_ensemble` also reads `W_global` inside the
  hold, which `update` rebuilds when the fit smooths the weights.
- **`progressbar.streams.wrap_logging()` on its own does nothing**, so a logged line would still have been written
  through a live bar: it retargets a handler only onto an already-wrapped stream, so `wrap_stderr()` has to come
  first. Measured both ways on a handler built as `logging.StreamHandler()`.
- **The web app rendered nothing at all.** Two independent faults, both browser-only, neither visible to the test
  suite. The app's `Content-Security-Policy` allowed no inline styles, and sbmlsim-web installs its component CSS
  as a `<style>` in each shadow root and writes every curve's paint as a `style=` attribute, so the whole app
  mounted, simulated and painted nothing; `style-src` now allows `'unsafe-inline'` (a hash cannot cover a style
  attribute without `'unsafe-hashes'`). And the panels asked the engine for `Xsite_<gene>_<site>` selections in the
  distributive family, whose sites *are* their own states: the engine refuses an unknown selection whole, so every
  panel of every distributive run returned all-null curves. The panel layer now asks for the id the family actually
  carries. The model is untouched by both.
- **A built web-app bundle outlived the code that wrote it.** The cache key is now the run, the gene selection, the
  point count *and* a fingerprint of the export recipe, so a change to the declaration no longer serves a stale
  directory for ever; bundles beyond the cache are pruned, newest kept.
- **The Explorer showed a single state as a phosphosite** in the sequential and combinatorial models. A site is the
  sum of the states that carry it (sequential: states j..n−1; combinatorial: patterns with bit j), as in the fit and
  the PEtab export, so sites other than the last reached fold changes of 1e4–1e7. The Explorer now adds
  `Xsite_<gene>_<site>` assignment rules, read from the model's phosphorylation reactions, shows them with the
  observed points as the phosphosites, and takes their fold-change reference at the phospho baseline time. The raw
  states stay available as states. The model's dynamics are unchanged; the values match `model_trajectories.csv`
  `fc_pred` to 3e-7 on all 36 sites of a sequential run.
- A TF weight of exactly 0 is drawn as modulation in the Explorer's SBGN maps, not as inhibition (V46; the standards
  export is unchanged).
- **A run without a console logged nothing while sbmlsim worked** (the fit's repeats, the profile walk): sbmlsim's
  `LogReporter` writes to the `sbmlsim.progress` logger, which had no handler, so its line every 30 s was dropped;
  the end-to-end runs showed 5 to 20 silent minutes in the profile walk. `config.progress.monitoring(log=...)` now
  lends that logger the run logger's handlers (console and `console.log`) while the run is monitored.
- MCMC (zeus) shows its own progress bar per chain (`progress=True`; it was off).
- The lent progress handlers are replaced by the next run in the same process (the runner closes its monitoring only
  at exit): a second in-process run wrote its progress lines into the first run's `console.log`. Found by CI.
- The test suite's 132 warnings: pandas' deprecated `inplace=` (`run/export.py`, `uncertainty/sensitivity.py`,
  `processing/cleanup.py`) and `read_csv(float_precision="round_trip")` replaced (pandas 3.1's default parser
  gives the same values, checked on 400,000 floats); a timer race in an Explorer test that let a warm-up message
  reach the real engine after the test; nbmake's start-up date-parsing deprecation and one intended `exp`
  overflow in a test filtered by message. In the sensitivity cloud plot, the rows without a time or a value are
  still dropped from both the protein and the mRNA frames.
- `model_inputs.csv` was not written for `tf_data_drive_measurement = "phospho"`: the inputs were read after the
  mechanistic site filter, which drops an orphan TF's own sites. They are read from the table the drive is built
  from.
- `phoskintime.__version__` said 0.7.0 (the run records were right: they read the installed package's version).
  `tools/check_release.py` now checks `phoskintime/__init__.py` too.
- `git_commit` in `metadata.json` (and the bundle's `producer.git_commit`) is null unless the code runs from a
  PhosKinTime git checkout. Installed into a virtual environment inside another project's checkout, it recorded that
  project's HEAD. `git_dirty` follows; `code_fingerprint` is unchanged. A run that records neither a commit nor a
  fingerprint is still refused by `make_bundle`.

### Changed

- **Breaking: the library interface moved, with no alias.** `phoskintime.networkmodel.api` is now
  `phoskintime.networkmodel.run.api`, and `phoskintime.networkmodel.example` (with `config_text`) is now
  `phoskintime.networkmodel.run.example`; the old paths raise `ImportError` (the release notes list every moved
  module). The library's names are now a declared **stable surface**: `__all__` in `run.api`, `run.example` and
  `config_loader` (with `shipped_file`), pinned by `tests/test_stable_api.py`. From now on a moved name keeps an
  alias with a `DeprecationWarning` for one minor release (Library page, "What stays put").

- **`networkmodel/` is organised into subpackages** (40347c5 moves, 6f3abfe imports, 3bacb2b, 1b481ac, 9ad4b0a):
  `data/`, `model/`, `fit/`, `uncertainty/`, `sim/`, `run/`, with `utils.py` and `insights.py` at the top. The six
  CamelCase modules are renamed to snake_case with the move, and `sim/simulate.py` became `sim/trajectory.py`,
  because a submodule `sim.simulate` shadowed the `simulate` function `sim/__init__.py` exports. Moves and edits
  are separate commits (hard rule 6). No compatibility aliases: old import paths raise `ImportError`. An AST import
  graph found all 130 modules reachable, so nothing was deleted. Three modules computed the repository root as
  `Path(__file__).parents[2]`, which the deeper layout broke (`MODELS_DIR`, `api.ROOT` -- the working directory and
  `PYTHONPATH` of every subprocess -- and `posterior_zeus`'s default config); they now use
  `config_loader._code_root()`. The `networkmodel`, `time-resolved` and `posterior-mcmc` pixi tasks, the publish
  workflow's smoke import and seven comments in `configs/config.toml` (comments only, no key or value) were
  updated.
- **A run's standards archive makes two network requests** (UniProt, EBI OLS), through pymetadata's cache, and
  neither can fail the run.

- **Writing the model no longer spends eleven minutes checking units.** `exchange/sbml_model.validate_sbml` ran
  libSBML's `LIBSBML_CAT_UNITS_CONSISTENCY` on every write. On a 206-gene distributive model that category alone
  takes **650.9 s and reports nothing**, while the other six together take **1.08 s and report nothing**; the whole
  call now takes 3.03 s with `units=False` (`UNITS_CONSISTENCY`, still reachable with `units=True`). It was paid
  more than once per run — the PEtab export writes the model at θ_start for the fit and again at θ̂, `verify_rhs`
  writes a throwaway copy to check the right-hand side in roadrunner, and every `simulate_sbml` System writes one,
  which is what made the first call of a sensitivity jacobian take minutes. Nothing about the model changes; one
  class of check the writer has never failed is no longer run by default.

  The Explorer's "SBML of <scenario>" download ran the same check through `sbmlutils`
  (`ValidationOptions(units_consistency=False)` now), which is what made it take about eleven minutes on a large
  model; every other category still runs, so a malformed scenario is still refused. `KNOWN_ISSUES` V47 is fixed on
  both paths.

- **sbmlsim 0.63.0 → 0.81.0 and sbmlsim-core 0.58.0 → 0.93.0**, with sbmlutils 0.24.0, pymetadata 0.10.0,
  python-libsbml 5.22.0, petab 0.11.0 and sbmlode 0.3.4. The two fit together again, so KNOWN_ISSUES V34 is resolved
  upstream. A model is now compiled in the process by a JIT (`native-jit`, with `native-c` and `native-tiered`
  beside it) instead of to WebAssembly, and `Simulator` takes `backend=` and `parameter_jacobian=`. A profile that
  finds a better optimum than its fit is classified `not_converged` instead of reporting collapsed intervals, and
  the engine carries only permissively licensed third-party code.
- `app/fast_units.py` is removed. It patched libSBML because sbmlsim 0.63.0 read every reaction's derived unit when
  loading a model, about 130 s on a large network; 0.81.0 no longer makes that call. Loading a sequential model of
  that size now takes 1.8 s without the patch against 1.7 s with it.
- Explorer engine: reaction units are read from the model's extent and time units instead of libSBML's whole-model
  analysis (load 132 s → 3 s on a 1,156-variable network); sbmlsim uses the engine threads it is given; loaded models
  are kept between experiments.
- Explorer page: Experiment and Variables in one wide panel, Start/Stop, plots that fill the window, a steps-bar
  toggle, plain-language help, and PDF figures named `<run>_<family>_<title>_<experiment>`.
- The documentation deploys from `main` (GitHub lets only `main` publish the site); the test and documentation badges
  show `main`.
- Documentation: an Experiment Explorer section on the app page, "States and observed phosphosites" in the Model
  equations overview, and Cite/THIRD_PARTY entries for uPlot, SBML4Humans, scikit-learn, libsbgnpy, SBML2LaTeX,
  KaTeX and the changepoint methods.

### Removed

- One figure per gene: `timeseries_plots/<GENE>_dynamics.png` (`networkmodel/export.save_gene_timeseries_plots`) and
  `steady_state_plots/<GENE>_dynamics.png` (`networkmodel/SteadyStateAnalysis.plot_steady_state_all`), 412 of a run's
  443 PNGs, written twice over and read by nothing: not the run bundle, not the app, and no figure is named in
  `docs/result_directory_contract.md`. A run writes 31. The Explorer and phoskintime-vis draw any protein from
  `model_trajectories.csv` and the run's observations.
- The elapsed-time column of `config/logconf.ColoredFormatter`, with the width, padding and ANSI-stripping that
  right-aligned it. It timed its own formatter, one of which is built per module at import, so modules disagreed
  about the same instant. Phase timings come from the progress activities.
- `tqdm`, replaced by `progressbar2[fast]`; `config/logconf.TqdmToLogger`, which nothing used.
- The JAX-era `xp` array-module argument of `Prior.residuals`, `Prior.neg_log_density`, `Prior._pooled`,
  `NoiseModel.neg_log_prior`, `baselines.model_fold_change` and `KinaseDrive.evaluate`: JAX went in v0.7.0 and every
  caller passed numpy.
- `ProcessPoolExecutor` from the Morris sensitivity and `multiprocessing.Pool.map` from `build_W_parallel`'s result
  collection; the finite-difference Jacobians of the band work, replaced by CVODES forward sensitivities.
- The `coverage-badge` dependency and the `coverage-badge` and `coverage-all` tasks (the badge generator does not run
  on Python 3.14); `test-cov` reports coverage.

## [0.7.0] - 2026-12-03

### Changed: repository layout (entries below name modules without the `phoskintime.` prefix)

- The library moved into the package `phoskintime/` and is imported as `phoskintime.<module>`; `config.toml` and the
  prior files moved to `configs/`; `priors_legacy.toml` was removed.

### Added

- **In-silico experiments** on a fitted model (`networkmodel.sim`, issues #90-#92, #95, #96): kinase inhibition and
  knockout, gene knockdown, edge removal, timed drug and washout, stimulus withdrawal, dose-response and design D5;
  bands over posterior draws; the experiment bundle with lineage; the browser engine (SBML compiled to WebAssembly
  with sbmlsim-core) with a go/no-go check; a conformance suite (roadrunner, sbmlsim, browser engine) on golden
  synthetic models. Command line `phoskintime simulate`, library `api.simulate`, and an Experiments card in the app.
- Every fit writes its fitted model to `model/model.xml`; the run bundle carries it (`provenance/model/model.xml`).
- **Standards archive** `phoskintime export standards --run <run> --out <dir>` (R1–R6, `networkmodel/exchange/standards.py`):
  one COMBINE archive (pymetadata) with the SBML model at θ̂ (sbmlutils), its equations (sbmlode), SBGN PD and AF maps
  (libsbgnpy, `exchange/sbgn.py`), CellML (sbml2cellml, `exchange/cellml.py`), sbmlsim experiments (the timecourse and
  design D5, `exchange/experiments.py`), a global sensitivity (Morris or Sobol) and the PEtab v2 problem; every part is
  validated and the experiments rerun from the extracted archive. sbmlsim 0.63 has no SED-ML: the experiments are
  sbmlsim simulations as JSON (KNOWN_ISSUES V37). Annotations are checked against the identifiers.org registry
  (`exchange/combine.py`).
- **Generated model equations** in the docs (`tools/build_equations.py`, sbmlode; run by `docs-build`), and the page
  "Standards and tools" with each tool's role and citation (`networkmodel/exchange/credits.py`; THIRD_PARTY.md).
- **Mechanism files** (`models/*.toml`, format `phoskintime-mechanism/1`, `networkmodel/mechanism.py`): the reactions
  and rate laws of PhosKinTime's four models are files; a run can name its own (`[networkmodel] mechanism`,
  `--mechanism`), for another PTM type or other rate laws (example: `models/examples/acetylation_mm.toml`). The four
  built-in files reproduce the v0.7.0 plans exactly.
- **Second fit engine** `fit_engine = "pypesto"` (`networkmodel/fit_pypesto.py`): AMICI forward/adjoint sensitivities
  with fides, in the new `amici` pixi environment; both engines score with PhosKinTime's objective.
- **MCMC posterior** with zeus (`networkmodel/posterior_zeus.py`; `[networkmodel.posterior] method = "mcmc"`): from
  the Laplace start, per protein or the whole network, HDF5 checkpoints and resume, MPI (`pixi run posterior-mcmc`) or
  a multiprocessing pool, corner plots with the Laplace ellipses.
- Config sections `[networkmodel.posterior]`, `[networkmodel.posterior.mcmc]`, `[analysis.ensemble]`,
  `[analysis.cbc_dec_26]` (`networkmodel/sections.py`; unknown keys refused).
- **Three ways to use PhosKinTime**, as KinOpt and TFOpt: the command line `phoskintime` (`example`, `validate`,
  `run`, `bundle create|verify|inspect`, `analyze <name>`, `export sbml|petab`, `app`, `prep`, `clean`), the guided
  app in the browser (`phoskintime app`, `networkmodel/app/`, standard library only) and the library
  (`networkmodel.api`: `validate_inputs`, `run`, `read_results`, `make_bundle`, `check_bundle`, `write_example`).
- **Run bundles** for PhosKinTime-Vis (`common/bundle`, contract 1.0 in `contracts/phoskintime/1.0`); every run
  writes `<run>/<run name>.pkt.zip` (`--no-bundle`).
- Run bundle tables `sensitivity` (the Morris indices, when the run computed them) and `steady_state` (per protein R,
  P_unphos, P_phos, P_total at the end of the steady-state simulation); `steady_state_protein_summary.csv` gains a
  `time` column (the final time; no value changes). phoskintime-vis's Sensitivity and Steady-state panels get data.
- `phoskintime example`: a synthetic example project (`networkmodel/example.py`, also the end-to-end test inputs).
- `optimization/frechet_selection.csv`: the Fréchet distances of the kept fit by layer (formerly only inside the
  dashboard pickle), also in the bundle's `metrics`; the fit is kept by its objective, not by these distances.
- Brand marks in the KinOpt/TFOpt family style (`tools/build_brand.py`, `docs/assets/brand/`); documentation on
  `zensical.toml` with the logo, a command-line page, an app page, a library page and the run-bundle page; README in
  the sibling layout. The release workflow gains a `pypi` job (trusted publishing from the GitHub environment `pypi`,
  gated by a smoke test of the installed wheel).

- **Tutorials** 00–11 (`notebooks/NN_*.ipynb`, synthetic example, each step cross-referenced to the matching
  KinOpt/TFOpt tutorial), executed and rendered into the documentation by `tools/build_tutorials.py` (`docs-build`,
  `docs-tutorials`). The series starts with the model (01: mechanism files, the SBML model, a mechanism of your own)
  and covers the fit in sbmlsim or AMICI/pyPESTO (07), profiles, the Laplace posterior, zeus MCMC and prediction bands
  (09) and the exports (10); the JAX building-blocks notebook was removed. Notebooks 00–06 run in the unit suite.
- `api.problem(config)`: the estimation problem of a config (network, System with its mechanism and SBML model, θ
  layout, resolved prior, objective) built in-process without fitting.
- A captioned video of the app on its documentation page (`tools/record_app_video.cjs`).
- Docstrings (Google style) for every public module, class, function and method of the library, for the API
  reference; about 20 docstrings that misdescribed the code were corrected (docstring-only changes, checked by
  `tools/check_docstring_only.py`).

### Changed

- Run bundle contract 1.1: identifiability columns of `parameters` and `profile_likelihood`, the profile walk's record
  and the fitted model in `provenance/`, the all-versions DOI; 1.0 bundles are still checked.
- Parallel work scales to the machine by default (all available cores but one): `cores = 0` is the new value in
  `config.toml` (was 80), and post-run profiles, the app and the AMICI/pyPESTO comparison no longer default to one.
- A finished run is not changed (D2 P6): `analyze profiles`, `design`, `insights` and `temporal` write under
  `<run>/analysis/<name>/` (or an `--out` outside every run), each with a `record.json`.
- Fixed parameters (no data influence, e.g. a data-driven TF's own rates) are left out of the prior term; runs
  fitted before rebuild with their own convention (`priors_resolved.csv`, column `fixed_in_term`).
- The time-resolved export evaluates the run's own SBML model (every family, mechanism file, data-driven TFs); its
  agreement with the fit is accepted within 5e-8 of the largest state (formerly 2e-7 absolute).
- A kinase acting as a TF under `tf_kinase_input = "drive"` is written with its drive in the SBML (not Kt/c_k), so a
  kinase knockout is defined.
- **Defaults (owner decisions 2026-12-02, Part E evidence in .final/reports/E_FREEZE_PROPOSAL.md):** `tf_orphan_policy = "data_drive"` (was `proxy`: on B4–B7 the data term is 6.0–9.5 % lower, almost all mRNA, and the ABL2 self-feedback of N31 is gone); `tf_kinase_input = "drive"` (was `activity`); `n_starts = 20` (was 5: B5 found its best minimum with 5 starts with probability 0.66, with 20 with 0.99). Finished runs that did not record an option rebuild with its former value.
- Profile labels: a side is flat (unbounded) only if its converged refits stay below the threshold and reach the
  box bound (one point suffices: sbmlsim's adaptive walk steps to the bound in one step when the profile is flat), or
  if the data-only reference sits on that bound; a walk that stops short of the bound is "not assessed".
- SBML: a TF that is a kinase enters the TF input as `K * tf_activity_time` (1 min): the units are consistent (no libSBML 10513 warning on `TFinput_*`), the numbers unchanged (KNOWN_ISSUES V33). New option `tf_kinase_input = "activity" | "drive"` (default "activity"); "drive" uses the dimensionless drive K.
- Output cleanup: the pymoo/JAX-era files are no longer written (`pareto_X.npy`, `pareto_F.npy`, `pareto_F.csv`, `pareto_front.xlsx`, `fit_result.pkl`, `correlation_*`, `dist_*`, `distribution_gene_params.png`, `optimized_entities.json`, `pred_*_picked.csv`); the fit's Fréchet distances stay in `optimization/frechet_selection.csv`; `phoskintime analyze accumulators` reads `model_trajectories.csv`.
- New option `fit_tolerance` (default 1e-12): ftol/xtol/gtol of sbmlsim's least squares in every fit; sbmlsim's default 1e-8 stopped up to 2.2e-5 (relative objective) above the minimum on the real models (KNOWN_ISSUES V40; owner decision).
- PEtab observables (the problem sbmlsim and AMICI fit) floor the fold change like PhosKinTime: `max(x, 1e-12) / max(base, 1e-12)` (KNOWN_ISSUES V39; owner decision).
- **`phoskintime analyze temporal` runs in sbmlsim** (R7): Sobol indices of every protein's total amount over time on
  the run's SBML model, in one scan; it varies c_k and each TF's A, B, C, D and tf_scale (the A5 set, which was never
  committed: the former script varied the TFs' E_i, KNOWN_ISSUES V36). Tables `gsa_<protein>.csv` next to the
  heatmaps; `--samples` must be a power of two; `--seed`. The engine agrees with the former SALib implementation
  within 0.011 in the total-order indices (models 0/1/2/4, synthetic).
- Exported SBML models cite sbmlutils, pymetadata and libSBML with the release DOI of the installed version.
- Docs math: `pymdownx.arithmatex` in generic mode with `\( \)` and `\[ \]` delimiters for KaTeX (the former
  settings were not arithmatex options, so no math was protected from Markdown).
- `scripts/` is gone: the user-facing analyses are `networkmodel/analysis/` (`phoskintime analyze`), the SBML and
  PEtab exports `networkmodel/exchange/` (`phoskintime export`), `common/utils/tables.py` is
  `phoskintime analyze kinopt-tables`; the LK-1/LK-2 entry checks moved to `tools/`, the CBC 2026 poster figures to
  `tools/cbc_dec_26.py` (any protein of a run); the other EGFR provenance scripts are removed.
- The docs deployment builds with the pinned Zensical of the pixi docs environment and deploys from `global`
  (it was set to `main`).
- networkmodel: a failed multistart is an error (P4). The silent fallback to one start from the default parameters
  is gone; the run exits non-zero and `metadata.json["multistart"]` records `requested`, `status: "failed"` and the
  error. A finished multistart records `requested`, `completed` (successful starts), `failed`, `resumed` and
  `resumed_start_ids` (starts taken from checkpoints) next to the existing per-start record.

### Fixed

- Runs with `initial_condition_policy = "steady_state_all"`: the exported model (`model/model.xml`, used by in-silico
  experiments and the bundle, and the standards archive) starts from the fit's rest state, not from the data values
  (KNOWN_ISSUES V45).
- `analyze summary` counted no two-sided and no flat parameters.
- `validate` accepts a mechanism path relative to the config folder, reports a config that does not load instead of a
  traceback, and warns about short time series; kinases without protein data are logged.
- The app's "profile likelihood" setting profiles every parameter (`profile_indices = "all"`), keeps the chosen
  experiment target, and shows only the last state of progress bars.
- `analyze kinopt-tables` reads workbooks that follow the file contract and needs only its output folder.
- Profile likelihood intervals could be too narrow (KNOWN_ISSUES V44): the walk now re-optimises every step also from
  jittered restarts, in parallel over parameters and restarts, with results independent of the number of workers
  (`profile_walk`, `profile_restarts`, `profiles/profile_walk.json`; `profile_walk = "legacy"` reproduces earlier
  results).
- The wheel ships the mechanism files (`share/phoskintime/models`): an installed package could not build a network.

### Removed

- The prior option `noise_var = "pilot"` (it could not run): a priors file that sets it is refused.
- **Orphan-TF policies `proxy`, `state` and `drop`** (owner decision 2026-12-02): `tf_orphan_policy = "data_drive"` is the only policy (KNOWN_ISSUES N31). A TF without the chosen data still falls back to its own state or loses its edges (`data_drive_fallback`). A finished run made with `proxy` cannot be rebuilt. The data-driven TFs' own rate parameters stay fixed and are left out of the prior term.
- **Config keys** (owner decision 2026-12-02; an old config that sets them loads and ignores them): `loss`, `weighting_method_protein/_rna/_phospho`, `[networkmodel.models] available_models`, `app_name`, `version`, `parent_package`, `citation`, `doi`, `github_url`, `docs_url` (from the package and CITATION.cff, `config_loader.project_info`), `fc_baseline_near_zero` (1e-12, a constant), `sensitivity_top_curves` (20), the `[networkmodel.hyperedge_preprocessing]` keys `output_subdir`, `batch_size`, `plot_generation`, `csv_export`, `[paths] results_dir` and `logs_dir`, and the `[analysis.cbc_dec_26]` section (now the options of `tools/cbc_dec_26.py`). `use_initial_condition_from_data` merged into `initial_condition_policy`: its `false` is the new value `"model_defaults"`.
- `tests/test_golden_problem.py` and `tests/fixtures/golden_problem/`: bit identity with commit 5ae4d13 under the legacy defaults (proxy, L-BFGS-B, `--multistart-parallel`), none of which exists any more.
- `posterior_sampling`, `posterior_num_samples`, `bayes_chains` (use `[networkmodel.posterior]`);
  `bayes_sigma_prior_sd` renamed `sigma_prior_sd` (same value). Old configs are refused with the replacement named.
- The JAX backend (owner decisions PHASE_FINAL_ADD5/ADD6 D): the JAX right-hand side, the JAX optimizers
  (L-BFGS-B, projected gradient, SLSQP) and their multistart, the NUTS posterior (numpyro), the hyperparameter scan and
  the JAX profile walk. The fit, the profiles and the posterior run in sbmlsim on the run's SBML model / PEtab problem;
  every simulation runs in libroadrunner. jax, jaxopt, diffrax, optimistix, numpyro, optax and jaxtyping are no longer
  dependencies.
- Observable scaling (T1.3, `observable_scaling` = `analytic_scale` | `analytic_scale_offset`; owner decision
  2026-12-02): the observable is the fold change; runs made with it are not rebuilt.
- Config keys of the removed parts (`config_loader.RETIRED_KEYS`): `optimizer`, `lbfgsb_*`, `slsqp_*`,
  `kkt_stationarity_tol`, `max_iter` / `n_gen`, `multistart_parallel`, `hyperparam_scan`, `posterior_num_warmup`,
  `bayes_pooling`, `bayes_tau_scale`, `bayes_target_accept`, `bayes_max_tree_depth`, `profile_method`,
  `profile_stop_after`, `profile_grid_size`, `observable_scaling`, and their command-line flags. A config that sets
  one is refused with the reason. (`fit_engine` returned with "sbmlsim" | "pypesto"; "jax" stays refused.)
- Both Streamlit dashboards (`dashboard/`, `networkmodel/dashboard_app.py`, the `dashboard`, `dashboard-dev` and
  `network-dashboard` tasks), the dashboard pickle `artifacts/dashboard_bundle.pkl` (`networkmodel/dashboard_bundle.py`;
  PhosKinTime-Vis reads the run bundle instead), the compatibility package `global_model/`,
  `common.external_results.inspect_external_results` (dashboard only), the legacy Streamlit app
  `scripts/legacy/compare_mechanisms.py` and `scripts/export/export_model_documentation.py` (failed at import since
  before v0.7.0, KNOWN_ISSUES V26). Their last commit is 6d73041.
- Dependencies used only by removed code (owner approval): streamlit, ansi2html, gravis (default environment),
  adjusttext, scikit-learn, graphviz, python-graphviz; pixi.lock drops 22 packages, no version changes.
- `mkdocs.yml` (replaced by `zensical.toml`), and outdated documentation (dashboard guides, the old CLI reference,
  the scripts page, unreferenced images and the LC-MS background page).

- **protwise** (the per-protein ODE workflow) and everything only it used (owner decision, 2026-11-30): the
  `protwise/` package, the `model` and `all` CLI commands and the `model` / `phoskintime-all` pixi tasks, the
  dashboard's ProtWise launcher, panel and "PhosKinTime all" entry, the `[ode]` section of `config.toml`,
  `config/config.py`, `config/helpers/`, `common/utils/latexit.py`, the protwise report helpers in
  `common/utils/display.py`, the linear initial-condition helpers in `common/initial_conditions.py`,
  `networkmodel.backend.optimize_scalar_objective_tracked`, the protwise branch of
  `scripts/export/export_model_documentation.py`, `scripts/analysis/protwise_drive_check.py`,
  `examples/protwise_optimization_sanity.py`, notebook 03, the protwise documentation pages (models, steady state,
  parameter estimation, confidence intervals, knockout, plotting) and their tests. Baselines B1 and B3 (protwise) leave
  the parity set. The network model is unchanged: networkmodel modules now import `setup_logger` from
  `config.logconf`, and `config/constants.py` keeps only the `[paths]` constants (the shared log folder is now
  `<logs_dir>/phoskintime_logs`). KNOWN_ISSUES entries on protwise are kept and marked closed.

## [0.7.0a1] - 2026-11-30

Pre-release. A software release of the work since v0.6.0: the optimiser and identifiability work (branch opt/2026-12)
and phase MX (branch mx/2026-12). **No scientific claims are made from this pre-release.** The shipped KinOpt workbook
was produced with a KinOpt defect that builds kinase activities from other proteins' series (KNOWN_ISSUES N38), so
every KinOpt-based weight and c_k prior centre is provisional, and protwise results on that workbook are invalid. The
identifiability labels are provisional (N30). v0.7.0 is reserved for the contract freeze, whose scientific report
uses corrected inputs.

### Phase MX M3 (branch mx/2026-12) — changed results

- Review fixes for the new options: `tf_data_drive_measurement = "phospho"` now sees the orphan TF's own sites; SBML export refuses runs with another orphan policy, weight smoothing or pre-equilibration; empirical-Bayes members in an indefinite Hessian direction are left out of μ as well as τ; `scripts/analysis/temporal_sensitivity.py` keeps its orphan-TF redirection.
- **Default prior: log-normal (PRIOR-B, owner DECISIONS_M2 1).** `priors_lognormal.toml` is the new default
  (`[networkmodel] prior_file`): ln θ ~ N(ln design middle, ((ln max − ln min)/4)²) for rates and scales; c_k on the
  KinOpt β when 0 < β inside the design box, else the design middle (recorded); tf_scale flat; strength one
  pseudo-observation per parameter (κ₁ = mean_m λ_m · noise_var_m / N_m over modalities with N_m > 0 and λ_m > 0;
  `noise_var = "design_delta"`: δ² = 0.01 per modality; options `"pilot"`, σ̂² = RSS/n_eff of one prior-off fit, and a
  per-modality table; rule and values recorded in metadata.json and priors_resolved.csv), summed. Every networkmodel fit with the default
  config changes (B4–B7); B1–B3 (protwise, notebook 04) are unchanged. `priors_legacy.toml` reproduces the v0.6.0 prior.
- **Pooling** (`[group.<name>] pooling`, any group but `tf_scale`, optional `group_by` subgroups): `"none"` (default),
  `"fixed_tau"` (μ fitted, τ fixed, default 1.0) or `"empirical_bayes"` (μ, τ from a Laplace-approximate marginal
  likelihood in an outer loop around the fit; stops when μ and τ settle in two consecutive iterations, at most 50,
  and flags non-convergence). Intended for large networks. Options only; the default is unchanged.
  Estimating τ jointly with the kinases under MAP was removed (it collapses τ; KNOWN_ISSUES N27/N29).
- **Restart from stall (N26 2b).** An L-BFGS-B run that stops `near_converged` is restarted once with a fresh
  L-BFGS-B from its end point (fits, multistart starts, data-only reference, profile refits); `restarts` and
  `status_before_restart` are recorded. Results change where a stop was near_converged.
- New option, default unchanged: `[networkmodel] parameterisation = "softplus" | "log"` (`--parameterisation`):
  optimizer coordinate of the positive parameters (T1.1). The softplus default is bit-identical to before; the
  coordinate is recorded per run and readers of a finished run use the run's own value.
- KNOWN_ISSUES N26 corrected: the objective's noise at tol 1e-8 is ≈ 3e-9 (not 1e-5); comparison thresholds adopted.
- New, separate validation environment `validation/petab` (PEtab / pyPESTO / AMICI, own lock; main lock unchanged).

### Phase MX (branch mx/2026-12), no result changes
- Changed output (S6): `scripts/analysis/mechanistic_insights.py` takes transcriptional strength from the model's TF
  terms, not from E_i (a dephosphorylation rate; N8). The `3_Saturation` sheet now has `Transcription_Gain`
  (max_t synth_i(t)/A_i) instead of `TF_Efficacy_Alpha`, and `4_Feedback_Gain` has `TF_Weight` (the row-normalised TF
  matrix weight) instead of `Efficacy_Alpha`. `scripts/analysis/temporal_sensitivity.py` uses the fitted network and
  parameters of the run via `networkmodel.PosteriorObjective.load_run_system`, the code the rebuild uses (N31, 3c).
  Its output changes for every run.
- S6 (options only; defaults unchanged): `observable_scaling` scales are bounded below by 1e-6, with signed offsets
  (`analytic_scale_offset` gave negative scales without the bound; DECISIONS_S6 3a). New `data_drive_fallback` =
  `"state"` (default) | `"drop"` for TFs without the chosen data under `tf_orphan_policy = "data_drive"`. Runs that
  predate the key are rebuilt with `"drop"`, their behaviour then. Under weight smoothing (λ > 0), all-zero
  kinase-site rows also get uniform weights (3d). A c_k without data influence because its KinOpt weights are ~0 is
  labelled "not identifiable: no data influence; set by the KinOpt weight (N32)" (3e): this changes the label text
  of c_k[CDK1] in B4–B7 `parameter_status.csv` and adds `zero_influence.set_by_kinopt_weight` to `metadata.json`.

- networkmodel options `tf_orphan_policy` = `"proxy"` (default) | `"state"` | `"data_drive"` | `"drop"` (N31) and
  `weight_smoothing_kin` / `weight_smoothing_tf` (λ in [0, 1], default 0; N32). One shared implementation for the
  runner and the rebuild; the unused proxy code in the model index, driver map and TF matrix is removed. Defaults
  unchanged; every replaced orphan and dropped edge is now logged as a warning.
- networkmodel option `[networkmodel] observable_scaling = "analytic_scale" | "analytic_scale_offset"` (closed-form
  scale, and offset, per series at every evaluation). Default `"fold_change"`, unchanged.
- networkmodel option `[networkmodel] initial_condition_policy = "steady_state_all"` (pre-equilibration of all states
  under the pre-stimulus drive, implicit gradients; `steady_state_tol`). Default `"data"`, unchanged. `optimistix` is
  now a direct dependency (same version as before, `pixi.lock` unchanged).
- networkmodel: a restarted profile run resumes. The reference and every finished parameter are checkpointed in
  `<output_dir>/profile_checkpoints/` (written atomically); rerunning the same command into the same output folder
  repeats the fit and takes finished profiles from there. A checkpoint is used only if the fit, inputs, settings,
  configuration, library source, package versions and grid size are unchanged; parameters with failed grid points
  are computed again. Profile results are unchanged; worker summaries are now ordered by parameter index.
- networkmodel: a restarted multistart fit resumes (P4). Every start that finishes is checkpointed at once in
  `<output_dir>/multistart_checkpoints/` (start id, seed label, start vector, summary row and θ; written atomically),
  for `multistart_parallel` "threads", "processes" and sequential runs; rerunning the same command into the same
  output folder computes only the missing starts. A checkpoint is used only if the inputs, priors, recorded
  settings, configuration, library source, package versions, start vector, bounds, optimizer settings, number of
  starts, seed and parallel mode are unchanged; failed starts are computed again. Outputs and the selected start
  equal those of an uninterrupted run.
- networkmodel: the right-hand side's intermediates (K_raw, Kt, S, driver activity, TF input, effective synthesis)
  come from one function, `rhs_aux`, which `rhs` calls. Fitted outputs bit-identical (B2, B4–B7).
- New, off by default: time-resolved export (`--export-time-resolved`, `pixi run time-resolved --run-dir <run>`):
  every model quantity at the knot times and on a continuous grid, computed by the right-hand side's own functions
  from one solve (nothing re-interpolated), written to `time_resolved/`. Existing outputs unchanged;
  `S_rates_picked.csv` is knot times only.
- Declarative objective prior (PRIOR-A): `[networkmodel] prior_file` (new key; default `priors_legacy.toml`, which
  reproduces the previous prior exactly) and `--prior-file`; `networkmodel/priors.py` validates the file, resolves it
  per parameter and is the objective's only prior interface. Every run writes `priors_resolved.csv` (+ sha256 in
  `metadata.json`). Fitted outputs bit-identical (B1–B7). Posterior rebuilds read the run's own resolved priors.

### C1 final decisions (owner, branch opt/2026-12)

- protwise multistart demo: start rule changed; fitted protwise results unchanged (notebook 03 uses the shared
  multistart start generator, now log-uniform in physical space; its optimization/ tables change, its fitted
  parameters and trajectories do not).
- The data-only profile reference is the best usable refit from the fitted values and the best kept multistart
  solutions (up to 5). Usable reference and profile points: converged (KKT ≤ 1e-6) or near-converged (≤ 1e-5, the
  N26 noise level), with the status recorded per point; labels resting on near-converged evidence end in
  "(approximate: near-converged)". "not assessed" only without a usable reference start or with fewer than two
  usable points on a side. Profile labels change (more sides assessed); fitted values unchanged.
- parameter_status.csv and metadata.json gain value_fit, value_data_only, profile_lower, profile_upper (threshold
  crossings of the data-only profile) and fit_inside_interval; a fitted value outside its interval is marked
  "fitted value set by the prior" and is not a point estimate. Without profiles the new columns are empty.
- `PHOSKINTIME_PROFILE_WORKERS` (environment, default 1): number of parallel profile workers.
- Profile reference refinement: a profile point that beats the data-only reference by more than 1e-5 triggers a
  reference refit from that point and a full profile recompute (at most 3 rounds); parameters still beaten are
  "not assessed (reference unstable)". Labels can change (B5: 16 of 21); fitted values unchanged.

### C1 decisions (owner, branch opt/2026-12) — changed results

- Profile likelihoods are data-only: the prior is off for the reference optimum (a data-only refit from the fitted
  values, `profiles/profile_reference.json`) and for every profile refit. The grid is log-spaced in physical units,
  centred on that reference, out to both bounds (≥ 3 points within one decade); each side is walked outward. Only
  converged refits count; a side with fewer than two is "not assessed" (new labels "upper/lower limit only (other
  side not assessed)"); points below the reference are flagged in metadata, not refitted. Threshold
  χ²(1, 0.95)·f_ref/n_eff (n_eff = residuals without baseline rows): approximate; no proper likelihood yet (N6).
  Changes every profile and identifiability label; fitted values unchanged.
- Multistart starts 1..n−1 are log-uniform in physical space within the bounds (were uniform in the raw softplus box).
  **Changed results**: different starts and kept fits on B2 and B4–B7 (kept objective +1e-5 to +8.5e-5 on B4–B6; flat
  Dp_i move by up to ×1000).
- The saturating model's tf_scale ceiling override (6 / 10) is removed; tf_scale and the A_i box follow one rule for
  every model. **Changed results** for model 4 (B7: objective change < 1e-6).
- metadata.json `solver_stats`: ODE solver steps, accepted/rejected steps and the max_steps fraction of one solve at
  the fitted optimum. model_parameters_kinases.csv gains `Is_estimate`. Model 2 bounds raise without `idx.n_sites`.
  The profile rebuild is cross-checked against the fit's data terms (`rebuild_check`).

### Renamed: `n_gen` → `max_iter` (no result change)

- The iteration limit of the ProjectedGradient optimizer is now `[networkmodel] max_iter` and `--max-iter`.
  `n_gen` / `--n-gen` are still accepted (deprecation warning; giving both keys is an error); saved posterior/profile
  run configs with `n_gen` still load.

### Pre-merge round (owner decisions, branch opt/2026-12)

- A_i bounds include the TF modulation factor ([B_min R_lo/(1 + tf_max/2), B_max R_hi (1 + tf_max)] when the
  network has TF edges); the C_i upper bound includes the phospho outflux ((D_max + κ Dp_max) P_hi/R_lo, κ = 1, or the
  maximum sites per protein for the combinatorial model). Fitted objective changes ≤ 6e-5 on B4–B7.
- One c_k upper rule for all models, clip(0.1/var(Kmat), 5, 15); the sequential, combinatorial (2.5) and saturating
  overrides are removed (no model needed its own limit; `CK_MODEL_LIMITS` is the place for a documented one).
- Identifiability labels: interior parameters are "not assessed" unless profile likelihoods were run; then
  "estimate (two-sided)", "upper limit only", "lower limit only" or "not identifiable (flat)". Only two-sided
  parameters count as point estimates in parameter_status.csv, metadata and the export tables.
- Prior centres checked: all inside their bounds (the prior is 24–28 % of the fitted objective on B4–B7).

### Parameter bounds and identifiability (N22, owner decisions, branch opt/2026-12) — changed results

- Rate constants B_i, D_i, E_i, Dp_i (1/min) and the c_k lower bound now come from the sampling design:
  k_min = -ln(1-δ)/T, k_max = -ln(δ)/Δt_min of the modality's configured observation grid, δ = 0.1 (assumption: no
  replicate data). For the default grids: 1.1e-4 to 9.21 /min (protein, phospho), 1.1e-4 to 0.576 /min (RNA). Replaces
  the hard-coded constants (B_i 0.005–0.15, D_i 0.01–0.1, Dp_i 0.01–5, c_k ≥ 0.01, E_i 0–20/5/8). All networkmodel
  fits change (B4–B6 objective −50 %, mainly phospho).
- A_i and C_i bounds are coupled to the rate bounds and the fold-change range of the data (×/÷ 1.5):
  A_i = [B_min R_lo, B_max R_hi], C_i = [D_min P_lo/R_hi, D_max P_hi/R_lo] (saturating: ×(1+R)), so every steady state
  inside the data range is reachable; fitted A_i/C_i no longer stop on their bounds (B4–B6).
- The c_k upper bound is the continuous rule clip(0.1/var(Kmat), 5, 15) instead of the step at var = 0.02 (N23, N25).
  No fit reaches it (B4–B6 fitted values unchanged); random multistart start boxes change.
- Parameters without data influence are detected when the network is built: a c_k whose kinase has only edges with
  |α| <= 1e-12 (and no TF output) is fixed at its start value and reported as "not identifiable: no data influence"
  (metadata.json `zero_influence`); sites without kinase inflow are reported (N24). B4–B6: c_k[CDK1] fixed, MAPK3_T_202
  reported; fitted values unchanged.
- Parameters within 1 % of a sampling-design bound are labelled "below resolvable rate (half-life > X)" or "above
  resolvable rate (half-life < X)" (other bounds: "at optimizer bound"), in the new parameter_status.csv, metadata.json
  `parameter_status`, and new status columns of model_parameters_{genes,genes_psites,kinases}.csv. Values unchanged.
- Default optimizer: L-BFGS-B (`optimizer = "lbfgsb"`) with `n_starts = 5` seeded starts, the best kept; every start
  is reported as converged (KKT <= 1e-6), near_converged (<= 1e-5) or not_converged (multistart_summary.csv,
  metadata.json `multistart`). ProjectedGradient stays selectable. All networkmodel fits change (B4–B6 −3 to −5 % vs
  ProjectedGradient at 200 iterations under the new bounds).
- Review fixes (no fitted value changes): E_i of a protein without phosphosites is fixed and labelled "not
  identifiable: no data influence"; a finite run with KKT residual <= pgtol is classed converged; c_k at its floor is
  labelled by its time constant 1/c_k; the Dp flags in model_parameters_genes.csv match sites exactly; masked
  parameters are no longer counted in the active set; multistart metadata states the start rule (one random stream).

### Bounded optimizer (O01)

No fitted result changes with the default settings (B2 and B4–B6 outputs are bit-identical).

- New `[networkmodel] optimizer = "projected_gradient" | "lbfgsb"` (default `"projected_gradient"`) and `--optimizer`:
  scipy L-BFGS-B on the raw box bounds with the jax gradient, for the fit, multistart and profiles.
- The optimizer used, its stopping criteria, stop reason, KKT residual and active set are recorded in `metadata.json`.
- Multistart and profile tables report the optimizer actually used and its own convergence status (multistart rows
  said "converged" unconditionally before), and gain `stop_reason` (multistart also `kkt_residual`, `active_set_size`).
- The log no longer says `n_gen` is "accepted but ignored": it is the optimizer iteration limit.

## [0.6.0] - 2026-11-27

### Round 2 (2026-11-26, owner decisions)

- Posterior/profile rebuilds read the run's own recorded settings (scaling, time grids, baseline times, solver) from
  its metadata.json, never the current config.toml; a different model is refused.
- New config keys: `fc_baseline_near_zero` (fc_start), `drive_extrapolation` ("hold" default — the stimulation is
  sustained in this dataset — or "baseline" with `drive_baseline_tau`); protwise `[ode.fit] ic_policy`
  ("steady_state" default, "estimate" opt-in) and `ic_estimate_bounds`. Simulations past the last kinase knot warn.
- SBML export re-enabled: the kinase drive is encoded exactly as the fit's PCHIP drive (piecewise cubic); the
  exporter's own check passes (max RHS difference 5.6e-17 on the reference fit).
- protwise initial conditions (results change): per species the measured t0 value, otherwise the model's own steady
  state from the current parameters (e.g. R(0) = A/B), or an estimated value (opt-in); randmod starts from
  independent site occupancies.
- Documentation: k = 1.0 in protwise is a fixed, non-identifiable constant; the sequential model uses residue order as
  reaction order.

### Changed results (2026-11-26, owner decisions)

Network model (results of earlier runs are not reproducible with this version):
- **N20** sequential model: a measured site is compared with its occupancy (sum of the states in which it is
  phosphorylated), in the loss, the export and the initial conditions.
- **N9** combinatorial model: protein degradation D_i applies once per molecule (decay of state m = D_i + sum of the
  phospho-site losses Dp_i of its sites).
- **N5** one ODE solver setting (rtol = atol = 1e-8, max_steps 200000) for the fit, the exports, the steady-state run,
  sensitivity and the posterior/profile rebuild (the fit used 1e-6, the export 1e-5/1e-7).
- **N7** `scaling_method = "fc_start"`: each data series and each model trajectory is divided by its own value at the
  baseline time (t = 0; first RNA time for RNA); bad baselines are skipped and counted; scaled observations are saved.
- **N17** the kinase drive is a monotone cubic (PCHIP) through the measured points, identical in fit and exports; it is
  held constant outside the measured range. The SBML export is blocked until it can encode this drive.

Protein-wise model:
- **P1** RNA is read at the RNA observation times for any time grid, also in the sensitivity analysis.
- **P4** each gene starts from its own t = 0 data.
- **P8** missing (NaN) targets are masked and counted; a failing gene no longer stops the run.

### Clean-up without result changes (2026-11-26, owner decisions)

- metadata.json records the effective settings of each run (loss, solver settings for fit/export/steady state, bounds,
  weighting, scaling, kinase drive, seeds).
- **N3** weighted MSE is the only loss (`loss = 0`; other values are rejected); the unused robust-loss module is deleted.
- **N4** uniform weighting only; **N2** bounds only from the data-derived calculation (`[networkmodel.bounds]` removed);
  **X8** inference keys moved to `[networkmodel]` (`profile_grid_size = 10`, the value in effect), misplaced keys warn.
- **X12** the unused `[ode.bootstrap]` setting is removed; **P3** the `normalize_model_output` flag is removed.
- **N10** the legacy numba `System.rhs` is retired; the steady-state |dy/dt| file now uses the fit RHS (its values change).
- **N12** the PINN/NeuralODE code moved to `experimental/` and is refused by the runner.
- **N6** posterior sampling is disabled (not a normalized likelihood); **N13** profile outputs say they are training-objective
  differences, not likelihood profiles, and report convergence.
- **N8/P9** parameter labels and docs match the equations.

### Scientific and correctness fixes (2026-11-26, branch sci/2026-12)

Each fix has a test and a before/after comparison against reference runs (B1–B5); see KNOWN_ISSUES.md.

- **N1** networkmodel: the JAX right-hand side had no sequential (MODEL 1) branch, so sequential fits used the
  distributive equations. Added; matches the numba `sequential_rhs` to 1e-12. Sequential results change.
- **P1** protwise: RNA predictions are read at the RNA observation times (15 min, not 16) in the objective, the final fit
  and the export, for the configured time grids. protwise fits change slightly.
- **P2** protwise: the flat fit vector is split from the grids instead of hard-coded offsets 9/14/23.
- **P7 (S7)** one seed (`--seed`) for the Morris sensitivity sampling and confidence intervals in both workflows
  (protwise gains `--seed`; networkmodel now honours it).
- **X11** logs, diagrams and sensitivity plots go to the run's output folder; concurrent runs no longer share or create
  `results/` or `results_ABL2_network_hybrid/`.
- **N11** the post-fit steady-state log checks each protein over time (it read the wrong array axis). Logs only.
- **N16** the c_k correlation/boxplot and tf_scale plots show physical parameter values. Plots only.
- **X13 (performance)** RHS objects are reused and JAX's persistent compilation cache is enabled (bit-identical results).
  Jitting the post-fit objective evaluations (PERF-2) was tried and reverted: warm gain below 5 %.

### Repository audit (2026-11), summary

- KinOpt and TFOpt split out: the `kinopt/` and `tfopt/` packages were removed (last commit containing them: `6eb04fa`). KinOpt is a separate public repository (https://github.com/bibymaths/KinOpt); TFOpt is a separate tool whose repository is not yet public. PhosKinTime no longer runs either tool.
- File contract for their result workbooks: `common/external_results.py` checks `kinopt_results.xlsx` / `tfopt_results.xlsx` (required sheets and columns, optional `Metadata` sheet, SHA-256). `phoskintime all` now runs preprocessing, checks these files, then runs the model. The dashboard keeps result viewers for both workbooks but no longer launches KinOpt or TFOpt.
- Scripts reorganised into `scripts/analysis/`, `scripts/apps/`, `scripts/export/`, `scripts/figures/egfr_cbc2026/` and `scripts/legacy/`, each with a README. The KinOpt/TFOpt result apps, figure scripts and tutorial notebooks were removed with the packages.
- Direct dependencies dropped from `pixi.toml`: `pymoo`, `statsmodels`, `cobyqa`, `optuna`, `py2cytoscape`.
- Documentation updated: removed KinOpt/TFOpt commands and pages, added the External tools page and a repository layout page, corrected stale paths and commands, and the docs changelog page now includes this file.



### Documentation


- Add multimodal input audit

- Add jaxopt diffrax migration audit

- Restore documentation context with current networkmodel details

- Fix reviewed documentation issues



### Fixed


- Remove empty orcid field from CITATION.cff

- Fixes in protwise models

- Fixes in protwise models & debugging network model for inflated FC values

- Fixed the dead code error

- Fixed sensitivity analysis, problems in posterior, testing phase, need to pickle objective

- Pickled objective for each posterior chain sampling

- Standalone process for profile likelihood

- Workers in sensitivity simulations

- Equations in notebooks

- Console display, posterior log, workflow testing for frontend

- Fixed the frontend no code dashboard, testing networmodel and protwise done

- Cached rhs in model ode solving, and forward simulation script

- Formatting python code

- Directories path

- Posterior params conversion fix

- Network sweep and forward simulation

- Phosphosite dynamics 4th panel in forward simulation

- Phosphosite dynamics 4th panel in forward simulation & data fit inspector

- Combinatorial model state phase explosion down to O(1) runtime, no memory explosion in for loop, vectorized RHS for combinatorial model.

- Ambiguity in model loading for forward simulation-KO/WT dashboard



### Maintenance


- Add community, governance, citation, and repository-maintenance files

- Update changelog and docs config file

- Chore and fix: cleanup config file, fix mrna modality missing scenario, tested all scenarios, works!



### Other


- Merge pull request #31 from bibymaths/master

Cleanup for README.md

- Merge pull request #32 from bibymaths/master

 Docs Deployment, Cleanup, and README Improvements

- Merge pull request #33

master

- Delete `global_model.py`: remove unused global ODE dual-fit implementation.

- Simplify transformations by removing unnecessary power calculations and update constraints for beta parameter handling

- Refactor optimization workflows: add multi-start support, enhance constraint handling, and improve result export.

- Remove `VECTORIZED_LOSS_FUNCTION`: delete unused constant and related comments from codebase.

- Refactor configuration handling: integrate `config_loader`, remove hardcoded paths, simplify constants, and enhance CLI default handling.

- Update optimizer configuration: switch method to DE, clean up optrun.py, and streamline imports

- Refactor optimization: replace DE with GA, enhance tournament selection, clip negative values, and clean up unused operations

- Refactor optimization problem: accelerate with Numba, improve loss calculations, and simplify constraint handling. Revise `config_loader` to robustly identify project root and adjust directory setup logic.

- Update optimization: switch to NSGA-II, replace GA with DE in optrun.py, adjust termination criteria, and refine algorithm configuration

- Refactor optimization pipeline: replace NSGA-II with UNSGA-III, add Das-Dennis partition heuristic, refactor objective evaluation with Numba, enhance population evaluation, and update loss configuration.

- Refactor multi-objective evaluation: enhance type annotations, accelerate evaluation with threading, optimize parameter handling, and streamline class initialization.

- Update optimization pipeline: replace `DefaultMultiObjectiveTermination` with `get_termination`, adjust config for `results_kinopt` paths, switch optimizer to SMSEMOA, and update ODE model to `distmod`.

- Refactor result directory structure and enhance `plotout` handling of CSV columns for robustness and compatibility.

- Refactor and enhance: standardize input file paths in `weights.py`, improve multiprocessing and logging in `normest.py`, add multistart fitting for robustness, update default directories and optimization settings in `config.toml`, and enhance logging configuration for multiprocessing compatibility.

- Add new scripts for analyzing kinase/TF psites and computing Fréchet distance, update `config.toml` for model switch to `randmod`, and implement a Fréchet distance utility module.

- Refactor and document: enhance type annotations and docstrings across optimization and plotting modules, streamline multistart fitting logic, clarify heuristic for Das-Dennis partitions, and improve readability in initialization and constraint handling functions.

- Merge pull request #36 from bibymaths/logFC

Configuration Enhancement

- Integrate `config.toml` for centralized configuration, refactor constants handling in `tfopt` and `kinopt`, clean unused imports, and add early emphasis weights module under `models/weights.py`.

- Bring main into global; preserve phoskintime_global

- Add `config.toml` for centralized configuration in `phoskintime_global`

- Integrate Fréchet distance for goodness-of-fit evaluation in solution selection, replace weighted sum heuristic, and refactor related selection logic and imports. Enhance modularity and fix minor documentation inconsistencies.

- Add `global_model_evol.py` for global ODE dual-fit optimization model. Includes RNA/protein dynamics, numerical solvers, multi-objective optimization, and utility functions.

- Update runner: add CLI options for `kinopt` and `tfopt`, refactor model indexing to include all TF/kinase interactions, and enhance input sanity checks and debug outputs.

- Refactor runner.py: streamline initialization, enhance parallel evaluation, enable UNSGA3 termination, improve Pareto front export, and update optimization settings in config.toml.

- Enhance simulation workflow: update Jacobian function handling, implement new plotting routines for goodness-of-fit and steady-state dynamics, add functions for activity/export analysis and optimization history, and configure expanded model parameter bounds in config.

- Add residual analysis and parameter uncertainty export functions, update export pipeline, and refine kinase activity/correlation outputs.

- Remove `global_model_evol.py` as it is no longer needed for the optimization pipeline.

- Introduce zoom-in refinement strategy, improve fold-change coupling models, add `reconstruct_global_gof.py`, and update config default model.

- Refine optimization termination: integrate `DefaultMultiObjectiveTermination` with tightened tolerances and update pipeline accordingly.

- Refactor codebase for improved readability by fixing indentation inconsistencies, adhering to PEP 8 style guidelines, and improving code clarity without altering functionality.

- Migrate and refactor `phoskintime_global` to `global_model`, update configuration and file structure, integrate new CLI features, and improve optimization pipeline initialization and modularity.

- Replace `print` statements with `logger.info` across the codebase, integrate `setup_logger` for unified logging, and improve thread management by setting environment variables for parallelized operations.

- Refactor runner and network logic: simplify log formatting, improve initial condition data handling with manual injection for edge cases, update error handling, and modify output directory in config.

- Refactor initial condition handling: simplify logic in `runner.py` by removing redundant error handling, improve configuration parsing in `utils.py`, adjust refinement bounds logging in `refine.py`, update configuration defaults in `config.toml`, and enhance modularity across related files.

- Enhance configuration and logging: add `num_refine` parameter to `config.py` and `config.toml`, update output directory name, replace print statements with logger calls in `network.py` and `runner.py`, and implement iterative refinement in `refine.py`.

- Enhance refinement and CLI functionality: add `get_parameter_labels` in `utils.py`, implement parameter-bound refinement reporting in `refine.py`, introduce `clean` command for cache removal in `cli.py`, and update `runner.py` to utilize new utility.

- Update configuration and logging: change default model to `combinatorial`, adjust output directory name in `config.toml`, enhance logging formats in `refine.py`, and improve `setup_logger` with dynamic module-based naming.

- Add global model simulation UI: introduce `compare_mechanisms.py` for knockout analysis, update `config.toml` to set `distributive` as default model.

- Introduce advanced mechanistic discovery and temporal sensitivity analyses: add `temporal_sensitivity.py` and `mechanistic_insights.py` with Sobol-based GSA, multilayer network analysis, and dynamic sensitivity visualization; update `config.toml` to set `combinatorial` as the default model.

- Add `export_subnetworks.py` script: extract subnetworks based on shared nodes from input data, generate node-specific CSVs and visualizations, and optionally create zipped output archives.

- Update logging, refine configuration handling, and add `find_protein_accumulators.py`: simplify lambda scan logging, fix `lossfn.py` header, adjust loss configuration in `utils.py`, increase evaluation limits in `refine.py`, and introduce script for identifying key protein accumulators.

- Improve network handling, refine optimization behavior, and enhance logging:
- Add topological sensitivity and signaling velocity considerations in `calculate_bio_bounds`.
- Enhance `build_tf_matrix` with orphan TF redirection logic and support for kinase-driven activity.
- Improve `Index` logic with orphan TF proxy mapping and optimized network initialization.
- Introduce detailed Fréchet distance breakdowns and solution logging.
- Optimize logging with dynamic driver mapping and robustness improvements.
- Modify `init_raw_params` to support custom bounds with detailed analysis in `global_model/params.py`.
- Replace outdated debugging blocks and increase default evaluation limits.
- Refine export functions for clearer outputs and logging in `runner.py`.

- - Refine optimization parameters and bounds: enable custom bounds in `init_raw_params`, adjust steady-state simulation duration, and raise degradation rate floors for proteins and mRNA.
- Update config: switch to ABL2-specific inputs, reduce generations, increase refinements, adjust lambda weights, and set `combinatorial` as the default model.
- Enhance stability and logging: clamp tf sensitivity bounds, improve logging formats, and finalize steady-state checks.

- Add hyperparameter tuning and sensitivity analysis modules, refine configuration, and enhance logging:
- Introduce `scan.py` for Optuna-based hyperparameter tuning with visualization and dashboard integration.
- Add `sensitivity.py` for Morris sensitivity analysis, extending parameter exploration.
- Update `config.toml`: adjust default model to `saturation`, revise optimization settings, and streamline lambda handling.
- Enhance logging for model selection, results export, and optimization processes.
- Refine `runner.py` to support hyperparameter scanning and sensitivity analysis.

- Add native Optuna support for multi-objective optimization:
- Introduce `optuna_solver.py` with MOTPE integration, persistent storage, and live dashboard.
- Enhance exception handling and logging in `scan.py` to improve trial robustness and reporting.
- Update `runner.py` to support solver selection (Pymoo or Optuna) and new hyperparameter scan logic.
- Modify `config.toml`: adjust default inputs, output directory, and solver configurations.
- Refactor external dependencies and restructure optimization workflow for clearer modularity and error handling.

- Refactor data preprocessing and runner logic; add new scaling utilities and streamline solver handling:
- Add `process_and_scale_raw_data` function to `utils.py` for preprocessing and scaling time-series data.
- Update `runner.py` to improve argument defaults, enhance solver logic, and conditionally export convergence history.
- Modify RNA and MS data handling in `io.py` to integrate the new scaling utilities and tidy raw datasets.
- Adjust sensitivity analysis visualization and improve its usability.
- Refactor `scan.py` and optimization parameters for enhanced consistency and clarity.

- Increase Optuna trials in `scan.py` and expand data handling in `sensitivity.py` for improved robustness and flexibility.

- Refactor `runner.py` and `utils.py` to streamline configuration, logging, and weight function handling:
- Add `build_weight_functions` for modular weight generation in `optproblem.py`.
- Update `runner.py` to integrate advanced logging, global configurations, and steady-state simulation enhancements.
- Simplify TOML configuration parsing in `load_config_toml` and expand metadata handling.
- Replace redundant debugging blocks with scalable utilities.

- Integrate dashboard visualization, streamline solver logic, and refine optimization configuration:
- Add `dashboard_app.py` for live visualization of results, including Pareto fronts, time-series predictions, and parameter summaries.
- Introduce `dashboard.py` to save and load dashboard-friendly data bundles.
- Refactor `runner.py` to log solver and model configuration details, integrate dashboard bundle export, and improve logging.
- Reduce Optuna trials in `scan.py` for quicker iterations.
- Switch default optimizer to `pymoo` in `config.toml`.

- Improve parameter logging in `runner.py` and enable refinements and sensitivity analysis in `config.toml`:
- Refactor parameter logging by categorizing outputs (kinase activities, protein-specific rates, phosphatase rates, and global scalars) for readability.
- Update `config.toml` to enable second-pass refinements (`refine=True` with 3 refinements) and activate sensitivity analysis (`sensitivity_analysis=True`).

- Enable parallelization in hyperparameter scan, update default configurations, and fix RNA dataframe handling:
- Add multi-core support (`--cores`) and progress bar to Optuna in `scan.py`.
- Refactor parallel runner logic in `runner.py` for enhanced flexibility.
- Update `config.toml` with modified paths, increased cores, and reduced generations.
- Fix incorrect column reference in RNA dataframe export from `sensitivity.py`.

- Increase default core count to 80 in `config.toml` for improved parallel processing.

- Minor formatting fixes across multiple files and adjust optimization settings in `config.toml`:
- Fix indentation in function definitions for consistent style.
- Ensure newlines at EOF for proper file formatting.
- Update `config.toml`: change output directory, modify generations and population size, and disable refinement passes.

- Refactor TF and protein network handling, enhance observability filtering logic in `runner.py`, and streamline configuration:

- Implement advanced TF proxying logic for orphan handling and network matrix construction.
- Refactor filtering logic to restrict observations to model proteins, with detailed diagnostics.
- Add `get_optimized_sets` in `utils.py` for exporting optimized protein, site, and kinase sets.
- Update imports for `dashboard_bundle` and `load_config_toml` across modules.
- Modify `config.toml`: update paths, adjust settings, and disable sensitivity analysis and hyperparameter scanning.

- Add robust sigma calculation, CI bands, and flagged point annotations in `export.py`. Update runner and model logic with stricter filtering, improved initial condition dumping, and new IVP implementations. Adjust optimization weights and configurations in `config.toml`.

- Refactor `export.py` to modularize Goodness-of-Fit plotting with enhanced annotation logic, per-modality handling, and robust CI band visualization. Add steady-state summary generation in `analysis.py` and model-specific parameter adjustments in `utils.py` for enhanced configurability. Adjust plotting styles for improved clarity.

- Refactor logging for consistent use of `RESULTS_DIR` across modules, enable sensitivity analysis in `config.toml`, and enhance kinase activity vs phosphorylation drive analysis with labeled scatter plots and saved summaries.

- Update `config.toml` paths, sensitivity analysis settings, and default model configuration. Refactor sensitivity plotting logic in `sensitivity.py` to streamline trajectory sampling, add top-curve export, and enhance perturbation cloud plots with RNA, protein, and phospho modalities.

- Simplify perturbation cloud title in sensitivity analysis plot.

- Refactor `compare_mechanisms.py` with enhanced TF proxying, phospho filtering, and observation restriction. Modularize analysis functions, update sensitivity calculations, and fix KO simulation logic for phospho dynamics visualization.

- Refactor `compare_mechanisms.py` to improve phospho and RNA visualization, streamline dynamics panels, and modularize graphing logic with network preparation for KO/WT comparisons.

- Remove and refactor:

- Delete `scripts/reconstruct_global_gof.py`, consolidating Goodness-of-Fit plotting workflows into other modules.
- Improve docstrings, exception handling, and argument parsing in `curve_similarity.py` for clarity and robustness.
- Update `temporal_sensitivity.py` with modularized function refactoring, enhanced GSA logic, and parallelization safety improvements.
- Standardize utility function imports in `utils.py` by exposing `_normcols` and `_find_col` as `normcols` and `find_col`.
- Enhance `export_subnetworks.py` with detailed docstrings and improved save/visualization logic for subnetwork approaches.

- Modularize dashboard functionality and improve visualization workflows:

- Add `run_dashboard.py` for streamlined dashboard execution.
- Enhance `dashboard_app.py` with result browsing, quick gallery, and improved protein/phosphosite filtering.
- Refactor `save_dashboard_bundle` to remove unused variables, save Pareto data, and improve robustness.
- Update documentation across dashboard modules for clarity and usability.

- Refactor `compare_mechanisms.py`:

- Enhance transcription factor (TF) handling with improved proxying logic and detailed filtering for matrix construction and observation restriction.
- Update visualization layout by standardizing docstrings, improving line alignment, and enhancing dynamic display logic for RNA, protein, and phospho simulations.
- Modularize functional influence mapping with depth-based edge propagation and cascade visualization for KO/WT comparisons.
- Improve docstring consistency and parameter documentation across helper functions.

- Enhance `export.py` and related modules:

- Add detailed docstrings across functions to improve clarity and explain functionality.
- Improve argument validation for plotting and exporting functions.
- Modularize Goodness-of-Fit logic, residuals plotting, and phosphorylation drive visualization.
- Introduce features like CI bands, flagged points, and robust sigma calculations.
- Simplify and refine parallel coordinate and Pareto front visualizations.
- Update `buildmat.py`, `network.py`, and `lossfn.py` with enhanced docstrings, better exception handling, and modularized logic for matrix construction and loss calculations.

- Update `config.toml` paths, refine model defaults, and introduce enhanced loss options.

- Update data input paths and output directory in `config.toml` for clearer structure and consistent environment setup.
- Change default model to "distributive" and enable new loss settings with extended options for robustness.
- Add and improve docstrings across modules (`refine.py`, `simulate.py`, etc.) for better clarity and usability.
- Modularize `run_iterative_refinement` and `simulate_and_measure` logic for enhanced functionality and flexibility.
- Introduce `scan.py` for hyperparameter tuning with Optuna + Pymoo, including robust Bayesian optimization and live dashboards.
- Add detailed comments and helper functions across all edited modules to improve maintainability and reduce redundant code.

- Add `tfopt_network_viz.py` and `kinopt_network_readout.py`:

- Introduce `tfopt_network_viz.py` for minimal, publication-ready visualizations of TFopt network analysis, including load bars, knockout effects, and network plots.
- Add `kinopt_network_readout.py` to implement mechanistic signal flow analysis for Kinopt data, including latent kinase activities, target decompositions, and in-silico knockout sensitivity.
- Include comprehensive docstrings, configurable parameters, and helper methods for clarity and adaptability.
- Ensure modularity and reproducibility across scripts with efficient file I/O and visualization workflows.

- Add `make_kinopt_diagram.py` for schematic generation:

- Introduce `make_kinopt_diagram.py` to generate publication-ready kinase-optimization and transcription-factor optimization schematics using DOT/Graphviz.
- Include functions for visualizing individual `Kinopt/TFopt` modules and an integrated global diagram.
- Provide comprehensive docstrings, modular configuration options, and robust error handling for visualization workflows.
- Utilize PyGraphviz/PyDot for rendering, with support for customization of layouts, labels, and aesthetics.

- Refactor scripts to improve style, readability, and constraints visualization:

- Standardize inline comments, whitespace alignment, and indentation across `tfopt_network_viz.py`, `kinopt_network_viz.py`, and `kinopt_network_readout.py`.
- Add functions for generating TFopt/Kinopt constraints diagrams with DOT/Graphviz.
- Extend visualization workflows to include global constraints representations and per-module configurations.
- Enhance robust error handling for DOT rendering using PyGraphviz and PyDot.
- Streamline main logic in `make_kinopt_diagram.py` for consistent constraints and non-constraints diagram generation.

- Add `tfopt.py` for streamlit-based network visualization and analysis:

- Introduce a unified Streamlit dashboard for TFopt network readout, visualization, and rendering.
- Incorporate dynamic in-memory analysis, Plotly-based visualizations, and Gravis network rendering.
- Simplify workflows by centralizing data loading and eliminating intermediate files.
- Add detailed docstrings and modular configuration options for enhanced usability and flexibility.

- Reduce the number of transcription factors (TFs) in `make_kinopt_diagram.py` from 4 to 2 for simplified constraints visualization.

- Update `kinopt.py` visualization:

- Rename legend label from "C" to "K".
- Change y-axis title from "Signal (arb.)" to "Fold Changes".

- Add kinase-target heatmap visualization to `kinopt.py`:

- Introduce `build_ko_heatmap_matrix` and `fig_ko_heatmap` functions for kinase-target site effects visualization.
- Add corresponding Streamlit UI for customizing heatmap parameters (e.g., top edges, max targets/kinases).
- Update all Plotly visualizations to use a consistent high-resolution export configuration (`PLOTLY_CONFIG_HIRES`).
- Include CSV download option for heatmap data.

- Convert docstring to raw format in `global_model/models.py` for `sequential_rhs` function.

- Replace old static images, update README with new logo and visuals:

- Removed outdated `.svg` and `.png` files (`dg1.svg`, `goal_2.png`, `logo_1.png`, etc.).
- Added new logo (`phoskintime_logo.svg`) and supporting visuals (`phoskintime_problem.png`, `phoskintime_analysis.png`) for improved branding and user understanding.
- Enhanced `README.md` with a centered header, new logo, problem overview, updated feature highlights, and interactive formatting.

- Update README with Zenodo DOI badge and enhanced feature highlights:

- Added DOI badge for publication reference.
- Introduced detailed feature description, upcoming updates, and improved interactive formatting for better clarity and engagement.

- Add thermal model extension simulation testing.

- Compare baseline with 37 and 42 temperature of protein folding.

- Thermodynamic constraint setup

- Updated thermal estimation and simulation prototype.

- Add `.idea/` to `.gitignore` and include interpretation notes for global phosphorylation-transcription model.

- Apply review comments: fix outlier logic, docstrings, imports, LaTeX, cache_data side effects

Agent-Logs-Url: https://github.com/bibymaths/phoskintime/sessions/901d3738-f641-4127-9b89-83bd2cbbe5b6

Co-authored-by: bibymaths <42838835+bibymaths@users.noreply.github.com>

- Fix audit findings: packaging, docs, changelog, CLI, logconf notes

Agent-Logs-Url: https://github.com/bibymaths/phoskintime/sessions/9d5995ac-7291-443c-830d-3986971c1a8e

Co-authored-by: bibymaths <42838835+bibymaths@users.noreply.github.com>

- Clarify test functions missing test_ prefix in testing docs

Agent-Logs-Url: https://github.com/bibymaths/phoskintime/sessions/9d5995ac-7291-443c-830d-3986971c1a8e

Co-authored-by: bibymaths <42838835+bibymaths@users.noreply.github.com>

- Fix review feedback: docs accuracy and missing dependencies

Agent-Logs-Url: https://github.com/bibymaths/phoskintime/sessions/66aa4994-603c-4976-82a2-44e5c1a04d4e

Co-authored-by: bibymaths <42838835+bibymaths@users.noreply.github.com>

- Merge pull request #45 from bibymaths/copilot/fix-audit-docs-packaging-global

Fix audit findings for global workflow docs and packaging

- Move all modules into the `protwise` namespace [https://github.com/bibymaths/phoskintime/issues/43]

- Refactor imports across files to use the `protwise` package.
- Adjust paths for consistency with the new project structure.
- Fix outdated references (e.g., `frechet` → `common.frechet` and `bin` → `protwise.runner`).

- //github.com/bibymaths/phoskintime/issues/43] Migrate `global_model` to `networkmodel` namespace and update imports and paths project-wide. Adjust asset paths, rename files, and update documentation for consistency.

- //github.com/bibymaths/phoskintime/issues/43] Remove `poetry.lock` file to decouple package dependency management.

- //github.com/bibymaths/phoskintime/issues/43] Remove unused dependencies and add new package entries in `pixi.lock` file.

- Merge pull request #46 from bibymaths/copilot/add-missing-community-files

chore: add community, governance, citation, and repository-maintenance files

- Add CODEOWNERS entry [https://github.com/Normann-BPh] for `tfopt/local/objfn/minfn.py`.

- Add `git-cliff` as a dependency and configure changelog tasks in `pixi.toml`.

- Update `CHANGELOG.md`: Reformat structure and document notable project changes.

- Merge pull request #55 from bibymaths/codex/create-phoskintime-multi-modal-input-audit

docs: add PhosKinTime multimodal input audit

- Refactor PhosKinTime JAXopt Diffrax multimodal fitting

- Strengthen PhosKinTime JAX Diffrax refactor checks

- Add JAX inference diagnostics for PhosKinTime

- Merge pull request #56 from bibymaths/codex/implement-a-to-z-refactor-as-per-audits

Refactor PhosKinTime networkmodel/protwise to JAX/JAXopt + Diffrax with multimodal support

- Fix local ODE parameter optimization setup

- Fix local ODE parameter optimization setup

### Motivation
- Prevent optimizer collapse to near-zero / flat trajectories by removing mixed transformed/physical parameter semantics and silent bound resizing which misaligned params and bounds.
- Ensure a single source of truth for parameter counts/names so the optimizer, ODE RHS, and I/O agree on vector length and ordering.
- Stabilize loss scaling and regularization so the data fit (not the regularizer or unit mismatches) drives the solution.
- Add diagnostics and a minimal reproducible example to detect and debug lower‑bound parking and flat fits early.

### Description
- Replaced ad-hoc mixed transforms with an explicit physical-space optimizer mapping and helpers in `protwise/paramest/normest.py` by adding `to_opt_space` / `from_opt_space`, removing the special-case softplus/log branching, and using the same coordinates the ODE receives (addresses parameter transformations and optimizer-space mismatch). (protwise/paramest/normest.py)
- Removed all uses of silent `np.resize` bound expansion and now expand dict bounds deterministically in parameter-name order using `get_param_names()` and `get_num_params()` so bounds length and param ordering always match the ODE parameterization; added validation to raise on mismatches. (protwise/paramest/normest.py, config/constants.py)
- Reworked local-model solving to use model-specific Diffrax RHS functions via `protwise/models/diffrax_solver.py` (implemented `_dist_rhs`, `_succ_rhs`, `_rand_rhs`, and `make_local_model_rhs`) and made `solve_protwise_ode()` validate expected parameter count before calling Diffrax; `protwise.models.__init__` now normalizes model aliases when importing modules. This ensures the ODE uses the same parameter layout as `get_num_params`. (protwise/models/diffrax_solver.py, protwise/models/__init__.py)
- Normalized layer losses by a data-scale heuristic `_loss_scale(...)` so each observed layer (mRNA/protein/phospho) contributes proportionally to the objective, and reduced regularization weight to `1e-6` to discourage extreme rates without making low-magnitude/flat dynamics attractive. (protwise/paramest/normest.py)
- Added optimizer diagnostics: initial objective, objective at a scaled initial guess, final objective, optimizer iteration count, and fraction of parameters at their lower bounds to make collapse-to-lower-bound behavior visible in logs. Also added gradient-norm logging in `networkmodel/jax_backend.py` so convergence diagnostics include gradient magnitude. (protwise/paramest/normest.py, networkmodel/jax_backend.py)
- Added a small reproducible example `examples/protwise_optimization_sanity.py` which simulates data from known positive parameters and runs `normest` to validate final loss < initial loss, parameters not collapsed to zero, and non-zero trajectory variance. (examples/protwise_optimization_sanity.py)
- Added focused tests `tests/test_protwise_parameterization.py` asserting parameter name/count synchronization, dict-bound expansion order, and that optimizer-space mapping preserves physical-space values. (tests/test_protwise_parameterization.py)
- Minor README update documenting single-source parameter metadata and that JAXopt now optimizes in physical space. (protwise/paramest/README.md)

Files changed (high-level):
- protwise/paramest/normest.py — unify opt/physical spaces, deterministic bounds expansion, loss scaling, logging, reduced regularization.
- protwise/models/diffrax_solver.py — implement model-specific Diffrax RHSs and parameter-count validation.
- protwise/models/__init__.py — normalize model aliases when importing.
- networkmodel/jax_backend.py — log gradient norm at optimizer exit for diagnostics.
- examples/protwise_optimization_sanity.py — synthetic single-gene sanity script.
- tests/test_protwise_parameterization.py — new unit tests for parameterization and bounds expansion.
- protwise/paramest/README.md — short doc update.

### Testing
- Compiled the modified modules successfully: `python -m py_compile config/constants.py networkmodel/jax_backend.py protwise/paramest/normest.py protwise/models/diffrax_solver.py protwise/models/__init__.py examples/protwise_optimization_sanity.py tests/test_protwise_parameterization.py` (succeeded in this environment).
- Ran unit test collection locally for the new focused tests: `PYTHONPATH=. pytest -q tests/test_protwise_parameterization.py` (test collection/execution failed in this environment because required runtime deps such as `numpy` are not installed here; the tests themselves assert parameter-count/name consistency and bounds expansion order and should pass in a fully provisioned environment).
- Performed local smoke checks during development (import/compile and basic function calls) and added explicit runtime logs for initial objective, scaled initial objective, final value, iteration count, and gradient norm to help reproduce and debug remaining cases.

Notes on reproducing the sanity check (after installing dependencies):
- Run the synthetic example for protwise:
  - `PYTHONPATH=. python examples/protwise_optimization_sanity.py --model protwise`
  - Expected qualitative outputs: `not_collapsed=True`, `trajectory_variance` > 0, final residual smaller than initial, estimated parameters positive and not all at lower bounds.
- Run the same for randmod to validate the random-model parameterization:
  - `PYTHONPATH=. python examples/protwise_optimization_sanity.py --model randmod`

These changes synchronize parameter counts/names, ensure bounds map to parameters in the correct order (no silent resizing), run the optimizer in physical space (avoiding half-transformed semantics that compressed midpoints toward zero), normalize losses by data scale, and reduce the regularizer — collectively preventing the optimizer from being rewarded for trivially small/flat trajectories.

- Centralize Diffrax protwise solver, canonicalize randmod subsets, and refactor optimization/bounds

### Motivation
- Centralize and modernize the local-protwise ODE solver interface to share a single Diffrax backend across all local mechanisms and avoid inconsistent behavior when modules are called directly.
- Canonicalize randmod subset ordering and provide bitmask utilities so parameter/ state ordering is consistent with labels and legacy behavior.
- Simplify and harden parameter bounds and optimizer space handling so projected-gradient (`jaxopt.ProjectedGradient`) operates directly in physical parameter space with robust bound normalization.
- Improve diagnostics and add tests/examples to validate parameterization, aggregation, and wrapper dispatch.

### Description
- Added `config.helpers.generate_randmod_subsets` and `randmod_subset_masks` and updated randmod-related naming/label/bounds generation to use these canonical subsets.
- Introduced a centralized Diffrax local-model solver in `protwise/models/diffrax_solver.py` with per-mechanism RHS implementations (`_dist_rhs`, `_succ_rhs`, `_rand_rhs`) and `make_local_model_rhs`/`solve_protwise_ode` dispatching by canonical model name.
- Converted mechanism modules to lightweight wrappers (`protwise/models/protwise.py`, and updated `distmod.py`, `randmod.py`, `succmod.py`) that call the centralized solver with an explicit model name.
- Refactored `protwise.paramest.normest` to: normalize bounds by parameter names, map optimizer space to physical space (`to_opt_space`/`from_opt_space`), aggregate randmod subset states into site-level observations, scale loss terms by data magnitude, and apply a small regularization weight; added defensive checks and richer logging.
- Minor improvements in `networkmodel.jax_backend` logging to include gradient norm diagnostics and a small example script `examples/protwise_optimization_sanity.py` plus unit tests `tests/test_protwise_parameterization.py` validating naming, bounds expansion, aggregation, opt-space identity, subset masks, and wrapper dispatch.

### Testing
- Ran unit tests in `tests/test_protwise_parameterization.py` with `pytest` and all tests passed.
- Executed the new example scenario for local fitting (`examples/protwise_optimization_sanity.py`) locally as a sanity check (simulates and fits synthetic trajectories) and observed expected diagnostics.

- Refactor protwise local models: randmod subset helpers, Diffrax integration, bounds/optimization overhaul, and tests

### Motivation
- Centralize and canonicalize randmod subset ordering and masks so parameter/state naming, bounds, and aggregation are consistent across code paths.
- Unify local ODE RHS implementations and expose a single Diffrax-backed solver entrypoint that validates parameter counts and supports multiple mechanism names.
- Simplify the optimizer parameterization to operate in physical space with projected box constraints and make bounds handling explicit and safe.
- Improve diagnostics and add an integration-style example plus unit tests to lock down the new behavior.

### Description
- Introduced `generate_randmod_subsets` and `randmod_subset_masks` in `config.helpers` and updated `get_param_names_rand`, `generate_labels_rand`, and `get_bounds_rand` to use the canonical subset ordering.
- Reworked `protwise.models.diffrax_solver` to provide mechanism-specific RHS implementations (`_dist_rhs`, `_succ_rhs`, `_rand_rhs`), `make_local_model_rhs`, `aggregate_randmod_site_phospho`, and a validated `solve_protwise_ode` that enforces expected parameter counts and returns site-aggregated phospho for `randmod`.
- Added per-mechanism wrappers (`protwise`, `distmod`, `succmod`, `randmod`) to pass an explicit `model_name` into the centralized solver so direct module calls are unambiguous.
- Overhauled `protwise.paramest.normest` to normalize model names, replace the previous softplus/log mix with identity optimizer space via `to_opt_space`/`from_opt_space`, implement robust `_normalize_bounds` that expands dict bounds in parameter order, add loss scaling (`_loss_scale`), and small regularization via `REGULARIZATION_WEIGHT`.
- Improved optimizer diagnostics in `networkmodel.jax_backend.optimize_scalar_objective` by logging a gradient norm (best-effort) alongside iterations and final objective.
- Updated randmod steady-state initializer to use canonical subsets and added an example script `examples/protwise_optimization_sanity.py` exercising local-model fitting.
- Added comprehensive unit tests in `tests/test_protwise_parameterization.py` covering naming/counts, bounds expansion, optimizer-space identity, randmod subset/mask canonical order, aggregation consistency, and wrapper dispatch behavior.

### Testing
- Ran the new unit tests with `pytest tests/test_protwise_parameterization.py` and they passed.
- Ran the full test suite with `pytest -q` after the changes and all tests, including the new protwise parameterization tests, succeeded.
- Executed the example sanity script `python examples/protwise_optimization_sanity.py --model randmod` locally to validate end-to-end fit behavior and observed expected regression-style checks (used as a manual integration check).

- Refactor local protwise solvers, randmod subset ordering, bounds/optimization mapping, and add unit tests

### Motivation

- Provide a single, centralized Diffrax-backed solver for local protein-wise mechanisms and ensure each mechanism uses the correct RHS and naming conventions.
- Make randmod subset ordering explicit and reproducible so parameter/label ordering and bitmask mappings match the JAX objective and legacy expectations.
- Simplify and harden parameter bounds handling and optimizer coordinate mapping by running projected optimization directly in physical parameter space with stronger validation.
- Improve diagnostics (optimizer gradient norm logging) and add tests/examples to validate the new behavior.

### Description

- Add canonical randmod helpers `generate_randmod_subsets` and `randmod_subset_masks` and use them in parameter name/label generation and bounds expansion (`config/helpers/__init__.py`).
- Implement a unified local solver in `protwise/models/diffrax_solver.py` with `_dist_rhs`, `_succ_rhs`, `_rand_rhs`, `make_local_model_rhs`, `solve_protwise_ode`, and aggregation helpers `aggregate_randmod_site_phospho`, plus canonical model name normalisation.
- Update per-mechanism modules and imports so direct calls pass an explicit `model_name` to the centralized solver and dynamic imports use a normalized model name (`protwise/models/*`, `protwise/models/__init__.py`, `protwise/steady/__init__.py`).
- Refactor parameter estimation in `protwise/paramest/normest.py` to: use a canonical model name, operate optimizer in physical parameter space with `to_opt_space`/`from_opt_space`, provide `_normalize_bounds` that expands dict bounds in parameter-name order and validates infinities, add loss scaling and a small regularization weight, and wire the local RHS into the JAX objective.
- Add JAXopt diagnostic logging of gradient norm in `networkmodel/jax_backend.py`.
- Add an example sanity script `examples/protwise_optimization_sanity.py` and comprehensive unit tests `tests/test_protwise_parameterization.py` validating param-name/count parity, bounds expansion, randmod aggregation/masking, normalization behavior, and wrapper dispatch.
- Minor docs update in `protwise/paramest/README.md` to reflect the changed optimizer/bounds behavior.

### Testing

- Ran the new unit tests with `pytest tests/test_protwise_parameterization.py`, and all tests passed.
- Exercised the randmod aggregation and normalization behavior via the tests that simulate raw solver output and verify site-level aggregation and normalization succeeded.

- Merge pull request #57 from bibymaths/codex/fix-optimization-issues-causing-parameter-collapse

Fix local ODE parameter optimization setup

- Fix global networkmodel phospho objective mapping

- Merge pull request #58 from bibymaths/codex/fix-global-model-phospho-mapping-and-loss

Fix global networkmodel phospho objective mapping

- Fix networkmodel state offsets and parameter packing

- Restore JAX combinatorial phosphorylation transitions

- Fix networkmodel prior for raw theta objective

- Merge pull request #59 from bibymaths/codex/fix-multiple-bugs-in-networkmodel-path

Fix per-protein state indexing and optimizer parameter packing in networkmodel

- Network model optimization fixed. correctly working.

- Remove deadcode - scipy/pymoo custom and odeint functions

- Restore few functions to not break anything in network model from jacspeedup.py and steadystate.py and utils.py

- Wire networkmodel inference config

- Wire networkmodel inference config

### Motivation
- Remove dead evolutionary/protwise/legacy ODE backend configuration and expose inference/post-optimization controls so the JAXopt+Diffrax networkmodel path can use `inference.py` features via `config.toml` and the existing config loader.
- Integrate multistart/profile-likelihood/posterior-sampling flows into `runner.py` while keeping `jax_backend.py` and `inference.py` unchanged and without adding new CLI arguments.

### Description
- Removed legacy solver/evolutionary/protwise config keys from `config.toml` and added a clearly labelled `# INFERENCE / POST-OPTIMIZATION ANALYSES` section with `n_starts`, `profile_likelihood`, `profile_indices`, `profile_grid_size`, `posterior_sampling`, `posterior_num_warmup`, and `posterior_num_samples`.
- Updated the config loader (`config_loader.py`)/`PhosKinConfig` to stop exporting legacy fields (e.g. `population_size`, `use_custom_solver`, `optimizer`, Optuna/Pymoo knobs and refinement fields) and to parse the new inference/profile/posterior fields using the existing `getattr`/conversion patterns.
- Modified `networkmodel/config.py` to remove constants tied only to legacy backends and to export the new constants `N_STARTS`, `PROFILE_LIKELIHOOD`, `PROFILE_INDICES`, `PROFILE_GRID_SIZE`, `POSTERIOR_SAMPLING`, `POSTERIOR_NUM_WARMUP`, and `POSTERIOR_NUM_SAMPLES`.
- Wired `networkmodel/runner.py` to import `InferenceContext`, `run_multistart`, `run_profile_likelihood`, `run_numpyro_posterior`, and `configure_jax_parallelism` from `networkmodel.inference`; replaced the single-call `problem.solve(...)` with an `InferenceContext`-driven multistart branch (when `N_STARTS>1`) and added optional post-optimization blocks that call profile-likelihood and NumPyro posterior sampling; removed legacy CLI knobs `--pop` and `--refine` and set the solver default to `"jaxopt"` so default behavior remains the same when the new fields are at defaults.

### Testing
- Compiled modified modules with `python -m py_compile config_loader.py networkmodel/config.py networkmodel/runner.py` and the compilation succeeded.
- Verified `load_config_toml('config.toml')` returns the new inference defaults and that the removed legacy fields are not present, and asserted the new constants import from `networkmodel.config` (smoke tests succeeded).
- Performed a smoke import of `networkmodel.runner` to ensure there are no import-time errors (succeeded).
- Added and ran `PYTHONPATH=. pytest -q tests/test_networkmodel_inference_config.py` which passed (tests confirming defaults, removed legacy exports, and runner wiring).
- Ran a subset of the existing integration tests (`tests/test_phoskintime_jax_multimodal.py` and `tests/test_protwise_parameterization.py`) with `PYTHONPATH=.`, which executed but reported 4 existing test failures unrelated to the config wiring (one `GlobalODEScalarObjective` slice/bounds mismatch and three `pytest.approx` nested-list compatibility issues) while many other tests passed; these failures pre-existed and were not introduced by the inference wiring.

- Merge pull request #60 from bibymaths/codex/wire-inference.py-into-runner.py-with-config-audit

Wire networkmodel inference config

- Remove dead configurations

- Formatting the code

- Merge branch 'missing-data-scenarios' into codex/audit-and-rewrite-documentation-in-networkmodel-jz2t7v

- Merge pull request #62 from bibymaths/codex/audit-and-rewrite-documentation-in-networkmodel-jz2t7v

Migrate networkmodel scalar path to JAX/Diffrax/JAXopt and update docs/CLI

- Merge remote-tracking branch 'origin/missing-data-scenarios' into missing-data-scenarios

# Conflicts:
#	networkmodel/README.md
#	networkmodel/inference.py

- Formatting the code

- Modules names changed in networkmodel

- Added param names to posterior inference, increased image quality, fixed non negative parameters

- Added speedup for posterior via numpyro - testing TBD

- Renamed module names

- Renamed module names

- Figures dpi set to 300

- Update changelog and documentation

- Update README.md

- Add notebook readiness tests across modules

- Revert KinOpt and TFOpt notebook refactor

- Validate networkmodel slice layouts exactly

- Merge pull request #63 from bibymaths/codex/fix-failing-tests-and-increase-coverage

Introduce notebook-safe projected finite-difference optimizers, lightweight LinearConstraint, tests and docs updates

- Added coverage badge, fixed slice bounds tests, removed old pypi README.md

- Dead scripts for thermal extension

- Add executable educational notebooks

- Add SALib to CI test dependencies

- Merge pull request #64 from bibymaths/codex/create-educational-jupyter-notebooks-for-modules

Add executable educational notebooks and CI/tests for KinOpt, TFOpt, protwise, and networkmodel

- Pixi and README.md

- Merge pull request #65 from bibymaths/missing-data-scenarios

Missing data scenarios

- Frontend plan

- Frontend plan renamed

- Standardize dashboard-ready output contract

- Add dashboard result browser

- Add dashboard CLI launcher

- Add dashboard upload and configuration UI

- Integrate workflow-specific dashboard panels

- Add dashboard tests and documentation

- Fix networkmodel custom config handling

- Fix dashboard input extension validation

- Fix ProtWise custom config handling

- Add dashboard user, developer, and troubleshooting guides

- Fix dashboard result discovery for reports and child runs

- Restrict dashboard config inputs to TOML

- Serialize run metadata with JSON-safe arrays

- Fix advanced analysis dashboard commands

- Merge pull request #67 from bibymaths/codex/standardize-dashboard-ready-output-contract

Standardize dashboard-ready output contract

- Add backward alias for old pymooo results to display in legacy mode and added imageio and gravis libs, module levelling for scripts

- Density plots for posterior with gaussian smoothing

- Fix forward phosphosite ODE panel

- Merge pull request #68 from bibymaths/codex/fix-phosphosite-state-dynamics-panel

Fix forward phosphosite ODE panel

- Memory issue fixing

- Make combinatorial model memory safe

- Fix combinatorial S-rate export cache shape

- Merge pull request #69 from bibymaths/codex/implement-memory-safe-fixes-for-combinatorial-model

Make combinatorial model memory safe

- Made a project presentation using the sample results.

- Changelog, organic testing, publishing workflow for github and zenodo

- Defer ODE input validation until runtime

- Make imports safe with empty output paths

- Merge pull request #70 from bibymaths/codex/fix-import-time-issues-with-empty-config.toml

Defer ODE input validation until ProtWise runtime

- Coverage, update readme with workflow, extension planning for future

- Bump to v0.5.0



### Tests


- Testing network model - distributive - fixing errors, and bounds args passing issue

- Testing network model with posterior sampling, added logger and progress bar to MCMC NUTS

- Testing network model with posterior sampling, removed history video

- Notebooks are working


## [0.4.0] - 2025-05-06



### Other


- Merge pull request #29 from bibymaths/master

Archive the devleopment in master - updated readme

- Merge pull request #30 from bibymaths/master

publish 0.4.0


## [0.4.0-alpha] - 2025-05-03



### Fixed


- Fixes

- Fixes - python path in toml

- Fixes - python path in toml

- Fixes - python path in toml

- Fixes - file names change in workflow yaml

- Fixes - püath problem

- Fixes and integration from corpus

- Fixes

- Fixes and readme updates

- Fixed warnings in curve_fit, added noramlization functionality.

- Fixes in formulas in readme

- Fixed toml file

- Fixed toml file

- Fixed io test

- Fix in logger

- Fixes for data structure names, mmino  fixes in plotting - general  fixes

- Fixed preprocessing to load all mRNAs for phospho- network TFs from collectTRI - except COMPLEX formations

- Fix water fall plot

- Fixed dir creation in processing

- Fixed dir moving

- Fixed typo in plotout.py

- Fixed docs/reference.md

- Fixed docs/index.md

- Fixed .toml

- Fixes and adding support for network via cytoscape



### Other


- Add my files

- Removed logs form repo

- Updated imports, corrected logging and its working.

- Github workflow corrected, lets see

plots refined.

- Corrected python version in poetry toml file

- Corrected python version and deleted env loader

- Corrected dependecnies name

- Adding pytest

- Adding pytest fixture for coverage

- Debugging python path

- Debugging python path

- Debugging python path

- Debugging python path

- Debugging python path

- Debugging python path

- Adding status on readme

- Added coverage badge

- Removed data and updates

- Chnaged modules names

- Profiles estimation with interpolation added functionality

- Removed logger from utils

- Working on random model integration
successive and distributive done
init done
class of plotting done

- Random model integrated in seqest.py but remainnig in adapest.py

- Added optimization prior to modelling and estimation
random ODE model works fine

- Chnaged file name due to windows warning

- Linked optimization results ot ODE input file

- Added nsga 2 to optimization step

- Chnaged testing and cached data

- Corrected tables and printing for optimality of solution

- Created two objecive modules within evol for nsga and diffevol

- Worked on diffevol, only linking with plotting of opritmzation results is remainning

- Diffevol done
plotting analysis and fit analysis added- not linked.

- Added powells methods in julia

- Normal estimation added

- Added readme to every module, added plotting bar for params in plotter class, created logo, added the goal

- Added the heading in goal

- Edited top README.md

- Minor fixes

- Added readme for abopt and inside as well

- Minor spelling fix in toml

- Added normalization to compare with FC data

- Added new unit tests

- Created pytest.ini

- Added test 10 models, and 6 of them failed. fixed major warnings in paramest

- Added test model

- Minor fixes

- Added model illustrative diagram, and SE calculation along with confidence intervals using linearization approach

- Added experimental background

- Added processing script for raw files - including TF, collectTRI

- Worked on TF - optimization, looks okay.

- Corrections in equation mapping. works well.

- TF-mRNA optimization done. Proceeding to modularize into subpackage. Filtered mRNA based on interaction data from phosphorylation.

- Work on bootstrap and error landscape

- Integrated tfopt into package for SLSQP, pymoo remaining

- Updated instructions on installing system wide graph viz for "dot" binary

- Merge remote-tracking branch 'origin/master'

- Labels corrected - mRNA is being estimated via TF (Prtoein Group/ GeneID) and its Psites - okay

- Labels in main corrected

- Integrated global (nsga, etc) to tfopt - looks good

- Minor fixes.

- Minor fixes -worked on post optimization analysis

- Added fitanalysis to tfopt - minor fixes

- Preprocessing steps cleared - minor fixes and organizing

- Minor fix - path

- Deleted logo1 - unnecessary

- Updated .gitignore file

- Result file neames fixes for tfopt and kinopt and minor fixes in io utils

- Minor changes in plotting display.

- Added mapping for TF - mRNA - Psite _ Kinase.

minor change in .gitignore

- Added data processing workflow README.md

- Added a brief dependency graph.

- Update README.md

- Merge remote-tracking branch 'origin/master'

- Minor fix - priting and mapping in tfopt

- Vectorized residuals over time in tfopt now added.

- Switched to trust-constr in tfopt

- Minor edits - trying out Tikhonov regularization in tfopt loss function

- Silly mistake in residuals in kinopt - FIXED

- Matching plots to tfopt for kinopt and change in plotting colors, lines and markers

- No optimization for synthetic placeholder in kinase and no imputation - FIXED

- Added optimization gif

- Added optimization gif - Fix perma path

- Added optimization gif - Fix perma path

- Minor fix in path

- Minor fix - plot params, objfunc, method

- Workon - tfopt

- Minor fixes - testing in plotly object

- Moved starting code to legacy/

- Removed legacy code and fixed plotly graph object

- Preprocessing and data reading fixed - silly processing mistake

- Added summary stats and data scaling

- Added docstrings - config, kinopt.evol, kinopt.fitanalysis

- Work on package

- Added docstrings - kinopt.local, models and kinopt.powell

- Added docstrings - paramest

- Added docstrings - steady, sensitivity, processing

- Added docstrings - tfopt.evol, utils

- Added docstrings - tfopt.local - Completed v.0.1.0

- Added bsd v3 license, dockerfile, .toml file, Acknowldgements, code acknowledgements

- Added installing instructions for four scenarios

uv, venv, conda, etc

- Typo fix

- Added & updated unit tests

- Added & updated unit tests

- Removed two unit tests

- Update pytests files

- Update pytests files

- Added mkdocs for reference manual

- Minor updates and mapping added, file would be in data folder of root

- Added nodes, edges with labels and attributions from mapping.

- Updated gitignore

- Updated metadata, README's of tfopt and its modules

- Minor fixes

- Added CLI wrappers for entry point

- Added direct link to open file from CLI

- Display the missing kinases in output before optimization in kinopt && working on some fixes - tfopt

- Added CHANGELOG.md

- Added light grid in plotting of model

- Removed clipping of predicted expression and added deployment configuration file

- Update CHANGELOG.md with recent additions and fixes

- Add vectorized loss function flag and update default loss type

- Introduced a boolean flag `VECTORIZED_LOSS_FUNCTION` to toggle between vectorized and standard loss function implementations for performance optimization. (ToDo)
- Updated the default value of `loss_type` in command line arguments to 3 (Cauchy).
- Enhanced plotting functions for better visualization and labeling of data points.

- Skip psite values that don't start with S_, Y_, or T_ in iodata.py

- Add configuration file for PhosKinTime settings and update population size in optrun.py

- Update parameter bounds and model settings in configuration files

- Refactor logging statements and improve data filtering in main processing files

- Enhance analysis and plotting functions: add upper bound parameter, update loss type defaults, and improve legend formatting

- Delete abopt directory

- Update CHANGELOG.md: add new features, enhancements, changes, and removals

- Update mkdocs.yml: add new documentation sections and changelog link

- Update documentation paths in mkdocs.yml and CHANGELOG.md; enhance plotting function aesthetics in plotout.py

- Update .gitignore: add documentation files to ignore list

- Refactor optimization methods: change default method to DE, enhance time series data handling, and improve parallel processing

- Refactor plotting functions in postfit.py: enhance aesthetics, adjust text labels, and save figures with improved dimensions; update sheetutils.py to change Excel sheet name for estimated values

- Update cleanup.py and README.md: clarify comments, enhance data processing descriptions, and improve module structure

- Update mkdocs.yml and README.md: enhance documentation structure, add markdown extensions, and clarify usage instructions

- Update mkdocs.yml and README.md: correct comments and improve mathematical notation for clarity

- Update mkdocs.yml and add publish.yml: improve site configuration, enhance documentation features, and automate PyPI publishing

- Refactor ODE system in randmod.py: improve parameter handling, enhance clarity of equations, and optimize state transitions; update ci.py, config.py, logconf.py, and main.py for consistency and improved logging

- Update project configuration and versioning: enhance .gitignore to exclude bash scripts and environment files; update version to 0.2.0 in __init__.py and pyproject.toml; improve scatter plot edge color in plotting.py.

- Update project metadata in pyproject.toml: remove changelog entry and clarify project description

- Update logging format and configuration settings: correct CI header formatting, adjust max_workers for parallel processing, limit gene processing for testing, and enable parallel execution in ODE system

- Refactor output logging in main.py and related files: replace print statements with logger.info for better logging consistency; adjust njit decorator in minfn.py and randmod.py to disable parallel execution.

- Enable parallel execution in njit decorator for objective function in minfn.py

- Add non-psite time series to K_array and clean up commented code in construct.py; adjust docstring formatting in filter.py

- Fix LaTeX formatting in README.md: replace parentheses with dollar signs for inline math expressions

- Update configuration and data handling: modify default loss function, adjust beta value bounds, and enhance data loading and result saving processes; add new results directory for output files.

- Comment out output file copy in main.py and clean up package import in powell.jl

- Refactor package imports in powell.jl and remove commented-out code in __main__.py; add Project.toml for dependency management

- Refactor function names and improve data handling in powell.jl; update README.md to remove outdated requirements and dependencies

- Enhance threading support and update parameter handling in powell.jl: set JULIA_NUM_THREADS, change default constraint type to nonlinear, and improve beta counts data structure; add detailed documentation for calculate_estimated_series function.

- Update threading configuration and improve residuals calculation in powell.jl; enhance README.md with instructions for running the Julia script directly.

- Remove powell module references from README.md and update usage instructions

- Update .gitignore to ignore lock files and change README reference in pyproject.toml; add new PYPI_README.md for package documentation

- Refactor plotting functions in plotting.py to generate separate scatter and density plots for parameters A, B, C, and D; update estimation mode in constants.py to 'sequential' and adjust import statement in __main__.py.

- Update constants and enhance data merging and plotting functionality: change ODE_MODEL to 'distmod', update ESTIMATION_MODE to 'normal', implement merge_obs_est function in display.py, and improve plotting methods in plotting.py for better visualization of observed and estimated data.

- Update confidence interval logging, adjust parameter estimation description, and enhance plotting functions: modify header format in ci.py, update description in config.py, enable parallel processing, and improve Kullback-Divergence visualization in plotting.py.

- Update confidence interval logging format, adjust regularization parameter, and modify color palette in plotting: change header format in ci.py, update LAMBDA_REG in constants.py, and switch color palette to 'husl' in plotting.py.

- Update image path handling in display.py to use URI format for PNG files

- Update confidence interval logging format for improved readability in ci.py

- Update CHANGELOG, modify ODE_MODEL, and enhance display styles: set ODE_MODEL to 'randmod', update header format in ci.py, and improve CSS for h2 elements in display.py.

- Update log configuration width to improve log formatting in logconf.py

- Update CLI usage to remove module flag for phoskintime commands

- Refactor logging format and update model parameters: improve log readability, change ODE_MODEL to 'distmod', and switch to sequential estimation mode.

- Update estimation mode and enhance parameter plotting: switch to 'normal' estimation mode, adjust regularization parameters, and add confidence interval bar plotting functionality.

- Update estimation mode and enhance parameter plotting: switch to 'sequential' estimation mode, adjust regularization parameter, and improve confidence interval logging and plotting functionality.

- Update parameter bounds and estimation settings: adjust bounds for parameters A, B, C, D, Ssite, and Dsite to 0-20, change ODE_MODEL to 'randmod', switch ESTIMATION_MODE to 'normal', and modify regularization parameters.

- Update parameter bounds for A, B, C, D, and Dsite: change bounds from 0-20 to 0-2 for improved estimation accuracy.

- Update ODE model and regularization parameter: change ODE_MODEL to 'distmod' and increase LAMBDA_REG from 1e-3 to 1e-2 for improved estimation performance.

- Update sensitivity_analysis function signature: change parameters to accept 'data' and 'popt' for improved analysis flexibility.

- Enhance logging and code clarity: integrate logger for sensitivity analysis and streamline comments in core.py

- Implement sensitivity analysis integration: update functions to accept bounds and enable parallel execution for improved performance.

- Refactor sensitivity analysis simulation: reduce sample size and levels, streamline parameter handling, and enhance logging for improved clarity and performance.

- Update analysis function to use sampled parameters: modify parameter unpacking to utilize sampled values from Morris method for improved flexibility in sensitivity analysis.

- Refactor sensitivity analysis function: update parameter handling to include psite_labels, reduce sample size, and enhance plotting for improved clarity and visualization of results.

- Refactor sensitivity analysis: increase sample size and levels, implement tolerance bands, and select closest simulations for improved accuracy and visualization.

- Refactor sensitivity analysis: increase sample size and levels, update parameter handling, and streamline simulation for improved accuracy and performance.

- Refactor simulation selection: reduce the number of closest simulations from 10 to 5 for improved performance and clarity.

- Refactor analysis parameters: increase closest simulations from 5 to 50, adjust plot size and alpha for clarity, and update parameter bounds for improved flexibility.

- Refactor gene loading: remove restriction to the first gene for improved data processing.

- Refactor sensitivity analysis: reduce sample size and levels, adjust closest simulations from 50 to 5, and enhance plotting for improved clarity and visualization.

- Refactor plotting parameters: reduce alpha value from 0.2 to 0.1 for improved visualization clarity.

- Refactor simulation framework: disable sensitivity analysis, adjust regularization parameter, and add knockout simulation plotting functionality.

- Refactor knockout simulation: add support for multiple knockout targets and enhance plotting for wild-type and knockout comparisons.

- Refactor knockout settings and plotting: add knockout configuration, update simulation logic, and enhance visualization for wild-type and knockout comparisons.

- Refactor knockout settings and plotting: update knockout configuration for phosphorylation and enhance plotting clarity with consistent line widths.

- Refactor knockout settings and gene loading: update knockout configuration for translation and transcription, and modify gene loading to focus on a specific gene for testing.

- Refactor knockout settings and plotting: update knockout configuration for phosphorylation, adjust regularization parameter, and enhance model fit plotting with psite values.

- Refactor knockout settings and plotting: remove hardcoded knockout settings, implement dynamic knockout combinations generation, and enhance plotting with distinct markers for better visualization.

- Refactor knockout settings and analysis: update helper functions for knockout application and combination generation, enhance sensitivity analysis integration, and improve plotting with knockout results.

- Refactor analysis and display: update sensitivity analysis handling, improve knockout results formatting, and rename plotting functions for clarity.

- Refactor analysis and display: update sensitivity analysis parameters, enhance trajectory selection logic, and improve x-axis label formatting for better readability.

- Refactor analysis and plotting: update parameter space for sensitivity analysis, enhance plotting aesthetics with improved line widths and markers, and streamline x-axis label formatting for clarity.

- Refactor analysis and plotting: disable console output for sensitivity analysis, adjust DataFrame export settings, and enhance plotting aesthetics with consistent line widths and improved layout.

- Refactor constants: disable sensitivity analysis to optimize computation time during development

- Refactor configuration and main logic: enable parallel processing by restoring max_workers setting and clean up commented-out gene filtering code.

- Update utils/display.py

Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>

- Merge remote-tracking branch 'origin/master'

- Add development mode flag and modify gene loading logic for testing

- Refactor analysis and configuration files: improve code formatting, adjust parameter bounds for testing, and add confidence interval saving functionality.

- Update regularization parameter and improve model fitting calculations: adjust LAMBDA_REG value, refine error calculation, and enhance logging for best weight selection.

- Update parameter bounds and improve parameter handling: adjust default bounds for A, B, C, D, Ssite, and Dsite, and enhance parameter vector conversion in model predictions.

- Refactor scoring and confidence interval calculations: simplify score_fit function by removing unnecessary parameters, enhance confidence interval computation with model predictions, and improve logging of metrics.

- Refactor analysis and confidence interval logging: update sensitivity analysis completion message, improve output file naming for sensitivity plots, and enhance confidence interval logging with gene context.

- Add LaTeX table and figure generation utility: implement functions to convert Excel data and PNG images into LaTeX format, and integrate into main processing workflow.

- Update LaTeX image path generation: modify image path format to organize figures by gene symbol and improve caption labeling.

- Update weight handling and sensitivity analysis configuration: disable sensitivity analysis, adjust regularization parameter, and implement custom weight extraction for gene-specific parameter estimation.

- Enhance scoring function and regularization: add L2 norm parameter to score_fit, update weight handling, and implement parallel processing for lambda optimization.

- Refactor scoring and regularization: update L2 norm calculation, adjust regularization parameter, and improve weight handling in model fitting.

- Update configuration and output handling: modify .gitignore to ignore all result directories, enhance constants documentation, and adjust output file naming conventions based on ODE model.

- Add LateX result generation: integrate latexit utility into main processing flow and update function calls to include output directory.

- Add RNA data handling: introduce input for mRNA data, update processing functions, and enhance logging for common proteins between datasets.

- Update model fitting and error metrics: modify MSE and MAE calculations to include RNA data, adjust model fit plotting to incorporate RNA levels, and enhance weight handling in custom weights function.

- Update ODE model and data handling: change ODE model to 'distmod', adjust RNA data handling in core functions, and refine error metric calculations for improved model fitting.

- Update sensitivity analysis and model fitting: modify sensitivity analysis function to include RNA data and adjust model fit reshaping for consistency in plotting.

- Refactor sensitivity analysis: adjust parameter sampling and restore normalization calculation for model output.

- Update sensitivity analysis and model fitting: incorporate mRNA data handling, adjust parameter sampling, and refine output metrics for improved analysis.

- Update sensitivity analysis and model fitting: adjust RNA data handling, increase parameter sampling, and refine model output normalization for improved accuracy.

- Update sensitivity analysis: enhance trajectory storage with RMSE calculations and switch ODE model to 'succmod' for improved analysis.

- Update sensitivity analysis: normalize RNA and psite differences for improved RMSE calculations and enhance perturbation results export to Excel.

- Update sensitivity analysis: adjust RNA predictions to use dynamic length and sort perturbation results by RMSE for improved clarity.

- Update sensitivity analysis and model fitting: switch ODE model to 'randmod', enhance parameter relationship plotting, and add top parameter pairs visualization for improved analysis.

- Update dependencies: add jinja2 to pyproject.toml and requirements.txt for enhanced templating support.

- Refactor sensitivity analysis: rename 'bounds' to 'optimal_params' for clarity and update problem definition to use optimal parameters in ODE model.

- Refactor sensitivity analysis: replace bounds with computed perturbation values for parameter sensitivity, update function signatures, and enhance plotting for top parameter pairs.

- Update analysis parameters: adjust K selection criteria to use 5% of NUM_TRAJECTORIES, increase NUM_TRAJECTORIES to 10000, and refine plotting aesthetics for better visualization.

- Refactor cleanup script: replace print statements with logger for better logging, enhance file handling by copying and removing files conditionally, and improve output file reporting.

- Update model configuration and enhance weight handling: change ODE_MODEL to 'distmod', enable custom weights, and improve weight calculation methods for better parameter estimation.

- Remove combined data time weight calculation for clarity and simplification.

- Refactor analysis parameters: adjust K selection criteria for top simulations, reduce NUM_TRAJECTORIES to 1000, and increase PERTURBATIONS_VALUE to 0.5 for improved sensitivity analysis.

- Update analysis parameters and enhance plotting: adjust K selection criteria to top 5% of RMSE values, improve logging output formatting, and refine plot aesthetics for better clarity and visualization.

- Refactor estimation process: remove deprecated estimation mode handling, simplify parameter estimation function, and enhance clarity by eliminating unused constants and code.

- Update documentation and dependencies: enhance README clarity on time points, adjust ODE_MODEL description, and update package versions in poetry.lock for improved compatibility.

- Refactor estimation tests: remove unused imports and tests, simplify normest test parameters, and enhance clarity by focusing on relevant functionality.

- Update documentation structure: move Confidence Intervals section to identifiability directory for improved organization.

- Bump version to 0.3.0

- Format YAML and Python files: standardize spacing and remove unnecessary newlines for improved readability

- Improve logging format: align log messages for better readability by adding indentation

- Update ODE_MODEL constant: change from 'distmod' to 'randmod' for improved model accuracy

- Refactor analysis and plotting: streamline data handling and enhance visualization for model perturbations

- Enhance sensitivity analysis: update return values, adjust trajectory parameters, and improve plotting clarity

- Enhance sensitivity analysis: add state labels, improve plotting functions, and update regularization setting

- Refactor mapping functions: streamline parameter handling, enhance data merging, and improve visualization in plotting

- Enhance plotting functionality: add strip plots for state distributions, implement phase space plots, and improve visualization layout

- Enhance plotting functionality: replace time-wise changes plot with time-state grid, add phase space plots, and streamline configuration logging

- Enhance plotting functionality: improve time labeling in state distribution plots, streamline phase space plotting, and adjust visualization aesthetics

- Enhance plotting functionality: increase number of trajectories for sensitivity analysis, improve strip plot aesthetics, and adjust phase space plot dimensions

- Enhance sensitivity analysis: increase number of trajectories to 10,000, improve logging format for parameter bounds, and update site parameter labels

- Refactor configuration parameters: update site parameter labels, adjust development mode flag, and refine sensitivity analysis settings

- Fix formatting in README and PYPI_README: correct markdown syntax for author acknowledgments

- Update CHANGELOG for version 0.4.0: document new features, changes, fixes, and removals

- Refactor configuration and logging: update development mode flag, adjust trajectory and parameter space settings, and enhance logging for plotting processes

- Enhance sensitivity analysis and logging: update perturbation value to 50%, improve parameter logging format, and integrate model fit into plotting functions

- Refactor constants and enhance logging: reduce NUM_TRAJECTORIES and PARAMETER_SPACE, adjust PERTURBATIONS_VALUE, and implement TqdmToLogger for progress tracking

- Refactor development mode flag and update progress logging: set DEV_TEST to False and modify progress bar description for clarity

- Add mapping file handling and kinetic strength enrichment: create mapping directory, update ODE model, and implement function to add kinetic strength columns to mapping files

- Update plotting/plotting.py

Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>

- Update config/constants.py

Co-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>

- Merge remote-tracking branch 'origin/master'

- Update constants and refactor ODE functions: enable development mode, change ODE model to distributive, and optimize parameter unpacking

- Refactor comments in randmod.py for clarity and consistency

- Refactor analysis and constants: update trajectory calculations and model parameters

- Enhance sensitivity analysis: implement parallel processing, add Y_METRIC options, and improve logging

- Enhance sensitivity analysis: improve progress logging and add future time points functionality

- Refactor analysis and logging: remove progress bar implementation and update opacity constant

- Refactor plotting functions: update opacity constant and streamline simulation curve plotting

- Enhance sensitivity analysis: add regularization term to outputs and improve logging format

- Enhance sensitivity analysis: add regularization term to outputs and improve logging format

- Refactor ODE system: optimize state transitions and improve parameter unpacking

- Refactor constants and improve parameter handling: reduce NUM_TRAJECTORIES and PARAMETER_SPACE, update plotting dimensions, and enhance state filtering in analysis functions

- Refactor parameter handling and improve plotting dimensions: adjust lambda range in normest.py and enhance figure sizing and label management in plotting.py

- Refactor confidence interval logging and update regularization term calculation: improve log formatting in ci.py, adjust ODE model in constants.py, and enhance regularization term computation in normest.py

- Refactor sheet processing in plotting: improve handling of parameter sheets and regularization checks in Excel data import

- Refactor constants and improve plotting file naming: update ODE model and perturbation value, enhance file naming conventions in plotting functions

- Refactor color assignment in plotting: update regex for parameter label matching to support multiple digits

- Refactor configuration and enhance plotting functionality: update upper bounds for parameters, adjust default values, and add model error plotting

- Refactor constants and enhance output file organization: update bootstrap parameter, improve file naming conventions, and refine output file organization in display functions

- Refactor output file organization: update output directory parameter to list format for improved compatibility

- Refactor display functions and update constants: disable development mode, enhance HTML report structure, and improve log file handling

- Refactor constants: update ODE model from 'randmod' to 'succmod' for improved simulation accuracy

- Enhance metric descriptions: add detailed descriptions for Y_METRIC options and log additional configuration parameters in main.py

- Refactor configuration handling and logging: streamline argument parsing, enhance logging details, and update trajectory count for improved clarity and functionality

- Update CHANGELOG for version 0.4.0 alpha: add new features, changes, and improvements in visualization, logging, and configuration handling

- Refactor constants and enable development mode: set DEV_TEST to True and remove unused early emphasis function for cleaner code

- Update README.md: refine input format, enhance knockout module documentation, and clarify parameter descriptions

- Refactor score_fit function: optimize parameters, remove unused weight argument, and enhance performance with Numba JIT compilation

- Update README.md and PYPI_README.md: enhance command-line usage instructions, clarify module descriptions, and add new plotting module documentation

- Optimize Numba JIT compilation: enable caching for objective function and set matplotlib backend to 'Agg' for plotting

- Enhance documentation: add argument and return descriptions for functions across multiple files

- Enhance documentation: add argument and return descriptions for functions across multiple files

- Enhance documentation: update parameter descriptions to use 'Args' and 'Returns' format across multiple files

- Enhance documentation: update function return descriptions and add missing 'Args' sections across multiple files

- Add initial documentation and API reference for PhosKinTime package

- Add initial CHANGELOG.md and README.md files for PhosKinTime package

- Bump version to 0.4.0 and update CHANGELOG for release date

- Bump version to 0.4.0 and update CHANGELOG for release date

- Update README.md: remove unnecessary badges and images for a cleaner presentation

- Update index.md: remove DOI badge for a cleaner documentation layout

- Update PYPI_README.md: remove unnecessary badges for a cleaner presentation

- Update .gitignore: add rules to ignore CSV and Excel files in the project root

- Update .gitignore: add rules to ignore __pycache__ directories and .pyc files

- Update .gitignore and cleanup.py: add .venv to ignore list and import os in cleanup.py

- Update mkdocs.yml and add deploy-docs.yml: configure MkDocs deployment to GitHub Pages

- Remove CI/CD workflow configuration from GitHub Actions

- Refactor deploy-docs.yml: simplify deployment steps and remove unused environment variable

- Update deploy-docs.yml: remove branch specification from push event

- Update deploy-docs.yml: install pymdown-extensions alongside MkDocs

- Update deploy-docs.yml and index.md: enhance installation step and add DOI badge to documentation

- Remove ODE Estimation entry point documentation from reference.md

- Update acknowledgments in README and index.md: correct Klipp-Linding Lab URL and improve formatting

- Remove Entry Backend from navigation in mkdocs.yml

- Update deploy-docs.yml and config files: add protein and psite input Excel paths, enhance data loading in main.py

- Update function signatures and data handling: add protein data support in core, normest, and toggle modules

- Update PYPI_README.md: streamline package description, enhance features section, and improve installation instructions

- Enhance analysis and plotting functions: add protein data support, improve weight calculations, and update model fitting visualizations

- Enhance analysis and plotting: add protein and phosphorylation data support, update sensitivity analysis, and improve RMSE calculations

- Tested also protein only data included estimation - done.

- Add global phosphorylation ODE simulator and update development mode flag

- Update .gitignore and rename global_phospho_model.py to global_model.py for clarity

- Add global ODE dual-fit implementation with effects from Alpha and Beta values

- Add poetry.toml to set virtual environments in-project

- Remove `global_model.py`: deprecate unused ODE dual-fit model implementation

- Refactor `global_model_v2.py`: simplify imports, optimize parallelization logic, and replace pyrecorder-based video rendering with Matplotlib animations.

- Remove deprecated `global_model_v2.py` implementation.

- Add E_i parameter, normalize RNA/protein baselines, and implement lambda weight scan script

- Add export functions for Pareto front solutions: Excel export, Goodness of Fit plotting, and animation rendering. Update weight parameters and solver configurations for improved optimization.

- Add `global_model_v5.py`: multi-objective ODE optimization with UNSGA3, Pareto front visualization, export utilities, and Numba-optimized kernels.

- Optimize `global_model_v5.py`: add time-bucketing, cache phosphorylation rates, refactor fast_rhs_loop, and reduce default genetic algorithm parameters.

- Add time-series plotting for gene-specific RNA/protein fold changes and update default configuration parameters.

- Update `BOUNDS_CONFIG` in global_model_v3/v4/v5: expand `c_k` bounds, adjust `tf_scale` lower limit

- Adjust `BOUNDS_CONFIG` parameter floors and reduce `lambda-prior` default value in `global_model_v3.py`.

- Update `BOUNDS_CONFIG` in `global_model_v4/v5`: raise lower bounds for stability and meaningful dynamics

- Introduce `phoskintime_global`: modularized multi-objective ODE optimization framework with UNSGA3, Numba-optimized loss functions, simulation utilities, and export tools. Remove outdated tests and graph files.

- Remove outdated files: `CHANGELOG.md`, `Dockerfile`, `PYPI_README.md`, `requirements.txt`, `pytest.ini`, and old scripts (`global_model/scan_lambdas.py`). Modularize and refactor `phoskintime_global` pipeline: utilize centralized configuration (`config.toml`), add prior regularization scanning, suppress warnings, streamline TIME_POINTS handling, and improve bounds validation.

- Refactor and modularize: Add combinatorial and sequential ODE models with dynamic switching, centralized tolerances, and optimized loss functions. Consolidate protein state handling, cache phosphorylation rates, and improve simulation accuracy.

- Remove deprecated files and modules, including CLI utilities, helpers, parameter estimation, configuration presets, and diagram generators, to streamline the codebase and eliminate unused functionality.

- Remove redundant code in `network.py`: eliminate unnecessary blank lines and unused variables for cleaner and more maintainable function definitions.

- Add `file_prefix` parameter to `plot_goodness_of_fit` and adjust output directory handling to streamline solution plot naming.

- Add optimization parameters (`max_iterations`, `population_size`, `seed`, `regularization_lambda`, `regularization_rna`, `results_dir`) to configuration and streamline their integration into the pipeline.

- Refactor ODE and combinatorial model handling: streamline caching, preallocate buffers, update dynamic state handling, and simplify `S_cache` integration. Adjust default model and optimization parameters in `config.toml`.

- Introduce `solvers.py` with Numba-optimized solvers for ODE models and add `USE_CUSTOM_SOLVER` configuration flag.

- Replace KKTPM analysis with hypervolume metrics, update UNSGA3 sampling to LHS, adjust generation intervals for ref. directions, and increase video and plot resolution. Update `population_size` in `config.toml`.

- Remove hypervolume calculation and plotting functionality, along with HV imports, dependencies, and related code for cleaner optimization workflow in `runner.py` and `export.py`.

- Integrate PI control logic with history term into adaptive RK45 solvers for improved step size selection and stability. Simplify error estimation logic and ensure consistency across solver implementations.

- Remove `global_model_v3.py` and associated functionality to streamline the codebase and eliminate unused legacy components.

- Refactor loss function signatures to include base indices, update phospho site data parsing for better handling, and enhance `optproblem.py` integration with new loss parameters. Adjust optimization and regularization settings in `config.toml` for improved convergence.

- Update weight schemes with parameterized early boost in `optproblem` and integrate piecewise early weighting into `runner`.

- Update README with DOI badge, add LOG.md, and switch default model to "combinatorial" in config.

- Add `Dp_i` parameter to Numba solvers and update all solver function signatures and logic accordingly.

- Remove `export_S_rates_with_times` function and related functionality from `runner.py` and `export.py`. Update `Dp_i` handling in phosphorylation rate logic and adjust plot dimensions. Switch default model to "sequential" and increase optimization parameters in `config.toml`.

- Switch default model to "combinatorial" in `config.toml`, fix tuple unpacking alignment in `solvers.py`, and correct argument slicing in `jacspeedup.py`.

- Add advanced loss functions (Huber, Pseudo-Huber, Charbonnier) with mode selection, integrate preprocessing options (`normalize_fc_steady`, `use_initial_condition_from_data`), and implement comprehensive steady-state computations for all models (`distributive`, `sequential`, `combinatorial`).

- Integrate SBX crossover and polynomial mutation into NSGA-III, improve reference direction generation, and add phosphorylation rates report plotting functionality. Update `config.toml` with new optimization and regularization settings.

- Switch to `output_dir` argument in `runner.py` for improved path handling, update default model to "sequential" in `config.toml`.

- Update solver tolerances and timesteps in `config.toml`, disable custom solver usage.

- Implement TF repression dynamics, adjust TF scaling, add protein degradation to phospho states, and update bounds, tolerances, and default model in `config.toml`. Include TODO file for addressing TF regulation gaps.

- Update parameter bounds in `config.toml`, adjust solver settings, and disable custom solver usage.

- Update scaling approach in `models.py`, enable steady-state normalization in `config.toml`, adjust parameter bounds and regularization settings, and switch loss function to Huber.

- Adjust regularization settings in `config.toml`, update protein and RNA lambda values, and add notes on the distributive model in `LOG.md`.

- Merge pull request #13 from bibymaths/master

Master

- Merge pull request #14 from bibymaths/master

Master

- Merge pull request #15 from bibymaths/master

Master

- Merge pull request #21 from bibymaths/master

Added functionalities

- Merge pull request #22 from bibymaths/master

Added sensitivity analysis, knockouts, and better visualization - saving results

- Merge pull request #23 from bibymaths/master

https://github.com/bibymaths/phoskintime/pull/23#pullrequestreview-2801331424

- Merge pull request #24 from bibymaths/master

Master

- Merge pull request #25 from bibymaths/master

Master

- 'added finaliyzed sensitivity analsis and interpretation'Merge branch 'master'

- 'fixed fatal config'Merge branch 'master'

- Merge pull request #26 from bibymaths/master

Master

- Merge pull request #27 from bibymaths/master

Master

- Merge pull request #28 from bibymaths/master

Final version before editing readme



### Tests


- Testing workflow - series of tests

- Testing workflow - include in root for poetry

- Testing workflow - include in root for poetry

- Testing workflow

- Testing

- Testing

- Testing with coverage

- Testing and fixes

- Testing and fixes

- Tests correction

- Testing random model - minor fixes

- Tested on server for SLSQP

- Tested on server for SLSQP - 100 iterations - 30 minutes

- Testing mcmc - failed



