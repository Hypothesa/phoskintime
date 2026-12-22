# Run folder layout

A network-model run (`phoskintime run`, `phoskintime.networkmodel.run.api.run`, the app) writes one folder (`[networkmodel] output_dir`
or `--output-dir`). Use a new folder for every run. The main files:

| Path | Contents |
|---|---|
| `metadata.json` | Provenance: the code (git commit, dirty flag, code fingerprint), package version, environment, every input with its sha256, the effective settings and options, the KinOpt/TFOpt workbooks' or run bundles' provenance, input counts (`inputs_report`), the input set's own record (`dataset`: the hash of `inputs/dataset_manifest.json`, the manifest the run was started from if any, the strictness and the rules that fired), multistart acceptance, parameter status. |
| `config_resolved.yaml`, `command.txt`, `console.log`, `logs/` | The configuration the run used, how it was started, its console output and module logs. |
| `parameter_status.csv` | Every fitted parameter with its value, bounds, identifiability label, data-only value and profile interval (see the README's Known limitations). |
| `parameter_provenance.csv` | Since 0.7.2: where each parameter's value comes from, one row per parameter: the provenance label (`fitted`, `from_tool`, `from_run`, `literature`, `estimate`, `placeholder`, `prior_draw`, `derived`) and its fields ([provenance labels](Documentation/mechanisms.md#where-a-value-comes-from-provenance-labels)); the bundle's table `parameter_provenance`. |
| `model_parameters_*.csv` | Fitted parameters per gene, per site and per kinase. |
| `model_trajectories.csv`, `residuals_table.csv` | Observed and predicted fold changes at the observation times, residuals. |
| `model_inputs.csv` | v0.7.1, when a TF is data-driven: the data each driven TF reads (`fc_obs`) beside the drive's value the model uses there (`fc_input`). These data left the loss and are not in `model_trajectories.csv`. |
| `model_trajectories_dense.csv` | v0.7.1, with `dense_trajectory_points` > 0: the fitted model between the observation times. |
| `conditions/<id>/` | Since 0.7.2, a run over several experimental conditions (`conditions`): each condition's own outputs of one trajectory (residuals, goodness of fit, kinase activities, `diagnostics/`, S rates, `steady_state_summary/`, its drive knots, initial state and network diagnostics, `picked_objectives.json`; with the steps turned on, `sensitivity_*`, `time_resolved/`, `standards/` and `webapp/`), and `conditions/frechet_by_condition.csv`. `model_trajectories.csv` and `model_trajectories_dense.csv` then have a first column `condition`, and `model/conditions.tsv` the values that set each condition of `model/model.xml` ([Metrics: a run over several conditions](Documentation/metrics.md#a-run-over-several-conditions-phoskintime-run)). |
| `inputs/` | The run's input set: `dataset_manifest.json` (every input file with its sha256, the adapter that reads it, the time grids, the scaling method, the ingestion options and the KinOpt/TFOpt versions and DOIs) and `validation_report.json` (the rules of [DATA_SCHEMA.md](https://github.com/bibymaths/phoskintime/blob/develop/DATA_SCHEMA.md) that fired, with their level, count and examples). |
| `observations_scaled/` | The scaled observations the fit used (the raw inputs are not changed). |
| `optimization/` | `multistart_summary.csv` (every start: objective, convergence, acceptance), `multistart_parameters.csv`, `best_fit.csv`, `sbmlsim_runs/` (sbmlsim's record of every start), `frechet_selection.csv` (the Fréchet distances of the kept fit by layer and in total). |
| `profiles/` | Profile likelihoods (when `profile_likelihood = true`): `profile_reference.json` (data-only optimum, threshold, rule), `profile_likelihood_*.csv`. |
| `posterior/`, `mcmc/<protein>/` | The Laplace posterior and the MCMC chains with their summaries and diagnostics (`[networkmodel.posterior] method = "laplace"` or `"mcmc"`). |
| `diagnostics/` | Dense trajectories and the dense kinase drive. |
| `network_W_global.csv`, `network_tf_mat.csv` | The kinase–site and TF–target weights the model used. |
| `priors_resolved.csv` | The prior of every parameter as resolved for this run. |
| `priors_laplacian.json` | Since 0.7.2, only with a `[[laplacian]]` prior term: its group, graph, λ, source and edges (parameter-name pairs with weights); read back with `priors_resolved.csv`. |
| `model_spec/` | The run's model specification ([`phoskintime.networkmodel.fit.problem`](reference.md)), written once: `spec.json` (input files with their sha256, the recorded settings and options, parameterisation, observation and noise model, optimizer and its criteria, lambdas, tol, max_iter, seed, the priors file and `priors_resolved.csv` with their sha256, parameter names), `lower.npy`, `upper.npy`, `fixed_mask.npy`, `theta_start.npy` (before the fit); `theta_hat.npy`, `fit.json` (objective, data term and prior term at θ̂) and `multistart_solutions.npy` (after the fit). Profiles, process-parallel multistart workers, LK-2, the PEtab export and the design report rebuild the run from it; a rebuild checks the inputs' sha256 and that its objective at θ̂ equals `fit.json` (relative 1e-8). Paths into the run folder are relative, so a copied or moved run folder is rebuilt in place. Replaces `posterior_payload/` (runs that have only `posterior_payload/` are refused: re-run the fit). |
| `plots/`, `tables/` | Figures, and copies of the main tables. |
| `<run name>.pkt.zip` | The [run bundle](Documentation/bundle.md): the run's tables, provenance and checksums in the published format that [PhosKinTime-Vis](https://biovisforge.github.io/phoskintime-vis/) reads (`--no-bundle` skips it). |
| `analysis/<name>/` | Outputs of post-run analyses (`phoskintime analyze`, the app). A finished run is not changed: `profiles`, `design`, `insights` and `temporal` write only here (default) or to an `--out` outside every run folder, each with a `record.json` (inputs, settings, code version, status; `phoskintime/common/posthoc.py`). |

`phoskintime/common/results.py` writes `metadata.json`, `command.txt` and `console.log`, and names the standard
folders (`tables/`, `plots/`, `logs/`, `reports/`, `artifacts/`). A folder is created by whatever puts a file in
it, so a run leaves none of them empty: a networkmodel run writes no HTML report and no pickle, so `reports/` and
`artifacts/` are simply absent from its result directory rather than present and empty.
