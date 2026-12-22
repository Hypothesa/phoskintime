# Run bundle (schema 1.3 and 1.4)

Schema 1.4 (mechanism format 2, generated forms) describes models whose forms are generated (`[[site_groups]]`,
species `F_<gene>_<code>`) and State series (rows of the MS input with a `State`, fitted against the forms of a
pattern). It adds the optional table `forms` (one row per form and site: `form` the species id, `code` the
mixed-radix code, `position` in the protein's block after its mRNA, `name` the SBML name, `site`, `ptm`, `state`,
`digit`), the nullable column `state_pattern` of `trajectories`, `trajectories_dense` and `state_index` (a State
series has the state `<protein>_<psite>|<state_pattern>`, so it never collides with the site marginal
`<protein>_<psite>`), and the manifest fields `forms` (`sets`, `count`, `id_scheme`; generated forms only) and
`state_patterns` (the number of State series). PhosKinTime writes 1.4 **only** for a model with generated forms or
State series; every other run is written as 1.3, byte for byte as before. A bundle of a shipped form set with State
series lists `forms` in `missing` (its ids `P_`, `X_`, `M_` name its forms). A 1.4 bundle passes the 1.3 contract
with `bundle_schema` set to `"1.3"` (the table `forms` is then an unknown table: a warning, not an error).
`bundle verify` checks 1.0 to 1.7 bundles. The `layer` column may, from 1.4 on, name a layer id of the mechanism
file; PhosKinTime still writes `rna`, `protein` and `phospho` (declared formula layers are not written yet).

Schema 1.5 adds the nullable column `condition` of `kinase_activity` and `steady_state`, written for a run over several
experimental conditions. Schema 1.6 (KNOWN_ISSUES N18) adds the value `per_layer` of `initial_state.policy`, the default
initial state since v0.7.2; PhosKinTime writes 1.6 only for a run with that policy (it has 1.5's tables), and every
other run in its earlier schema, unchanged. Schema 1.7 (v0.7.2) has 1.6's tables and describes the manifest fields
`study` (with `study.network_storage`), `removed_parameters` and `latent_tfs` (KNOWN_ISSUES V71). PhosKinTime writes
1.7 for a run whose manifest has one of them, and 1.6 or older otherwise.

Schema 1.3 (PhosKinTime 0.7.2, mechanism format 2) adds the required manifest fields `fitted` and `observations`,
the optional fields `model_inputs` (the mechanism file's prescribed inputs, role `input`, never observed) and
`value_provenance` (the counts per provenance label of the new table `parameter_provenance`, one row per parameter
with the label's fields), and the file kind `petab`
(the run's PEtab problem under `petab/v1/` and `petab/v2/`). A model built without data (`phoskintime build`) makes a
bundle with `fitted: false` and `observations: 0`: its `trajectories` and `parameters` are scenario `prediction`,
sample `given`, every `value_obs` null and every role `unobserved`, and the fit's tables (`metrics`, `multistart`,
`profile_likelihood`, `convergence`, `pareto`, `sensitivity`) are listed in `missing` as needing observations. A 1.3
bundle of a fitted run without PEtab files passes the 1.2 contract with `bundle_schema` set to `"1.2"`.
`bundle verify` checks 1.0 to 1.3 bundles; the published earlier contracts are unchanged.

Schema 1.2 (PhosKinTime 0.7.1) is additive: a 1.2 bundle passes the 1.1 contract with `bundle_schema` set to
`"1.1"` (1.1 readers ignore what it adds). The reverse does not hold: every 1.2 bundle has the `trajectories`
columns `role` and `condition` and has `trajectories_dense` or lists it in `missing`. It adds the manifest fields `provenance`, `portable_paths`, `initial_state`,
`input_strictness` and `conditions`; the `trajectories` columns `role` (`observed` | `prescribed` | `unobserved`)
and `condition`; the `metrics` column `condition`; the optional table `trajectories_dense`; and lets
`producer.git_commit` be null when the code did not run from a PhosKinTime checkout. `bundle verify` checks 1.0, 1.1
and 1.2 bundles; the published 1.0 and 1.1 contracts are unchanged.

Schema 1.1 (PhosKinTime 0.7.0) adds the identifiability columns of the `parameters` and `profile_likelihood` tables,
the walk's record (`provenance/profiles/profile_walk.json`) and the fitted model (`provenance/model/model.xml`).
`bundle verify` still checks 1.0 bundles; the published 1.0 contract is unchanged.

A **run bundle** is the external, versioned form of a network-model run: one self-contained folder or zip with the
results as typed tables, the run's configuration and provenance, and (when small enough) its inputs. It is the input
of [phoskintime-vis](https://biovisforge.github.io/phoskintime-vis/) and follows the bundle conventions shared with
KinOpt and TFOpt. This page is the reference for developers of readers.

- **Written by every run:** `phoskintime run` ends by writing `<run>/<run folder name>.pkt.zip`
  (`--no-bundle` skips it). A failure to write the bundle is logged as a warning and never fails the run.
- **From any finished run folder:** `pixi run phoskintime bundle create <run> [--zip] [--out PATH]
  [--max-input-mb 50]` (library: `phoskintime.common.bundle.make_bundle`). The run folder is read, never changed; an existing
  output is refused.
- **Checked with** `pixi run phoskintime bundle verify <bundle folder or .pkt.zip>` (library:
  `phoskintime.common.bundle.check_bundle`): the manifest against the schema, every file's sha256 and size, unlisted or missing
  files, every table's columns, dtypes and nullability against `tables.json`, every contract table present or
  declared missing, the parameter and state order hashes, and the copied inputs. Plain Python.
- **Summarised with** `pixi run phoskintime bundle inspect <bundle>`.
- **Test fixtures:** `pixi run phoskintime bundle create --synthetic-fixtures --out <dir>` writes `network.pkt` and
  `network.pkt.zip` from a small synthetic run, and `network_multicondition.pkt` from the same run with three
  conditions (control, EGF, EGF with K1 inhibited) (invented numbers; warning `synthetic`). phoskintime-vis's upstream
  contract check runs this command.
- **The contract** is published as
  [`contracts/phoskintime/1.3/manifest.schema.json`](https://github.com/bibymaths/phoskintime/blob/develop/contracts/phoskintime/1.3/manifest.schema.json)
  (JSON Schema 2020-12) and
  [`contracts/phoskintime/1.3/tables.json`](https://github.com/bibymaths/phoskintime/blob/develop/contracts/phoskintime/1.3/tables.json);
  the schema is also at `phoskintime/common/bundle/schema/manifest-1.3.schema.json`, where phoskintime-vis's
  `npm run sync-contracts` reads it. The packaged copy (`phoskintime/common/bundle/contract/1.3/`) is the source;
  `pixi run build-contract` writes the published copies and the table section of this page.

!!! warning "Inputs travel with the bundle"
    Inputs up to 50 MB are copied into `provenance/inputs/`; larger ones are recorded by sha256 only
    (`--max-input-mb`). Do not share a bundle made from data that must stay private.

## Layout

```text
<run>.pkt/                          (or <run>.pkt.zip: the same folder, zipped, entries under <run>.pkt/)
├── manifest.json                   what is in the bundle, with sha256 and size of every file
├── provenance/
│   ├── metadata.json               the run's metadata (code commit, inputs, effective settings, labels)
│   ├── config_resolved.yaml        the configuration the run used (config_sha256 is its sha256)
│   ├── command.txt, console.log    how the run was started; its console output
│   ├── priors_resolved.csv, parameter_status.csv, mode_metadata.json, fitted_params_picked.json
│   ├── profiles/profile_reference.json, posterior/posterior_diagnostics.json   (when present)
│   └── inputs/NN_<file>            copies of the inputs (≤ --max-input-mb, sha256 checked against the run)
├── tables/<table>.parquet          typed by tables.json (below)
└── arrays/<name>.npy               little-endian float64 (matrix_*, posterior_draws)
```

## manifest.json

| field | meaning |
|---|---|
| `bundle_schema` | `"1.3"` |
| `bundle_id` | `pkt-` + the first 16 hex digits of the sha256 over the files' sha256s |
| `created_utc` / `run_created_utc` | when the bundle was written (`YYYY-MM-DDTHH:MM:SSZ`) / the run's timestamp |
| `producer` | `phoskintime_version`, `git_commit` (the commit of the code that produced the run, from `metadata.json`; null since 1.2 when the code did not run from a PhosKinTime git checkout, e.g. an installed package -- `code_fingerprint` then identifies it; a run with neither is refused), `git_dirty`, `code_fingerprint`, `repository`, `doi`, `bundle_writer_version` |
| `workflows` | `["networkmodel"]` |
| `model` | `model_id` (e.g. `distributive`), `variant` (`model_code N`), `description` |
| `config_sha256` | sha256 of `provenance/config_resolved.yaml` |
| `parameter_order_sha256` | sha256 of the `parameters` names with `sample_id = "best"`, joined with newlines, in table order (also the parameter axis of `posterior_draws`) |
| `state_order_sha256` | sha256 of `state_index.state`, joined with newlines, in index order |
| `layers` | `rna`, `protein`, `phospho`: label, unit `fold change`, `fold_change_baseline` (time and method from the run's settings) |
| `parameters`, `parameter_groups` | every best-fit parameter with its group; `label` and `unit` are null (no display labels or units are defined yet) |
| `inputs` | name, sha256, bytes, `source_path`, `copied`, `path` of the copy; 1.2 allows a `role` (`observed` \| `prescribed`), which PhosKinTime does not write: it marks the rows of `trajectories` instead |
| `files` | every file except `manifest.json`: path, sha256, bytes, kind (`provenance`, `table`, `array`, since 1.3 `petab`); tables with rows and columns (name, dtype, unit, nullable), arrays with dtype, shape, axes |
| `missing`, `skipped` | `{artifact, reason, workflow}` for every contract table or array not in the bundle |
| `warnings` | `{code, message}`, e.g. `input_not_copied`, `input_by_reference`, `posterior_fixed_parameters`, `synthetic`, `input_without_state` |
| `provenance` | since 1.2: the top-level `[provenance]` table of the run's config.toml, copied unchanged; absent without one |
| `portable_paths` | since 1.2: `true` when the provenance copies and `inputs[].source_path` had their absolute paths replaced (`.` project folder, `phoskintime==<version>` code root, `~` home); absent otherwise |
| `initial_state` | since 1.2: `{policy, max_pho_frac}`, the run's `initial_condition_policy` (`data`, `steady_state_all`, `model_defaults`; since 1.6 also `per_layer`) and phosphorylated-fraction cap |
| `input_strictness` | since 1.2: `strict` or `lenient` when the run checked its inputs so; absent for a run made with v0.7.1 or earlier under its default `legacy` (removed for new runs, N37) |
| `conditions` | since 1.2: the run's conditions table, `[{id, stimulus, perturbation, dose, description, ...}]` in its order; the `condition` columns name these ids. Absent for one implicit condition (the columns are then null) |
| `fitted` | since 1.3: `false` for a model without data (its values are given, not estimated) |
| `observations` | since 1.3: the number of observed `trajectories` rows (`value_obs` not null, role not `prescribed`); 0 without data |
| `model_inputs` | since 1.3: `[{id, per, kind, role: "input", observed: false, value, grid, knots, values, extrapolate, source, doc}]`, the mechanism file's `[[inputs]]`; absent when the kinase drive is the data's |
| `value_provenance` | since 1.3: the number of parameters per provenance label of the table `parameter_provenance` (`fitted`, `from_tool`, `from_run`, `literature`, `estimate`, `placeholder`, `prior_draw`, `derived`; [labels](mechanisms.md#where-a-value-comes-from-provenance-labels)); absent without the table (a run before the per-parameter record, which lists the table in `missing`) |
| `study` | since 1.7: a run of a study folder: `name`, `label` (`network` \| `no network`), `mechanism`, `data`, `network`, `files_sha256`, and `network_storage = "reference"` when the network is stored by reference |
| `removed_parameters` | since 1.7: parameter groups with no structural effect in this network (V73), group → `{reason, estimated: false, value}`; absent when none |
| `latent_tfs` | since 1.7: the latent TFs (`data_drive_fallback = "latent"`, V71): `label` "unobserved (latent)", `max_knots`, `smoothness`, `knot_bounds`, `shared_across_conditions`, `conditions`, per TF its `targets` and `knots`, the output `files`, the `bands` and each knot's `identifiability` |
| `known_issues_open`, `known_issues_source` | the open entries of `KNOWN_ISSUES.md` at bundling time, and that file's commit and sha256 |

## Rules and versioning

- Tables are Parquet files under `tables/<table>.parquet`; `null` means missing, never 0 or NaN-as-0.
- Every file except `manifest.json` is listed in `manifest.files` with its sha256 and size; unlisted files are errors.
- Every table of the contract is present or listed in `manifest.missing` (or `skipped`) with `artifact` = the table
  name and a reason.
- Unknown extra columns and manifest fields are allowed within a minor version; readers ignore what they do not know.
  A new major version (2.0) may change or remove fields; readers refuse majors they do not know.

## Run files → bundle tables

| table / array | from the run folder | notes |
|---|---|---|
| `trajectories` | `model_trajectories.csv` | `scenario = "fit"`, `sample_id = "best"`; `state` names the observable (`<protein>_R`, `<protein>_P`, `<protein>_<psite>`, a State series (1.4) `<protein>_<psite>\|<state_pattern>`), not an internal ODE state (those depend on the model family) |
| `state_index` | the observables of `trajectories`, in order | |
| `forms` (1.4) | `model/forms.tsv` (beside the run's `model.xml`), else the SBML species' names | generated forms only; listed in `missing` for a shipped form set |
| `parameters` | `parameter_status.csv` (best fit) and `optimization/multistart_parameters.csv` (`scenario = "multistart"`, `sample_id = "start<N>"`) | extra columns `identifiability_label`, `status`, `value_data_only`, `profile_lower`, `profile_upper` |
| `metrics` | computed from `trajectories` (rmse, mae, n_obs overall, per layer and per protein); `scalar_objective.csv`; `profiles/profile_reference.json` | |
| `multistart` | `optimization/multistart_summary.csv` | `converged` = convergence status "converged"; extra columns `convergence_status`, `accepted`, `kkt_residual`, … |
| `profile_likelihood` | `profiles/profile_likelihood_summary.csv` | `delta` = objective − `f_ref` for converged and near-converged refits, null otherwise; `space = "physical"`; `statistic` = `delta_data_objective` or `delta_neg_log_likelihood` (`observation_model`) |
| `kinase_activity` | `diagnostics/dense_kinase_drive.csv` | c_k·K(t), the PCHIP drive the RHS integrates (`representation = "rhs_pchip"`) |
| `matrix_W_site_kinase`, `matrix_tf_target_tf` + `matrix_labels` | `network_W_global.csv`, `network_tf_mat.csv` | an absent edge has weight 0 in the model |
| `posterior_draws` | `posterior/posterior_samples.csv` | chain × draw × parameter; parameters that were not sampled are NaN (warning) |
| `sensitivity` | `sensitivity_indices.csv` (Morris, `[networkmodel] sensitivity = true`) | `output` = the run's `sensitivity_metric`; `protein` null (global indices) |
| `steady_state` | `steady_state_summary/steady_state_protein_summary.csv` | per protein the states R, P_unphos, P_phos, P_total at the end of the long steady-state simulation (`time`, min); values are model levels, not fold changes; `dydt_abs` null |

Declared missing in every network-model bundle: `embeddings` (protwise only, removed in v0.7.0), `convergence` (no
per-iteration history is recorded), `pareto` (the fit keeps one vector with one scalar objective; no front exists), `knockouts`, `perturbations`,
`parameter_profiles`, `perturbation_samples` (not produced); `sensitivity` when the sensitivity analysis was not run;
`steady_state` for runs before v0.7.0 (no time column); `posterior_draws` when no posterior was sampled.

## Tables

<!-- tables:begin (generated by tools/build_contract.py) -->

### `trajectories` (core)

Observed and predicted values per state over time. value_obs and value_pred are null where there is no observation or prediction; nulls are gaps, never zeros.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `scenario` | string | no |  |
| `sample_id` | string | no |  |
| `layer` | string | no |  |
| `protein` | string | no |  |
| `psite` | string | yes |  |
| `state` | string | no |  |
| `state_pattern` | string | yes |  |
| `time` | float64 | no | from manifest |
| `value_obs` | float64 | yes |  |
| `value_pred` | float64 | yes |  |
| `condition` | string | yes |  |
| `role` | string | no |  |

### `trajectories_dense`

Since 1.2. The fitted model's predicted values on a dense time grid (config key dense_trajectory_points: N evenly spaced times from the first to the last observation time, plus the observation times), so that a peak between observations shows. Same columns as trajectories without value_obs. Listed in missing when the run did not ask for it.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `scenario` | string | no |  |
| `sample_id` | string | no |  |
| `layer` | string | no |  |
| `protein` | string | no |  |
| `psite` | string | yes |  |
| `state` | string | no |  |
| `state_pattern` | string | yes |  |
| `time` | float64 | no | from manifest |
| `value_pred` | float64 | yes |  |
| `condition` | string | yes |  |
| `role` | string | no |  |

### `parameters` (core)

Fitted parameter values. name is the key; label/group/unit are copied from the manifest parameter metadata and may be null. identifiability_label is the label of the data-only profile (estimate (two-sided), upper limit only, ..., not assessed); value_data_only, profile_lower and profile_upper are the data-only optimum and its interval; null without profiles and for multistart rows.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `scenario` | string | no |  |
| `sample_id` | string | no |  |
| `name` | string | no |  |
| `group` | string | yes |  |
| `label` | string | yes |  |
| `protein` | string | yes |  |
| `psite` | string | yes |  |
| `kinase` | string | yes |  |
| `value` | float64 | no |  |
| `lower` | float64 | yes |  |
| `upper` | float64 | yes |  |
| `unit` | string | yes |  |
| `identifiability_label` | string | yes |  |
| `status` | string | yes |  |
| `value_data_only` | float64 | yes |  |
| `profile_lower` | float64 | yes |  |
| `profile_upper` | float64 | yes |  |

### `state_index` (core)

State order of the ODE system; state_order_sha256 is computed over the state column in index order. Since 1.4 a State series (trajectories.state_pattern) has its own row.

| column | dtype | nullable | unit |
|---|---|---|---|
| `index` | int64 | no |  |
| `state` | string | no |  |
| `layer` | string | no |  |
| `protein` | string | no |  |
| `psite` | string | yes |  |
| `state_pattern` | string | yes |  |

### `metrics` (core)

Scalar metrics in long form. protein and layer are null for overall metrics.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `scenario` | string | no |  |
| `condition` | string | yes |  |
| `layer` | string | yes |  |
| `protein` | string | yes |  |
| `metric` | string | no |  |
| `value` | float64 | yes |  |

### `sensitivity` (core)

Morris elementary-effects summary.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | yes |  |
| `output` | string | no |  |
| `parameter` | string | no |  |
| `mu` | float64 | yes |  |
| `mu_star` | float64 | no |  |
| `sigma` | float64 | no |  |
| `mu_star_conf` | float64 | yes |  |

### `embeddings` (core)

Low-dimensional embeddings (PCA, t-SNE).

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | yes |  |
| `method` | string | no |  |
| `point_id` | string | no |  |
| `label` | string | yes |  |
| `time` | float64 | yes |  |
| `x` | float64 | no |  |
| `y` | float64 | no |  |
| `explained_variance_x` | float64 | yes |  |
| `explained_variance_y` | float64 | yes |  |

### `convergence` (core)

Optimizer objective per iteration and start.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `run` | string | no |  |
| `iteration` | int64 | no |  |
| `objective` | float64 | yes |  |
| `component` | string | yes |  |

### `multistart`

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `start` | int64 | no |  |
| `objective` | float64 | yes |  |
| `converged` | bool | no |  |
| `selected` | bool | no |  |

### `pareto`

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `solution` | int64 | no |  |
| `objective` | string | no |  |
| `value` | float64 | no |  |
| `selected` | bool | no |  |

### `profile_likelihood`

 Data-only profiles; side is below, above or reference; delta is null for a point whose refit did not converge; threshold is on delta.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `name` | string | no |  |
| `grid_value` | float64 | no |  |
| `delta` | float64 | yes |  |
| `space` | string | no |  |
| `statistic` | string | no |  |
| `side` | string | yes |  |
| `convergence_status` | string | yes |  |
| `threshold` | float64 | yes |  |

### `kinase_activity`

Kinase activity. representation says how it is defined between knots: 'rhs_pchip' = the monotone PCHIP drive the network model's RHS integrates (KNOWN_ISSUES N17 fixed; dense samples); 'rhs_step' = piecewise-constant as an RHS uses it; 'export_linear' = linear interpolation as exported (N17, before the fix).

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `kinase` | string | no |  |
| `condition` | string | yes |  |
| `time` | float64 | no |  |
| `value` | float64 | yes |  |
| `representation` | string | no |  |

### `knockouts`

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | no |  |
| `knockout` | string | no |  |
| `state` | string | no |  |
| `layer` | string | no |  |
| `time` | float64 | no |  |
| `value` | float64 | yes |  |

### `perturbations`

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | no |  |
| `perturbation` | string | no |  |
| `state` | string | no |  |
| `time` | float64 | no |  |
| `value` | float64 | yes |  |

### `steady_state`

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | no |  |
| `condition` | string | yes |  |
| `state` | string | no |  |
| `time` | float64 | no |  |
| `value` | float64 | yes |  |
| `dydt_abs` | float64 | yes |  |

### `parameter_profiles`

Model output of one state as one parameter is varied.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | no |  |
| `parameter` | string | no |  |
| `parameter_value` | float64 | no |  |
| `state` | string | no |  |
| `time` | float64 | no |  |
| `value` | float64 | yes |  |

### `matrix_labels`

Row/column labels for arrays/*.npy matrices.

| column | dtype | nullable | unit |
|---|---|---|---|
| `matrix` | string | no |  |
| `axis` | int64 | no |  |
| `position` | int64 | no |  |
| `label` | string | no |  |

### `parameter_provenance`

Since 1.3. Where each parameter's value comes from (owner decision Q7), one row per parameter of the model (θ's model parameters, then the mechanism file's held groups): the label and its fields. Labels and required fields: fitted; from_tool (tool, sha256, sheet); from_run (source_run, source_bundle_sha256, source_parameter); literature (reference: a DOI or PMID; note when converted); estimate (reason optional); placeholder; prior_draw (seed, prior, draw_index); derived (rule). There is no default label. Listed in missing for a run before the per-parameter record.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `parameter` | string | no |  |
| `group` | string | yes |  |
| `provenance` | string | no |  |
| `reference` | string | yes |  |
| `note` | string | yes |  |
| `reason` | string | yes |  |
| `rule` | string | yes |  |
| `tool` | string | yes |  |
| `sha256` | string | yes |  |
| `sheet` | string | yes |  |
| `source_run` | string | yes |  |
| `source_bundle_sha256` | string | yes |  |
| `source_parameter` | string | yes |  |
| `seed` | int64 | yes |  |
| `prior` | string | yes |  |
| `draw_index` | int64 | yes |  |

### `perturbation_samples`

Parameter values of each sensitivity/perturbation sample and its RMSE (protwise `*_perturbations` sheets carry the same information).

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | no |  |
| `perturbation` | string | no |  |
| `parameter` | string | no |  |
| `value` | float64 | no |  |
| `rmse` | float64 | yes |  |

### `forms`

Since 1.4. The forms of a model whose forms are generated (a mechanism file with [[site_groups]]; SBML species F_<gene>_<code>): one row per form and site, with the site's state in that form. code is the form's mixed-radix code (the first site the least significant digit; for two-state sites the bit mask of the modified sites); position is the form's place in the protein's block of the state vector after its mRNA (0 = the unmodified form). A protein without sites has one row with site, ptm, state and digit null. Listed in missing for the shipped form sets, whose ids (P_, X_, M_) name their forms.

| column | dtype | nullable | unit |
|---|---|---|---|
| `workflow` | string | no |  |
| `protein` | string | no |  |
| `form` | string | no |  |
| `code` | int64 | no |  |
| `position` | int64 | no |  |
| `name` | string | no |  |
| `site` | string | yes |  |
| `ptm` | string | yes |  |
| `state` | string | yes |  |
| `digit` | int64 | yes |  |

### Arrays

- `posterior_draws` (axes chain, draw, parameter): Posterior draws; parameter axis follows the parameters table order for sample_id='best' (parameter_order_sha256).
- `matrix_*` (axes row, col): Network matrices; labels in matrix_labels.

<!-- tables:end -->
