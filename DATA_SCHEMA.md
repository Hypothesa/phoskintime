# DATA_SCHEMA v1.1

The inputs of a networkmodel run: the files, the tables they become, the rules they are checked against and the
records a run keeps of them. Version 1 (S7, [issue #79](https://github.com/bibymaths/phoskintime/issues/79);
adopted from IO_SCHEMA §2 with the owner's DECISIONS_IO amendments).

**v1.1** adds the experimental conditions ([issue #82](https://github.com/bibymaths/phoskintime/issues/82)): the
`conditions` input file, the `condition` key of the observations and four rules. It is a **compatible** addition --
an input set that declares no condition is read exactly as v1 read it, table for table, count for count and value
for value (`tests/fixtures/dataset_golden`, `tests/test_multicondition.py`), and the manifest schema string stays
`phoskintime.dataset/1`, so manifests written by v1 still read.

Code: `phoskintime/networkmodel/data/dataset.py` (`DatasetSpec`, `Dataset`, `load_dataset`, `RULES`, `dataset_manifest`),
with one reader per file in `phoskintime/networkmodel/data/io.py` and the KinOpt/TFOpt file contract in
`phoskintime/common/external_results.py`. `phoskintime.networkmodel.data.io.load_data(args)` is a thin wrapper over
`load_dataset` and returns the same seven tables it always has.

## 1. The input files

| Role | File | Adapter | Columns |
|---|---|---|---|
| `kinase_net` | input2 | `net_input2` | `GeneID`, `Psite`, `Kinase` (`"{K1, K2}"` lists one edge per kinase) |
| `tf_net` | input4 | `net_input4` | `Source`, `Target` |
| `ms` | input1 | `wide_input1` | `GeneID`, `Psite` (empty = a protein row), one column per time named by the time (`0`, `0.5`, ...) |
| `rna` | input3 | `wide_input3` | `GeneID`, one column per time named by the time (optional input) |
| `kinopt` | `kinopt_results.xlsx` or `*.kinopt.zip` | `kinopt_workbook` / `kinopt_bundle` | see the [External tools](docs/Documentation/external_tools.md) page |
| `tfopt` | `tfopt_results.xlsx` or `*.tfopt.zip` | `tfopt_workbook` / `tfopt_bundle` | same |
| `collectri` | CollecTRI CSV | `collectri_csv` | `source_genesymbol`, `target_genesymbol`, `is_stimulation`, `is_inhibition` (only for `tf_sign_source = "network"`) |
| `conditions` | conditions CSV/TSV | `conditions_csv` | `condition`, `stimulus`, `perturbation`, `dose`, `description`, and any further column (v1.1, optional) |

Column names are matched case-insensitively with the alternatives the readers document. The time columns of a wide
file are **named by their time** in the unit of `time_unit` (`min` by default, `h`, `s`; KNOWN_ISSUES N37,
`phoskintime.networkmodel.data.time_columns`): a header that reads as a number is a time column, converted to minutes
and matched numerically to a point of the file's time grid (`[networkmodel.timepoints]`); a column off the grid, two
columns of one time, or columns named `x1`, `x2`, ... (by position, up to v0.7.2; convert them with
`phoskintime convert-times`) are errors. Paths in `config.toml` are relative to its folder. Identifiers are
stripped; genes, kinases and TFs are upper-cased; sites keep their case. Values are IEEE-754 float64. MS and mRNA
values are fold changes against an unstimulated control (DECISIONS_IO 3.1); the `fc_start` rescaling to the first
sample is a model-side step, not a property of the file.

## 2. The canonical tables (`Dataset`)

| Table | Columns | Key |
|---|---|---|
| `kinase_edges` | `protein`, `psite`, `kinase`, `alpha` | (protein, psite, kinase) |
| `tf_edges` | `tf`, `target`, `alpha`, and `sign` unless `tf_sign_source = "beta"` | (tf, target) |
| `protein` | `protein`, `time`, `fc` | (protein, time) |
| `phospho` | `protein`, `psite`, `time`, `fc` | (protein, psite, time) |
| `rna` | `protein`, `time`, `fc` | (protein, time) |
| `kinase_beta` | {kinase: β} (the regulator-level rows of the KinOpt β) | kinase |
| `tf_beta` | {tf: β} (the regulator-level rows of the TFOpt β) | tf |

A site is written `<S|T|Y>_<position>`. Site-level β rows are kept in the schema and counted, and are not used by
the model (DECISIONS_IO 3.4).

### Replicates (study folders, 2026-12-21)

An MS or RNA file may have a `Replicate` column: then each row is one replicate's series, and every observation table
gains a `replicate` column (after `condition` and `state`). `(entity, site, time, condition, replicate)` is the key of
an observation. Each replicate is an observation of the loss. The initial state, the drives and the bounds take the
replicate means (`phoskintime.networkmodel.data.replicates`). Without the column nothing changes.

### The conditions (v1.1, issue #82)

| Table | Columns | Key |
|---|---|---|
| `conditions` | `condition`, `stimulus`, `perturbation`, `dose`, `description`, + the file's own columns | condition |

One row per experiment of the input set. An observation file names its condition in a `Condition` column; then every
observation table gains a `condition` column as its **last** column, and `(entity, site, time, condition)` is the key
of an observation. Without that column -- and without a `conditions` file -- the observations are **one implicit
condition**, `default`, no column is added, and nothing changes.

- `condition` is the identifier the observation files refer to. It is stripped and keeps its case (as a site does).
- `stimulus` and `description` are free text. `dose` is the number a perturbation takes when its own entry carries
  none.
- `perturbation` is the declared intervention, in the one experiment vocabulary
  (`phoskintime.networkmodel.sim.experiments.Perturbation`: `inhibit`, `knockout`, `knockdown`, `remove_edge`,
  `set`, `pulse`), written compactly (`inhibit:MAPK1@0.5`, `knockdown:ABL2@0.7`, `pulse:EGFR@30`,
  `MAPK1->EGFR_T_693`, `tf:MYC->ABL2`) or as JSON; several per cell, separated by `;` or `,`. The structural forms
  are read by the parser the Explorer's panels use. `phoskintime.networkmodel.data.conditions.parse_perturbations` is the
  one reader.
- Every further column is kept unchanged (extensible columns).
- The scaling is per row, so with `fc_start` **each condition's series is divided by its own first sample**.
- The kinetic parameters are shared by every condition; a condition has its own data, kinase drive, initial state
  and declared perturbations, and nothing is fitted per condition (owner's decision of 2026-12-02 on issue #82). The
  model is solved on **one time axis per condition**: the union of that condition's own observation times and the
  baseline times.

## 3. The rules

`phoskintime.networkmodel.data.dataset.RULES`; every rule has a fixture in `tests/test_networkmodel_dataset.py`
(`FIXTURES`, one clean input set with one thing changed) and a test that it fires.

| Rule | Level | What it checks |
|---|---|---|
| `required_column_missing` | error | a required column is missing (the reader raises) |
| `time_columns_exceed_grid` | error | a time column whose time is not on the time grid, or positional `x1..` columns (the reader raises) |
| `time_columns_below_grid` | warning | a grid time without a column: that time has no data |
| `empty_identifier_cell` | error | a network row with an empty identifier cell (the reader drops and counts it) |
| `duplicate_observation_key` | error | two observations of the same entity, site and time |
| `site_format` | error | a site that is not `<S|T|Y>_<position>` |
| `site_case_collision` | error | one entity with the same site written in two cases (`S_620` and `s_620`) |
| `nonpositive_value` | error | a value that is not finite and positive in a fold-change table |
| `alpha_out_of_range` | warning | an edge weight outside [0, 1] |
| `alpha_row_sum` | warning | the weights of a site's kinases or a target's TFs do not sum to 1 (± 1e-6) |
| `edge_without_alpha` | warning | a network edge the KinOpt/TFOpt estimate does not cover (`missing_alpha_policy` decides) |
| `weights_without_edge` | warning | an α or β row that matches no edge or regulator of the network |
| `network_entity_without_data` | warning | a kinase without protein data (constant drive), a network site without phospho data, a target without mRNA |
| `driven_tf_data_unused` | info | an orphan TF driven by its own data (`tf_data_drive_measurement`, default `mrna`) also has data in another layer; those values are neither an observation nor the drive (v0.7.1) |
| `data_without_network_role` | info | an entity with data and no role in either network |
| `duplicate_edges_removed` | info | exact duplicate network edges (the reader removes them) |
| `site_level_beta_not_used` | info | site-level β rows of the workbooks |
| `values_dropped` | info | values dropped as missing or not finite after scaling |
| `duplicate_condition_id` | error | the conditions table declares the same identifier twice (v1.1) |
| `condition_not_declared` | error | an observation names a condition the conditions table does not declare (v1.1) |
| `condition_without_data` | warning | a declared condition with no observation (v1.1) |
| `kinase_value_missing` | error | a kinase of the network with protein data lacks a value at one of the protein time points (per condition): its drive would be 1.0 there, not a measured value (v0.7.1) |
| `perturbation_target_unknown` | warning | a condition's perturbation names a kinase or gene that is not in the network (v1.1) |

### Strictness (`[networkmodel] input_strictness`)

| Value | Behaviour |
|---|---|
| `strict` (default) | a finding of level `error` stops the run (DECISIONS_IO 3.9; owner decision N37, 2026-12-21). |
| `lenient` | the rows an error-level rule names are dropped and counted (`dropped` per finding). |

Warnings and infos never stop a run. The readers' own errors (a missing column, surplus time columns, an unreadable
workbook) stop it whatever the strictness, as they did before.

`legacy` (every rule counted, nothing raised or dropped), the default up to v0.7.2, is refused for a new run (config
key and command-line flag). It remains the value of a run made with v0.7.1 or earlier, so that its rebuild reads the
inputs as the run did, positional `x` columns included. On the example project (`phoskintime example`) and on the
reference inputs no error-level rule fires, so `strict` changes nothing for them.

## 4. The dataset manifest

`dataset_manifest(spec)` -- one record per input set, written per run as `inputs/dataset_manifest.json`:

```json
{
  "schema": "phoskintime.dataset/1",
  "files": {"ms": {"role": "ms", "path": "data/input1.csv", "resolved_path": "/abs/data/input1.csv",
                   "bytes": 2126748, "sha256": "…", "adapter": "wide_input1",
                   "value_kind": "fold_change", "reference": "control"}, "…": {}},
  "time_grids": {"protein": [0.0, "…"], "rna": [4.0, "…"]},
  "scaling_method": "fc_start",
  "options": {"missing_alpha_policy": "row_mean", "tf_sign_source": "beta", "…": null},
  "tools": {"KinOpt": {"status": "loaded", "sha256": "…", "version": "0.11.0", "doi": "10.5281/zenodo.24676890"},
            "TFOpt": {"status": "loaded", "sha256": "…", "version": "0.2.0", "doi": "10.5281/zenodo.24690567"}}
}
```

- `manifest_sha256(manifest)` hashes the manifest's **identity** (`manifest_identity`): each file's role and sha256,
  the time grids, the scaling method and the ingestion options -- not where the files are and not the tool versions.
  The same files under other paths or on another machine give the same hash; any change to any input file changes it.
- A run records that hash in `metadata.json` under `dataset` (with the paths of the two files it wrote and the rules
  that fired), so two runs are compared by one hash instead of by six paths.
- `spec_from_manifest(path)` reads an input set back from a manifest: every file's sha256 is checked, and a
  relative path resolves against the **manifest's own folder** (then the recorded absolute path), not the working
  directory. Starting a run from `[networkmodel] dataset_manifest` gives the same tables as the six input keys and
  records the manifest's hash.
- The manifest holds nothing that changes between two reads of the same files (no timestamp, no PhosKinTime
  version), so it is itself reproducible.

## 5. The validation report

Written per run as `inputs/validation_report.json`:

```json
{"schema": "phoskintime.dataset/1", "strictness": "legacy", "rules_checked": ["…"],
 "counts": {"edge_without_alpha": 58, "alpha_row_sum": 11},
 "errors": [], "warnings": [{"rule": "edge_without_alpha", "level": "warning", "table": "edges", "count": 58,
                             "detail": "…", "examples": ["…"], "dropped": 0, "what": "…"}],
 "info": [], "dropped_rows": 0}
```

The counts a run already recorded in `metadata.json` `inputs_report` (rows per file, duplicates removed, values
dropped, edges without α) stay where they are; the report adds the rules, their levels and their examples.

## 6. What this version does not change

- No scaling, filtering or α default moved: `fc_start`, the mechanistic site filter, `missing_alpha_policy` and the
  orphan-TF policy stay model-side steps of `build_run_system`, each recording its own counts as before.
- The seven tables are value for value those of v0.7.0 (`tests/fixtures/dataset_golden`, compared on the example
  project, on synthetic inputs and -- by digest -- on the reference inputs). v1.1 adds nothing to them, and nothing
  to the counts, for an input set that declares no condition: the `conditions` reader records nothing when it has no
  file to read.
- KNOWN_ISSUES N37 is closed: time columns are named by their time, `input_strictness` defaults to `strict`, and
  input paths given in `config.toml` resolve against the config file's folder (a manifest's against the manifest's).
