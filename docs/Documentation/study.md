# Study folders

A study folder holds everything one model needs: the config, the mechanism, the data and the network, in one plain
folder (not zipped). One command checks it and one runs it, and the run's bundle carries the folder with the sha256
of every file.

```
my_study/
  config.toml        # PhosKinTime's config, with a [study] table
  mechanism.toml     # the reactions; [[observables]] name the sheet or bundle of each data layer
  data.xlsx          # one sheet per layer, an optional meta sheet and an optional conditions sheet
  network/           # a ptmweave network (optional)
  ptmcurve/<name>/   # ptmcurve bundles that an [[observables]] entry names (optional)
```

```bash
pixi run phoskintime study init my_study               # or --no-network
pixi run phoskintime study check my_study
pixi run phoskintime study run my_study                # the run folder: my_study/results
```

From Python, `phoskintime.study` offers `init`, `load`, `check` and `run`:

```python
from phoskintime import study

report = study.check("my_study")       # {"ok", "study", "validation", "run_config"}
run_dir = study.run("my_study")
```

## The `[study]` table

Paths are relative to the study folder.

| key | default | meaning |
|---|---|---|
| `name` | the folder's name | the study's name, in the run's metadata and bundle |
| `mechanism` | `mechanism.toml` | the mechanism file |
| `data` | `data.xlsx` (when the file exists) | the xlsx with the layer sheets |
| `network` | `network` (when the folder exists), else `"none"` | a ptmweave network folder, or `"none"` |
| `sources.<sheet or bundle>` | — | `time_unit`, `value_type`, `baseline` of a source (see below) |
| `network_storage` | `"copy"` | `"reference"`: the run's copy of the folder and the bundle hold the network's manifest and `network_reference.json` (every file's sha256 and the build command), not its tables. Required for a network whose manifest says `licences.no_redistribution = true` |
| `network_build` | — | the command that builds the network folder (for example `ptmweave build entities.csv -o network ...`); required with `network_storage = "reference"` |
| `kinopt`, `tfopt` | — | KinOpt / TFOpt result workbook or run bundle in the folder (optional; External tools page) |
| `kinopt_run_dir` | — | KinOpt's run folder, for the per-start options (needs `kinopt`) |
| `allow_network_mismatch` | `false` | use a KinOpt/TFOpt result fitted on another network than the study's (refused by default; recorded in the run; `docs/ecosystem/CONTRACTS.md` section 8) |
| `ptmweave` | `$PTMWEAVE` or `ptmweave` | the ptmweave command that `study map` runs |

The study decides the input keys of `[networkmodel]` (`kinase_net`, `tf_net`, `ms`, `rna`, `kinopt`, `tfopt`,
`conditions`, `collectri`, `mechanism`, `time_unit`, `output_dir`, `dataset_manifest`, `noise_sd_file`) and
`[networkmodel.timepoints]`. A study config that sets any of them is an error. Every other key is PhosKinTime's
config as usual.

## Data

**Raw data only.** The fit uses every observation: each replicate and each condition. A ptmcurve bundle contributes
the rows of `observations.csv` with `used = true`. Its smooth curves (`curves.csv`) and its `series.csv` are not
read.

**Sheets are mapped, not fixed.** The `[[observables]]` entry of a layer names its source. `sheet = "<name>"` is an
xlsx sheet and `bundle = "ptmcurve/<name>"` is a ptmcurve bundle. Without either, the source is the sheet named after
the layer (`mrna`, `protein`, `phospho`). `where = { ptm = "phospho" }` selects the rows of the source that feed the
layer. The engine ignores these three keys.

Each layer has one source. Layers of one study may mix sources: for example, protein and mRNA from the xlsx and
phospho from a ptmcurve bundle. These cases are errors:

- an entry that has both `sheet` and `bundle`;
- a bundle whose layer also has a sheet of the same name;
- a sheet that feeds no layer;
- a sheet that feeds two layers;
- rows that share an id, condition, replicate and time.

**An xlsx sheet** has:

- the entity: a `protein` column (or, without one, the first column), and optionally `gene`, which is used for
  display only;
- for a site sheet: `residue` and `position` (or `site`, written `S15` or `S_15`) and `ptm`, or a `ptm_id` column
  with the canonical id;
- optional `condition`, `replicate` and `state` columns;
- one column per time, named by its value in the sheet's time unit.

**Identifiers.** The canonical key is ptmweave's id:

- a protein is its accession (`P04637`);
- a site is `PROTEIN-RESIDUE-POSITION-PTM` (`P04637-S-15-phospho`).

PhosKinTime joins data and network only on this id. If a row has a `ptm_id`, it wins, and readable columns that
disagree with it are an error. A protein id may not contain `-`, `_` or blanks. Any PTM type works: the `ptm`
column names it, and `where` selects it.

**Ids from gene symbols: `phoskintime study map`.** Gene symbols are display only, so no symbol has to be an id.
`phoskintime study map <folder>` collects the entities of the sheets' rows that have no `ptm_id`. Their columns are
`protein`, `gene`, `residue`, `position` and `ptm`, and they go into `ids_input.csv`. The command then runs
`ptmweave map ids_input.csv -o ids.csv` (ptmweave ≥ 0.2.0). PhosKinTime runs the command and does not import
ptmweave. The command comes from `[study] ptmweave`, `$PTMWEAVE` or `ptmweave` on the path, in that order.

- A study with an `ids.csv` takes each row's id from it.
- An entity that ptmweave did not map has its rows left out. Its status (`unknown`, `ambiguous_gene`, `isoform`,
  `residue_mismatch`) and ptmweave's reason are listed in the run's record (`ids.unmapped`), and `study check`
  warns about them.
- Two entities that reach the same id are an error, for example two histone genes with one protein product. Keep
  one row per id, or give the rows as replicates of one entity.
- An `ids_input.csv` that no longer lists the sheets' entities is stale, and that is an error: run `study map`
  again. Both files stay in the folder, so the record holds their sha256s.

**The data describe themselves.** Every source declares `time_unit` (`s`, `min`, `h`) and `value_type`:

- for an xlsx sheet, in the `meta` sheet (`sheet`, `time_unit`, `value_type`, `baseline`);
- for a ptmcurve bundle, in `metadata.json`.

`[study.sources.<name>]` in the config may declare them as well. Declarations that differ are an error, and so is a
source with no declaration. The engine receives minutes and linear fold changes:

| value_type | conversion |
|---|---|
| `linear_fc` | none |
| `log2_fc` (also `log2_ratio`) | `2 ** v` |
| `intensity` | `v / v(reference)` per series (entity, condition, replicate) |
| `log2_intensity` | `2 ** v`, then as `intensity` |

The reference of an intensity is the observation of the same replicate at the reference time. For a ptmcurve bundle,
that time is taken from the first of these that the bundle has:

1. `contrasts.csv` `ref_time`;
2. `metadata.json` `statistics.ref_time` (`null` means each series' earliest time);
3. a `baseline` declared in `[study.sources]`.

`series.csv` `baseline` is never used. A series without a finite, non-zero reference is dropped and listed. Every
conversion is recorded in the run's `metadata.json` (`study.layers.<layer>.conversion`).

**Conditions and replicates.**

- A `conditions` sheet holds the per-condition metadata, in the same columns as the engine's conditions table.
  Every condition the data use must be declared there.
- Replicates are observations of their own: the loss sums over all of them.
- The initial state, the drives and the bounds take the replicate means.
- Under `scaling_method = "fc_start"`, each replicate row is divided by its own value at t = 0.

## Network

`network/` is a ptmweave network (`ptmweave-network/1`: nodes, edges and `manifest.json`; parquet or csv files).
The edges become the model's edges as follows:

- `enzyme->site` edges with sign +1 to a phospho site are kinase → site edges;
- `tf->gene` edges are TF → target edges, and their signs are written in the CollecTRI layout, used under
  `tf_sign_source = "network"`.

These edges are reported and not used:

- phosphatase edges (sign −1);
- edges to sites of other PTM types;
- `ptm<->ptm` and `protein-protein` edges.

The run's record lists the counts of these edges, the network's entities that the data lack and the data's entities
that the network lacks, and the sha256 of each network file.

A score is read with its kind. Each edge's `source_db` must have an entry in the manifest's `sources` that gives its
`score_kind` (`count`, `none`, ...) and `score_range`. An edge whose source the manifest does not describe is an
error, and so is a `score` column without `source_db`. The record lists, per source, the score_kind, the
score_range, the licence and the edges used and left out. Scores are not weights: every edge used has weight 1.
The readers are tested against ptmweave's `tests/fixtures/example_network`, byte-identical in 0.2.0 to 0.3.0 (a copy in
`tests/fixtures/ptmweave_example_network`).

**A network by reference.** With `network_storage = "reference"`, `study run` on a folder whose network has only
`manifest.json` and `network_reference.json`, such as a bundle's copy, stops and prints the build command. With
`--rebuild-network` (`study.run(path, rebuild_network=True)`), it runs that command in the folder and checks every
file against the reference's sha256 (a rebuilt `manifest.json` that differs only in its build time, `created`, is the same build). A folder that has the tables is checked too. The command is not run by default,
because it comes with the folder. The engine's own copies of the edges (`study/inputs/kinase_net.csv`, `tf_net.csv`,
`tf_signs.csv`) stay out of the bundle; their sha256 are in `study.json`. Other run outputs are still derived from the
network and stay in the bundle: the SBML model, `network_*.csv` and the parameter tables.

**KinOpt and TFOpt results fitted on another network are refused.** `study check` and `study run` compare the
`edges_sha256` that a KinOpt or TFOpt result records (bundle manifest `network_provenance`, or the workbook's
"Metadata" sheet `network_edges_sha256`) with the sha256 of the study's own edge table (`edges.parquet`, else
`edges.csv`; for a network by reference, the sha256 in `network_reference.json`). A difference stops the study with
both sha256s. `allow_network_mismatch = true` in `[study]`, or `--allow-network-mismatch`
(`study.run(path, allow_network_mismatch=True)`), uses the result anyway and records it: `study.json` `tool_networks`,
the run log and the bundle warning `network_mismatch_allowed`. A result that records no `edges_sha256` (an older
bundle or workbook) is used with the warning `network_not_compared`. The definition is section 8 of
`docs/ecosystem/CONTRACTS.md`.

**A kinase without data.** A kinase has data when its protein or any of its phosphosites is measured
(`kinase_has_data = "protein_or_sites"`, the ecosystem definition). One with phosphosite data only is driven by
KinOpt's β-weighted mean of its own sites; without KinOpt's site β it is dropped with the reason "phosphosite data
only; no drive". A kinase with no data and no declared `[[inputs]] kinase_drive` loses its edges by default
(`kinase_data_fallback = "drop"`). They are listed in `kinases_dropped_edges.csv` and in `metadata.json` under
`regulators.kinases_without_data`. A KinOpt run bundle must drop the same kinase edges (section 5 of
`docs/ecosystem/CONTRACTS.md`). A site that loses all its
kinases takes the basal rate of an unknown kinase (`k_basal`, `sites_without_kinase = "basal"`).
`kinase_data_fallback = "error"` stops the run instead.

**Noise weights.** `noise = "data"` (opt-in) weighs each observation by 1/sd², using an xlsx `sd` column or ptmcurve's
`noise_sd`. The weights are normalised to mean 1 per layer, and a row without an sd is an error. The default
`noise = "uniform"` is unchanged.

The sd is carried to the fitted scale (linear fold changes) with the first-order delta method, recorded in the
conversion record (owner decision 2026-12-22):

| source value type | sd on the fold-change scale |
|---|---|
| `log2_fc`, `log2_intensity` | ln 2 · fc · sd (sd on the log2 scale) |
| `intensity` | sd / the series' reference value |
| `linear_fc` | sd |

- **The approximation.** It is the first term of a Taylor series of 2^x about the value. It is good while sd is small
  on the log2 scale. For larger sd the fold change is skewed and the symmetric sd misstates it.
- The reference value's own sd is not propagated (intensities).
- **The warning.** A row with an sd above 0.5 on the log2 scale gives a warning, in the run log and the study's
  warnings, with the number of rows and the largest sd (`sd.rows_log2_sd_above_limit`, `sd.log2_sd_max` in the
  conversion record). The rows are still converted.
- **The alternative** is to fit in log space, where no conversion is needed: `observation_model = "likelihood"`
  with the layer's `[[observables]] transformation = "log"` (Mechanism files, observation noise).

## A study without a network

`network = "none"` (or `phoskintime study init --no-network`) is a model without a network, and outputs and the
manifest label it `"no network"`. The proteins and sites then come from the data (`entities_from = "data"`). The
dynamics are written in the mechanism file, not added by the engine:

- `study init --no-network` writes a transcription reaction with the constant rate `{A}` (no regulators);
- with no network, no site has a kinase edge, so each site's inflow is the fitted basal rate `k_basal`
  (`where = "no_kinase"`, tag `basal_inflow`).

A mechanism without a `basal_inflow` group is refused.

## What a run records

`<run>/study/` holds the folder as it was read (`folder/`), the engine's inputs (`inputs/`), the run config and
`study.json`. `study.json` records the label, the layers, their sources and conversions, the network adapter, and
the sha256 of every file. The same record is in `metadata.json` (`study`, `run_label`). The bundle carries
`<run>/study/` as `provenance/study/`, and its manifest has a `study` entry with the label and the sha256 of each
file of the folder.

**The priors file.** `[networkmodel] prior_file` names a file of the study folder (the template copies
`priors_lognormal.toml` there): the run reads its copy in `<run>/study/folder/`, so an edited file is the one the fit
uses. A name the folder does not have, a path that leaves the folder, or a file under a dot folder or a top-level `results*` folder (a run copies neither) is looked up among PhosKinTime's shipped files, and `study check` warns about it.

**Portable bundles.** With `portable_paths = true`, a study run's bundle names its paths relative to the study folder
(`results/<run>/...`), or `<study>/...` for a run written outside the folder. With `network_storage = "reference"`,
`provenance/metadata.json` and the bundle's warnings list the network's dropped, zero-weight and compared (KinOpt, TFOpt) edges as counts and regulator ids only; `console.log` still holds the run's log lines.

## Proposals for the other tools

- [ptmcurve: canonical site ids](decisions/study/ptmcurve_ids.md)
- [phoskintime-models: study folders and `study.run`](decisions/study/phoskintime_models.md)
- [KinOpt and TFOpt: ptmweave networks and named time columns](decisions/study/kinopt_tfopt.md)
