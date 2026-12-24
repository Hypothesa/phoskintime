# Ecosystem contracts (as built)

This page states the contracts between PhosKinTime and the tools around it (ptmweave, ptmcurve, KinOpt, TFOpt), as
PhosKinTime reads and writes them on `develop` (2026-12-22). It describes what the code does, not plans. Each item
names the code that enforces it. Other tools may rely on these items. A change to one of them is a contract change:
it goes into the CHANGELOG, and for the bundle it needs a new schema version.

## 1. Identifiers

| entity | canonical id | example |
|---|---|---|
| protein | UniProt accession | `P04637` |
| site | `PROTEIN-RESIDUE-POSITION-PTM` | `P04637-S-15-phospho` |

- The ids are ptmweave's. PhosKinTime joins data and network **only** on them (`phoskintime/study/ids.py`).
- Gene symbols are display only. They are kept in the entity table and never matched, so no symbol needs to be an
  id.
- `RESIDUE` is one of the 20 amino-acid letters, and `POSITION` is a positive integer. `PTM` is one of ptmweave's
  names (`phospho`, `acetyl`, `ubiquitin`, `methyl`, ...; `ids.PTM_ALIASES` lists the spellings accepted).
- A data row may carry `ptm_id`. It wins over the readable columns (`protein`, `residue`, `position`, `ptm`), and a
  disagreement between them is an error.
- Ids from symbols come from `ptmweave map` (ptmweave ≥ 0.2.0), which `phoskintime study map` runs as a command.
  PhosKinTime never imports ptmweave.
  - Input `ids_input.csv`: `protein, gene, residue, position, ptm`.
  - Output `ids.csv`: `input_row` (from 1), `input`, `id`, `accession`, `gene`, `residue`, `position`, `ptm`,
    `status`, `reason`. These columns are the same in ptmweave 0.2.0, 0.2.1 and 0.3.0. Since 0.2.1, `map --key <col>`
    adds the key column first, under its own name. `study map` joins on `input_row` and reads either form.
  - `status` is `ok`, `unknown`, `isoform`, `ambiguous_gene` or `residue_mismatch` (ptmweave 0.2.1 and 0.3.0
    `idmap.STATUSES`; `study.mapping.STATUSES`). A row that is not `ok` is left out and listed with ptmweave's
    reason. Two entities that reach one id are an error.
  - **A new status is a contract change.** An `ids.csv` with a status not in that list is refused, in a study
    folder and next to a ptmcurve bundle alike, until PhosKinTime adds the status along with what it means for a row.
  - **Isoforms.** In one public dataset about 39 % of the sites are on non-canonical isoforms. They get `isoform`
    and drop out. ptmweave may add a status for a site carried over to the canonical sequence, such as
    `mapped_from_isoform`. Until both sides add it, it is refused as above; it is not added in 0.7.2.
- Inside the engine a site is `RESIDUE_POSITION` (`S_15`). That name is internal and not part of the contract.

## 2. Time

- Every source declares its `time_unit`: `s`, `min` or `h` (`study/convert.py` `TIME_UNITS`; spellings like `minutes`
  are accepted). No unit is assumed.
- The engine works in **minutes**. `[networkmodel.timepoints]` is always in minutes.
- A time column is named by its value in the source's unit (`0`, `0.5`, `4`, `960`). Outside a study,
  `[networkmodel] time_unit` declares the unit of the `ms` and `rna` headers.
- Under `input_strictness = "strict"`, an unset unit is an error (section 6).

## 3. Values

| `value_type` | the engine receives |
|---|---|
| `linear_fc` (also `fc`, `fold_change`) | the value |
| `log2_fc` (also `log2_ratio`) | `2 ** v` |
| `intensity` | `v / v(reference)` per series (entity, condition, replicate) |
| `log2_intensity` | `2 ** v`, then as `intensity` |

- The engine receives linear fold changes (`study/convert.py`). Every conversion is recorded in `metadata.json`
  (`study.layers.<layer>.conversion`).
- **The reference of an intensity** is the same replicate's observation at the reference time. That time comes
  from ptmcurve's `contrasts.csv` `ref_time`, else `metadata.json` `statistics.ref_time` (`null`: the series'
  earliest time), else a declared `baseline`. `series.csv` `baseline` is never used. A series without a finite,
  non-zero reference is dropped and listed. `contrasts.csv` keys its `ref_time` by `site_id`; PhosKinTime maps the
  keys to the canonical id before it looks a series up (`study/sources.py` `_reference_by_id`), and two `site_id`s of
  one id with different reference times are an error.
- **ptmcurve bundles: formats 2 and 3** (ptmcurve 0.4.0 writes 2, 0.5.0 writes 3; any other `format_version` is
  refused). The canonical id of a row comes from:

  | bundle | id from | needs |
  |---|---|---|
  | format 3 | `ptm_id` (site layer), `protein` (protein or mRNA layer; else `site_id` if it is an accession) | nothing |
  | format 2 | `ids.csv` in the bundle folder | `ptmweave map --key site_id` output (ptmweave ≥ 0.2.1) for an entity table with one row per `site_id` (`ptmcurve entities` writes it) |
  | format 2 without `ids.csv` | `site_id` | every `site_id` is a canonical id |

  - Format 2 has no readable id columns (`protein`, `residue`, `position`, `ptm`), so one of those two is needed.
  - A format 3 row with an empty id, or an `ids.csv` status other than `ok`, is left out. It is listed in the study
    record (`ids.unmapped`, with `identifiers.unresolved` from the bundle).
  - Two `site_id`s with one `ptm_id` (multiplicity variants) are an error.
  - `ids.csv` must list every `site_id` of `observations.csv` exactly once.
  - **Numbered isoforms, `ACC-1` included, are unresolved** (owner decision 2026-12-22, as ptmcurve 0.5.0): `-1`
    need not be UniProt's canonical sequence (ptmweave W-4). ptmweave 0.3.0 answers `isoform` for it, as for `ACC-2` and
    higher; 0.2.1 answered `ok`. In a site layer PhosKinTime also reads the entity from `ids.csv` `input`
    (`study/sources.py` `numbered_isoform`) and leaves such a row out with status `isoform` whichever version wrote
    the file, so format 2 with `ids.csv` reads the same rows as format 3. An `ids.csv`
    without `input` is refused for a site layer.
  - Tested on files the tools wrote (`tests/test_ptmcurve_bundle_contract.py`): a 0.4.0 format 2 bundle, a 0.5.0
    format 3 bundle (rebuilt with the released 0.5.0), and `map --key site_id` output of ptmweave 0.2.1 and 0.3.0
    (0.3.0's is byte-identical to 0.2.1's for the same input, and gives `isoform` for an `ACC-1` site). Format 2 with `ids.csv` reads the same rows,
    ids and values as format 3.
- **Raw data only.**
  - The fit reads every replicate and every condition.
  - From a ptmcurve bundle it reads `observations.csv` rows with `used = true`.
  - `series.csv` is not read, and the fit never reads `curves.csv` or `samples.csv` as data.
- **A ptmcurve curve as a kinase drive** (PhosKinTime 0.8.0, #83 T2.2; owner decision 2026-12-24; ptmcurve
  confirmed the columns on 0.5.1, format 3).
  - Opt-in: the mechanism file's `[[inputs]] id = "kinase_drive" kind = "ptmcurve"`, with `bundle`, `series =
    { <kinase> = "<site_id>" }`, optional `condition` and `draw`.
  - It reads `metadata.json` (`package`, `version`, `format_version` 3, `dataset.value_type`, `dataset.time_unit`,
    `statistics.ref_time`), `contrasts.csv` (`ref_time`, when present), `curves.csv` (`site_id`, `condition`, `time`, `mean`, `sd`, by name) and, with `draw`,
    `samples.csv` (`site_id`, `condition`, `sample`, `time`, `value`; ptmcurve writes it only with `--samples N`).
  - `mean` and `value` are on the observations' value scale: they are turned into fold changes as the
    observations are (an intensity over its value at the observations' reference time, above, else at the curve's
    first time; a sample over its own value there). `sd` is the posterior SD
    of the mean curve, not measurement noise.
  - The curve is a prescribed model input, never data. The run records it in `metadata.json` `kinase_drive_input`
    (`kind`, `role = "input"`, `observed = false`, `knots`, `values`, and `origin`: `package`, `version`,
    `format_version`, `bundle`, `sha256` per file, `series`, `condition`, `curve` (`mean` or `sample <n>`),
    `value_type`, `noise_mode` (`metadata.json` `noise.mode`, else `default`), `reference_time`, `band`, the 95 % band of the mean curve per kinase as fold changes). The bundle
    carries it in `provenance/metadata.json`.
- **Noise (opt-in, `noise = "data"`).**
  - The sd comes from an xlsx `sd` column or from ptmcurve's `noise_sd`.
  - It is carried to the fold-change scale by the first-order delta method.
  - Weights are `1/sd²`, normalised to mean 1 per layer. A row without an sd is an error.
  - The default `noise = "uniform"` ignores sd.

## 4. Study folder

A study is one folder (`phoskintime/study/`):

```
<study>/
  config.toml        # PhosKinTime's config with a [study] table
  mechanism.toml     # the mechanism file
  data.xlsx          # layer sheets (+ optional meta, conditions); and/or ptmcurve/<name>/ bundles
  network/           # a ptmweave network (optional; network = "none": a "no network" study)
  ids_input.csv, ids.csv   # written by `phoskintime study map`
```

- **Paths** are relative to the folder.
- **The study decides the input keys** of `[networkmodel]`: `kinase_net`, `tf_net`, `ms`, `rna`, `kinopt`,
  `tfopt`, `conditions`, `collectri`, `mechanism`, `time_unit`, `output_dir`, `dataset_manifest`, `noise_sd_file`.
  It also decides `[networkmodel.timepoints]`. A study config that sets one of them is an error.
- **`[study]` keys:**
  - `name`, `mechanism`, `data`, `network`;
  - `sources.<sheet or bundle>`, with `time_unit`, `value_type` and `baseline`;
  - `ptmweave` (the command);
  - `network_storage` (`copy` | `reference`) and `network_build`;
  - `kinopt`, `tfopt` and `kinopt_run_dir` (section 8).
- **Sources:**
  - Each layer has one source: an xlsx sheet or a ptmcurve bundle, chosen by `[[observables]] sheet / bundle /
    where`.
  - Every source declares `time_unit` and `value_type`, in the `meta` sheet, the bundle's `metadata.json` or
    `[study.sources]`. A missing or conflicting declaration is an error.
- **Commands:** `phoskintime study init | map | check | run`, or `phoskintime.study.run(path)`.

## 5. Networks

A network is the format `ptmweave-network/1`: `manifest.json`, `nodes` and `edges` (parquet or csv), read by
`study/ptmweave.py`. It is tested on a copy of ptmweave's invented `tests/fixtures/example_network/`
(`tests/fixtures/ptmweave_example_network/`), which is byte-identical in ptmweave 0.2.0, 0.2.1 and 0.3.0.

- **Edges used:**
  - `enzyme->site` edges with sign +1 to a phospho site, as kinase → site;
  - `tf->gene` edges, as TF → target, with their sign.
- **Edges reported and not used:** phosphatase edges (sign −1), edges to sites of other PTM types, `ptm<->ptm`
  edges and `protein-protein` edges.
- **Scores carry their kind.** Each edge's `source_db` must have an entry in the manifest's `sources`, with
  `score_kind` (`count`, `none`, ...) and `score_range`.
  - An edge whose source the manifest does not describe is an error, and so is a `score` column without
    `source_db`.
  - Scores are recorded per source and are never weights: every edge used has weight 1.
- **Licences.** `licences.no_redistribution = true` in the manifest requires `[study] network_storage =
  "reference"` (section 7).
- **A kinase with data** (owner decision 2026-12-22, the ecosystem definition, KinOpt's): its protein or any of its
  phosphosites is measured (`kinase_has_data = "protein_or_sites"`, the default; `"protein"` is the former rule,
  kept by the runs made before it).
  - A kinase with phosphosite data only is driven by KinOpt's β-weighted mean of its own measured sites, the rule of
    the `kinopt_activity` input (T1): (Σ_s β_s·x_s(t)) / Σ_s β_s, with the site β of the KinOpt result (bundle
    `regulator_weights` or workbook "Beta Values"), whatever the mechanism's `kinase_drive`.
  - **The gap:** without KinOpt's β for any of its measured sites (no KinOpt result, or none for that kinase) such a
    kinase has no drive. It is dropped with the reason "phosphosite data only; no drive", listed apart from the
    kinases without any data (`regulators.kinases_without_data.kinases_sites_only`).
- **A kinase without data** loses its edges by default (`kinase_data_fallback = "drop"`). A kinase is kept when it
  has data (above), a declared `[[inputs]] kinase_drive`, or KinOpt activity.
  - The dropped edges are listed in `kinases_dropped_edges.csv`, each with its reason.
  - A site that loses all its kinases takes the basal rate `k_basal`.
  - `"error"` stops the run instead.
- **A KinOpt run bundle must fit the same kinase edges** (owner decision 2026-12-22). KinOpt's bundle (contract 1.1,
  KinOpt be8c749) records `kinase_data.dropped_edges` [{source_id, target_id}] in study ids. On the sites KinOpt
  fitted (its `edge_weights`, with the sites of its dropped edges), the kinase edges the run drops must be KinOpt's.
  - A difference is an error that lists the edges ([protein, psite, kinase]) dropped by only one side;
    `allow_network_mismatch = true` (the study's override) uses the bundle anyway, recorded in `metadata.json`
    `inputs_report.kinopt_kinase_fallback` (status `mismatch_allowed`) and the bundle warning
    `kinase_fallback_mismatch_allowed`.
  - An edge the run drops for "phosphosite data only; no drive" is an expected difference: reported
    (`expected`, warning `kinase_edges_sites_only`), not refused.
  - A bundle without `kinase_data` is not compared (warning `kinase_fallback_not_compared`); a workbook is not
    compared.
  - **A kinase with a declared `[[inputs]] kinase_drive`** keeps its edges here; KinOpt, without a series for it,
    drops them. Its edges are exempt from the comparison (no override needed); the kinases KinOpt dropped are listed
    as "declared drive; not in KinOpt" (`inputs_report.kinopt_kinase_fallback.declared_drive`, warning
    `kinase_edges_declared_drive`).
- **KinOpt's α of a site with such a kinase** (owner decision 2026-12-22) leave it out, so they are not used as they
  are: every edge of a site KinOpt fitted without a declared-drive kinase of that site takes PhosKinTime's default
  weight, α = 1.0, as without a KinOpt result (no per-site rescaling: a site's rate is Σ α·K). The sites and kinases
  are listed in `metadata.json` `inputs_report.declared_drive_sites` (`kinases`, `sites`, `weights`), the run log and
  the bundle warning `declared_drive_sites`. The other sites of those kinases, which KinOpt did not fit at all, are
  listed there too (`not_fitted`, warning `declared_drive_sites_not_fitted`). `use_kinopt_weights_with_declared_drives = true` keeps KinOpt's α
  (recorded there as `weights = "kinopt"`). This holds for a KinOpt workbook as for a bundle.
- **A TF without data** loses its edges by default (`data_drive_fallback = "drop"`, V29).
- **A declared TF drive** (decided by the owner 2026-12-24; TFOpt#31, the TF twin of KinOpt #22 step 1; in
  PhosKinTime after 0.8.0). A TF without data has no curve to drive it, so it loses its edges in both tools by default.
  `[[inputs]] id = "tf_drive"` in the study's mechanism file gives it one.
  - **The input.** `per = "tf"`; kinds `expr`, `table`, `pchip` and `ptmcurve`, evaluated as for `kinase_drive`. Its
    scope is `tfs = [...]`, else the keys of a `values` (or ptmcurve `series`) table, else every TF without data. No
    `gain` and no `kinases`. Every value is above 0 (a fold change): at the knots, or for `expr` on its `grid`.
  - **The scale.** There is no gain on it. The curve is divided by its own value at the run's reference time, so it is
    1 there. The reference time is `[networkmodel] stimulus_time` when set, else the first time of the run's grids.
    A value at or below 0 there is refused. TFOpt scales its series X the same way, so the two tools fit one series.
  - **Which TFs.** A TF that the input covers and that has no data of `tf_data_drive_measurement` keeps its edges.
    Its activity in the TF input is the curve: the SBML species `TFD_<tf>` with the input's formula, named "TF
    declared drive <tf>". It is exclusive. A TF the input names is refused if it has that data, or if it is a protein
    with phosphosites in the kinase network (a modelled protein), or if it is not a TF of the network. Without `tfs`
    or a table, a TF with data keeps its data drive, with no warning. `tf_data_drive_site` (#85) applies to TFs
    with phospho data only, so the two never overlap.
  - **Conditions.** Every experimental condition reads the same curve (no condition key).
  - **The record.** `metadata.json` `regulators.declared_drive`: `tfs` (TF -> `measurement`, `value_at_reference`),
    `reference_time`, and `input` (the input as the file declares it, with `value_at_reference`). A run bundle marks
    the TF's protein rows `role = "prescribed"`.
  - **TFOpt** uses it as the series X of a TF without data. X is scaled to 1 at the reference time, and refused if it
    is 0 there. Its β is 1, with `beta_status = "declared_drive"`, and its edges leave `tf_data.dropped_edges`. The
    record is a `declared_drives` entry in `tf_data` (contract 1.3, additive). The TF-edge comparison with a TFOpt
    bundle (#107, below) then matches on those edges.
- **A TFOpt run bundle must fit the same TF edges** (issue #107, owner decision 2026-12-22). On the targets in the
  bundle's `edge_weights` (contract 1.1: `source_id`, `target_id`), the network's TF edges TFOpt did not fit are the
  ones it left out; they must be the TF edges the run drops on those targets.
  - A difference is an error that lists the edges ([tf, target]) left out by only one side;
    `allow_network_mismatch = true` uses the bundle anyway, recorded in `metadata.json` `inputs_report.tfopt_tf_edges`
    (status `mismatch_allowed`, `only_tfopt`, `only_phoskintime`) and the bundle warning `tf_edges_mismatch_allowed`.
  - Not compared: a target TFOpt did not fit, an edge whose target the run does not model ("target not in the
    model"), an edge both leave out, a TFOpt workbook, and the rebuild of a finished run.
  - The usual case: a TF with protein or phosphosite data only, which TFOpt fits (TFOpt 0.3.2 fits site-only TFs by
    default) and the run drops by default (its TF drive is the mRNA, `tf_data_drive_measurement = "mrna"`).
  - A TF without a TF-level β row (TFOpt 0.3.2's site-only TFs) that the run keeps takes β = 1.0 (KNOWN_ISSUES V77).

## 6. Strictness

`input_strictness` (`phoskintime/networkmodel/data/dataset.py`, the rules of `DATA_SCHEMA.md`):

- **`strict`** (the default): a rule of level error stops the run.
- **`lenient`**: the rows an error-level rule names are dropped and counted.
- **`legacy`**: count only. It is refused for a new run; runs made with v0.7.1 or earlier rebuild with it.

Every finding goes to `inputs/validation_report.json`. In a study, the study's own checks are always errors:
declarations, ids, sources and the network's `score_kind`.

## 7. Run bundle 1.7

The bundle (`phoskintime bundle create | verify | inspect`) is described by its schema, published in
`contracts/phoskintime/1.7/` (`manifest.schema.json`, `tables.json`) by `pixi run build-contract`. Every file is
listed with its sha256.

A run of a study adds:

- **`provenance/study/`**: the folder as the run read it (`folder/`), the engine's inputs (`inputs/`), the run
  config and `study.json` (the study's record, with the sha256 of every file of the folder);
- **manifest `study`**: `name`, `label` (`"network"` / `"no network"`), `mechanism`, `data`, `network`,
  `files_sha256`, and `network_storage = "reference"` when the network is stored by reference;
- **manifest `removed_parameters`** (any run, written only when not empty): groups with no structural effect,
  for example `c_k` without kinases or `tf_scale` without TF edges, each with `reason`, `estimated = false` and
  its held `value`.

**A network by reference.** The bundle holds the network folder's `manifest.json` and `network_reference.json`, at
`provenance/study/folder/<network folder>/` (the study names the folder, usually `network/`), not the network's
tables. The engine's edge inputs (`kinase_net.csv`, `tf_net.csv`, `tf_signs.csv`) are not copied either, neither under
`provenance/study/inputs/` nor under `provenance/inputs/`: the manifest's `inputs` lists them with their sha256 and
`copied: false`, with the warning `input_by_reference`. `network_reference.json` has the format `phoskintime-network-reference/1` and records:

- `files_sha256`, the sha256 of every network file;
- `build`, the command that builds the network;
- `ptmweave_version`, `input` and `licences`.

The engine's copies of the edges (`inputs/kinase_net.csv`, `tf_net.csv`, `tf_signs.csv`) are left out too. Their
sha256 stay in `study.json`. `study run --rebuild-network` runs the recorded command and refuses files that differ
from the reference. Without the flag, the command is never run.

**Schema 1.7** (owner decision 2026-12-22) describes these fields and `latent_tfs` (V71). It has 1.6's tables.
PhosKinTime writes 1.7 for a run whose manifest has one of them, and 1.6 or older otherwise. It reads 1.0 to 1.7.
Development builds of 0.7.2 wrote `study` and `removed_parameters` under 1.6, which allows them (the manifest's
top level is open) without describing them.

- **manifest `latent_tfs`** (only with `data_drive_fallback = "latent"`): `label` ("unobserved (latent)"),
  `max_knots`, `smoothness`, `knot_bounds`, `shared_across_conditions`, `conditions`, per TF `targets` and `knots`,
  and the outputs' `files`, `bands` and per-knot `identifiability`.

## 8. KinOpt and TFOpt

The interface is the result-workbook file contract in `phoskintime/common/external_results.py` (the External tools
page). A study names the workbooks or run bundles in `[study] kinopt`, `tfopt` and `kinopt_run_dir`; they are
optional and must lie in the folder. The run config receives them as `[networkmodel] kinopt` / `tfopt` /
`kinopt_run_dir`.

**A result fitted on another network is refused** (owner decision 2026-12-22, `phoskintime/study/tool_network.py`).
A study with a network compares each KinOpt/TFOpt result with it, in `study check` and `study run`:

- **The tools' record** (KinOpt a80b965, TFOpt 00ef0ae; their bundle contract 1.1): `network_provenance.edges_sha256`
  is the sha256 of the bytes of the edge table the tool read, and `network_provenance.edges_file` its name:
  `edges.parquet` if the network folder has it, else `edges.csv`. A result workbook carries the same as
  `network_edges_sha256` (and `network_edges_file`) in its "Metadata" sheet.
- **The study's side** is the sha256 of the same file of its network folder. For a network stored by reference it is
  the sha256 recorded in `network_reference.json` `files_sha256` (the folder's files must match it, section 7).
  Without `edges_file`, the tools' rule picks the file: `edges.parquet` if the study's network has it, else
  `edges.csv`.
- `input.sha256` is not compared: it covers only the entity list the network was built from.
- **A mismatch is an error** that names the tool, the file and both sha256s. `[study] allow_network_mismatch = true`
  (or `study run --allow-network-mismatch`) uses the result anyway; it is recorded in `study.json` `tool_networks`
  (status `mismatch_allowed`, the run's `metadata.json` `study`), the run log, and the bundle's warnings
  (`network_mismatch_allowed`).
- A result that records no `edges_sha256` (bundle contract 1.0, an older workbook) cannot be compared. It is used, with
  the warning `network_not_compared`. A study without a network has nothing to compare.
- **A changed bundle is refused.** Before the record is read, every member the bundle's `manifest.json` `files` lists
  must be in the zip with that sha256. A file under `provenance/network/` that the list leaves out is refused, and so
  is an enclosed copy of `edges_file` whose sha256 is not `edges_sha256`. A run reads the weight tables the same way
  (`read_external_bundle`); this covers the members it does not read, the enclosed network among them.
