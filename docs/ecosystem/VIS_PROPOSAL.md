# phoskintime-vis: reading bundle schema 1.3–1.7 (proposal)

**Status: done.** [phoskintime-vis 0.6.0](https://github.com/BioVisForge/phoskintime-vis/releases/tag/v0.6.0)
(2026-12-22) reads bundle schemas 1.0 to 1.7, with the contracts of PhosKinTime v0.7.2 vendored unchanged. The
proposal below is kept as it was written.

This is a proposal for [phoskintime-vis](https://github.com/bibymaths/phoskintime-vis). Nothing in that repository
has been changed. PhosKinTime 0.7.2 writes bundle schema 1.3 to 1.7. phoskintime-vis 0.5.0 vendors contracts 1.0 to
1.2. It opens a newer minor against its 1.2 contract, with the notice "newer than this viewer knows (1.2)". That
check has no view of the fields and tables below.

The published contracts are `contracts/phoskintime/<minor>/manifest.schema.json` and `tables.json`. Each minor only
adds things: a 1.2 reader still reads every 1.2 field of a 1.7 bundle unchanged.

**Proposal:** vendor contracts 1.3 to 1.7 and add the panels below. Each table lists only what that minor adds.

## 1.3

| Where | Type | Meaning | What the viewer shows |
|---|---|---|---|
| manifest `fitted` | boolean | `false` for a model built without data (`phoskintime build`): its values are given, not estimated, and the fit's tables are listed in `missing` | Badge **"Model without data: values given, not fitted"**. Hide the goodness-of-fit and residual panels instead of reporting them as missing. |
| manifest `observations` | integer | Number of trajectories rows with an observed value; 0 for a model without data | Inspector: **"Observations: n"** |
| manifest `value_provenance` | object, label → count (`fitted`, `from_tool`, `from_run`, `literature`, `estimate`, `placeholder`, `prior_draw`, `derived`) | How many parameters carry each provenance label | Inspector: **"Parameter values"**, one count per label. A `placeholder` count above 0 gets a warning. |
| table `parameter_provenance` | one row per parameter: `parameter`, `group`, `provenance` and the label's fields (`tool`, `sha256`, `sheet`, `source_run`, `source_bundle_sha256`, `source_parameter`, `reference`, `note`, `reason`, `seed`, `prior`, `draw_index`, `rule`) | Where each parameter's value comes from | A **"Provenance"** column in the parameter table, with the label's fields in a tooltip |
| manifest `model_inputs` | array of inputs (`id` `kinase_drive`, `role` `input`, `kind`, `grid`/`knots`, `value`/`values`, `per`, `extrapolate`, `source`, `doc`, `observed` false) | Prescribed forcing series from the mechanism file. These are never observations. | Draw each one as a **"prescribed input"**: a dashed line with no observation points, kept apart from the data |
| manifest `model.conservation_laws` | array of {species id → coefficient} | The model's conservation laws | Model panel: **"Conservation laws: n"**, with the list |
| manifest `model.steady_state_method` | string | How the steady states are solved | Model panel, shown as written |
| file kind `petab` | `files[].kind` | The model's PEtab problem (`problem/petab_v1`, `problem/petab_v2`) | List under **"Files: PEtab problem"**. Do not decode it. |

## 1.4

| Where | Type | Meaning | What the viewer shows |
|---|---|---|---|
| manifest `forms` | object: `sets` (`singletons`, `prefixes`, `subsets`, `generated`), `count`, `id_scheme` | The model's form set. It is absent for a shipped set, whose ids name the forms. | Model panel: **"Forms: <sets>, <count>"** |
| table `forms` | `workflow`, `protein`, `form`, `code`, `digit`, `name`, `position`, `site`, `ptm`, `state` | One row per generated form and site, with the site's state in that form | A **"Forms"** table per protein. Label species `F_<gene>_<code>` by `name`, not by code. |
| manifest `state_patterns` | integer | Number of distinct State series | Inspector: **"State series: n"** |
| column `state_pattern` in `trajectories`, `trajectories_dense`, `state_index` | string, nullable | The pattern of a State series; null means the site marginal | Group the series by pattern. A legend entry **"State <pattern>"** sits next to the site marginal, never merged into it. |

## 1.5

| Where | Type | Meaning | What the viewer shows |
|---|---|---|---|
| column `condition` in `kinase_activity` and `steady_state` | string, nullable (manifest `conditions[].id`) | Each condition has its own kinase drive and steady state. Null for a run with one implicit condition. | Use the condition picker the viewer already has for trajectories (1.2): one condition at a time, never pooled |

## 1.6

| Where | Type | Meaning | What the viewer shows |
|---|---|---|---|
| manifest `initial_state.policy` = `per_layer` | new enum value | Each data layer starts from its own reference (N18) | Model panel: **"Initial state: per layer"** |

## 1.7

1.7 has 1.6's tables. It describes the manifest fields below, which PhosKinTime writes when they apply (and then
writes 1.7). Development builds of 0.7.2 wrote `study` and `removed_parameters` under 1.6, which allows them; a
viewer that reads them as optional fields reads both.

| Where | Type | Meaning | What the viewer shows |
|---|---|---|---|
| manifest `study` | object: `name`, `label` (`network` / `no network`), `mechanism`, `data`, `network`, `files_sha256` | The run read a study folder. The folder's files are under `provenance/study/`. | Header: **"Study: <name> (<label>)"**; Files: the study folder with its sha256s |
| manifest `study.network_storage` = `reference` | string | The network is stored by reference. The bundle holds no edge tables and no `inputs/kinase_net.csv`, `tf_net.csv` or `tf_signs.csv`. `provenance/study/folder/<network folder>/network_reference.json` (find it by name under `provenance/study/`) says how to rebuild it. | Network panel: **"Network stored by reference: not in this bundle"**, with the reference's build command. Show this instead of an empty network or a missing-file error. |
| manifest `removed_parameters` | object, group → {`reason`, `estimated` false, `value`} | Parameter groups with no structural effect in this network (V73), not estimated | Parameter panel: **"Removed (no effect): <group> — <reason>"**. Keep them out of the fitted counts. |
| manifest `latent_tfs` | object: `label`, `max_knots`, `smoothness`, `knot_bounds`, `shared_across_conditions`, `conditions`, `tfs` (per TF `targets`, `knots`), `files`, `bands`, `identifiability` | TFs without data whose activity is a fitted curve (V71). Their curves and bands are in the run's `latent_tfs/curves.csv` and `knots.csv` (not bundle tables). | Label each such TF **"unobserved (latent)"** wherever it appears. Network panel: a distinct glyph or style for it, and its targets listed as what informs it. |

## Rules for any minor

1. **A newer minor than the viewer knows:** open it with the newest contract the viewer has. Ignore unknown fields
   and tables. Show this warning in the header, not only in the inspector:

   > This bundle uses schema `<bundle minor>`; this viewer knows up to `<newest known>`. It is shown with the
   > `<newest known>` contract: fields added after `<newest known>` are not shown.

2. **A newer major** (2.x): refuse it, with the message

   > This bundle uses schema `<bundle schema>`, a major version this viewer cannot read. Update phoskintime-vis.

3. **An older minor:** read it with its own contract, as the viewer does now.
4. **A field that is absent** means its feature is not used. It is not an error, and the panel is hidden.
