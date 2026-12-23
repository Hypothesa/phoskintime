# External tools: KinOpt and TFOpt

KinOpt and TFOpt are standalone tools. PhosKinTime does not import, install or vendor
them. It only reads their **result workbooks** (Excel files) and their **run bundles**
(`*.kinopt.zip`, `*.tfopt.zip`), checks them against the file contract on this page, and
records where they came from.

| Tool | Repository | Status |
|---|---|---|
| [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)) | <https://github.com/bibymaths/KinOpt>, [docs](https://bibymaths.github.io/KinOpt/) | Use 0.11.0 or later. |
| [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)) | <https://github.com/bibymaths/TFOpt>, [docs](https://bibymaths.github.io/TFOpt/) | Use 0.2.0 or later. |

The `kinopt/` and `tfopt/` code was last included in PhosKinTime at commit `6eb04fa`.
Use the tools' own repositories for current code; `git show 6eb04fa:kinopt/...` shows the
last copy that lived here.

This page describes only the file interface. It does not describe the tools' equations or
what their parameters mean; see each tool's own documentation for that. Known issues that
apply to KinOpt/TFOpt are listed in `KNOWN_ISSUES.md` in the repository root, under
"Applies to KinOpt/TFOpt".

## The time-series inputs they share (N37)

KinOpt reads the MS table and TFOpt the RNA table of a run (the files `ms` and `rna`). After
v0.7.2 PhosKinTime names each time column by its time (`0`, `0.5`, ... `960`) instead of `x1`, `x2`, ...
([Configuration reference: time columns](configuration.md#time-columns-of-the-ms-and-rna-files)). Checked read-only
on KinOpt `e8d3606` and TFOpt `b805e8e`: KinOpt selects the columns `x1`..`x14` by name and stops on the new files;
TFOpt reads its time columns by position and keeps working. Until KinOpt reads named columns, give it a positional
copy of the file. The proposals for both tools (and for phoskintime-models) are in
[N37 proposals](decisions/N37_proposals.md). The `x` columns of their `Estimated` sheets (below) are unchanged: they
are result columns, read by `phoskintime analyze similarity` only.

## File contract

The contract is defined in `phoskintime/common/external_results.py` (`KINOPT` and `TFOPT`). It lists
only what PhosKinTime actually reads.

### KinOpt: `kinopt_results.xlsx`

| Sheet | Required columns | Read by | Used for |
|---|---|---|---|
| `Alpha Values` | `Gene`, `Psite`, `Kinase`, `Alpha` | `phoskintime/networkmodel/data/io.py` | Kinase→site edge weights (merged on Gene/Psite/Kinase). |
| `Beta Values` | `Kinase`, `Psite`, `Beta` | `phoskintime/networkmodel/data/io.py` | Kinase priors. Rows with an empty `Psite` are the kinase-level values. |
| `Estimated` | `Gene`, `Psite` (+ time columns `x1`..`x14`) | `phoskintime analyze similarity` (`phoskintime/networkmodel/analysis/curve_similarity.py`) | Fitted phosphosite time courses, compared with `Observed` (not a model input). |

### TFOpt: `tfopt_results.xlsx`

| Sheet | Required columns | Read by | Used for |
|---|---|---|---|
| `Alpha Values` | `mRNA`, `TF`, `Value` | `phoskintime/networkmodel/data/io.py` | TF→target edge weights (merged on mRNA/TF). |
| `Beta Values` | `TF`, `PSite`, `Value` | `phoskintime/networkmodel/data/io.py` | TF priors. Rows with an empty `PSite` are the TF-level values. |
| `Estimated` | `mRNA` (+ time columns `x1`..`x9`) | `phoskintime analyze similarity` | Fitted mRNA time courses, compared with `Observed` (not a model input). |

Notes:

- Each consumer checks only the sheets it reads. networkmodel checks `Alpha Values` and
  `Beta Values`. Since v0.7.0 (protwise removed) no model stage reads `Estimated`.
- Extra sheets and extra columns are allowed. KinOpt and TFOpt usually also write sheets
  such as `Observed` and `Residuals`; the contract ignores them.
- Column names are case-sensitive. Note `Psite` (KinOpt) versus `PSite` (TFOpt).
- TFOpt 0.2.0 adds a `Source` column to `Beta Values` (`protein`, `mrna` or `site`: the series a β row weighs). It is
  optional. The TF-level β is still the row with an empty `PSite`; networkmodel counts the `Source` of those rows in
  `metadata.json` `inputs_report.tfopt.tf_level_beta_source`.
- KinOpt 0.11.0 and TFOpt 0.2.0 also write `KKT`, `KKT Multipliers` and `Prediction Check` sheets; they are not part of
  the contract. The summary sheet (`Summary` in KinOpt, `Optimization Results` in TFOpt) is read for provenance only.
- In the KinOpt workbook, α is the contribution of a kinase to a protein's phosphosite (it sums to 1 per site). β is
  the contribution of the kinase's own protein level and phosphosites to the kinase itself (it sums to 1 per kinase
  and is signed). TFOpt is analogous: α is a TF's contribution to a target mRNA, and β is the contribution of the TF's
  own level and phosphosites to the TF. networkmodel reads α and the kinase- or TF-level β (the empty-Psite rows).
  The rows of a kinase's or a TF's own phosphosites are read only when the mechanism file asks for them: KinOpt's for
  the `kinopt_activity` input and `value = "kinopt_beta"` groups, TFOpt's for `value = "tfopt_beta"` groups (#87;
  [Mechanism files](mechanisms.md)). The columns of the contract are unchanged.

### Optional `Metadata` sheet

A sheet named `Metadata` (any capitalisation) with two columns, key and value, for
example:

| key | value |
|---|---|
| `tool` | `KinOpt` |
| `version` | `…` |
| `git_commit` | `…` |

If the sheet is present, its contents are recorded in the run's provenance. Since KinOpt
has no tagged release yet, `git_commit` is the most useful entry.

### Provenance

For every workbook it reads, PhosKinTime records in the run's `metadata.json`, under
`external_results`: the tool, the role of the file, the path as given and the resolved
path, the file's SHA-256, the sheets read, the `Metadata` contents (if any) and the workbook's own summary sheet
(`summary_sheet`: method, objective, R², …). With `kinopt_alpha_source` other than `workbook` it also records the
KinOpt run folder, the sha256 of its per-start files and the starts used (`per_start`). When networkmodel runs without
a KinOpt/TFOpt file, it records the file as absent with `priors: none`. With `tf_sign_source = "network"` the
CollecTRI file is recorded the same way (tool `CollecTRI`, path, sha256).

## Run bundles (`*.kinopt.zip`, `*.tfopt.zip`)

KinOpt 0.11.0 and TFOpt 0.2.0 also publish a **run bundle**: one zip with the run's tables, arrays and provenance.
PhosKinTime reads a bundle only as data, through `phoskintime/common/external_results.py`
(`KINOPT_BUNDLE`, `TFOPT_BUNDLE`, `read_external_bundle`, `bundle_contract_for`); it still does not import, install
or run the tools. A `kinopt` / `tfopt` path that ends in `.kinopt.zip` or `.tfopt.zip` is read as a bundle, every
other path as the result workbook above.

Layout (one root folder, e.g. `run.kinopt/`):

| Member | Contents |
|---|---|
| `manifest.json` | `bundle_schema` (PhosKinTime reads major version 1), `bundle_id`, `producer` (`kinopt_version` / `tfopt_version`, `git_commit`, `doi`), `model`, `config`, `config_sha256`, `parameter_order_sha256`, `seeds`, `selected_start`, `inputs` (the input files of the run, each with its sha256), `files` (every member with its sha256, size and kind), `missing`, `skipped`, `warnings`. |
| `tables/edge_weights.parquet` | The α of the run: `protein`, `psite`, `kinase`, `alpha` (KinOpt) or `mrna`, `tf`, `alpha` (TFOpt) -- the `Alpha Values` sheet in tidy form. **Required.** |
| `tables/regulator_weights.parquet` | The β of the run: `kinase` / `tf`, `component`, `beta` (TFOpt also `source`). The regulator-level row is the one whose `component` is **null**, as the workbook's is the row with an empty `Psite`; the other rows are site-level β. **Required.** |
| `provenance/kinopt_results.xlsx`, `provenance/tfopt_results.xlsx` | The run's own result workbook, so a bundle can also be read with the workbook reader (`ExternalBundle.extract_workbook`). |
| `provenance/inputs/*.csv`, `provenance/logs/*`, `provenance/run_config.json`, `tables/*`, `arrays/`, `resim/` | Everything else the tools publish. Not part of this contract; PhosKinTime does not read it. |

Checks: the archive has one root folder with a `manifest.json` of a supported `bundle_schema`; every member that is
read is checked against the SHA-256 the manifest records for it; the two tables must have the columns above. A
failure raises `ExternalResultsError` naming the bundle and the member.

Provenance of a bundle (`metadata.json` `external_results`) adds `form: "bundle"` and, under `metadata`, the tool
version, the DOI, the `bundle_id`, the `bundle_schema`, the producer's `git_commit`, the `selected_start` and the
`parameter_order_sha256`, plus the tables read, the members verified and the `inputs` the tool's run used. The run's
own `inputs/dataset_manifest.json` records the bundle with the adapter `kinopt_bundle` / `tfopt_bundle`.

The α and β of a bundle and of the workbook it carries are the same values; `tests/test_external_bundles.py` reads
both ways and compares them (on a synthetic bundle, and on real bundles when a checkout has them).

### Per-start results (KinOpt run folder)

KinOpt's α are not uniquely determined (vertex solutions, KNOWN_ISSUES N32): different starts reach different α with
similar objectives. `kinopt_alpha_source` uses the per-start results of the KinOpt run folder instead of the
workbook's selected start: `General/multistart_params.npz` (`params`: one row per start, the `Alpha Values` rows then
the `Beta Values` rows, in workbook order; `start_id`) and `General/multistart_summary.csv` (`start_id`, `fun`,
`accepted`, `rank`). The folder must belong to the workbook: its rank-1 start must equal the workbook's α and β to
1e-12, else the run stops.

- `ensemble_mean`: the mean α and β over the accepted starts with an objective within `kinopt_ensemble_tol` (relative,
  default 0.01) of the best accepted start. Sums to 1 per site and per kinase are preserved.
- `ensemble_member`: one start (`kinopt_ensemble_member`). `phoskintime analyze kinopt-ensemble` fits every member
  and summarises how the fitted parameters and labels vary across them.

## Where the paths are configured

All in `config.toml` (the repository's: `configs/config.toml`). Relative paths are resolved against the repository root.

| Key | Tool | Read by | Default |
|---|---|---|---|
| `[networkmodel] kinopt` | KinOpt | networkmodel (priors) | `data/kinopt_results.xlsx` |
| `[networkmodel] tfopt` | TFOpt | networkmodel (priors) | `data/tfopt_results.xlsx` |

Either key may name the tool's result workbook or its run bundle (`*.kinopt.zip`, `*.tfopt.zip`); the suffix decides
which reader is used.

The same paths can be given on the command line: `--kinopt` / `--tfopt`.

What happens when a file is missing:

- **networkmodel:** the KinOpt/TFOpt files are optional. If one is not configured or does
  not exist, a WARNING is logged, all edges of that kind get alpha = 1.0, no priors are
  used, and the provenance says `priors: none`. A file that exists but breaks the contract
  is an error.

## Errors

| Error | Base class | Meaning |
|---|---|---|
| `ExternalResultsMissing` | `FileNotFoundError` | No path is configured, or the file does not exist. |
| `ExternalResultsError` | `ValueError` | The file exists but cannot be read as an Excel workbook or a run bundle, a required sheet, table or column is missing, the bundle's schema is not supported, or a bundle member does not match the SHA-256 its manifest records. The message names the file and what is wrong. |

Both messages point back to this page.

## Other places that read the workbooks

- **`phoskintime analyze kinopt-tables <kinopt_results.xlsx> [--outdir DIR]`** (`phoskintime/common/utils/tables.py`): per-site
  LaTeX/CSV tables from `Alpha Values` and `Beta Values`.
- **`phoskintime analyze counts`** (`phoskintime/networkmodel/analysis/analyze_tf_kin_counts.py`): reads `Alpha Values` and
  `Beta Values` from both workbooks (`--kinopt-xlsx`, `--tfopt-xlsx`).
- **`phoskintime analyze similarity`** (`phoskintime/networkmodel/analysis/curve_similarity.py`): reads `Observed` and
  `Estimated` from both workbooks (`--kinopt-xlsx`, `--tfopt-xlsx`). `Observed` is not part of the contract, so this
  analysis needs it in addition.

These analyses read the sheets directly with pandas; they do not go through the contract check.

## Known limitations

### How networkmodel uses the weights: vertex solutions silently delete edges (KNOWN_ISSUES N32)

KinOpt and TFOpt fit their edge weights under hard simplex constraints. Their solutions sit on vertices of the
simplex: a few edges take all the weight and the rest are exactly 0, or about 1e-17. When several regulators fit
about equally well, which one wins is close to arbitrary.

PhosKinTime uses the weights as follows (the rules of N32, owner decision 2026-12-21, are in the next section):

- **Weights used.** The kinase→site weight in W is KinOpt α. The TF→target weight is TFOpt α × β, with β looked up
  under the proxy's name for orphan TFs (KNOWN_ISSUES N31).
- **Zero edges are listed.** An edge with weight 0 stays in the network, in W and in the TF matrix, and contributes
  nothing. Every such edge is listed with its row in `metadata.json` `regulators.zero_weight_edges` (`kinase`:
  `[site, kinase, weight]`, `tf`: `[target, TF, weight]`, |w| ≤ 1e-12) and counted in the run log. λ stays 0 by
  default, so the weights are used as the tools give them.
- **Missing edges get full weight by default.** An edge that is in the network but missing from the workbook gets
  weight 1.0 (KNOWN_ISSUES N35). `missing_alpha_policy = "row_mean"` gives it the mean α of its row's covered edges,
  `"drop"` removes it; the counts are in `metadata.json` `inputs_report`.
- **Kinases and sites can be left with nothing.** A kinase whose edges are all about 0 gets a c_k with no data
  influence; it is fixed and labelled (KNOWN_ISSUES N24). A site whose edges are all about 0 has no kinase inflow; it
  is listed in `metadata.json` under `zero_influence.sites_without_kinase_inflow`, and gets a basal rate (below).
- **Negative TF weights are repressors.** A TF weight α·β is negative wherever β < 0; some TFOpt β values are
  negative. β is a share inside TFOpt's TF activity, not the mode of regulation; `tf_sign_source = "network"` takes
  the sign of each edge from CollecTRI (`is_stimulation` / `is_inhibition`) and the weight becomes sign·α·|β|
  (`"none"`: α·|β|, every edge activating). Default `"beta"` (the reading above).
- **A negative kinase weight never makes a negative phosphorylation flux** (`negative_kinase_weights`, below).

Example, B4–B7 (ABL2 subnetwork):

| site | kinase | KinOpt α | other edges of the site |
|---|---|---|---|
| ABL2_S_620 | CDK1 | 2.7e-17 | CDK2 0.330, CDK5 0.670 |
| ABL2_S_936 | CDK1 | 1.0e-16 | MAPK3 0.955, MAPK8 0.045 |
| MAPK3_T_202 | MAPK3 | 0 | none in the subnetwork |

CDK1 has no effective edge, so `c_k[CDK1]` is fixed. MAPK3_T_202 has no kinase inflow at all: in the full KinOpt
result its weight lies on DAPK3 and the MAP2Ks, which are not in the subnetwork. On the TF side, TP53 → ABL2 has
α = 3.5e-17. Details and counts: KNOWN_ISSUES N32.

### Recommended: the KinOpt ensemble mean

The weights of one KinOpt start are a vertex of the simplex. Their mean over the starts that fit about equally well
is not: **set `kinopt_alpha_source = "ensemble_mean"`** with `kinopt_run_dir` (the KinOpt run folder) and leave
`kinopt_ensemble_tol` at 0.01 ([Per-start results](#per-start-results-kinopt-run-folder)). The default stays
`"workbook"` (the selected start), so a run without the run folder works as before.

### Negative kinase weights (`negative_kinase_weights`)

A kinase weight α < 0 would make the site's inflow S = Σ w·c_k·K negative, a negative phosphorylation flux. Never:

- `"drop"` (default): the edge is removed before the matrices are built, and listed in `metadata.json`
  `regulators.negative_kinase_weights.edges` (`[site, kinase, α]`). A site whose every edge is negative keeps its
  edges at weight 0 (`kept_at_zero`), so it stays in the model as a site without kinase inflow (below). A weight
  between −1e-12 and 0 is a zero edge and is set to 0.
- `"inhibit"`: the edge is kept as an inhibitor. Its contribution goes to Σ₋ and divides the site's drive, as in
  example T2 (`models/examples/saturating_drive.toml`): S = Σ₊ w·K / (1 + Σ₋ |w|·K) ≥ 0. The run needs a mechanism
  whose S has that form (a `site_kinases[w < 0]` term, no sum over all edges); a shipped file is refused with that
  message.
- `"keep"`: the former behaviour (the negative weight subtracts from S). Runs made before the option rebuild with it.

No α is negative in the current KinOpt files (α ∈ [0, 1]); the rule is for other inputs.

### Sites without kinase weight (`sites_without_kinase`)

A site whose kinase weights are all zero (|α| ≤ 1e-12, e.g. MAPK3_T_202 on the ABL2 subnetwork) has no inflow:

- `"basal"` (default): the site gets a fitted basal rate of an unknown kinase, `k_basal[<site>]` (SBML `kb_<site>`),
  added to its inflow: S = (the mechanism's S) + k_basal. The group is declared in the mechanism file (the four
  shipped files: per site, `where = "no_kinase"`, tag `basal_inflow`, bounds `[k_min_phospho, k_max_phospho]`,
  lognormal prior centred at 0.1 with width 2; [Mechanisms](mechanisms.md#a-files-own-parameter-groups)). Only the
  flagged sites have one, so a network without such a site has the same θ as before. The site's weights stay 0: they
  do not become uniform under a fixed λ_kin > 0. The run lists the sites in `metadata.json`
  (`regulators.sites_without_kinase`, `zero_influence.sites_with_basal_rate`), the parameter table
  (`model_spec/parameter_table.tsv`) and the PEtab problem carry `k_basal[<site>]` with its label. A mechanism file without a group
  tagged `basal_inflow` is refused when a site needs it (copy `k_basal` from `models/distributive.toml`, or choose
  `"exclude"`).
- `"exclude"`: the site's edges are removed, so the site leaves the model with its phospho observations; the sites
  and their observation rows are listed (`regulators.sites_without_kinase.observation_rows`, and
  `inputs_report.sites_without_kinase_excluded`). A protein left without sites and without TF edges leaves the model
  too.
- `"keep"`: the former behaviour (no inflow; uniform weights under λ_kin > 0). Runs made before the option rebuild
  with it.

### Weight smoothing (`weight_smoothing_kin`, `weight_smoothing_tf`)

Two options, each between 0 and 1, default 0 (unchanged): λ_kin for the kinase→site matrix W and λ_tf for the TF matrix. Per
row (a site in W, a target gene in the TF matrix), over all edges of the row including zero-weight ones:

w′ = (1 − λ)·w + λ·(row sum / number of edges in the row)

- The row sum is preserved, so c_k, tf_scale and the bounds keep their meaning.
- In the TF matrix, smoothing applies to α × β before the row normalisation. A target whose TF weights are all zero
  gets uniform weights when λ_tf > 0 (a warning each).
- In W, a site whose weights are all zero is not smoothed: it gets a basal rate or is excluded
  (`sites_without_kinase`, above). Under `sites_without_kinase = "keep"` it gets uniform weights when λ_kin > 0, as
  before.
- **Signs** (`weight_smoothing_signed`). `"groups"` (default): a negative TF weight is a repressor, and a row is
  smoothed within its two sign groups, on magnitudes: activators (w > 0) toward the activators' mean |w|, repressors
  (w < 0) toward the repressors' mean, w′_e = s_e·((1 − λ)|w_e| + λ·mean_{g(e)}|w|). Each group's sum is preserved
  and no sign flips. A zero-weight edge joins the group of its own sign: the CollecTRI sign under
  `tf_sign_source = "network"`, the sign of its TF's β under `"beta"`; without one (`"none"`, β = 0, kinase edges)
  it joins the activators. A row without a negative weight is smoothed toward its row mean, as before.
  `"exclude"` (the former default; runs made before N32 rebuild with it): a row with a negative weight is left
  unsmoothed, with a warning. `"magnitude"`: smoothed on |w| over the whole row, the target of an edge
  sign(w)·Σ|w|/n.
- **Data-driven λ** (`weight_smoothing_kin_source = "data"`, opt-in): λ per site from the spread of KinOpt's α
  across its starts (the ensemble of `ensemble_mean`: accepted starts within `kinopt_ensemble_tol` of the best, from
  `kinopt_run_dir`). For site r with edges e and starts s (w_es; w̄_e the mean over the starts; w̄_r the mean of the
  w̄_e):

    v_r = mean_e Var_s(w_es) (the noise between starts), d_r = mean_e (w̄_e − w̄_r)² (the signal between edges),
    λ_r = v_r / (v_r + d_r)

  (population variance; λ_r = 0 for a site with one edge, or when v_r + d_r = 0; only the edges the starts cover
  count). A site whose starts agree keeps its weights (λ_r ≈ 0); a site whose weight jumps between vertices from start
  to start is shrunk toward its row mean (λ_r → 1). It is the shrinkage weight of a random-effects mean. The run
  records every λ_r (`regulators.weight_smoothing.lambda_kin_rows`) and the starts used
  (`inputs_report.kinopt_starts_for_lambda`). Needs `kinopt_run_dir` and `weight_smoothing_kin = 0`; it cannot be
  combined with `weight_smoothing_estimate`. `tests/test_weights_n32.py` checks it on synthetic ensembles.
  `weight_smoothing_tf_source = "data"` is refused: TFOpt publishes no per-start results that PhosKinTime reads (the
  workbook and the run bundle carry the selected start only).
- `weight_smoothing_estimate = true` fits λ_kin and λ_tf as two parameters (one per matrix): the model uses
  W(λ) = (1 − λ)·W + λ·W₁ with W₁ the smoothing targets, at every evaluation; the configured λ (at least 1e-3) is the
  start, and every row is blended, including all-zero rows (the fixed-λ rule sets those to uniform at any λ > 0).
- When every edge of a target comes from the same model TF (as under the proxy on the ABL2 subnetwork), λ_tf changes
  nothing.
- Every run logs the number of zero-weight edges before and after, and records λ and these counts
  (`metadata.json` `regulators.weight_smoothing`).
