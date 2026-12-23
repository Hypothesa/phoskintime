# Troubleshooting

First rule: read the **last lines** of the output. Long red or coloured logs and Python tracebacks end with the actual
reason. Second rule: run `validate` before `run`.

All messages below were produced on purpose with the example projects (paths shortened).

## Setting up

| you see | cause and cure |
|---|---|
| `pixi: command not found` | open a new terminal after installing Pixi; see [Install](install.md) |
| `ModuleNotFoundError: No module named 'networkmodel'` | you used a bare `python`; use `pixi run python` from the `phoskintime` folder |
| `.../my-project is not empty` | `example` never overwrites; choose a new folder name |

## Finding files

```text
error: tf_net: file not found ('results_node_subnetworks/ABL2/ABL2_input4.csv')
error: ms: file not found ('data/input1.csv')
INVALID
```

You validated the repository's own `configs/config.toml` (it points at data that are not shipped). Give your project's file:
`--conf my-project/config.toml`.

```text
Invalid value for '--conf': file 'my-project/config.toml' does not exist.
```

The path is read from the `phoskintime` folder. Check the spelling, or give the full path.

## Input files

```text
error: the network cannot be built: kinase network .../kn_bad.csv: needs columns GeneID, Psite, Kinase; found ['geneid', 'psite', 'enzyme']
```

Rename the column.

```text
error: the network cannot be built: MS file .../ms7.csv: 1 time column(s) not on the MS time grid: ['240'] (headers in min; the grid in [networkmodel.timepoints], minutes: 0,5,15,30,60,120). ...
```

A column's time is not in `[networkmodel.timepoints]`: add the time to the grid or remove the column. Check
`time_unit` if the headers are hours or seconds. A grid time without a column is only a warning.

```text
error: the network cannot be built: MS file .../ms.csv: the time columns are named x1..x6 (by position). After v0.7.2 a time column is named by its time ... Convert the file once with: phoskintime convert-times .../ms.csv --times 0,5,15,30,60,120 --out .../ms_times.csv ...
```

A file in the layout up to v0.7.2. Run the command it names (the times are the grid the columns were read on), check
the new header, and point `ms` (or `rna`) at the new file.

```text
ValueError: input_strictness = "legacy" was removed after v0.7.2 (owner decision N37): ...
```

Delete `input_strictness = "legacy"` from `config.toml`; the default `strict` stops on an error-level input rule,
`lenient` drops and counts the rows it names.

```text
error: kinopt: KinOpt result file .../notbook.xlsx could not be read as an Excel workbook: Excel file format cannot be determined, you must specify an engine manually.. See the 'External tools' page ...
```

The file is not a real `.xlsx`. Fix it, or set `kinopt = ""`.

```text
warning: kinopt: KinOpt result file not found: ''. ... (a run uses alpha = 1.0 and no priors for these edges)
```

Not an error. Expected when you have no KinOpt results.

## Configuration

A TOML syntax error ends a long traceback with the line number:

```text
TOMLDecodeError: Invalid value (at line 368, column 12)
```

Open `config.toml` at that line. Strings need quotes, lists need brackets.

An old key from an earlier release:

```text
ValueError: [networkmodel] sets options removed in v0.7.0; delete them from the config file:
  - max_iter: the fit runs in sbmlsim (least squares on the run's PEtab problem; phoskintime.networkmodel.fit.fit_sbmlsim); its iteration limit is sbmlsim's
```

Delete the line.

```text
error: mechanism: .../combinatorial.toml: family 'combinatorial' (model code 2) is not the run's model (model code 0); name the file in the config ([networkmodel] mechanism: the file is then the model) or set [networkmodel.models] default_model = 'combinatorial'
```

The file was given with `--mechanism` and names another shipped family than the config. Name the file in the
config instead (`[networkmodel] mechanism`: the file is then the model), or set `default_model` to its family.

```text
error: the network cannot be built: [Errno 2] No such file or directory: 'mm_dephos.toml'
```

Write the mechanism path from the `phoskintime` folder, for example `mechanism = "my-project/mm_dephos.toml"`.

```text
ValueError: Posterior sampling needs observation_model = 'log_fc_gaussian' (LK-2): ... Set observation_model = 'log_fc_gaussian' with a priors file in mode 'likelihood' (priors_likelihood.toml), or [networkmodel.posterior] method = "none".
```

See [the Laplace example](results.md#optional-a-likelihood-and-an-approximate-posterior).

## Runs and outputs

```text
ModelSpecError: .../results/model_spec/spec.json exists with other content; the model specification is written once and never replaced (use a new output folder, or remove ...
```

You changed something and reran into the same folder. Set a new `output_dir`.

```text
[Bundle] Run bundle not written: .../results.pkt.zip exists; remove it or choose another --out
```

An unchanged rerun into the same folder: the old bundle is kept.

```text
error: .../ko_K2.pke.zip exists; remove it or choose another
.../petab/problem.yaml exists; use --overwrite
```

Choose a new output name.

```text
error: knockout 'EGFR': the model has no ck_EGFR; kinases: K1, K2
```

The target must be a kinase of this model.

## The fit looks bad

| check | how |
|---|---|
| Are the values linear, not log? | look at `observations_scaled/` in the run folder |
| Is the first time point a real baseline? | every series is divided by it |
| Does each kinase have a protein row? | without it its curve is flat |
| Do the site names match between network and MS table? | `validate --verbose`: `phospho_site_filter` |
| Does the weight of the edge you care about equal 0? | `network_W_global.csv` |
| Are there enough starts? | `n_starts`, `multistart_summary.csv` |
| Could the wiring or mechanism be wrong? | compare variants; see [Build the model](build_model.md) |

`[Identifiability] tf_scale = 5: at optimizer bound` and `above resolvable rate` are not crashes. They tell you that a
value is not determined; see [Read the results](results.md).

## Still stuck

Search [KNOWN_ISSUES.md](https://github.com/bibymaths/phoskintime/blob/develop/KNOWN_ISSUES.md). Then open an issue at
[github.com/bibymaths/phoskintime](https://github.com/bibymaths/phoskintime) with: the command, the last 30 lines of
output, your version (`metadata.json`), and a small synthetic example. Never attach unpublished data.
