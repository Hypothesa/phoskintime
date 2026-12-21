# N37 proposals: named time columns in phoskintime-models, KinOpt and TFOpt

> **Owner decision (2026-12-21, N37).** PhosKinTime reads the time columns of the MS and RNA files by name: each
> header is the time itself (`0`, `0.5`, `4`, `960`) in the unit of `time_unit` (default `min`). Columns named `x1`,
> `x2`, ... are refused with the command that converts the file (`phoskintime convert-times`). This page proposes
> the matching change for the tools that write or read the same files. It changes none of those repositories.

What PhosKinTime does now (for the proposals below to match it):

- A time column is a header that reads as a finite number. It is converted from `time_unit` (`min`, `h` or `s`) to
  minutes and must equal a point of its layer's grid (`[networkmodel.timepoints]`, minutes; relative tolerance
  1e-9). A grid time without a column has no data (a warning); a column off the grid, two columns of one time, or
  under `fc_start` no column for the grid's first time, are errors.
- Headers are written by `phoskintime.networkmodel.data.time_columns.format_time`: an integer without a decimal
  point (`4`), otherwise the shortest text that reads back as the same float (`0.5`, `0.75`).
- `phoskintime prep` writes `input1.csv` and `input3.csv` this way (`0, 0.5, ..., 960` and `4, 8, ..., 960`), and
  `input1_wstd.csv` names its standard deviations `<time>_std`.
- `phoskintime convert-times old.csv --times 0,0.5,... --out new.csv` (or `--grid protein --conf config.toml`)
  renames `x<i>` (and `x<i>_<suffix>`) to the i-th time and copies every value as written.

## phoskintime-models

There is no checkout of phoskintime-models next to this repository, so this section rests on what PhosKinTime
knows of it: its fetch writes the input tables of a registered model with time columns `x1`, `x2`, ... (the layout
up to PhosKinTime v0.7.2), and it uses PhosKinTime through `phoskintime.networkmodel.run.api` (Library page, "What
phoskintime-models needs").

Proposal:

1. **Write named time columns.** The fetch writes each MS and RNA table with one column per time, named by
   `format_time` of the time (import it from `phoskintime.networkmodel.data.time_columns`, so both write the same
   text), and writes `time_unit` (`"min"` unless the source gives another unit) into the project's config.toml
   next to `ms` and `rna`. The time list comes from the model's record (its grid), not from the column order.
2. **Write relative paths.** The project's config.toml names its inputs relative to its own folder (`data/ms.csv`,
   `output_dir = "results"`): since N37 PhosKinTime resolves relative paths against the config file's folder, so a
   fetched project can be moved or shared as one folder.
3. **Version it.** Bump the registry's file-format version (a major step: older PhosKinTime versions cannot read
   the new tables, newer ones refuse the old) and record in each model's record the PhosKinTime version range it
   is for: named columns need the PhosKinTime release after v0.7.2; `x1..` columns need v0.7.2 or earlier.
4. **Migrate the registry once.** For each stored table, run `phoskintime convert-times <table> --times <the
   model's grid> --out <table>` (or `convert_file` from the library) and compare the converted file's tables with
   the old ones (`load_data` of the old file with `input_strictness = "legacy"`, the rebuild-only value, equals
   that of the new; tests/test_time_columns.py does the same check).
5. **Pin `input_strictness`.** A fetched project should not set `input_strictness = "legacy"` (refused by new
   runs); leave it unset (`strict`, the default) or set `lenient`.

## KinOpt and TFOpt

Both read the same `input1.csv` (and TFOpt `input3.csv`) that `phoskintime prep` writes, and both still use the
positional layout (checked read-only on KinOpt e8d3606 and TFOpt b805e8e, the local checkouts in `../KinOpt` and
`../TFOpt`).

### What they read

KinOpt requires the fourteen headers `x1`..`x14` in input1:

- `kinopt/api.py:38` `TIME_COLUMNS = [f"x{i}" for i in range(1, 15)]`, and `kinopt/api.py:258`
  `need1, need2 = ["GeneID", "Psite"] + TIME_COLUMNS, ...` (the input check refuses a file without them).
- `kinopt/local/utils/iodata.py:69` `time_series_cols = [f'x{i}' for i in range(1, 15)]` (scaling of input1).
- `kinopt/local/optcon/construct.py:42` and `:92` `time = [f'x{i}' for i in range(1, 15)]` (the observed series).
- `kinopt/analysis/readout.py:16` `TIME_COLUMNS = [f"x{i}" for i in range(1, 15)]`.
- Its own preprocessing writes them: `processing/cleanup.py:147` `new_names = {i: f'x{i + 1}' for i in range(14)}`.
- The time of each column comes from position: `config.toml:41` `time_points = [0.0, 0.5, ..., 960.0]`.

TFOpt takes every non-identifier column by position and checks only the count:

- `tfopt/local/utils/iodata.py:54` `time_cols = [col for col in df.columns if col != "GeneID"]` (input3).
- `tfopt/processing/tfseries.py:115` `ms_cols = [c for c in raw.columns if c not in ('GeneID', 'Psite')]` and
  `:116` `if len(ms_cols) != len(ms): raise ValueError(...)` (input1), `:119`-`:121` the same for input3.
- `tfopt/processing/cleanup.py:8` `columns=[c for c in frame.columns if c not in metadata]` (`validate_timeseries`).
- The times come from the config: `config.toml:12` `time_points = [4,8,15,30,60,120,240,480,960]` and `:14`
  `ms_time_points = [0.0,0.5,...,960.0]`.

So with the files `phoskintime prep` now writes, **KinOpt stops** (its input check finds no `x1`..`x14`) and
**TFOpt goes on** (it reads the named columns by position, which is right only while they are in time order and
match its configured grids). Their result workbooks ("Estimated", "Observed", "Residuals" with `x1..` columns:
`kinopt/local/exporter/sheetutils.py:105`, `tfopt/local/exporter/sheetutils.py:62`-`:70`) are their own output;
PhosKinTime reads only "Alpha Values" and "Beta Values" from them (`phoskintime/common/external_results.py`), so
the workbooks need no change for PhosKinTime.

### Proposal (one change in each tool, same rule as PhosKinTime)

1. **Read time columns by name.** Replace the positional lists with one function that returns {column: time} for a
   table: a header that reads as a finite number is a time (in `time_unit`, default minutes); each must be a point
   of the tool's configured grid (`time_points`, `ms_time_points`); the columns are taken in the order of the grid.
   KinOpt: `api.py:38`/`:258`, `iodata.py:69`, `construct.py:42`/`:92`, `readout.py:16`. TFOpt: `iodata.py:54`,
   `tfseries.py:115`-`:121`, `cleanup.py:8`. The function can be a copy of
   `phoskintime/networkmodel/data/time_columns.py:time_columns` (KinOpt and TFOpt must not import PhosKinTime,
   and PhosKinTime does not import them: CLAUDE.md hard rule 3).
2. **Keep the positional layout for one version, with a warning.** A file with `x1..` columns is read as now and
   logs that the next major version refuses it and how to convert it (`phoskintime convert-times`, or a copy of
   `convert_file` in the tool). Then refuse it, as PhosKinTime does.
3. **Write named columns in their own preprocessing** (KinOpt `processing/cleanup.py:147`), from the configured
   grid, with `format_time`'s rule, so the three tools write byte-identical headers.
4. **Version.** A minor version that reads both layouts, then a major version that reads only named columns;
   record the input layout in the run bundle's manifest (e.g. `input_layout = "named_times/1"`), so a PhosKinTime
   run that reads their workbooks can tell which inputs they were fitted on.
5. **Until then**, a KinOpt user on the files of the new `phoskintime prep` converts back with a one-line rename
   (`x<i>` = the i-th header) or runs KinOpt's own preprocessing; this is a temporary incompatibility to be listed
   on the External tools page while it lasts.
