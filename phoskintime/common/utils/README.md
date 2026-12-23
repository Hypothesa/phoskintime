# Utils

Helpers in `phoskintime/common/utils/`.

### `display.py`
- `format_duration(seconds)`: human-readable durations for the log formatter (`phoskintime/config/logconf.py`).
- `markdown_table(data, columns=None, *, digits=4, max_rows=20, index=None, na="", raw=())`: a DataFrame, Series or
  list of rows as one Markdown table: numbers rounded to `digits` significant digits, the `columns` asked for, at
  most `max_rows` rows with the note "showing N of M rows", cells escaped (`raw` columns written as they are).
- `show_table(...)`: the same as an IPython `Markdown` object. Every table of the tutorial notebooks is shown with it
  (`tests/test_notebook_tables.py`); the tutorials overview and the A–Z page are written with `markdown_table`.

### `tables.py`
- **Purpose**: Generates hierarchical tables for alpha and beta values of a KinOpt result workbook and saves them in
  LaTeX and CSV formats (`pixi run python -m phoskintime.common.utils.tables <kinopt_results.xlsx> [--outdir <dir>]`; default
  output: `results` in the working directory).
- **Key Features**:
  - Processes alpha and beta values from Excel files.
  - Creates hierarchical tables with multi-index columns for easy comparison.
  - Saves tables as LaTeX and CSV files for further analysis.
  - Generates a master LaTeX file to include all individual tables.

The protwise report and LaTeX helpers (`display.py` report functions, `latexit.py`) were removed with protwise in
v0.7.0.
