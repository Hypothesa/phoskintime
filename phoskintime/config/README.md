# Config Module

The **config** package holds the command line, the project paths and the logging setup.

- **`cli.py`**: the `phoskintime` command line (typer): `prep` (preprocessing, `phoskintime.processing.cleanup`), `networkmodel`
  (`phoskintime.networkmodel.run.runner`) and `clean` (caches and build artifacts). Run it as `pixi run phoskintime <command>`.
- **`constants.py`**: project paths from the `[paths]` table of `config.toml`: `DATA_DIR`, `RESULTS_DIR`, `LOGS_DIR`,
  `LOG_DIR` (default folder of `setup_logger`) and `OUT_DIR` (default output of the stand-alone table tool).
- **`logconf.py`**: logging. `setup_logger` returns a logger with a coloured console handler and a rotating file
  handler (in `LOG_DIR` unless redirected); `redirect_file_logs` moves the file logs of a run into its output
  directory.

The network model's own settings are read from `[networkmodel]` by `phoskintime/networkmodel/run/config.py` and `phoskintime/config_loader.py`.
The protwise configuration (`config.py`, the `[ode]` constants, `helpers/`) was removed with protwise in v0.7.0.
