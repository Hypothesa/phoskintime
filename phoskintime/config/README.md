# Config Module

The **config** package holds the command line and the logging setup.

- **`cli.py`**: the `phoskintime` command line (typer): `prep` (preprocessing, `phoskintime.processing.cleanup`), `networkmodel`
  (`phoskintime.networkmodel.run.runner`) and `clean` (caches and build artifacts). Run it as `pixi run phoskintime <command>`.
- **`logconf.py`**: logging. `setup_logger` returns a logger with a coloured console handler and a rotating file
  handler; the file handler writes only once a run has named its output folder (`redirect_file_logs`), or into
  `$PHOSKINTIME_LOG_DIR` when that is set, so importing a module writes no file. `constants.py` and its `[paths]`
  table (`data_dir`, the `data/` and `results/` folders of the checkout) were removed in v0.7.4.

The network model's own settings are read from `[networkmodel]` by `phoskintime/networkmodel/run/config.py` and `phoskintime/config_loader.py`.
The protwise configuration (`config.py`, the `[ode]` constants, `helpers/`) was removed with protwise in v0.7.0.
