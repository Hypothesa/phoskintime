"""Project paths from the `[paths]` table of config.toml (shared by logging and the stand-alone table tool).

The protwise ODE pipeline and its `[ode]` configuration were removed in v0.7.0; this module keeps only the paths.
The network model reads its own settings from `[networkmodel]` (phoskintime/networkmodel/run/config.py, phoskintime/config_loader.py).

Constants (paths relative to the config's root): ``DATA_DIR`` (``[paths] data_dir``, relative to the config file's
folder; default ``<root>/data``), ``RESULTS_DIR``
(``results``), ``LOGS_DIR`` (``<results>/logs``), ``LOG_DIR`` (``<logs>/phoskintime_logs``, the default folder of
``phoskintime.config.logconf.setup_logger``) and ``OUT_DIR`` (same as ``RESULTS_DIR``). The keys ``results_dir`` and ``logs_dir``
were removed in v0.7.0; a network-model run writes and logs into its own output folder.
"""
from pathlib import Path

from phoskintime.config_loader import load

_CFG = load("local", "paths")
_ROOT = Path(_CFG["_root"])
_PATHS = _CFG.get("_paths", {}) or {}

# Treat empty strings in [paths] as missing values. A data_dir given in the file is relative to the config file's
# folder (N37); the default is <project root>/data.
_DATA_DIR_RAW = str(_PATHS.get("data_dir") or "").strip()

DATA_DIR = (Path(_CFG.get("_config_dir") or _ROOT) / _DATA_DIR_RAW) if _DATA_DIR_RAW else _ROOT / "data"
RESULTS_DIR = _ROOT / "results"
LOGS_DIR = RESULTS_DIR / "logs"

# Default log folder of setup_logger (the network model redirects its file logs into each run's folder).
LOG_DIR = LOGS_DIR / "phoskintime_logs"
# Default output folder of the stand-alone tools (phoskintime/common/utils/tables.py).
OUT_DIR = RESULTS_DIR
