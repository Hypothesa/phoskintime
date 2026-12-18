"""The app's backend: one session per ``phoskintime app`` start, bound to one workspace folder (as TFOpt's and
KinOpt's app backends).

Everything the app does goes through `Session` and calls the functions the command line and the library use
(``phoskintime.networkmodel.run.api.write_example``, ``phoskintime.networkmodel.run.example.config_text``, ``phoskintime.networkmodel.run.api.validate_inputs``,
``python -m phoskintime.networkmodel.run.runner``, ``phoskintime.networkmodel.run.api.read_results``, ``phoskintime.networkmodel.run.api.make_bundle`` /
``check_bundle``, the analysis and export registries). Nothing here changes the model or its numbers.

Workspace layout::

    <workspace>/<project>/config.toml           the project's configuration (written from the repository template)
    <workspace>/<project>/data/                 uploaded inputs (or the example's synthetic inputs)
    <workspace>/<project>/runs/<run>/           one run folder per run (python -m phoskintime.networkmodel.run.runner --output-dir)
    <workspace>/<project>/runs/<run>/analysis/<name>/   post-run analyses and exports, with their console log

Files are only read from and written to the workspace: names and paths from the browser are resolved against it and
refused if they leave it (``..``, absolute paths, symlinks out).

Runs, analyses and exports are subprocesses in their own process group (POSIX), so stopping one stops its workers.
Their state is also written to the run folder (``app_run.json``, ``analysis/<name>/app_job.json``), so the app shows
runs of earlier sessions.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

from phoskintime.config_loader import shipped_file
from phoskintime.networkmodel.app import help as APP_HELP

ROOT = Path(__file__).resolve().parents[3]  # the repository root (on PYTHONPATH for every subprocess)

#: Inputs of a project: config key -> accepted file type.
INPUT_ROLES = {"kinase_net": ".csv", "tf_net": ".csv", "ms": ".csv", "rna": ".csv", "kinopt": ".xlsx",
               "tfopt": ".xlsx"}
#: Inputs a run cannot do without (rna, kinopt and tfopt are optional; validation warns).
REQUIRED_INPUTS = ("kinase_net", "tf_net", "ms")
INPUT_LABELS = {"kinase_net": "Kinase-substrate network (CSV: GeneID, Psite, Kinase)",
                "tf_net": "TF-target network (CSV: Source, Target)",
                "ms": "MS data: proteins and phosphosites (CSV: GeneID, Psite, x1 ...)",
                "rna": "RNA data (CSV: GeneID, x1 ...; optional)",
                "kinopt": "KinOpt result workbook (.xlsx; optional)",
                "tfopt": "TFOpt result workbook (.xlsx; optional)"}
#: Settings shown first; the other registered options (phoskintime.networkmodel.run.options.OPTIONS) are folded away as advanced.
MAIN_SETTINGS = ("default_model", "fit_engine", "n_starts", "cores", "seed", "profile_likelihood",
                 "tf_data_drive_measurement", "observation_model")
#: Model families of [networkmodel.models] default_model (config.toml).
MODELS = ("distributive", "sequential", "combinatorial", "saturation")
#: Default upload limit per file (bytes).
DEFAULT_MAX_UPLOAD_BYTES = 200 * 1024 * 1024
#: Run bundles opened in the Explorer (dropped on the page): where they are unpacked in the workspace, the largest
#: accepted zip, and the most its files may hold once unpacked (a zip with more, or packed far tighter than data packs,
#: is refused before it is read).
BUNDLE_DIR = ".explorer_bundles"
DEFAULT_MAX_BUNDLE_BYTES = 1024 * 1024 * 1024
MAX_BUNDLE_UNPACKED_BYTES = 4 * 1024 * 1024 * 1024
MAX_BUNDLE_RATIO = 1000
_BUNDLE_ID = re.compile(r"^[0-9a-f]{12}$")
#: Name of the app's capture of a subprocess's console output, and of its state record.
CONSOLE = "app_console.log"
RUN_RECORD = "app_run.json"
JOB_RECORD = "app_job.json"

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ANSI = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
_TAIL_BYTES = 256 * 1024


class PathError(ValueError):
    """A name or path from the browser leaves the workspace or is not allowed."""


class UploadError(ValueError):
    """An upload is refused; ``status`` is the HTTP status to answer with."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class BusyError(RuntimeError):
    """Another job of the same kind is running (one network-model run at a time)."""


# ------------------------------------------------------------------------------------- subprocess commands

def runner_command(config: Path, output_dir: Path) -> list[str]:
    """The command of one network-model run (as ``phoskintime.networkmodel.run.api.run``); tests replace it."""
    return [sys.executable, "-m", "phoskintime.networkmodel.run.runner", "--conf", str(config), "--output-dir", str(output_dir)]


def module_command(module: str, argv) -> list[str]:
    """``python -m <module> <argv>`` (``phoskintime.networkmodel.analysis.command``); tests replace it."""
    from phoskintime.networkmodel.analysis import command
    return command(module, argv)


def subprocess_env(config: Path | None = None) -> dict:
    """The environment of a subprocess: the repository root on PYTHONPATH (as ``phoskintime.networkmodel.analysis.run_module``),
    a non-interactive Matplotlib backend and, for analyses, the run's configuration."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])),
           "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}
    if config is not None:
        env["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(config)
    return env


def validation_report(config: Path, timeout: float = 900.0) -> dict:
    """``phoskintime.networkmodel.run.api.validate_inputs(config)`` in a subprocess (``phoskintime.networkmodel.app.validate``): the network
    model's modules are configured at import time (from PHOSKINTIME_NETWORKMODEL_CONFIG, as the runner sets it), so
    each validation gets a fresh interpreter with the project's config.

    Returns:
        dict: ``ok``, ``errors``, ``warnings``, ``counts``.
    """
    with tempfile.TemporaryDirectory(prefix="phoskintime-app-") as tmp:
        out = Path(tmp) / "report.json"
        proc = subprocess.run([sys.executable, "-m", "phoskintime.networkmodel.app.validate", str(config), str(out)],
                              cwd=Path(config).parent, env=subprocess_env(config), capture_output=True, text=True,
                              timeout=timeout)
        if not out.is_file():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-15:]
            return {"ok": False, "errors": [f"the validation stopped (exit code {proc.returncode})", *tail],
                    "warnings": [], "counts": {}}
        return json.loads(out.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------- analyses

#: Post-run analyses and exports the app offers: name -> (registry, files the run must hold, where it writes).
#: Only those that take a run folder; the others (kinopt-ensemble, counts, similarity, kinopt-tables, subnetworks)
#: take workbooks or networks and stay on the command line (``phoskintime analyze``).
#: in-silico experiments the app offers -> the kind of target they need (None: no target)
EXPERIMENT_PRESETS = {"timecourse": None, "d5": None, "inhibit": "kinase", "knockout": "kinase",
                      "dose_response": "kinase", "pulse": "kinase", "knockdown": "gene"}
EXPERIMENT_JOB = "experiment"
RUN_ANALYSES = {
    "summary": ("analysis", ("scalar_objective.csv",), "analysis/summary/summary.md and .csv"),
    "profiles": ("analysis", ("model_spec/fit.json",), "analysis/profiles/"),
    "design": ("analysis", ("scalar_objective.csv",), "analysis/design/"),
    "insights": ("analysis", ("fitted_params_picked.json",), "analysis/insights/"),
    "temporal": ("analysis", ("scalar_objective.csv",), "analysis/temporal/"),
    "ensemble": ("analysis", ("model_spec/fit.json", "posterior/posterior_samples.csv"), "analysis/ensemble/"),
    "accumulators": ("analysis", ("model_trajectories.csv",), "the log only"),
    "sbml": ("export", ("scalar_objective.csv",), "analysis/sbml/"),
    "petab": ("export", ("scalar_objective.csv",), "analysis/petab/"),
}


def analysis_argv(name: str, run_dir: Path, out_dir: Path, config: Path) -> list[str]:
    """The command-line options of an analysis or export, filled from the run (see each module's argparse)."""
    run, out = str(run_dir), str(out_dir)
    return {
        "summary": ["--runs", f"{run_dir.name}={run}", "--out", str(out_dir / "summary")],
        "profiles": ["--runs", run, "--out", out],
        "design": ["--runs", run, "--out", out],
        "insights": ["--output-dir", run, "--out", out],
        "temporal": ["--results-dir", run, "--out", out],
        "ensemble": ["--run", run, "--out", out, "--conf", str(config)],
        "accumulators": ["--trajectories", str(run_dir / "model_trajectories.csv")],
        "sbml": ["--results", run, "--out", out, "--overwrite"],  # rebuilt from the run's own model_spec/
        "petab": ["--run", run, "--out", out, "--overwrite"],
    }[name]


def _registry(name: str):
    from phoskintime.networkmodel.analysis import ANALYSES
    from phoskintime.networkmodel.exchange import EXPORTS
    kind = RUN_ANALYSES[name][0]
    return (ANALYSES if kind == "analysis" else EXPORTS)[name]


# ------------------------------------------------------------------------------------------- settings

def settings_schema() -> list[dict]:
    """The editable settings: main ones first, then every registered option that is not a path or a table."""
    from phoskintime.networkmodel.run.options import OPTIONS
    out = [
        {"key": "default_model", "kind": "choice", "choices": list(MODELS), "default": "distributive",
         "help": "Phosphorylation model family ([networkmodel.models] default_model)."},
        {"key": "n_starts", "kind": "int", "low": 1, "default": 5,
         "help": "Repeats of the fit in sbmlsim (log-uniform Latin hypercube starts)."},
        {"key": "cores", "kind": "int", "low": 0, "default": 0,
         "help": "Threads of sbmlsim-core (fit and profiles); 0: all available cores but one."},
        {"key": "seed", "kind": "int", "low": 0, "default": 42, "help": "Random seed of the start values."},
        {"key": "profile_likelihood", "kind": "bool", "default": False,
         "help": "Profile likelihoods after the fit (slow)."},
    ]
    for o in OPTIONS:
        if o.kind in ("choice", "bool", "int", "float"):
            out.append({"key": o.key, "kind": o.kind, "choices": list(o.choices), "default": o.default,
                        "low": o.low, "high": o.high, "help": o.help})
    for s in out:
        s["main"] = s["key"] in MAIN_SETTINGS
        short, info = APP_HELP.SETTINGS.get(s["key"], (s.get("help") or "", ""))
        s["help"], s["info"] = short, info
    order = {k: i for i, k in enumerate(MAIN_SETTINGS)}
    return sorted(out, key=lambda s: (not s["main"], order.get(s["key"], 0)))


def _coerce_setting(spec: dict, value):
    """A browser value checked against its setting (type, choices, bounds); raises ValueError."""
    key, kind = spec["key"], spec["kind"]
    from phoskintime.networkmodel.run.options import BY_KEY, coerce
    if kind == "int" and (isinstance(value, bool) or not isinstance(value, (int, float))
                          or isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{key} must be a whole number, got {value!r}")
    if key in BY_KEY:
        if kind in ("int", "float") and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"{key} must be a number, got {value!r}")
        if kind == "bool" and not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false, got {value!r}")
        if kind == "float" and not math.isfinite(float(value)):
            raise ValueError(f"{key} must be finite, got {value!r}")
        return coerce(BY_KEY[key], value)
    if kind == "choice":
        if value not in spec["choices"]:
            raise ValueError(f"{key} must be one of {spec['choices']}, got {value!r}")
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false, got {value!r}")
        return value
    if kind == "int":
        value = int(value)
        if spec.get("low") is not None and value < spec["low"]:
            raise ValueError(f"{key} must be at least {spec['low']}, got {value}")
        return value
    raise ValueError(f"{key} cannot be set from the app")


def _toml_value(data: dict, key: str):
    nm = data.get("networkmodel") or {}
    if key == "default_model":
        return (nm.get("models") or {}).get("default_model")
    return nm.get(key)


def write_settings(config: Path, values: dict) -> None:
    """Write settings into a project's config.toml with ``phoskintime.networkmodel.run.example.config_text`` (which replaces existing
    ``key = value`` lines); a registered option the file does not list yet is added to the ``[networkmodel]`` table.
    The result is checked before it replaces the file: valid TOML, every value where the loader reads it, and the
    option combinations (``phoskintime.networkmodel.run.options.parse_config``).

    Raises:
        ValueError: The file could not be updated consistently.
    """
    from phoskintime.networkmodel.run.example import config_text
    from phoskintime.networkmodel.run.options import OptionError, parse_config
    text = config.read_text(encoding="utf-8")
    for key in values:
        if not re.search(rf"(?m)^{re.escape(key)}\s*=", text):
            header = re.search(r"(?m)^\[networkmodel\][ \t]*$", text)
            if header is None:
                raise ValueError(f"{config.name} has no [networkmodel] table")
            text = text[:header.end()] + f'\n{key} = ""' + text[header.end():]
    try:
        text = config_text(text, values)
        data = tomllib.loads(text)
    except (KeyError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{config.name}: {exc}") from exc
    for key, value in values.items():
        got = _toml_value(data, key)
        same = (math.isclose(float(got), float(value), rel_tol=1e-12, abs_tol=0.0)
                if isinstance(value, float) and isinstance(got, (int, float)) else got == value)
        if not same:
            raise ValueError(f"{config.name}: {key} would not be read as {value!r} (found {got!r}); edit the file "
                             "by hand")
    try:
        parse_config(data.get("networkmodel") or {})
    except OptionError as exc:
        raise ValueError(str(exc)) from exc
    tmp = config.with_suffix(".toml.part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(config)


# --------------------------------------------------------------------------------------------- jobs

@dataclasses.dataclass
class _Job:
    key: str
    kind: str  # run | analysis | export
    name: str
    project: str
    run: str
    folder: Path  # where the log and the record are
    command: list
    process: subprocess.Popen | None = None
    state: str = "running"
    exit_code: int | None = None
    started: float = dataclasses.field(default_factory=time.time)
    finished: float | None = None
    stop_requested: bool = False

    @property
    def record(self) -> Path:
        return self.folder / (RUN_RECORD if self.kind == "run" else JOB_RECORD)

    def as_record(self) -> dict:
        return {"kind": self.kind, "name": self.name, "project": self.project, "run": self.run, "state": self.state,
                "exit_code": self.exit_code, "started": _iso(self.started), "finished": _iso(self.finished),
                "pid": None if self.process is None else self.process.pid}


def _iso(t):
    return None if t is None else datetime.fromtimestamp(t).isoformat(timespec="seconds")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class Session:
    """State of one app session: the workspace, the token, the jobs.

    Args:
        workspace (str | Path): The workspace folder; created if missing. Nothing is written outside it.
        max_upload_bytes (int): Largest accepted upload.
        token (str | None): Session token; a random one by default.
    """

    def __init__(self, workspace, max_upload_bytes=DEFAULT_MAX_UPLOAD_BYTES, token=None):
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = int(max_upload_bytes)
        self.token = token or secrets.token_urlsafe(32)
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._queue: list = []  # analyses waiting: [(job, cwd, env)]; one analysis runs at a time
        self._bundle_lock = threading.Lock()

    # ------------------------------------------------------------------------------------------ paths

    def resolve(self, relative) -> Path:
        """Resolve a path given by the browser inside the workspace.

        Raises:
            PathError: The path is empty or absolute, or leaves the workspace (``..``, symlinks).
        """
        rel = str(relative or "")
        if not rel or Path(rel).is_absolute() or "\\" in rel or "\x00" in rel:
            raise PathError(f"not a path inside the workspace: {rel!r}")
        path = (self.workspace / rel).resolve()
        if path != self.workspace and self.workspace not in path.parents:
            raise PathError(f"path leaves the workspace: {rel!r}")
        return path

    def _inside(self, path: Path) -> bool:
        path = Path(path).resolve()
        return path == self.workspace or self.workspace in path.parents

    def rel(self, path) -> str:
        """A path as shown in the app: relative to the workspace if inside it."""
        p = Path(path).resolve()
        return p.relative_to(self.workspace).as_posix() if self._inside(p) else str(p)

    @staticmethod
    def _name(value, what) -> str:
        name = str(value or "")
        if not _NAME.match(name) or name in (".", ".."):
            raise PathError(f"{what} {name!r}: use 1-64 letters, digits, '.', '_' or '-' (not starting with '.' or "
                            "'-')")
        return name

    def project_dir(self, project, must_exist=True) -> Path:
        """The folder of a project (a direct subfolder of the workspace with a config.toml)."""
        folder = self.resolve(self._name(project, "project"))
        if must_exist and not (folder / "config.toml").is_file():
            raise KeyError(f"no project {project!r} in the workspace")
        return folder

    def run_dir(self, project, run) -> Path:
        """The folder of a run of a project."""
        folder = self.project_dir(project) / "runs" / self._name(run, "run")
        folder = folder.resolve()
        if not self._inside(folder):
            raise PathError("run folder outside the workspace")
        if not folder.is_dir():
            raise KeyError(f"no run {run!r} in project {project!r}")
        return folder

    # --------------------------------------------------------------------------------------- projects

    def projects(self) -> list[dict]:
        """The projects in the workspace (subfolders with a config.toml), with their number of runs."""
        out = []
        for d in sorted(p for p in self.workspace.iterdir() if p.is_dir() and (p / "config.toml").is_file()):
            if not _NAME.match(d.name):
                continue
            runs = d / "runs"
            out.append({"project": d.name, "runs": sum(1 for r in runs.iterdir() if r.is_dir()) if runs.is_dir()
                        else 0})
        return out

    def create_example(self, project) -> dict:
        """A project from the synthetic example (``phoskintime.networkmodel.run.api.write_example``): invented curves, for trying the
        app."""
        from phoskintime.networkmodel.run import api
        folder = self.project_dir(project, must_exist=False)
        if folder.exists():
            raise ValueError(f"{project} already exists in the workspace")
        api.write_example(folder)
        return self.project(project)

    def create_project(self, project, files=None) -> dict:
        """A project for your own data: ``config.toml`` from the repository's template (``config_text``) with the
        inputs given as paths inside the workspace (others empty: set or upload them next), output ``results/``, the
        default priors file copied in and up to 4 cores.

        Args:
            project (str): Name of the project folder.
            files (dict | None): role -> path relative to the workspace (roles: `INPUT_ROLES`).
        """
        from phoskintime.networkmodel.run.example import config_text
        folder = self.project_dir(project, must_exist=False)
        if folder.exists():
            raise ValueError(f"{project} already exists in the workspace")
        paths = {role: self._input_path(role, rel) for role, rel in (files or {}).items() if rel}
        settings = {role: paths.get(role, "") for role in INPUT_ROLES}
        settings.update({"output_dir": folder / "results", "cores": 0,
                         "profile_likelihood": False, "profile_indices": "all",  # the app has no index field
                         "prior_file": "priors_lognormal.toml"})
        text = config_text(shipped_file("config.toml").read_text(encoding="utf-8"), settings)
        tomllib.loads(text)
        (folder / "data").mkdir(parents=True)
        shutil.copyfile(shipped_file("priors_lognormal.toml"), folder / "priors_lognormal.toml")
        (folder / "config.toml").write_text(text, encoding="utf-8")
        return self.project(project)

    def _input_path(self, role, relative) -> Path:
        if role not in INPUT_ROLES:
            raise ValueError(f"unknown input {role!r}; expected one of {', '.join(INPUT_ROLES)}")
        path = self.resolve(relative)
        if path.suffix.lower() != INPUT_ROLES[role]:
            raise ValueError(f"{role}: expected a {INPUT_ROLES[role]} file, got {relative!r}")
        if not path.is_file():
            raise PathError(f"{relative} does not exist in the workspace")
        return path

    def set_input(self, project, role, relative) -> dict:
        """Point an input of a project at a file inside the workspace (``""`` clears an optional input)."""
        conf = self.project_dir(project) / "config.toml"
        if role not in INPUT_ROLES:
            raise ValueError(f"unknown input {role!r}; expected one of {', '.join(INPUT_ROLES)}")
        value = str(self._input_path(role, relative)) if relative else ""
        write_settings(conf, {role: value})
        return self.project(project)

    def check_upload(self, project, role, filename, length) -> Path:
        """Check an upload before its body is read; return where it will be stored (``<project>/data/``).

        Raises:
            UploadError: Unknown input (400), wrong file type (415) or too large (413).
        """
        if role not in INPUT_ROLES:
            raise UploadError(f"unknown input {role!r}; expected one of {', '.join(INPUT_ROLES)}", 400)
        if Path(str(filename)).suffix.lower() != INPUT_ROLES[role]:
            raise UploadError(f"{filename!r}: only {INPUT_ROLES[role]} files are accepted for {role}", 415)
        if length < 0 or length > self.max_upload_bytes:
            raise UploadError(f"upload of {length} bytes exceeds the limit of {self.max_upload_bytes} bytes", 413)
        return self.project_dir(project) / "data" / f"{role}{INPUT_ROLES[role]}"

    def save_upload(self, project, role, filename, data: bytes) -> dict:
        """Store an uploaded input as ``<project>/data/<role>.<csv|xlsx>`` and point the config at it."""
        target = self.check_upload(project, role, filename, len(data))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        return self.set_input(project, role, self.rel(target))

    # ------------------------------------------------------------------------ run bundles (Explorer)

    def check_bundle_upload(self, filename, length) -> None:
        """Check a run bundle for the Explorer before its body is read.

        Raises:
            UploadError: Not a ``.zip`` (415) or too large (413).
        """
        if not str(filename or "").lower().endswith(".zip"):
            raise UploadError(f"{filename!r}: a run bundle is a .zip file (phoskintime bundle create --zip)", 415)
        if length < 0 or length > DEFAULT_MAX_BUNDLE_BYTES:
            raise UploadError(f"bundle of {length} bytes exceeds the limit of {DEFAULT_MAX_BUNDLE_BYTES} bytes", 413)

    def bundle_upload_path(self) -> Path:
        """A new file in the workspace to receive a bundle's bytes (``open_bundle`` reads it; the caller deletes it)."""
        folder = self.workspace / BUNDLE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"incoming-{secrets.token_hex(8)}.zip"

    def open_bundle(self, zip_path, filename) -> dict:
        """Unpack the parts of a run bundle the Explorer reads into a run folder of its own.

        The bundle (a zip from ``phoskintime bundle create --zip``) is checked against its contract
        (``phoskintime.common.bundle.check_bundle``: schema, every file's sha256). Its model, metadata, observed
        points and posterior draws are written as the run folder had them (``_unpack_bundle``) to
        ``<workspace>/.explorer_bundles/<sha256[:12]>/<run>/``; a bundle opened again is not unpacked again.

        Returns:
            dict: ``bundle`` (the id), ``run``, ``family``, ``draws`` (posterior draws present), ``file``.

        Raises:
            UploadError: Not a zip, too large unpacked, or not a valid run bundle (422).
        """
        import hashlib
        import zipfile

        zip_path = Path(zip_path)
        h = hashlib.sha256()
        with zip_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        bid = sha[:12]
        base = self.workspace / BUNDLE_DIR / bid
        with self._bundle_lock:
            known = _read_json(base / "source.json")
            if known and known.get("sha256") == sha and (base / str(known.get("run")) / "model" / "model.xml").is_file():
                return _bundle_record(known)
            if not zipfile.is_zipfile(zip_path):
                raise UploadError(f"{filename!r} is not a zip file", 422)
            with zipfile.ZipFile(zip_path) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                if sum(i.file_size for i in infos) > MAX_BUNDLE_UNPACKED_BYTES:
                    raise UploadError(f"{filename!r} holds more than {MAX_BUNDLE_UNPACKED_BYTES} bytes unpacked", 422)
                if any(i.file_size > (1 << 20) and i.file_size > MAX_BUNDLE_RATIO * max(i.compress_size, 1)
                       for i in infos):
                    raise UploadError(f"{filename!r}: a file in it is packed implausibly tightly; not read", 422)
            from phoskintime.common.bundle.contract import BundleSource, check_bundle

            check = check_bundle(zip_path)
            if not check.ok:
                raise UploadError("not a valid PhosKinTime run bundle: " + "; ".join(check.errors[:5]), 422)
            src = BundleSource(zip_path)
            run = src.prefix.rstrip("/").rsplit("/", 1)[-1].removesuffix(".pkt") or \
                Path(str(filename)).name.removesuffix(".zip").removesuffix(".pkt")
            if not _NAME.match(run):
                run = re.sub(r"[^A-Za-z0-9._-]", "_", run).lstrip("._-")[:64] or "bundle"
            tmp = base.parent / f".{bid}.part-{secrets.token_hex(4)}"
            try:
                record = _unpack_bundle(src, check.manifest, tmp / run)
                record.update({"bundle": bid, "sha256": sha, "run": run, "file": Path(str(filename)).name,
                               "bundle_schema": check.manifest.get("bundle_schema"),
                               "opened": datetime.now().isoformat(timespec="seconds")})
                (tmp / "source.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
                if base.exists():
                    shutil.rmtree(base)
                tmp.replace(base)
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp, ignore_errors=True)
            return _bundle_record(record)

    def bundle_dir(self, bundle) -> tuple[Path, str]:
        """(run folder, run name) of a bundle opened with ``open_bundle``.

        Raises:
            KeyError: No such bundle in the workspace.
        """
        bid = str(bundle or "")
        if not _BUNDLE_ID.match(bid):
            raise PathError(f"bundle {bid!r}: not a bundle id")
        rec = _read_json(self.workspace / BUNDLE_DIR / bid / "source.json")
        if not rec or not _NAME.match(str(rec.get("run", ""))):
            raise KeyError(f"no opened bundle {bid!r} (drop it again)")
        run_dir = self.workspace / BUNDLE_DIR / bid / rec["run"]
        if not (run_dir / "model" / "model.xml").is_file():
            raise KeyError(f"bundle {bid!r} has no model (drop it again)")
        return run_dir, rec["run"]

    def project(self, project) -> dict:
        """A project's inputs, settings and runs."""
        folder = self.project_dir(project)
        conf = folder / "config.toml"
        data = tomllib.loads(conf.read_text(encoding="utf-8"))
        nm = data.get("networkmodel") or {}
        inputs = {}
        for role in INPUT_ROLES:
            raw = str(nm.get(role) or "")
            p = Path(raw) if Path(raw).is_absolute() else folder / raw
            title, short, info = APP_HELP.INPUTS[role]
            inputs[role] = {"path": self.rel(p) if raw else "", "file": p.name if raw else "",
                            "exists": bool(raw) and p.is_file(), "required": role in REQUIRED_INPUTS,
                            "label": INPUT_LABELS[role], "title": title, "short": short, "info": info,
                            "suffix": INPUT_ROLES[role]}
        values = {}
        for spec in settings_schema():
            v = _toml_value(data, spec["key"])
            values[spec["key"]] = spec["default"] if v is None else v
        return {"project": folder.name, "config": self.rel(conf), "inputs": inputs, "settings": values,
                "runs": self.runs(project)}

    def update_settings(self, project, settings: dict) -> dict:
        """Write settings into the project's config.toml (only the keys of `settings_schema`)."""
        if not isinstance(settings, dict) or not settings:
            raise ValueError("settings must be a non-empty object")
        specs = {s["key"]: s for s in settings_schema()}
        unknown = sorted(set(settings) - set(specs))
        if unknown:
            raise ValueError(f"settings not editable in the app: {', '.join(unknown)}")
        values = {k: _coerce_setting(specs[k], v) for k, v in settings.items()}
        write_settings(self.project_dir(project) / "config.toml", values)
        return self.project(project)

    def config_text(self, project) -> str:
        """The project's config.toml as text (read-only view)."""
        return (self.project_dir(project) / "config.toml").read_text(encoding="utf-8")

    # ------------------------------------------------------------------------------------- validation

    def validate(self, project) -> dict:
        """``phoskintime.networkmodel.run.api.validate_inputs`` on the project's config.toml (errors, warnings, counts)."""
        conf = self.project_dir(project) / "config.toml"
        report = validation_report(conf)
        report["errors"] = [self._hide(str(e)) for e in report.get("errors") or []]
        report["warnings"] = [self._hide(str(w)) for w in report.get("warnings") or []]
        counts = {str(k): _jsonable(v) for k, v in (report.get("counts") or {}).items()}
        report["counts"] = json.loads(self._hide(json.dumps(counts)))  # input paths as <workspace>/...
        return report

    # ------------------------------------------------------------------------------------------- runs

    def _start(self, job: _Job, cwd: Path, env: dict) -> None:
        job.folder.mkdir(parents=True, exist_ok=True)
        log = open(job.folder / CONSOLE, "ab")  # noqa: SIM115 (closed by the watcher)
        log.write(f"$ {' '.join(job.command)}\n".encode())
        log.flush()
        try:
            job.process = subprocess.Popen(job.command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=hasattr(os, "setsid"))
        except OSError:
            log.close()
            raise
        with self._lock:
            self._jobs[job.key] = job
        _write_json(job.record, job.as_record())
        threading.Thread(target=self._watch, args=(job, log), daemon=True).start()

    def _watch(self, job: _Job, log) -> None:
        code = job.process.wait()
        log.close()
        with self._lock:
            job.exit_code = code
            job.finished = time.time()
            job.state = "stopped" if job.stop_requested else ("finished" if code == 0 else "failed")
        _write_json(job.record, job.as_record())
        if job.kind in ("analysis", "export"):
            self._next_analysis()

    def _running(self, kind=None, key=None) -> list[_Job]:
        with self._lock:
            return [j for j in self._jobs.values() if j.state == "running" and (kind is None or j.kind == kind)
                    and (key is None or j.key == key)]

    def start_run(self, project, name=None) -> dict:
        """Start a network-model run of a project (``python -m phoskintime.networkmodel.run.runner --conf <config> --output-dir
        <project>/runs/<name>``); one run at a time.

        Raises:
            BusyError: A run is already running.
            ValueError: The run folder exists or a required input is not set.
        """
        with self._start_lock:
            return self._start_run(project, name)

    def _start_run(self, project, name) -> dict:
        if self._running("run"):
            raise BusyError("a run is already running; stop it or wait for it to finish")
        folder = self.project_dir(project)
        name = self._name(name, "run") if name else datetime.now().strftime("run-%Y%m%d-%H%M%S")
        info = self.project(project)
        missing = [r for r in REQUIRED_INPUTS if not info["inputs"][r]["exists"]]
        if missing:
            raise ValueError(f"set these inputs first: {', '.join(missing)}")
        out = (folder / "runs" / name).resolve()
        if out.exists():
            raise ValueError(f"run {name} already exists in project {project}")
        out.mkdir(parents=True)
        conf = folder / "config.toml"
        job = _Job(f"{folder.name}/{name}", "run", name, folder.name, name, out, runner_command(conf, out))
        self._start(job, ROOT, subprocess_env())
        return self.job_status(project, name)

    def start_analysis(self, project, run, name) -> dict:
        """Start a post-run analysis or export of a run (``RUN_ANALYSES``) in ``<run>/analysis/<name>/``."""
        if name not in RUN_ANALYSES:
            raise ValueError(f"unknown analysis {name!r}; the app offers {', '.join(RUN_ANALYSES)}")
        run_dir = self.run_dir(project, run)
        if self._running(key=f"{project}/{run}"):
            raise BusyError(f"run {run} is still running")
        key = f"{project}/{run}/{name}"
        if self._running(key=key) or any(j.key == key for j, *_ in self._queue):
            raise BusyError(f"{name} is already running or waiting for {run}")
        missing = [f for f in RUN_ANALYSES[name][1] if not (run_dir / f).exists()]
        if missing:
            raise ValueError(f"{name} needs {', '.join(missing)} in the run folder")
        out = run_dir / "analysis" / name
        conf = self.project_dir(project) / "config.toml"
        module = _registry(name)[0]
        job = _Job(key, RUN_ANALYSES[name][0], name, project, run, out,
                   module_command(module, analysis_argv(name, run_dir, out, conf)))
        with self._start_lock:
            if self._running("analysis") or self._running("export") or self._queue:
                job.state = "queued"  # analyses run one after another: several at once can exhaust the machine
                out.mkdir(parents=True, exist_ok=True)
                with self._lock:
                    self._jobs[key] = job
                    self._queue.append((job, out, subprocess_env(conf)))
                _write_json(job.record, job.as_record())
            else:
                self._start(job, out, subprocess_env(conf))
        return self.job_status(project, run, name)

    def _next_analysis(self) -> None:
        """Start the next queued analysis when none is running."""
        with self._start_lock:
            if self._running("analysis") or self._running("export"):
                return
            with self._lock:
                item = self._queue.pop(0) if self._queue else None
            if item is not None:
                job, cwd, env = item
                job.state, job.started = "running", time.time()
                try:
                    self._start(job, cwd, env)
                except OSError:
                    job.state = "failed"
                    _write_json(job.record, job.as_record())

    def experiments(self, project, run) -> dict:
        """What in-silico experiments the app can run on a finished run (``phoskintime.networkmodel.sim``): the model's kinases and
        genes, whether posterior draws exist for bands, the presets, the experiment bundles written so far and the
        state of the running or last experiment."""
        from phoskintime.networkmodel import sim
        from phoskintime.networkmodel.sim.model import ModelError

        run_dir = self._finished(project, run)
        try:
            model = sim.load(run_dir)
        except ModelError as exc:
            return {"available": False, "reason": self._hide(str(exc)), "presets": [], "bundles": []}
        bundles = sorted(p.name for p in (run_dir / "experiments").glob("*.pke.zip"))
        return {"available": True, "kinases": model.kinases, "genes": model.genes, "presets": list(EXPERIMENT_PRESETS),
                "draws": (run_dir / "posterior" / "posterior_samples.csv").is_file(), "bundles": bundles,
                "state": self.job_status(project, run, EXPERIMENT_JOB, log_lines=0)["state"]}

    def start_experiment(self, project, run, preset, target=None, fraction=0.5, t_off=30.0, bands=False) -> dict:
        """Start ``phoskintime simulate run`` on a run; the bundle is written to ``<run>/experiments/``."""
        info = self.experiments(project, run)
        if not info["available"]:
            raise ValueError(info["reason"])
        if preset not in EXPERIMENT_PRESETS:
            raise ValueError(f"unknown experiment {preset!r}; the app offers {', '.join(EXPERIMENT_PRESETS)}")
        needs = EXPERIMENT_PRESETS[preset]
        names = info["genes"] if needs == "gene" else info["kinases"]
        if needs and target not in names:
            raise ValueError(f"{preset} needs a target {needs} of the model: {', '.join(names)}")
        if bands and not info["draws"]:
            raise ValueError("bands need posterior draws (set [networkmodel.posterior] method and rerun)")
        run_dir = self.run_dir(project, run)
        key = f"{project}/{run}/{EXPERIMENT_JOB}"
        if self._running(key=key):
            raise BusyError(f"an experiment is already running for {run}")
        label = "_".join(filter(None, [preset, str(target or "")])).replace("-", "_")
        name = f"{label}_{datetime.now():%Y%m%d-%H%M%S}.pke.zip"
        argv = ["run", "--model", str(run_dir), "--preset", preset, "--out", str(run_dir / "experiments" / name),
                "--fraction", str(float(fraction)), "--t-off", str(float(t_off))]
        if needs:
            argv += ["--target", str(target)]
        if bands:
            argv += ["--draws", str(run_dir)]
        out = run_dir / "analysis" / EXPERIMENT_JOB
        job = _Job(key, "experiment", EXPERIMENT_JOB, project, run, out, module_command("phoskintime.networkmodel.sim", argv))
        self._start(job, out, subprocess_env(self.project_dir(project) / "config.toml"))
        return {**self.job_status(project, run, EXPERIMENT_JOB), "bundle": name}

    def experiment_bundle(self, project, run, name) -> Path:
        """An experiment bundle of a run by its file name (only names the run holds)."""
        run_dir = self._finished(project, run)
        files = {p.name: p for p in (run_dir / "experiments").glob("*.pke.zip")}
        if name not in files:
            raise KeyError(f"no experiment bundle {name!r} in this run")
        return files[name]

    def stop(self, project, run, name="") -> dict:
        """Stop a running run (or analysis) and its worker processes (its process group)."""
        key = "/".join(filter(None, [str(project), str(run), str(name or "")]))
        with self._lock:
            queued = [item for item in self._queue if item[0].key == key]
            for item in queued:  # a waiting analysis: taken off the queue
                self._queue.remove(item)
                item[0].state, item[0].finished, item[0].stop_requested = "stopped", time.time(), True
                _write_json(item[0].record, item[0].as_record())
        if queued:
            return self.job_status(project, run, name)
        jobs = self._running(key=key)
        if not jobs:
            raise KeyError(f"nothing running for {key}")
        job = jobs[0]
        with self._lock:
            job.stop_requested = True
        _terminate(job.process)
        for _ in range(100):  # the watcher records the final state
            if job.state != "running":
                break
            time.sleep(0.05)
        return self.job_status(project, run, name)

    def stop_all(self) -> None:
        """Stop every running job (when the app stops); queued analyses are dropped."""
        with self._lock:
            self._queue.clear()
        for job in self._running():
            with self._lock:
                job.stop_requested = True
            _terminate(job.process)

    def job_status(self, project, run, name="", log_lines=200) -> dict:
        """State, exit code and the end of the console log of a run (``name`` empty) or of one of its analyses."""
        run_dir = self.run_dir(project, run)
        if name and name not in RUN_ANALYSES and name != EXPERIMENT_JOB:
            raise KeyError(f"unknown analysis {name!r}")
        folder = run_dir / "analysis" / name if name else run_dir
        key = "/".join(filter(None, [str(project), str(run), str(name or "")]))
        with self._lock:
            job = self._jobs.get(key)
            rec = job.as_record() if job else None
        if rec is None:
            rec = _read_json(folder / (JOB_RECORD if name else RUN_RECORD))
            if rec is None:
                rec = {"state": ("finished" if (run_dir / "scalar_objective.csv").is_file() else "unknown")
                       if not name else "not started", "exit_code": None, "started": None, "finished": None}
            elif rec.get("state") == "running":
                rec["state"] = "interrupted"  # started by an app session that has stopped
        log = folder / CONSOLE
        if not log.is_file() and not name:
            log = run_dir / "console.log"  # a run not started by the app: the runner's own log
        return {"project": project, "run": run, "name": name or None, "state": rec.get("state"),
                "exit_code": rec.get("exit_code"), "started": rec.get("started"), "finished": rec.get("finished"),
                "log": self._tail(log, log_lines) if log_lines else []}

    def _tail(self, path: Path, lines: int) -> list[str]:
        if not path.is_file():
            return []
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - _TAIL_BYTES))
            text = fh.read().decode("utf-8", errors="replace")
        out = []
        for line in text.replace("\r\n", "\n").rstrip("\n").split("\n")[-lines:]:
            line = _ANSI.sub("", line).split("\r")[-1].rstrip()  # progress bars: the last state of the line
            out.append(self._hide(line))
        return out

    def _hide(self, text: str) -> str:
        """Local paths as ``<workspace>`` / ``<repository>`` (shorter lines; no home folder on screen)."""
        return text.replace(str(self.workspace), "<workspace>").replace(str(ROOT), "<repository>")

    def runs(self, project) -> list[dict]:
        """The runs of a project, newest first."""
        folder = self.project_dir(project) / "runs"
        if not folder.is_dir():
            return []
        out = []
        for d in sorted((p for p in folder.iterdir() if p.is_dir() and _NAME.match(p.name)),
                        key=lambda p: p.stat().st_mtime, reverse=True):
            st = self.job_status(project, d.name, log_lines=0)
            bundle = _bundle_file(d)
            out.append({"run": d.name, "state": st["state"], "exit_code": st["exit_code"], "started": st["started"],
                        "finished": st["finished"], "objective": _objective(d), "bundle": bundle.is_file()})
        return out

    # ---------------------------------------------------------------------------------------- results

    def _finished(self, project, run) -> Path:
        run_dir = self.run_dir(project, run)
        st = self.job_status(project, run, log_lines=0)
        if st["state"] == "running":
            raise FileNotFoundError(f"run {run} is still running")
        if not (run_dir / "scalar_objective.csv").is_file():
            raise FileNotFoundError(f"run {run} has no results (scalar_objective.csv missing; state {st['state']})")
        return run_dir

    def results(self, project, run) -> dict:
        """The summary of a finished run, read from its files.

        Returns:
            dict: ``summary`` (objective from scalar_objective.csv; starts, converged and accepted from
            optimization/multistart_summary.csv; model and optimizer from metadata.json), ``tables`` (parameters from
            parameter_status.csv with their labels, multistart, missing: the bundle artefacts this run does not have),
            ``bundle`` (file name or None) and ``analyses`` (what the app can run on it, with their state).
        """
        import pandas as pd
        from phoskintime.networkmodel.run import api
        run_dir = self._finished(project, run)
        summary = {"objective": _objective(run_dir)}
        ms_path = run_dir / "optimization" / "multistart_summary.csv"
        ms = pd.read_csv(ms_path) if ms_path.is_file() else None
        if ms is not None:
            status = ms["convergence_status"].astype(str) if "convergence_status" in ms else None
            summary.update({
                "starts": len(ms),
                "converged": None if status is None else int((status == "converged").sum()),
                "near_converged": None if status is None else int((status == "near_converged").sum()),
                "accepted": int(ms["accepted"].astype(bool).sum()) if "accepted" in ms else None})
        meta = _read_json(run_dir / "metadata.json") or {}
        eff = meta.get("effective_settings") or {}
        summary.update({"model": eff.get("model"), "fit_engine": (eff.get("options") or {}).get("fit_engine"),
                        "observation_model": (eff.get("options") or {}).get("observation_model"),
                        "timestamp": meta.get("timestamp"), "git_commit": meta.get("git_commit")})
        tables = {}
        ps = run_dir / "parameter_status.csv"
        if ps.is_file():
            df = pd.read_csv(ps)
            cols = [c for c in ("parameter", "group", "value", "lower", "upper", "status", "label",
                                "profile_lower", "profile_upper", "fit_inside_interval") if c in df]
            tables["parameters"] = _table(df[cols] if cols else df)
            if "label" in df:
                summary["labels"] = {str(k): int(v) for k, v in df["label"].astype(str).value_counts().items()}
        if ms is not None:
            tables["multistart"] = _table(ms)
        try:
            missing = api.read_results(run_dir).get("missing") or {}
        except Exception as exc:  # noqa: BLE001 (an incomplete run: show why)
            missing = {"(all tables)": self._hide(f"the run's tables could not be read: {exc}")}
        tables["missing"] = _table(pd.DataFrame(sorted(missing.items()), columns=["artefact", "reason"]))
        bundle = _bundle_file(run_dir)
        return {"project": project, "run": run, "summary": {k: _jsonable(v) if not isinstance(v, dict) else v
                                                          for k, v in summary.items()},
                "tables": tables, "bundle": bundle.name if bundle.is_file() else None,
                "analyses": self.analyses(project, run)}

    def analyses(self, project, run) -> list[dict]:
        """The analyses and exports the app offers for a run, with what they need and their state."""
        run_dir = self.run_dir(project, run)
        out = []
        for name, (kind, needs, writes) in RUN_ANALYSES.items():
            missing = [f for f in needs if not (run_dir / f).exists()]
            st = self.job_status(project, run, name, log_lines=0)
            title, what, why, duration = APP_HELP.ANALYSES.get(name, (name, _registry(name)[1], "", ""))
            out.append({"name": name, "kind": kind, "title": title, "description": what, "why": why,
                        "duration": duration, "writes": writes, "available": not missing, "needs": missing,
                        "state": st["state"], "exit_code": st["exit_code"]})
        return out

    def make_bundle(self, project, run) -> dict:
        """Write the run bundle ``<run>/<run name>.pkt.zip`` if absent (``phoskintime.networkmodel.run.api.make_bundle``) and check
        it (``phoskintime.networkmodel.run.api.check_bundle``)."""
        from phoskintime.networkmodel.run import api
        run_dir = self._finished(project, run)
        path = api.bundle_path(run_dir)
        if not self._inside(path):
            raise PathError("bundle outside the workspace")
        if not path.is_file():
            api.make_bundle(run_dir, zip=True, out=path)
        check = api.check_bundle(path)
        return {"bundle": path.name, "bytes": path.stat().st_size, "ok": bool(check.ok),
                "errors": [self._hide(str(e)) for e in check.errors],
                "warnings": [self._hide(str(w)) for w in check.warnings]}

    def bundle_path(self, project, run) -> Path:
        """The run bundle of a run, for download.

        Raises:
            FileNotFoundError: No bundle yet (create it first).
        """
        run_dir = self.run_dir(project, run)
        path = _bundle_file(run_dir).resolve()
        if not self._inside(path):
            raise PathError("bundle outside the workspace")
        if not path.is_file():
            raise FileNotFoundError(f"run {run} has no bundle yet; create it first")
        return path


def _terminate(proc, grace=10.0) -> None:
    """SIGTERM to the process group, SIGKILL after ``grace`` seconds."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGTERM)
        else:  # pragma: no cover
            proc.terminate()
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGKILL)
            else:  # pragma: no cover
                proc.kill()
        except ProcessLookupError:
            pass


def _bundle_record(rec: dict) -> dict:
    return {k: rec.get(k) for k in ("bundle", "run", "family", "draws", "file")}


def _unpack_bundle(src, manifest: dict, run_dir: Path) -> dict:
    """Write the files of a run folder the Explorer reads, from a run bundle (``BundleSource``), as the run had them:

    - ``model/model.xml`` and ``metadata.json``: the bundle's copies (``provenance/``), byte for byte;
    - ``model_spec/spec.json``: only ``settings.baseline_times`` (from ``metadata.json``, the same values);
    - ``observations_scaled/{rna,protein,phospho}.csv``: the observed fold changes of ``tables/trajectories``
      (``value_obs``), as ``protein, [psite,] time, fc`` (the run's own rows and values);
    - ``posterior/posterior_samples.csv``: ``arrays/posterior_draws`` when the bundle has it, one row per chain and
      draw, the parameters in the order of ``provenance/posterior/posterior_summary.csv`` (the run's column order),
      fixed (empty) parameters left out, as the run's file has them;
    - ``scalar_objective.csv``: the objective of ``tables/metrics``.

    Returns:
        dict: ``family`` and ``draws`` (bool).
    """
    import io

    import numpy as np
    import pandas as pd

    names = set(src.names)
    for need in ("provenance/model/model.xml", "provenance/metadata.json", "tables/trajectories.parquet"):
        if need not in names:
            raise UploadError(f"the bundle has no {need}; it cannot be opened in the Explorer", 422)
    (run_dir / "model").mkdir(parents=True)
    (run_dir / "model" / "model.xml").write_bytes(src.read("provenance/model/model.xml"))
    meta_bytes = src.read("provenance/metadata.json")
    (run_dir / "metadata.json").write_bytes(meta_bytes)
    es = (json.loads(meta_bytes) or {}).get("effective_settings") or {}
    if es.get("baseline_times"):
        (run_dir / "model_spec").mkdir()
        (run_dir / "model_spec" / "spec.json").write_text(
            json.dumps({"settings": {"baseline_times": es["baseline_times"]}, "source": "run bundle"}, indent=1),
            encoding="utf-8")
    traj = pd.read_parquet(io.BytesIO(src.read("tables/trajectories.parquet")))
    obs = traj[traj["value_obs"].notna()]
    (run_dir / "observations_scaled").mkdir()
    for layer in ("rna", "protein", "phospho"):
        d = obs[obs["layer"] == layer]
        cols = ["protein", "psite", "time"] if layer == "phospho" else ["protein", "time"]
        out = d[cols].astype({"protein": object, **({"psite": object} if layer == "phospho" else {})}).copy()
        out["fc"] = d["value_obs"].to_numpy(dtype=float)
        out.sort_values(cols).to_csv(run_dir / "observations_scaled" / f"{layer}.csv", index=False)
    draws = False
    if "arrays/posterior_draws.npy" in names and "tables/parameters.parquet" in names:
        arr = np.load(io.BytesIO(src.read("arrays/posterior_draws.npy")), allow_pickle=False)
        par = pd.read_parquet(io.BytesIO(src.read("tables/parameters.parquet")))
        best = [str(n) for n in par.loc[par["sample_id"] == "best", "name"]]
        if arr.ndim == 3 and arr.shape[2] == len(best) and arr.size:
            sampled = [k for k in range(len(best)) if not np.isnan(arr[:, :, k]).all()]
            order = sampled
            if "provenance/posterior/posterior_summary.csv" in names:  # the run's column order
                summ = pd.read_csv(io.BytesIO(src.read("provenance/posterior/posterior_summary.csv")))
                pos = {n: i for i, n in enumerate(summ.get("parameter", pd.Series(dtype=str)).astype(str))}
                order = sorted(sampled, key=lambda k: (pos.get(best[k], len(pos)), k))
            rows = arr[:, :, order].reshape(-1, len(order))
            df = pd.DataFrame(rows, columns=[best[k] for k in order])
            df.insert(0, "chain", np.repeat(np.arange(arr.shape[0]), arr.shape[1]))
            (run_dir / "posterior").mkdir()
            df.to_csv(run_dir / "posterior" / "posterior_samples.csv", index=False)
            draws = True
    if "tables/metrics.parquet" in names:
        met = pd.read_parquet(io.BytesIO(src.read("tables/metrics.parquet")))
        objective = met.loc[met["metric"] == "objective", "value"]
        if len(objective):
            pd.DataFrame({"scalar_objective": [float(objective.iloc[0])]}).to_csv(run_dir / "scalar_objective.csv",
                                                                                  index=False)
    return {"family": es.get("model"), "draws": draws}


def _bundle_file(run_dir: Path) -> Path:
    return Path(run_dir) / f"{Path(run_dir).name}.pkt.zip"  # as phoskintime.common.bundle.default_output(run_dir, zip=True)


def _objective(run_dir: Path):
    path = Path(run_dir) / "scalar_objective.csv"
    if not path.is_file():
        return None
    try:
        import pandas as pd
        df = pd.read_csv(path)
        return _jsonable(df["scalar_objective"].iloc[0]) if "scalar_objective" in df and len(df) else None
    except Exception:  # noqa: BLE001
        return None


def _jsonable(v):
    """A JSON-safe scalar: NaN and NA as None, ±inf as a string, NumPy scalars as Python values."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(v, float):
        if math.isnan(v):
            return None
        return str(v) if math.isinf(v) else v
    if isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    try:
        import pandas as pd
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _table(df, max_rows=5000) -> dict:
    """A DataFrame as ``{"columns": [...], "rows": [[...], ...], "total": n}`` with JSON-safe values."""
    return {"columns": [str(c) for c in df.columns], "total": int(len(df)),
            "rows": [[_jsonable(v) for v in row] for row in df.head(max_rows).astype(object).itertuples(index=False)]}
