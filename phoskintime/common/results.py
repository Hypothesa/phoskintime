"""Result-directory contract shared by the workflows (see docs/result_directory_contract.md).

Creates the standard result layout (``tables``, ``plots``, ``logs``, ``reports``, ``artifacts``), writes
``command.txt``, ``metadata.json`` (command, inputs with sha256, package version and code provenance) and
``config_resolved.yaml``, tees or logs console output to ``console.log``, and sorts loose files into the standard
subfolders. Main entry points: ``ensure_result_dir``, ``write_command``, ``write_metadata``, ``update_metadata``,
``write_resolved_config``, ``tee_console_log``, ``attach_file_console_logger``, ``populate_standard_subdirs`` and
``code_provenance``.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

STANDARD_SUBDIRS = ("tables", "plots", "logs", "reports", "artifacts")


def ensure_result_dir(outdir: str | Path) -> dict[str, Path]:
    """Create the result directory and name its standard subfolders.

    Only the root is created. Each standard subfolder is created by whatever puts a file in it
    (`populate_standard_subdirs`, the log handlers of `phoskintime.config.logconf`, the profile plots), so a run
    leaves no empty folder behind: a networkmodel run writes no HTML report and no pickle, and used to leave
    ``reports/`` and ``artifacts/`` empty in every result directory.

    Args:
        outdir (str | Path): Result directory (``~`` expanded, resolved).

    Returns:
        dict[str, Path]: ``root`` and one entry per name in ``STANDARD_SUBDIRS``; the subfolder paths are names,
        and need not exist yet.
    """
    root = Path(outdir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return {"root": root, **{name: root / name for name in STANDARD_SUBDIRS}}


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str | None:
    """SHA-256 hex digest of a file, read in chunks.

    Args:
        path (str | Path): File path.
        chunk_size (int): Read size in bytes.

    Returns:
        str | None: The digest, or None if ``path`` is not a file.
    """
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_inputs(paths: Iterable[str | Path | None]) -> list[dict[str, Any]]:
    """Provenance records of input paths (``None`` entries are skipped).

    Args:
        paths (Iterable[str | Path | None]): Input paths.

    Returns:
        list[dict[str, Any]]: Per path: ``path``; if it exists ``resolved_path`` and, for files, ``sha256`` and
        ``size_bytes``; otherwise ``missing: True``.
    """
    out = []
    for raw in paths:
        if raw is None:
            continue
        p = Path(raw).expanduser()
        item: dict[str, Any] = {"path": str(p)}
        if p.exists():
            try:
                item["resolved_path"] = str(p.resolve())
            except OSError:
                pass
            if p.is_file():
                item["sha256"] = file_sha256(p)
                item["size_bytes"] = p.stat().st_size
        else:
            item["missing"] = True
        out.append(item)
    return out


def package_version() -> str | None:
    """Installed ``phoskintime`` version, else the ``workspace.version`` of ``pixi.toml`` in ``CODE_ROOT``.

    Returns:
        str | None: The version, or None if neither is available.
    """
    try:
        import importlib.metadata as metadata
        return metadata.version("phoskintime")
    except metadata.PackageNotFoundError:  # not installed: the checkout's pixi.toml below
        pass
    try:
        import tomllib
        with (CODE_ROOT / "pixi.toml").open("rb") as fh:
            return tomllib.load(fh).get("workspace", {}).get("version")
    except Exception:
        return None


# The folder holding the phoskintime package that is actually imported. Provenance refers to
# this folder, not to the working directory: a run started from another checkout or from a code snapshot records the
# code it ran (N31 chain note, 2026-11-30: git_commit recorded the working directory's HEAD, not the snapshot's code).
CODE_ROOT = Path(__file__).resolve().parents[2]
# Library code covered by the code fingerprint.
CODE_PACKAGES = ("phoskintime",)
CODE_FILES = ()


def _git(*args) -> str | None:
    """Output of ``git -C CODE_ROOT <args>`` (stripped), or None if the command fails."""
    try:
        return subprocess.check_output(["git", "-C", str(CODE_ROOT), *args], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def is_phoskintime_checkout(root: Path | None = None) -> bool:
    """Whether ``root`` (default ``CODE_ROOT``) is a git checkout of PhosKinTime itself.

    True when it holds ``.git`` and a ``pyproject.toml`` whose ``[project] name`` is ``phoskintime``. An installed
    package lives in a site-packages folder that may sit inside another project's checkout (a virtual environment in
    a project folder): git would then answer with that project's HEAD, which says nothing about this code.

    Args:
        root (Path | None): The folder; default ``CODE_ROOT``.

    Returns:
        bool: True for a PhosKinTime checkout.
    """
    import tomllib

    root = Path(root or CODE_ROOT)
    if not (root / ".git").exists():
        return False
    try:
        with (root / "pyproject.toml").open("rb") as fh:
            return str(tomllib.load(fh).get("project", {}).get("name", "")).lower() == "phoskintime"
    except (OSError, tomllib.TOMLDecodeError):
        return False


def git_commit() -> str | None:
    """HEAD of the PhosKinTime checkout that holds the imported code; None when the code is not in one
    (`is_phoskintime_checkout`: an installed package records None, and ``code_fingerprint`` identifies its code).

    Returns:
        str | None: The commit hash, or None.
    """
    return _git("rev-parse", "HEAD") if is_phoskintime_checkout() else None


def code_fingerprint() -> str:
    """sha256 over the relative paths and contents of the imported library's Python files (CODE_PACKAGES,
    CODE_FILES): identifies the code that ran even for a snapshot copy or an uncommitted change.

    Files under ``__pycache__`` are skipped.

    Returns:
        str: Hex digest.
    """
    import hashlib

    h = hashlib.sha256()
    files = [CODE_ROOT / f for f in CODE_FILES if (CODE_ROOT / f).is_file()]
    for pkg in CODE_PACKAGES:
        files.extend(sorted((CODE_ROOT / pkg).rglob("*.py")))
    for f in files:
        if "__pycache__" in f.parts:
            continue
        h.update(str(f.relative_to(CODE_ROOT)).encode())
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def code_provenance() -> dict[str, Any]:
    """Where the code of this process comes from: its folder, the git commit there (if any), whether that checkout
    has uncommitted changes to tracked files, and the code fingerprint.

    Returns:
        dict[str, Any]: ``code_root``, ``git_commit``, ``git_dirty`` (None if git is unavailable) and
        ``code_fingerprint``.
    """
    status = _git("status", "--porcelain", "--untracked-files=no") if is_phoskintime_checkout() else None
    return {"code_root": str(CODE_ROOT), "git_commit": git_commit(),
            "git_dirty": None if status is None else bool(status), "code_fingerprint": code_fingerprint()}


def pixi_environment() -> str | None:
    """Name of the active pixi environment (``PIXI_ENVIRONMENT_NAME`` or ``PIXI_ENVIRONMENT``), or None.

    Returns:
        str | None: The environment name.
    """
    return os.environ.get("PIXI_ENVIRONMENT_NAME") or os.environ.get("PIXI_ENVIRONMENT")


def command_text(argv: Iterable[str] | None = None) -> str:
    """Shell-quoted command line.

    Args:
        argv (Iterable[str] | None): Arguments including the program; ``None`` uses ``sys.argv``.

    Returns:
        str: The quoted arguments joined by spaces.
    """
    args = list(sys.argv if argv is None else argv)
    return " ".join(shlex_quote(a) for a in args)


def shlex_quote(value: str) -> str:
    """Quote a value for a POSIX shell (``shlex.quote`` of its string form).

    Args:
        value (str): Value to quote.

    Returns:
        str: The quoted string.
    """
    import shlex
    return shlex.quote(str(value))


def to_json_safe(value: Any) -> Any:
    """Convert values such as NumPy arrays/scalars and Paths to JSON-safe objects.

    Recurses into dicts (keys become strings), lists, tuples and sets (become lists), objects with ``tolist`` or
    ``item`` and objects with a ``__dict__``; anything else that ``json.dumps`` rejects becomes its string form.

    Args:
        value (Any): Value to convert.

    Returns:
        Any: A JSON-serialisable value.
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_safe(v) for v in value]
    if hasattr(value, "tolist") and callable(value.tolist):
        return to_json_safe(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        try:
            return to_json_safe(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "__dict__"):
        return to_json_safe(vars(value))
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _jsonable(value: Any) -> Any:
    return to_json_safe(value)


def write_command(outdir: str | Path, argv: Iterable[str] | None = None) -> Path:
    """Write the shell-quoted command line to ``<outdir>/command.txt``.

    Args:
        outdir (str | Path): Result directory (created with its standard subfolders).
        argv (Iterable[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        Path: The written file.
    """
    root = ensure_result_dir(outdir)["root"]
    path = root / "command.txt"
    path.write_text(command_text(argv) + "\n", encoding="utf-8")
    return path


def write_metadata(
        outdir: str | Path,
        workflow: str,
        args: Any | None = None,
        inputs: Iterable[str | Path | None] = (),
        extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``<outdir>/metadata.json`` (overwriting it).

    Records the workflow, a UTC timestamp, the command arguments, the output directory, package version, git commit,
    code provenance, Python version and executable, pixi environment and the input descriptions; ``extra`` is merged
    on top.

    Args:
        outdir (str | Path): Result directory (created with its standard subfolders).
        workflow (str): Workflow name.
        args (Any | None): Parsed arguments (made JSON-safe); ``None`` records ``sys.argv[1:]``.
        inputs (Iterable[str | Path | None]): Input files to describe (``describe_inputs``).
        extra (dict[str, Any] | None): Further top-level fields.

    Returns:
        Path: The written file.
    """
    root = ensure_result_dir(outdir)["root"]
    metadata = {
        "workflow": workflow,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "command_arguments": _jsonable(args) if args is not None else sys.argv[1:],
        "output_directory": str(root),
        "package_version": package_version(),
        "git_commit": git_commit(),
        "code": code_provenance(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "pixi_environment": pixi_environment(),
        "inputs": describe_inputs(inputs),
    }
    if extra:
        metadata.update(_jsonable(extra))
    path = root / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def update_metadata(outdir: str | Path, fields: dict[str, Any]) -> Path:
    """Merge *fields* into an existing metadata.json (written by write_metadata).

    Used for provenance that is only known after inputs are read, e.g. the external
    KinOpt/TFOpt result files (phoskintime.common.external_results).

    Top-level keys are replaced (not merged recursively); a missing file is created.

    Args:
        outdir (str | Path): Result directory.
        fields (dict[str, Any]): Fields to set (made JSON-safe).

    Returns:
        Path: The metadata file.
    """
    root = ensure_result_dir(outdir)["root"]
    path = root / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    metadata.update(_jsonable(fields))
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_resolved_config(outdir: str | Path, config: Any | None) -> Path | None:
    """Write the resolved configuration to ``<outdir>/config_resolved.yaml``.

    The file holds YAML if PyYAML is available, else JSON (same file name).

    Args:
        outdir (str | Path): Result directory.
        config (Any | None): Configuration (made JSON-safe); ``None`` writes nothing.

    Returns:
        Path | None: The written file, or None.
    """
    if config is None:
        return None
    root = ensure_result_dir(outdir)["root"]
    path = root / "config_resolved.yaml"
    try:
        import yaml  # type: ignore
        text = yaml.safe_dump(_jsonable(config), sort_keys=True)
    except Exception:
        text = json.dumps(_jsonable(config), indent=2, sort_keys=True)
    path.write_text(text, encoding="utf-8")
    return path


@contextmanager
def tee_console_log(outdir: str | Path):
    """Context manager that copies ``sys.stdout`` and ``sys.stderr`` to ``<outdir>/console.log`` (appending).

    Args:
        outdir (str | Path): Result directory.

    Yields:
        Path: The log file.
    """
    root = ensure_result_dir(outdir)["root"]
    log_path = root / "console.log"

    class Tee:
        def __init__(self, stream, fh):
            self.stream = stream
            self.fh = fh

        def write(self, data):
            self.stream.write(data)
            self.fh.write(data)

        def flush(self):
            self.stream.flush();
            self.fh.flush()

    with log_path.open("a", encoding="utf-8") as fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(old_out, fh), Tee(old_err, fh)
        try:
            yield log_path
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def attach_file_console_logger(logger, outdir: str | Path, filename: str = "console.log"):
    """Add a DEBUG-level file handler writing to ``<outdir>/<filename>`` to ``logger`` (once per file).

    Args:
        logger (logging.Logger): Logger to extend.
        outdir (str | Path): Result directory.
        filename (str): Log file name.

    Returns:
        Path: The log file.
    """
    import logging
    root = ensure_result_dir(outdir)["root"]
    log_path = root / filename
    abs_path = str(log_path.resolve())
    for handler in logger.handlers:
        if getattr(handler, "baseFilename", None) == abs_path:
            return log_path
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)
    return log_path


def populate_standard_subdirs(outdir: str | Path, *, copy: bool = True) -> None:
    """Sort the files at the top of a result directory into its standard subfolders.

    Tables (csv, tsv, xlsx, xls, parquet, json, npy, npz) go to ``tables``, figures (png, jpg, jpeg, svg, pdf, html)
    to ``plots``, ``report.html`` to ``reports``, ``.log`` files to ``logs`` and everything else to ``artifacts``.
    The contract files (``metadata.json``, ``command.txt``, ``console.log``, ``config_resolved.yaml``) and
    directories stay; a file whose destination already exists is skipped.

    Args:
        outdir (str | Path): Result directory.
        copy (bool): Copy the files (default) instead of moving them.
    """
    paths = ensure_result_dir(outdir)
    root = paths["root"]
    skip_names = set(STANDARD_SUBDIRS) | {"metadata.json", "command.txt", "console.log", "config_resolved.yaml"}
    table_ext = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".npy", ".npz"}
    plot_ext = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".html"}
    report_names = {"report.html"}
    artifact_ext = {".pkl", ".pickle", ".joblib"}
    for p in list(root.iterdir()):
        if p.name in skip_names or p.is_dir():
            continue
        ext = p.suffix.lower()
        if p.name in report_names:
            dest_dir = paths["reports"]
        elif ext in table_ext:
            dest_dir = paths["tables"]
        elif ext in plot_ext:
            dest_dir = paths["plots"]
        elif ext in artifact_ext:
            dest_dir = paths["artifacts"]
        elif ext == ".log":
            dest_dir = paths["logs"]
        else:
            dest_dir = paths["artifacts"]
        dest = dest_dir / p.name
        if dest.exists():
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)   # created here, so a folder exists only once it holds a file
        if copy:
            shutil.copy2(p, dest)
        else:
            shutil.move(str(p), str(dest))
