"""Where post-hoc analyses write: never into a finished run (docs/result_directory_contract.md, D2 P6).

A run folder is final once the runner has finished (the fit and the in-run steps its configuration asked for:
profiles, LK-2, the time-resolved export, the bundle). Every later analysis of it (``phoskintime analyze <name>``,
``phoskintime export sbml|petab``, ``python -m phoskintime.networkmodel.sim.time_resolved``, ``networkmodel.bayes_run.run_posterior``
called after the run) writes only under ``<run>/analysis/<name>/`` or under a folder the user chose outside every run
folder. Nothing of the run (``profiles/``, ``parameter_status.csv``, ``metadata.json``, ``model_spec/``, the bundle,
...) is changed; what such an analysis used to add to ``metadata.json`` goes to its own ``record.json``.

Entry points: ``output_dir`` (the checked output folder of an analysis), ``PostHoc`` (a context that checks the
folder, writes ``record.json`` with inputs, settings, code version and status, and checks every path it hands out),
``is_run_folder`` and ``find_run_root``.
"""
from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

#: Folder of a run that holds post-hoc analyses: ``<run>/analysis/<name>/``.
ANALYSIS_DIR = "analysis"
#: The record each post-hoc analysis writes in its output folder.
RECORD = "record.json"


class FinishedRunWriteError(ValueError):
    """A post-hoc analysis would write into a finished run outside ``analysis/<name>/``."""


def is_run_folder(path: str | Path) -> bool:
    """Whether ``path`` is a network-model run folder: it holds ``model_spec/`` (every fit writes it), or
    ``metadata.json`` together with ``command.txt`` (runs written before ``model_spec/`` existed).

    An analysis output with its own ``metadata.json`` (the time-resolved export) is not a run folder.

    Args:
        path (str | Path): Folder.

    Returns:
        bool: True for a run folder.
    """
    p = Path(path)
    return (p / "model_spec").is_dir() or ((p / "metadata.json").is_file() and (p / "command.txt").is_file())


def find_run_root(path: str | Path) -> Path | None:
    """The nearest run folder that is ``path`` or one of its parents (resolved, symlinks followed).

    Args:
        path (str | Path): A file or folder; it need not exist.

    Returns:
        Path | None: The run folder, None if ``path`` is not inside one.
    """
    p = Path(path).expanduser().resolve()
    for cand in (p, *p.parents):
        if is_run_folder(cand):
            return cand
    return None


def analysis_dir(run: str | Path, name: str) -> Path:
    """``<run>/analysis/<name>``, the default output folder of the post-hoc analysis ``name``.

    Args:
        run (str | Path): Run folder.
        name (str): Analysis name.

    Returns:
        Path: The folder (not created).
    """
    return Path(run) / ANALYSIS_DIR / name


def _check_inside_analysis(out: Path, root: Path, name: str) -> None:
    rel = out.relative_to(root).parts
    if rel[:2] != (ANALYSIS_DIR, name):
        raise FinishedRunWriteError(
            f"{out} is inside the finished run {root}: a post-hoc analysis writes only under "
            f"{root / ANALYSIS_DIR / name} or under a folder outside every run (--out); the run itself is not "
            "changed")


def output_dir(name: str, *, runs: Iterable[str | Path] = (), out: str | Path | None = None) -> Path:
    """The output folder of the post-hoc analysis ``name``, checked: ``<run>/analysis/<name>/`` or a folder outside
    every run folder.

    Args:
        name (str): Analysis name (the folder under ``analysis/``).
        runs: The run folders the analysis reads.
        out (str | Path | None): The folder the user chose; None: ``<run>/analysis/<name>`` of the single run in
            ``runs``.

    Returns:
        Path: The resolved folder (not created).

    Raises:
        ValueError: ``out`` is None and ``runs`` does not hold exactly one run.
        FinishedRunWriteError: ``out`` is inside a run folder (one of ``runs`` or any other) but not under that run's
            ``analysis/<name>/``.
    """
    runs = [Path(r).expanduser().resolve() for r in runs]
    if out is None:
        if len(runs) != 1:
            raise ValueError(f"{name}: give --out (the default <run>/analysis/{name} needs exactly one run)")
        return analysis_dir(runs[0], name)
    target = Path(out).expanduser().resolve()
    for run in runs:  # a listed run is protected even without the run-folder markers
        if target == run or run in target.parents:
            _check_inside_analysis(target, run, name)
    root = find_run_root(target)
    if root is not None:
        _check_inside_analysis(target, root, name)
    return target


def _sha256(path: Path) -> str | None:
    from phoskintime.common.results import file_sha256

    return file_sha256(path) if path.is_file() else None


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PostHoc:
    """A post-hoc analysis's output folder and record.

    ``with PostHoc(name, runs=..., out=..., settings=...) as ph:`` checks the folder (``output_dir``), creates it,
    writes ``record.json`` (status ``running``) and, on leaving, the final status (``ok`` or ``failed`` with the
    error). ``ph.path(*parts)`` returns a path inside the folder (parents created) and refuses one that leaves it.

    ``record.json``: ``analysis``, ``status``, ``error``, ``started_utc``, ``finished_utc``, ``output_dir``,
    ``runs`` (path, sha256 of ``model_spec/fit.json`` and ``metadata.json``), ``inputs`` (further input files with
    their sha256), ``settings``, ``code`` (``phoskintime.common.results.code_provenance``), ``package_version`` and, from
    ``ph.result``, anything the analysis adds (e.g. what it would earlier have written into ``metadata.json``). An
    analysis that handles its own failure (logs it and returns) sets ``ph.error``; the status is then ``failed``.

    Args:
        name (str): Analysis name.
        runs: The run folders the analysis reads.
        out (str | Path | None): The folder the user chose (see ``output_dir``).
        settings (dict | None): The analysis's settings (its command-line options).
        inputs: Further input files to record with their sha256.
    """

    def __init__(self, name: str, *, runs: Iterable[str | Path] = (), out: str | Path | None = None,
                 settings: dict | None = None, inputs: Iterable[str | Path] = ()):
        self.name = name
        self.runs = [Path(r) for r in runs]
        self.dir = output_dir(name, runs=self.runs, out=out)
        self.settings = dict(settings or {})
        self.inputs = [Path(p) for p in inputs]
        self.result: dict[str, Any] = {}
        self.error: str | None = None
        self._record: dict[str, Any] = {}

    def path(self, *parts: str) -> Path:
        """A path inside the output folder; its parent folder is created.

        Args:
            *parts (str): Path components below the output folder.

        Returns:
            Path: The resolved path.

        Raises:
            FinishedRunWriteError: The path leaves the output folder.
        """
        p = self.dir.joinpath(*parts).resolve()
        if p != self.dir and self.dir not in p.parents:
            raise FinishedRunWriteError(f"{p} is outside the analysis folder {self.dir}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _write(self) -> None:
        from phoskintime.common.results import to_json_safe

        (self.dir / RECORD).write_text(json.dumps(to_json_safe(self._record), indent=2) + "\n", encoding="utf-8")

    def __enter__(self) -> "PostHoc":
        from phoskintime.common.results import code_provenance, package_version

        self.dir.mkdir(parents=True, exist_ok=True)
        self._record = {
            "analysis": self.name, "status": "running", "error": None, "started_utc": _utc(), "finished_utc": None,
            "output_dir": str(self.dir),
            "runs": [{"path": str(r.resolve()), "fit_json_sha256": _sha256(r / "model_spec" / "fit.json"),
                      "metadata_sha256": _sha256(r / "metadata.json")} for r in self.runs],
            "inputs": [{"path": str(p.resolve()), "sha256": _sha256(p)} for p in self.inputs],
            "settings": self.settings, "code": code_provenance(), "package_version": package_version(),
        }
        self._write()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        ok = exc_type is None or (exc_type is SystemExit and exc.code in (0, None))
        error = None if ok else "".join(traceback.format_exception_only(exc_type, exc)).strip()
        error = error or self.error
        self._record.update({"status": "failed" if error else "ok", "finished_utc": _utc(), "error": error,
                             "result": self.result})
        self._write()
        return False
