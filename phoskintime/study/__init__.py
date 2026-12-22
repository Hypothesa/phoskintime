"""Study folders: one folder with the config, the mechanism, the data and the network (owner decision 2026-12-21).

The public interface, stable from this version:

- ``init(path, network=True)``: a new study folder from the templates (``phoskintime study init``);
- ``map_ids(path)``: the canonical ids of the study's entities from ``ptmweave map`` (``phoskintime study map``;
  ``ids_input.csv`` and ``ids.csv`` in the folder; ``phoskintime.study.mapping``);
- ``load(path)``: read a study folder (``folder.Study``): every source converted, the network adapted;
- ``check(path)``: load it, write the engine's inputs to a temporary folder and validate them as a run would
  (``phoskintime study check``); returns the report;
- ``run(path, output_dir=None)``: run it (``phoskintime study run``); returns the run folder, whose bundle carries
  the study folder with the sha256 of each file.

A study folder is described in ``phoskintime.study.folder``; its sources in ``phoskintime.study.sources``; the
canonical ids in ``phoskintime.study.ids``; the conversions in ``phoskintime.study.convert``; the network in
``phoskintime.study.ptmweave``; the engine's inputs in ``phoskintime.study.materialize``.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from phoskintime.study.folder import Study, StudyError, load, map_ids
from phoskintime.study.template import init

__all__ = ["Study", "StudyError", "check", "init", "load", "map_ids", "run"]


def check(path, *, work_dir=None, rebuild_network: bool = False,
        allow_network_mismatch: bool = False) -> dict:
    """Check a study folder: read it, write the engine's inputs and validate them as the run will.

    Args:
        path (str | Path): The study folder.
        rebuild_network (bool): A network stored by reference and absent from the folder is built with the
            reference's command (``folder._network``); off by default, since the command comes with the folder.
        allow_network_mismatch (bool): Use a KinOpt/TFOpt result fitted on another network than the study's,
            recorded in the run (``study.tool_network``); by default such a result is refused.
        work_dir (str | Path | None): Where to write the inputs (default: a temporary folder).

    Returns:
        dict: ``{"ok": bool, "study": the study's record, "validation": {"errors": [...], "warnings": [...]},
            "run_config": path}``.

    Raises:
        StudyError: The folder cannot be read (the message names the file and the key).
    """
    from phoskintime.networkmodel.run import api
    from phoskintime.study.materialize import materialize

    study = load(path, rebuild_network=rebuild_network, allow_network_mismatch=allow_network_mismatch)
    work = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="phoskintime-study-"))
    conf = materialize(study, work)
    report = api.validate_inputs(conf)
    errors, warns = [str(e) for e in report.errors], [str(w) for w in report.warnings]
    return {"ok": bool(report.ok) and not errors, "study": study.record(),
            "validation": {"errors": errors, "warnings": warns, "counts": dict(report.counts)},
            "run_config": str(conf)}


def run(path, output_dir=None, extra_args=(), *, log=None, rebuild_network: bool = False,
        allow_network_mismatch: bool = False) -> Path:
    """Run a study folder: write its inputs into ``<output_dir>/study/`` and run them as ``phoskintime run`` does.

    Args:
        path (str | Path): The study folder.
        rebuild_network (bool): A network stored by reference and absent from the folder is built with the
            reference's command (``folder._network``); off by default, since the command comes with the folder.
        allow_network_mismatch (bool): Use a KinOpt/TFOpt result fitted on another network than the study's,
            recorded in the run (``study.tool_network``); by default such a result is refused.
        output_dir (str | Path | None): The run folder (default: ``<study>/results``).
        extra_args (Iterable): Further runner options.
        log (str | Path | TextIO | None): The run's console output (``api.run``).

    Returns:
        Path: The run folder.
    """
    from phoskintime.networkmodel.run import api
    from phoskintime.study.materialize import materialize

    study = load(path, rebuild_network=rebuild_network, allow_network_mismatch=allow_network_mismatch)
    out = Path(output_dir).expanduser().resolve() if output_dir is not None else study.root / "results"
    conf = materialize(study, out)
    return api.run(conf, output_dir=out, extra_args=extra_args, log=log)
