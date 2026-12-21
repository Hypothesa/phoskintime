"""The experiment bundle (#91): what was done, to which fitted model, by which engine, and the results.

A zip (``<name>.pke.zip``) or a folder:

| file | content |
|---|---|
| ``manifest.json`` | format ``phoskintime.experiment_bundle/1``, lineage (model sha256, source, parent run bundle id and sha256 when the model came from one, spec sha256), engine and versions, draws, and every file with its sha256 |
| ``spec.json`` | the experiments (``phoskintime.experiment/1``) |
| ``model.xml`` | the fitted model the experiments were run on |
| ``results.parquet`` | scenario, time, variable, value, fold_change |
| ``bands.parquet`` | scenario, time, variable, quantiles of the fold change over the draws (with draws only) |
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from phoskintime.networkmodel.sim.experiments import Experiment

FORMAT = "phoskintime.experiment_bundle/1"


class ExperimentBundleError(ValueError):
    """An experiment bundle that cannot be written or does not check."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parquet(df: pd.DataFrame) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    return buf.getvalue()


def _parent(source: str) -> dict:
    """The run bundle the model was read from, if it was one."""
    p = Path(source)
    try:
        if p.is_file() and zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as zf:
                m = next((n for n in zf.namelist() if n.endswith("manifest.json")), None)
                data = zf.read(m) if m else None
        elif p.parent.name == "model" and (p.resolve().parents[2] / "manifest.json").is_file():
            # resolved: a relative model/model.xml has no parents[2] of its own
            data = (p.resolve().parents[2] / "manifest.json").read_bytes()
        else:
            data = None
        if data is None:
            return {}
        man = json.loads(data)
        if "bundle_id" not in man:
            return {}
        return {"parent_bundle_id": man["bundle_id"], "parent_manifest_sha256": _sha(data)}
    except (OSError, ValueError, KeyError):
        return {}


def write_bundle(result, path) -> Path:
    """Write the experiment bundle of a ``phoskintime.networkmodel.sim.Result`` to ``path`` (a folder, or a ``.zip``).

    Raises:
        ExperimentBundleError: If ``path`` exists.
    """
    path = Path(path)
    if path.exists():
        raise ExperimentBundleError(f"{path} exists; remove it or choose another")
    spec = json.dumps([e.to_dict() for e in result.experiments], indent=2).encode()
    files = {"spec.json": spec, "model.xml": result.model.sbml.encode(),
             "results.parquet": _parquet(result.trajectories)}
    if len(result.bands):
        files["bands.parquet"] = _parquet(result.bands)
    manifest = {"format": FORMAT, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "lineage": {"model_sha256": result.model.sha256, "model_source": Path(result.model.source).name,
                            "spec_sha256": _sha(spec), **_parent(result.model.source)},
                "engine": result.engine,
                "draws": {k: (Path(v).name if k == "file" else v) for k, v in result.draws.items()},
                "scenarios": sorted(result.trajectories["scenario"].unique()),
                "files": [{"path": n, "sha256": _sha(d), "bytes": len(d)} for n, d in sorted(files.items())]}
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    if path.suffix == ".zip":
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for n, d in sorted(files.items()):
                zf.writestr(n, d)
    else:
        path.mkdir(parents=True)
        for n, d in files.items():
            (path / n).write_bytes(d)
    return path


def read_bundle(path) -> dict:
    """Read and check an experiment bundle: ``{"manifest", "experiments", "results", "bands", "model"}``.

    Raises:
        ExperimentBundleError: Wrong format, a missing file or a sha256 that does not match.
    """
    path = Path(path)
    with tempfile.TemporaryDirectory() as tmp:
        root = path
        if path.is_file():
            root = Path(tmp)
            with zipfile.ZipFile(path) as zf:
                zf.extractall(root)
        if not (root / "manifest.json").is_file():
            raise ExperimentBundleError(f"{path}: no manifest.json")
        man = json.loads((root / "manifest.json").read_text())
        if man.get("format") != FORMAT:
            raise ExperimentBundleError(f"{path}: not an experiment bundle (format {man.get('format')!r})")
        for f in man["files"]:
            p = root / f["path"]
            if not p.is_file() or _sha(p.read_bytes()) != f["sha256"]:
                raise ExperimentBundleError(f"{path}: {f['path']} is missing or changed")
        return {"manifest": man,
                "experiments": [Experiment.from_dict(d) for d in json.loads((root / "spec.json").read_text())],
                "results": pd.read_parquet(root / "results.parquet"),
                "bands": pd.read_parquet(root / "bands.parquet") if (root / "bands.parquet").is_file()
                else pd.DataFrame(),
                "model": (root / "model.xml").read_text(encoding="utf-8")}
