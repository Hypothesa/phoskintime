"""The static sbmlsim-web bundle of a run: everything a page needs to simulate the model offline.

``export(run_dir, out)`` writes the bundle ``sbmlsim.serve.export`` builds — ``bundle.json`` (contract
``panelbundle/8``) with the compiled ``model.wasm`` and the engine beside it — from the declaration
``app.panels.build`` returns and the enriched SBML copy ``exchange.panels_sbml.write`` makes. The page answers its
own requests from that bundle (``endpoint="local:<name>"``), so nothing is served and nothing is fetched.

The registry is built in the process: ``sbmlsim.serve`` names a project as ``module:attribute`` on its command line,
which a run folder has no module for, while ``ModelEntry(id, project, title)`` takes the project itself. A run's own
``model/model.xml`` is never read into the bundle: only the copy is (hard rule 1).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

#: the contract of the bundle this module writes and the Explorer's page reads
BUNDLE_CONTRACT = "panelbundle/8"
#: the model id inside a bundle; one run is one model
MODEL_ID = "model"
#: the observation tables of a run that become datasets of the panels
DATASETS = ("rna", "protein", "phospho")


def write_datasets(run_dir, data_dir) -> Path | None:
    """Write a run's observed points where the bundle's reader looks for them.

    ``PanelData.dataset`` is read by ``sbmlsim.data.load_pkdb_dataframe``, whose layout is
    ``<data_path>/<study>/.<dataset>.tsv``, tab separated, the study being the dataset id up to its first underscore.
    The three tables of ``observations_scaled/`` (``rna``, ``protein``, ``phospho``) are copied into that layout
    with their columns (``protein``, ``psite``, ``time``, ``fc``) plus the ``time_unit`` and ``fc_unit`` a dataset
    annotates units with, so ``PanelData.sel`` selects a series and the reader can convert it.

    Args:
        run_dir (Path | None): The run folder.
        data_dir (Path): The directory to write into, which becomes ``Project.data_path``.

    Returns:
        Path | None: ``data_dir`` when a table was written, else None.
    """
    import pandas as pd

    if run_dir is None:
        return None
    data_dir = Path(data_dir)
    written = False
    for name in DATASETS:
        src = Path(run_dir) / "observations_scaled" / f"{name}.csv"
        if not src.is_file():
            continue
        folder = data_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(src)
        # a dataset annotates a column's unit with a '<column>_unit' column (sbmlsim.data.DataSet.from_df):
        # the run's times are minutes and its values fold changes
        frame["time_unit"] = "min"
        frame["fc_unit"] = "dimensionless"
        frame.to_csv(folder / f".{name}.tsv", sep="\t", index=False)
        written = True
    return data_dir if written else None


def project_of(run_dir, out_dir, *, genes=None, points: int = 300, data: bool = True, model=None):
    """The ``sbmlsim.project.Project`` of a run, with its enriched SBML copy written into ``out_dir``.

    Args:
        run_dir (Path | None): The run folder.
        out_dir (Path): Where the SBML copy is written.
        genes (list | None): The genes to give a page (see ``app.panels.build``).
        points (int): Points per curve.
        data (bool): Attach the observed points.
        model: A ``FittedModel``; read from ``run_dir`` when omitted.

    Returns:
        tuple: ``(Project, App)``.
    """
    from sbmlsim.project import Project

    from phoskintime.networkmodel.app import panels as P
    from phoskintime.networkmodel.exchange import panels_sbml

    run_dir = Path(run_dir) if run_dir is not None else None
    out_dir = Path(out_dir)
    if model is None:
        from phoskintime.networkmodel import sim

        model = sim.load(run_dir)
    app, panel_map = P.build(run_dir, genes=genes, points=points, data=data, model=model)
    run_file = (run_dir / "model" / "model.xml") if run_dir is not None else None
    copy = panels_sbml.write(model, out_dir, run_file=run_file)
    data_path = write_datasets(run_dir, out_dir / "data") if data else None
    extra = {"data_path": data_path} if data_path is not None else {}
    project = Project(name=app.title, root=out_dir, variants={"default": copy}, panels=panel_map, app=app, **extra)
    return project, app


def export(run_dir, out_dir, *, genes=None, points: int = 300, data: bool = True, model=None,
           model_id: str = MODEL_ID) -> Path:
    """Write the static bundle of a run and return its directory (``out_dir/<model_id>``).

    Args:
        run_dir (Path | None): The run folder.
        out_dir (Path): The export directory (created when missing).
        genes (list | None): The genes to give a page.
        points (int): Points per curve.
        data (bool): Attach the observed points.
        model: A ``FittedModel``; read from ``run_dir`` when omitted.
        model_id (str): The model id inside the bundle.

    Returns:
        Path: The bundle directory, holding ``bundle/bundle.json`` and the compiled model.

    Raises:
        ValueError: A panel the bundle cannot carry (from ``sbmlsim.serve.export.build_bundle``).
    """
    from sbmlsim.serve.export import export_bundles
    from sbmlsim.serve.runner import ModelEntry, ModelRegistry

    out_dir = Path(out_dir)
    project, app = project_of(run_dir, out_dir / "sbml", genes=genes, points=points, data=data, model=model)
    registry = ModelRegistry({model_id: ModelEntry(id=model_id, project=project, title=app.title)})
    written = export_bundles(registry, out_dir)
    bundle_dir = written[0]
    compile_models(bundle_dir)
    write_web_assets(bundle_dir)
    return bundle_dir


def compile_models(bundle_dir) -> list[Path]:
    """Compile every SBML the bundle carries, beside it, so the page needs nothing from the network.

    ``sbmlsim.serve.export`` writes ``bundle.json`` and the SBML of each model key, and names the folder of the key
    as its ``compiled``; the engine of the browser is written by ``sim.web.compile_web`` (``model.wasm``,
    ``model.json``, ``engine.wasm``, ``mathlib.wasm``, ``plot.wasm``, ``sbmlsim-core.js``). Compiling the bundle's own
    SBML, not
    the model it came from, keeps the compiled model and the declaration in step.

    Args:
        bundle_dir (Path): The bundle directory.

    Returns:
        list: The folders compiled into.
    """
    from phoskintime.networkmodel.sim.model import FittedModel
    from phoskintime.networkmodel.sim.web import compile_web

    out = []
    for sbml in sorted(Path(bundle_dir).glob("models/*/model.xml")):
        compile_web(FittedModel.from_sbml(sbml.read_text(encoding="utf-8"), str(sbml)), sbml.parent)
        out.append(sbml.parent)
    return out


def write_web_assets(bundle_dir) -> dict:
    """Copy the sbmlsim-web files the page loads beside the bundle, from the installed sbmlsim.

    sbmlsim carries the built custom elements (``sbmlsim/resources/web/sbmlsim-web/sbmlsim-web.iife.js``) with their
    licence, notices and version. Serving that copy keeps the page in step with the pinned sbmlsim and needs no
    network: the app's CSP is ``default-src 'self'``, which refuses a CDN.

    Args:
        bundle_dir (Path): The bundle directory.

    Returns:
        dict: What ``VERSION.json`` names (package, version), empty when sbmlsim ships no copy.
    """
    import shutil

    import sbmlsim

    src = Path(sbmlsim.__file__).parent / "resources" / "web" / "sbmlsim-web"
    if not src.is_dir():
        return {}
    out = Path(bundle_dir) / "web"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_file():
            shutil.copyfile(f, out / f.name)
    version = out / "VERSION.json"
    return json.loads(version.read_text(encoding="utf-8")) if version.is_file() else {}


def report(bundle_dir) -> dict:
    """What a written bundle holds: its contract, pages, panels and the size of its files.

    Args:
        bundle_dir (Path): The directory ``export`` returned.

    Returns:
        dict: ``{"contract", "pages", "panels", "bytes", "files"}``.
    """
    bundle_dir = Path(bundle_dir)
    path = _bundle_json(bundle_dir)
    doc = json.loads(path.read_text(encoding="utf-8")) if path is not None else {}
    files = {p.name: p.stat().st_size for p in sorted(bundle_dir.rglob("*")) if p.is_file()}
    # the declaration is answered per variant: answers.<variant>.{app,panels,maps}
    answers = (doc.get("answers") or {}).get(doc.get("variant") or "default") or {}
    app = answers.get("app") or {}
    return {"contract": doc.get("contract"), "title": doc.get("title"),
            "pages": len(app.get("pages") or []), "panels": len(answers.get("panels") or {}),
            "maps": len(answers.get("maps") or {}), "bytes": sum(files.values()), "files": files}


def verify(bundle_dir, *, contract: str = BUNDLE_CONTRACT) -> dict:
    """Check a written bundle: the contract it names, and that the compiled model and the engine are there.

    Args:
        bundle_dir (Path): The directory ``export`` returned.
        contract (str): The contract the bundle must name.

    Returns:
        dict: The ``report``.

    Raises:
        ValueError: The bundle names another contract, or a file is missing.
    """
    out = report(bundle_dir)
    if out["contract"] != contract:
        raise ValueError(f"{bundle_dir}: the bundle names the contract {out['contract']!r}, not {contract!r}")
    folders = sorted(Path(bundle_dir).glob("models/*"))
    if not folders:
        raise ValueError(f"{bundle_dir}: the bundle carries no model")
    for folder in folders:
        for needed in ("model.xml", "model.wasm", "model.json", "engine.wasm", "plot.wasm"):
            if not (folder / needed).is_file():
                raise ValueError(f"{bundle_dir}: {folder.name} has no {needed}")
    return out


def _bundle_json(bundle_dir) -> Path | None:
    """The bundle's ``bundle.json``, wherever the writer put it."""
    for p in (Path(bundle_dir) / "bundle" / "bundle.json", Path(bundle_dir) / "bundle.json"):
        if p.is_file():
            return p
    return next(iter(sorted(Path(bundle_dir).rglob("bundle.json"))), None)


def build(run_dir, out_dir, **kwargs) -> dict:
    """Export a run's bundle and verify it; returns the report with ``path`` and ``seconds``."""
    t0 = time.perf_counter()
    path = export(run_dir, out_dir, **kwargs)
    out = verify(path)
    return {**out, "path": str(path), "seconds": round(time.perf_counter() - t0, 1)}
