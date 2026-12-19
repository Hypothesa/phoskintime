"""The app's backend: one session per ``phoskintime app`` start, bound to one workspace folder (as TFOpt's and
KinOpt's app backends).

The app has two views of a finished network-model run: the Experiment Explorer (``explorer.Explorer``) and the run
as a web app (sbmlsim-web, ``Explorer.webapp``). `Session` holds what they work on:

- a **run folder**, opened from the command line (``phoskintime app RUN_FOLDER``, `Session.open_run`): a folder with
  ``model/model.xml`` and ``scalar_objective.csv``. It is read and never written to;
- a **run bundle** (``.pkt.zip``, ``phoskintime bundle create RUN --zip``), given on the command line or dropped on
  the page (`Session.open_bundle`): checked against its contract and unpacked into the workspace.

Workspace layout (derived files only; it can be deleted at any time)::

    <workspace>/.explorer_bundles/<sha256[:12]>/<run>/   the parts of an opened bundle the Explorer reads
    <workspace>/.explorer_webapps/<id>/                  built sbmlsim-web apps (explorer.WEBAPP_DIR)

Setting up, validating and running a project, the results tables and the bundle, the analyses and the experiments
are on the command line (`CLI_COMMANDS`, shown on the app's page); the app does not start any of them.
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # the repository root (hidden in messages as <repository>)

#: where opened run bundles are unpacked under the workspace
BUNDLE_DIR = ".explorer_bundles"
DEFAULT_MAX_BUNDLE_BYTES = 1024 * 1024 * 1024
MAX_BUNDLE_UNPACKED_BYTES = 4 * 1024 * 1024 * 1024
MAX_BUNDLE_RATIO = 1000
_BUNDLE_ID = re.compile(r"^[0-9a-f]{12}$")

#: what a run folder needs to be opened in the Explorer
RUN_FILES = ("model/model.xml", "scalar_objective.csv")

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

#: in-silico experiments the Explorer offers -> the kind of target they need (None: no target)
EXPERIMENT_PRESETS = {"timecourse": None, "d5": None, "inhibit": "kinase", "knockout": "kinase",
                      "dose_response": "kinase", "pulse": "kinase", "knockdown": "gene"}

#: What the app does not do, and the command that does it: (task, command, documentation page). Shown on the app's
#: page; the guided panels that did these were removed (CHANGELOG, "Removed").
CLI_COMMANDS = (
    ("Start a project from the synthetic example", "phoskintime example FOLDER", "cli.md"),
    ("Check the data and the settings", "phoskintime validate --conf CONFIG", "cli.md"),
    ("Run the network model (progress on the console)", "phoskintime run --conf CONFIG", "cli.md"),
    ("Write and check the run bundle", "phoskintime bundle create RUN_FOLDER --zip; phoskintime bundle verify BUNDLE",
     "cli.md"),
    ("Analyses of a run (summary, profiles, design, ...)", "phoskintime analyze --list; phoskintime analyze NAME --help",
     "cli.md"),
    ("Experiments with an experiment bundle", "phoskintime simulate run --model RUN_FOLDER --preset knockout "
     "--target KINASE --out OUT", "experiments.md"),
    ("Exports (SBML, PEtab, COMBINE, the web app as a folder)", "phoskintime export sbml|petab|standards|webapp ...",
     "cli.md"),
)


class PathError(ValueError):
    """A name or path given by the browser that is not allowed."""


class UploadError(ValueError):
    """An upload that is refused, with its HTTP status."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class BusyError(RuntimeError):
    """The Explorer is already simulating."""


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _safe_name(text: str, default: str) -> str:
    """``text`` as a run name the app accepts (`_NAME`): other characters as ``_``, at most 64."""
    name = str(text or "")
    if _NAME.match(name):
        return name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name).lstrip("._-")[:64] or default


class Session:
    """State of one app session: the workspace, the token, the opened run folders and bundles.

    Args:
        workspace (str | Path): The workspace folder for derived files; created if missing. Nothing is written
            outside it.
        token (str | None): Session token; a random one by default.
    """

    def __init__(self, workspace, token=None):
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.token = token or secrets.token_urlsafe(32)
        self._bundle_lock = threading.Lock()
        self._runs: dict[str, Path] = {}  # run name -> run folder (opened with open_run)
        #: what the page opens first: {"run": open_run(...)} or {"bundle": open_bundle(...)}, or None
        self.source: dict | None = None

    # ------------------------------------------------------------------------------------------ paths

    def _inside(self, path: Path) -> bool:
        path = Path(path).resolve()
        return path == self.workspace or self.workspace in path.parents

    def rel(self, path) -> str:
        """A path as shown in the app: relative to the workspace if inside it."""
        p = Path(path).resolve()
        return p.relative_to(self.workspace).as_posix() if self._inside(p) else str(p)

    def _hide(self, text: str) -> str:
        """Local paths as ``<workspace>`` / ``<repository>`` (shorter lines; no home folder on screen)."""
        return text.replace(str(self.workspace), "<workspace>").replace(str(ROOT), "<repository>")

    # ------------------------------------------------------------------------------------- run folders

    def open_run(self, folder) -> dict:
        """Open a finished run folder for the Explorer and the web app (``phoskintime app RUN_FOLDER``).

        The folder is only read: the Explorer simulates its ``model/model.xml`` and writes nothing into it. Only the
        command line opens a folder; the browser names a run by the name returned here and cannot give a path.

        Returns:
            dict: ``run`` (the name the page uses: the folder's name, made unique) and ``path``.

        Raises:
            FileNotFoundError: No such folder, or not a finished run (`RUN_FILES` missing).
        """
        folder = Path(folder).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder}: no such run folder")
        missing = [f for f in RUN_FILES if not (folder / f).is_file()]
        if missing:
            hint = (" (a bundle folder: open its zip, phoskintime bundle create RUN_FOLDER --zip)"
                    if (folder / "manifest.json").is_file() else "")
            raise FileNotFoundError(f"{folder} is not a finished network-model run: it has no "
                                    f"{' and no '.join(missing)}{hint}")
        with self._bundle_lock:
            for name, known in self._runs.items():
                if known == folder:
                    return {"run": name, "path": str(folder)}
            base = name = _safe_name(folder.name, "run")
            k = 2
            while name in self._runs:
                name, k = f"{base[:60]}-{k}", k + 1
            self._runs[name] = folder
        return {"run": name, "path": str(folder)}

    def run_folder(self, run) -> Path:
        """The folder of a run opened with `open_run`.

        Raises:
            PathError: Not a run name.
            KeyError: No run of that name is open.
            FileNotFoundError: The folder lost its model or objective since it was opened.
        """
        name = str(run or "")
        if not _NAME.match(name):
            raise PathError(f"run {name!r}: not a run name")
        folder = self._runs.get(name)
        if folder is None:
            raise KeyError(f"no run {name!r} is open: start the app on it (phoskintime app RUN_FOLDER)")
        missing = [f for f in RUN_FILES if not (folder / f).is_file()]
        if missing:
            raise FileNotFoundError(f"run {name} has no {' and no '.join(missing)} any more")
        return folder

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
