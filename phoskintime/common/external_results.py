"""File contract for result workbooks produced by the external KinOpt and TFOpt tools.

PhosKinTime does not import, install or vendor KinOpt or TFOpt. It reads their result
workbooks, validates them against the contract below, and records their provenance.

Contract (sheet -> required columns), derived from what PhosKinTime actually reads:

``kinopt_results.xlsx`` (KinOpt)
    "Alpha Values": Gene, Psite, Kinase, Alpha
        phoskintime/networkmodel/data/io.py: kinase->site edge weights (merged on Gene/Psite/Kinase).
    "Beta Values":  Kinase, Psite, Beta
        phoskintime/networkmodel/data/io.py: kinase priors; rows with an empty Psite are the kinase-level values.
    "Estimated":    Gene, Psite (+ time columns x1..x14)
        phoskintime/networkmodel/analysis/curve_similarity.py (`phoskintime analyze similarity`): fitted phosphosite time courses,
        compared with "Observed" (not a model input since protwise was removed, v0.7.0).

``tfopt_results.xlsx`` (TFOpt)
    "Alpha Values": mRNA, TF, Value
        phoskintime/networkmodel/data/io.py: TF->target edge weights (merged on mRNA/TF).
    "Beta Values":  TF, PSite, Value
        phoskintime/networkmodel/data/io.py: TF priors; rows with an empty PSite are the TF-level values.
    "Estimated":    mRNA (+ time columns x1..x9)
        phoskintime/networkmodel/analysis/curve_similarity.py: fitted mRNA time courses (comparison only, as above).

Each consumer validates only the sheets it reads. Extra sheets and extra columns are allowed. TFOpt 0.2.0's optional
"Beta Values" column ``Source`` (protein | mrna | site) is counted, not required. The summary sheet ("Summary" in
KinOpt, "Optimization Results" in TFOpt) is read for provenance only (phoskintime.networkmodel.data.io).

Optional sheet "Metadata" (any capitalisation): two columns, key and value, e.g. rows
``tool``, ``version``, ``git_commit``. If present, its contents are returned and recorded
in run provenance together with the file's SHA-256.

Errors
    ExternalResultsMissing (a FileNotFoundError): no path configured, or the file does not exist.
    ExternalResultsError (a ValueError): the file exists but cannot be read as a workbook,
        or a required sheet or column is missing. The message names the file, the sheet and
        the missing columns.

See Also:
    - [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)):
      [docs](https://bibymaths.github.io/KinOpt/)
    - [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)):
      [docs](https://bibymaths.github.io/TFOpt/)
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from phoskintime.common.results import file_sha256

DOCS_HINT = ("See the 'External tools' page of the PhosKinTime documentation "
             "(docs/Documentation/external_tools.md) for the file contract.")


@dataclass(frozen=True)
class ToolContract:
    """Required sheets and columns of one external tool's result workbook.

    Attributes:
        tool (str): Tool name (``"KinOpt"`` or ``"TFOpt"``).
        default_filename (str): Conventional workbook name, used in error messages.
        sheets (Mapping[str, tuple[str, ...]]): Sheet name to required columns.
    """

    tool: str
    default_filename: str
    sheets: Mapping[str, tuple[str, ...]]


KINOPT = ToolContract(
    tool="KinOpt",
    default_filename="kinopt_results.xlsx",
    sheets={
        "Alpha Values": ("Gene", "Psite", "Kinase", "Alpha"),
        "Beta Values": ("Kinase", "Psite", "Beta"),
        "Estimated": ("Gene", "Psite"),
    },
)

TFOPT = ToolContract(
    tool="TFOpt",
    default_filename="tfopt_results.xlsx",
    sheets={
        "Alpha Values": ("mRNA", "TF", "Value"),
        "Beta Values": ("TF", "PSite", "Value"),
        "Estimated": ("mRNA",),
    },
)


class ExternalResultsMissing(FileNotFoundError):
    """The configured external result file is not set or does not exist."""


class ExternalResultsError(ValueError):
    """The external result file exists but does not satisfy the contract."""


@dataclass
class ExternalResults:
    """A validated external result workbook.

    Attributes:
        tool (str): Tool name from the contract.
        path (Path): Workbook path (``~`` expanded).
        sha256 (str | None): SHA-256 of the file.
        sheets (dict[str, pd.DataFrame]): The sheets that were read, by name.
        metadata (dict[str, Any] | None): Content of the optional "Metadata" sheet.
    """

    tool: str
    path: Path
    sha256: str | None
    sheets: dict[str, pd.DataFrame]
    metadata: dict[str, Any] | None = None

    def provenance(self, role: str) -> dict[str, Any]:
        """Provenance record of the loaded workbook for ``metadata.json``.

        Args:
            role (str): What the run used the file for.

        Returns:
            dict[str, Any]: Tool, role, ``status: "loaded"``, path, resolved path, sha256, metadata and the sorted
            names of the sheets read.
        """
        return {
            "tool": self.tool,
            "role": role,
            "status": "loaded",
            "path": str(self.path),
            "resolved_path": str(self.path.resolve()),
            "sha256": self.sha256,
            "metadata": self.metadata,
            "sheets_read": sorted(self.sheets),
        }


def absent_provenance(contract: ToolContract, path: Any, role: str) -> dict[str, Any]:
    """Provenance record for a result file that was not used because it is absent.

    Args:
        contract (ToolContract): KINOPT or TFOPT.
        path (Any): The configured path (``None`` or empty is recorded as None).
        role (str): What the file would have been used for.

    Returns:
        dict[str, Any]: Tool, role, ``status: "absent"``, path and ``priors: "none"``.
    """
    return {
        "tool": contract.tool,
        "role": role,
        "status": "absent",
        "path": None if path in (None, "") else str(path),
        "priors": "none",
    }


def is_absent(path: Any) -> bool:
    """True if no path is configured or the configured file does not exist.

    Args:
        path (Any): Configured path (``None``, empty or blank counts as not configured; ``~`` is expanded).

    Returns:
        bool: Whether the file is absent.
    """
    return path is None or str(path).strip() == "" or not Path(str(path)).expanduser().exists()


def _read_metadata_sheet(xls: pd.ExcelFile) -> dict[str, Any] | None:
    """Key/value pairs of the optional "Metadata" sheet (any capitalisation), or None if there is none.

    The first two columns are read without a header; rows with an empty key and a header row (key ``key``,
    ``field`` or ``name``) are skipped.
    """
    name = next((s for s in xls.sheet_names if str(s).strip().lower() == "metadata"), None)
    if name is None:
        return None
    df = pd.read_excel(xls, sheet_name=name, header=None)
    meta: dict[str, Any] = {}
    for _, row in df.iterrows():
        if len(row) < 2 or pd.isna(row.iloc[0]):
            continue
        key = str(row.iloc[0]).strip()
        if key.lower() in ("key", "field", "name"):  # header row
            continue
        value = row.iloc[1]
        meta[key] = None if pd.isna(value) else (value.item() if hasattr(value, "item") else value)
    return meta


def read_external_results(path: Any, contract: ToolContract, sheets: Iterable[str],
                          required_columns: Mapping[str, Iterable[str]] | None = None) -> ExternalResults:
    """Read and validate the given sheets of an external result workbook.

    Args:
        path: Path to the workbook.
        contract: KINOPT or TFOPT.
        sheets: The sheets the caller will use. Each must be part of the contract.
        required_columns: Optional per-sheet override of the contract columns (subset checks
            for callers that validate further columns themselves).

    Returns:
        ExternalResults: The requested sheets, the file's SHA-256 and the "Metadata" sheet content (if any).

    Raises:
        KeyError: a requested sheet is not part of the contract.
        ExternalResultsMissing: no path configured, or the file does not exist.
        ExternalResultsError: unreadable workbook, or a missing sheet or column.

    See Also:
        - [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)):
          [docs](https://bibymaths.github.io/KinOpt/)
        - [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)):
          [docs](https://bibymaths.github.io/TFOpt/)
    """
    sheets = list(sheets)
    unknown = [s for s in sheets if s not in contract.sheets]
    if unknown:
        raise KeyError(f"{contract.tool} contract has no sheet(s) {unknown}")
    if is_absent(path):
        raise ExternalResultsMissing(
            f"{contract.tool} result file not found: {path!r}. Expected a workbook such as "
            f"'{contract.default_filename}'. {DOCS_HINT}")

    p = Path(str(path)).expanduser()
    try:
        xls = pd.ExcelFile(p)
    except Exception as exc:  # unreadable or not an Excel workbook
        raise ExternalResultsError(
            f"{contract.tool} result file {p} could not be read as an Excel workbook: {exc}. {DOCS_HINT}") from exc

    with xls:
        missing_sheets = [s for s in sheets if s not in xls.sheet_names]
        if missing_sheets:
            raise ExternalResultsError(
                f"{contract.tool} result file {p} is missing required sheet(s) {missing_sheets}; "
                f"found sheets {list(xls.sheet_names)}. {DOCS_HINT}")

        frames: dict[str, pd.DataFrame] = {}
        for sheet in sheets:
            df = pd.read_excel(xls, sheet_name=sheet)
            needed = tuple(required_columns.get(sheet, contract.sheets[sheet])) if required_columns \
                else contract.sheets[sheet]
            missing_cols = [c for c in needed if c not in df.columns]
            if missing_cols:
                raise ExternalResultsError(
                    f"{contract.tool} result file {p}, sheet '{sheet}': missing required column(s) "
                    f"{missing_cols}; found columns {list(map(str, df.columns))}. {DOCS_HINT}")
            frames[sheet] = df
        metadata = _read_metadata_sheet(xls)

    return ExternalResults(tool=contract.tool, path=p, sha256=file_sha256(p), sheets=frames, metadata=metadata)



# --------------------------------------------------------------------------------------------------------------------
# run bundles (the published form of a KinOpt/TFOpt run; S7, GitHub issue #79)
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BundleContract:
    """What PhosKinTime reads from one external tool's run bundle.

    Attributes:
        tool (str): Tool name ("KinOpt" or "TFOpt").
        suffix (str): Conventional file suffix (``.kinopt.zip`` / ``.tfopt.zip``), used in error messages.
        workbook (str): The result workbook inside the bundle, relative to the bundle's root folder.
        tables (Mapping[str, tuple[str, ...]]): Table name (``tables/<name>.parquet``) to required columns.
        version_key (str): Key of ``manifest.json`` ``producer`` that holds the tool's version.
    """

    tool: str
    suffix: str
    workbook: str
    tables: Mapping[str, tuple[str, ...]]
    version_key: str


KINOPT_BUNDLE = BundleContract(
    tool="KinOpt",
    suffix=".kinopt.zip",
    workbook="provenance/kinopt_results.xlsx",
    tables={
        "edge_weights": ("protein", "psite", "kinase", "alpha"),
        "regulator_weights": ("kinase", "component", "beta"),
    },
    version_key="kinopt_version",
)

TFOPT_BUNDLE = BundleContract(
    tool="TFOpt",
    suffix=".tfopt.zip",
    workbook="provenance/tfopt_results.xlsx",
    tables={
        "edge_weights": ("mrna", "tf", "alpha"),
        "regulator_weights": ("tf", "component", "beta"),
    },
    version_key="tfopt_version",
)

BUNDLE_CONTRACTS = {KINOPT_BUNDLE.suffix: KINOPT_BUNDLE, TFOPT_BUNDLE.suffix: TFOPT_BUNDLE}
#: Bundle schema versions this reader accepts (major version of ``manifest.json`` ``bundle_schema``).
BUNDLE_SCHEMA_MAJOR = (1,)


@dataclass
class ExternalBundle:
    """A validated external run bundle.

    Attributes:
        tool (str): Tool name from the contract.
        path (Path): The bundle file.
        sha256 (str | None): SHA-256 of the bundle file.
        root (str): The bundle's root folder inside the archive (e.g. ``run.kinopt``).
        manifest (dict[str, Any]): Its ``manifest.json``.
        tables (dict[str, pd.DataFrame]): The tables that were read, by name.
        verified (list[str]): Members whose SHA-256 was checked against the manifest.
        workbook_member (str): The result workbook inside the bundle (the contract's).
    """

    tool: str
    path: Path
    sha256: str | None
    root: str
    manifest: dict[str, Any]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    verified: list[str] = field(default_factory=list)
    workbook_member: str = "provenance/results.xlsx"

    @property
    def version(self) -> str | None:
        """The tool's version from the manifest's ``producer`` record."""
        producer = self.manifest.get("producer") or {}
        return next((producer[k] for k in (f"{self.tool.lower()}_version", "version") if k in producer), None)

    @property
    def doi(self) -> str | None:
        """The DOI the bundle's producer records, if any."""
        return (self.manifest.get("producer") or {}).get("doi")

    def input_files(self) -> list[dict]:
        """The inputs the run used, as the manifest records them (name, sha256, bytes, path in the bundle)."""
        return [dict(rec) for rec in (self.manifest.get("inputs") or [])]

    def provenance(self, role: str) -> dict[str, Any]:
        """Provenance record of the bundle for ``metadata.json`` (the shape of ``ExternalResults.provenance``,
        with the bundle's own identifiers).

        Args:
            role (str): What the run used the bundle for.

        Returns:
            dict[str, Any]: Tool, role, ``status: "loaded"``, ``form: "bundle"``, path, resolved path, sha256,
            the bundle id and schema, the tool version and DOI, the tables read and the inputs the run used.
        """
        return {
            "tool": self.tool,
            "role": role,
            "status": "loaded",
            "form": "bundle",
            "path": str(self.path),
            "resolved_path": str(self.path.resolve()),
            "sha256": self.sha256,
            "metadata": {"version": self.version, "doi": self.doi,
                         "bundle_id": self.manifest.get("bundle_id"),
                         "bundle_schema": self.manifest.get("bundle_schema"),
                         "git_commit": (self.manifest.get("producer") or {}).get("git_commit"),
                         "selected_start": self.manifest.get("selected_start"),
                         "parameter_order_sha256": self.manifest.get("parameter_order_sha256")},
            "tables_read": sorted(self.tables),
            "members_verified": sorted(self.verified),
            "inputs": self.input_files(),
        }

    def extract_workbook(self, folder) -> Path:
        """Write the bundle's own result workbook to ``folder`` and return its path.

        The workbook is the file the workbook readers of this module take, so a bundle can be read either way and
        the two readings compared.

        Args:
            folder (str | Path): Where to write it (created).

        Returns:
            Path: The extracted workbook.

        Raises:
            ExternalResultsError: If the bundle has no workbook.
        """
        folder = Path(str(folder))
        folder.mkdir(parents=True, exist_ok=True)
        member = f"{self.root}/{self.workbook_member}"
        with zipfile.ZipFile(self.path) as zf:
            try:
                data = zf.read(member)
            except KeyError as exc:
                raise ExternalResultsError(f"{self.tool} bundle {self.path} has no {member}. {DOCS_HINT}") from exc
        out = folder / Path(self.workbook_member).name
        out.write_bytes(data)
        return out


def _bundle_root(names: Iterable[str], path: Path, tool: str) -> str:
    """The bundle's single root folder (the first path element of every member)."""
    roots = {str(n).split("/", 1)[0] for n in names if str(n).strip()}
    if len(roots) != 1:
        raise ExternalResultsError(f"{tool} bundle {path}: expected one root folder, found {sorted(roots)}. "
                                   f"{DOCS_HINT}")
    return roots.pop()


def read_external_bundle(path: Any, contract: BundleContract, tables: Iterable[str] | None = None, *,
                         verify: bool = True) -> ExternalBundle:
    """Read and validate the given tables of an external run bundle (``*.kinopt.zip``, ``*.tfopt.zip``).

    A bundle is a zip with one root folder holding ``manifest.json`` (its ``files`` list names every member with its
    SHA-256 and size, ``inputs`` the input files of the run, ``producer`` the tool's version, commit and DOI),
    ``tables/*.parquet``, ``arrays/``, ``resim/`` and ``provenance/`` -- which carries the run's own result workbook
    and the inputs it was given. PhosKinTime reads the bundle only as data; it never imports or runs the tools.

    Args:
        path: Path to the bundle.
        contract: KINOPT_BUNDLE or TFOPT_BUNDLE.
        tables: The tables to read (default: every table of the contract). Each must be part of the contract.
        verify: Check each member's SHA-256 against the manifest before reading it.

    Returns:
        ExternalBundle: The requested tables, the manifest and the bundle's provenance.

    Raises:
        KeyError: a requested table is not part of the contract.
        ExternalResultsMissing: no path configured, or the file does not exist.
        ExternalResultsError: the file is not a readable bundle of a supported schema, a member or column is
            missing, or a member's SHA-256 differs from the manifest's.

    See Also:
        - [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)):
          [docs](https://bibymaths.github.io/KinOpt/)
        - [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)):
          [docs](https://bibymaths.github.io/TFOpt/)
    """
    wanted = list(contract.tables if tables is None else tables)
    unknown = [t for t in wanted if t not in contract.tables]
    if unknown:
        raise KeyError(f"{contract.tool} bundle contract has no table(s) {unknown}")
    if is_absent(path):
        raise ExternalResultsMissing(
            f"{contract.tool} run bundle not found: {path!r}. Expected a bundle such as "
            f"'run{contract.suffix}'. {DOCS_HINT}")
    p = Path(str(path)).expanduser()
    if not zipfile.is_zipfile(p):
        raise ExternalResultsError(f"{contract.tool} run bundle {p} is not a zip archive. {DOCS_HINT}")

    with zipfile.ZipFile(p) as zf:
        root = _bundle_root(zf.namelist(), p, contract.tool)
        try:
            manifest = json.loads(zf.read(f"{root}/manifest.json"))
        except KeyError as exc:
            raise ExternalResultsError(f"{contract.tool} run bundle {p} has no {root}/manifest.json. "
                                       f"{DOCS_HINT}") from exc
        except ValueError as exc:
            raise ExternalResultsError(f"{contract.tool} run bundle {p}: manifest.json is not JSON: {exc}. "
                                       f"{DOCS_HINT}") from exc
        schema = str(manifest.get("bundle_schema", ""))
        major = schema.split(".")[0]
        if not major.isdigit() or int(major) not in BUNDLE_SCHEMA_MAJOR:
            raise ExternalResultsError(
                f"{contract.tool} run bundle {p}: bundle_schema {schema!r}; this PhosKinTime reads schema "
                f"{BUNDLE_SCHEMA_MAJOR}. {DOCS_HINT}")
        hashes = {str(rec.get("path")): rec.get("sha256") for rec in (manifest.get("files") or [])}

        def _member(rel: str) -> bytes:
            member = f"{root}/{rel}"
            try:
                data = zf.read(member)
            except KeyError as exc:
                raise ExternalResultsError(f"{contract.tool} run bundle {p} is missing {member}. "
                                           f"{DOCS_HINT}") from exc
            if verify and hashes.get(rel):
                got = hashlib.sha256(data).hexdigest()
                if got != hashes[rel]:
                    raise ExternalResultsError(
                        f"{contract.tool} run bundle {p}: {rel} does not match the SHA-256 its manifest records "
                        f"({got} != {hashes[rel]}). {DOCS_HINT}")
                verified.append(rel)
            return data

        verified: list[str] = []
        frames: dict[str, pd.DataFrame] = {}
        for name in wanted:
            rel = f"tables/{name}.parquet"
            df = pd.read_parquet(io.BytesIO(_member(rel)))
            missing_cols = [c for c in contract.tables[name] if c not in df.columns]
            if missing_cols:
                raise ExternalResultsError(
                    f"{contract.tool} run bundle {p}, table '{name}': missing required column(s) {missing_cols}; "
                    f"found columns {list(map(str, df.columns))}. {DOCS_HINT}")
            frames[name] = df

    bundle = ExternalBundle(tool=contract.tool, path=p, sha256=file_sha256(p), root=root, manifest=manifest,
                            tables=frames, verified=verified)
    bundle.workbook_member = contract.workbook
    return bundle


def bundle_contract_for(path: Any) -> BundleContract | None:
    """The bundle contract a path's suffix names (``*.kinopt.zip`` -> KINOPT_BUNDLE), or None.

    Args:
        path (Any): A configured path.

    Returns:
        BundleContract | None: The contract, or None when the path is not a bundle of a known tool.
    """
    name = str(path or "").strip().lower()
    return next((c for suffix, c in BUNDLE_CONTRACTS.items() if name.endswith(suffix)), None)
