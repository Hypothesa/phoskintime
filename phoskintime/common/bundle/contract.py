"""The run-bundle contract (``contracts/phoskintime/1.5``, ``1.4`` and ``1.3``; 1.0, 1.1 and 1.2 bundles are still
checked) and the bundle check.

The writer writes 1.3 (``BUNDLE_SCHEMA``) for every run whose forms are a shipped set and that has no State series,
unchanged; a model with generated forms or State series is written as 1.4 (``LATEST_SCHEMA``), and a run over several
experimental conditions as 1.5 (``CONDITIONS_SCHEMA``: the condition column of kinase_activity and steady_state);
a run under initial_condition_policy "per_layer" is written as 1.6 (``PER_LAYER_SCHEMA``: 1.5 with that policy),
and a run whose manifest has study, removed_parameters or latent_tfs as 1.7 (``DESCRIBED_FIELDS_SCHEMA``: 1.6's tables,
those fields described; ``schema_for``).

The contract has the format phoskintime-vis reads from ``contracts/<producer>/<version>/`` (and KinOpt/TFOpt publish):
``manifest.schema.json`` (JSON Schema 2020-12 for ``manifest.json``) and ``tables.json`` (tables, columns, dtypes,
nullability, units). The check validates a bundle (folder or ``.zip``) in plain Python: the manifest against the schema
(the subset of JSON Schema the contract uses), every listed file's sha256 and size, no unlisted files, every table
against ``tables.json`` (required columns present with their dtypes; non-nullable columns without nulls; extra columns
are allowed within a minor version), every contract table present or declared in ``missing``, the order hashes, and
the copied inputs.

Main entry points: ``load_contract``, ``check_bundle``, ``validate_manifest``, ``order_sha256`` and ``BundleSource``.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

#: Version of the bundle schema written for a run of shipped forms without State series (and the default checked).
BUNDLE_SCHEMA = "1.3"
#: The schema of a model with generated forms or State series (bundle.build: ``schema_for``).
LATEST_SCHEMA = "1.4"
#: The schema of a run over several experimental conditions (KNOWN_ISSUES V58): 1.4 with the nullable column
#: ``condition`` of ``kinase_activity`` and ``steady_state`` (bundle.build: ``schema_for``).
CONDITIONS_SCHEMA = "1.5"
#: The schema of a run under initial_condition_policy "per_layer" (KNOWN_ISSUES N18): 1.5 with that value in
#: ``initial_state.policy`` (bundle.build: ``schema_for``).
PER_LAYER_SCHEMA = "1.6"
#: The schema of a run whose manifest has study (with network_storage), removed_parameters or latent_tfs (V71):
#: 1.6's tables, those manifest fields described (0.7.2; bundle.build: ``schema_for``).
DESCRIBED_FIELDS_SCHEMA = "1.7"
#: Versions this PhosKinTime can check.
SUPPORTED_SCHEMAS = ("1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7")
#: Folder of the packaged contract (published copies: contracts/phoskintime/<version> and phoskintime/common/bundle/schema/).
CONTRACT_DIR = Path(__file__).resolve().parent / "contract" / BUNDLE_SCHEMA
#: Parquet type names of the contract dtypes.
PARQUET_TYPES = {"string": ("string", "large_string"), "int64": ("int64",), "int32": ("int32",),
                 "float64": ("double",), "float32": ("float",), "bool": ("bool",)}


def load_contract(version: str = BUNDLE_SCHEMA) -> dict:
    """Load a packaged contract.

    Args:
        version (str): Bundle schema version (one of ``SUPPORTED_SCHEMAS``).

    Returns:
        dict: the contents of tables.json (``tables``, ``arrays``, ``dtypes``, ``rules``) and ``manifest_schema``.
    """
    folder = CONTRACT_DIR.parent / version
    tables = json.loads((folder / "tables.json").read_text(encoding="utf-8"))
    schema = json.loads((folder / "manifest.schema.json").read_text(encoding="utf-8"))
    return {**tables, "manifest_schema": schema}


def order_sha256(names) -> str:
    """sha256 of names joined with newlines (parameter_order_sha256, state_order_sha256).

    Args:
        names: Iterable of names (converted to strings).

    Returns:
        str: Hex digest.
    """
    return hashlib.sha256("\n".join(str(n) for n in names).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------ JSON Schema (subset)

_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is_type(value, name) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[name])


def validate_manifest(manifest, schema, _root=None, _path="manifest") -> list[str]:
    """Validate a manifest against the contract's JSON Schema, in plain Python.

    Supports the keywords the contract uses: ``type``, ``required``, ``properties``, ``additionalProperties``
    (boolean, or since 1.7 a schema of the other values), ``items``, ``enum``, ``const``, ``pattern``, ``minimum``,
    ``exclusiveMinimum``, ``minItems``, ``maxItems``, ``minLength``, ``allOf`` with
    ``if``/``then`` and local ``$ref``. ``format`` is not checked (the contract pairs it with a ``pattern``).

    Args:
        manifest: The parsed manifest (or a part of it, recursively).
        schema (dict): The schema (or sub-schema).

    Returns:
        list[str]: Error messages; empty if the manifest is valid.
    """
    root = schema if _root is None else _root
    errors: list[str] = []
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            return [f"{_path}: unsupported $ref {ref}"]
        target = root
        for part in ref[2:].split("/"):
            target = target[part]
        errors += validate_manifest(manifest, target, root, _path)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(manifest, t) for t in types):
            return errors + [f"{_path}: expected {' or '.join(types)}, got {type(manifest).__name__}"]
    if "const" in schema and manifest != schema["const"]:
        errors.append(f"{_path}: must be {schema['const']!r}")
    if "enum" in schema and manifest not in schema["enum"]:
        errors.append(f"{_path}: {manifest!r} is not one of {schema['enum']}")
    if isinstance(manifest, str):
        if "pattern" in schema and not re.search(schema["pattern"], manifest):
            errors.append(f"{_path}: {manifest!r} does not match {schema['pattern']}")
        if "minLength" in schema and len(manifest) < schema["minLength"]:
            errors.append(f"{_path}: shorter than {schema['minLength']}")
    if "minimum" in schema and _is_type(manifest, "number") and manifest < schema["minimum"]:
        errors.append(f"{_path}: {manifest} < {schema['minimum']}")
    if "exclusiveMinimum" in schema and _is_type(manifest, "number") and manifest <= schema["exclusiveMinimum"]:
        errors.append(f"{_path}: {manifest} <= {schema['exclusiveMinimum']}")
    if isinstance(manifest, dict):
        for key in schema.get("required", []):
            if key not in manifest:
                errors.append(f"{_path}: missing required field {key!r}")
        props = schema.get("properties", {})
        for key, value in manifest.items():
            if key in props:
                errors += validate_manifest(value, props[key], root, f"{_path}.{key}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{_path}: unexpected field {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors += validate_manifest(value, schema["additionalProperties"], root, f"{_path}.{key}")
    if isinstance(manifest, list):
        if "minItems" in schema and len(manifest) < schema["minItems"]:
            errors.append(f"{_path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(manifest) > schema["maxItems"]:
            errors.append(f"{_path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(manifest):
                errors += validate_manifest(item, schema["items"], root, f"{_path}[{i}]")
    for sub in schema.get("allOf", []):
        if "if" in sub:
            if not validate_manifest(manifest, sub["if"], root, _path):
                errors += validate_manifest(manifest, sub.get("then", {}), root, _path)
        else:
            errors += validate_manifest(manifest, sub, root, _path)
    return errors


# ------------------------------------------------------------------------------------------- bundle check

@dataclass
class BundleCheck:
    """Result of `check_bundle`.

    Attributes:
        ok (bool): True if there are no errors.
        errors (list[str]): What is wrong (schema, hashes, files, tables).
        warnings (list[str]): Things to note (e.g. inputs referenced, not copied).
        manifest (dict | None): The parsed manifest.
    """

    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    manifest: dict | None = None


class BundleSource:
    """Read the files of a bundle folder or zip by their path relative to the bundle root (the shortest path that
    holds ``manifest.json``, as phoskintime-vis resolves it).

    Attributes:
        path (Path): The bundle folder or zip.
        zip (zipfile.ZipFile | None): Open zip file, or None for a folder.
        prefix (str): Path of the bundle root inside the zip (empty for a folder).
        names (list[str]): Sorted file paths relative to the bundle root.
    """

    def __init__(self, path):
        """Open a bundle folder or zip and list its files.

        Args:
            path (str | Path): Bundle folder or zip file.

        Raises:
            FileNotFoundError: If there is no ``manifest.json``.
        """
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.is_file() and zipfile.is_zipfile(self.path) else None
        if self.zip is not None:
            names = [n for n in self.zip.namelist() if not n.endswith("/")]
            manifests = sorted((n for n in names if n == "manifest.json" or n.endswith("/manifest.json")), key=len)
            if not manifests:
                raise FileNotFoundError(f"no manifest.json in {self.path}: not a PhosKinTime run bundle")
            self.prefix = manifests[0][: -len("manifest.json")]
            self.names = sorted(n[len(self.prefix):] for n in names if n.startswith(self.prefix))
        else:
            if not (self.path / "manifest.json").is_file():
                raise FileNotFoundError(f"no manifest.json in {self.path}: not a PhosKinTime run bundle")
            self.prefix = ""
            self.names = sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())

    def read(self, name: str) -> bytes:
        """Read a file of the bundle.

        Args:
            name (str): Path relative to the bundle root.

        Returns:
            bytes: The file content.
        """
        if self.zip is not None:
            return self.zip.read(self.prefix + name)
        return (self.path / name).read_bytes()


def _check_table(path, name, data: bytes, spec, errors):
    """Check one Parquet table against its contract spec, appending messages to ``errors``; returns the table or None."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    try:
        # in-memory reads with pyarrow's thread pool abort the interpreter at exit (pyarrow 24.0.0)
        table = pq.read_table(pa.BufferReader(data), use_threads=False)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{path}: not a readable Parquet file ({exc})")
        return None
    for col in spec["columns"]:
        if col["name"] not in table.column_names:
            errors.append(f"table {name}: column {col['name']} is missing")
            continue
        got = str(table.schema.field(col["name"]).type)
        if got not in PARQUET_TYPES[col["dtype"]]:
            errors.append(f"table {name}: column {col['name']} has dtype {got}, contract says {col['dtype']}")
        if not col.get("nullable", False) and table.column(col["name"]).null_count:
            errors.append(f"table {name}: column {col['name']} has nulls but is not nullable")
    return table


def check_bundle(path) -> BundleCheck:
    """Check a run bundle (folder or ``.zip``) against the contract and its manifest.

    Args:
        path (str | Path): The bundle folder (with manifest.json) or zip.

    Returns:
        BundleCheck: ``ok`` with the errors and warnings found.
    """
    errors: list[str] = []
    warnings: list[str] = []
    try:
        src = BundleSource(path)
        manifest = json.loads(src.read("manifest.json"))
    except Exception as exc:  # noqa: BLE001
        return BundleCheck(False, [str(exc)])
    version = manifest.get("bundle_schema") if isinstance(manifest, dict) else None
    contract = load_contract(version if version in SUPPORTED_SCHEMAS else BUNDLE_SCHEMA)
    errors += validate_manifest(manifest, contract["manifest_schema"])
    listed = {f["path"]: f for f in manifest.get("files", []) if isinstance(f, dict) and "path" in f}
    present = set(src.names) - {"manifest.json"}
    for p in sorted(present - set(listed)):
        errors.append(f"{p}: file is not listed in the manifest")
    tables = {}
    for p, f in sorted(listed.items()):
        if p not in present:
            errors.append(f"{p}: listed in the manifest but missing")
            continue
        data = src.read(p)
        if hashlib.sha256(data).hexdigest() != f.get("sha256"):
            errors.append(f"{p}: sha256 does not match the manifest (file changed)")
        if len(data) != f.get("bytes"):
            errors.append(f"{p}: size {len(data)} bytes, manifest says {f.get('bytes')}")
        if f.get("kind") == "table" and not p.startswith("tables/passthrough/"):
            spec = contract["tables"].get(f.get("table"))
            if spec is None:
                warnings.append(f"{p}: table {f.get('table')!r} is not in the contract (allowed, not checked)")
            else:
                tables[f["table"]] = _check_table(p, f["table"], data, spec, errors)
    declared = {m.get("artifact") for m in manifest.get("missing", []) + manifest.get("skipped", [])
                if isinstance(m, dict)}
    for name, spec in contract["tables"].items():
        if name not in tables and name not in declared:
            errors.append(f"{'core ' if spec.get('core') else ''}table {name} is neither present nor declared "
                          f"missing")
    params = tables.get("parameters")
    if params is not None and "sample_id" in params.column_names:
        names = [n for n, s in zip(params.column("name").to_pylist(), params.column("sample_id").to_pylist())
                 if s == "best"]
        if order_sha256(names) != manifest.get("parameter_order_sha256"):
            errors.append("parameter_order_sha256 does not match the parameters table (sample_id 'best')")
    states = tables.get("state_index")
    if states is not None and "state" in states.column_names:
        if order_sha256(states.column("state").to_pylist()) != manifest.get("state_order_sha256"):
            errors.append("state_order_sha256 does not match the state_index table")
    for item in manifest.get("inputs", []):
        if not isinstance(item, dict):
            continue
        if item.get("copied"):
            p = item.get("path")
            if p not in present:
                errors.append(f"input {item.get('name')}: copy {p} is missing")
            elif hashlib.sha256(src.read(p)).hexdigest() != item.get("sha256"):
                errors.append(f"input {item.get('name')}: copy does not match its sha256")
        else:
            warnings.append(f"input {item.get('name')} is referenced by sha256, not copied")
    return BundleCheck(not errors, errors, warnings, manifest)
