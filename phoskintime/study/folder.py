"""A study folder: the config, the mechanism, the data and the network in one folder (owner decision 2026-12-21).

```
my_study/
  config.toml        # PhosKinTime's config, with a [study] table
  mechanism.toml     # the reactions; its [[observables]] say which sheet or bundle feeds each data layer
  data.xlsx          # one sheet per layer (+ optional meta and conditions sheets)
  network/           # a ptmweave network (optional: without one the study is a "no network" study)
  ptmcurve/<name>/   # ptmcurve bundles named by an [[observables]] bundle (optional)
```

Paths in ``[study]`` are relative to the folder:

```toml
[study]
name = "my_study"
mechanism = "mechanism.toml"   # default
data = "data.xlsx"             # default when the file exists
network = "network"            # default when the folder exists; "none": a study without a network

[study.sources.phospho]        # optional: declarations of a sheet (or bundle path); the data's own must agree
time_unit = "min"
value_type = "log2_fc"
```

Each data layer has one source: an xlsx sheet or a ptmcurve bundle, never both; layers of one study may mix
sources. ``load`` reads everything, converts it (``study.convert``) and adapts the network (``study.ptmweave``); it
raises ``StudyError`` on any ambiguity. Nothing here changes the engine's inputs: ``study.materialize`` writes them.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from phoskintime.study import convert, ptmweave, sources, tool_network

CONFIG = "config.toml"
DEFAULT_MECHANISM, DEFAULT_DATA, DEFAULT_NETWORK = "mechanism.toml", "data.xlsx", "network"
NO_NETWORK = "none"
#: the data layers and whether a layer's rows are sites
LAYERS = {"mrna": False, "protein": False, "phospho": True}
_STUDY_KEYS = {"name", "mechanism", "data", "network", "sources", "doc", "ptmweave", "network_storage",
               "network_build", "kinopt", "tfopt", "kinopt_run_dir", "allow_network_mismatch"}
_OBS_STUDY_KEYS = {"sheet", "bundle", "where"}


class StudyError(ValueError):
    """A study folder that cannot be read unambiguously."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def folder_files(root: Path) -> dict[str, str]:
    """``{relative path: sha256}`` of every file of the folder (sorted; hidden files and ``results*`` left out)."""
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not any(part.startswith(".") or part.startswith("results") for part in rel.parts):
            out[rel.as_posix()] = sha256(p)
    return out


@dataclass
class Layer:
    """One data layer of a study."""
    name: str
    source: str               # "xlsx" | "ptmcurve"
    where_from: str           # sheet name or bundle path (relative)
    rows: pd.DataFrame        # long table, minutes and linear fold change
    conversion: dict
    record: dict = field(default_factory=dict)


@dataclass
class Study:
    """A loaded study."""
    root: Path
    name: str
    config_path: Path
    config: dict
    mechanism: Path
    data: Path | None
    network: Path | None
    layers: dict[str, Layer]
    conditions: pd.DataFrame | None
    kinase_edges: pd.DataFrame
    tf_edges: pd.DataFrame
    network_record: dict
    entities: pd.DataFrame
    files: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    unmapped: list[dict] = field(default_factory=list)
    id_table: bool = False
    tools: dict = field(default_factory=dict)  # kinopt / tfopt / kinopt_run_dir: paths in the folder ([study])
    #: the KinOpt/TFOpt results found in results_kinopt/ / results_tfopt/ because [study] named none (``found_tools``)
    tools_found: dict = field(default_factory=dict)
    #: per KinOpt/TFOpt result: was it fitted on the study's network (study.tool_network; owner decision 2026-12-22)
    tool_networks: dict = field(default_factory=dict)
    #: [study] allow_network_mismatch or load(..., allow_network_mismatch=True): passed to the run (KinOpt's kinases)
    allow_network_mismatch: bool = False

    @property
    def no_network(self) -> bool:
        return self.network is None

    def record(self) -> dict:
        """The study's record for the run's metadata and the bundle (no data values)."""
        return {"name": self.name, "folder": str(self.root), "label": "no network" if self.no_network else "network",
                "mechanism": self.mechanism.relative_to(self.root).as_posix(),
                "data": self.data.relative_to(self.root).as_posix() if self.data else None,
                "network": self.network.relative_to(self.root).as_posix() if self.network else None,
                "layers": {k: {"source": v.source, "from": v.where_from, "rows": int(len(v.rows)),
                               "entities": int(v.rows["id"].nunique()),
                               "conditions": sorted(map(str, v.rows["condition"].unique())),
                               "replicates": sorted(map(str, v.rows["replicate"].unique())),
                               "conversion": v.conversion, **({"bundle": v.record} if v.record else {})}
                           for k, v in self.layers.items()},
                "network_record": self.network_record, "files_sha256": self.files, "warnings": self.warnings,
                "tools": {k: Path(v).relative_to(self.root).as_posix() for k, v in self.tools.items()},
                **({"tools_found": self.tools_found} if self.tools_found else {}),
                "tool_networks": self.tool_networks,
                "ids": {"table": "ids.csv (ptmweave map)" if self.id_table else None,
                        "unmapped": _unmapped_summary(self.unmapped)}}


def _unmapped_summary(rows: list[dict]) -> list[dict]:
    """One entry per unmapped entity: its status, ptmweave's reason, the sheets and the number of rows left out."""
    out = {}
    for r in rows:
        e = out.setdefault(r["entity"], {"entity": r["entity"], "status": r["status"], "reason": r["reason"],
                                         "sheets": [], "rows": 0})
        e["rows"] += 1
        if r["sheet"] not in e["sheets"]:
            e["sheets"].append(r["sheet"])
    return sorted(out.values(), key=lambda e: e["entity"])


def _rel(root: Path, value, what: str, *, must_exist: bool) -> Path:
    p = (root / str(value)).resolve()
    if root.resolve() not in (p, *p.parents):
        raise StudyError(f"[study] {what} = {value!r} points outside the study folder")
    if must_exist and not p.exists():
        raise StudyError(f"[study] {what} = {value!r}: {p} not found")
    return p


def _observables(mechanism: Path) -> list[dict]:
    """The mechanism file's ``[[observables]]`` (raw, with the study keys); the three defaults without any."""
    try:
        doc = tomllib.loads(mechanism.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise StudyError(f"{mechanism.name}: {err}") from None
    entries = doc.get("observables") or [{"layer": k} for k in LAYERS]
    seen = set()
    for e in entries:
        layer = e.get("layer")
        if layer not in LAYERS:
            raise StudyError(f"{mechanism.name} [[observables]]: layer {layer!r} is not one of {list(LAYERS)}")
        if layer in seen:
            raise StudyError(f"{mechanism.name} [[observables]]: layer {layer!r} twice")
        seen.add(layer)
        if "sheet" in e and "bundle" in e:
            raise StudyError(f"{mechanism.name} [[observables]] layer {layer!r}: sheet and bundle; a layer has one "
                             "source")
        if "where" in e and not isinstance(e["where"], dict):
            raise StudyError(f"{mechanism.name} [[observables]] layer {layer!r}: where must be a table "
                             "(where = {{ ptm = \"phospho\" }})")
    return entries


def load(path, *, rebuild_network: bool = False, allow_network_mismatch: bool = False) -> Study:
    """Read a study folder.

    Args:
        path (str | Path): The study folder (or its config.toml).
        rebuild_network (bool): Build a network stored by reference with its recorded command (``_network``).
        allow_network_mismatch (bool): Use a KinOpt/TFOpt result fitted on another network (as ``[study]
            allow_network_mismatch = true``; recorded, ``tool_network``).

    Returns:
        Study: The study, its data converted and its network adapted.

    Raises:
        StudyError: Anything missing, unknown or ambiguous (each message names the file and the key).
    """
    root = Path(path).expanduser().resolve()
    if root.is_file():
        root = root.parent
    conf = root / CONFIG
    if not conf.is_file():
        raise StudyError(f"{root}: no {CONFIG}")
    try:
        cfg = tomllib.loads(conf.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise StudyError(f"{conf}: {err}") from None
    st = cfg.get("study")
    if not isinstance(st, dict):
        raise StudyError(f"{conf}: no [study] table (phoskintime study init writes one)")
    unknown = sorted(set(st) - _STUDY_KEYS)
    if unknown:
        raise StudyError(f"{conf} [study]: unknown key(s) {unknown}; allowed {sorted(_STUDY_KEYS)}")
    mech = _rel(root, st.get("mechanism", DEFAULT_MECHANISM), "mechanism", must_exist=True)
    data = None
    if "data" in st:
        data = _rel(root, st["data"], "data", must_exist=True)
    elif (root / DEFAULT_DATA).is_file():
        data = root / DEFAULT_DATA
    net_value = st.get("network", DEFAULT_NETWORK if (root / DEFAULT_NETWORK).is_dir() else NO_NETWORK)
    network = None if str(net_value).strip().lower() == NO_NETWORK else _rel(root, net_value, "network",
                                                                             must_exist=True)
    # KinOpt and TFOpt results (optional; owner decision 2026-12-22): their workbooks or run bundles, in the folder
    tools = {k: _rel(root, st[k], k, must_exist=True) for k in ("kinopt", "tfopt", "kinopt_run_dir") if st.get(k)}
    if "kinopt_run_dir" in tools and "kinopt" not in tools:
        raise StudyError("[study] kinopt_run_dir names KinOpt's run folder; it needs [study] kinopt (its workbook)")
    tools_found = found_tools(root, tools)
    tools.update({tool: root / rec["path"] for tool, rec in tools_found.items()})
    declared = st.get("sources", {}) or {}
    sheets = pd.ExcelFile(data).sheet_names if data else []
    meta = sources.read_meta(data) if data else {}
    for name in meta:
        if name not in sheets:
            raise StudyError(f"{data.name} sheet 'meta' declares sheet {name!r}, which the file does not have")

    layers, used_sheets, warnings = {}, set(), []
    id_map, unmapped = _id_map(root, data, mech, sheets), []
    for e in _observables(mech):
        layer, site = e["layer"], LAYERS[e["layer"]]
        where = e.get("where")
        if "bundle" in e:
            bpath = _rel(root, e["bundle"], f"[[observables]] {layer} bundle", must_exist=True)
            if layer in sheets and "sheet" not in e:
                raise StudyError(f"layer {layer!r}: bundle {e['bundle']!r} and a sheet {layer!r} in {data.name}; "
                                 "one source per layer (rename or remove the sheet)")
            try:
                rows, bdecl, brec = sources.read_ptmcurve(bpath, site=site, where=where, unmapped=unmapped)
                decl = convert.resolve(f"bundle {e['bundle']}", metadata=bdecl,
                                       config=declared.get(str(e["bundle"])))
                rows, crec = convert.apply(rows, decl, f"bundle {e['bundle']}")
            except (sources.SourceError, convert.ConvertError) as err:
                raise StudyError(str(err)) from None
            layers[layer] = Layer(layer, "ptmcurve", str(e["bundle"]), rows, crec, brec)
            if (crec.get("sd") or {}).get("warning"):
                warnings.append(crec["sd"]["warning"])
            continue
        sheet = e.get("sheet", layer)
        if sheet not in sheets:
            if "sheet" in e:
                raise StudyError(f"[[observables]] layer {layer!r}: sheet {sheet!r} not in "
                                 f"{data.name if data else 'the study (no data.xlsx)'}")
            continue  # the layer is not measured
        if sheet in (sources.META_SHEET, sources.CONDITIONS_SHEET):
            raise StudyError(f"layer {layer!r}: sheet {sheet!r} is reserved")
        if sheet in used_sheets:
            raise StudyError(f"sheet {sheet!r} feeds two layers")
        used_sheets.add(sheet)
        try:
            rows = sources.read_xlsx_sheet(data, sheet, site=site, where=where, id_map=id_map, unmapped=unmapped)
            decl = convert.resolve(f"{data.name} sheet {sheet!r}", meta=meta.get(sheet), config=declared.get(sheet))
            rows, crec = convert.apply(rows, decl, f"{data.name} sheet {sheet!r}")
        except (sources.SourceError, convert.ConvertError) as err:
            raise StudyError(str(err)) from None
        layers[layer] = Layer(layer, "xlsx", sheet, rows, crec)
        if (crec.get("sd") or {}).get("warning"):
            warnings.append(crec["sd"]["warning"])
    stray = sorted(set(sheets) - used_sheets - {sources.META_SHEET, sources.CONDITIONS_SHEET})
    if stray:
        raise StudyError(f"{data.name}: sheet(s) {stray} feed no layer (name them in [[observables]] sheet, or "
                         "remove them)")
    if not layers:
        raise StudyError(f"{root}: no data (no layer has a sheet or a bundle)")
    if unmapped:
        warnings.append(f"{len(_unmapped_summary(unmapped))} entities without a canonical id (ptmweave map, or a "
                        "ptmcurve bundle's ptm_id or ids.csv): their "
                        f"{len(unmapped)} rows are left out (listed in the study record, ids.unmapped)")
    for k in declared:
        if k not in used_sheets and k not in {v.where_from for v in layers.values()}:
            raise StudyError(f"{conf} [study.sources.{k}]: no layer reads {k!r}")
    _check_layers(layers)

    data_ids = set().union(*(set(v.rows["id"]) for v in layers.values()))
    for v in layers.values():
        if v.name == "phospho":
            data_ids |= set(v.rows["protein"])
    if network is None:
        kin = pd.DataFrame(columns=["GeneID", "Psite", "Kinase"])
        tf = pd.DataFrame(columns=["Source", "Target", "Sign"])
        net_rec = {"label": "no network"}
    else:
        try:
            net, storage, reference = _network(root, st, network, rebuild=rebuild_network)
            kin, tf, net_rec = ptmweave.adapt(net, data_ids=data_ids)
        except ptmweave.NetworkError as err:
            raise StudyError(str(err)) from None
        net_rec["storage"] = storage
        net_rec["reference"] = reference
        n_un = len(net_rec["unmatched"]["data_only"])
        if n_un:
            warnings.append(f"{n_un} data entities are not in the network (listed in the study record, "
                            "network_record.unmatched.data_only)")
    allow = st.get("allow_network_mismatch", False)
    if not isinstance(allow, bool):
        raise StudyError(f"{conf} [study] allow_network_mismatch = {allow!r}: true or false")
    try:
        tool_networks, tool_warnings = tool_network.check(tools, net_rec, allow_mismatch=allow or allow_network_mismatch)
    except ValueError as err:  # NetworkMismatch, or a result whose record is not readable
        raise StudyError(f"{conf}: {err}") from None
    warnings.extend(tool_warnings)
    warnings.extend(f"{tool} result {rec['path']} found in {RESULT_DIRS[tool]}/, not named in [study] (the newest "
                    f"there; name one with [study] {tool} = \"...\")" for tool, rec in tools_found.items())
    pf = (cfg.get("networkmodel") or {}).get("prior_file")
    if pf and not Path(str(pf)).is_absolute() and study_prior_file(root, pf) is None:
        warnings.append(f"{CONFIG} [networkmodel] prior_file = {str(pf)!r} is not a file of the study folder that a run "
                        "copies (not under a dot folder or results*); the run looks it up among PhosKinTime's "
                        "shipped files (put the file in the folder to use your own)")
    conditions = sources.read_conditions(data) if data else None
    _check_conditions(conditions, layers)
    ent = pd.concat([v.rows[["id", "protein", "psite", "gene", "ptm"]] for v in layers.values()], ignore_index=True)
    ent = ent.drop_duplicates(subset=["id"]).sort_values("id", kind="stable").reset_index(drop=True)
    return Study(root=root, name=str(st.get("name") or root.name), config_path=conf, config=cfg, mechanism=mech,
                 data=data, network=network, layers=layers, conditions=conditions, kinase_edges=kin, tf_edges=tf,
                 network_record=net_rec, entities=ent, files=folder_files(root), warnings=warnings,
                 unmapped=unmapped, id_table=id_map is not None, tools=tools, tools_found=tools_found,
                 tool_networks=tool_networks,
                 allow_network_mismatch=bool(allow or allow_network_mismatch))


#: where KinOpt and TFOpt write their results in a study folder
RESULT_DIRS = {"kinopt": "results_kinopt", "tfopt": "results_tfopt"}
#: the files of a result there: a run bundle, or the result workbook (common.external_results)
RESULT_PATTERNS = {"kinopt": ("*.kinopt.zip", "kinopt_results.xlsx"), "tfopt": ("*.tfopt.zip", "tfopt_results.xlsx")}


def found_tools(root: Path, named: dict) -> dict:
    """The KinOpt/TFOpt results a study uses without naming them (approved change, owner 2026-12-24).

    For a tool that ``[study]`` does not name, the newest result (by modification time) in the folder's
    ``results_kinopt/`` or ``results_tfopt/``, at any depth: a run bundle (``*.kinopt.zip``, ``*.tfopt.zip``) or the
    result workbook (``kinopt_results.xlsx``, ``tfopt_results.xlsx``). A named result always wins; without one there
    nothing changes. The found result goes through the same network check as a named one (``tool_network.check``).

    Args:
        root (Path): The study folder.
        named (dict): The results ``[study]`` names (``Study.tools``).

    Returns:
        dict: ``{tool: {"path": relative path, "sha256": ..., "how": "found"}}`` for each result found.
    """
    out = {}
    for tool, folder in RESULT_DIRS.items():
        base = root / folder
        if tool in named or not base.is_dir():
            continue
        hits = [p for pat in RESULT_PATTERNS[tool] for p in base.rglob(pat) if p.is_file()]
        if hits:
            newest = max(hits, key=lambda p: (p.stat().st_mtime_ns, p.suffix == ".zip", p.as_posix()))
            out[tool] = {"path": newest.relative_to(root).as_posix(), "sha256": sha256(newest), "how": "found"}
    return out


REFERENCE = "network_reference.json"
REFERENCE_FORMAT = "phoskintime-network-reference/1"
STORAGE = ("copy", "reference")


def _network(root: Path, st: dict, network: Path, *, rebuild: bool):
    """The study's network, its storage and its reference (owner decision 2026-12-22: network by reference).

    ``[study] network_storage = "reference"`` keeps the network's tables out of the run's copy of the folder and so
    out of the bundle: the copy holds ``network/manifest.json`` and ``network_reference.json`` (the sha256 of every
    file and the command that builds the network, ``[study] network_build``). A network whose manifest says
    ``licences.no_redistribution = true`` must be stored so. A folder that has the reference but not the tables (a
    bundle's copy) is rebuilt with the reference's command only when asked (``rebuild``; the command is not run by
    default: it comes with the folder), and the result must match the reference's sha256s.

    Returns:
        tuple: (``ptmweave.read``'s network, storage, the reference record).

    Raises:
        StudyError: An unknown storage, a no_redistribution network stored as a copy, a reference without a build
            command, missing tables without ``rebuild``, a build that fails, or files that differ from the reference.
    """
    import shlex
    import subprocess

    storage = str(st.get("network_storage", "copy"))
    if storage not in STORAGE:
        raise StudyError(f"[study] network_storage = {storage!r}: one of {list(STORAGE)}")
    ref_path = network / REFERENCE
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else None
    if ref is not None and ref.get("format") != REFERENCE_FORMAT:
        raise StudyError(f"{ref_path}: format {ref.get('format')!r}, expected {REFERENCE_FORMAT!r}")
    build = str(st.get("network_build") or (ref or {}).get("build") or "")
    has_tables = any((network / f"edges.{ext}").is_file() for ext in ("parquet", "csv"))
    if not has_tables:
        if ref is None:
            raise StudyError(f"{network}: no edges table and no {REFERENCE}")
        if not build:
            raise StudyError(f"{ref_path}: the network is stored by reference and no build command is given")
        if not rebuild:
            raise StudyError(f"{network}: the network is stored by reference (its tables are not in this folder). "
                             f"Build it with: {build}  (in {root}), or pass rebuild_network=True "
                             "(--rebuild-network) to run that command")
        kept = network / "manifest.json"
        kept_manifest = kept.read_bytes() if kept.is_file() else None  # the copy's manifest, before the build
        res = subprocess.run(shlex.split(build), cwd=root, capture_output=True, text=True)
        if res.returncode != 0:
            raise StudyError(f"network build failed ({res.returncode}): {build}: {res.stderr.strip()[-600:]}")
    else:
        kept_manifest = None
    net = ptmweave.read(network)
    if ref is not None:
        want = ref.get("files_sha256") or {}
        diff = sorted(k for k, v in want.items() if net["files"].get(k) != v)
        if diff == ["manifest.json"] and _same_build(kept_manifest, want["manifest.json"], network / "manifest.json"):
            # a rebuild writes its own build time, `created` (P-19): the folder keeps the reference's manifest, so
            # the next check finds the folder equal to the reference
            (network / "manifest.json").write_bytes(kept_manifest)
            net = ptmweave.read(network)
            diff = sorted(k for k, v in want.items() if net["files"].get(k) != v)
        if diff:
            raise StudyError(f"{network}: {diff} differ from {REFERENCE} (sha256); the network is not the one the "
                             "study was run with")
    licences = net["manifest"].get("licences") or {}
    if licences.get("no_redistribution") and storage != "reference":
        raise StudyError(f"{network}: the network's manifest says no_redistribution; set [study] network_storage = "
                         "\"reference\" (with network_build, the command that builds it) so that the bundle holds "
                         "its manifest, sha256s and build command, not its edges")
    if storage == "reference" and not build:
        raise StudyError("[study] network_storage = \"reference\" needs network_build: the command that builds "
                         "the network folder (for example ptmweave build ... -o network)")
    reference = {"format": REFERENCE_FORMAT, "files_sha256": dict(net["files"]), "build": build or None,
                 "ptmweave_version": net["manifest"].get("ptmweave_version"),
                 "input": net["manifest"].get("input"), "licences": licences}
    return net, storage, reference


def study_prior_file(root: Path, value) -> Path | None:
    """The study folder's own priors file named by ``[networkmodel] prior_file`` (P-23): a relative path to a file
    inside the folder (symbolic links resolved) that a run copies, so not under a dot folder or a top-level
    ``results*`` folder. None for an empty or absolute value or any other name; the engine then looks it up as before
    (next to the run config, else among the shipped files), and ``load`` warns about such a name."""
    if not value or Path(str(value)).is_absolute():
        return None
    base = Path(root).resolve()
    cand = (base / str(value)).resolve()
    if not cand.is_file() or base not in cand.parents:
        return None
    rel = cand.relative_to(base).parts
    if any(p.startswith(".") for p in rel) or rel[0].startswith("results"):
        return None
    return cand


def _same_build(kept: bytes | None, kept_sha256: str, rebuilt: Path) -> bool:
    """Whether a rebuilt network manifest is the reference's but for its build time (``created``): the manifest the
    folder held before the build has the reference's sha256, and the two are equal without ``created``."""
    if kept is None or hashlib.sha256(kept).hexdigest() != kept_sha256 or not rebuilt.is_file():
        return False
    try:
        old, new = json.loads(kept), json.loads(rebuilt.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return False
    old.pop("created", None)
    new.pop("created", None)
    return old == new


def _xlsx_plan(mech: Path, sheets: list) -> list[tuple]:
    """(layer, sheet, site, where) of the layers an xlsx sheet feeds."""
    out = []
    for e in _observables(mech):
        if "bundle" in e:
            continue
        sheet = e.get("sheet", e["layer"])
        if sheet in sheets and sheet not in (sources.META_SHEET, sources.CONDITIONS_SHEET):
            out.append((e["layer"], sheet, LAYERS[e["layer"]], e.get("where")))
    return out


def entities(path) -> list[tuple]:
    """The entity keys of a study's xlsx rows without ``ptm_id`` (the input of ``ptmweave map``)."""
    root = Path(path).expanduser().resolve()
    st, mech, data = _paths(root)
    if data is None:
        return []
    sheets = pd.ExcelFile(data).sheet_names
    out = []
    for _, sheet, site, where in _xlsx_plan(mech, sheets):
        try:
            sources.read_xlsx_sheet(data, sheet, site=site, where=where, entities=out)
        except sources.SourceError as err:
            raise StudyError(str(err)) from None
    return out


def map_ids(path, *, command: str | None = None, mapping_table: str | None = None, offline: bool = False) -> dict:
    """Write ``ids_input.csv`` and run ``ptmweave map`` into ``ids.csv`` (``phoskintime study map``).

    Returns:
        dict: ``{entities, ok, not_ok: {status: n}}``.
    """
    from phoskintime.study import mapping

    root = Path(path).expanduser().resolve()
    st, _, _ = _paths(root)
    ents = entities(root)
    mapping.write_input(root, ents)
    try:
        mapping.run_ptmweave(root, command=command or st.get("ptmweave"), mapping=mapping_table, offline=offline)
        table = mapping.read(root, ents) or {}
    except mapping.MappingError as err:
        raise StudyError(str(err)) from None
    status = pd.Series([v["status"] for v in table.values()], dtype=object).value_counts().to_dict()
    return {"entities": len(table), "ok": int(status.pop("ok", 0)), "not_ok": status}


def _paths(root: Path):
    conf = root / CONFIG
    if not conf.is_file():
        raise StudyError(f"{root}: no {CONFIG}")
    try:
        st = tomllib.loads(conf.read_text(encoding="utf-8")).get("study")
    except tomllib.TOMLDecodeError as err:
        raise StudyError(f"{conf}: {err}") from None
    if not isinstance(st, dict):
        raise StudyError(f"{conf}: no [study] table (phoskintime study init writes one)")
    mech = _rel(root, st.get("mechanism", DEFAULT_MECHANISM), "mechanism", must_exist=True)
    data = _rel(root, st["data"], "data", must_exist=True) if "data" in st else \
        (root / DEFAULT_DATA if (root / DEFAULT_DATA).is_file() else None)
    return st, mech, data


def _id_map(root: Path, data, mech: Path, sheets: list):
    from phoskintime.study import mapping

    if data is None:
        return None
    try:
        return mapping.read(root, entities(root))
    except mapping.MappingError as err:
        raise StudyError(str(err)) from None


def _check_layers(layers: dict[str, Layer]) -> None:
    for v in layers.values():
        rows = v.rows
        if v.name == "phospho":
            two = rows.groupby(["protein", "psite"])["ptm"].nunique()
            if (two > 1).any():
                p, s = two[two > 1].index[0]
                raise StudyError(f"layer 'phospho' ({v.where_from}): site {p} {s} has rows of several PTM types; "
                                 "select one with [[observables]] where = { ptm = \"...\" }")
        key = ["id", "condition", "replicate", "state", "time"]
        dup = rows.duplicated(subset=key, keep=False)
        if dup.any():
            r = rows.loc[dup].iloc[0]
            raise StudyError(f"layer {v.name!r} ({v.where_from}): {int(dup.sum())} rows share an id, condition, "
                             f"replicate and time (e.g. {r['id']} at {r['time']} min); give a replicate column")
        has_rep = rows["replicate"].ne("")
        if has_rep.any() and not has_rep.all():
            raise StudyError(f"layer {v.name!r} ({v.where_from}): some rows have a replicate and some do not")


def _check_conditions(conditions: pd.DataFrame | None, layers: dict[str, Layer]) -> None:
    observed = set().union(*(set(v.rows["condition"]) for v in layers.values()))
    if conditions is None:
        return
    declared = set(map(str, conditions["condition"]))
    missing = sorted(observed - declared)
    if missing:
        raise StudyError(f"conditions sheet: condition(s) {missing} of the data are not declared")
