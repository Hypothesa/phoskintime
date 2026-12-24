"""Write a loaded study as the engine's inputs and a run config (``<run>/study/``).

The engine reads its own input formats, so a study run is a run of those files, bit for bit the engine every other
run uses:

```
<run>/study/
  study.json          # the study's record: label, layers, conversions, the network adapter, sha256 of each file
  folder/             # the study folder as it was read
  inputs/ms.csv       # GeneID, Psite, [Condition], [Replicate], [State], one column per time in minutes
  inputs/rna.csv      # GeneID, [Condition], [Replicate], times
  inputs/kinase_net.csv, inputs/tf_net.csv, [inputs/tf_signs.csv], [inputs/conditions.csv]
  inputs/entities.csv # id, protein, psite, gene, ptm: the canonical ids and their display names
  config.toml         # the study's config.toml, [networkmodel] input keys set to these files
```

The run config is the study's own ``config.toml`` with only these keys set (each recorded in ``study.json``
``config_set``): the inputs (``kinase_net``, ``tf_net``, ``ms``, ``rna``, ``conditions``, ``collectri``; ``kinopt`` and
``tfopt`` empty), ``mechanism``, ``time_unit = "min"``, ``output_dir``, the time grids (``[networkmodel.timepoints]``,
the data's own times) and, for a study without a network, ``entities_from = "data"``. A study config that sets one
of these keys itself is an error: the study folder decides them.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tomlkit

from phoskintime.networkmodel.data.time_columns import format_time
from phoskintime.study.folder import REFERENCE, Study, StudyError, folder_files

#: [networkmodel] keys the study sets (a study config must not set them)
SET_KEYS = ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt", "conditions", "collectri", "mechanism",
            "time_unit", "output_dir", "dataset_manifest", "noise_sd_file", "allow_network_mismatch")


def _wide(rows: pd.DataFrame, key: list[str], times: list[float], *, cond: bool, rep: bool, state: bool):
    cols = [*key, *(["condition"] if cond else []), *(["replicate"] if rep else []), *(["state"] if state else [])]
    w = rows.pivot_table(index=cols, columns="time", values="value", aggfunc="first", sort=True)
    w = w.reindex(columns=times)
    w.columns = [format_time(t) for t in w.columns]
    return w.reset_index()


def _grid(*frames) -> list[float]:
    t = sorted({float(x) for f in frames if f is not None for x in f["time"]})
    return t


def write_inputs(study: Study, folder: Path) -> dict:
    """The engine's input files of a study, in ``folder``; returns ``{key: path or ""}`` and the grids."""
    folder.mkdir(parents=True, exist_ok=True)
    L = study.layers
    prot, pho, rna = L.get("protein"), L.get("phospho"), L.get("mrna")
    prot_rows = prot.rows if prot else None
    pho_rows = pho.rows if pho else None
    rna_rows = rna.rows if rna else None
    every = [r for r in (prot_rows, pho_rows, rna_rows) if r is not None]
    cond = study.conditions is not None or any(r["condition"].ne("default").any() for r in every)
    out = {}
    ms_frames = [r for r in (prot_rows, pho_rows) if r is not None]
    grid_ms = _grid(*ms_frames) if ms_frames else _grid(*every)
    if ms_frames:
        rep = any(r["replicate"].ne("").any() for r in ms_frames)
        state = any(r["state"].ne("").any() for r in ms_frames)
        ms = pd.concat(ms_frames, ignore_index=True)
        w = _wide(ms, ["protein", "psite"], grid_ms, cond=cond, rep=rep, state=state)
        w = w.rename(columns={"protein": "GeneID", "psite": "Psite", "condition": "Condition",
                              "replicate": "Replicate", "state": "State"})
        out["ms"] = folder / "ms.csv"
        w.to_csv(out["ms"], index=False)
    else:
        raise StudyError("a study needs protein or phospho data (the MS input of the engine)")
    if rna_rows is not None:
        rep = rna_rows["replicate"].ne("").any()
        w = _wide(rna_rows, ["protein"], _grid(rna_rows), cond=cond, rep=rep, state=False)
        w = w.rename(columns={"protein": "GeneID", "condition": "Condition", "replicate": "Replicate"})
        out["rna"] = folder / "rna.csv"
        w.to_csv(out["rna"], index=False)
    else:
        out["rna"] = ""
    out["kinase_net"] = folder / "kinase_net.csv"
    study.kinase_edges[["GeneID", "Psite", "Kinase"]].to_csv(out["kinase_net"], index=False)
    out["tf_net"] = folder / "tf_net.csv"
    study.tf_edges[["Source", "Target"]].to_csv(out["tf_net"], index=False)
    out["collectri"] = ""
    # the network's signs, in the CollecTRI layout; a network without TF edges gets the empty table (there is no edge
    # to sign, and tf_sign_source = "network" must not ask for a CollecTRI file then)
    if not len(study.tf_edges) or "Sign" in study.tf_edges:
        s = pd.to_numeric(study.tf_edges["Sign"] if "Sign" in study.tf_edges else pd.Series(dtype=float),
                          errors="coerce").fillna(0).astype(int)
        signs = pd.DataFrame({"source_genesymbol": study.tf_edges["Source"],
                              "target_genesymbol": study.tf_edges["Target"],
                              "is_stimulation": (s > 0).astype(int), "is_inhibition": (s < 0).astype(int)})
        out["collectri"] = folder / "tf_signs.csv"
        signs.to_csv(out["collectri"], index=False)
    out["conditions"] = ""
    if study.conditions is not None:
        out["conditions"] = folder / "conditions.csv"
        study.conditions.to_csv(out["conditions"], index=False)
    sd_rows = [r.rows.assign(layer=name) for name, r in L.items() if "sd" in r.rows.columns
               and np.isfinite(r.rows["sd"].to_numpy(float)).any()]
    if sd_rows:  # the observations' own sd (noise = "data"), long, minutes, linear fold-change scale
        sd = pd.concat(sd_rows, ignore_index=True)[["layer", "protein", "psite", "condition", "replicate", "state",
                                                    "time", "sd"]]
        out["noise_sd_file"] = folder / "noise_sd.csv"
        sd.to_csv(out["noise_sd_file"], index=False)
    study.entities.to_csv(folder / "entities.csv", index=False)
    grids = {"protein": grid_ms,
             "phospho_protein": _grid(pho_rows) if pho_rows is not None else grid_ms,
             "rna": _grid(rna_rows) if rna_rows is not None else grid_ms}
    return {"files": out, "grids": grids}


def study_prior_file(root: Path, value) -> Path | None:
    """The study folder's own priors file named by ``[networkmodel] prior_file``: a relative path that is a file in
    the folder; None for an empty or absolute value, or a name the folder does not have (the engine then looks it up
    as before: next to the run config, else among the shipped files; ``folder.load`` warns about the latter)."""
    if not value or Path(str(value)).is_absolute():
        return None
    cand = (Path(root) / str(value)).resolve()
    return cand if cand.is_file() and Path(root).resolve() in cand.parents else None


def run_config(study: Study, inputs: dict, *, output_dir: Path) -> tuple[str, dict]:
    """The run config text (the study's config.toml with the study's keys set) and the keys set."""
    doc = tomlkit.parse(study.config_path.read_text(encoding="utf-8"))
    nm = doc.get("networkmodel")
    if nm is None:
        nm = tomlkit.table()
        doc["networkmodel"] = nm
    clash = sorted(k for k in SET_KEYS if k in nm)
    if clash:
        raise StudyError(f"{study.config_path} [networkmodel]: {clash} are set by the study folder (its data, "
                         "mechanism and network); remove them")
    if "timepoints" in nm:
        raise StudyError(f"{study.config_path}: [networkmodel.timepoints] is set by the study (the data's own times); "
                         "remove it")
    ent = nm.get("entities_from")
    if study.no_network and ent is not None and str(ent) != "data":
        raise StudyError(f"{study.config_path}: entities_from = {ent!r} in a study without a network; a model "
                         "without a network takes its proteins and sites from the data (entities_from = \"data\")")
    f = inputs["files"]
    setting = {k: (str(v) if v else "") for k, v in f.items()}
    setting.update({"kinopt": str(study.tools.get("kinopt", "")), "tfopt": str(study.tools.get("tfopt", "")),
                    "mechanism": str(study.mechanism), "time_unit": "min", "output_dir": str(output_dir)})
    if "kinopt_run_dir" in study.tools:
        if "kinopt_run_dir" in nm:
            raise StudyError(f"{study.config_path}: kinopt_run_dir is set in [study] and in [networkmodel]; keep one")
        setting["kinopt_run_dir"] = str(study.tools["kinopt_run_dir"])
    if study.no_network:
        setting["entities_from"] = "data"
    prior = study_prior_file(study.root, nm.get("prior_file"))
    if prior is not None:  # the study's own priors file, as the run copies it (P-23)
        setting["prior_file"] = str(output_dir / "study" / "folder" / prior.relative_to(study.root))
    setting["allow_network_mismatch"] = bool(study.allow_network_mismatch)  # [study] or the argument (tool_network)
    for k, v in setting.items():
        nm[k] = v
    tp = tomlkit.table()
    for k, v in inputs["grids"].items():
        tp[k] = [float(x) for x in v]
    nm["timepoints"] = tp
    if "study" in doc:  # the run config's own record; the engine does not read [study]
        del doc["study"]
    return tomlkit.dumps(doc), {**setting, "timepoints": inputs["grids"]}


def materialize(study: Study, run_dir) -> Path:
    """Write ``<run_dir>/study/`` (inputs, run config, the folder copy, ``study.json``); returns the run config.

    Raises:
        StudyError: The run folder already holds another study's files, or the config sets a study key.
    """
    run_dir = Path(run_dir).expanduser().resolve()
    sd = run_dir / "study"
    if sd.exists():
        old = sd / "study.json"
        if not old.is_file() or json.loads(old.read_text(encoding="utf-8")).get("files_sha256") != study.files:
            raise StudyError(f"{sd} exists and is not this study's; choose another output folder")
        shutil.rmtree(sd)
    sd.mkdir(parents=True)
    inputs = write_inputs(study, sd / "inputs")
    text, setting = run_config(study, inputs, output_dir=run_dir)
    conf = sd / "config.toml"
    conf.write_text(text, encoding="utf-8")
    by_ref = (study.network_record or {}).get("storage") == "reference"
    net_dir = study.network.resolve() if study.network is not None else None

    def _left_out(d, n):  # network by reference: only the manifest of the network folder is copied
        return by_ref and Path(d).resolve() == net_dir and n not in ("manifest.json", REFERENCE)

    shutil.copytree(study.root, sd / "folder",
                    ignore=lambda d, names: [n for n in names if n.startswith(".") or
                                             (Path(d).resolve() == study.root and n.startswith("results"))
                                             or (Path(d) / n).resolve() == run_dir or _left_out(d, n)])
    copied = folder_files(sd / "folder")
    expected = study.files
    if by_ref:
        rel = net_dir.relative_to(study.root).as_posix()
        expected = {k: v for k, v in study.files.items()
                    if not (k.startswith(rel + "/") and k.rsplit("/", 1)[-1] not in ("manifest.json", REFERENCE))}
    if copied != expected:
        raise StudyError(f"{study.root}: the folder changed while it was copied; run again")
    if by_ref:  # the tables' sha256 and the command that builds them, in place of the tables
        ref_file = sd / "folder" / net_dir.relative_to(study.root) / REFERENCE
        ref_file.write_text(json.dumps(study.network_record["reference"], indent=1) + "\n", encoding="utf-8")
    rec = study.record()
    rec["config_set"] = {k: (Path(v).relative_to(sd).as_posix() if isinstance(v, str) and v.startswith(str(sd))
                             else v) for k, v in setting.items() if k != "output_dir"}
    rec["inputs_sha256"] = folder_files(sd / "inputs")
    (sd / "study.json").write_text(json.dumps(rec, indent=1, default=_json_default) + "\n", encoding="utf-8")
    return conf


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
