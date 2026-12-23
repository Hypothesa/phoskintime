"""The model of a finished run in the community standards, as one COMBINE archive (R1-R6, owner decision
PHASE_FINAL_ADD4): ``phoskintime export standards --run <run> --out <dir>``.

The archive ``<out>/<name>.omex`` (``phoskintime.networkmodel.exchange.combine``, pymetadata) holds:

| location | content | tool |
|---|---|---|
| ``./model.xml`` (master) | the SBML model at θ̂, units, SBO terms, MIRIAM annotations, history | sbmlutils, pymetadata (R1, R2) |
| ``./equations.md`` | its ordinary differential equations | sbmlode (R4) |
| ``./diagrams/model_pd.sbgn``, ``model_af.sbgn`` | SBGN Process Description and Activity Flow | libsbgnpy (R3) |
| ``./cellml/model.cellml`` (+ ``.rdf``) | the model in CellML | sbml2cellml, libcellml (R5) |
| ``./experiments/*.json`` | the timecourse at θ̂ and design D5 as sbmlsim simulations | sbmlsim (R6) |
| ``./experiments.sedml`` | the same experiments as SED-ML L1V4, for a COMBINE tool | libsedml (R6, V37) |
| ``./sensitivity/global_<method>.nc`` (+ design) | a global sensitivity (Morris or Sobol) of the species | sbmlsim (R6) |
| ``./petab/`` | the run's PEtab v2 problem at θ̂ (with the measurements) | PEtab, sbmlsim |
| ``./README.md`` | what the files are, how to run them, the tool versions | |

The export checks what it writes: libsbml consistency (all categories) of the SBML, every annotation against the
identifiers.org registry, the SBGN maps (libsbgnpy), the CellML model (libcellml), the SED-ML document (libsedml,
and that its references resolve), the archive (read back), and every
experiment run again in sbmlsim from the extracted archive alone. The checks are written next to the archive,
``<out>/<name>_standards_report.json``; the command exits 1 if one fails.

The global sensitivity is the one part of the archive that is bulk numbers rather than a description: a dense
rectangle of observable x index x parameter x time (448 x 4 x 1094 x 15 values on the 206-gene benchmark model). It is written as
compressed netCDF4 (``SensitivityResult.to_netcdf``, ``exchange.experiments.write_sensitivity``), which stores the
tensor once with its coordinate labels and reads back into sbmlsim (``SensitivityResult.from_netcdf``); on the benchmark
run that file is 0.12 GB, where the long CSV of the same values (three of the four indices) repeated the four labels
per value and was 0.92 GB. The archive's ``README.md`` shows how to open it with and without sbmlsim, as does
``exchange.experiments.SENSITIVITY_SNIPPET``.

The PEtab problem contains the run's measurements: an archive of unpublished data is for local use (``--no-petab``
leaves it out).

See Also:
    - [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)):
      [docs](https://co.mbine.org/standards/omex/)
    - [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)):
      [docs](https://matthiaskoenig.github.io/pymetadata/), [tutorial](https://matthiaskoenig.github.io/pymetadata/omex/)
    - [sbmlode](https://github.com/matthiaskoenig/sbmlode) ([König 2026](https://doi.org/10.5281/zenodo.24778724)):
      [docs](https://matthiaskoenig.github.io/sbmlode/), [tutorial](https://matthiaskoenig.github.io/sbmlode/formats/)
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/experiments/)
    - [SED-ML](https://sed-ml.org/): [specifications](https://sed-ml.org/specifications.html) (Level 1 Version 4);
      written with [libSEDML](https://github.com/fbergmann/libSEDML)
    - [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)):
      [docs](https://petab.readthedocs.io/en/latest/), [tutorial](https://petab.readthedocs.io/en/latest/v2/tutorial/tutorial.html)
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

TOOLS = ("sbmlutils", "pymetadata", "libsbgnpy", "sbmlode", "sbml2cellml", "libcellml", "sbmlsim", "sbmlsim-core",
         "libroadrunner", "python-libsbml", "python-libsedml", "petab")
def _kinetic():
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    t = ParameterTable.default()
    return (tuple(f"{g.sbml}_" for g in t.groups if g.per != "global"),
            tuple(g.sbml for g in t.groups if g.per == "global"))


#: SBML id prefixes of the fitted groups per protein, kinase or site, and the ids of the global ones (the parameter
#: table, model.parameter_table).
KINETIC_PREFIXES, KINETIC_GLOBALS = _kinetic()


def tool_versions() -> dict[str, str]:
    """Installed versions of the standards tools."""
    out = {}
    for name in TOOLS:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def kinetic_parameters(sbml_path) -> list[str]:
    """The model's rate parameters (``ck_*``, ``A_*`` ... ``Dp_*``, ``tf_scale``), which the fit estimates."""
    from phoskintime.networkmodel.exchange.experiments import parameter_values

    return [p for p in parameter_values(sbml_path) if p.startswith(KINETIC_PREFIXES) or p in KINETIC_GLOBALS]


def write_bundle(plan, start, out: Path, *, times, name: str = "model", provenance: dict | None = None,
                 sensitivity: str = "morris", sensitivity_n: int = 16, seed: int = 0, petab_dir: Path | None = None,
                 dense: int = 200, uniprot: bool = True,
                 gene_ontology: bool = True, condition: dict | None = None) -> dict[str, Any]:
    """Write every file of the archive into ``out/<name>/``, the archive ``out/<name>.omex``, and check them.

    Args:
        plan: The reaction plan (``phoskintime.networkmodel.exchange.sbml.make_plan``).
        start: The System the plan was made from.
        out (Path): Output folder.
        times: Observation times of the timecourse and the design.
        name (str): Archive name.
        provenance (dict | None): Written into the SBML notes and the report.
        sensitivity (str): ``"morris"``, ``"sobol"`` or ``"none"``.
        sensitivity_n (int): Morris trajectories or the Sobol base sample (a power of two).
        seed (int): Seed of the sensitivity design.
        petab_dir (Path | None): A PEtab v2 folder to include as ``./petab/``.
        dense (int): Points of the dense grid of the timecourse.
        uniprot (bool): Resolve the proteins' UniProt accessions online (pymetadata's web service and cache).
            False: the cache alone, no request.
        gene_ontology (bool): Check the GO terms against the Gene Ontology (pymetadata/OLS; cached answers are reused).
            False: the terms are reported as unchecked.
        condition (dict | None): The experimental condition of a multi-condition run this archive is of
            (``condition_record``): written into the report and the README. None (one condition): neither changes.

    Returns:
        dict: The report (also written as ``<out>/<name>_standards_report.json``); ``report["ok"]`` is False if a
        check failed.
    """
    from phoskintime.networkmodel.exchange import cellml as cm
    from phoskintime.networkmodel.exchange import combine as cb
    from phoskintime.networkmodel.exchange import experiments as ex
    from phoskintime.networkmodel.exchange import sbgn as sg
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.exchange import sedml as sd
    from phoskintime.networkmodel.exchange import gene_ontology as go
    from phoskintime.networkmodel.exchange import uniprot as up

    root = Path(out) / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    report: dict[str, Any] = {"name": name, "tools": tool_versions(), "provenance": provenance or {}, "checks": {}}
    if condition is not None:
        report["condition"] = dict(condition)
    checks = report["checks"]

    # R1, R2: SBML with units, SBO terms and annotations
    xml = root / "model.xml"
    # the proteins' UniProt accessions (pymetadata's web service and cache); unresolved symbols keep their HGNC
    # symbol alone, and the annotation check below validates whatever was written
    accessions = up.for_plan(plan, online=uniprot, verify=uniprot)
    sbml_val = sm.write_sbml(plan, start, xml, provenance=provenance, uniprot=accessions)
    checks["sbml"] = {"errors": sbml_val["errors"], "warnings": sbml_val["warnings"],
                      "ok": sbml_val["errors"] == 0}
    ann = cb.annotation_report(xml)
    checks["annotations"] = {**ann, "ok": not ann["invalid"]}
    # identifiers.org says a GO id is well formed; OLS says it is a current biological process that GO defines
    checks["gene_ontology"] = go.check(go.model_go_ids(xml), online=gene_ontology)
    report["uniprot"] = {"symbols": len(up.symbols_of(plan)), "annotated": len(accessions), "online": bool(uniprot)}

    # R4: equations
    from sbmlode import OdeSystem

    (root / "equations.md").write_text(OdeSystem.from_sbml(str(xml)).render("markdown"), encoding="utf-8")

    # R3: SBGN
    sbgn = sg.write_sbgn(plan, root / "diagrams", stem="model")
    checks["sbgn"] = {"errors": sbgn["errors"], "warnings": sbgn["warnings"], "ok": not sbgn["errors"]}

    # R5: CellML
    cell = cm.write_cellml(xml, root / "cellml" / "model.cellml")
    checks["cellml"] = {"errors": cell["errors"], "warnings": len(cell["warnings"]),
                        "unconverted": cell["unconverted"], "ok": not cell["errors"]}

    # R6: experiments and global sensitivity
    exp_dir = root / "experiments"
    sims = {"timecourse": ex.timecourse(times, dense=dense), **ex.d5_simulations(xml, times)}
    for key, sim in sims.items():
        ex.write_simulation(sim, exp_dir / f"{key}.json")
    reference = {key: ex.run_experiment(xml, exp_dir / f"{key}.json") for key in sims}

    # the same experiments as SED-ML, next to model.xml so the model's source is "./model.xml" (V37); libsedml runs
    # in a child process and must not be imported here (see the module docstring of exchange.sedml)
    try:
        sed = sd.write_sedml(sims, ex.species_ids(xml), root / "experiments.sedml", model_source="./model.xml",
                             tolerances=ex.TOLERANCES)
    except Exception as exc:  # noqa: BLE001 - reported, not raised: the report names the failure
        checks["sedml"] = {"error": f"{type(exc).__name__}: {exc}", "ok": False}
    else:
        checks["sedml"] = {"errors": sed["errors"], "warnings": sed["warnings"], "messages": sed["messages"],
                           "experiments": len(sed["experiments"]), "uncovered_times": sed["uncovered"],
                           "ok": sed["ok"]}
        report["sedml"] = {"steps": {k: v["steps"] for k, v in sed["experiments"].items()},
                           "uncovered_times": sed["uncovered"]}
    if sensitivity != "none":
        params = kinetic_parameters(xml)
        si, design = ex.global_sensitivity(xml, params, times, method=sensitivity, n=sensitivity_n, seed=seed)
        (root / "sensitivity").mkdir()
        nc = ex.write_sensitivity(si, root / "sensitivity" / f"global_{sensitivity}.nc")
        (root / "sensitivity" / f"global_{sensitivity}_design.json").write_text(json.dumps(design, indent=1,
                                                                                            default=str))
        index_names = sorted({str(name).rsplit(".", 1)[-1] for name in si.ds.data_vars})
        report["sensitivity"] = {"method": sensitivity, "n": sensitivity_n, "parameters": len(params), "seed": seed,
                                 "relative_range": 0.5, "file": f"./sensitivity/{nc.name}",
                                 "compression": ex.SENSITIVITY_COMPRESSION, "bytes": nc.stat().st_size,
                                 "observables": len(si.observables), "indices": index_names,
                                 "dimensions": {str(k): int(v) for k, v in si.ds.sizes.items()},
                                 "values": int(sum(v.size for v in si.ds.data_vars.values()))}

    if petab_dir is not None:
        shutil.copytree(petab_dir, root / "petab")

    readme = _readme(name, sims, sensitivity, petab_dir is not None, report["tools"])
    if condition is not None:
        readme = _condition_readme(readme, condition, petab_dir is not None)
    (root / "README.md").write_text(readme, encoding="utf-8")

    entries = []
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        loc = "./" + f.relative_to(root).as_posix()
        fmt = None
        if f.suffix == ".sbgn":
            fmt = "SBGN"
        elif f.suffix == ".xml" and f.parent.name != "petab" and f.name != "model.xml":
            fmt = "XML"
        elif f.parent.name == "petab" and f.suffix == ".xml":
            fmt = "SBML_L3V2"
        entries.append(cb.Entry(f, loc, fmt, master=(loc == "./model.xml")))
    omex = cb.write_omex(Path(out) / f"{name}.omex", entries)

    # the archive alone: read back, rerun every experiment from its extracted files in sbmlsim
    checks["omex"] = cb.validate_omex(omex)
    checks["omex"]["ok"] = not checks["omex"]["errors"]
    with tempfile.TemporaryDirectory() as tmp:
        from pymetadata.omex import Omex

        o = Omex.from_omex(omex)
        o.to_directory(Path(tmp))
        o.close()
        worst = 0.0
        for key in sims:
            cols, values = ex.run_experiment(Path(tmp) / "model.xml", Path(tmp) / "experiments" / f"{key}.json")
            ref_cols, ref = reference[key]
            if cols != ref_cols or values.shape != ref.shape:
                worst = float("inf")
                continue
            worst = max(worst, float(np.max(np.abs(values - ref) / np.maximum(np.abs(ref), 1e-12))))
        checks["experiments_from_archive"] = {"n": len(sims), "max_rel_diff": worst, "ok": worst <= 1e-12}
        if (Path(tmp) / "experiments.sedml").is_file():
            checks["sedml_from_archive"] = sd.validate_sedml(Path(tmp) / "experiments.sedml")
        if petab_dir is not None:
            checks["petab_from_archive"] = _petab_check(Path(tmp) / "petab" / "problem.yaml")

    report["ok"] = all(c.get("ok", True) for c in checks.values())
    report["archive"] = str(omex)
    (Path(out) / f"{name}_standards_report.json").write_text(json.dumps(report, indent=2, default=str),
                                                             encoding="utf-8")
    return report


def _petab_check(yaml_file: Path) -> dict[str, Any]:
    """Read the archive's PEtab v2 problem with sbmlsim (``PetabReader``: a SimulationExperiment, as a SED-ML parser
    builds one) and simulate each of its experiments."""
    from sbmlsim.fit.petab_v2.reader import PetabReader
    from sbmlsim.simulator import Simulator

    try:
        reader = PetabReader.from_yaml(yaml_file)
        sims = reader.simulations()
        model = reader.model_source(next(iter(reader.models())))
        simulator = Simulator()
        finite = all(bool(np.all(np.isfinite(np.asarray(simulator.simulate(model, sim).values, dtype=float))))
                     for sim in sims.values())
        return {"experiments": len(sims), "finite": finite, "ok": finite and len(sims) > 0}
    except Exception as exc:  # noqa: BLE001 - reported, not raised: the report names the failure
        return {"error": f"{type(exc).__name__}: {exc}", "ok": False}


def _readme(name: str, sims: dict, sensitivity: str, petab: bool, tools: dict) -> str:
    from phoskintime.networkmodel.exchange.credits import TOOLS as TOOLS_CITED
    from phoskintime.networkmodel.exchange.credits import cite
    from phoskintime.networkmodel.exchange.experiments import RUN_SNIPPET, SENSITIVITY_COMPRESSION, SENSITIVITY_SNIPPET

    lines = [
        f"# {name}: a PhosKinTime model in the community standards",
        "",
        "| file | content |",
        "|---|---|",
        "| `model.xml` | the SBML Level 3 Version 2 model (master entry) |",
        "| `equations.md` | its ordinary differential equations (sbmlode) |",
        "| `diagrams/model_pd.sbgn`, `diagrams/model_af.sbgn` | SBGN Process Description and Activity Flow maps |",
        "| `cellml/model.cellml` | the model in CellML 2.0 (sbml2cellml) |",
        f"| `experiments/*.json` | {len(sims)} sbmlsim simulations: `timecourse` and design D5 (`d5_*`: one "
        "parameter halved before the start) |",
        f"| `experiments.sedml` | the same {len(sims)} experiments as SED-ML Level 1 Version 4, for a COMBINE tool "
        "that does not know sbmlsim |",
    ]
    if sensitivity != "none":
        lines.append(f"| `sensitivity/global_{sensitivity}.nc` | global sensitivity ({sensitivity}) of the species "
                     "amounts, each rate parameter uniform within ±50 % of its value, as netCDF4 |")
    if petab:
        lines.append("| `petab/` | the PEtab v2 problem of the fit at θ̂, with the measurements; sbmlsim reads it "
                     "(`sbmlsim.fit.petab_v2.reader.PetabReader.from_yaml`) |")
    if sensitivity != "none":
        lines += [
            "",
            "## The global sensitivity",
            "",
            f"`sensitivity/global_{sensitivity}.nc` holds the {sensitivity.capitalize()} indices of every species "
            "amount: a dense rectangle of **observable x index x parameter x time**, written as **netCDF4** (HDF5) "
            f"with its coordinate labels, compressed with **{SENSITIVITY_COMPRESSION}** (a filter of HDF5 itself, "
            "so no plugin is needed to read it).",
            "",
            "- the dimensions are `parameter` (the rate parameter varied, labelled with its SBML id) and `time` "
            "(the observation times of the run, in the model's time unit);",
            "- a variable is named `y_<species>.<index>`: the index of that species' amount over "
            "`(parameter, time)`. For Morris the indices are `mu_star` (the mean absolute elementary effect - the "
            "ranking of influence), `mu` (the mean signed effect), `sigma` (its standard deviation, large where the "
            "effect is non-linear or interacting) and `mu_star_conf` (the bootstrap confidence half-width of "
            "`mu_star`). For Sobol they are `S1`, `ST` and their `_conf`. `mu`, `mu_star`, `sigma` and "
            "`mu_star_conf` carry the unit of the observable; `S1` and `ST` are dimensionless;",
            "- sbmlsim gathers the variables of one shape into one array `_sbmlsim_stack0` over a dimension "
            "`_sbmlsim_variable0` whose labels are those names (it does this from eight such variables on, so a "
            "small model keeps one named variable per observable and index). That is ordinary netCDF either way: "
            "an array over a dimension of names, which every reader reads;",
            "- the file's `sbmlsim` attribute is the result's own attributes as JSON: the method, its options, the "
            "units and the provenance of the scan - without the sampled value of every parameter at every point of "
            "the design, which would be two thirds of the file and which the design record reproduces. "
            "`sensitivity/global_" + sensitivity + "_design.json` is that record.",
            "",
            "```python",
            SENSITIVITY_SNIPPET.rstrip(),
            "```",
            "",
            "`ncdump -h sensitivity/global_" + sensitivity + ".nc` prints the dimensions, variables and attributes "
            "without any Python; R reads the file with `ncdf4` (`nc_open`, `ncvar_get`) or `RNetCDF`, MATLAB with "
            "`ncinfo`/`ncread`, Julia with `NCDatasets.jl`, and any HDF5 library (`h5py`, `h5ls`) reads it as HDF5. "
            "There is no CSV of these values: the long table repeated the four labels for every one of them and was "
            "about eight times the size of this file.",
        ]
    lines += [
        "",
        "## Running an experiment",
        "",
        "sbmlsim reads the simulations without PhosKinTime:",
        "",
        "```python",
        RUN_SNIPPET.rstrip(),
        "```",
        "",
        "## The SED-ML document",
        "",
        "`experiments.sedml` describes the same experiments for a COMBINE tool: one model per experiment (its source "
        "is `./model.xml`; a D5 experiment adds one `changeAttribute` on the perturbed parameter's `@value`), a "
        "`uniformTimeCourse` with CVODE and this archive's tolerances, a `task`, and a `report` of time and the "
        "species amounts.",
        "",
        "Two things SED-ML Level 1 Version 4 cannot say about these experiments, and so are not written as something "
        "else:",
        "",
        "- its output grid is uniform, while the experiments output at the run's observation times (and, for "
        "`timecourse`, a dense plotting grid). Each `uniformTimeCourse` uses the coarsest uniform grid that contains "
        "every output time of its experiment and says so in its notes; where no such grid was within reach, the note "
        "names the times it omits. `experiments/*.json` stays the exact definition of the output times.",
        "- the report lists time and the species amounts; sbmlsim running the JSON returns libRoadRunner's whole "
        "selection, including reaction fluxes, which have no portable SED-ML target.",
        "",
        "## Tools and how to cite them",
        "",
        *[f"- {cite(dist)}" for dist in TOOLS_CITED],
        "",
        "Exported by PhosKinTime (`phoskintime export standards`).",
    ]
    return "\n".join(lines) + "\n"


def _condition_readme(readme: str, condition: dict, petab: bool) -> str:
    """The README of a condition's archive: ``readme`` with a section on the condition after its title."""
    lines = [
        "",
        f"## Condition `{condition['id']}`",
        "",
        f"This archive is of one experimental condition, `{condition['id']}`, of a run over "
        f"{len(condition.get('conditions', ()))} conditions ({', '.join(f'`{c}`' for c in condition.get('conditions', ()))}). "
        "`model.xml` is the fitted model at the shared θ̂ with this condition's own kinase drive, initial state "
        "and declared perturbations applied"
        + (f" ({'; '.join(condition['perturbations'])})" if condition.get("perturbations") else "")
        + "; the experiments run on the condition's own time axis.",
    ]
    if petab:
        lines += ["", "`petab/` is the run's whole multi-condition PEtab problem (one PEtab condition per "
                      "experimental condition, every kinetic parameter shared), not this condition's alone."]
    head, _, rest = readme.partition("\n")
    return head + "\n" + "\n".join(lines) + "\n" + rest


def _provenance(run: Path) -> dict[str, str]:
    """What the archive's model records about the run it came from (``build_model``'s ``provenance``).

    The run folder, and every input with its SHA-256 as the run itself recorded it in ``metadata.json``
    (``phoskintime.common.results.describe_inputs``). The hashes go into the SBML model's notes, so the archive says
    which files the model was fitted to without the run folder beside it.

    Args:
        run (Path): The finished run directory.

    Returns:
        dict[str, str]: ``{"run": ..., "input <file name> (sha256)": <hash>, ...}``; the inputs are left out when the
        run has no ``metadata.json``, it is unreadable, or no input recorded a hash.
    """
    out: dict[str, str] = {"run": str(run)}
    meta = Path(run) / "metadata.json"
    if not meta.is_file():
        return out
    try:
        recorded = json.loads(meta.read_text(encoding="utf-8")).get("inputs", [])
    except (OSError, ValueError):  # unreadable or not JSON: provenance is reported, never fatal to the export
        return out
    for item in recorded:
        if isinstance(item, dict) and item.get("sha256") and item.get("path"):
            out[f"input {Path(str(item['path'])).name} (sha256)"] = str(item["sha256"])
    return out


class ConditionError(ValueError):
    """An export asked of a multi-condition run without the condition, or with one the run does not have."""


def run_conditions(run) -> tuple[str, ...]:
    """The experimental conditions of a finished run when it has several, else ``()``.

    Read from the run's ``metadata.json`` (``conditions_run["ids"]``, written by the runner for a multi-condition
    run), else from ``model/conditions.tsv`` (``conditionName``), which only a multi-condition run writes. Neither
    rebuilds the problem.

    Args:
        run (Path): The finished run folder.

    Returns:
        tuple[str, ...]: The condition ids in the run's order; empty for a run of one condition.
    """
    run = Path(run)
    ids: list[str] = []
    try:
        meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        ids = [str(c) for c in ((meta.get("conditions_run") or {}).get("ids") or ())]
    except (OSError, ValueError, AttributeError):
        ids = []
    if not ids and (run / "model" / "conditions.tsv").is_file():
        import pandas as pd

        try:
            table = pd.read_csv(run / "model" / "conditions.tsv", sep="\t", dtype=str)
            col = "conditionName" if "conditionName" in table.columns else "conditionId"
            ids = [str(c) for c in table[col]]
        except (OSError, ValueError, KeyError):
            ids = []
    return tuple(ids) if len(ids) > 1 else ()


def require_condition(run, condition, what: str) -> str | None:
    """Check the ``condition`` an export of ``run`` was asked for, and return it.

    A run of one condition takes no condition (``None``: the export as it always was). A multi-condition run has no
    single model, data set or time axis, so its exports are written per condition and need one.

    Args:
        run (Path): The finished run folder.
        condition (str | None): The condition asked for.
        what (str): The export, for the message (``"the COMBINE archive"``).

    Returns:
        str | None: The condition id, or None for a run of one condition.

    Raises:
        ConditionError: A multi-condition run without a condition, a condition the run does not have, or a
            condition asked of a run of one condition.
    """
    ids = run_conditions(run)
    if condition is None:
        if ids:
            raise ConditionError(
                f"{Path(run).name}: a run over {len(ids)} experimental conditions ({', '.join(ids)}) has one model "
                f"per condition, so {what} is written per condition: pass condition=<id> (one of {', '.join(ids)})")
        return None
    if not ids:
        raise ConditionError(f"{Path(run).name}: a run of one condition takes no condition (got {condition!r}); "
                             "leave condition=None")
    if str(condition) not in ids:
        raise ConditionError(f"{Path(run).name}: no condition {condition!r}; the run's conditions are "
                             f"{', '.join(ids)}")
    return str(condition)


def condition_plan(run, condition):
    """The reaction plan of one condition of a finished multi-condition run at its fitted θ̂.

    ``exchange.sbml.plan_at`` for the condition's own System (``run.conditions_run.parts``): the shared θ̂ unpacked
    in the condition objective's coordinates, the condition's kinase drive and initial state, and its declared
    parameter perturbations (``data.conditions.apply_overrides``) applied to the System and to the fitted values the
    plan is written from -- what ``Objective.trajectory`` of that condition integrates
    (``run.conditions_run.system_at``).

    Args:
        run (Path): The finished run folder.
        condition (str): The condition id.

    Returns:
        SimpleNamespace: ``plan``, ``start`` (the System at the condition's start state), ``fitted`` (by group, the
        perturbations applied), ``problem``, ``condition`` (its ``Condition``), ``part`` (its objective),
        ``times`` (its own solver times, sorted), ``perturbed`` (``{SBML id: (pf, pa)}``: the condition's change
        ``x * pf + pa`` of each parameter it perturbs, ``exchange.petab_conditions.perturbation_values``) and
        ``record`` (``condition_record``).

    Raises:
        ModelSpecError: If the fit has not finished.
        ConditionError: The run has no such condition.
    """
    from types import SimpleNamespace

    from phoskintime.networkmodel.data.conditions import apply_overrides
    from phoskintime.networkmodel.exchange.petab import name_map_of
    from phoskintime.networkmodel.exchange.petab_conditions import perturbation_values
    from phoskintime.networkmodel.exchange.sbml import make_plan
    from phoskintime.networkmodel.fit.problem import ModelSpecError, load_problem
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.run.conditions_run import parts
    from phoskintime.networkmodel.run.run_settings import load_run_settings
    from phoskintime.networkmodel.sim.simulate_sbml import _DataStart, _RestStart

    run = Path(run)
    P.set_mode_from_run(run)
    problem = load_problem(run)
    if problem.theta_hat is None:
        raise ModelSpecError(f"{run}: the fit has not finished (no model_spec/theta_hat.npy)")
    all_parts = parts(problem)
    ids = [str(cond.id) for cond, _part, _ov in all_parts]
    if str(condition) not in ids:
        raise ConditionError(f"{run.name}: no condition {condition!r}; the run's conditions are {', '.join(ids)}")
    k = ids.index(str(condition))
    cond, part, overrides = all_parts[k]
    eff = load_run_settings(run)
    theta = np.asarray(problem.theta_hat, dtype=float)
    with part.P.using_coordinates(part.coords):
        fitted = unpack_params(theta[: part.n_model], part.layout)
    sys_obj = part.sys.private()   # a copy of the condition's own System: this export reads it throughout
    sys_obj.update(**fitted)
    apply_overrides(sys_obj, overrides)
    # the plan writes each parameter's value from ``fitted``: the same overrides on a copy of each perturbed group
    held = SimpleNamespace(**{g: np.array(fitted[g], dtype=float, copy=True) for g in {o[0] for o in overrides}})
    apply_overrides(held, overrides)
    for group, values in vars(held).items():
        if np.shape(values) != np.shape(getattr(sys_obj, group)) or not np.array_equal(values,
                                                                                         getattr(sys_obj, group)):
            raise RuntimeError(f"condition {cond.id}: the perturbed {group} of the plan is not the System's")
        fitted[group] = values
    rest = str(getattr(sys_obj, "ic_policy", "data")) == "steady_state_all"
    start = _RestStart(sys_obj) if rest else _DataStart(sys_obj)
    plan = make_plan(start, fitted, drive_extrapolation=eff.get("drive_extrapolation"),
                     drive_baseline_tau=eff.get("drive_baseline_tau"), model_code=int(eff.get("model_code", 0)))
    triples = [(cid, p, ov) for cid, (_c, p, ov) in zip(ids, all_parts)]
    perturbed = {}
    for pid, values in perturbation_values(problem, triples, name_map_of(problem)).items():
        pf, pa = (float(v) for v in values[k])
        if (pf, pa) != (1.0, 0.0):
            perturbed[pid] = (pf, pa)
    times = sorted({float(t) for t in np.asarray(part.time_grid, dtype=float)})
    return SimpleNamespace(plan=plan, start=start, fitted=fitted, problem=problem, condition=cond, part=part,
                           times=times, perturbed=perturbed, record=condition_record(cond, ids, perturbed, times))


def condition_record(cond, ids, perturbed: dict, times) -> dict:
    """What an export of one condition records about it: its id, description, stimulus and declared
    perturbations, the run's conditions, the SBML parameters it perturbs (``{id: [pf, pa]}``) and its number of
    solver times."""
    return {"id": str(cond.id), "description": str(getattr(cond, "description", "") or ""),
            "stimulus": str(getattr(cond, "stimulus", "") or ""),
            "perturbations": [_perturbation_text(p) for p in getattr(cond, "perturbations", ()) or ()],
            "conditions": [str(c) for c in ids],
            "perturbed_parameters": {pid: list(v) for pid, v in perturbed.items()},
            "n_times": len(times)}


def _perturbation_text(p) -> str:
    """A declared perturbation in one line: its kind and the fields it sets (``inhibit: target=K2, fraction=0.6``)."""
    from dataclasses import asdict, fields, is_dataclass

    if not is_dataclass(p):
        return str(p)
    defaults = {f.name: f.default for f in fields(p)}
    shown = [f"{key}={value}" for key, value in asdict(p).items()
             if key != "kind" and value not in (None, "") and value != defaults.get(key)]
    return f"{p.kind}: " + ", ".join(shown) if shown else str(p.kind)


def export(run: Path, out: Path, *, sensitivity: str = "morris", sensitivity_n: int = 16, petab: bool = True,
           overwrite: bool = False, uniprot: bool = True, gene_ontology: bool = True,
           condition: str | None = None) -> dict[str, Any]:
    """Export a finished run (see the module docstring).

    A run over several experimental conditions is exported per condition (``condition``): the archive's model is the
    condition's own at θ̂ (``condition_plan``: its drive, initial state and declared perturbations), its experiments
    run on the condition's own solver times, and ``petab/`` is the run's whole multi-condition PEtab problem (the
    README and the report say so). The report then carries ``condition`` (``condition_record``).

    Args:
        run (Path): The finished run folder.
        out (Path): The output folder.
        sensitivity (str): ``"morris"``, ``"sobol"`` or ``"none"``.
        sensitivity_n (int): Morris trajectories or the Sobol base sample.
        petab (bool): Include the PEtab problem (with the measurements).
        overwrite (bool): Replace an existing archive.
        uniprot (bool): Resolve the UniProt accessions online.
        gene_ontology (bool): Check the GO terms online.
        condition (str | None): The condition of a multi-condition run; None for a run of one condition, whose
            export is unchanged.

    Returns:
        dict: The report (``write_bundle``).

    Raises:
        SystemExit: If the archive exists without ``overwrite``.
        ConditionError: A multi-condition run without ``condition``, or a condition the run does not have.
    """
    from phoskintime.networkmodel.exchange import petab as pt
    from phoskintime.networkmodel.exchange.sbml import fitted_plan

    run, out = Path(run).resolve(), Path(out).resolve()
    condition = require_condition(run, condition, "the COMBINE archive (standards export)")
    name = "phoskintime_model"
    if (out / f"{name}.omex").exists() and not overwrite:
        raise SystemExit(f"{out / (name + '.omex')} exists; use --overwrite")
    record = None
    if condition is None:
        plan, start, _fitted, problem = fitted_plan(run)
        times = sorted({float(t) for t in np.asarray(problem.solver_times, dtype=float)})
    else:
        made = condition_plan(run, condition)
        plan, start, problem, times, record = made.plan, made.start, made.problem, made.times, made.record
    seed = int(getattr(problem, "seed", 0) or 0)
    provenance = _provenance(run)
    if condition is not None:
        provenance["condition"] = condition
    with tempfile.TemporaryDirectory() as tmp:
        petab_dir = None
        if petab:
            v1 = Path(tmp) / "v1"
            pt.export(run, v1, overwrite=True)
            petab_dir = Path(tmp) / "petab"
            pt.convert(v1, petab_dir)
        if record is not None:
            record["petab"] = "the run's whole multi-condition problem" if petab_dir is not None else "not included"
        return write_bundle(plan, start, out, times=times, name=name, provenance=provenance,
                            sensitivity=sensitivity, sensitivity_n=sensitivity_n, seed=seed, petab_dir=petab_dir,
                            uniprot=uniprot, gene_ontology=gene_ontology,
                            **({"condition": record} if record is not None else {}))


def main(argv=None) -> int:
    """Command-line entry point; prints the checks and the archive path. Exit code 1 if a check failed."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sensitivity", choices=("morris", "sobol", "none"), default="morris")
    ap.add_argument("--sensitivity-n", type=int, default=16,
                    help="Morris trajectories, or the Sobol base sample (a power of two)")
    ap.add_argument("--no-petab", action="store_true", help="leave the PEtab problem (with the measurements) out")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-uniprot", action="store_true",
                    help="do not look the proteins' UniProt accessions up; they keep their HGNC symbol alone")
    ap.add_argument("--no-gene-ontology", action="store_true",
                    help="do not check the GO terms against the Gene Ontology; they are reported as unchecked")
    ap.add_argument("--condition", default=None,
                    help="the experimental condition of a multi-condition run (its archive is written per condition)")
    args = ap.parse_args(argv)
    rep = export(args.run, args.out, sensitivity=args.sensitivity, sensitivity_n=args.sensitivity_n,
                 petab=not args.no_petab, overwrite=args.overwrite, uniprot=not args.no_uniprot,
                 gene_ontology=not args.no_gene_ontology,
                 **({"condition": args.condition} if args.condition is not None else {}))
    print(json.dumps({"archive": rep["archive"], "ok": rep["ok"],
                      "checks": {k: v.get("ok") for k, v in rep["checks"].items()}}, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
