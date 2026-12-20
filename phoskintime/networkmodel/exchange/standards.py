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
rectangle of observable x index x parameter x time (448 x 4 x 1094 x 15 values on the TNBC model). It is written as
compressed netCDF4 (``SensitivityResult.to_netcdf``, ``exchange.experiments.write_sensitivity``), which stores the
tensor once with its coordinate labels and reads back into sbmlsim (``SensitivityResult.from_netcdf``); on the TNBC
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
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25298577)):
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
                 gene_ontology: bool = True) -> dict[str, Any]:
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

    (root / "README.md").write_text(_readme(name, sims, sensitivity, petab_dir is not None, report["tools"]),
                                    encoding="utf-8")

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


def export(run: Path, out: Path, *, sensitivity: str = "morris", sensitivity_n: int = 16, petab: bool = True,
           overwrite: bool = False, uniprot: bool = True, gene_ontology: bool = True) -> dict[str, Any]:
    """Export a finished run (see the module docstring).

    Raises:
        SystemExit: If the archive exists without ``overwrite``.
    """
    from phoskintime.networkmodel.exchange import petab as pt
    from phoskintime.networkmodel.exchange.sbml import fitted_plan

    run, out = Path(run).resolve(), Path(out).resolve()
    name = "phoskintime_model"
    if (out / f"{name}.omex").exists() and not overwrite:
        raise SystemExit(f"{out / (name + '.omex')} exists; use --overwrite")
    plan, start, _fitted, problem = fitted_plan(run)
    times = sorted({float(t) for t in np.asarray(problem.solver_times, dtype=float)})
    seed = int(getattr(problem, "seed", 0) or 0)
    provenance = _provenance(run)
    with tempfile.TemporaryDirectory() as tmp:
        petab_dir = None
        if petab:
            v1 = Path(tmp) / "v1"
            pt.export(run, v1, overwrite=True)
            petab_dir = Path(tmp) / "petab"
            pt.convert(v1, petab_dir)
        return write_bundle(plan, start, out, times=times, name=name, provenance=provenance,
                            sensitivity=sensitivity, sensitivity_n=sensitivity_n, seed=seed, petab_dir=petab_dir,
                            uniprot=uniprot, gene_ontology=gene_ontology)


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
    args = ap.parse_args(argv)
    rep = export(args.run, args.out, sensitivity=args.sensitivity, sensitivity_n=args.sensitivity_n,
                 petab=not args.no_petab, overwrite=args.overwrite, uniprot=not args.no_uniprot,
                 gene_ontology=not args.no_gene_ontology)
    print(json.dumps({"archive": rep["archive"], "ok": rep["ok"],
                      "checks": {k: v.get("ok") for k, v in rep["checks"].items()}}, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
