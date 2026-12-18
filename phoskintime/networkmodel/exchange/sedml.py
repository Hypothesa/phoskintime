"""The archive's experiments as one SED-ML Level 1 Version 4 document (R6, KNOWN_ISSUES V37).

``write_sedml`` turns the very simulations the archive already carries
(``phoskintime.networkmodel.exchange.experiments``: ``timecourse`` and the design D5 perturbations, written as sbmlsim
JSON) into SED-ML, so a COMBINE tool that does not know sbmlsim finds the experiments in the archive. The SED-ML and
the JSON are two descriptions of one set of experiments; the JSON stays the definition sbmlsim reruns.

What the document holds, per experiment:

- a ``model`` whose ``source`` is the archive's own SBML file, with language ``urn:sedml:language:sbml.level-3.version-2``;
- for a D5 experiment, one ``changeAttribute`` on that model: the perturbed parameter's ``@value``, as an XPath into
  the SBML (``/sbml:sbml/sbml:model/sbml:listOfParameters/sbml:parameter[@id='...']/@value``). The experiments change
  constant parameters before the model is initialised (``Simulation.preinit_changes``), which is exactly what a
  ``changeAttribute`` on the model definition means, so the encoding is exact;
- a ``uniformTimeCourse`` with the CVODE algorithm (KISAO:0000019) and the archive's integrator tolerances
  (KISAO:0000209, KISAO:0000211);
- a ``task`` binding the two, and a ``report`` of time and the model's species amounts.

**What SED-ML L1V4 cannot say about these experiments** (stated here, in the document's own notes and in the archive's
README, rather than silently encoded as something else):

- *Irregular output times.* A ``uniformTimeCourse`` is the only time course of L1V4 and its output grid is uniform;
  the experiments output at the run's observation times (and, for ``timecourse``, a dense plotting grid as well),
  which is not a uniform grid. ``uniform_grid`` therefore takes the coarsest uniform grid on ``[0, T]`` that contains
  every output time of the experiment - a superset, so no requested time is lost - and ``covers`` says whether that
  grid was reached within ``max_steps``. When it was not, the notes name the times the SED-ML grid omits.
- *The Explorer's structural perturbations.* ``remove_edge`` (a regulator's term in a kinase inflow or a TF input set
  to zero) and ``pulse`` (a stimulus withdrawn at ``t_off``, the drive relaxing with a time constant) of
  ``phoskintime.networkmodel.sim.experiments`` are not in this archive, and they are not expressible as a change of a
  constant parameter: the first edits an assignment rule's expression, the second is a time-dependent change.
  ``inhibit``, ``knockout``, ``knockdown`` and ``set`` *are* changes of one constant parameter and would encode
  exactly, as the D5 experiments do. Nothing of the kind is written here that the archive does not carry.
- *The full column set.* The report lists time and the species amounts. sbmlsim, running the JSON, returns
  libRoadRunner's whole selection (species, parameters, assignment-rule values, reaction fluxes, concentrations);
  reaction fluxes have no portable SED-ML target, so the report is the state, not every column.

**libsedml runs in a subprocess, and nothing here imports it in the caller's process.** python-libsedml's extension
module has libSBML 5.21.1 linked into it, while the environment's python-libsbml is 5.22.0, and both register their
libSBML types in SWIG's one shared type table under the same names. Whichever registers second wins: with libsbml
imported first - which every SBML tool here does - importing libsedml afterwards makes libsbml's polymorphic downcasts
return ``None``, and ``SBase.getListOfAllElements`` then yields a list of ``None``, which breaks sbmlode (the
archive's ``equations.md``) for the rest of the process. ``write_sedml`` and ``validate_sedml`` therefore run
``python -m phoskintime.networkmodel.exchange.sedml`` as a child process and read its report from a file; the
functions that need libsedml (``build_document``, ``validate_document``) are what that child runs.

See Also:
    - [SED-ML](https://sed-ml.org/): [specifications](https://sed-ml.org/specifications.html) (Level 1 Version 4)
    - [libSEDML](https://github.com/fbergmann/libSEDML) (Bergmann; BSD-2-Clause, no DOI published)
    - [KiSAO](https://bioportal.bioontology.org/ontologies/KISAO), the algorithm terms of the ``algorithm`` elements
    - [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)):
      [docs](https://co.mbine.org/standards/omex/)
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

#: the SED-ML level and version written (the only combination this module writes)
LEVEL, VERSION = 1, 4
#: the SBML Level 3 Version 2 core namespace, for the XPath prefix of every ``target``
SBML_NS = "http://www.sbml.org/sbml/level3/version2/core"
#: the ``language`` of every model of the document
LANGUAGE = "urn:sedml:language:sbml.level-3.version-2"
#: the independent variable
TIME_SYMBOL = "urn:sedml:symbol:time"
#: CVODE, and the tolerances of ``experiments.TOLERANCES``
KISAO_CVODE = "KISAO:0000019"
KISAO_RELATIVE_TOLERANCE = "KISAO:0000209"
KISAO_ABSOLUTE_TOLERANCE = "KISAO:0000211"
#: how fine a uniform output grid ``uniform_grid`` will build to cover an experiment's times exactly
MAX_STEPS = 50_000


def parameter_target(parameter_id: str) -> str:
    """The XPath of a constant parameter's value in the SBML model."""
    return f"/sbml:sbml/sbml:model/sbml:listOfParameters/sbml:parameter[@id='{parameter_id}']/@value"


def species_target(species_id: str) -> str:
    """The XPath of a species in the SBML model."""
    return f"/sbml:sbml/sbml:model/sbml:listOfSpecies/sbml:species[@id='{species_id}']"


def _fraction(value: float) -> Fraction:
    return Fraction(str(float(value))).limit_denominator(1_000_000)


def uniform_grid(times, *, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    """The uniform output grid of a SED-ML time course for an experiment's output times.

    SED-ML L1V4 has no irregular output grid, so the grid returned is the coarsest uniform grid on ``[0, T]`` that
    contains every time (a superset of them), as long as it needs at most ``max_steps`` steps. If it needs more, the
    grid is ``len(times) - 1`` steps over the same interval and ``missing`` names every time that is then not an
    output point.

    Args:
        times: The experiment's output times (0 is added).
        max_steps (int): The most steps a covering grid may need.

    Returns:
        dict: ``{"start", "end", "steps", "covers": bool, "missing": [float, ...]}``.
    """
    ts = sorted({_fraction(t) for t in times} | {Fraction(0)})
    end = ts[-1]
    if end <= 0:
        return {"start": 0.0, "end": 0.0, "steps": 1, "covers": True, "missing": []}
    step = ts[0]
    for t in ts:
        step = Fraction(math.gcd(step.numerator, t.numerator),
                        step.denominator * t.denominator // math.gcd(step.denominator, t.denominator))
    steps = int(end / step)
    if 0 < steps <= max_steps:
        return {"start": 0.0, "end": float(end), "steps": steps, "covers": True, "missing": []}
    steps = max(len(ts) - 1, 1)
    grid_step = end / steps
    missing = [float(t) for t in ts if (t / grid_step).denominator != 1]
    return {"start": 0.0, "end": float(end), "steps": steps, "covers": not missing, "missing": missing}


def _magnitude(value) -> float:
    """The number of a value that may be a pint Quantity."""
    return float(getattr(value, "magnitude", value))


def experiment_spec(simulations: dict[str, Any], species, *, model_source: str = "./model.xml",
                    tolerances: dict[str, float] | None = None, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    """The archive's experiments as plain data, the input of ``build_document``.

    This is the only place that reads the sbmlsim ``Simulation`` objects; the SED-ML writer itself works from the
    result, so it needs neither sbmlsim nor libsbml (see the module docstring on the subprocess).

    Args:
        simulations (dict): ``{name: sbmlsim.simulation.Simulation}`` - the very objects written as the archive's
            experiment JSON.
        species: Species ids to report, in order.
        model_source (str): The SBML file's location relative to the SED-ML file in the archive.
        tolerances (dict | None): ``relative_tolerance`` and ``absolute_tolerance`` of the integrator.
        max_steps (int): See ``uniform_grid``.

    Returns:
        dict: ``{"model_source", "species", "tolerances", "max_steps", "experiments": {name: {"start", "end",
        "times", "changes"}}}``.
    """
    experiments = {}
    for name in sorted(simulations):
        sim = simulations[name]
        changes = dict(getattr(sim, "preinit_changes", None) or {})
        times = [float(t) for t in (getattr(sim, "times", None) or [0.0, float(sim.end)])]
        experiments[name] = {"start": float(getattr(sim, "start", 0.0) or 0.0), "end": float(sim.end), "times": times,
                             "changes": {str(k): _magnitude(v) for k, v in changes.items()}}
    return {"model_source": model_source, "species": [str(s) for s in species],
            "tolerances": dict(tolerances or {}), "max_steps": int(max_steps), "experiments": experiments}


def _note(text: str) -> str:
    return '<p xmlns="http://www.w3.org/1999/xhtml">' + text + "</p>"


def build_document(spec: dict[str, Any]):
    """Build the SED-ML document of the archive's experiments (runs in the libsedml subprocess).

    Args:
        spec (dict): As ``experiment_spec`` returns.

    Returns:
        tuple[libsedml.SedDocument, dict]: The document and a record per experiment
        (``{"steps", "end", "covers", "missing", "changes"}``), with the names whose grid does not cover every time.
    """
    import libsedml

    species = list(spec["species"])
    tol = dict(spec.get("tolerances") or {})
    max_steps = int(spec.get("max_steps", MAX_STEPS))
    doc = libsedml.SedDocument(LEVEL, VERSION)
    doc.getSedNamespaces().addNamespace(SBML_NS, "sbml")
    grids: dict[str, Any] = {}
    uncovered: list[str] = []

    for name in sorted(spec["experiments"]):
        experiment = spec["experiments"][name]
        changes = dict(experiment.get("changes") or {})
        grid = uniform_grid(experiment["times"], max_steps=max_steps)
        grids[name] = {**grid, "changes": changes}
        if not grid["covers"]:
            uncovered.append(name)

        model = doc.createModel()
        model.setId(f"model_{name}")
        model.setName(f"the model of experiment {name}")
        model.setLanguage(LANGUAGE)
        model.setSource(spec["model_source"])
        for parameter, value in sorted(changes.items()):
            change = model.createChangeAttribute()
            change.setTarget(parameter_target(parameter))
            change.setNewValue(repr(float(value)))
        if changes:
            model.setNotes(_note("Design D5: "
                                 + ", ".join(f"{p} set to {float(v)!r}" for p, v in sorted(changes.items()))
                                 + ", before the model is initialised (the experiment's preinit_changes)."), True)

        sedsim = doc.createUniformTimeCourse()
        sedsim.setId(f"sim_{name}")
        sedsim.setInitialTime(float(experiment["start"]))
        sedsim.setOutputStartTime(grid["start"])
        sedsim.setOutputEndTime(grid["end"])
        sedsim.setNumberOfSteps(int(grid["steps"]))
        algorithm = sedsim.createAlgorithm()
        algorithm.setKisaoID(KISAO_CVODE)
        for kisao, key in ((KISAO_RELATIVE_TOLERANCE, "relative_tolerance"),
                           (KISAO_ABSOLUTE_TOLERANCE, "absolute_tolerance")):
            if key in tol:
                parameter = algorithm.createAlgorithmParameter()
                parameter.setKisaoID(kisao)
                parameter.setValue(repr(float(tol[key])))
        if grid["covers"]:
            sedsim.setNotes(_note(
                f"SED-ML L1V4 has no irregular output grid. This uniform grid of {grid['steps']} steps on "
                f"[0, {grid['end']:g}] contains every output time of experiment {name}; it reports more points "
                "than the experiment's JSON does, never fewer."), True)
        else:
            sedsim.setNotes(_note(
                f"SED-ML L1V4 has no irregular output grid, and no uniform grid within {max_steps} steps contains "
                f"every output time of experiment {name}. This grid of {grid['steps']} steps on "
                f"[0, {grid['end']:g}] omits these output times of the experiment: "
                + ", ".join(f"{t:g}" for t in grid["missing"])
                + ". The trajectory is the same solution of the same model; only the reported times differ. "
                  f"experiments/{name}.json is the exact definition."), True)

        task = doc.createTask()
        task.setId(f"task_{name}")
        task.setName(f"experiment {name}")
        task.setModelReference(model.getId())
        task.setSimulationReference(sedsim.getId())

        report = doc.createReport()
        report.setId(f"report_{name}")
        report.setName(f"time and species amounts of experiment {name}")
        for label, target, symbol in [("time", None, TIME_SYMBOL)] + [(s, species_target(s), None) for s in species]:
            generator = doc.createDataGenerator()
            generator.setId(f"dg_{name}_{label}")
            variable = generator.createVariable()
            variable.setId(f"var_{name}_{label}")
            variable.setTaskReference(task.getId())
            if symbol is not None:
                variable.setSymbol(symbol)
            else:
                variable.setTarget(target)
            generator.setMath(libsedml.parseFormula(variable.getId()))
            dataset = report.createDataSet()
            dataset.setId(f"ds_{name}_{label}")
            dataset.setLabel(label)
            dataset.setDataReference(generator.getId())

    doc.setNotes(_note(
        "The experiments of this PhosKinTime archive in SED-ML L1V4, written from the same simulation objects as "
        "experiments/*.json (phoskintime.networkmodel.exchange.experiments). Each D5 experiment is one constant SBML "
        "parameter changed before initialisation, which changeAttribute encodes exactly. Two things SED-ML L1V4 "
        "cannot say about them, so they are said here instead: output times are uniform in SED-ML, while the "
        "experiments output at the run's observation times (each uniformTimeCourse's note says which uniform grid "
        "stands in and whether it contains all of them); and the report lists time and the species amounts, while "
        "sbmlsim running the JSON returns libRoadRunner's whole selection, reaction fluxes included, which have no "
        "portable SED-ML target. No structural perturbation (an edge removed, a stimulus withdrawn) is encoded here, "
        "because this archive carries none; such a perturbation is not a change of a constant parameter and could "
        "not be written as one."), True)
    return doc, {"experiments": grids, "uncovered": sorted(uncovered)}


def cross_references(doc, path=None) -> list[str]:
    """Every identifier reference of a SED-ML document that does not resolve (runs in the libsedml subprocess).

    libsedml's reader validates the XML and the data types of the attributes, but not that a ``modelReference``,
    ``simulationReference``, ``taskReference`` or ``dataReference`` names something, nor that a model's ``source``
    exists; those are checked here.

    Args:
        doc: A ``libsedml.SedDocument``.
        path (str | Path | None): The SED-ML file, to resolve each model's ``source`` against its folder.

    Returns:
        list[str]: One message per unresolved reference (empty if all resolve).
    """
    bad: list[str] = []
    models = {doc.getModel(i).getId() for i in range(doc.getNumModels())}
    simulations = {doc.getSimulation(i).getId() for i in range(doc.getNumSimulations())}
    tasks = {doc.getTask(i).getId() for i in range(doc.getNumTasks())}
    generators = {doc.getDataGenerator(i).getId() for i in range(doc.getNumDataGenerators())}
    for i in range(doc.getNumModels()):
        model = doc.getModel(i)
        if path is not None and model.isSetSource():
            source = model.getSource()
            if not source.startswith(("http://", "https://", "urn:")) and not (Path(path).parent / source).exists():
                bad.append(f"model {model.getId()}: source {source} is not a file next to {Path(path).name}")
    for i in range(doc.getNumTasks()):
        task = doc.getTask(i)
        pairs = ((task.getModelReference() if task.isSetModelReference() else None, models, "model"),
                 (task.getSimulationReference() if task.isSetSimulationReference() else None, simulations,
                  "simulation"))
        for ref, known, what in pairs:
            if ref is not None and ref not in known:
                bad.append(f"task {task.getId()}: {what}Reference {ref!r} names no {what}")
    for i in range(doc.getNumDataGenerators()):
        generator = doc.getDataGenerator(i)
        for j in range(generator.getNumVariables()):
            variable = generator.getVariable(j)
            if variable.isSetTaskReference() and variable.getTaskReference() not in tasks:
                bad.append(f"variable {variable.getId()}: taskReference {variable.getTaskReference()!r} names no task")
    for i in range(doc.getNumOutputs()):
        output = doc.getOutput(i)
        for j in range(getattr(output, "getNumDataSets", lambda: 0)()):
            dataset = output.getDataSet(j)
            if dataset.isSetDataReference() and dataset.getDataReference() not in generators:
                bad.append(f"dataSet {dataset.getId()}: dataReference {dataset.getDataReference()!r} names no "
                           "dataGenerator")
    return bad


def validate_document(path) -> dict[str, Any]:
    """Read a SED-ML file with libsedml, count its errors and check its references (in the libsedml subprocess).

    Returns:
        dict: ``{"errors", "warnings", "messages": [str, ...], "ok"}``; ``ok`` is False if libsedml reports an error,
        a fatal error or a schema error, or if a reference does not resolve (``cross_references``).
    """
    import libsedml

    doc = libsedml.readSedMLFromFile(str(path))
    log = doc.getErrorLog()
    severe = (libsedml.LIBSEDML_SEV_ERROR, libsedml.LIBSEDML_SEV_FATAL, libsedml.LIBSEDML_SEV_SCHEMA_ERROR)
    errors = sum(log.getNumFailsWithSeverity(s) for s in severe)
    warnings = log.getNumFailsWithSeverity(libsedml.LIBSEDML_SEV_WARNING)
    messages = [log.getError(i).getMessage().strip() for i in range(log.getNumErrors())
                if log.getError(i).getSeverity() in severe]
    unresolved = cross_references(doc, path) if not errors else []
    return {"errors": int(errors) + len(unresolved), "warnings": int(warnings),
            "messages": (messages + unresolved)[:20], "ok": not errors and not unresolved}


def write_document(spec: dict[str, Any], path) -> dict[str, Any]:
    """Write the SED-ML of ``spec`` and validate it (in the libsedml subprocess).

    Raises:
        OSError: If libsedml cannot write the file.
    """
    import libsedml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc, record = build_document(spec)
    writer = libsedml.SedWriter()
    writer.setProgramName("phoskintime")
    if not writer.writeSedMLToFile(doc, str(path)):
        raise OSError(f"libsedml could not write {path}")
    return {"path": str(path), **record, **validate_document(path)}


def _child(args: list[str]) -> dict[str, Any]:
    """Run this module as a child process and read the JSON report it writes (see the module docstring).

    Raises:
        RuntimeError: If the child fails or writes no report.
    """
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        done = subprocess.run([sys.executable, "-m", "phoskintime.networkmodel.exchange.sedml",
                               *args, "--report", str(report)], capture_output=True, text=True, check=False)
        if not report.is_file():
            raise RuntimeError(f"the libsedml subprocess wrote no report (exit {done.returncode}): "
                               f"{done.stderr.strip()[-2000:]}")
        return json.loads(report.read_text(encoding="utf-8"))


def write_sedml(simulations: dict[str, Any], species, path, *, model_source: str = "./model.xml",
                tolerances: dict[str, float] | None = None, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    """Write the archive's experiments as SED-ML and validate the result, with libsedml in a child process.

    Args:
        simulations (dict): See ``experiment_spec``.
        species: Species ids to report.
        path (str | Path): The ``.sedml`` file.
        model_source (str): The SBML file's location relative to ``path`` in the archive.
        tolerances (dict | None): Integrator tolerances.
        max_steps (int): See ``uniform_grid``.

    Returns:
        dict: ``{"path", "experiments", "uncovered", "errors", "warnings", "messages", "ok"}``.

    Raises:
        RuntimeError: If the child process fails (its stderr is in the message).
    """
    spec = experiment_spec(simulations, species, model_source=model_source, tolerances=tolerances,
                           max_steps=max_steps)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        spec_file = Path(tmp) / "spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        return _child(["write", str(spec_file), str(path)])


def validate_sedml(path) -> dict[str, Any]:
    """Validate a SED-ML file with libsedml in a child process (``validate_document``).

    Returns:
        dict: ``{"errors", "warnings", "messages", "ok"}``.

    Raises:
        RuntimeError: If the child process fails.
    """
    return _child(["validate", str(path)])


def main(argv=None) -> int:
    """The libsedml child process: ``write <spec.json> <out.sedml>`` or ``validate <file.sedml>``.

    With ``--report <file>`` the JSON result is written there as well as printed; the parent reads the file, so
    anything else on stdout does not matter.
    """
    import argparse

    ap = argparse.ArgumentParser(description="Write or validate the SED-ML of a PhosKinTime archive (libsedml).")
    ap.add_argument("action", choices=("write", "validate"))
    ap.add_argument("inputs", nargs="+", help="write: <spec.json> <out.sedml>; validate: <file.sedml>")
    ap.add_argument("--report", type=Path, help="write the JSON result here as well")
    args = ap.parse_args(argv)
    if args.action == "write":
        if len(args.inputs) != 2:
            ap.error("write needs <spec.json> and <out.sedml>")
        spec = json.loads(Path(args.inputs[0]).read_text(encoding="utf-8"))
        res = write_document(spec, args.inputs[1])
    else:
        res = validate_document(args.inputs[0])
    text = json.dumps(res, indent=2, default=str)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
