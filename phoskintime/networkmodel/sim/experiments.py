"""The experiment specification: what is done to the fitted model, declaratively.

An experiment is a named list of perturbations and the output times (minutes). Its JSON form is the spec of an
experiment bundle. Each perturbation is a biological intervention on the model's own quantities:

| kind | target | what it does to the model |
|---|---|---|
| ``inhibit`` | a kinase | its catalytic gain c_k is multiplied by ``1 - fraction`` (a catalytic inhibitor); the kinase's measured abundance, and what it drives, is untouched |
| ``knockout`` | a kinase | ``inhibit`` with fraction 1 (no catalytic activity) |
| ``knockdown`` | a gene | its basal transcription A is multiplied by ``1 - fraction`` (an siRNA-like reduction of synthesis) |
| ``remove_edge`` | ``kinase`` and ``site``, or ``tf`` and ``gene`` | the regulator's term in that site's kinase inflow, or in that gene's TF input, is set to zero; the other weights (and the TF input's normalisation) stay |
| ``set`` | a parameter id | sets it to ``value`` |
| ``pulse`` | a kinase | the stimulus is withdrawn at ``t_off``: the kinase drive relaxes from its value there back to the unstimulated fold change 1 with time constant ``tau`` (the sustained experiment is the unperturbed model) |

``inhibit``, ``knockdown`` and ``set`` act over the whole experiment, or from ``t_on`` to ``t_off`` (a drug added and
washed out). ``scan`` repeats the experiment for several values of one perturbation's ``fraction`` (dose-response).

See Also:
    - [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)):
      [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.22812584)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from phoskintime.networkmodel.sim.model import FittedModel, ModelError, sbml_id

KINDS = ("inhibit", "knockout", "knockdown", "remove_edge", "set", "pulse")
SPEC_FORMAT = "phoskintime.experiment/1"
#: default output times (minutes): the sampling times of a phosphoproteomics time course, then one day
DEFAULT_TIMES = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1440.0)


class SpecError(ValueError):
    """An experiment that cannot be run (the message names the entry)."""


@dataclass(frozen=True)
class Perturbation:
    """One intervention (see the module docstring)."""

    kind: str
    target: str = ""
    fraction: float | None = None
    value: float | None = None
    t_on: float | None = None
    t_off: float | None = None
    tau: float = 60.0
    kinase: str | None = None
    site: str | None = None
    tf: str | None = None
    gene: str | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise SpecError(f"unknown perturbation kind {self.kind!r}; known: {', '.join(KINDS)}")
        if self.kind in ("inhibit", "knockdown") and not (self.fraction is not None and 0.0 <= self.fraction <= 1.0):
            raise SpecError(f"{self.kind} {self.target}: fraction must be in [0, 1]")
        if self.kind == "set" and self.value is None:
            raise SpecError(f"set {self.target}: needs value")
        if self.kind == "pulse" and (self.t_off is None or self.t_off <= 0 or self.tau <= 0):
            raise SpecError(f"pulse {self.target}: needs t_off > 0 and tau > 0")
        if self.kind == "remove_edge" and not ((self.kinase and self.site) or (self.tf and self.gene)):
            raise SpecError("remove_edge: needs kinase and site, or tf and gene")
        if self.t_on is not None and self.t_off is not None and not self.t_off > self.t_on >= 0:
            raise SpecError(f"{self.kind} {self.target}: needs 0 <= t_on < t_off")


@dataclass(frozen=True)
class Experiment:
    """A named experiment.

    Attributes:
        name (str): Scenario name.
        perturbations (tuple): ``Perturbation``s, applied together.
        times (tuple): Output times (minutes), from 0.
        scan (tuple): Fractions of the first perturbation, one scenario each (dose-response); empty: one scenario.
        description (str): Free text.
    """

    name: str
    perturbations: tuple = ()
    times: tuple = DEFAULT_TIMES
    scan: tuple = ()
    description: str = ""

    def scenarios(self) -> list:
        """``(scenario name, perturbations)``: the experiment itself, or one per scanned fraction."""
        if not self.scan:
            return [(self.name, self.perturbations)]
        if not self.perturbations or self.perturbations[0].kind not in ("inhibit", "knockdown"):
            raise SpecError(f"{self.name}: a scan needs an inhibit or knockdown perturbation first")
        first, rest = self.perturbations[0], self.perturbations[1:]
        return [(f"{self.name}[{f:g}]", (Perturbation(**{**asdict(first), "fraction": float(f)}), *rest))
                for f in self.scan]

    def to_dict(self) -> dict:
        """The JSON form (spec format ``phoskintime.experiment/1``)."""
        return {"format": SPEC_FORMAT, "name": self.name, "description": self.description,
                "times": list(self.times), "scan": list(self.scan),
                "perturbations": [{k: v for k, v in asdict(p).items() if v not in (None, "")} for p in self.perturbations]}

    @classmethod
    def from_dict(cls, d: dict) -> "Experiment":
        """Read the JSON form.

        Raises:
            SpecError: On another format or an unknown key.
        """
        if d.get("format") != SPEC_FORMAT:
            raise SpecError(f"not an experiment spec (format {d.get('format')!r}, expected {SPEC_FORMAT!r})")
        unknown = set(d) - {"format", "name", "description", "times", "scan", "perturbations"}
        if unknown:
            raise SpecError(f"unknown spec keys {sorted(unknown)}")
        try:
            perts = tuple(Perturbation(**p) for p in d.get("perturbations", []))
        except TypeError as exc:
            raise SpecError(f"unknown perturbation key: {exc}") from exc
        return cls(name=str(d["name"]), perturbations=perts,
                   times=tuple(float(t) for t in d.get("times") or DEFAULT_TIMES),
                   scan=tuple(float(f) for f in d.get("scan") or ()), description=str(d.get("description", "")))


def write_spec(experiments, path) -> Path:
    """Write one experiment, or a list of them, as JSON."""
    path = Path(path)
    data = experiments.to_dict() if isinstance(experiments, Experiment) else [e.to_dict() for e in experiments]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def read_spec(path) -> list:
    """The experiments of a spec file (one object or a list)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Experiment.from_dict(d) for d in (data if isinstance(data, list) else [data])]


def preset(name: str, model: FittedModel, *, target: str | None = None, fraction: float = 0.5,
           times=DEFAULT_TIMES, t_off: float = 30.0, tau: float = 60.0) -> list:
    """The built-in experiments.

    - ``timecourse``: the fitted model, unperturbed (the sustained stimulus);
    - ``d5``: design D5 of the experiment-design report, one experiment per intervention: every kinase inhibited to
      50 % and every gene's transcription halved;
    - ``knockout``, ``inhibit``, ``knockdown``: of ``target``;
    - ``dose_response``: ``target`` kinase inhibited at 0, 10, 25, 50, 75, 90 and 100 %;
    - ``pulse``: the stimulus of ``target`` kinase withdrawn at ``t_off``.

    Raises:
        SpecError: Unknown preset, or a missing target.
    """
    times = tuple(float(t) for t in times)
    if name == "timecourse":
        return [Experiment("timecourse", times=times, description="the fitted model, sustained stimulus")]
    if name == "d5":
        out = [Experiment(f"d5_inhibit_{k}", (Perturbation("inhibit", k, fraction=0.5),), times,
                          description=f"{k} inhibited to 50 %") for k in model.kinases]
        return out + [Experiment(f"d5_knockdown_{g}", (Perturbation("knockdown", g, fraction=0.5),), times,
                                 description=f"transcription of {g} halved") for g in model.genes]
    if not target:
        raise SpecError(f"preset {name!r} needs a target")
    if name == "knockout":
        return [Experiment(f"knockout_{target}", (Perturbation("knockout", target),), times)]
    if name in ("inhibit", "knockdown"):
        return [Experiment(f"{name}_{target}_{fraction:g}", (Perturbation(name, target, fraction=fraction),), times)]
    if name == "dose_response":
        return [Experiment(f"dose_{target}", (Perturbation("inhibit", target, fraction=0.0),), times,
                           scan=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0))]
    if name == "pulse":
        return [Experiment(f"pulse_{target}_{t_off:g}", (Perturbation("pulse", target, t_off=t_off, tau=tau),),
                           tuple(sorted(set(times) | {float(t_off)})))]
    raise SpecError(f"unknown preset {name!r}")


def _parameter_of(p: Perturbation, model: FittedModel) -> tuple[str, float | None]:
    """(parameter id, factor on its value; None for ``set``)."""
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    table = ParameterTable.default()
    gain, synth = table.one("kinase_gain").sbml, table.one("synthesis").sbml  # ck_<kinase>, A_<gene>
    if p.kind in ("inhibit", "knockout"):
        pid = f"{gain}_{sbml_id(p.target)}"
        factor = 0.0 if p.kind == "knockout" else 1.0 - p.fraction
    elif p.kind == "knockdown":
        pid, factor = f"{synth}_{sbml_id(p.target)}", 1.0 - p.fraction
    else:
        pid, factor = p.target, None
    if pid not in model.parameters:
        kind = "kinases" if pid.startswith(f"{gain}_") else "genes" if pid.startswith(f"{synth}_") else "parameters"
        have = model.kinases if kind == "kinases" else model.genes if kind == "genes" else sorted(model.parameters)
        raise SpecError(f"{p.kind} {p.target!r}: the model has no {pid}; {kind}: {', '.join(have[:30])}")
    return pid, factor


def _edge_rule(p: Perturbation, model: FittedModel, rules: dict) -> tuple[str, list]:
    """(assignment rule variable, driver ids to zero) of a removed edge."""
    if p.kinase:
        var = f"S_{sbml_id(p.site)}"
        drivers = [f"Kt_{sbml_id(p.kinase)}"]
        what = "sites"
    else:
        var = f"TFinput_{sbml_id(p.gene)}"
        tf = sbml_id(p.tf)
        drivers = [f"TFD_{tf}", f"Ptotal_{tf}", f"Kt_{tf}", f"K_{tf}"]
        what = "genes"
    if var not in rules:
        have = sorted(v.split("_", 1)[1] for v in rules if v.startswith("S_" if p.kinase else "TFinput_"))
        raise SpecError(f"remove_edge: no {var}; {what}: {', '.join(have[:30])}")
    used = [d for d in drivers if _uses(rules[var], d)]
    if not used:
        raise SpecError(f"remove_edge: {p.kinase or p.tf} does not enter {var} = {rules[var][:200]}")
    return var, used


def _uses(formula: str, identifier: str) -> bool:
    import re

    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(identifier)}(?![A-Za-z0-9_])", formula) is not None


def apply_structure(model: FittedModel, perturbations) -> str:
    """The SBML of the model with the structural perturbations (removed edges, withdrawn stimuli) applied.

    Raises:
        SpecError: A target the model does not have.
    """
    import libsbml
    import numpy as np

    structural = [p for p in perturbations if p.kind in ("remove_edge", "pulse")]
    if not structural:
        return model.sbml
    doc = libsbml.readSBMLFromString(model.sbml)
    m = doc.getModel()

    def set_rule(var, formula):
        ast = libsbml.parseL3FormulaWithModel(formula, m)
        if ast is None:
            raise ModelError(f"cannot rewrite {var}: {libsbml.getLastParseL3Error()}")
        m.getAssignmentRule(var).setMath(ast)

    for p in structural:
        rules = {r.getVariable(): libsbml.formulaToL3String(r.getMath()) for r in m.getListOfRules()
                 if r.isAssignment()}
        if p.kind == "remove_edge":
            var, drivers = _edge_rule(p, model, rules)
            node = m.getAssignmentRule(var).getMath().deepCopy()
            for d in drivers:
                zero = libsbml.parseL3FormulaWithModel(f"0 dimensionless * {d}", m)
                node.replaceIDWithFunction(d, zero)
            m.getAssignmentRule(var).setMath(node)
        else:
            var = f"K_{sbml_id(p.target)}"
            if var not in rules:
                raise SpecError(f"pulse: no kinase drive {var}; kinases: {', '.join(model.kinases)}")
            import roadrunner

            rr = roadrunner.RoadRunner(libsbml.writeSBMLToString(doc))
            at = np.asarray(rr.simulate(0.0, float(p.t_off), 2, ["time", var]))
            v = float(at[-1, 1])
            set_rule(var, f"piecewise({rules[var]}, time < {p.t_off!r} min, "
                          f"1 dimensionless + ({v!r} dimensionless - 1 dimensionless) * "
                          f"exp(-(time - {p.t_off!r} min) / {p.tau!r} min))")
    return libsbml.writeSBMLToString(doc)


def parameter_changes(model: FittedModel, perturbations, values: dict | None = None) -> tuple[dict, list]:
    """(changes before the start, timed changes ``[(time, {id: value})]``) of the parameter perturbations.

    ``values``: parameter values to perturb (a posterior draw) instead of the model's; they are applied too.
    """
    base = {**model.parameters, **(values or {})}
    before = dict(values or {})
    timed: dict = {}
    for p in perturbations:
        if p.kind in ("remove_edge", "pulse"):
            continue
        pid, factor = _parameter_of(p, model)
        new = float(p.value) if factor is None else factor * base[pid]
        if p.t_on is None or p.t_on <= 0:
            before[pid] = new
        else:
            timed.setdefault(float(p.t_on), {})[pid] = new
        if p.t_off is not None:
            timed.setdefault(float(p.t_off), {})[pid] = base[pid]
    return before, sorted(timed.items())
