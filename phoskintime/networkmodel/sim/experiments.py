"""The experiment specification: what is done to the fitted model, declaratively.

An experiment is a named list of perturbations and the output times (minutes). Its JSON form is the spec of an
experiment bundle. Each perturbation is a biological intervention on the model's own quantities:

| kind | target | what it does to the model |
|---|---|---|
| ``inhibit`` | a kinase | its catalytic gain c_k is multiplied by ``1 - fraction`` (a catalytic inhibitor); the kinase's measured abundance, and what it drives, is untouched |
| ``knockout`` | a kinase | ``inhibit`` with fraction 1 (no catalytic activity) |
| ``knockdown`` | a gene | its basal transcription A is multiplied by ``1 - fraction`` (an siRNA-like reduction of synthesis) |
| ``remove_edge`` | ``kinase`` and ``site``, or ``tf`` and ``gene`` | the regulator's term in that site's kinase inflow, or in that gene's TF input, is set to zero; the other weights (and the TF input's normalisation) stay: the removed edge's contribution is lost (a knockout of the interaction). With ``renormalise = true`` the other edges of that row take over its share (below) |
| ``set`` | a parameter id | sets it to ``value`` |
| ``pulse`` | a kinase | the stimulus is withdrawn at ``t_off``: the kinase drive relaxes from its value there back to the unstimulated fold change 1 with time constant ``tau`` (the sustained experiment is the unperturbed model) |

``inhibit``, ``knockdown`` and ``set`` act over the whole experiment, or from ``t_on`` to ``t_off`` (a drug added and
washed out). ``scan`` repeats the experiment for several values of one perturbation's ``fraction`` (dose-response).

**``remove_edge`` and ``renormalise``** (KNOWN_ISSUES V56; owner decision, no-hardcoding run round 3). A *row* is the
set of edges one assignment rule sums: the kinases of a site (``S_<site> = Σ_k w_k Kt_k``) or the TFs of a gene
(``TFinput_<gene> = (Σ_t w_t driver_t) / deg``). Every weight w is read from the model: a number, or, when the run
fitted the network's weights (λ option 4, ``fit.dirichlet``), the assignment ``w_<set>_<row>_<source> =
s · sign · v / Σ_row v``.

- ``renormalise = false`` (the default): the removed edge's term is set to zero and nothing else changes. The other
  edges keep their weights exactly as the model has them -- under λ option 4 too: their ``v / Σ_row v`` still
  counts the removed edge's v, which is what keeps them at their fitted values -- and a TF input keeps its degree
  ``deg``. The removed regulator's contribution is lost.
- ``renormalise = true``: the other edges of the row take over the removed edge's share. The row keeps its total
  Σ|w| (for a TF row that is the degree ``deg``; under λ option 4 it is the row's scale s, Σ|w| at every v): each
  remaining weight is multiplied by ``Σ_row |w| / Σ_rest |w|``, so its sign is kept and the remaining Σ|w| is the
  row's total again. Under λ option 4 that is ``w_e = s · sign_e · v_e / Σ_rest v``: the shares renormalised over
  the edges that remain. The factor is an assignment rule of its own (``renormalise_<rule>``) over the weights'
  expressions, so a posterior draw of the v's moves it too. An edge that is the only one of its row (or whose other
  edges all have weight 0) is refused: no edge remains to take over its share, and a silent no-op would return the
  knockout meaning under the other name.

Perturbations apply in order: a second removal from the same row acts on the row as the first one left it.

See Also:
    - [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)):
      [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
import math
from pathlib import Path

from phoskintime.networkmodel.sim.model import FittedModel, ModelError, sbml_id

KINDS = ("inhibit", "knockout", "knockdown", "remove_edge", "set", "pulse")
SPEC_FORMAT = "phoskintime.experiment/1"
#: no output times are built in: an experiment without times takes the run's observed times (``FittedModel.times``)
DEFAULT_TIMES = ()


def times_for(exp, model) -> tuple:
    """The output times of ``exp`` on ``model``: its own, else the run's observed times.

    Raises:
        SpecError: When neither is known (a bare SBML file and no times given).
    """
    times = tuple(exp.times) or tuple(getattr(model, "times", ()) or ())
    if not times:
        raise SpecError(f"experiment {exp.name!r}: no output times; give them (the spec's \"times\", or --times) "
                        "or simulate from a run folder, whose observed times are the default")
    return times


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
    #: pulse only, minutes; no default (no time scale is built into the engine)
    tau: float | None = None
    kinase: str | None = None
    site: str | None = None
    tf: str | None = None
    gene: str | None = None
    #: remove_edge only: the row's other edges take over the removed edge's share (the module docstring)
    renormalise: bool = False

    def __post_init__(self):
        if self.kind not in KINDS:
            raise SpecError(f"unknown perturbation kind {self.kind!r}; known: {', '.join(KINDS)}")
        if not isinstance(self.renormalise, bool):
            raise SpecError(f"{self.kind}: renormalise must be true or false, not {self.renormalise!r}")
        if self.renormalise and self.kind != "remove_edge":
            raise SpecError(f"{self.kind} {self.target}: renormalise is an option of remove_edge only")
        if self.kind in ("inhibit", "knockdown") and not (self.fraction is not None and 0.0 <= self.fraction <= 1.0):
            raise SpecError(f"{self.kind} {self.target}: fraction must be in [0, 1]")
        if self.kind == "set" and self.value is None:
            raise SpecError(f"set {self.target}: needs value")
        if self.kind == "pulse" and (self.t_off is None or self.tau is None or self.t_off <= 0 or self.tau <= 0):
            raise SpecError(f"pulse {self.target}: needs t_off > 0 and tau > 0 (minutes; neither has a default)")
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
        times (tuple): Output times (minutes), from 0; empty: the run's observed times (``times_for``).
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
                "perturbations": [_record(p) for p in self.perturbations]}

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


def _record(p: Perturbation) -> dict:
    """The JSON form of one perturbation: its fields without the empty ones; ``renormalise`` only when true (absent
    reads as false, so a spec written before the option is the same text)."""
    return {k: v for k, v in asdict(p).items() if v not in (None, "") and not (k == "renormalise" and v is False)}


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
           times=DEFAULT_TIMES, t_off: float | None = None, tau: float | None = None) -> list:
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
        if t_off is None or tau is None:
            raise SpecError("preset 'pulse' needs t_off and tau (minutes; --t-off, --tau)")
        base = tuple(times) or tuple(model.times)
        return [Experiment(f"pulse_{target}_{t_off:g}", (Perturbation("pulse", target, t_off=t_off, tau=tau),),
                           tuple(sorted(set(base) | {float(t_off)})) if base else ())]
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


#: the prefix of the factor a renormalised ``remove_edge`` writes (``renormalise_<rule>``)
RENORMALISE = "renormalise_"


def _regulator_of(name: str, p: Perturbation, model: FittedModel) -> str | None:
    """The regulator whose driver ``name`` is in a site's (``Kt_<kinase>``) or a gene's TF input (``TFD_``,
    ``Ptotal_``, ``Kt_`` or ``K_`` of the TF), or None."""
    if p.kinase:
        return name[3:] if name.startswith("Kt_") and name[3:] in model.kinases else None
    for prefix in ("TFD_", "Ptotal_", "Kt_", "K_"):
        if name.startswith(prefix) and name[len(prefix):] in set(model.genes) | set(model.kinases):
            return name[len(prefix):]
    return None


def _names(node) -> list:
    """The identifiers of an AST, in order."""
    out = [node.getName()] if node.isName() else []
    for i in range(node.getNumChildren()):
        out.extend(_names(node.getChild(i)))
    return out


def _path(node, name: str) -> list | None:
    """The nodes from ``node`` down to the first identifier ``name``, or None."""
    if node.isName() and node.getName() == name:
        return [node]
    for i in range(node.getNumChildren()):
        sub = _path(node.getChild(i), name)
        if sub:
            return [node, *sub]
    return None


def _number(node) -> float | None:
    """The value of a constant AST (numbers, unary minus, products), or None."""
    import libsbml

    if node.isNumber():
        return float(node.getValue())
    if node.getType() == libsbml.AST_MINUS and node.getNumChildren() == 1:
        v = _number(node.getChild(0))
        return None if v is None else -v
    if node.getType() == libsbml.AST_TIMES and node.getNumChildren():
        vals = [_number(node.getChild(i)) for i in range(node.getNumChildren())]
        return None if any(v is None for v in vals) else float(math.prod(vals))
    return None


def _weight(term, is_driver, why) -> tuple[str, float | None]:
    """(formula, value or None when symbolic) of an edge term's weight as the model has it now.

    The term is ``(w) * driver`` as the exported S and TFinput write it: w is the leftmost factor of the product.
    A driver set to zero by an earlier ``remove_edge`` (``0 * driver``) makes the weight 0; a term wrapped by an
    earlier renormalisation (``renormalise_<rule> * (term)``) carries that factor.
    """
    import libsbml

    if (term.getType() == libsbml.AST_TIMES and term.getNumChildren() == 2 and term.getChild(0).isName()
            and term.getChild(0).getName().startswith(RENORMALISE)):
        inner, value = _weight(term.getChild(1), is_driver, why)
        return f"{term.getChild(0).getName()} * ({inner})", (0.0 if value == 0.0 else None)

    def zeroed(n):
        if (n.getType() == libsbml.AST_TIMES and n.getNumChildren() == 2 and n.getChild(0).isNumber()
                and n.getChild(0).getValue() == 0 and n.getChild(1).isName() and is_driver(n.getChild(1).getName())):
            return True
        return any(zeroed(n.getChild(i)) for i in range(n.getNumChildren()))

    if zeroed(term):
        return "0 dimensionless", 0.0
    w = term
    while w.getType() == libsbml.AST_TIMES and w.getNumChildren():
        w = w.getChild(0)
    if term.getType() != libsbml.AST_TIMES or any(is_driver(n) for n in _names(w)):
        raise SpecError(why(f"the term {libsbml.formulaToL3String(term)} is not (weight) * driver"))
    return libsbml.formulaToL3String(w), _number(w)


def _renormalise(m, var: str, node, p: Perturbation, model: FittedModel, formula: str) -> None:
    """``renormalise = true``: the other edges of the removed edge's row take over its share.

    ``node`` is the rule of ``var`` (a copy, before the removed driver is set to zero): every other edge term of the
    sum the removed edge is in becomes ``renormalise_<var> * (term)``, with the assignment ``renormalise_<var> =
    Σ_row |w| / Σ_rest |w|`` over the weights as the model has them (numbers or the λ-4 ``w_`` assignments) added
    to ``m``. The row keeps its Σ|w|, each weight its sign (the module docstring).

    Raises:
        SpecError: The edge is the only one of its row, its other edges all have weight 0, or the rule is not a sum
            of (weight) * driver terms.
    """
    import libsbml

    source = sbml_id(p.kinase or p.tf)
    edge = f"{p.kinase} -> {p.site}" if p.kinase else f"tf {p.tf} -> {p.gene}"

    def why(reason):
        return f"remove_edge {edge} with renormalise: {reason}; {var} = {formula[:200]}"

    def is_driver(name):
        return _regulator_of(name, p, model) is not None

    first = next(n for n in _names(node) if _regulator_of(n, p, model) == source)
    path = _path(node, first)
    plus = [k for k, n in enumerate(path) if n.getType() == libsbml.AST_PLUS]
    if not plus:
        raise SpecError(why(f"{p.kinase or p.tf} is the only {'kinase of the site' if p.kinase else 'TF of the gene'}"
                            ", so no other edge can take over its share; remove it without renormalise (its "
                            "contribution is lost)"))
    top = plus[-1]
    while top > 0 and path[top - 1].getType() == libsbml.AST_PLUS:
        top -= 1

    def terms(n):
        out = []
        for i in range(n.getNumChildren()):
            c = n.getChild(i)
            out.extend(terms(c) if c.getType() == libsbml.AST_PLUS else [(n, i, c)])
        return out

    rows = []  # (parent, index, term, regulator)
    for parent, i, term in terms(path[top]):
        regs = {r for r in (_regulator_of(n, p, model) for n in _names(term)) if r is not None}
        if len(regs) > 1:
            raise SpecError(why(f"the term {libsbml.formulaToL3String(term)} reads {sorted(regs)}, not one edge"))
        if regs:
            rows.append((parent, i, term, regs.pop()))
    inside = sum(1 for _, _, t, _ in rows for n in _names(t) if is_driver(n))
    if inside != sum(1 for n in _names(node) if is_driver(n)):
        raise SpecError(why("the row's drivers are not all terms of one sum"))
    weights = [(*_weight(t, is_driver, why), r == source) for _, _, t, r in rows]
    rest = [(f, v) for f, v, removed in weights if not removed]
    if not rest:
        raise SpecError(why(f"{p.kinase or p.tf} is the only edge of its row, so no other edge can take over its "
                            "share; remove it without renormalise (its contribution is lost)"))
    if all(v is not None for _, v in rest) and sum(abs(v) for _, v in rest) == 0.0:
        raise SpecError(why("the row's other edges all have weight 0, so none can take over its share; remove it "
                            "without renormalise (its contribution is lost)"))
    rid, k = f"{RENORMALISE}{var}", 2
    while m.getParameter(rid) is not None or m.getAssignmentRule(rid) is not None:
        rid, k = f"{RENORMALISE}{var}_{k}", k + 1
    total = " + ".join(f"abs({f})" for f, _, _ in weights)
    remaining = " + ".join(f"abs({f})" for f, _ in rest)
    ast = libsbml.parseL3FormulaWithModel(f"({total}) / ({remaining})", m)
    if ast is None:
        raise ModelError(f"cannot write {rid}: {libsbml.getLastParseL3Error()}")
    par = m.createParameter()
    par.setId(rid)
    par.setConstant(False)
    par.setUnits("dimensionless")
    rule = m.createAssignmentRule()
    rule.setVariable(rid)
    rule.setMath(ast)
    for parent, i, term, r in rows:
        if r == source:
            continue
        wrapped = libsbml.ASTNode(libsbml.AST_TIMES)
        factor = libsbml.ASTNode(libsbml.AST_NAME)
        factor.setName(rid)
        wrapped.addChild(factor)
        wrapped.addChild(term.deepCopy())
        parent.replaceChild(i, wrapped, True)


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
            if p.renormalise:
                _renormalise(m, var, node, p, model, rules[var])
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
