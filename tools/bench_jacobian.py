"""Benchmark the fit's Jacobian four ways on the synthetic network (no measurements, no data/ folder).

    pixi run python tools/bench_jacobian.py --label idle --shape A --work-dir <folder>
    pixi run -e amici python tools/bench_jacobian.py amici benchmarks/round3/jacobian-idle-distributive-A.json

The first command times ways 1-3 (and sbmlsim-core's own sensitivities) in the fit's environment and writes
``benchmarks/round3/jacobian-<label>-<model>-<shape>.json``; it keeps the work folder (the PEtab problem and the
matrices, ``<work>/jacobian/arrays.npz``). The second reads that JSON, times way 4 (AMICI) in the ``amici``
environment on the same PEtab problem and the same points, and adds an ``amici`` section to the same file.

The network, the shapes and the setup are those of ``tools/bench_network.py`` (``--shape A``, ``B`` or ``custom``
with its knobs): the synthetic network of ``tests/synthetic_network.py``, the shipped config, the run's PEtab problem
(``fit_sbmlsim.write_problem``), sbmlsim's ``OptimizationProblem`` initialised as ``fit_sbmlsim.fit`` initialises it,
and the start values start k of the run's multistart draws. Every Jacobian is the Jacobian of the fit's residual
vector (the vector sbmlsim-core's least squares minimises: per data mapping its weighted residuals and its noise
scale rows, then one row per prior) with respect to the fit's parameters ``ln_<group>_<entity>``, i.e. in ln θ.

The ways, each at θ_start and, after a capped start, at the θ that start reached (θ_mid):

1. ``fd_current``: the Jacobian the trust region steps with, ``DocumentProblem.optimizer_jacobian`` of the problem
   the start runs on (``OptimizationProblem._fit_handle(cores)``). Under the shipped ``jac = "2-point"`` sbmlsim-core
   takes forward differences, one simulation per parameter (the base point is the evaluation's), all of them one
   batch of the engine on the problem's threads. The tool reproduces its step (``fd_current.step``): it recomputes a
   few columns from ``residuals_many`` at candidate steps and records the one that reproduces them.
2. ``fd_threads``: way 1 at other thread counts (1, 2, 4, ... up to the run's cores). Way 1 is already parallel
   across parameters, so this is the scaling of way 1, not a second implementation. The other axis (conditions)
   does not exist here: the synthetic problem has one simulation group, so one simulation per point.
3. ``fd_sparse``: forward differences with column grouping. The structure of the residuals against the parameters
   comes from the PEtab SBML model's dependency graph (``structure``): a parameter reaches the states whose ODEs,
   rules, initial or event assignments read it, and from them every state they reach; a data mapping depends on the
   parameters that reach a symbol its observable or noise formula reads; a prior row on its own parameter. Columns
   with disjoint rows share one perturbation (Curtis-Powell-Reid, greedy largest-first colouring), so one Jacobian is
   G + 1 simulations in one batch instead of n + 1, at way 1's steps. ``structure.check`` verifies that the
   structure is a superset of the dense Jacobian's nonzeros (way 1 and the sensitivities).
4. ``amici`` (second command): AMICI's forward sensitivities on the run's PEtab v1 problem, built with
   ``fit_pypesto.build_problem`` (the pyPESTO fit's path), forward sensitivities set; the compile is timed apart
   from the Jacobian. AMICI's residual rows are matched to sbmlsim's data rows by observable and time.

Also timed: ``sensitivities``, sbmlsim-core's own forward sensitivities (``DocumentProblem.jacobian(of=
"sensitivities")``, data rows only), and ``reference``: converged central differences of a few columns (the step
where successive steps agree best), the reference where the ways disagree.

Agreement with way 1 (``agreement``): ``max |J - J1| / max |J1|`` and the column-wise relative error
``||J_j - J1_j|| / ||J1_j||`` (median, 90th percentile, max), on all rows and on the data rows.

``start`` is one capped multistart start, run as ``OptimizationProblem.optimize`` runs it (``DocumentProblem.fit``
with the run's optimizer arguments, ``indices = [k]``, ``max_seconds``), with the engine's counts: iterations,
evaluations, Jacobians, simulations and seconds; ``cost_model`` splits its seconds into the evaluations, the
Jacobians (at θ_start's and θ_mid's times) and the rest (the optimizer's own linear algebra).

Timings taken on a busy machine (``machine.load_at_start``) are not results.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "round3"

#: relative steps the tool tries when it reproduces the engine's forward-difference step, first the one sbmlsim-core
#: 0.99 takes at the shipped tolerances (1e-3 x max(1, |x|), found by this tool)
STEP_CANDIDATES = (1e-3, 1.4901161193847656e-08, 1e-4, 1e-5, 1e-6, 2.154434690031884e-3, 1e-2)
#: steps of the converged central differences of the reference columns (relative, x max(1, |x|))
REFERENCE_STEPS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5)


def _bench_network():
    """``tools/bench_network.py``, loaded by its path (the shapes, the generator, the recording helpers)."""
    spec = importlib.util.spec_from_file_location("_pkt_bench_network", ROOT / "tools" / "bench_network.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _timed(fn, *a, **kw):
    t0 = time.perf_counter()
    res = fn(*a, **kw)
    return res, time.perf_counter() - t0


def _median_time(fn, repeat: int):
    """(the last result, the median seconds of ``repeat`` calls)."""
    reps, res = [], None
    for _ in range(max(1, int(repeat))):
        res, t = _timed(fn)
        reps.append(t)
    return res, statistics.median(reps)


def _point(x) -> list[float]:
    return [float(v) for v in np.asarray(x, dtype=float)]


# ---------------------------------------------------------------------------------------------------------------
# agreement
# ---------------------------------------------------------------------------------------------------------------

def agreement(J: np.ndarray, J1: np.ndarray, rows=None) -> dict:
    """Agreement of ``J`` with ``J1`` on ``rows`` (all rows without): ``max_rel`` = max |J - J1| / max |J1|, and
    the column-wise relative error ||J_j - J1_j|| / ||J1_j|| over the columns where J1 is nonzero (median, 90th
    percentile, max)."""
    A = np.asarray(J, dtype=float)
    B = np.asarray(J1, dtype=float)
    if rows is not None:
        A, B = A[rows], B[rows]
    scale = float(np.max(np.abs(B))) if B.size else 0.0
    diff = np.abs(A - B)
    out = {"max_rel": float(np.max(diff) / scale) if scale > 0 else None,
           "max_abs": float(np.max(diff)) if diff.size else 0.0}
    nb = np.linalg.norm(B, axis=0)
    keep = nb > 0
    if keep.any():
        rel = np.linalg.norm(A - B, axis=0)[keep] / nb[keep]
        out.update({"column_median": float(np.median(rel)), "column_p90": float(np.percentile(rel, 90)),
                    "column_max": float(np.max(rel)), "columns": int(keep.sum())})
    return out


# ---------------------------------------------------------------------------------------------------------------
# the structure of the residuals against the parameters (SBML dependency graph)
# ---------------------------------------------------------------------------------------------------------------

def _names(ast) -> set[str]:
    """The identifiers an AST reads (time and csymbols excluded; a function call's arguments)."""
    import libsbml

    out: set[str] = set()
    if ast is None:
        return out
    stack = [ast]
    while stack:
        node = stack.pop()
        if node.getType() == libsbml.AST_NAME:
            out.add(node.getName())
        stack.extend(node.getChild(i) for i in range(node.getNumChildren()))
    return out


def dependency_graph(sbml_file) -> tuple[dict[str, set[str]], dict]:
    """``u -> {v}``: changing the value of symbol u can change the value or the trajectory of symbol v.

    Edges: an assignment rule, rate rule, initial assignment or event assignment of v reads u (an event's trigger,
    delay and priority count for every variable it assigns); a reaction's kinetic law reads u and v is a reactant or
    product that is no boundary or constant species (and the reaction's id, which formulas may read); a variable
    compartment reaches its species; an algebraic rule joins every symbol it reads both ways. The graph is a
    superset of the true dependence: it never looks at a value, so a term that is zero still counts."""
    import libsbml

    doc = libsbml.readSBMLFromFile(str(sbml_file))
    if doc.getNumErrors(libsbml.LIBSBML_SEV_FATAL) or doc.getModel() is None:
        raise ValueError(f"{sbml_file}: cannot read the SBML model")
    m = doc.getModel()
    g: dict[str, set[str]] = {}

    def edge(u: str, v: str) -> None:
        g.setdefault(u, set()).add(v)

    counts = {"species": m.getNumSpecies(), "parameters": m.getNumParameters(), "reactions": m.getNumReactions(),
              "rules": m.getNumRules(), "initial_assignments": m.getNumInitialAssignments(),
              "events": m.getNumEvents(), "function_definitions": m.getNumFunctionDefinitions(),
              "algebraic_rules": 0}
    for rule in m.getListOfRules():
        reads = _names(rule.getMath())
        if rule.isAlgebraic():
            counts["algebraic_rules"] += 1
            for u in reads:
                for v in reads:
                    edge(u, v)
            continue
        for u in reads:
            edge(u, rule.getVariable())
    for ia in m.getListOfInitialAssignments():
        for u in _names(ia.getMath()):
            edge(u, ia.getSymbol())
    for rx in m.getListOfReactions():
        law = rx.getKineticLaw()
        reads = _names(law.getMath()) if law is not None else set()
        changed = []
        for ref in list(rx.getListOfReactants()) + list(rx.getListOfProducts()):
            sp = m.getSpecies(ref.getSpecies())
            if sp is not None and not sp.getBoundaryCondition() and not sp.getConstant():
                changed.append(sp.getId())
            if ref.isSetId():  # a stoichiometry formulas may read
                for v in changed:
                    edge(ref.getId(), v)
        for u in reads:
            edge(u, rx.getId())
            for v in changed:
                edge(u, v)
    for ev in m.getListOfEvents():
        common = set()
        for part in (ev.getTrigger(), ev.getDelay(), ev.getPriority()):
            if part is not None:
                common |= _names(part.getMath())
        for ea in ev.getListOfEventAssignments():
            for u in common | _names(ea.getMath()):
                edge(u, ea.getVariable())
    for sp in m.getListOfSpecies():
        comp = m.getCompartment(sp.getCompartment())
        if comp is not None and not comp.getConstant():
            edge(comp.getId(), sp.getId())
    return g, counts


def reach(graph: dict[str, set[str]], start: str) -> set[str]:
    """Every symbol ``start`` reaches in the graph, itself included."""
    seen = {start}
    stack = [start]
    while stack:
        for v in graph.get(stack.pop(), ()):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def residual_layout(problem, handle, x) -> dict:
    """The rows of the fit's residual vector: per data mapping (document order) its weighted residuals and its
    scale rows, then the prior rows. Checked against the vector at ``x`` (raises if it does not match)."""
    doc = problem.document
    ev = handle.evaluate(_point(x))
    r = np.asarray(handle.residuals(_point(x))[0], dtype=float)
    mappings, parts, pos = [], [], 0
    for e in ev:
        k = int(e["mapping"])
        mp = doc["mappings"][k]
        w = np.asarray(e["weighted"], dtype=float)
        s = np.asarray(e.get("scale") if e.get("scale") is not None else [], dtype=float)
        times = [float(t) for t in mp["data"]["x"]]
        if len(times) != w.size:
            raise ValueError(f"mapping {mp['id']}: {w.size} residuals for {len(times)} data points")
        mappings.append({"index": k, "id": mp["id"], "observable": mp["mapping"], "experiment": mp["experiment"],
                         "times": times, "data_rows": [pos, pos + w.size],
                         "scale_rows": [pos + w.size, pos + w.size + s.size]})
        parts += [w, s]
        pos += w.size + s.size
    n_prior = int(handle.prior_rows)
    if pos + n_prior != r.size or not np.allclose(np.concatenate(parts) if parts else [], r[:pos], rtol=0,
                                                       atol=1e-12 * max(1.0, float(np.max(np.abs(r))))):
        raise ValueError(f"unknown residual layout: {pos} data/scale rows + {n_prior} prior rows != {r.size}, or the "
                         "rows do not match the evaluation's mappings")
    data_rows = np.zeros(r.size, dtype=bool)
    for mp in mappings:
        data_rows[mp["data_rows"][0]:mp["data_rows"][1]] = True
    return {"mappings": mappings, "n_rows": int(r.size), "prior_rows": [pos, pos + n_prior],
            "data_rows": data_rows, "n_data": int(data_rows.sum())}


def structure(problem, layout: dict, sbml_file) -> tuple[np.ndarray, dict]:
    """The structural sparsity S (rows x parameters, bool) of the fit's residual vector, from the SBML model's
    dependency graph (``dependency_graph``), the mappings' formulas and the priors (see the module docstring)."""
    doc = problem.document
    pids = list(problem.pids)
    graph, counts = dependency_graph(sbml_file)
    by_id = {p["id"]: p for p in doc["parameters"]}
    noise_of: dict[str, set[int]] = {}
    for k, mp in enumerate(doc["mappings"]):
        for par in mp["noise"].get("parameters") or []:
            if par.get("estimate"):
                noise_of.setdefault(par["id"], set()).add(k)
    reads = []
    for mp in doc["mappings"]:
        syms = set(mp.get("selections") or []) | set(mp["noise"].get("selections") or [])
        syms |= {p["id"] for p in mp["noise"].get("parameters") or []}
        for part in (mp.get("observable_model") or {}, mp["noise"]):
            syms |= {str(v) for v in part.get("placeholder_values") or [] if isinstance(v, str)}
        reads.append(syms - {"time"})
    S = np.zeros((layout["n_rows"], len(pids)), dtype=bool)
    row_of = {mp["index"]: mp for mp in layout["mappings"]}
    reached_sizes = []
    for j, pid in enumerate(pids):
        targets = {t["target"] for grp in doc["groups"] for t in grp.get("targets", []) if t["parameter"] == pid}
        if pid in by_id:
            targets.add(by_id[pid].get("target") or pid)
        targets.add(pid)
        reached = set()
        for t in targets:
            reached |= reach(graph, t)
        reached_sizes.append(len(reached))
        for k, syms in enumerate(reads):
            if k in noise_of.get(pid, ()) or (reached & syms):
                mp = row_of.get(k)
                if mp is not None:
                    S[mp["data_rows"][0]:mp["scale_rows"][1], j] = True
    # prior rows: one per parameter with a prior, in the order of the parameters; a prior correlation couples them
    p0, p1 = layout["prior_rows"]
    with_prior = [j for j, pid in enumerate(pids) if (by_id.get(pid) or {}).get("prior")]
    correlated = bool(doc.get("prior_correlation"))
    if p1 > p0:
        if correlated or len(with_prior) != p1 - p0:
            S[p0:p1, with_prior or list(range(len(pids)))] = True
            prior_rule = "dense (a prior correlation, or prior rows that are not one per parameter with a prior)"
        else:
            for i, j in enumerate(with_prior):
                S[p0 + i, j] = True
            prior_rule = "one row per parameter with a prior"
    else:
        prior_rule = "no prior rows"
    info = {"sbml": counts, "prior_rows": prior_rule, "prior_correlation": correlated,
            "reached_symbols": {"median": float(np.median(reached_sizes)), "max": int(max(reached_sizes))}}
    return S, info


def group_columns(S: np.ndarray) -> list[np.ndarray]:
    """Curtis-Powell-Reid grouping: columns with disjoint row sets share a group (greedy, largest column first)."""
    S = np.asarray(S, dtype=bool)
    rows = np.unique(S, axis=0) if S.shape[0] else S  # identical rows give the same conflicts
    order = np.argsort(-rows.sum(axis=0), kind="stable")
    used: list[np.ndarray] = []
    groups: list[list[int]] = []
    for j in order:
        col = rows[:, j]
        for g, u in enumerate(used):
            if not np.any(u & col):
                u |= col
                groups[g].append(int(j))
                break
        else:
            used.append(col.copy())
            groups.append([int(j)])
    return [np.array(sorted(g), dtype=int) for g in groups]


def check_groups(S: np.ndarray, groups) -> bool:
    """Every column in exactly one group, and no two columns of a group share a row."""
    seen = np.concatenate(groups) if groups else np.array([], dtype=int)
    if sorted(seen.tolist()) != list(range(S.shape[1])):
        return False
    return all(int(S[:, g].sum(axis=1).max(initial=0)) <= 1 for g in groups)


def steps_of(x, rel: float, lb=None, ub=None) -> np.ndarray:
    """The forward-difference steps rel x max(1, |x|), turned into the bounds as scipy's ``least_squares`` turns a
    one-sided step (``_adjust_scheme_to_bounds``: backward where the forward step leaves the box, else the larger
    distance to a bound), as the representable difference (x + h) - x."""
    x = np.asarray(x, dtype=float)
    h = rel * np.maximum(1.0, np.abs(x))
    if lb is not None and ub is not None:
        lb, ub = np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)
        lower, upper = x - lb, ub - x
        violated = ((x + h) < lb) | ((x + h) > ub)
        fitting = np.abs(h) <= np.maximum(lower, upper)
        h = np.where(violated & fitting, -h, h)
        forward = (upper >= lower) & ~fitting
        h = np.where(forward, upper, h)
        h = np.where((upper < lower) & ~fitting, -lower, h)
    return (x + h) - x


def bounds_of(problem) -> tuple[np.ndarray, np.ndarray]:
    """The bounds of the fit's parameters in the search space (a parameter without a bound: +-inf)."""
    by_id = {p["id"]: p for p in problem.document["parameters"]}
    lo, hi = [], []
    for pid in problem.pids:
        p = by_id.get(pid) or {}
        lo.append(-np.inf if p.get("lower") is None else float(p["lower"]))
        hi.append(np.inf if p.get("upper") is None else float(p["upper"]))
    scales = {p.get("scale", "lin") for p in by_id.values()}
    if scales != {"lin"}:
        lo, hi = problem.to_scale(np.asarray(lo)), problem.to_scale(np.asarray(hi))
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def sparse_fd(handle, x, S: np.ndarray, groups, steps: np.ndarray) -> tuple[np.ndarray, int]:
    """Forward differences with column grouping: one point per group (every column of it moved by its step), all
    points and the base in one batch of the engine; returns (J, failed evaluations)."""
    x = np.asarray(x, dtype=float)
    points = [_point(x)]
    for g in groups:
        xp = x.copy()
        xp[g] += steps[g]
        points.append(_point(xp))
    answers = handle.residuals_many(points)
    r0 = np.asarray(answers[0][0], dtype=float)
    failed = sum(bool(f) for _, f in answers)
    J = np.zeros((r0.size, x.size))
    for g, (rg, _f) in zip(groups, answers[1:]):
        d = np.asarray(rg, dtype=float) - r0
        for j in g:
            rows = S[:, j]
            J[rows, j] = d[rows] / steps[j]
    return J, failed


def superset_check(S: np.ndarray, J: np.ndarray, rows=None, *, exact: bool) -> dict:
    """How far ``J`` is from zero outside the structure ``S``: the largest outside entry relative to the largest
    entry overall and to its column's largest entry, and the nonzero entries outside. For exact sensitivities
    (``exact``) every nonzero outside is a miss of the structure (``missed``): a parameter that cannot reach a state
    leaves its sensitivity exactly zero. Forward differences are nonzero everywhere (the integrator's noise over the
    step), so for them the outside entries measure that noise and ``missed`` is None."""
    A = np.abs(np.asarray(J, dtype=float))
    Sm = np.asarray(S, dtype=bool)
    if rows is not None:
        A, Sm = A[rows], Sm[rows]
    A = np.where(np.isfinite(A), A, 0.0)
    colmax = A.max(axis=0)
    out = np.where(Sm, 0.0, A)
    big = float(A.max()) if A.size else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_col = np.where(colmax > 0, out.max(axis=0) / colmax, 0.0)
    nonzero = A > 0
    outside = int((nonzero & ~Sm).sum())
    return {"outside_max_over_max": float(out.max() / big) if big > 0 else 0.0,
            "outside_max_over_column_max": float(rel_col.max()) if rel_col.size else 0.0,
            "nonzero_entries": int(nonzero.sum()), "nonzero_outside": outside,
            "missed": outside if exact else None, "exact": bool(exact)}


def reference_columns(handle, x, cols) -> tuple[np.ndarray, list[float]]:
    """Converged central differences of ``cols``: for each column the estimate at the step where it agrees best with
    the next smaller step (``REFERENCE_STEPS``), all points in one batch. Returns (columns, steps chosen)."""
    x = np.asarray(x, dtype=float)
    points = []
    for j in cols:
        for rel in REFERENCE_STEPS:
            h = rel * max(1.0, abs(x[j]))
            for sgn in (1.0, -1.0):
                xp = x.copy()
                xp[j] += sgn * h
                points.append(_point(xp))
    answers = [np.asarray(a, dtype=float) for a, _f in handle.residuals_many(points)]
    out, chosen, i = [], [], 0
    for j in cols:
        ests = []
        for rel in REFERENCE_STEPS:
            h = rel * max(1.0, abs(x[j]))
            ests.append((answers[i] - answers[i + 1]) / (2.0 * h))
            i += 2
        gaps = [np.linalg.norm(ests[k] - ests[k + 1]) for k in range(len(ests) - 1)]
        best = int(np.argmin(gaps))
        out.append(ests[best])
        chosen.append(REFERENCE_STEPS[best])
    return np.stack(out, axis=1), chosen


def columns_error(J: np.ndarray, ref: np.ndarray, cols, rows=None) -> dict:
    """Relative error ||J_j - ref_j|| / ||ref_j|| of the reference columns (median, max)."""
    A = np.asarray(J, dtype=float)[:, cols]
    B = np.asarray(ref, dtype=float)
    if rows is not None:
        A, B = A[rows], B[rows]
    nb = np.linalg.norm(B, axis=0)
    rel = np.linalg.norm(A - B, axis=0) / np.where(nb > 0, nb, 1.0)
    return {"median": float(np.median(rel)), "max": float(np.max(rel)), "per_column": [float(v) for v in rel]}


def find_step(handle, x, J1: np.ndarray, cols, lb=None, ub=None) -> dict:
    """The relative step that reproduces way 1's columns ``cols`` (forward differences from ``residuals_many``)."""
    x = np.asarray(x, dtype=float)
    points = [_point(x)]
    for rel in STEP_CANDIDATES:
        h = steps_of(x, rel, lb, ub)
        for j in cols:
            xp = x.copy()
            xp[j] += h[j]
            points.append(_point(xp))
    answers = [np.asarray(a, dtype=float) for a, _f in handle.residuals_many(points)]
    r0, i, tried = answers[0], 1, {}
    for rel in STEP_CANDIDATES:
        h = steps_of(x, rel, lb, ub)
        errs = []
        for j in cols:
            col = (answers[i] - r0) / h[j]
            i += 1
            scale = float(np.max(np.abs(J1[:, j]))) or 1.0
            errs.append(float(np.max(np.abs(col - J1[:, j])) / scale))
        tried[repr(rel)] = max(errs)
    best = min(tried, key=tried.get)
    return {"relative": float(best), "rule": "h_j = relative x max(1, |x_j|), turned into the bounds as scipy, divided by (x_j + h_j) - x_j",
            "reproduced": tried[best] < 1e-8, "max_rel_error": tried[best], "tried": tried,
            "columns": [int(c) for c in cols]}


# ---------------------------------------------------------------------------------------------------------------
# setup: the run's problem, as tools/bench_network.py and fit_sbmlsim.fit build it
# ---------------------------------------------------------------------------------------------------------------

def prepare(args, bn, times: dict) -> dict:
    """The synthetic input set, the PhosKinTime problem, the run's PEtab problem and sbmlsim's problem initialised
    as the fit initialises it, and the start values; the steps timed into ``times``."""
    from dataclasses import replace

    tag, knobs = bn._knobs(args)
    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="pkt-benchjac-"))
    work.mkdir(parents=True, exist_ok=True)
    gen = bn._generator()
    n = knobs.pop("n_proteins")
    paths, times["generate"] = _timed(gen.write_network, work / "data", n, args.seed, **knobs)
    conf = gen.write_network_config(work, paths, args.model, protein_times=knobs.get("protein_times"),
                                    rna_times=knobs.get("rna_times"),
                                    settings={"initial_condition_policy": args.initial_condition_policy})
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)

    from sbmlsim.fit.options import ObjectiveType

    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from phoskintime.networkmodel.fit import fit_sbmlsim as fs
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_REL_TOL
    from phoskintime.networkmodel.run.options import from_run
    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import resolve_cores

    prob, times["build"] = _timed(api.problem, str(conf), [], work_dir=work / "work")
    theta = np.asarray(prob.theta_start, float)
    eff = api._problem_settings(prob)
    if str(from_run(eff).get("fit_engine", "sbmlsim")) != "sbmlsim":
        raise SystemExit("this tool benchmarks the sbmlsim fit's Jacobian")
    shipped = bn._shipped_values(conf.read_text(encoding="utf-8"),
                                 ("n_starts", "cores", "seed", "fit_engine", "fit_tolerance"))
    n_starts, seed = int(shipped["n_starts"]), int(shipped["seed"])
    cores = int(shipped["cores"]) if args.cores is None else int(args.cores)
    cores = resolve_cores(None) if cores <= 0 else cores
    (yaml_file, _ref), times["petab_export"] = _timed(fs.write_problem, prob, theta, work / "run", eff=eff)
    (problem, settings), times["sbmlsim_load"] = _timed(load_sbmlsim, yaml_file)
    prior_on = prob.prior is not None and bool(getattr(prob.prior, "active", False))
    objective = ObjectiveType.POSTERIOR if prior_on else ObjectiveType.LIKELIHOOD
    settings = replace(settings, objective=objective, relative_tolerance=float(ODE_REL_TOL),
                       absolute_tolerance=float(ODE_ABS_TOL), **fs.fit_settings(eff))
    _, times["sbmlsim_initialize"] = _timed(problem.initialize, settings)
    ropts, lopts = fs.run_options(eff), fs.lsq_options(eff)
    starts = problem.start_values(n_starts, ropts["algorithm"], ropts["sampling"], seed=seed)
    x0 = np.asarray(starts[args.start_index], dtype=float)
    handle, times["sbmlsim_fit_handle"] = _timed(problem._fit_handle, cores)
    return {"tag": tag, "knobs": {"n_proteins": n, **knobs}, "work": work, "paths": paths, "conf": conf,
            "prob": prob, "eff": eff, "problem": problem, "settings": settings, "objective": objective.value,
            "yaml": yaml_file, "n_starts": n_starts, "seed": seed, "cores": cores, "ropts": ropts, "lopts": lopts,
            "shipped": shipped, "x_start": np.asarray(problem.to_scale(x0), dtype=float), "handle": handle,
            "shape": gen.network_shape(paths, prob), "rtol": float(ODE_REL_TOL), "atol": float(ODE_ABS_TOL)}


def run_start(ctx: dict, seconds: float, index: int, handle=None, threads: int | None = None
              ) -> tuple[dict, np.ndarray]:
    """One multistart start as ``OptimizationProblem.optimize`` runs it (on the problem of ``threads`` threads, the
    run's cores without), capped at ``seconds`` (0: no cap), with the engine's counts; returns (record, the point it
    reached in the search space)."""
    from sbmlsim.fit import fit_core
    from sbmlsim.fit.optimization import fit_seed, optimizer_options

    problem = ctx["problem"]
    handle = ctx["handle"] if handle is None else handle
    threads = int(ctx["cores"]) if threads is None else int(threads)
    algorithm, sampling = ctx["ropts"]["algorithm"], ctx["ropts"]["sampling"]
    options = {"algorithm": algorithm.name, "size": int(ctx["n_starts"]), "sampling": sampling.name,
               "arguments": optimizer_options(algorithm, ctx["lopts"]), "indices": [int(index)]}
    if seconds > 0:
        options["max_seconds"] = float(seconds)
    answer, wall = _timed(handle.fit, seed=fit_seed(ctx["seed"]), on_run=None, **options)
    run = answer["runs"][0]
    factors = np.asarray(fit_core._factors_of(problem), dtype=float)
    x = np.asarray(run["values"], dtype=float) / factors
    rec = {k: run.get(k) for k in ("status", "cost", "iterations", "evaluations", "jacobians", "jacobian",
                                   "seconds")}
    rec.update({"wall": wall, "simulations": answer.get("simulations"), "cap_seconds": float(seconds) or None,
                "index": int(index), "size": int(ctx["n_starts"]), "seed": int(ctx["seed"]),
                "threads": threads, "arguments": options["arguments"]})
    if rec["simulations"] and rec["seconds"]:
        rec["simulations_per_second"] = int(rec["simulations"]) / float(rec["seconds"])
    return rec, np.asarray(problem.to_scale(x), dtype=float)


# ---------------------------------------------------------------------------------------------------------------
# ways 1-3 at one point
# ---------------------------------------------------------------------------------------------------------------

def at_point(ctx: dict, x: np.ndarray, layout: dict, S, groups, args, *, scan: bool) -> tuple[dict, dict]:
    """Every way at the point ``x``; returns (record, matrices)."""
    handle, problem, cores = ctx["handle"], ctx["problem"], ctx["cores"]
    rep = int(args.repeat)
    data = layout["data_rows"]
    rec: dict = {"x_sha256": hashlib.sha256(np.asarray(x, float).tobytes()).hexdigest()[:16]}
    mats: dict = {}
    (r, _failed), rec["residuals_seconds"] = _median_time(lambda: handle.residuals(_point(x)), rep)
    mats["r"] = np.asarray(r, dtype=float)
    n = x.size
    # 1. the fit's forward differences
    J1, t1 = _median_time(lambda: np.asarray(handle.optimizer_jacobian(_point(x)), dtype=float), rep)
    mats["J1"] = J1
    cols = list(dict.fromkeys(int(c) for c in np.argsort(-np.linalg.norm(J1, axis=0))[:3]))
    lb, ub = bounds_of(problem)
    back = np.flatnonzero(steps_of(x, STEP_CANDIDATES[0], lb, ub) < 0)[:2].tolist()
    step = find_step(handle, x, J1, list(dict.fromkeys(cols + back)), lb, ub)
    _, t1s = _median_time(lambda: ctx["handle1"].optimizer_jacobian(_point(x)), rep)
    rec["fd_current"] = {"seconds": t1, "threads": cores, "seconds_1_thread": t1s, "simulations": n, "plus_base": 1,
                         "finite": bool(np.all(np.isfinite(J1))), "step": step,
                         "of": "DocumentProblem.optimizer_jacobian of OptimizationProblem._fit_handle(cores)"}
    # the per-iteration linear algebra of a trust region on this Jacobian, as numpy does it (a proxy: scipy's
    # "trf" takes one SVD of J per iteration; sbmlsim-core's own implementation may differ)
    _, rec["svd_seconds_numpy"] = _median_time(lambda: np.linalg.svd(J1, full_matrices=False), 1)
    # 2. way 1 at other thread counts
    if scan:
        from sbmlsim.fit import core_problem

        counts = sorted({t for t in (1, 2, 4, 8, 16, 32, cores) if 1 <= t <= cores})
        if args.threads:
            counts = sorted({int(t) for t in args.threads})
        scan_rec = []
        for t in counts:
            h, tb = _timed(core_problem.build, problem, problem._fit_document(), n_threads=t)
            Jt, tt = _median_time(lambda: np.asarray(h.optimizer_jacobian(_point(x)), dtype=float), rep)
            scan_rec.append({"threads": t, "seconds": tt, "build_seconds": tb, "speedup_vs_1": None,
                             "equal_to_fd_current": bool(np.array_equal(Jt, J1))})
            del h, Jt
        base = next((s["seconds"] for s in scan_rec if s["threads"] == 1), None)
        for s in scan_rec:
            s["speedup_vs_1"] = (base / s["seconds"]) if base else None
        rec["fd_threads"] = scan_rec
    # 3. sparse forward differences at way 1's step
    steps = steps_of(x, step["relative"], lb, ub)
    rec["fd_current"]["steps_backward"] = int(np.sum(steps < 0))
    (J3, failed), t3 = _median_time(lambda: sparse_fd(handle, x, S, groups, steps), rep)
    _, t3s = _median_time(lambda: sparse_fd(ctx["handle1"], x, S, groups, steps), rep)
    mats["J3"] = J3
    rec["fd_sparse"] = {"seconds": t3, "threads": cores, "seconds_1_thread": t3s, "groups": len(groups),
                        "simulations": len(groups),
                        "plus_base": 1, "failed": failed, "step_relative": step["relative"],
                        "agreement": agreement(J3, J1), "agreement_data_rows": agreement(J3, J1, data)}
    rec["structure_check"] = {"fd_current": superset_check(S, J1, exact=False)}
    # sbmlsim-core's own forward sensitivities (data rows)
    if "sensitivities" not in args.skip:
        ans, ts = _median_time(lambda: handle.jacobian(_point(x), step=None, of="sensitivities"),
                               1 if rep <= 1 else min(rep, 2))
        Js = np.asarray(ans["values"], dtype=float)
        full = np.zeros_like(J1)
        full[:Js.shape[0]] = Js
        mats["Jsens"] = Js
        rec["sensitivities"] = {"seconds": ts, "of": str(ans["jacobian_of"]), "rows": int(Js.shape[0]),
                                "agreement_data_rows": agreement(full, J1, data)}
        rec["structure_check"]["sensitivities"] = superset_check(S[:Js.shape[0]], Js, exact=True)
    # converged central differences of a few columns
    if "reference" not in args.skip:
        nz = np.flatnonzero(np.linalg.norm(J1[data], axis=0) > 0)
        rng = np.random.default_rng(0)
        pick = list(dict.fromkeys([*cols, *rng.choice(nz, size=min(len(nz), max(0, args.ref_columns - len(cols))),
                                                       replace=False).tolist()]))[: args.ref_columns]
        (ref, chosen), tr = _timed(reference_columns, handle, x, pick)
        mats["ref"], mats["ref_cols"] = ref, np.asarray(pick, dtype=int)
        errs = {"fd_current": columns_error(J1, ref, pick, data), "fd_sparse": columns_error(J3, ref, pick, data)}
        if "Jsens" in mats:
            full = np.zeros_like(J1)
            full[:mats["Jsens"].shape[0]] = mats["Jsens"]
            errs["sensitivities"] = columns_error(full, ref, pick, data)
        rec["reference"] = {"columns": [int(c) for c in pick], "steps": chosen, "seconds": tr,
                            "error_data_rows": errs}
    return rec, mats


def main(argv=None) -> dict:
    bn = _bench_network()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="Name of the measurement (e.g. idle, validation).")
    ap.add_argument("--shape", choices=["A", "B", "custom"], default="custom", help="A named shape or custom.")
    ap.add_argument("--note", default="", help='How it was taken, e.g. "validation, busy machine".')
    ap.add_argument("--model", default="distributive")
    ap.add_argument("--seed", type=int, default=0, help="Seed of the invented network and curves.")
    g = ap.add_argument_group("custom shape (tests/synthetic_network.write_network), as tools/bench_network.py")
    g.add_argument("--proteins", type=int, default=100)
    g.add_argument("--sites", type=int, nargs=2, metavar=("LO", "HI"))
    g.add_argument("--kinases", type=int)
    g.add_argument("--kinase-only", type=int)
    g.add_argument("--kinases-per-site", type=int, nargs=2, metavar=("LO", "HI"))
    g.add_argument("--tfs", type=int)
    g.add_argument("--targets-per-tf", type=int, nargs=2, metavar=("LO", "HI"))
    g.add_argument("--protein-times", type=float, nargs="+")
    g.add_argument("--rna-times", type=float, nargs="+")
    r = ap.add_argument_group("what runs")
    r.add_argument("--cores", type=int, default=None,
                   help="Threads (default: the config's cores; 0 = the machine's but one, as the runner).")
    r.add_argument("--threads", type=int, nargs="+", help="Thread counts of way 2 (default 1 2 4 ... cores).")
    r.add_argument("--repeat", type=int, default=3, help="Timings per Jacobian (the median is recorded).")
    r.add_argument("--initial-condition-policy", default="data",
                   help="The run's initial_condition_policy (default data: the recorded benchmarks' start, v0.7.2's "
                        "default; per_layer is the shipped config's since N18).")
    r.add_argument("--start-index", type=int, default=0, help="Which start of the multistart (default 0).")
    r.add_argument("--start-seconds", type=float, default=600.0,
                   help="Cap of the start that gives θ_mid (default 600; 0 = no cap, as the shipped config).")
    r.add_argument("--scaling-seconds", type=float, default=60.0,
                   help="Cap of each of the two starts (1 thread, the run's cores) that show how a run of the engine "
                        "uses its threads (default 60; 0 skips them).")
    r.add_argument("--ref-columns", type=int, default=8, help="Columns of the converged reference (default 8).")
    r.add_argument("--skip", default="", help="Comma-separated: threads, sensitivities, reference, start.")
    r.add_argument("--work-dir", default=None, help="Folder for the inputs, the PEtab problem and the matrices.")
    r.add_argument("--out", default=None, help="JSON file (default benchmarks/round3/jacobian-<label>-<model>-"
                                                "<shape>.json).")
    args = ap.parse_args(argv)
    args.skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    unknown = args.skip - {"threads", "sensitivities", "reference", "start"}
    if unknown:
        raise SystemExit(f"--skip: unknown {sorted(unknown)}")

    load0 = list(os.getloadavg())
    times: dict[str, float] = {}
    ctx = prepare(args, bn, times)
    problem, handle = ctx["problem"], ctx["handle"]
    from sbmlsim.fit import core_problem

    ctx["handle1"], times["sbmlsim_handle_1_thread"] = _timed(core_problem.build, problem, problem._fit_document(),
                                                              n_threads=1)
    x_start = ctx["x_start"]
    layout = residual_layout(problem, handle, x_start)
    (S, sinfo), times["structure"] = _timed(structure, problem, layout, Path(ctx["yaml"]).parent / "model.xml")
    groups, times["colouring"] = _timed(group_columns, S)
    if not check_groups(S, groups):
        raise RuntimeError("the column grouping is not valid")
    n = S.shape[1]
    sinfo.update({"rows": int(S.shape[0]), "columns": n, "nonzeros": int(S.sum()),
                  "density": float(S.sum() / S.size), "data_rows": layout["n_data"],
                  "density_data_rows": float(S[layout["data_rows"]].sum() / (layout["n_data"] * n)),
                  "groups": len(groups), "groups_over_columns": len(groups) / n,
                  "largest_row": int(S.sum(axis=1).max()), "group_sizes": sorted((len(g) for g in groups),
                                                                                 reverse=True)[:10]})
    print(f"[bench_jacobian] θ {n}, rows {S.shape[0]}, structure density {sinfo['density']:.4f}, "
          f"{len(groups)} groups", flush=True)
    rec_start, mats_start = at_point(ctx, x_start, layout, S, groups, args, scan="threads" not in args.skip)
    points = {"start": rec_start}
    arrays = {"x_start": x_start, **{f"{k}_start": v for k, v in mats_start.items()}}
    start_rec, in_fit = None, None
    if args.scaling_seconds > 0 and "start" not in args.skip:
        # how a run of the engine uses its threads: the same start, capped, on 1 thread and on the run's cores
        in_fit = []
        for hd, t in ((ctx["handle1"], 1), (handle, ctx["cores"])):
            rec_t, _x = run_start(ctx, float(args.scaling_seconds), int(args.start_index), handle=hd, threads=t)
            in_fit.append(rec_t)
            print(f"[bench_jacobian] start on {t} thread(s): {rec_t['simulations']} simulations in "
                  f"{rec_t['seconds']:.1f} s", flush=True)
        if in_fit[0].get("simulations_per_second"):
            for r_ in in_fit:
                r_["speedup_vs_1"] = r_["simulations_per_second"] / in_fit[0]["simulations_per_second"]
    if "start" not in args.skip:
        start_rec, x_mid = run_start(ctx, float(args.start_seconds), int(args.start_index))
        print(f"[bench_jacobian] start: {start_rec['status']}, {start_rec['evaluations']} evaluations, "
              f"{start_rec['jacobians']} Jacobians in {start_rec['seconds']:.1f} s", flush=True)
        rec_mid, mats_mid = at_point(ctx, x_mid, layout, S, groups, args, scan=False)
        points["mid"] = rec_mid
        arrays.update({"x_mid": x_mid, **{f"{k}_mid": v for k, v in mats_mid.items()}})
        start_rec["cost_model"] = cost_model(start_rec, rec_start, rec_mid, n, len(groups))

    jac_dir = ctx["work"] / "jacobian"
    jac_dir.mkdir(parents=True, exist_ok=True)
    np.savez(jac_dir / "arrays.npz", data_rows=layout["data_rows"], structure=S, **arrays)
    rows_file = jac_dir / "rows.json"
    rows_file.write_text(json.dumps([{k: mp[k] for k in ("observable", "experiment", "times", "data_rows")}
                                     for mp in layout["mappings"]]), encoding="utf-8")
    rec = {
        "label": args.label, "note": args.note, "shape_name": args.shape, "model": args.model, "seed": args.seed,
        "knobs": {k: list(v) if isinstance(v, tuple) else v for k, v in ctx["knobs"].items()},
        "shape": ctx["shape"],
        "library": _library(bn), "tool": {"file": str(Path(__file__).resolve()), "git": bn._git_rev(ROOT)},
        "config": {**ctx["shipped"], "cores_resolved": ctx["cores"], "objective": ctx["objective"],
                   "rtol": ctx["rtol"], "atol": ctx["atol"], "optimizer_arguments": ctx["lopts"]},
        "seconds_setup": {k: round(v, 4) for k, v in times.items()},
        "residual_vector": {"rows": layout["n_rows"], "data_rows": layout["n_data"],
                            "prior_rows": layout["prior_rows"][1] - layout["prior_rows"][0],
                            "mappings": len(layout["mappings"])},
        "structure": sinfo,
        "points": points,
        "start": start_rec,
        "in_fit": in_fit,
        "work": {"folder": str(ctx["work"]), "petab_v1": str(Path(ctx["yaml"]).parents[1] / "petab_v1"),
                 "arrays": str(jac_dir / "arrays.npz"), "rows": str(rows_file)},
        "machine": {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
                    "cpus": os.cpu_count(), "load_at_start": load0, "load_at_end": list(os.getloadavg()),
                    "threads": bn._threads()},
        "versions": bn._versions(),
    }
    out = Path(args.out) if args.out else OUT / f"jacobian-{args.label}-{args.model}-{ctx['tag']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("structure", "points", "start", "in_fit")}, indent=2))
    print(f"[bench_jacobian] wrote {out}; work folder kept: {ctx['work']}")
    return rec


def cost_model(start: dict, at_start: dict, at_mid: dict, n: int, groups: int) -> dict:
    """The start's engine seconds against its simulations (evaluations + Jacobians x n): the simulations per
    second, and per point (θ_start, θ_mid: the path lies between them) the serial seconds of one simulation and
    ``effective_threads`` = simulations x those seconds / the start's seconds (about 1 when a run simulates on one
    thread and simulations are all its time; below 1 when the optimizer's own work, or simulations slower than at
    both points, take the rest). ``fd_sparse_seconds_if_proportional``: the same start with way 3's G simulations
    per Jacobian, if its time scales with its simulations."""
    sec = float(start.get("seconds") or 0.0)
    ev, jac, sims = int(start.get("evaluations") or 0), int(start.get("jacobians") or 0), start.get("simulations")
    out: dict = {"evaluations": ev, "jacobians": jac, "simulations": sims, "seconds": sec,
                 "simulations_per_jacobian": {"fd_current": n, "fd_sparse": groups}}
    if not sec or not sims:
        return out
    sims = int(sims)
    out["simulations_per_second"] = sims / sec
    for name, rec in (("at_start", at_start), ("at_mid", at_mid)):
        t_sim = float(rec["fd_current"]["seconds_1_thread"]) / n
        out[name] = {"seconds_per_simulation": t_sim, "effective_threads": sims * t_sim / sec}
    sparse = ev + jac * groups
    out["fd_sparse_simulations"] = sparse
    out["fd_sparse_seconds_if_proportional"] = sec * sparse / sims
    return out


def _library(bn) -> dict:
    import phoskintime

    return {"file": phoskintime.__file__, "version": getattr(phoskintime, "__version__", None),
            "git": bn._git_rev(Path(phoskintime.__file__).resolve().parents[1])}


# ---------------------------------------------------------------------------------------------------------------
# way 4: AMICI (the amici environment)
# ---------------------------------------------------------------------------------------------------------------

def amici_rows(rows: list[dict], obs_ids, ts, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """(sbmlsim data rows, AMICI residual rows) of the same data points, matched by observable and time (AMICI's
    residuals of one condition: time-major, ``it * ny + iy``)."""
    yi = {o: i for i, o in enumerate(obs_ids)}
    ti = {float(t): i for i, t in enumerate(ts)}
    ours, theirs = [], []
    for mp in rows:
        if mp["observable"] not in yi:
            raise ValueError(f"AMICI's model has no observable {mp['observable']}")
        for k, t in enumerate(mp["times"]):
            ours.append(mp["data_rows"][0] + k)
            theirs.append(ti[float(t)] * len(obs_ids) + yi[mp["observable"]])
    ours, theirs = np.asarray(ours, dtype=int), np.asarray(theirs, dtype=int)
    if ours.max(initial=-1) >= n_rows:
        raise ValueError("rows beyond the residual vector")
    return ours, theirs


def main_amici(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Way 4: AMICI forward sensitivities (run in the amici environment).")
    ap.add_argument("record", help="The JSON the first command wrote.")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--model-dir", default=None, help="Where AMICI compiles the model (default <work>/amici_model).")
    args = ap.parse_args(argv)
    path = Path(args.record)
    rec = json.loads(path.read_text(encoding="utf-8"))
    work = Path(rec["work"]["folder"])
    arrays = dict(np.load(rec["work"]["arrays"]))
    rows = json.loads(Path(rec["work"]["rows"]).read_text(encoding="utf-8"))

    from amici.sim import sundials as ams

    from phoskintime.networkmodel.fit import fit_pypesto as fp
    from phoskintime.networkmodel.run.config import ODE_MAX_STEPS

    model_dir = Path(args.model_dir) if args.model_dir else work / "amici_model"
    compiled_before = model_dir.is_dir() and any(model_dir.iterdir())
    load0 = list(os.getloadavg())
    (pproblem, _pp), t_build = _timed(fp.build_problem, Path(rec["work"]["petab_v1"]) / "problem.yaml", model_dir,
                                      rtol=float(rec["config"]["rtol"]), atol=float(rec["config"]["atol"]),
                                      max_steps=int(ODE_MAX_STEPS), steady=False)
    obj = fp._amici_objectives(pproblem.objective)[0]
    fp._call(obj.amici_solver, "set_sensitivity_method", ams.SensitivityMethod_forward)
    names = [pproblem.x_names[i] for i in pproblem.x_free_indices]
    out: dict = {"compile_seconds": None if compiled_before else t_build, "build_seconds": t_build,
                 "compiled_before": compiled_before, "model_dir": str(model_dir), "parameters": len(names),
                 "sensitivity_method": "forward", "load_at_start": load0}
    if len(obj.edatas) != 1:
        raise SystemExit(f"{len(obj.edatas)} conditions: the row matching handles one")
    for point in ("start", "mid"):
        if f"x_{point}" not in arrays:
            continue
        x = np.asarray(arrays[f"x_{point}"], dtype=float)
        if len(x) != len(names):
            raise SystemExit(f"{len(x)} sbmlsim parameters, {len(names)} AMICI parameters")

        def call():
            return obj(x, sensi_orders=(0, 1), mode="mode_res", return_dict=True)

        _ = call()  # the first call sets the solver up
        res, t = _median_time(call, args.repeat)
        rdata = res["rdatas"][0]
        ours, theirs = amici_rows(rows, list(obj.amici_model.get_observable_ids()), list(rdata.ts),
                                  int(arrays["data_rows"].size))
        J1 = arrays[f"J1_{point}"]
        sres = np.asarray(res["sres"], dtype=float)
        ramici = np.asarray(res["res"], dtype=float)[theirs]
        r_ours = arrays[f"r_{point}"][ours]
        # the sign of AMICI's residuals against sbmlsim's weighted residuals, from the residual values themselves
        sign = -1.0 if float(np.dot(r_ours, ramici)) < 0 else 1.0
        scale = float(np.max(np.abs(r_ours))) or 1.0
        Ja = np.zeros_like(J1)
        Ja[ours] = sign * sres[theirs]
        J3 = arrays[f"J3_{point}"]
        entry = {"seconds": t, "status": int(rdata.status), "rows_matched": int(ours.size),
                 "sign_vs_sbmlsim": sign,
                 "residuals_max_rel": float(np.max(np.abs(sign * ramici - r_ours)) / scale),
                 "agreement_data_rows": agreement(Ja, J1, ours),
                 "fd_sparse_vs_amici": agreement(J3, Ja, ours)}
        if f"Jsens_{point}" in arrays:
            Js = arrays[f"Jsens_{point}"]
            full = np.zeros_like(J1)
            full[:Js.shape[0]] = Js
            entry["sensitivities_vs_amici"] = agreement(full, Ja, ours)
        if f"ref_{point}" in arrays:
            cols = [int(c) for c in arrays[f"ref_cols_{point}"]]
            entry["reference_error_data_rows"] = columns_error(Ja, arrays[f"ref_{point}"], cols, ours)
        if "structure" in arrays:
            entry["structure_check"] = superset_check(arrays["structure"][ours], Ja[ours], exact=True)
        out[point] = entry
    out["load_at_end"] = list(os.getloadavg())
    try:
        from importlib.metadata import version

        out["versions"] = {p: version(p) for p in ("amici", "pypesto", "petab")}
    except Exception as exc:  # noqa: BLE001 - recorded
        out["versions"] = f"unavailable: {exc}"
    rec["amici"] = out
    path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "amici":
        sys.exit(0 if main_amici(sys.argv[2:]) else 1)
    sys.exit(0 if main() else 1)
