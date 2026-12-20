"""Steady states of the SBML model: simulation to rest, an optional Newton polish, bounded Jacobians (KNOWN_ISSUES V57).

Owner decision (2026-12-20, round 3): the default method simulates the model to rest, with a convergence check on the
norm of the right-hand side; a Newton polish is optional; a time limit gives a clear error instead of a stall; the
conservation laws come from the structure, with the conserved totals of the actual initial state; the run log names
the method of each steady state.

The rest point is the one under the model held at time ``t0`` (the pre-stimulus drive, T1.2): every reference to
time in the model's rules, reactions and events reads ``t0`` (``frozen_time_sbml``), so the forward simulation is of
the autonomous system ``dy/dt = f(t0, y)``, the same system roadrunner's Newton solver sees at model time ``t0``.

- **Convergence:** ``max_i |f_i(t0, y)| <= tol``, the absolute maximum norm of the right-hand side, not scaled by the
  state. It is the acceptance rule of v0.7.x (``steady_state_tol``, default 1e-8), unchanged.
- **Limits:** the simulated time (``steady_state_max_time``, minutes of model time after ``t0``) and the wall time
  (``steady_state_wall_time``, seconds, one budget for the simulation, the polish and the stability check). The
  simulation advances one CVODE step at a time (roadrunner ``oneStep``) and checks both limits after every step, so
  it stops within one step of a limit.
- **Newton polish** (``steady_state_method = "simulation+newton"``): Newton steps from the simulated point with a
  central-difference Jacobian of the SBML rates, on the conservation-reduced system ``y = y_s + Z u`` (``Z`` an
  orthonormal basis of the null space of the conservation matrix Γ; without laws ``Z = I``), with a backtracking
  line search. The polished point is kept only if it lowers the RHS norm, stays non-negative (>= −tol) and keeps the
  conserved totals; otherwise the simulated point is kept and the reason recorded.
- **v0.7.x's method** (``"newton"``, roadrunner's Newton solver alone, which resets the model time to 0): only the
  rebuild of a finished run uses it (a run that did not record the option ran with it). A new run cannot select it
  (KNOWN_ISSUES V65): the config key, the command-line flag and ``SteadyStateOptions`` refuse it with
  ``LEGACY_REFUSAL``.
- **Stability:** the eigenvalues of the central-difference Jacobian (of ``Zᵀ J Z`` with conservation laws: the
  conserved directions have eigenvalue 0), computed only up to ``EIGEN_MAX_STATES`` states and within the wall-time
  budget; otherwise the check is skipped and the record says so. roadrunner's ``getFullJacobian`` is not used.

References:
    - Conservation laws as the left null space of the stoichiometry matrix: Reder C. (1988) Metabolic control
      theory: a structural approach. J Theor Biol 135(2): 175–201. https://doi.org/10.1016/S0022-5193(88)80073-0
    - [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020))
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

#: the steady-state methods a run can select: forward simulation to rest (default) and the same with a Newton polish
METHODS = ("simulation", "simulation+newton")
#: v0.7.x's roadrunner Newton solve (NLEQ2) alone, which resets the model time to 0: only the rebuild of a finished run
#: uses it (a run that did not record the option ran with it; KNOWN_ISSUES V65, owner decision 2026-12-20)
LEGACY_METHOD = "newton"
#: why a new run cannot select LEGACY_METHOD (the config key, the command-line flag and SteadyStateOptions)
LEGACY_REFUSAL = ('steady_state_method = "newton" (v0.7.x\'s roadrunner steady-state solve, which resets the model time '
                  'to 0) is kept only to rebuild runs made before the option and cannot be selected for a new run '
                  '(KNOWN_ISSUES V65): use "simulation" (the default) or "simulation+newton".')
#: default simulated-time limit, minutes of model time after t0 (about 19 years; a mode with a rate of 1e-5 per minute
#: decays by a factor e^-100 in it); the run option steady_state_max_time (run.options) has the same default
DEFAULT_MAX_TIME = 1e7
#: default wall-time limit of one steady state, seconds (the simulation, the polish and the stability check); the run
#: option steady_state_wall_time has the same default
DEFAULT_WALL_TIME = 60.0
#: largest state count whose stability (eigenvalues of the Jacobian) is computed
EIGEN_MAX_STATES = 1000
#: Newton iterations of the polish
POLISH_MAX_ITERATIONS = 10
#: each CVODE step of a steady-state simulation aims at most this many times the model time reached (at least 1 min)
#: ahead
HORIZON_FACTOR = 1e6
#: the parameter that replaces time in the model of a steady-state simulation (frozen_time_sbml)
T_HOLD = "phoskintime_t_hold"


@dataclass(frozen=True)
class SteadyStateOptions:
    """How a steady state is computed: ``method`` (``METHODS``), ``max_time`` (minutes of model time) and
    ``wall_time`` (seconds). ``finished_run``: the options of a finished run being rebuilt, the only case that takes
    ``LEGACY_METHOD`` ("newton"; V65); otherwise it is refused with ``LEGACY_REFUSAL``."""

    method: str = "simulation"
    max_time: float = DEFAULT_MAX_TIME
    wall_time: float = DEFAULT_WALL_TIME
    finished_run: bool = False

    def __post_init__(self):
        if self.method == LEGACY_METHOD:
            if not self.finished_run:
                raise ValueError(LEGACY_REFUSAL)
        elif self.method not in METHODS:
            raise ValueError(f"steady_state_method must be one of {METHODS}, got {self.method!r}")
        if not (float(self.max_time) > 0.0 and float(self.wall_time) > 0.0):
            raise ValueError(f"steady_state_max_time and steady_state_wall_time must be > 0, got {self.max_time!r} "
                             f"and {self.wall_time!r}")

    @classmethod
    def of(cls, sys) -> "SteadyStateOptions":
        """The options of a System: its ``steady_state_options`` dict (the run's ``steady_state_method``,
        ``steady_state_max_time``, ``steady_state_wall_time`` and ``finished_run``;
        ``fit.posterior_objective.build_run_system``), else the defaults of the run-option registry."""
        from phoskintime.networkmodel.run.options import BY_KEY

        given = dict(getattr(sys, "steady_state_options", None) or {})

        def get(key):
            return given.get(key, BY_KEY[key].default)

        return cls(method=str(get("steady_state_method")), max_time=float(get("steady_state_max_time")),
                   wall_time=float(get("steady_state_wall_time")), finished_run=bool(given.get("finished_run")))


class SteadyStateError(RuntimeError):
    """No accepted steady state; the message names the model, the method, the limit, the time reached and the last
    RHS norm, and how to raise the limit. ``record`` is the method record (``SbmlModel.last_steady_state``)."""

    def __init__(self, message: str, record: dict | None = None):
        super().__init__(message)
        self.record = dict(record or {})


class Deadline:
    """A wall-time budget of ``seconds`` from now."""

    def __init__(self, seconds: float):
        self.start = time.perf_counter()
        self.seconds = float(seconds)

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def expired(self) -> bool:
        return self.elapsed() > self.seconds


def max_abs(v) -> float:
    """``max |v|`` (inf for a non-finite entry, 0 for an empty vector)."""
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return 0.0
    m = float(np.abs(v).max())  # NaN propagates
    return m if m == m else float("inf")


def frozen_time_sbml(sbml: str, symbol: str = T_HOLD) -> str:
    """The SBML model with every reference to time in its rules, reaction rate laws, events and constraints replaced
    by the constant parameter ``symbol`` (value 0; set it to t0 before a simulation): the model held at a time.

    Initial assignments keep their ``time`` (they are evaluated at the reset, at time 0, as in the model itself).

    Args:
        sbml (str): The SBML document.
        symbol (str): The id of the new parameter.

    Returns:
        str: The new SBML document.

    Raises:
        ValueError: If the model already has an element with id ``symbol``.
    """
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    m = doc.getModel()
    if m.getElementBySId(symbol) is not None:
        raise ValueError(f"the model already has an element {symbol!r}")

    def swap(ast):
        if ast is None:
            return
        if ast.getType() == libsbml.AST_NAME_TIME:
            ast.setType(libsbml.AST_NAME)
            ast.setName(symbol)
            ast.setDefinitionURL("")
        for i in range(ast.getNumChildren()):
            swap(ast.getChild(i))

    holders = []
    holders += [r for r in m.getListOfRules()]
    holders += [r.getKineticLaw() for r in m.getListOfReactions() if r.isSetKineticLaw()]
    holders += [c for c in m.getListOfConstraints()]
    for e in m.getListOfEvents():
        holders += [x for x in (e.getTrigger(), e.getDelay(), e.getPriority()) if x is not None]
        holders += [a for a in e.getListOfEventAssignments()]
    for h in holders:
        if h is not None and h.isSetMath():
            ast = h.getMath().deepCopy()
            swap(ast)
            h.setMath(ast)
    p = m.createParameter()
    p.setId(symbol)
    p.setValue(0.0)
    p.setConstant(True)
    if m.isSetTimeUnits():
        p.setUnits(m.getTimeUnits())
    return libsbml.writeSBMLToString(doc)


def simulate_to_rest(rr, order, *, t0: float, tol: float, max_time: float, deadline: Deadline, rtol: float,
                     atol: float, max_steps: int) -> dict:
    """Integrate ``rr`` (set to its start state at model time ``t0``) one CVODE step at a time until
    ``max |dy/dt| <= tol`` (``order``: PhosKinTime's state order into roadrunner's floating species), the model time
    passes ``t0 + max_time`` or the wall-time ``deadline`` expires.

    Returns:
        dict: ``status`` ("converged" | "max_time" | "wall_time" | "failed"), ``y`` (the last state, PhosKinTime's
            order), ``time_reached`` (minutes after ``t0``), ``max_abs_rate`` (at ``y``), ``steps`` and, for
            "failed", ``error``.
    """
    integ = rr.integrator
    integ.relative_tolerance = float(rtol)
    integ.absolute_tolerance = float(atol)
    integ.maximum_num_steps = int(max_steps)
    integ.variable_step_size = True
    t_end = float(t0) + float(max_time)

    def state():
        return np.asarray(rr.model.getFloatingSpeciesAmounts(), dtype=float)[order]

    def norm():
        return max_abs(np.asarray(rr.getRatesOfChange(), dtype=float)[order])

    t, steps, n = float(t0), 0, norm()
    out = {"status": "converged", "steps": 0}
    while n > tol:
        if not np.isfinite(n):
            out.update(status="failed", error="the right-hand side is not finite")
            break
        if deadline.expired():
            out["status"] = "wall_time"
            break
        if t >= t_end:
            out["status"] = "max_time"
            break
        try:  # one CVODE step toward a horizon that grows with the time reached (CVODE sizes its first step from
            # the horizon, so an astronomically far one would make it fail)
            t = float(rr.oneStep(t, min(t_end - t, HORIZON_FACTOR * max(1.0, t - float(t0))), steps == 0))
        except Exception as err:  # CVODE's own failure (too much work, error test, ...)
            out.update(status="failed", error=str(err).splitlines()[0][:200])
            break
        steps += 1
        n = norm()
    out.update(y=state(), time_reached=t - float(t0), max_abs_rate=n, steps=steps)
    return out


def rates_function(rr, order):
    """``F(y)``: dy/dt of ``rr`` at its current time and parameters, at the state ``y`` (PhosKinTime's order)."""
    def F(y):
        full = np.asarray(rr.model.getFloatingSpeciesAmounts(), dtype=float).copy()
        full[order] = np.asarray(y, dtype=float)
        rr.model.setFloatingSpeciesAmounts(full)
        return np.asarray(rr.getRatesOfChange(), dtype=float)[order]

    return F


def fd_jacobian(F, y, *, deadline: Deadline | None = None):
    """∂F/∂y by central differences (step 1e-6·max(1, |y_j|); forward where ``y_j - h < 0``), column by column.

    Returns:
        numpy.ndarray | None: The Jacobian, or None when the ``deadline`` expired before the last column.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    J = np.empty((n, n))
    f0 = None
    for j in range(n):
        if deadline is not None and deadline.expired():
            return None
        h = 1e-6 * max(1.0, abs(y[j]))
        e = np.zeros(n)
        e[j] = h
        if y[j] - h >= 0.0:
            J[:, j] = (F(y + e) - F(y - e)) / (2.0 * h)
        else:
            if f0 is None:
                f0 = F(y)
            J[:, j] = (F(y + e) - f0) / h
    return J


def conservation_basis(laws, state_map):
    """(Γ, Z): the conservation matrix of ``laws`` (one ``{species: coefficient}`` per law, ``model.conservation``)
    over the state vector ``state_map``, and an orthonormal basis Z of its null space (the directions the dynamics
    move in). Without laws: an empty Γ and Z = None (the identity)."""
    pos = {s: i for i, s in enumerate(state_map)}
    rows = []
    for law in laws or ():
        r = np.zeros(len(state_map))
        for s, c in law.items():
            if s in pos:
                r[pos[s]] = float(c)
        if np.any(r):
            rows.append(r)
    if not rows:
        return np.zeros((0, len(state_map))), None
    from scipy.linalg import null_space

    G = np.vstack(rows)
    return G, null_space(G)


def stability(J, Z) -> float:
    """The largest real part of the eigenvalues of J (of Zᵀ J Z when Z is given: the conservation-reduced system)."""
    A = J if Z is None else Z.T @ J @ Z
    if A.size == 0:
        return float("-inf")
    return float(np.max(np.linalg.eigvals(A).real))


def newton_polish(F, y, Z, *, tol: float, deadline: Deadline, max_iterations: int = POLISH_MAX_ITERATIONS) -> dict:
    """Newton steps on F(y) = 0 from ``y`` in the directions Z (the conservation-reduced system; None: every
    direction), with a central-difference Jacobian and a backtracking line search on ``max |F|``. Stops when an
    iteration no longer lowers the norm, after ``max_iterations``, or at the ``deadline``.

    Returns:
        dict: ``y`` (the best point), ``max_abs_rate`` (there), ``iterations`` and ``stopped`` (why it stopped).
    """
    y = np.asarray(y, dtype=float).copy()
    f = F(y)
    best = max_abs(f)
    it, stopped = 0, f"{max_iterations} iterations"
    while it < max_iterations:
        if best == 0.0:
            stopped = "the right-hand side is 0"
            break
        J = fd_jacobian(F, y, deadline=deadline)
        if J is None:
            stopped = "the wall-time limit (Jacobian)"
            break
        A = J if Z is None else Z.T @ J @ Z
        b = -(f if Z is None else Z.T @ f)
        try:
            du = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            du = np.linalg.lstsq(A, b, rcond=None)[0]
        step = du if Z is None else Z @ du
        lam, taken = 1.0, False
        while lam >= 1.0 / 1024:
            y_try = y + lam * step
            f_try = F(y_try)
            n_try = max_abs(f_try)
            if n_try < best:
                y, f, best, taken = y_try, f_try, n_try, True
                break
            lam /= 2.0
        it += 1
        if not taken:
            stopped = "no further decrease of max |dy/dt|"
            break
        if deadline.expired():
            stopped = "the wall-time limit"
            break
    return {"y": y, "max_abs_rate": best, "iterations": it, "stopped": stopped}


def label(method: str, n_laws: int, *, polished: bool | None = None) -> str:
    """The method of a steady state in words, as the run log and the records give it.

    Args:
        method (str): One of ``METHODS``, or ``LEGACY_METHOD``.
        n_laws (int): The model's conservation laws.
        polished (bool | None): For "simulation+newton", whether the polished point was kept (None: not known yet,
            the configured method).

    Returns:
        str: For example "simulation, full system (no conservation laws)", "simulation + newton, conservation-reduced
            (2 laws, conserved totals from the initial state)" or v0.7.x's "newton, full system (no conservation
            laws)".
    """
    if method == "newton":
        return ("newton, moiety-reduced (conserved totals from the initial state)" if n_laws
                else "newton, full system (no conservation laws)")
    if not n_laws:
        laws = ", full system (no conservation laws)"
    elif method == "simulation" or polished is False:  # the simulation keeps the totals; nothing is reduced
        laws = f", {n_laws} conservation law{'s' if n_laws != 1 else ''} (conserved totals from the initial state)"
    else:
        laws = (f", conservation-reduced ({n_laws} law{'s' if n_laws != 1 else ''}, conserved totals from the "
                "initial state)")
    if method == "simulation":
        return "simulation" + laws
    if polished is False:
        return "simulation (Newton polish not kept)" + laws
    return "simulation + newton" + laws


def limit_message(record: dict, *, model: str, n_states: int, tol: float, options: SteadyStateOptions) -> str:
    """The error of a steady state that did not converge: the model, the method, the limit, the time reached, the
    last RHS norm and how to raise the limit."""
    status = record.get("status")
    head = (f"steady state of model {model!r} ({n_states} states): {record.get('method_label', options.method)} did "
            f"not reach max |dy/dt| <= {tol:g}")
    where = (f"reached {record.get('time_reached', float('nan')):g} min of model time after t0 in "
             f"{record.get('wall_time_s', float('nan')):.3g} s; last max |dy/dt| = "
             f"{record.get('max_abs_rate', float('nan')):.3g}")
    if status == "wall_time":
        return (f"{head} within the wall-time limit of {options.wall_time:g} s ({where}). Raise "
                f"[networkmodel] steady_state_wall_time (command line --steady-state-wall-time).")
    if status == "max_time":
        return (f"{head} within the simulated-time limit of {options.max_time:g} min ({where}). Raise "
                f"[networkmodel] steady_state_max_time (command line --steady-state-max-time).")
    if status == "rejected":  # converged, then refused by the acceptance rule
        return (f"steady state of model {model!r} ({n_states} states): {record.get('method_label', options.method)} "
                f"was refused, {record.get('error', status)} ({where}).")
    return f"{head}: {record.get('error', status)} ({where})."
