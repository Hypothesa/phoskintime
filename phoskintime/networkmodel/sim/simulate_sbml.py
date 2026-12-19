"""Simulation of a System through its SBML model in libroadrunner (owner decisions PHASE_FINAL_ADD4/ADD6: the
trajectories of every output come from the SBML model the fit uses, not from the JAX right-hand side).

The System's reaction plan (``phoskintime.networkmodel.exchange.sbml.make_plan``) is written once per System with sbmlutils
(``phoskintime.networkmodel.exchange.sbml_model``, Gate 1) and loaded into roadrunner; every call sets the System's current
parameters (c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale; the derived quantities are assignment rules) and initial
state, and integrates with CVODE.

Entry points: ``simulate`` (trajectory at given times, PhosKinTime's state order) and ``rates`` (dy/dt at (t, y)).

See Also:
    - [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)):
      [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html)
    - [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)):
      [docs](https://sundials.readthedocs.io/en/latest/cvode/index.html)
    - [SBML](https://github.com/sbmlteam/sbml-specifications) ([Keating et al. 2020](https://doi.org/10.15252/msb.20199110)):
      [docs](https://sbml.org/documents/specifications/)
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

def _param_keys() -> tuple:
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    return tuple(ParameterTable.default().ids)


#: The parameter groups of the shipped parameter table (a System of another mechanism: ``table_of(sys).ids``).
PARAM_KEYS = _param_keys()


def _parameters(sys) -> dict:
    """The System's current parameters as the plan's dict (the groups of its parameter table; a global group as a
    float)."""
    from phoskintime.networkmodel.model.parameter_table import table_of

    out = {}
    for g in table_of(sys).groups:
        v = np.asarray(getattr(sys, g.id), dtype=float)
        out[g.id] = float(v.reshape(-1)[0]) if g.per == "global" else v
    for lam in ("lambda_kin", "lambda_tf"):  # fitted weight smoothing: λ is an SBML parameter (make_plan)
        if getattr(sys, "smoothing_targets", None) is not None and getattr(sys, f"fitted_{lam}", None) is not None:
            out[lam] = float(getattr(sys, f"fitted_{lam}"))
    return out


class _DataStart:
    """The System with ``y0()`` = its data-built state: the initial amounts written into the SBML file (every
    simulation sets its own initial state; under steady_state_all the rest point needs the model first)."""

    def __init__(self, sys):
        self._s = sys

    def __getattr__(self, name):
        return getattr(self._s, name)

    def y0(self):
        return self._s.data_y0()


class _RestStart(_DataStart):
    """The System with ``y0()`` = the rest state of its current parameters (initial_condition_policy
    "steady_state_all"): the initial amounts of an exported fitted model (KNOWN_ISSUES V45)."""

    def __init__(self, sys):
        super().__init__(sys)
        # PhosKinTime's rule accepts states down to -tol; an SBML amount cannot be negative
        self._rest = np.maximum(np.asarray(sys.steady_state_y0(), dtype=float), 0.0)

    def y0(self):
        return self._rest.copy()


def _log():
    from phoskintime.config.logconf import setup_logger

    return setup_logger(__name__)


def _check_state_map(floating, state_map) -> None:
    """Raise RuntimeError unless every floating species of the SBML model has exactly one state index (the plan's
    ``state_map``): a species without one would be integrated from an unset value (``SbmlModel._set_state``)."""
    missing = sorted(set(floating) - set(state_map))
    extra = sorted(set(state_map) - set(floating))
    if missing or extra or len(state_map) != len(floating) or len(set(state_map)) != len(state_map):
        raise RuntimeError(f"the SBML model's floating species and the System's state vector differ: species without "
                           f"a state index {missing[:10]}, state indices without a species {extra[:10]} "
                           f"({len(floating)} floating species, {len(state_map)} states); every species of the extra "
                           "block (model.templates) needs its place in the state vector")


class SbmlModel:
    """The SBML model of a System in roadrunner, with the System's parameter ids (see the module docstring)."""

    #: fixed-point iterations of the rest point of a model that reads its initial amounts (steady_state)
    REST_ITERATIONS = 50

    def __init__(self, sys, model_code: int, *, drive_extrapolation: str | None = None,
                 drive_baseline_tau: float | None = None):
        import roadrunner

        from phoskintime.networkmodel.exchange import sbml as ex
        from phoskintime.networkmodel.exchange import sbml_model as sm

        self.model_code = int(model_code)
        start = _DataStart(sys)
        plan = ex.make_plan(start, _parameters(sys), model_code=self.model_code,
                            drive_extrapolation=drive_extrapolation, drive_baseline_tau=drive_baseline_tau)
        tmp = Path(tempfile.mkdtemp(prefix="phoskintime_sbml_"))
        try:
            res = sm.write_sbml(plan, start, tmp / "model.xml")
            if res["errors"]:
                raise RuntimeError(f"the SBML model of the System has {res['errors']} errors: {res['messages']}")
            self.sbml = (tmp / "model.xml").read_text(encoding="utf-8")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.rr = roadrunner.RoadRunner(self.sbml)
        self.state_map = list(plan.state_map)
        self._lambdas = {lam for lam in ("lambda_kin", "lambda_tf") if lam in plan.parameters}
        # initial amounts read by the formulas ({P0}, {R0}, {x0}; exchange.sbml): initial assignments, evaluated
        # from the initial state at every start (start)
        self._initial = bool(getattr(plan, "initial_assignments", None))
        #: the model's conservation laws (model.conservation; the steady-state method follows them)
        self.conservation_laws = list(getattr(plan, "conservation_laws", None) or [])
        self.last_steady_state: dict = {}
        fl = list(self.rr.model.getFloatingSpeciesIds())
        _check_state_map(fl, self.state_map)
        self._order = np.array([fl.index(s) for s in self.state_map], dtype=int)
        self._n_floating = len(fl)
        from phoskintime.networkmodel.model.parameter_table import table_of

        table = table_of(sys)
        # a group computed at t0 (initial = "..." in [[parameters]]) is the SBML initial assignment's, not θ's
        derived = set(getattr(getattr(sys, "mechanism", None), "derived", None) or {})
        self._ids = {g.id: table.sbml_ids_of(g, sys.idx) for g in table.groups if g.id not in derived}
        self._derived = bool(derived)

    def set_parameters(self, sys, rr=None, *, init: bool = False) -> None:
        """Set the System's current parameters (on ``rr``, default the model's instance); ``init``: as their initial
        values (``init(<id>)``), which the initial assignments read at the next ``resetAll``."""
        p = _parameters(sys)
        m = (self.rr if rr is None else rr).model
        wrap = (lambda s: f"init({s})") if init else (lambda s: s)
        for key, ids in self._ids.items():
            for sid_, v in zip(ids, np.asarray(p[key], float).reshape(-1)):
                m[wrap(sid_)] = float(v)
        for lam in ("lambda_kin", "lambda_tf"):
            if lam in p and lam in self._lambdas:
                m[wrap(lam)] = p[lam]

    def start(self, sys, t0: float, y0) -> None:
        """Reset to the start of a solve: the System's current parameters, model time ``t0`` and the state ``y0``.
        A model whose formulas read initial amounts (initial assignments, ``exchange.sbml``) takes ``y0`` as its
        initial amounts and re-evaluates them (roadrunner ``resetAll``); the others as before (``reset``)."""
        rr = self.rr
        if self._initial:
            state = np.empty(self._n_floating)
            state[self._order] = np.asarray(y0, dtype=float)
            rr.model.setFloatingSpeciesInitAmounts(state)
            if self._derived:  # a parameter computed at t0 (initial = "..."): from the current θ
                self.set_parameters(sys, init=True)
            rr.resetAll()
        else:
            rr.reset()
        self.set_parameters(sys)
        rr.model.setTime(float(t0))
        self._set_state(y0)

    def _set_state(self, y) -> None:
        if self._order.size != self._n_floating:  # every floating species has a state index (_check_state_map)
            _check_state_map(list(self.rr.model.getFloatingSpeciesIds()), self.state_map)
        state = np.empty(self._n_floating)
        state[self._order] = np.asarray(y, dtype=float)
        self.rr.model.setFloatingSpeciesAmounts(state)

    def simulate(self, sys, t_eval, *, rtol: float, atol: float, max_steps: int, y0=None) -> np.ndarray:
        """Trajectory from ``y0`` (default ``sys.y0()``) at ``t_eval`` (first time = start), rows in ``t_eval``
        order, columns in PhosKinTime's state order."""
        t = np.asarray(t_eval, dtype=float)
        y0 = np.asarray(sys.y0() if y0 is None else y0, dtype=float)
        rr = self.rr
        self.start(sys, float(t[0]), y0)
        integ = rr.integrator
        integ.relative_tolerance = float(rtol)
        integ.absolute_tolerance = float(atol)
        integ.maximum_num_steps = int(max_steps)
        if t.size == 1:
            return y0[None, :]
        rr.timeCourseSelections = ["time"] + self.state_map
        out = np.asarray(rr.simulate(times=[float(x) for x in t]), dtype=float)
        return out[:, 1:]

    def steady_state(self, sys, *, t0: float, guess, tol: float):
        """Rest point under the drive held at ``t0`` (T1.2; the pre-stimulus drive) for the System's current
        parameters, or None when it is not accepted.

        roadrunner's steady-state solver (Newton, NLEQ2; no pre-simulation, so model time stays at ``t0``) from
        ``guess``; accepted with PhosKinTime's rule (phoskintime.common.initial_conditions.nonlinear_steady_state): max |dy/dt| <=
        ``tol``, every state >= −``tol`` and every eigenvalue of the Jacobian with a negative real part.

        The method follows the model's conservation laws (``model.conservation``, recorded at compile time):

        - none (every shipped file): Newton on the full system, roadrunner's moiety analysis off;
        - some: Newton on the moiety-reduced system (a second roadrunner instance with the analysis on), each
          conserved total set explicitly from ``guess`` after the rebuild, stability judged on the reduced Jacobian.
          The rest point keeps the totals of ``guess`` (the actual initial state), not those of the SBML file.

        A model that reads its initial amounts iterates until they are the rest point itself. A failed solve is
        logged with its method and returns None; there is no other method behind it. ``last_steady_state`` records
        the method and the outcome of the last call.
        """
        laws = bool(self.conservation_laws)
        method = ("newton, moiety-reduced (conserved totals from the initial state)" if laws
                  else "newton, full system (no conservation laws)")
        rr = self._steady_runner() if laws else self.rr
        y = np.asarray(guess, dtype=float)
        self.last_steady_state = {"method": method, "conservation_laws": len(self.conservation_laws),
                                  "accepted": False}
        for _ in range(self.REST_ITERATIONS if self._initial else 1):
            self._start_on(rr, sys, t0, y)
            if laws:
                self._set_conserved_totals(rr, y)
            try:
                solver = rr.getSteadyStateSolver()
                if "allow_presimulation" in solver.getSettings():
                    solver.setValue("allow_presimulation", False)
                if "auto_moiety_analysis" in solver.getSettings():
                    # never the solver's own analysis: it regenerates the model and resets its initial amounts (and
                    # initial assignments) to the SBML file's (tests/test_conservation.py)
                    solver.setValue("auto_moiety_analysis", False)
                rr.steadyState()
            except Exception as err:
                _log().warning(f"[SteadyState] {method}: the solve failed ({str(err).splitlines()[0][:200]}); no "
                               "steady state")
                self.last_steady_state["error"] = str(err).splitlines()[0][:200]
                return None
            rr.model.setTime(float(t0))
            fl = np.asarray(rr.model.getFloatingSpeciesAmounts(), dtype=float)
            y_new = fl[self._order_of(rr)]
            done = float(np.max(np.abs(y_new - y), initial=0.0)) <= tol
            y = y_new
            if done:
                break
        else:
            if self._initial:
                _log().warning(f"[SteadyState] {method}: the initial amounts did not settle in "
                               f"{self.REST_ITERATIONS} solves; no steady state")
                self.last_steady_state["error"] = "initial amounts did not settle"
                return None
        if self._initial:  # the accepted state's own initial amounts
            self.start(sys, t0, y)
        resid = self.rates(sys, t0, y)
        if laws:  # the conserved directions have eigenvalue 0: stability on the reduced system
            self._start_on(rr, sys, t0, y)
            self._set_conserved_totals(rr, y)
            J = np.asarray(rr.getReducedJacobian(), dtype=float)
        else:
            J = np.asarray(rr.getFullJacobian(), dtype=float)[np.ix_(self._order, self._order)]
        ok = (np.all(np.isfinite(y)) and float(np.max(np.abs(resid))) <= tol and float(np.min(y)) >= -tol
              and float(np.max(np.linalg.eigvals(J).real)) < 0.0)
        self.last_steady_state["accepted"] = bool(ok)
        return y if ok else None

    def _steady_runner(self):
        """The moiety-reduced roadrunner instance of a model with conservation laws (built once)."""
        import roadrunner

        if getattr(self, "_rr_reduced", None) is None:
            rr = roadrunner.RoadRunner(self.sbml)
            rr.conservedMoietyAnalysis = True
            self._rr_reduced = rr
            _log().info(f"[SteadyState] the model has {len(self.conservation_laws)} conservation law(s): steady "
                        "states by Newton on the moiety-reduced system, totals from the initial state")
        return self._rr_reduced

    def _order_of(self, rr):
        if rr is self.rr:
            return self._order
        fl = list(rr.model.getFloatingSpeciesIds())
        return np.array([fl.index(s) for s in self.state_map], dtype=int)

    def _start_on(self, rr, sys, t0: float, y0) -> None:
        """``start`` on ``rr`` (the model's instance or its moiety-reduced one)."""
        if rr is self.rr:
            self.start(sys, t0, y0)
            return
        order = self._order_of(rr)
        state = np.asarray(rr.model.getFloatingSpeciesInitAmounts(), dtype=float).copy()
        state[order] = np.asarray(y0, dtype=float)
        rr.model.setFloatingSpeciesInitAmounts(state)
        if self._derived:
            self.set_parameters(sys, rr=rr, init=True)
        rr.resetAll()
        self.set_parameters(sys, rr=rr)
        rr.model.setTime(float(t0))
        rr.model.setFloatingSpeciesAmounts(state)

    def _set_conserved_totals(self, rr, y) -> None:
        """Each conserved total of ``rr`` from the state ``y`` (PhosKinTime's order): Γ y, roadrunner's own
        conservation matrix, so the rebuild's totals (the SBML file's) are replaced by the initial state's."""
        G = rr.getConservationMatrix()
        cols = [str(c) for c in G.colnames]
        state = dict(zip(self.state_map, np.asarray(y, dtype=float)))
        amounts = dict(zip(rr.model.getFloatingSpeciesIds(), rr.model.getFloatingSpeciesAmounts()))
        vec = np.array([state.get(c, amounts.get(c, 0.0)) for c in cols], dtype=float)
        rr.model.setConservedMoietyValues(np.asarray(G, dtype=float) @ vec)

    def rest_report(self, sys, t: float, y) -> dict:
        """How close ``y`` is to rest at time ``t``: max |dy/dt|, the smallest state and the largest real part of the
        Jacobian's eigenvalues (roadrunner's full Jacobian)."""
        dy = self.rates(sys, t, y)
        J = np.asarray(self.rr.getFullJacobian(), dtype=float)[np.ix_(self._order, self._order)]
        return {"max_abs_rate": float(np.max(np.abs(dy))), "min_state": float(np.min(np.asarray(y, float))),
                "max_real_eigenvalue": float(np.max(np.linalg.eigvals(J).real))}

    def rates(self, sys, t: float, y) -> np.ndarray:
        """dy/dt at (t, y) with the System's current parameters, in PhosKinTime's state order."""
        self.set_parameters(sys)
        self.rr.model.setTime(float(t))
        self._set_state(y)
        na = self.rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        vals = np.asarray(na, dtype=float).ravel()
        return vals[[cols.index(s) for s in self.state_map]]

    def values(self, sys, t: float, y, ids) -> np.ndarray:
        """Values of the model's assignment rules (or any symbol) ``ids`` at the state (t, y), with the System's
        current parameters: no solve."""
        self.set_parameters(sys)
        self.rr.model.setTime(float(t))
        self._set_state(y)
        return np.array([float(self.rr[i]) for i in ids], dtype=np.float64)


def model_of(sys) -> SbmlModel:
    """The System's SbmlModel (built once and kept on the System)."""
    from phoskintime.networkmodel.run.config import MODEL

    m = getattr(sys, "_sbml_model", None)
    if m is None:
        # the System's own mechanism (a model without data: model.unfitted) names its family; a run's agrees with
        # MODEL (mechanism.for_run refuses a mismatch)
        code = getattr(getattr(sys, "mechanism", None), "model_code", None)
        m = SbmlModel(sys, int(MODEL if code is None else code))
        sys._sbml_model = m
    return m


def simulate(sys, t_eval, *, rtol: float, atol: float, max_steps: int, y0=None) -> np.ndarray:
    """Trajectory of the System's SBML model from ``y0`` (default ``sys.y0()``) at ``t_eval`` (see
    ``SbmlModel.simulate``).

    See Also:
        - [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)):
          [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html)
        - [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)):
          [docs](https://sundials.readthedocs.io/en/latest/cvode/index.html)
    """
    return model_of(sys).simulate(sys, t_eval, rtol=rtol, atol=atol, max_steps=max_steps, y0=y0)


def steady_state(sys, *, t0: float, guess, tol: float):
    """Accepted rest point of the System's SBML model under the drive held at ``t0``, or None (see
    ``SbmlModel.steady_state``)."""
    return model_of(sys).steady_state(sys, t0=t0, guess=guess, tol=tol)


def rest_report(sys, t: float, y) -> dict:
    """How close ``y`` is to rest at ``t`` on the System's SBML model (see ``SbmlModel.rest_report``)."""
    return model_of(sys).rest_report(sys, t, y)


def rates(sys, t: float, y) -> np.ndarray:
    """dy/dt of the System's SBML model at (t, y) (see ``SbmlModel.rates``)."""
    return model_of(sys).rates(sys, t, y)


def values(sys, t: float, y, ids) -> np.ndarray:
    """Values of the System's SBML assignment rules ``ids`` at the state (t, y) (see ``SbmlModel.values``)."""
    return model_of(sys).values(sys, t, y, ids)
