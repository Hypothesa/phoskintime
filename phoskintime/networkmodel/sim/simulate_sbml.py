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
        fl = list(self.rr.model.getFloatingSpeciesIds())
        self._order = np.array([fl.index(s) for s in self.state_map], dtype=int)
        self._n_floating = len(fl)
        from phoskintime.networkmodel.model.parameter_table import table_of

        table = table_of(sys)
        self._ids = {g.id: table.sbml_ids_of(g, sys.idx) for g in table.groups}

    def set_parameters(self, sys) -> None:
        """Set the System's current parameters."""
        p = _parameters(sys)
        m = self.rr.model
        for key, ids in self._ids.items():
            for sid_, v in zip(ids, np.asarray(p[key], float).reshape(-1)):
                m[sid_] = float(v)
        for lam in ("lambda_kin", "lambda_tf"):
            if lam in p and lam in self._lambdas:
                m[lam] = p[lam]

    def start(self, sys, t0: float, y0) -> None:
        """Reset to the start of a solve: the System's current parameters, model time ``t0`` and the state ``y0``.
        A model whose formulas read initial amounts (initial assignments, ``exchange.sbml``) takes ``y0`` as its
        initial amounts and re-evaluates them (roadrunner ``resetAll``); the others as before (``reset``)."""
        rr = self.rr
        if self._initial:
            state = np.empty(self._n_floating)
            state[self._order] = np.asarray(y0, dtype=float)
            rr.model.setFloatingSpeciesInitAmounts(state)
            rr.resetAll()
        else:
            rr.reset()
        self.set_parameters(sys)
        rr.model.setTime(float(t0))
        self._set_state(y0)

    def _set_state(self, y) -> None:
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
        """
        rr = self.rr
        y = np.asarray(guess, dtype=float)
        # a model that reads its initial amounts: the rest point is the state whose initial amounts are itself
        # (fixed-point iteration over the solve; one solve otherwise)
        for _ in range(self.REST_ITERATIONS if self._initial else 1):
            self.start(sys, t0, y)
            try:
                solver = rr.getSteadyStateSolver()
                if "allow_presimulation" in solver.getSettings():
                    solver.setValue("allow_presimulation", False)
                if self._initial and "auto_moiety_analysis" in solver.getSettings():
                    # the moiety analysis regenerates the model and resets its initial amounts to the file's, so the
                    # initial assignments would not follow the state (every species here is made and degraded)
                    solver.setValue("auto_moiety_analysis", False)
                rr.steadyState()
            except Exception:
                return None
            rr.model.setTime(float(t0))
            fl = np.asarray(rr.model.getFloatingSpeciesAmounts(), dtype=float)
            y_new = fl[self._order]
            done = float(np.max(np.abs(y_new - y), initial=0.0)) <= tol
            y = y_new
            if done:
                break
        else:
            if self._initial:
                return None
        if self._initial:  # the accepted state's own initial amounts
            self.start(sys, t0, y)
        resid = self.rates(sys, t0, y)
        J = np.asarray(rr.getFullJacobian(), dtype=float)[np.ix_(self._order, self._order)]
        ok = (np.all(np.isfinite(y)) and float(np.max(np.abs(resid))) <= tol and float(np.min(y)) >= -tol
              and float(np.max(np.linalg.eigvals(J).real)) < 0.0)
        return y if ok else None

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
