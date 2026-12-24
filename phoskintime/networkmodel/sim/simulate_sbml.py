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
import threading
from pathlib import Path

import numpy as np

#: Building a model (libSBML's writer, roadrunner's constructor) sets the process's C locale and restores it: two
#: threads building at once (uncertainty.sensitivity's pool) can each restore the other's "C" and leave the process in
#: the C locale (every later text decode in ASCII), or crash in glibc. Every build here holds this lock.
_BUILD_LOCK = threading.RLock()


def new_roadrunner(sbml: str):
    """A roadrunner instance of ``sbml`` (an SBML string or path), built under ``_BUILD_LOCK``."""
    import roadrunner

    with _BUILD_LOCK:
        return roadrunner.RoadRunner(sbml)


def without_species_initial_assignments(sbml: str) -> str:
    """``sbml`` without the initial assignments of its species (the per-layer rule's rest states, N18): a
    steady-state solve starts from its guess, not from them. Other initial assignments are kept."""
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    m = doc.getModel()
    drop = [ia.getSymbol() for ia in m.getListOfInitialAssignments() if m.getSpecies(ia.getSymbol()) is not None]
    if not drop:
        return sbml
    for sym in drop:
        m.removeInitialAssignment(sym)
    return libsbml.writeSBMLToString(doc)


def _param_keys() -> tuple:
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    return tuple(g.id for g in ParameterTable.default().groups if getattr(g, "where", "") != "no_kinase")


#: The parameter groups of the shipped parameter table (a System of another mechanism: ``table_of(sys).ids``),
#: without the basal rate of the sites without kinase weight (k_basal, N32: only a network with such a site has it).
PARAM_KEYS = _param_keys()


def _parameters(sys) -> dict:
    """The System's current parameters as the plan's dict (the groups of its parameter table; a global group as a
    float)."""
    from phoskintime.networkmodel.model.parameter_table import table_of

    out = {}
    for g in table_of(sys).groups:
        if getattr(g, "where", "") == "no_kinase" and not hasattr(sys, g.id):  # N32: no flagged site, no value
            out[g.id] = np.zeros(0)
            continue
        v = np.asarray(getattr(sys, g.id), dtype=float)
        out[g.id] = float(v.reshape(-1)[0]) if g.per == "global" else v
    # fitted weight smoothing: λ is an SBML parameter (make_plan). Always, once the System has the targets: a model
    # built before the first update (the runner reads its conservation laws early, model_of caches it) must still
    # follow the λ every later update pushes (set_parameters); λ = 0 until then, W(0) = W0, the System's own weights.
    for lam in ("lambda_kin", "lambda_tf"):
        if getattr(sys, "smoothing_targets", None) is not None:
            fitted = getattr(sys, f"fitted_{lam}", None)
            out[lam] = 0.0 if fitted is None else float(fitted)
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
        with _BUILD_LOCK:
            self._build(sys, model_code, drive_extrapolation, drive_baseline_tau)

    def _build(self, sys, model_code, drive_extrapolation, drive_baseline_tau) -> None:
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
        self.rr = new_roadrunner(self.sbml)
        self.state_map = list(plan.state_map)
        self._lambdas = {lam for lam in ("lambda_kin", "lambda_tf") if lam in plan.parameters}
        # initial amounts read by the formulas ({P0}, {R0}, {x0}; exchange.sbml): initial assignments, evaluated
        # from the initial state at every start (start)
        self._initial = bool(getattr(plan, "initial_assignments", None))
        # delay chains (T2.3): their stages' initial assignments read the current θ at every start
        self._chains = bool(getattr(plan, "rate_rules", None))
        # species whose initial amount is an initial assignment (initial_condition_policy "per_layer", N18): their
        # value at every start is the assignment's, from the current parameters and the other initial amounts
        rest = dict(getattr(plan, "species_initial", None) or {})
        self._rest_pos = np.array([k for k, s in enumerate(plan.state_map) if s in rest], dtype=int)
        self._initial = self._initial or bool(rest)
        # roadrunner refuses an initial amount for a species with an initial assignment: the others' indices
        fl_ids = list(self.rr.model.getFloatingSpeciesIds())
        self._init_index = np.array([k for k, s in enumerate(fl_ids) if s not in rest], dtype=np.int32)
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

    def start(self, sys, t0: float, y0, *, keep_state: bool = False) -> None:
        """Reset to the start of a solve: the System's current parameters, model time ``t0`` and the state ``y0``.
        A model whose formulas read initial amounts (initial assignments, ``exchange.sbml``) takes ``y0`` as its
        initial amounts and re-evaluates them (roadrunner ``resetAll``); the others as before (``reset``).
        The per-layer rule's states take their initial assignments' values unless ``keep_state`` (a steady-state
        solve, which starts from its guess)."""
        rr = self.rr
        y0 = np.asarray(y0, dtype=float)
        if self._initial:
            state = np.empty(self._n_floating)
            state[self._order] = y0
            if self._rest_pos.size:
                rr.model.setFloatingSpeciesInitAmounts(self._init_index, state[self._init_index])
            else:
                rr.model.setFloatingSpeciesInitAmounts(state)
            if self._derived or self._rest_pos.size or self._chains:  # formulas computed at t0 read the current θ
                self.set_parameters(sys, init=True)
            rr.resetAll()
            if self._rest_pos.size and not keep_state:  # the per-layer rule's states: their assignments (N18)
                y0 = y0.copy()
                now = np.asarray(rr.model.getFloatingSpeciesAmounts(), dtype=float)[self._order]
                y0[self._rest_pos] = now[self._rest_pos]
        else:
            rr.reset()
        self.set_parameters(sys)
        rr.model.setTime(float(t0))
        self._set_state(y0)
        return y0

    def initial_state(self, sys, *, t0: float, y0) -> np.ndarray:
        """The state a solve starts from: ``y0`` with the per-layer rule's states (initial assignments) evaluated at
        the System's current parameters (KNOWN_ISSUES N18); ``y0`` itself for a model without them."""
        if not self._rest_pos.size:
            return np.asarray(y0, dtype=float).copy()
        return self.start(sys, float(t0), y0)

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
        y0 = self.start(sys, float(t[0]), y0)
        integ = rr.integrator
        integ.relative_tolerance = float(rtol)
        integ.absolute_tolerance = float(atol)
        integ.maximum_num_steps = int(max_steps)
        if t.size == 1:
            return y0[None, :]
        rr.timeCourseSelections = ["time"] + self.state_map
        out = np.asarray(rr.simulate(times=[float(x) for x in t]), dtype=float)
        return out[:, 1:]

    def steady_state(self, sys, *, t0: float, guess, tol: float, options=None):
        """Rest point under the model held at ``t0`` (T1.2; the pre-stimulus drive) for the System's current
        parameters, or None when it is not accepted (``last_steady_state`` then holds the error).

        The method is the System's ``steady_state_method`` (``sim.steady``; KNOWN_ISSUES V57, owner decision
        2026-12-20), with the limits ``steady_state_max_time`` and ``steady_state_wall_time`` (``options``, a
        ``sim.steady.SteadyStateOptions``, overrides them):

        - ``"simulation"`` (default): the model with every reference to time read at ``t0`` integrated forward from
          ``guess`` (CVODE at the run's solver tolerances) until max |dy/dt| <= ``tol``. With conservation laws the
          simulation keeps the conserved totals of ``guess`` (the actual initial state); no moiety analysis.
        - ``"simulation+newton"``: the same, then Newton steps on the conservation-reduced system; the polished point
          is kept only if it lowers max |dy/dt|, stays >= −``tol`` and keeps the conserved totals.
        - ``"newton"`` (v0.7.x, what older runs used; only a finished run's rebuild may use it, KNOWN_ISSUES V65):
          roadrunner's Newton solver (NLEQ2) from ``guess``, on the moiety-reduced system (totals set from ``guess``)
          when the model has conservation laws.

        Accepted with PhosKinTime's rule: max |dy/dt| <= ``tol``, every state >= −``tol`` and every eigenvalue of the
        Jacobian (of the conservation-reduced system) with a negative real part. The Jacobian is by central
        differences of the SBML rates; above ``sim.steady.EIGEN_MAX_STATES`` states or past the wall-time limit the
        stability check is skipped and the record says so. A model that reads its initial amounts iterates until
        they are the rest point itself. ``last_steady_state`` records the method, the final max |dy/dt|, the model
        time reached, the wall time and the outcome; the run log names the method.
        """
        from phoskintime.networkmodel.sim import steady as S

        opts = options if options is not None else S.SteadyStateOptions.of(sys)
        deadline = S.Deadline(opts.wall_time)
        n_laws = len(self.conservation_laws)
        rec = {"method": opts.method, "method_label": S.label(opts.method, n_laws), "conservation_laws": n_laws,
               "tolerance": float(tol), "max_time": float(opts.max_time), "wall_time_limit": float(opts.wall_time),
               "accepted": False}
        self.last_steady_state = rec
        y = np.asarray(guess, dtype=float)
        if opts.method == "newton":
            y = self._newton_solve(sys, t0, y, tol, rec)
        else:
            y = self._simulate_solve(sys, t0, y, tol, rec, opts, deadline)
        if y is None:
            return self._failed(rec, tol, opts)
        if self._initial:  # the accepted state's own initial amounts
            self.start(sys, t0, y, keep_state=True)
        resid = self.rates(sys, t0, y)
        rec["max_abs_rate"] = S.max_abs(resid)
        rec["min_state"] = float(np.min(y)) if y.size else 0.0
        rec["stability"] = self._stability(self.rr, self._order, y, deadline)
        lam = rec["stability"].get("max_real_eigenvalue")
        ok = (np.all(np.isfinite(y)) and rec["max_abs_rate"] <= tol and rec["min_state"] >= -tol
              and (lam is None or lam < 0.0))
        rec["wall_time_s"] = deadline.elapsed()
        if not ok:
            rec["status"] = "rejected"
            rec["error"] = ("not accepted: " + ", ".join(
                w for w, bad in (
                    (f"max |dy/dt| {rec['max_abs_rate']:.3g} > {tol:g}", rec["max_abs_rate"] > tol),
                    (f"smallest state {rec['min_state']:.3g} < -{tol:g}", rec["min_state"] < -tol),
                    (f"largest real eigenvalue {lam if lam is not None else float('nan'):.3g} >= 0",
                     lam is not None and lam >= 0.0),
                    ("a state is not finite", not np.all(np.isfinite(y)))) if bad))
            return self._failed(rec, tol, opts)
        rec["accepted"] = True
        self._log_steady_state(rec)
        return y

    def _simulate_solve(self, sys, t0, y, tol, rec, opts, deadline):
        """``steady_state``'s simulation (and polish): the state, or None with ``rec["status"]`` and the error."""
        from phoskintime.networkmodel.run import config as _run_config
        from phoskintime.networkmodel.sim import steady as S

        _cfg = _run_config.of(sys)
        rr = self._frozen_runner()
        order = self._order_of(rr)
        total_t, steps = 0.0, 0
        for _ in range(self.REST_ITERATIONS if self._initial else 1):
            self._start_frozen(rr, sys, t0, y)
            run = S.simulate_to_rest(rr, order, t0=t0, tol=tol, max_time=opts.max_time, deadline=deadline,
                                     rtol=float(_cfg.ODE_REL_TOL), atol=float(_cfg.ODE_ABS_TOL),
                                     max_steps=int(_cfg.ODE_MAX_STEPS))
            total_t += run["time_reached"]
            steps += run["steps"]
            rec.update(status=run["status"], time_reached=total_t, steps=steps, max_abs_rate=run["max_abs_rate"],
                       wall_time_s=deadline.elapsed())
            if run["status"] != "converged":
                if "error" in run:
                    rec["error"] = run["error"]
                return None
            done = float(np.max(np.abs(run["y"] - y), initial=0.0)) <= tol
            y = run["y"]
            if done:
                break
        else:
            if self._initial:
                rec.update(status="failed", error=f"the initial amounts did not settle in {self.REST_ITERATIONS} "
                                                  "simulations")
                return None
        if opts.method == "simulation+newton":
            y = self._polish(sys, t0, y, tol, rec, rr, order, deadline)
        return y

    def _polish(self, sys, t0, y, tol, rec, rr, order, deadline):
        """The optional Newton polish of a simulated rest point (``sim.steady.newton_polish``); the simulated point
        when the polished one does not lower max |dy/dt|, goes below −``tol`` or moves a conserved total."""
        from phoskintime.networkmodel.sim import steady as S

        self._start_frozen(rr, sys, t0, y)
        F = S.rates_function(rr, order)
        G, Z = S.conservation_basis(self.conservation_laws, self.state_map)
        before = S.max_abs(F(y))
        pol = S.newton_polish(F, y, Z, tol=tol, deadline=deadline)
        yp = pol["y"]
        drift = float(np.max(np.abs(G @ (yp - y)), initial=0.0)) if G.size else 0.0
        scale = float(np.max(np.abs(G @ y), initial=1.0)) if G.size else 1.0
        why = None
        if not pol["max_abs_rate"] < before:
            why = "it did not lower max |dy/dt|"
        elif float(np.min(yp, initial=0.0)) < -tol:
            why = f"a state went below -{tol:g}"
        elif drift > 1e-9 * max(1.0, scale):
            why = f"a conserved total moved by {drift:.3g}"
        rec["polish"] = {"kept": why is None, "max_abs_rate_before": before, "max_abs_rate_after": pol["max_abs_rate"],
                         "iterations": pol["iterations"], "stopped": pol["stopped"], "conserved_total_drift": drift,
                         **({} if why is None else {"reason": why})}
        rec["method_label"] = S.label("simulation+newton", len(self.conservation_laws), polished=why is None)
        return yp if why is None else y

    def _newton_solve(self, sys, t0, y, tol, rec):
        """v0.7.x's method (``steady_state_method = "newton"``): roadrunner's Newton solver; the state, or None."""
        laws = bool(self.conservation_laws)
        rr = self._steady_runner() if laws else self.rr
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
                rec.update(status="failed", error=f"the solve failed ({str(err).splitlines()[0][:200]})")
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
                rec.update(status="failed", error=f"the initial amounts did not settle in {self.REST_ITERATIONS} "
                                                  "solves")
                return None
        rec.update(status="converged", time_reached=0.0)
        return y

    def _stability(self, rr, order, y, deadline) -> dict:
        """The largest real part of the eigenvalues of the Jacobian at ``y`` on ``rr`` (its time and parameters as
        set): central differences of the SBML rates, of the conservation-reduced system when the model has laws;
        skipped above ``sim.steady.EIGEN_MAX_STATES`` states or past the ``deadline``."""
        from phoskintime.networkmodel.sim import steady as S

        _G, Z = S.conservation_basis(self.conservation_laws, self.state_map)
        n = int(np.asarray(y).size) if Z is None else int(Z.shape[1])
        of = "full system" if Z is None else f"conservation-reduced system ({len(self.conservation_laws)} laws)"
        if n > S.EIGEN_MAX_STATES:
            return {"max_real_eigenvalue": None, "checked": False,
                    "reason": f"{n} states > {S.EIGEN_MAX_STATES} (sim.steady.EIGEN_MAX_STATES)"}
        J = S.fd_jacobian(S.rates_function(rr, order), y, deadline=deadline)
        if J is None:
            return {"max_real_eigenvalue": None, "checked": False, "reason": "the wall-time limit"}
        return {"max_real_eigenvalue": S.stability(J, Z), "checked": True, "of": of}

    def _failed(self, rec, tol, opts):
        """Record and log a steady state that was not accepted; None."""
        from phoskintime.networkmodel.sim import steady as S

        rec["accepted"] = False
        rec["error"] = S.limit_message(rec, model=self.model_name, n_states=len(self.state_map), tol=tol,
                                       options=opts)
        _log().warning(f"[SteadyState] {rec['error']}")
        return None

    def _log_steady_state(self, rec) -> None:
        """The method of an accepted steady state in the run log: INFO for the first one of the model and whenever
        the method changes, DEBUG otherwise (a fit computes one per objective evaluation)."""
        line = (f"[SteadyState] {rec['method_label']}: max |dy/dt| {rec.get('max_abs_rate', float('nan')):.3g} "
                f"(tolerance {rec['tolerance']:g}), {rec.get('time_reached', 0.0):g} min of model time, "
                f"{rec.get('wall_time_s', 0.0):.3g} s"
                + ("" if rec.get("stability", {}).get("checked", True)
                   else f"; stability not checked: {rec['stability'].get('reason')}"))
        log = _log()
        if rec["method_label"] != getattr(self, "_logged_method", None):
            log.info(line)
            self._logged_method = rec["method_label"]
        else:
            log.debug(line)

    @property
    def model_name(self) -> str:
        """The SBML model's id."""
        if getattr(self, "_model_name", None) is None:
            import libsbml

            m = libsbml.readSBMLFromString(self.sbml).getModel()
            self._model_name = m.getId() if m is not None else "?"
        return self._model_name

    def _frozen_runner(self):
        """The roadrunner instance of the model held at a time (``sim.steady.frozen_time_sbml``; built once): the
        steady-state simulation's."""
        from phoskintime.networkmodel.sim import steady as S

        if getattr(self, "_rr_frozen", None) is None:
            self._rr_frozen = new_roadrunner(S.frozen_time_sbml(without_species_initial_assignments(self.sbml)))
        return self._rr_frozen

    def _start_frozen(self, rr, sys, t0: float, y0) -> None:
        """``_start_on`` on the held model, its time parameter at ``t0``."""
        from phoskintime.networkmodel.sim.steady import T_HOLD

        self._start_on(rr, sys, t0, y0)
        rr.model[T_HOLD] = float(t0)
    def _steady_runner(self):
        """The moiety-reduced roadrunner instance of a model with conservation laws (built once)."""
        if getattr(self, "_rr_reduced", None) is None:
            rr = new_roadrunner(without_species_initial_assignments(self.sbml))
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
            self.start(sys, t0, y0, keep_state=True)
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
        Jacobian's eigenvalues (central differences of the SBML rates, of the conservation-reduced system when the
        model has laws; None above ``sim.steady.EIGEN_MAX_STATES`` states or past the wall-time limit, with the
        reason in ``eigenvalues``)."""
        from phoskintime.networkmodel.sim import steady as S

        dy = self.rates(sys, t, y)  # sets the parameters, the time and the state on the model's instance
        st = self._stability(self.rr, self._order, np.asarray(y, float),
                             S.Deadline(S.SteadyStateOptions.of(sys).wall_time))
        return {"max_abs_rate": float(np.max(np.abs(dy))), "min_state": float(np.min(np.asarray(y, float))),
                "max_real_eigenvalue": st["max_real_eigenvalue"],
                "eigenvalues": st.get("of") if st["checked"] else f"skipped: {st['reason']}"}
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
    from phoskintime.networkmodel.run import config as _run_config

    MODEL = _run_config.of(sys).MODEL
    m = getattr(sys, "_sbml_model", None)
    if m is not None:
        return m
    with _BUILD_LOCK:  # one model per System, also when threads ask at once
        m = getattr(sys, "_sbml_model", None)
        if m is not None:
            return m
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
