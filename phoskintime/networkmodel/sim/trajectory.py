"""Simulate a System through its SBML model and extract protein, RNA, and phospho measurement tables.

``simulate_trajectory`` solves the System's SBML model (``phoskintime.networkmodel.sim.simulate_sbml``: the plan of
``phoskintime.networkmodel.exchange.sbml``, written with sbmlutils, integrated by libroadrunner's CVODE) at the System's current
parameters; ``rhs_value`` is that model's right-hand side; ``measure_trajectory`` turns a solved trajectory into
predicted fold-change tables; ``simulate_and_measure`` does both at the export solver settings
(``EXPORT_SOLVER_SETTINGS``, the fit's tolerances, N5). Importing the module runs no simulation.
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from phoskintime.networkmodel.run import config as _run_config  # noqa: E402


def solver_settings(obj=None) -> dict:
    """The solver settings of the observation-time export (simulate_and_measure) = the fit's (N5): the tolerances of ``obj``'s config (a System or a
    Problem; `phoskintime.networkmodel.run.config.of`), else of the current one. Recorded in metadata."""
    rc = _run_config.of(obj)
    return {"solver": "roadrunner CVODE (SBML model)", "rtol": float(rc.ODE_REL_TOL), "atol": float(rc.ODE_ABS_TOL),
            "max_steps": int(rc.ODE_MAX_STEPS)}


def __getattr__(name):
    """``EXPORT_SOLVER_SETTINGS``: `solver_settings` of the current config, read when it is used (issue #115)."""
    if name == "EXPORT_SOLVER_SETTINGS":
        return solver_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def combinatorial_site_signals_streaming(states, n_sites):
    """Return per-site combinatorial signals without building an ns x n_sites bit matrix.

    The signal of site ``j`` at each time is the sum of the states whose index has bit ``j`` set.

    Args:
        states (array-like): Time-by-state array of one protein's phosphorylation states.
        n_sites (int): Number of sites.

    Returns:
        np.ndarray: Time-by-site array (float64).

    Raises:
        ValueError: If ``states`` is not two-dimensional.
    """
    state_view = np.asarray(states, dtype=np.float64)
    if state_view.ndim != 2:
        raise ValueError("states must be a two-dimensional time-by-state array")
    ns = state_view.shape[1]
    n_sites = int(n_sites)
    out = np.empty((state_view.shape[0], n_sites), dtype=np.float64)
    masks = np.arange(ns, dtype=np.uint64)
    for site in range(n_sites):
        weights = ((masks >> np.uint64(site)) & np.uint64(1)).astype(np.float64, copy=False)
        out[:, site] = state_view @ weights
        del weights
    return out



def _warn_past_last_knot(sys, t_eval):
    """Simulations past the last kinase knot use the extrapolation policy: say so (N17, item 4)."""
    import logging

    rc = _run_config.of(sys)
    DRIVE_BASELINE_TAU, DRIVE_EXTRAPOLATION = rc.DRIVE_BASELINE_TAU, rc.DRIVE_EXTRAPOLATION

    last = float(np.asarray(sys.kin.grid, dtype=float)[-1])
    t_end = float(np.asarray(t_eval, dtype=float)[-1])
    if t_end > last:
        policy = DRIVE_EXTRAPOLATION + (f" (tau = {DRIVE_BASELINE_TAU:g} min)" if DRIVE_EXTRAPOLATION == "baseline" else "")
        logging.getLogger("phoskintime.networkmodel.sim.trajectory").warning(
            "[Drive] Simulating to t = %g min, past the last kinase knot (%g min): drive_extrapolation = %s.",
            t_end, last, policy)

def simulate_trajectory(sys, t_eval, rtol=None, atol=None, max_steps=None):
    """Simulate the System's SBML model at ``t_eval`` from ``sys.y0()`` with the System's current parameters
    (c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale); see ``phoskintime.networkmodel.sim.simulate_sbml``. Logs a warning when ``t_eval``
    ends past the last kinase knot.

    Args:
        sys: The network system.
        t_eval (array-like): Output times, from the first to the last.
        rtol (float | None): Relative tolerance; None uses ``ODE_REL_TOL`` of the System's config.
        atol (float | None): Absolute tolerance; None uses ``ODE_ABS_TOL`` of the System's config.
        max_steps (int | None): Step limit; None uses ``ODE_MAX_STEPS`` of the System's config.

    Returns:
        np.ndarray: The trajectory, one row per time in ``t_eval``, PhosKinTime's state order (float64).
    """
    from phoskintime.networkmodel.sim import simulate_sbml

    _warn_past_last_knot(sys, t_eval)
    rc = _run_config.of(sys)
    return simulate_sbml.simulate(sys, t_eval, rtol=float(rc.ODE_REL_TOL if rtol is None else rtol),
                                  atol=float(rc.ODE_ABS_TOL if atol is None else atol),
                                  max_steps=int(rc.ODE_MAX_STEPS if max_steps is None else max_steps))


def rhs_value(sys, t, y):
    """dy/dt of the System's SBML model at (t, y) with its current parameters (N10; replaces System.rhs).

    Args:
        sys: The network system.
        t (float): Time.
        y (array-like): State vector.

    Returns:
        np.ndarray: dy/dt (float64), PhosKinTime's state order.
    """
    from phoskintime.networkmodel.sim import simulate_sbml

    return simulate_sbml.rates(sys, float(t), y)


def measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho, baseline_times=None, params=None):
    """Extract protein, RNA, and phospho measurement tables from a solved trajectory.

    Fold changes are taken against the trajectory at the baseline time of each modality
    (``baselines.baseline_index``). The states of each series are the model's observables (``idx.observables``,
    model.observables; the mechanism file's ``[[observables]]``): RNA the mRNA state, protein the sum of its forms,
    a site the forms that carry it (subsets: weighted by the site's bit; prefixes: the forms from its position on,
    N20; singletons: its own form), with v0.7.1's reductions.

    Args:
        Y (array-like): Solved trajectory, one row per entry of ``times``.
        idx: The state index (proteins, offset_y, n_states, n_sites, sites).
        times (array-like): Times of the rows of ``Y``.
        t_points_p (array-like): Protein observation times kept in the output.
        t_points_r (array-like): RNA observation times kept in the output.
        t_points_pho (array-like): Phospho observation times kept in the output.
        baseline_times (dict | None): The run's baseline times (``sys.baseline_times``); None uses the configured
            ones.
        params (dict | None): group -> physical values of the observables' scale / offset groups (``[[observables]]
            scale / offset``; ``simulate_and_measure`` reads them from the System). A layer that declares another
            normalisation (relative, absolute, none) gets it, as the objective computes it.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Protein (columns protein, time, pred_fc), RNA (protein,
        time, pred_fc) and phospho (protein, psite, time, pred_fc) tables, restricted to the given observation times.
    """
    Y = np.asarray(Y, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    def _bidx(t0: float) -> int:
        """Index of the time in ``times`` nearest ``t0``."""
        return int(np.argmin(np.abs(times - float(t0))))

    from phoskintime.networkmodel.data.baselines import baseline_index, model_fold_change  # baseline times defined once (N7)

    from phoskintime.networkmodel.data.baselines import fc_floor_of

    floor = fc_floor_of(idx)  # the run's fc_floor (idx.fc_floor; default FC_FLOOR)

    from phoskintime.networkmodel.model.observables import Observables as _Obs

    _declared = getattr(idx, "observables", None) or _Obs.default()
    _per = getattr(idx, "observable_groups", None) or {}
    _layer = {"rna": "mrna", "protein": "protein", "phospho": "phospho"}

    def _pred(key, h, base, ref=None):
        """Prediction of series ``key``: the fold change of h against base (v0.7.1), or the layer's declared
        normalisation (``ref``: its reference series) with its scale and offset."""
        o = _declared.by_layer[_layer[key[0]]]
        if o.normalise == "fold_change":
            out = model_fold_change(h, base, floor)
        elif o.normalise == "relative":
            out = model_fold_change(h, ref, floor)
        else:  # absolute, none
            out = np.asarray(h, dtype=float)
        if not o.has_scale_offset:
            return out
        if params is None:
            raise ValueError(f"the {o.layer} observable has scale / offset parameters; measure_trajectory needs them "
                             "(params)")
        i = idx.proteins.index(key[1])

        def value(gid):
            v = np.atleast_1d(np.asarray(params[gid], dtype=float))
            if _per.get(gid) == "protein":
                return float(v[i])
            if _per.get(gid) == "site":
                return float(v[int(idx.offset_s[i]) + list(idx.sites[i]).index(key[2])])
            return float(v[0])

        if o.scale:
            out = value(o.scale) * out
        if o.offset:
            out = out + value(o.offset)
        return out

    from phoskintime.networkmodel.model.observables import table_for

    def _ref(layer, st, n_sites, s_idx=0, table=None):
        """The reference series of a relative layer (None otherwise)."""
        o = _declared.by_layer[layer]
        if o.normalise != "relative":
            return None
        pos, mask = _declared.value_positions(o.reference, idx.forms, st, n_sites, s_idx, table=table)
        return Y[:, pos].sum(axis=1) if mask is None else Y[:, pos] @ mask

    # The run's baseline times (sys.baseline_times; observable_reference), default the configured ones.
    prot_b = baseline_index(times, "protein", baseline_times)
    rna_b = baseline_index(times, "rna", baseline_times)
    pho_b = baseline_index(times, "phospho", baseline_times)

    rows_p, rows_r, rows_pho = [], [], []

    from phoskintime.networkmodel.model.observables import Observables

    obs = getattr(idx, "observables", None) or Observables.default()  # [[observables]] (model.observables)

    def cols(pos):
        """The columns of Y at ``pos``: a view when they are contiguous (v0.7.1's slices, the same reductions)."""
        pos = np.asarray(pos, dtype=int)
        if pos.size and np.array_equal(pos, np.arange(pos[0], pos[0] + pos.size)):
            return Y[:, int(pos[0]): int(pos[0]) + pos.size]
        return Y[:, pos]

    from phoskintime.networkmodel.model.templates import extras_of, layer_view

    # the species templates' copies and complexes (model.templates): each layer's view of Y (Y itself without them)
    views = {layer: layer_view(Y, idx, layer) for layer in ("mrna", "protein", "phospho")} if extras_of(idx) else None
    for i, gene in enumerate(idx.proteins):
        st = int(idx.offset_y[i])
        n_sites = int(idx.n_sites[i])
        table = table_for(idx, i)  # a generated form table (None: a shipped set)

        if views is not None:
            Y = views["mrna"]
        if obs.observed("mrna"):  # a layer the model does not observe has no series
            pos_r, _ = obs.positions("mrna", idx.forms, st, n_sites)
            R = Y[:, int(pos_r[0])]
            fc_r = _pred(("rna", gene), R, R[rna_b], _ref("mrna", st, n_sites, table=table))
            rows_r.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_r}))

        if views is not None:
            Y = views["protein"]
        if obs.observed("protein"):
            pos_p, _ = obs.positions("protein", idx.forms, st, n_sites, table=table)
            if idx.forms.by_mask:
                tot = cols(pos_p).sum(axis=1)
            else:  # v0.7.1: the first form plus the sum of the others
                tot = Y[:, int(pos_p[0])] + (cols(pos_p[1:]).sum(axis=1) if len(pos_p) > 1 else np.zeros(len(times)))
            fc_p = _pred(("protein", gene), tot, tot[prot_b], _ref("protein", st, n_sites, table=table))
            rows_p.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_p}))

        if views is not None:
            Y = views["phospho"]
        for s_idx, psite in enumerate(idx.sites[i] if obs.observed("phospho") else ()):
            pos, mask = obs.positions("phospho", idx.forms, st, n_sites, s_idx, table=table)
            if pos is None:
                continue
            if mask is not None:  # subsets: the patterns weighted by the site's bit
                sig = cols(pos) @ mask
            elif len(pos) == 1:  # singletons: the site's own form
                sig = Y[:, int(pos[0])]
            else:  # prefixes (N20): the forms from the site's position on
                sig = cols(pos).sum(axis=1)
            fc = _pred(("phospho", gene, psite), sig, sig[pho_b], _ref("phospho", st, n_sites, s_idx, table=table))
            rows_pho.append(pd.DataFrame({"protein": gene, "psite": psite, "time": times, "pred_fc": fc}))

    df_p = pd.concat(rows_p, ignore_index=True) if rows_p else pd.DataFrame(columns=["protein", "time", "pred_fc"])
    df_r = pd.concat(rows_r, ignore_index=True) if rows_r else pd.DataFrame(columns=["protein", "time", "pred_fc"])
    df_pho = pd.concat(rows_pho, ignore_index=True) if rows_pho else pd.DataFrame(
        columns=["protein", "psite", "time", "pred_fc"]
    )

    tp = np.asarray(t_points_p, dtype=np.float64)
    tr = np.asarray(t_points_r, dtype=np.float64)
    tph = np.asarray(t_points_pho, dtype=np.float64)

    if not df_p.empty:
        df_p = df_p[df_p["time"].isin(tp)]
    if not df_r.empty:
        df_r = df_r[df_r["time"].isin(tr)]
    if not df_pho.empty:
        df_pho = df_pho[df_pho["time"].isin(tph)]

    return df_p, df_r, df_pho

def simulate_and_measure(sys, idx, t_points_p, t_points_r, t_points_pho):
    """Simulate mechanistic System and return measured output tables.

    Solves on the union of the observation times at ``EXPORT_SOLVER_SETTINGS`` and applies the system's baseline
    times.

    Args:
        sys: The network system.
        idx: The state index.
        t_points_p (array-like): Protein observation times.
        t_points_r (array-like): RNA observation times.
        t_points_pho (array-like): Phospho observation times.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: The protein, RNA and phospho tables of
        ``measure_trajectory``.
    """
    times = np.unique(np.concatenate([t_points_p, t_points_r, t_points_pho]).astype(np.float64))
    s = solver_settings(sys)
    Y = simulate_trajectory(sys, times, rtol=s["rtol"], atol=s["atol"], max_steps=s["max_steps"])
    groups = getattr(getattr(idx, "observables", None), "scale_offset_groups", None) or ()
    return measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho,
                              baseline_times=getattr(sys, "baseline_times", None),
                              params={g: getattr(sys, g) for g in groups} if groups else None)


def pattern_name(pattern, sites) -> str:
    """The text of a row pattern (``model.observables.row_pattern``: ((site index, (state, ...)), ...)): the
    ``<site>:<state>`` terms joined by ``+``, a site's states joined by ``|`` (bundle schema 1.4 ``state_pattern``)."""
    return "+".join(f"{sites[int(k)]}:{'|'.join(map(str, states))}" for k, states in pattern)


def measure_state_series(Y, idx, times, rows, baseline_times=None, params=None) -> pd.DataFrame:
    """The predictions of the phospho rows with a State (the MS input's State column; ``data.io``), each against the
    forms of its pattern, with the objective's own arithmetic (``data.cache`` + ``fit.objective_np``).

    Args:
        Y (array-like): Solved trajectory, one row per entry of ``times``.
        idx: The state index.
        times (array-like): Times of the rows of ``Y``; every row's time must be one of them.
        rows (pd.DataFrame): The State rows (``protein``, ``psite``, ``time``, ``fc``, ``state``; optional ``w``).
        baseline_times (dict | None): The run's baseline times (``sys.baseline_times``).
        params (dict | None): The observables' scale / offset groups, as ``measure_trajectory``.

    Returns:
        pd.DataFrame: ``protein``, ``psite``, ``state_pattern`` (``pattern_name``), ``time``, ``fc_obs``,
        ``fc_pred``: one row per State row the index knows, in the order of ``rows``.
    """
    from types import SimpleNamespace

    from phoskintime.networkmodel.data.baselines import baseline_index
    from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
    from phoskintime.networkmodel.fit.objective_np import predict_observables

    cols = ["protein", "psite", "state_pattern", "time", "fc_obs", "fc_pred"]
    rows = rows[rows["state"].fillna("").astype(str).str.strip().ne("")] if len(rows) else rows
    if not len(rows):
        return pd.DataFrame(columns=cols)
    times = np.asarray(times, dtype=np.float64)
    ld = prepare_fast_loss_data(idx, None, None, rows.reset_index(drop=True), times)
    ld["pho_base_idx"] = baseline_index(times, "phospho", baseline_times)
    mode = SimpleNamespace(fit_phospho=True, fit_protein=False, fit_mrna=False)
    pred, obs, _ = predict_observables(np.asarray(Y, dtype=np.float64), ld, mode, params)["phospho"]
    p, s, t = (np.asarray(ld[k], dtype=np.int64) for k in ("p_pho", "s_pho", "t_pho"))
    kinds, pats = np.asarray(ld["pattern_pho"], dtype=np.int64), ld["pho_patterns"]
    return pd.DataFrame({
        "protein": [str(idx.proteins[i]) for i in p],
        "psite": [str(idx.sites[i][j]) for i, j in zip(p, s)],
        "state_pattern": [pattern_name(pats[k], idx.sites[i]) for i, k in zip(p, kinds)],
        "time": times[t], "fc_obs": np.asarray(obs, dtype=float), "fc_pred": np.asarray(pred, dtype=float)},
        columns=cols)


def simulate_state_series(sys, idx, rows, t_points_p, t_points_r, t_points_pho) -> pd.DataFrame:
    """``measure_state_series`` on the trajectory ``simulate_and_measure`` solves (the same time union, plus the
    State rows' times, at ``EXPORT_SOLVER_SETTINGS``); an empty table without State rows (nothing is simulated)."""
    state = rows["state"].fillna("").astype(str).str.strip() if "state" in getattr(rows, "columns", ()) else None
    if state is None or not state.ne("").any():
        return pd.DataFrame(columns=["protein", "psite", "state_pattern", "time", "fc_obs", "fc_pred"])
    rows = rows[state.ne("")]
    times = np.unique(np.concatenate([t_points_p, t_points_r, t_points_pho,
                                      rows["time"].to_numpy(dtype=float)]).astype(np.float64))
    s = solver_settings(sys)
    Y = simulate_trajectory(sys, times, rtol=s["rtol"], atol=s["atol"], max_steps=s["max_steps"])
    groups = getattr(getattr(idx, "observables", None), "scale_offset_groups", None) or ()
    return measure_state_series(Y, idx, times, rows, baseline_times=getattr(sys, "baseline_times", None),
                                params={g: getattr(sys, g) for g in groups} if groups else None)
