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

from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL  # noqa: E402

# Solver settings of the observation-time export (simulate_and_measure) = the fit's (N5); recorded in metadata.
EXPORT_SOLVER_SETTINGS = {"solver": "roadrunner CVODE (SBML model)", "rtol": float(ODE_REL_TOL),
                          "atol": float(ODE_ABS_TOL), "max_steps": int(ODE_MAX_STEPS)}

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

    from phoskintime.networkmodel.run.config import DRIVE_BASELINE_TAU, DRIVE_EXTRAPOLATION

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
        rtol (float | None): Relative tolerance; None uses ``config.ODE_REL_TOL``.
        atol (float | None): Absolute tolerance; None uses ``config.ODE_ABS_TOL``.
        max_steps (int | None): Step limit; None uses ``config.ODE_MAX_STEPS``.

    Returns:
        np.ndarray: The trajectory, one row per time in ``t_eval``, PhosKinTime's state order (float64).
    """
    from phoskintime.networkmodel.sim import simulate_sbml

    _warn_past_last_knot(sys, t_eval)
    return simulate_sbml.simulate(sys, t_eval, rtol=float(ODE_REL_TOL if rtol is None else rtol),
                                  atol=float(ODE_ABS_TOL if atol is None else atol),
                                  max_steps=int(ODE_MAX_STEPS if max_steps is None else max_steps))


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


def measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho, baseline_times=None):
    """Extract protein, RNA, and phospho measurement tables from a solved trajectory.

    Fold changes are taken against the trajectory at the baseline time of each modality
    (``baselines.baseline_index``). Per protein, RNA is the state at ``idx.offset_y``; protein is the sum of the
    protein states. The phospho signal of a site depends on the mechanism file's forms (``idx.forms``): subsets sum the
    states with the site's bit set; prefixes sum the states from that site's position on (N20); singletons take the
    site's own state.

    Args:
        Y (array-like): Solved trajectory, one row per entry of ``times``.
        idx: The state index (proteins, offset_y, n_states, n_sites, sites).
        times (array-like): Times of the rows of ``Y``.
        t_points_p (array-like): Protein observation times kept in the output.
        t_points_r (array-like): RNA observation times kept in the output.
        t_points_pho (array-like): Phospho observation times kept in the output.
        baseline_times (dict | None): The run's baseline times (``sys.baseline_times``); None uses the configured
            ones.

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

    def _pred(key, h, base):
        """Prediction of series ``key``: the fold change of h against base."""
        return model_fold_change(h, base)

    # The run's baseline times (sys.baseline_times; observable_reference), default the configured ones.
    prot_b = baseline_index(times, "protein", baseline_times)
    rna_b = baseline_index(times, "rna", baseline_times)
    pho_b = baseline_index(times, "phospho", baseline_times)

    rows_p, rows_r, rows_pho = [], [], []

    for i, gene in enumerate(idx.proteins):
        st = int(idx.offset_y[i])

        R = Y[:, st]
        fc_r = _pred(("rna", gene), R, R[rna_b])
        rows_r.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_r}))

        if idx.forms.by_mask:
            ns = int(idx.n_states[i])
            n_sites = int(idx.n_sites[i])
            p0 = st + 1

            states = Y[:, p0:p0 + ns]
            tot = states.sum(axis=1)
            fc_p = _pred(("protein", gene), tot, tot[prot_b])
            rows_p.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_p}))

            if n_sites > 0:
                masks = np.arange(ns, dtype=np.uint64)
                for s_idx, psite in enumerate(idx.sites[i]):
                    weights = ((masks >> np.uint64(s_idx)) & np.uint64(1)).astype(np.float64, copy=False)
                    sig = states @ weights
                    fc = _pred(("phospho", gene, psite), sig, sig[pho_b])
                    rows_pho.append(
                        pd.DataFrame(
                            {
                                "protein": gene,
                                "psite": psite,
                                "time": times,
                                "pred_fc": fc,
                            }
                        )
                    )
                    del weights, sig
                del masks
            del states

        else:
            ns = int(idx.n_sites[i])

            P0 = Y[:, st + 1]
            if ns > 0:
                P_sites = Y[:, st + 2: st + 2 + ns]
                pho_total = P_sites.sum(axis=1)
            else:
                P_sites = None
                pho_total = np.zeros_like(P0)

            tot = P0 + pho_total
            fc_p = _pred(("protein", gene), tot, tot[prot_b])
            rows_p.append(pd.DataFrame({"protein": gene, "time": times, "pred_fc": fc_p}))

            if P_sites is not None:
                for s_idx, psite in enumerate(idx.sites[i]):
                    # N20: sequential state k holds k+1 sites (in site order) -> site occupancy = sum of states s..n-1
                    sig = P_sites[:, s_idx:].sum(axis=1) if idx.forms.sets == "prefixes" else P_sites[:, s_idx]
                    fc = _pred(("phospho", gene, psite), sig, sig[pho_b])
                    rows_pho.append(
                        pd.DataFrame(
                            {
                                "protein": gene,
                                "psite": psite,
                                "time": times,
                                "pred_fc": fc,
                            }
                        )
                    )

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
    Y = simulate_trajectory(sys, times, rtol=EXPORT_SOLVER_SETTINGS["rtol"], atol=EXPORT_SOLVER_SETTINGS["atol"],
                            max_steps=EXPORT_SOLVER_SETTINGS["max_steps"])
    return measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho,
                              baseline_times=getattr(sys, "baseline_times", None))
