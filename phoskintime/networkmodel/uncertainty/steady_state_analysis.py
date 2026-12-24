"""Simulate a fitted system to a long time horizon and write steady-state diagnostics.

Entry points: `simulate_until_steady` (simulation of the System's SBML model in roadrunner with the fit's solver
tolerances, ``STEADY_STATE_SOLVER_SETTINGS``, N5), `steady_state_tail_report` (per-protein check, N11) and
`plot_steady_state_all` (tables under ``steady_state_summary/``). Depends on
`phoskintime.networkmodel.run.config` and `phoskintime.networkmodel.sim.trajectory`.

The summary's steady state is the end of a simulation over a fixed horizon (14 days in a run) with the fitted drive.
Its method record (KNOWN_ISSUES V57: the method of each steady state) is the ``method`` column of
``steady_state_protein_summary.csv`` and ``steady_state_method.json`` beside it: the method, max |dy/dt| at the
final time (the convergence check, against the run's ``steady_state_tol``), the model time reached and the wall time
of the simulation; the run log has the same line.
"""

import json
import os
import time

import numpy as np

from phoskintime.networkmodel.model.observables import table_for
import matplotlib.pyplot as plt
import pandas as pd

from phoskintime.networkmodel.sim.trajectory import rhs_value, simulate_trajectory
from phoskintime.config.logconf import setup_logger

logger = setup_logger()


from phoskintime.networkmodel.run import config as _run_config  # noqa: E402


def solver_settings(obj=None) -> dict:
    """The solver settings of the 14-day steady-state simulation (the dense grid is a SaveAt only) = the fit's (N5): the tolerances of ``obj``'s config (a System or a
    Problem; `phoskintime.networkmodel.run.config.of`), else of the current one. Recorded in metadata."""
    rc = _run_config.of(obj)
    return {"solver": "roadrunner CVODE (SBML model)", "rtol": float(rc.ODE_REL_TOL), "atol": float(rc.ODE_ABS_TOL),
            "max_steps": int(rc.ODE_MAX_STEPS)}


def __getattr__(name):
    """``STEADY_STATE_SOLVER_SETTINGS``: `solver_settings` of the current config, read when it is used (issue #115)."""
    if name == "STEADY_STATE_SOLVER_SETTINGS":
        return solver_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

#: the last simulate_until_steady: its time grid and wall time (plot_steady_state_all's method record)
_LAST_SIMULATION: dict = {}


def summary_method_record(t, Y, dy_last, tol: float) -> dict:
    """The method record of the summary's steady state: the end of the simulation ``(t, Y)``, ``dy_last`` the SBML
    right-hand side there, ``tol`` the convergence tolerance on max |dy/dt| (the run's ``steady_state_tol``).

    Returns:
        dict: method ("simulation"), method_label, max_abs_rate, tolerance, converged, time_reached (minutes of model
            time from the first time) and wall_time_s (None when ``(t, Y)`` did not come from simulate_until_steady).
    """
    t = np.asarray(t, dtype=float)
    span = float(t[-1] - t[0]) if t.size else 0.0
    rate = float(np.max(np.abs(dy_last))) if np.size(dy_last) else 0.0
    last = _LAST_SIMULATION
    wall = float(last["wall_time_s"]) if last.get("t") is not None and np.array_equal(last["t"], t) else None
    return {"method": "simulation", "method_label": f"simulation, fixed horizon of {span:g} min (the fitted drive)",
            "max_abs_rate": rate, "tolerance": float(tol), "converged": bool(rate <= tol), "time_reached": span,
            "wall_time_s": wall}


def simulate_until_steady(sys, t_max=1440.0, n_points=1000):
    """Simulate the System's SBML model toward steady state (``phoskintime.networkmodel.sim.trajectory.simulate_trajectory``).

    The time grid is 0 followed by ``n_points - 1`` log-spaced points from 1e-3 to ``t_max``. The finite-difference
    rate of change over the last step is logged.

    Args:
        sys (System): The model system (its current parameters).
        t_max (float): End time.
        n_points (int): Number of output times.

    Returns:
        tuple: (t_eval, Y) with Y of shape (n_points, n_states).
    """
    t_log = np.logspace(np.log10(1e-3), np.log10(t_max), n_points - 1)
    t_eval = np.concatenate(([0.0], t_log))
    logger.info("[SteadyState] Simulating the SBML model for %g minutes...", float(t_max))
    start = time.perf_counter()
    s = solver_settings(sys)
    Y = simulate_trajectory(sys, t_eval, rtol=s["rtol"], atol=s["atol"], max_steps=s["max_steps"])
    # the wall time of this simulation, for the method record of plot_steady_state_all (matched by its time grid)
    _LAST_SIMULATION.update(t=t_eval, wall_time_s=time.perf_counter() - start)

    # rate of change over the last step (finite difference of the trajectory)
    dt = t_eval[-1] - t_eval[-2]
    dist = np.linalg.norm(Y[-1] - Y[-2])
    rate = dist / max(dt, 1e-12)

    logger.info("[SteadyState] Final finite-difference rate of change: %.2e", rate)
    logger.info("[SteadyState] Simulate until steady-state [Done].")

    return t_eval, Y


def steady_state_tail_report(Y, idx, window=10, tol=1e-4):
    """Per-protein steady-state check for the post-fit log (N11).

    ``Y`` has shape (n_times, n_states) as returned by :func:`simulate_until_steady`. For each protein the
    check uses that protein's own states (RNA and all protein states) over the last ``window`` time points:
    rel_tail_change = max over those states of (max - min) / (|final| + 1e-12); reached = rel < tol.

    Args:
        Y (array-like): Trajectory, shape (n_times, n_states).
        idx (Index): Network index (``proteins``, ``offset_y``, ``n_states``, ``n_sites``).
        window (int): Number of final time points.
        tol (float): Threshold on rel_tail_change.

    Returns:
        list[dict]: Per protein: protein, reached, rel_tail_change, final_total_protein.
    """
    Y = np.asarray(Y, dtype=np.float64)
    w = max(1, min(int(window), Y.shape[0]))
    report = []
    for i, protein in enumerate(idx.proteins):
        st = int(idx.offset_y[i])
        table = table_for(idx, i)  # a generated form table (model.form_table); None: a shipped set
        n_prot = table.n_forms if table is not None else idx.forms.n_forms(int(idx.n_sites[i]))  # the protein's forms
        tail = Y[-w:, st: st + 1 + n_prot]
        rel = float(np.max((tail.max(axis=0) - tail.min(axis=0)) / (np.abs(tail[-1]) + 1e-12)))
        report.append({"protein": protein, "reached": rel < tol, "rel_tail_change": rel,
                       "final_total_protein": float(Y[-1, st + 1: st + 1 + n_prot].sum())})
    return report


def phospho_positions(idx, i: int) -> np.ndarray:
    """Positions (0 = the unmodified form) of protein ``i``'s forms in which at least one site is modified: the
    union over its sites of the forms that carry the site (``FormTable.with_site``), in state order.

    This is the phospho total of the steady-state summary (``P_phos_ss``). For ``singletons`` and ``prefixes`` it is
    forms 1 .. ns, as before; for ``subsets`` every mask 1 .. 2^ns - 1 (KNOWN_ISSUES V54: v0.7.x summed masks 1 .. ns
    only); for a generated table every form after the unmodified one.

    Args:
        idx (Index): Network index (``table``, ``n_sites``).
        i (int): The protein.

    Returns:
        np.ndarray: Sorted int positions into the protein's forms.
    """
    ns = int(idx.n_sites[i]) if hasattr(idx, "n_sites") else 0
    if ns == 0:
        return np.zeros(0, dtype=np.int64)
    if hasattr(idx, "table"):
        table = idx.table(i)
    else:  # an index-like object without its own forms: the run's (model.forms.forms_of)
        from phoskintime.networkmodel.model.forms import forms_of

        table = forms_of(idx).table(idx.proteins[i], idx.sites[i])
    carried = set()
    for s in range(table.n_sites):
        carried.update(table.with_site(s))
    return np.asarray(sorted(carried), dtype=np.int64)


def plot_steady_state_all(t, Y, sys, idx, output_dir):
    """Write steady-state diagnostic plots and tables.

    Writes to ``<output_dir>/steady_state_summary/`` the |dy/dt| at the final time (the right-hand side of the
    System's SBML model), per-protein phospho fractions, kinase-drive, dominant kinase and S_all summaries. The
    per-protein figures it used to write were removed in v0.7.1: the Explorer and phoskintime-vis draw any
    protein from the run's tables.

    Args:
        t (array-like): Times.
        Y (array-like): Trajectory, shape (n_times, n_states).
        sys (System): The model system (``kin``, ``c_k``, ``W_global``).
        idx (Index): Network index.
        output_dir (str): Output folder.
    """
    # The per-protein dynamics figures are not written any more. There was one per protein under
    # steady_state_plots/ -- 206 of them on a 206-gene run, beside the 206 that timeseries_plots/ already
    # held under the same <GENE>_dynamics.png name -- and nothing read either set: not the run bundle
    # (common/bundle/build.py takes only steady_state_protein_summary.csv from here), not the app, not
    # the result-directory contract, which names no figure at all. The same curves are drawn by the
    # Explorer and by phoskintime-vis, for any protein, with the observed points and a hover. The
    # summaries below, which the bundle and the docs do read, are unchanged.
    # ============================================================
    # EXTRA STEADY-STATE SUMMARIES (uses sys)
    # ============================================================
    summary_dir = os.path.join(output_dir, "steady_state_summary")
    os.makedirs(summary_dir, exist_ok=True)

    y_last = Y[-1].astype(float, copy=False)
    t_last = float(t[-1])

    # ---- (A) convergence diagnostic: dy at final time
    # Compute the exact derivative at the final point. Ideally close to 0.
    dy_last = rhs_value(sys, t_last, y_last)  # the SBML model's right-hand side (N10)
    abs_dy = np.abs(dy_last)
    # the method record of this steady state (KNOWN_ISSUES V57): the convergence check on max |dy/dt|
    _tol = getattr(sys, "steady_state_tol", None)
    record = summary_method_record(t, Y, dy_last, 1e-8 if _tol is None else float(_tol))
    with open(os.path.join(summary_dir, "steady_state_method.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    (logger.info if record["converged"] else logger.warning)(
        "[SteadyState] Summary: %s: max |dy/dt| %.3g at %g min (tolerance %g: %s)%s (steady_state_method.json)",
        record["method_label"], record["max_abs_rate"], record["time_reached"], record["tolerance"],
        "converged" if record["converged"] else "not converged",
        "" if record["wall_time_s"] is None else f", {record['wall_time_s']:.3g} s")

    plt.figure(figsize=(10, 5))
    plt.hist(abs_dy[np.isfinite(abs_dy)], bins=100)
    plt.xlabel("|dy/dt| at final time")
    plt.ylabel("Count")
    plt.title("Steady-state convergence diagnostic (all states)")
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_dy_hist.png"), dpi=300)
    plt.close()

    # Export top 200 states that are still moving (largest derivatives)
    topk = 200 if abs_dy.size > 200 else abs_dy.size
    top_idx = np.argsort(abs_dy)[-topk:][::-1]
    pd.DataFrame({"state_index": top_idx, "abs_dy": abs_dy[top_idx], "dy": dy_last[top_idx]}).to_csv(
        os.path.join(summary_dir, "steady_state_top_dy.csv"), index=False
    )

    # ---- (B) per-protein phospho fraction at steady state
    # Calculate P_phos / (P_total) for every protein
    rows = []
    eps = 1e-12
    for i, p in enumerate(idx.proteins):
        st = idx.offset_y[i]
        R = y_last[st]
        P0 = y_last[st + 1]
        ns = int(idx.n_sites[i]) if hasattr(idx, "n_sites") else 0
        pos = phospho_positions(idx, i)
        Pph = float(np.sum(y_last[st + 1 + pos])) if pos.size else 0.0
        Ptot = float(P0 + Pph)
        frac = Pph / (Ptot + eps)
        rows.append((p, R, P0, Pph, Ptot, frac, ns))

    df_ss = pd.DataFrame(rows, columns=["protein", "R_ss", "P_unphos_ss", "P_phos_ss", "P_total_ss", "phos_fraction",
                                        "n_sites"])
    df_ss["time"] = float(np.asarray(t, dtype=float)[-1])  # the final time the values are taken at (run bundle)
    df_ss["method"] = record["method"]  # how this steady state was computed (steady_state_method.json: the record)
    df_ss.to_csv(os.path.join(summary_dir, "steady_state_protein_summary.csv"), index=False)

    # plot top phospho-fractions
    df_top = df_ss.sort_values("phos_fraction", ascending=False).head(50)
    plt.figure(figsize=(12, 6))
    plt.bar(df_top["protein"].astype(str), df_top["phos_fraction"].values)
    plt.xticks(rotation=90, fontsize=7)
    plt.ylabel("Phospho fraction at steady state")
    plt.title("Top 50 proteins by phospho fraction (steady state)")
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_top_phos_fraction.png"), dpi=300)
    plt.close()

    # ---- (C) kinase -> phosphorylation drive at steady state
    # Kt: the kinases' activities at t_last and S_all the sites' inflows, both as the System's SBML model computes
    # them at the final state (the mechanism file's [[assignments]] K and S; v0.7.1's: Kt = c_k * drive, S = W Kt).
    # W_global: The sparse interaction matrix (Site_i <- Kinase_k), in the System's own index order.
    from phoskintime.networkmodel.run.export import assignment_ids
    from phoskintime.networkmodel.sim.simulate_sbml import values as rule_values

    own = getattr(sys, "idx", None) or idx
    kt_ids, s_ids = assignment_ids(own, "K", "kinase"), assignment_ids(own, "S", "site")
    rule = rule_values(sys, t_last, y_last, kt_ids + s_ids)
    Kt, S_all = rule[:len(kt_ids)], rule[len(kt_ids):]  # (n_kinases,), (total_sites,)
    W = sys.W_global.tocoo()

    # Calculate contribution per edge: Edge_Weight * Kinase_Concentration
    edge_contrib = W.data * Kt[W.col]

    # Sum contributions by kinase column to see global "Drive" of each kinase.
    nK = len(idx.kinases)
    kin_sum = np.zeros(nK, dtype=float)
    np.add.at(kin_sum, W.col, edge_contrib)

    df_kin = pd.DataFrame({"kinase": idx.kinases, "Kt": Kt, "phospho_drive_sum": kin_sum})
    df_kin = df_kin.sort_values("phospho_drive_sum", ascending=False)
    df_kin.to_csv(os.path.join(summary_dir, "steady_state_kinase_drive.csv"), index=False)

    # plot top 30 kinases by drive
    dfk_top = df_kin.head(30)
    plt.figure(figsize=(12, 6))
    plt.bar(dfk_top["kinase"].astype(str), dfk_top["phospho_drive_sum"].values)
    plt.xticks(rotation=90, fontsize=7)
    plt.ylabel("Σ (W_ik * Kt_k) across all sites")
    plt.title("Top 30 kinases by global phosphorylation drive (steady state)")
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_top_kinase_drive.png"), dpi=300)
    plt.close()

    # ---- (C2) Dominant kinase per site (argmax of W_ik * Kt_k)
    # For each site (row in W), find which kinase (column) contributes the most.

    n_sites_total = sys.W_global.shape[0]
    best_val = np.full(n_sites_total, -np.inf, dtype=float)
    best_k = np.full(n_sites_total, -1, dtype=np.int32)

    # track 2nd best for dominance ratio (useful to see if there's competition)
    second_val = np.full(n_sites_total, -np.inf, dtype=float)

    # Iterate COO edges once; update best/second best per row efficiently
    for r, c, v in zip(W.row, W.col, edge_contrib):
        if v > best_val[r]:
            second_val[r] = best_val[r]
            best_val[r] = v
            best_k[r] = c
        elif v > second_val[r]:
            second_val[r] = v

    # Build readable site labels: PROTEIN_PSITE
    site_labels = []
    for i, p in enumerate(idx.proteins):
        for s in idx.sites[i]:
            site_labels.append(f"{p}_{s}")
    site_labels = np.asarray(site_labels, dtype=object)

    # Guard: if W has extra rows (padding), add generic labels
    if site_labels.size < n_sites_total:
        pad = np.array([f"site_{i}" for i in range(site_labels.size, n_sites_total)], dtype=object)
        site_labels = np.concatenate([site_labels, pad], axis=0)

    # Dominance ratio: best / (second best + eps)
    # High ratio = One kinase rules the site. Ratio ~1 = Strong competition.
    eps = 1e-12
    dom_ratio = best_val / (second_val + eps)

    # Create table for dominant kinase per site
    df_dom = pd.DataFrame({
        "site": site_labels[:n_sites_total],
        "dominant_kinase": (np.where(best_k >= 0, np.asarray(idx.kinases, dtype=object)[best_k], None)
                            if len(idx.kinases) else np.full(len(best_k), None, dtype=object)),  # no kinase: none
        "dominant_contrib": best_val,
        "second_contrib": second_val,
        "dominance_ratio": dom_ratio
    })

    # Drop sites with no incoming edges (-inf)
    df_dom = df_dom.replace([np.inf, -np.inf], np.nan).dropna(subset=["dominant_kinase", "dominant_contrib"])
    df_dom.to_csv(os.path.join(summary_dir, "steady_state_dominant_kinase_per_site.csv"), index=False)

    # Count: how many sites each kinase dominates (Coverage metric)
    dom_counts = df_dom["dominant_kinase"].value_counts().reset_index()
    dom_counts.columns = ["kinase", "n_sites_dominated"]
    dom_counts.to_csv(os.path.join(summary_dir, "steady_state_dominant_kinase_counts.csv"), index=False)

    # Plot top 30 by dominated-site count
    topN = dom_counts.head(30)
    plt.figure(figsize=(12, 6))
    plt.bar(topN["kinase"].astype(str), topN["n_sites_dominated"].values)
    plt.xticks(rotation=90, fontsize=7)
    plt.ylabel("# sites where kinase is dominant")
    plt.title("Top 30 kinases by dominant-site count (steady state)")
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_top_dominant_kinase_counts.png"), dpi=300)
    plt.close()

    # Optional: most strongly dominated sites (largest dominance ratio)
    df_dom_strong = df_dom.sort_values("dominance_ratio", ascending=False).head(100)
    df_dom_strong.to_csv(os.path.join(summary_dir, "steady_state_most_dominated_sites_top100.csv"), index=False)

    logger.info(
        f"[Plot] Dominant-kinase-per-site exported: "
        f"{len(df_dom)} sites with edges, {dom_counts.shape[0]} kinases represented."
    )

    # ---- (C3) Kinase activity vs global phosphorylation drive (scatter + labels)
    # Compares:
    # X-axis: Kt (how much active kinase is present)
    # Y-axis: Drive (how much that kinase actually phosphorylates based on W)

    df_sc = df_kin.copy()
    df_sc["kinase"] = df_sc["kinase"].astype(str)

    eps = 1e-12
    # Mismatch metric: High Kt but low drive suggests a "lazy" or specific kinase
    df_sc["mismatch"] = df_sc["Kt"] / (df_sc["phospho_drive_sum"] + eps)

    # Identify interesting kinases to label on the plot
    top_n_drive = 15
    top_n_kt = 15
    top_n_mismatch = 10  # set 0 to disable

    drive_set = set(df_sc.nlargest(top_n_drive, "phospho_drive_sum")["kinase"].tolist())
    kt_set = set(df_sc.nlargest(top_n_kt, "Kt")["kinase"].tolist())
    mismatch_set = set()
    if top_n_mismatch > 0:
        # only consider kinases with non-trivial Kt to avoid noise
        mismatch_set = set(df_sc[df_sc["Kt"] > 1e-6].nlargest(top_n_mismatch, "mismatch")["kinase"].tolist())

    label_set = drive_set | kt_set | mismatch_set

    plt.figure(figsize=(9, 7))
    plt.scatter(df_sc["Kt"].values, df_sc["phospho_drive_sum"].values, alpha=0.7, edgecolors="black", linewidths=0.3)

    plt.xlabel("Kinase activity Kt at steady state")
    plt.ylabel("Global phosphorylation drive Σ(W_ik * Kt_k)")
    plt.title("Kinase activity vs phosphorylation drive (steady state)")

    # annotate with de-duplication
    for _, r in df_sc[df_sc["kinase"].isin(label_set)].iterrows():
        x = float(r["Kt"])
        y = float(r["phospho_drive_sum"])
        lab = r["kinase"]

        plt.annotate(
            lab,
            (x, y),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="gray", alpha=0.8)
        )

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_kinase_Kt_vs_drive.png"), dpi=300)
    plt.close()

    # Save the labeled sets for traceability
    pd.DataFrame({"kinase": sorted(list(drive_set))}).to_csv(
        os.path.join(summary_dir, "steady_state_labels_top_drive.csv"), index=False
    )
    pd.DataFrame({"kinase": sorted(list(kt_set))}).to_csv(
        os.path.join(summary_dir, "steady_state_labels_top_Kt.csv"), index=False
    )
    if top_n_mismatch > 0:
        pd.DataFrame({"kinase": sorted(list(mismatch_set))}).to_csv(
            os.path.join(summary_dir, "steady_state_labels_top_mismatch.csv"), index=False
        )

    logger.info(
        f"[Plot] Saved kinase Kt vs drive scatter with labels: "
        f"{len(drive_set)} (top drive) + {len(kt_set)} (top Kt) + {len(mismatch_set)} (mismatch) "
        f"-> {len(label_set)} unique labels."
    )

    # ---- (D) S_all distribution at steady state (site-wise phosphorylation propensity)
    # S_all: the SBML model's S per site at the final state (C); v0.7.1's S is W * Kt, the total pseudo-first-order
    # rate constant of every site.
    pd.DataFrame({"S_all": S_all}).to_csv(os.path.join(summary_dir, "steady_state_S_all.csv"), index=False)

    plt.figure(figsize=(10, 5))
    plt.hist(S_all[np.isfinite(S_all)], bins=100)
    plt.xlabel("S_all (site phosphorylation rate constant)")
    plt.ylabel("Count")
    plt.title("Distribution of site phosphorylation drive S_all (steady state)")
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "steady_state_S_all_hist.png"), dpi=300)
    plt.close()

    logger.info(f"[Plot] Steady-state summary saved to: {summary_dir}")

    logger.info("[Plot] Simulate until steady-state [Done].")
