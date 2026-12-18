"""Build the initial state vector from observed baseline data (`build_y0_from_data`) and write it as a table
(`_dump_y0`).

The state layout follows ``MODEL`` from `phoskintime.networkmodel.run.config` (2: combinatorial bitmask states; 1: sequential;
otherwise distributive/saturation).
"""

import os

import numpy as np
import pandas as pd

from phoskintime.networkmodel.run.config import MODEL, RESULTS_DIR
from phoskintime.config.logconf import setup_logger

logger = setup_logger(log_dir=RESULTS_DIR)



def sequential_states_from_occupancy(occupancy, gene=None):
    """Return sequential-model states from per-site occupancies (N20).

    State j (j+1 sites phosphorylated, in site order) contains sites 0..j, so occupancy_j = sum_{k>=j} state_k and
    state_j = occupancy_j - occupancy_{j+1}. A sequential model can only represent non-increasing occupancies;
    other inputs are projected onto them by a running minimum (logged), so no state is negative.

    Args:
        occupancy (array-like): Occupancy per site, in site order.
        gene (str | None): Name for the log message.

    Returns:
        np.ndarray: One state per site.
    """
    occ = np.asarray(occupancy, dtype=np.float64)
    mono = np.minimum.accumulate(occ)
    if not np.allclose(mono, occ):
        logger.warning("[IC] %s: site occupancies %s are not non-increasing in site order; the sequential model "
                       "uses the running minimum %s (N20).", gene, np.round(occ, 6).tolist(), np.round(mono, 6).tolist())
    nxt = np.append(mono[1:], 0.0)
    return mono - nxt

def _dump_y0(sys, out_dir, max_sites=200):
    """Write ``initial_conditions_y0.csv`` (entity, kind, substate, value) of ``sys.y0()`` to ``out_dir``.

    Each row is also logged.
    At most ``max_sites`` sites per protein are listed. Returns the table.
    """
    idx = sys.idx
    y0 = sys.y0()  # uses custom_y0 if set
    rows = []

    for i, gene in enumerate(idx.proteins):
        st = int(idx.offset_y[i])

        # mRNA State
        R0 = float(y0[st])

        if MODEL == 2:
            # Combinatorial Model: States are bitmasks
            nst = int(idx.n_states[i])
            Pm0 = float(y0[st + 1])  # mask 0 (Unphosphorylated)

            # Sum total protein mass across all 2^n states
            Ptot = float(y0[st + 1: st + 1 + nst].sum())

            rows.append(dict(entity=gene, kind="mRNA", substate="R", value=R0))
            rows.append(dict(entity=gene, kind="protein_total", substate="P_total_masksum", value=Ptot))
            rows.append(dict(entity=gene, kind="protein_state", substate="mask0", value=Pm0))

            # Optional: show single-bit masks by site name for clarity
            ns = int(idx.n_sites[i])
            for j, psite in enumerate(idx.sites[i][:max_sites]):
                mask = 1 << j
                val = float(y0[st + 1 + mask])
                rows.append(dict(entity=gene, kind="phospho_state", substate=f"mask_{psite}", value=val))

        else:
            # Distributive/Sequential: States are linear P0, P1, ...
            P0 = float(y0[st + 1])  # unphosphorylated pool
            rows.append(dict(entity=gene, kind="mRNA", substate="R", value=R0))
            rows.append(dict(entity=gene, kind="protein_state", substate="P0", value=P0))

            ns = int(idx.n_sites[i])
            base = st + 2
            for j, psite in enumerate(idx.sites[i][:max_sites]):
                val = float(y0[base + j])
                rows.append(dict(entity=gene, kind="phospho_state", substate=str(psite), value=val))

            if ns > max_sites:
                rows.append(dict(entity=gene, kind="note", substate="truncated_sites",
                                 value=float(ns - max_sites)))

    df_y0 = pd.DataFrame(rows)

    # Print a compact summary to log
    logger.info(f"[IC] y0 rows: {len(df_y0)} | entities: {df_y0['entity'].nunique()}")

    for _, r in df_y0.iterrows():
        # label = fully qualified state name (recommended)
        # entity = protein / gene
        # kind = RNA / PROT / PHOS
        label = f"{r['entity']}_{r['kind']}_{r['substate']}"
        logger.info(
            "[IC] %-6s | %-30s | %-40s = %.6g",
            r.get("kind", "?"),
            r.get("entity", "?"),
            label,
            float(r["value"]),
        )

    # Save full table
    out_path = os.path.join(out_dir, "initial_conditions_y0.csv")
    df_y0.to_csv(out_path, index=False)
    logger.info(f"[IC] Saved y0 table: {out_path}")

    return df_y0


def _dict_at_time(df, key_cols, t0, value_col="fc", time_col="time", tol=1e-8):
    """Return the mean ``value_col`` per key at time ``t0`` (within ``tol``); keys are strings, or tuples of strings for
    several key columns. Empty dict for no data.
    """
    if df is None or df.empty:
        return {}

    d = df.copy()
    d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna(subset=[time_col, value_col])

    # tolerance filter for float times
    m = np.isclose(d[time_col].to_numpy(dtype=float), float(t0), atol=tol, rtol=0.0)
    d = d.loc[m, key_cols + [value_col]]
    if d.empty:
        return {}

    # average replicates if they exist
    g = d.groupby(key_cols, as_index=False)[value_col].mean()

    if len(key_cols) == 1:
        return dict(zip(g[key_cols[0]].astype(str), g[value_col].astype(float)))
    else:
        return {tuple(row[key_cols].astype(str)): float(row[value_col]) for _, row in g.iterrows()}


def build_y0_from_data(
        idx,
        df_prot,
        df_rna,
        df_pho,
        *,
        t_init=0.0,
        t0_pho=0.0,
        eps=1e-9,
        time_tol=1e-8,
        max_pho_frac=0.3,  # at most 30% of protein initially phosphorylated
):
    """Build an initial state vector from observed baseline data.

    Per protein: mRNA = the first observed RNA value (default 1.0); total protein P_tot = the protein value at
    ``t_init`` (default 1.0); site masses = the phospho values at ``t0_pho`` (default 0) scaled by
    ``min(max_pho_frac, max_pho_frac / sum) * P_tot``. The unphosphorylated state gets ``P_tot`` minus the site
    masses (combinatorial and distributive) or minus the sequential states (`sequential_states_from_occupancy`,
    MODEL 1). Values are floored at ``eps``; in the combinatorial model only single-site masks with a positive mass
    are set.

    Args:
        idx (Index): Network index (``state_dim``, ``proteins``, ``offset_y``, ``sites``).
        df_prot (pd.DataFrame | None): Protein data (``protein``, ``time``, ``fc``).
        df_rna (pd.DataFrame | None): RNA data (``protein``, ``time``, ``fc``).
        df_pho (pd.DataFrame | None): Phospho data (``protein``, ``psite``, ``time``, ``fc``).
        t_init (float): Time of the protein initial values.
        t0_pho (float): Time of the phospho initial values.
        eps (float): Floor of the state values.
        time_tol (float): Absolute tolerance when matching times.
        max_pho_frac (float): Bound on the phosphorylated fraction of the protein.

    Returns:
        np.ndarray: y0 of length ``idx.state_dim``.
    """

    # ------------------------------------------------------------------
    # Protein ICs at t_init
    # ------------------------------------------------------------------
    prot_init = _dict_at_time(df_prot, ["protein"], t_init, tol=time_tol)

    # ------------------------------------------------------------------
    # RNA ICs = FIRST observed value per gene
    # ------------------------------------------------------------------
    rna_init = {}
    if df_rna is not None and not df_rna.empty:
        d = df_rna.copy()
        d["time"] = pd.to_numeric(d["time"], errors="coerce")
        d["fc"] = pd.to_numeric(d["fc"], errors="coerce")
        d = d.dropna(subset=["time", "fc"])

        d0 = (
            d.sort_values("time")
            .groupby("protein", as_index=False)
            .first()
        )
        rna_init = dict(zip(d0["protein"], d0["fc"]))

    # ------------------------------------------------------------------
    # Phospho ICs at t0_pho (direct data lookup)
    # ------------------------------------------------------------------
    pho_init = _dict_at_time(
        df_pho, ["protein", "psite"], t0_pho, tol=time_tol
    )

    # ------------------------------------------------------------------
    # Allocate y0
    # ------------------------------------------------------------------
    y0 = np.zeros(int(idx.state_dim), dtype=np.float64)

    for i, gene in enumerate(idx.proteins):
        st = int(idx.offset_y[i])

        # -------------------
        # mRNA
        # -------------------
        R0 = float(rna_init.get(gene, 1.0))
        y0[st] = max(R0, eps)

        # -------------------
        # Protein total mass
        # -------------------
        P_tot = float(prot_init.get(gene, 1.0))
        P_tot = max(P_tot, eps)

        sites = idx.sites[i]
        raw_pho = np.array(
            [float(pho_init.get((gene, s), 0.0)) for s in sites],
            dtype=np.float64
        )

        # Scale phospho signals into a bounded fraction of protein
        # If sum(raw_pho) is huge (arbitrary units), scale it down so sum <= 0.3 * P_tot
        if raw_pho.sum() > 0:
            scale = min(max_pho_frac, max_pho_frac / raw_pho.sum())
            site_mass = raw_pho * scale * P_tot
        else:
            site_mass = np.zeros_like(raw_pho)

        site_mass = np.maximum(site_mass, 0.0)
        pho_sum = site_mass.sum()

        # -------------------
        # Assign states
        # -------------------
        if MODEL == 2:
            # combinatorial: P0 is mask 0
            y0[st + 1] = max(P_tot - pho_sum, eps)

            for j, mass in enumerate(site_mass):
                if mass > 0:
                    mask = 1 << j
                    y0[st + 1 + mask] = max(mass, eps)

        elif MODEL == 1 and len(site_mass):
            # sequential (N20): site_mass[j] is the occupancy of site j; state j holds j+1 sites, so the states are
            # the differences of the (non-increasing) occupancies; P0 holds the unphosphorylated rest.
            states = sequential_states_from_occupancy(site_mass, gene=gene)
            y0[st + 1] = max(P_tot - float(states.sum()), eps)
            for j, mass in enumerate(states):
                y0[st + 2 + j] = max(mass, eps)

        else:
            # distributive: P0 is first protein state
            y0[st + 1] = max(P_tot - pho_sum, eps)

            for j, mass in enumerate(site_mass):
                y0[st + 2 + j] = max(mass, eps)

    return y0
