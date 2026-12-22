"""Build the initial state vector from observed baseline data (`build_y0_from_data`) and write it as a table
(`_dump_y0`).

The state layout follows the mechanism file's forms (``idx.forms``, `phoskintime.networkmodel.model.forms`).
"""

import os

import numpy as np
import pandas as pd

from phoskintime.networkmodel.run.config import RESULTS_DIR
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

        if idx.forms.is_generated:
            # a generated form table (model.form_table): one row per form, its id and its sites' states
            from phoskintime.networkmodel.exchange.sbml import sid

            table = idx.table(i)
            rows.append(dict(entity=gene, kind="mRNA", substate="R", value=R0))
            rows.append(dict(entity=gene, kind="protein_total", substate="P_total",
                             value=float(y0[st + 1: st + 1 + table.n_forms].sum())))
            for k, name in enumerate(table.ids(sid)[:max_sites]):
                label = " ".join(f"{table.sites[j]}:{table.ptms[j].states[d]}"
                                 for j, d in enumerate(table.digits(k)) if d) or "unmodified"
                rows.append(dict(entity=gene, kind="protein_state", substate=f"{name} ({label})",
                                 value=float(y0[st + 1 + k])))
        elif idx.forms.by_mask:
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


def _keys_at_time(df, key_cols, t0, tol):
    """The keys (str, or tuples of str) with a finite value at time ``t0`` (within ``tol``)."""
    return set(_dict_at_time(df, key_cols, t0, tol=tol))


def rest_layers(idx, df_prot, df_rna, df_pho, *, t_init=0.0, time_tol=1e-8) -> dict:
    """Which states of the per-layer initial state (initial_condition_policy "per_layer"; KNOWN_ISSUES N18, owner
    decision 2026-12-21) start at the pre-stimulus steady state instead of a measurement.

    The rule, per protein and layer, data-agnostic: a layer with a measurement at the first time ``t_init`` starts
    there; a layer without one starts at the steady state of the current parameters at ``t_init``, the other states
    held at their initial values. No later measurement is copied back to ``t_init``.

    - mRNA: the measurement at ``t_init``, else the steady state of R (``free``).
    - protein: the total at ``t_init``; its split over the forms is the phospho data at ``t_init`` when the protein has
      any, otherwise the steady-state split scaled to the measured total (``scaled``). A protein without a total at
      ``t_init`` starts with every form at the steady state (``free``), whatever its phospho data.
    - the species templates' states (``Index.extras``) keep their declared initial amounts.

    Args:
        idx (Index): The network index.
        df_prot, df_rna, df_pho (pd.DataFrame | None): The observations (``protein``, [``psite``,] ``time``, ``fc``).
        t_init (float): The first time of the model (the solver's start).
        time_tol (float): Tolerance when matching times.

    Returns:
        dict: {"free": sorted state indices at the steady state, "scaled": {protein: state indices of its forms},
            "layers": {protein: {"mrna": "data" | "steady_state", "protein": "data" | "steady_state",
            "forms": "data" | "steady_state_split" | "steady_state" | "none"}}}.
    """
    if df_pho is not None and "state" in getattr(df_pho, "columns", ()):
        df_pho = df_pho[df_pho["state"].fillna("").astype(str).str.strip().eq("")]
    rna = _keys_at_time(df_rna, ["protein"], t_init, time_tol)
    prot = _keys_at_time(df_prot, ["protein"], t_init, time_tol)
    pho = {g for g, _ in _keys_at_time(df_pho, ["protein", "psite"], t_init, time_tol)}
    ends = list(np.asarray(idx.offset_y, dtype=int)[1:]) + [int(getattr(idx, "offset_c", idx.state_dim))]
    free, scaled, layers = [], {}, {}
    for i, gene in enumerate(idx.proteins):
        st, end = int(idx.offset_y[i]), int(ends[i])
        forms = list(range(st + 1, end))
        rec = {"mrna": "data" if gene in rna else "steady_state"}
        if gene not in rna:
            free.append(st)
        if gene not in prot:
            free.extend(forms)
            rec.update(protein="steady_state", forms="steady_state" if len(forms) > 1 else "none")
        else:
            rec["protein"] = "data"
            if len(forms) <= 1:
                rec["forms"] = "none"
            elif gene in pho:
                rec["forms"] = "data"
            else:
                scaled[gene] = forms
                rec["forms"] = "steady_state_split"
        layers[gene] = rec
    return {"free": sorted(free), "scaled": scaled, "layers": layers}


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
    if df_pho is not None and "state" in getattr(df_pho, "columns", ()):
        # rows of one state (data.io State column) are not the site's marginal: the initial state reads the others
        df_pho = df_pho[df_pho["state"].fillna("").astype(str).str.strip().eq("")]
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

        # -------------------
        # Assign states
        # -------------------
        # the forms of the mechanism file (model.forms): the site masses on the single-site forms (singletons,
        # subsets) or the occupancy differences of the chain (prefixes, N20); the rest unmodified
        idx.forms.assign(y0, st, P_tot, site_mass, eps=eps, gene=gene,
                         **({"sites": sites} if idx.forms.is_generated else {}))
    if getattr(idx, "extras", ()):  # the species templates' states after the blocks (model.templates)
        y0[int(idx.offset_c):] = idx.extra_initial()

    return y0
