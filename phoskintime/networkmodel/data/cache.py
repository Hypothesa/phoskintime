"""Convert observation data frames into compact index and value arrays for fast loss evaluation.

Entry point: `prepare_fast_loss_data`. Depends on `phoskintime.networkmodel.run.config` (``MODEL``, which selects the state layout).
"""

import numpy as np
import pandas as pd



def prepare_fast_loss_data(idx, df_prot, df_rna, df_pho, time_grid):
    """Prepare the loss data: integer indices, observations and weights per layer, plus the state-layout lookup.

    Protein and RNA rows are mapped to (protein index, time index); phospho rows to (protein index, site index, time
    index). Weights come from a ``w`` column (default 1). Missing or empty layers become empty arrays and are skipped by
    the scalar objective. Phospho rows whose protein or site is not in the index are dropped silently.

    Args:
        idx (Index): Network index (``p2i``, ``sites``, ``N``, ``n_sites``, ``n_states``, ``block``).
        df_prot (pd.DataFrame | None): Protein observations (``protein``, ``time``, ``fc``, optional ``w``).
        df_rna (pd.DataFrame | None): RNA observations (same columns).
        df_pho (pd.DataFrame | None): Phospho observations (``protein``, ``psite``, ``time``, ``fc``, optional ``w``).
        time_grid (array-like): Solver time grid; every observation time must be on it exactly.

    Returns:
        dict: ``p_prot``, ``t_prot``, ``obs_prot``, ``w_prot``, the same for ``rna`` and ``pho`` (with ``s_pho``),
            ``prot_map`` (per protein: start of its state block and n_sites, or n_states for MODEL 2), ``n_sites``,
            ``state_layout`` ("standard", "sequential" or "combinatorial"), ``backend_mode`` and the row counts
            ``n_p``, ``n_r``, ``n_ph``.

    Raises:
        ValueError: An observation time is not on ``time_grid``, or a protein/RNA row names a protein not in
            ``idx.p2i``.
    """

    from phoskintime.networkmodel.data.baselines import fc_floor_of

    # Pre-compute time index map: Time Value (float) -> Grid Index (int)
    t_map = {float(t): i for i, t in enumerate(np.asarray(time_grid, dtype=float))}

    def _map_times(t_arr):
        """Helper to vectorize mapping of experimental times to grid indices."""
        t_arr = np.asarray(t_arr, dtype=float)
        out = np.empty(t_arr.shape[0], dtype=np.int32)
        for i, t in enumerate(t_arr):
            if t not in t_map:
                raise ValueError(
                    f"Time {t} not found in time_grid. "
                    f"Fix by rounding/normalizing times or passing the correct grid."
                )
            out[i] = t_map[t]
        return out

    def get_indices_basic(df, p2i_map):
        """
        Processes 'basic' data (Protein or RNA) where the entity is identified
        only by protein name (no site specificity).
        """
        # Map protein names to integer indices
        prots = df["protein"].values
        p_idxs = np.empty(len(prots), dtype=np.int32)
        for i, p in enumerate(prots):
            if p not in p2i_map:
                raise ValueError(f"Protein '{p}' not in idx.p2i (interaction network index).")
            p_idxs[i] = p2i_map[p]

        # Map times
        t_idxs = _map_times(df["time"].values)

        # Extract observations + weights
        obs = np.ascontiguousarray(df["fc"].values, dtype=np.float64)
        if "w" in df.columns:
            ws = np.ascontiguousarray(df["w"].values, dtype=np.float64)
        else:
            ws = np.ones(len(df), dtype=np.float64)

        return (np.ascontiguousarray(p_idxs, dtype=np.int32),
                np.ascontiguousarray(t_idxs, dtype=np.int32),
                obs,
                ws)

    # rows with a State: pattern -> its number (the order of first appearance), and each phospho row's (-1: none)
    patterns: dict = {}
    kinds: list = []
    # per row with a State: its text, and its [[observables.states]] entry (-1: the layer's reference; KNOWN_ISSUES V55)
    texts: list = []
    refs: list = []
    pho_obs = getattr(getattr(idx, "observables", None), "by_layer", {}).get("phospho")

    # --- Phospho data needs site-specific indices ---
    # Build a lookup for every protein: Site Name -> Local Index (0..n_sites-1)
    site_maps = []
    for i in range(idx.N):
        mp = {s: j for j, s in enumerate(idx.sites[i])}
        site_maps.append(mp)

    def get_indices_phospho(df):
        """
        Processes phosphorylation data. Maps (Protein, P-Site) -> (Protein Index, Site Index).
        """
        p_idxs = []
        s_idxs = []
        t_idxs = []
        obs = []
        ws = []
        has_state = "state" in df.columns

        for _, row in df.iterrows():
            p = row["protein"]
            if p not in idx.p2i:
                continue
            pi = idx.p2i[p]

            # Look up the specific site index for this protein
            s = row["psite"]
            if s not in site_maps[pi]:
                continue  # Site exists in data but not in model structure; ignore.

            p_idxs.append(pi)
            s_idxs.append(site_maps[pi][s])

            t = float(row["time"])
            if t not in t_map:
                raise ValueError(f"Time {t} not found in time_grid")
            t_idxs.append(t_map[t])

            obs.append(float(row["fc"]))
            ws.append(float(row["w"]) if "w" in row and pd.notna(row["w"]) else 1.0)
            state = str(row["state"]).strip() if has_state and pd.notna(row["state"]) else ""
            if state:  # a row of one state (data.io State column): the forms of its pattern (model.observables)
                from phoskintime.networkmodel.model.observables import row_pattern

                pat = row_pattern(state, idx.sites[pi], site_maps[pi][s])
                kinds.append(patterns.setdefault(pat, len(patterns)))
                if pho_obs is not None and pho_obs.states:
                    from phoskintime.networkmodel.model.observables import state_entry

                    refs.append(state_entry(pho_obs, pat, idx.sites[pi]))
                else:
                    refs.append(-1)
            else:
                kinds.append(-1)
                refs.append(-1)
            texts.append(state)

        return (
            np.asarray(p_idxs, dtype=np.int32),
            np.asarray(s_idxs, dtype=np.int32),
            np.asarray(t_idxs, dtype=np.int32),
            np.asarray(obs, dtype=np.float64),
            np.asarray(ws, dtype=np.float64),
        )

    def _empty_basic():
        return (np.asarray([], dtype=np.int32), np.asarray([], dtype=np.int32),
                np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64))

    def _empty_phospho():
        return (np.asarray([], dtype=np.int32), np.asarray([], dtype=np.int32),
                np.asarray([], dtype=np.int32), np.asarray([], dtype=np.float64),
                np.asarray([], dtype=np.float64))

    # A layer the model does not observe ([[observables]] without its entry, model.observables) is left out like a
    # layer without data
    observables = getattr(idx, "observables", None)
    if observables is not None:
        df_prot = df_prot if observables.observed("protein") else None
        df_rna = df_rna if observables.observed("mrna") else None
        df_pho = df_pho if observables.observed("phospho") else None

    # Process only available data types. Empty/missing layers remain empty arrays
    # and are skipped by the objective (phoskintime.networkmodel.fit.objective_np) rather than padded with zeros.
    p_prot, t_prot, obs_prot, w_prot = _empty_basic() if df_prot is None or df_prot.empty else get_indices_basic(
        df_prot, idx.p2i)
    p_rna, t_rna, obs_rna, w_rna = _empty_basic() if df_rna is None or df_rna.empty else get_indices_basic(df_rna,
                                                                                                           idx.p2i)
    p_pho, s_pho, t_pho, obs_pho, w_pho = _empty_phospho() if df_pho is None or df_pho.empty else get_indices_phospho(
        df_pho)

    # prot_map: A lookup table for the objective to know where each
    # protein's block starts in the flattened ODE state vector. The global
    # networkmodel state layout is:
    #   MODEL 0/1: [mRNA, unphosphorylated protein, phospho_site_0, ...]
    #   MODEL 2:   [mRNA, combinatorial protein_state_0, ... protein_state_(2^n-1)]
    # The second column is therefore n_sites for MODEL 0/1 and n_states for
    # MODEL 2. n_sites is also exported separately so MODEL 2 phospho rows can
    # aggregate states with the requested site bit set.
    prot_map = np.zeros((idx.N, 2), dtype=np.int32)
    for i in range(idx.N):
        sl = idx.block(i)
        prot_map[i, 0] = sl.start
        prot_map[i, 1] = int(idx.n_states[i]) if idx.forms.by_mask else int(idx.n_sites[i])

    out = {
        "p_prot": p_prot, "t_prot": t_prot, "obs_prot": obs_prot, "w_prot": w_prot,
        "p_rna": p_rna, "t_rna": t_rna, "obs_rna": obs_rna, "w_rna": w_rna,
        "p_pho": p_pho, "s_pho": s_pho, "t_pho": t_pho, "obs_pho": obs_pho, "w_pho": w_pho,
        "prot_map": np.ascontiguousarray(prot_map, dtype=np.int32),
        "n_sites": np.ascontiguousarray(idx.n_sites, dtype=np.int32),
        "state_layout": idx.forms.layout,  # the mechanism file's [forms] (model.forms.LAYOUT)
        "forms": idx.forms,  # model.forms.Forms
        # a generated form table per protein (model.form_table; None for a shipped set)
        "form_tables": list(idx.tables) if getattr(idx, "tables", None) is not None else None,
        # phospho rows with a State (data.io): the pattern number per row (-1: the site's marginal) and the
        # patterns ((site index, (state,)), ...); None without such rows (v0.7.1's arrays)
        "pattern_pho": np.asarray(kinds, dtype=np.int64) if patterns else None,
        "pho_patterns": list(patterns) if patterns else [],
        "observables": getattr(idx, "observables", None),  # model.observables.Observables ([[observables]])
        "fc_floor": fc_floor_of(idx),  # the run setting fc_floor (data.baselines; default FC_FLOOR)
        # [[observables]] scale / offset: their groups' per, and each protein's first site in the global site order
        "observable_groups": dict(getattr(idx, "observable_groups", None) or {}),
        "site_offset": np.ascontiguousarray(getattr(idx, "offset_s", np.zeros(idx.N)), dtype=np.int64),
        "backend_mode": "networkmodel",
        "n_p": len(obs_prot),
        "n_r": len(obs_rna),
        "n_ph": len(obs_pho),
    }
    if patterns:  # the phospho rows' State texts ("" for a marginal row; the build's check, KNOWN_ISSUES V55)
        out["state_pho"] = list(texts)
        if any(r >= 0 for r in refs):  # each row's [[observables.states]] entry (-1: the layer's reference)
            out["state_ref_pho"] = np.asarray(refs, dtype=np.int64)
    fold = getattr(idx, "fold", None) if getattr(idx, "extras", ()) else None
    if fold is not None:  # the species templates' states (model.templates): what the observables add from them
        out["fold"] = fold
    return out
