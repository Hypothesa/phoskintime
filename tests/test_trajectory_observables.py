"""model_trajectories.csv (sim.trajectory.measure_trajectory) reads the [[observables]] (KNOWN_ISSUES V51) and gives
v0.7.1's numbers bit for bit: ``_v071_measure_trajectory`` below is v0.7.1's function, verbatim."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model.forms import Forms
from phoskintime.networkmodel.model.observables import Observables


def _v071_measure_trajectory(Y, idx, times, t_points_p, t_points_r, t_points_pho, baseline_times=None):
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


@pytest.mark.parametrize("sets", ["singletons", "prefixes", "subsets"])
def test_measure_trajectory_is_v071_bit_for_bit(sets):
    from phoskintime.networkmodel.sim.trajectory import measure_trajectory

    forms = Forms.of(sets)
    sites = [["S1", "S2", "S3"], [], ["T1"], ["Y1", "Y2", "Y3", "Y4", "Y5"]]
    n_sites = np.array([len(s) for s in sites])
    sizes = [forms.block_size(n) for n in n_sites]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    idx = SimpleNamespace(proteins=["A", "B", "C", "D"], offset_y=offsets, n_sites=n_sites,
                          n_states=np.array([forms.n_forms(n) for n in n_sites]), sites=sites, forms=forms,
                          observables=Observables.default())
    times = np.array([0.0, 1.0, 4.0, 8.0, 16.0, 30.0])
    Y = np.random.default_rng(len(sets)).lognormal(size=(len(times), int(sum(sizes))))
    bt = {"protein": 0.0, "rna": 4.0, "phospho": 1.0}
    new = measure_trajectory(Y, idx, times, times, times, times, baseline_times=bt)
    old = _v071_measure_trajectory(Y, idx, times, times, times, times, baseline_times=bt)
    for a, b in zip(new, old):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
