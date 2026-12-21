#! /usr/bin/env python3

"""Write a run's fitted outputs: trajectories, parameter tables, rate exports, diagnostic plots and residuals.

Main entry points: `export_results` (model_trajectories.csv and the model_parameters_*.csv tables),
`annotate_parameter_tables`, `export_S_rates` / `plot_s_rates_report`, `export_kinase_activities`,
`export_dense_diagnostics`, `export_residuals` and `plot_goodness_of_fit`. Depends on
`phoskintime.networkmodel.run.config`,
`phoskintime.networkmodel.model.params` and `phoskintime.networkmodel.sim.trajectory`.

See Also:
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, animation
import matplotlib.colors as mcolors
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from scipy.stats import linregress

from phoskintime.networkmodel.exchange.sbml import sid
from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL, RESULTS_DIR
from phoskintime.networkmodel.sim.trajectory import simulate_and_measure
from phoskintime.config.logconf import setup_logger

logger = setup_logger(log_dir=RESULTS_DIR)



def _kinase_gain(sys) -> np.ndarray:
    """The fitted gain of each kinase's drive: the group tagged ``kinase_gain`` (c_k in the presets; named
    parameters) or the one ``[[inputs]] kinase_drive gain`` names (model.inputs.gain_group), 1 for a model without
    one."""
    from phoskintime.networkmodel.model.inputs import InputError, gain_group
    from phoskintime.networkmodel.model.parameter_table import table_of

    mech = getattr(sys, "mechanism", None)
    try:
        g = gain_group(mech, table_of(sys)) if mech is not None else None
    except InputError:
        g = None
    if mech is None:
        hits = table_of(sys).tagged("kinase_gain")
        g = hits[0] if len(hits) == 1 else None
    if g is None or getattr(sys, g.id, None) is None:
        return np.ones(len(sys.idx.kinases), dtype=float)
    return np.asarray(getattr(sys, g.id), dtype=float)

def _standardize_merged_fc(df, obs_suffix="_obs", pred_suffix="_pred"):
    """Rename the observed and predicted fold-change columns of a merged frame to ``fc_obs`` and ``fc_pred``.

    Raises:
        KeyError: The columns cannot be inferred.
    """
    if {"fc_obs", "fc_pred"}.issubset(df.columns):
        return df

    candidates = ["fc", "pred_fc", "obs_fc", "meas_fc"]

    obs_col = None
    pred_col = None
    for base in candidates:
        c_obs = f"{base}{obs_suffix}"
        c_pred = f"{base}{pred_suffix}"
        if c_obs in df.columns and c_pred in df.columns:
            obs_col, pred_col = c_obs, c_pred
            break

    if obs_col is None and pred_col is None:
        if "fc" in df.columns and "pred_fc" in df.columns:
            obs_col, pred_col = "fc", "pred_fc"
        elif "fc_obs" in df.columns and "pred_fc" in df.columns:
            obs_col, pred_col = "fc_obs", "pred_fc"
        elif "fc" in df.columns and "fc_pred" in df.columns:
            obs_col, pred_col = "fc", "fc_pred"

    if obs_col is None or pred_col is None:
        raise KeyError(
            f"Could not infer observed/predicted FC columns. "
            f"Columns seen: {list(df.columns)}"
        )

    return df.rename(columns={obs_col: "fc_obs", pred_col: "fc_pred"})


def plot_goodness_of_fit(df_prot_obs, df_prot_pred,
                         df_rna_obs, df_rna_pred,
                         df_phos_obs, df_phos_pred,
                         output_dir, file_prefix=""):
    """Plot observed versus predicted fold changes.

    Writes ``<file_prefix>goodness_of_fit.png`` (all modalities) and ``<file_prefix>goodness_of_fit_<Type>.png`` per
    modality (Protein, RNA, Phosphorylation) to ``output_dir``, with R², RMSE and 95 %/99 % bands from a robust
    (MAD-based) residual sd.

    Args:
        df_prot_obs (pd.DataFrame): Observed protein data (``protein``, ``time``, fc column).
        df_prot_pred (pd.DataFrame): Predicted protein data.
        df_rna_obs (pd.DataFrame): Observed RNA data.
        df_rna_pred (pd.DataFrame): Predicted RNA data.
        df_phos_obs (pd.DataFrame): Observed phospho data (with ``psite``).
        df_phos_pred (pd.DataFrame): Predicted phospho data.
        output_dir (str): Output folder.
        file_prefix (str): Prefix of the file names.
    """

    def _robust_sigma(residuals: np.ndarray) -> float:
        """
        Calculates robust standard deviation of residuals.

        Args:
            residuals: Array of residuals (predicted - observed).

        Returns:
            Robust standard deviation estimate.
        """
        r = np.asarray(residuals, dtype=float)
        r = r[np.isfinite(r)]
        if r.size < 10:
            s = float(np.std(r))
            return s if s > 0 else 1e-12
        med = np.median(r)
        mad = np.median(np.abs(r - med))
        s = 1.4826 * mad
        if s <= 0:
            s = float(np.std(r))
        return float(s if s > 0 else 1e-12)

    def _annotate_unique(ax, df, xcol, ycol, label_col, *, max_labels=30):
        # most extreme first
        df = df.copy()
        df["abs_resid"] = np.abs(df[ycol] - df[xcol])
        df = df.sort_values("abs_resid", ascending=False)

        seen = set()
        n = 0
        for _, r in df.iterrows():
            lab = str(r[label_col])
            if lab in seen:
                continue
            seen.add(lab)

            ax.annotate(
                lab,
                (float(r[xcol]), float(r[ycol])),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8,
                color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="gray", alpha=0.8),
            )
            n += 1
            if n >= max_labels:
                break

    def _plot_one(df, title_suffix: str, out_name: str):
        # style
        sns.set_style("whitegrid")
        fig, ax = plt.subplots(figsize=(10, 9))

        # same palette/markers
        category_styles = {
            "Protein": {"color": "#2E86AB", "marker": "o", "label": "Protein"},
            "RNA": {"color": "#A23B72", "marker": "s", "label": "RNA"},
            "Phosphorylation": {"color": "#F18F01", "marker": "^", "label": "Phosphorylation"}
        }

        # scatter by category (within df)
        for cat_type, style in category_styles.items():
            cat_data = df[df["Type"] == cat_type]
            if not cat_data.empty:
                ax.scatter(
                    cat_data["fc_obs"],
                    cat_data["fc_pred"],
                    c=style["color"],
                    marker=style["marker"],
                    s=50,
                    alpha=0.6,
                    edgecolors="black",
                    linewidths=0.5,
                    label=style["label"],
                    rasterized=True
                )

        # identity bounds
        all_vals = np.concatenate([df["fc_obs"].values, df["fc_pred"].values])
        xmin, xmax = np.min(all_vals), np.max(all_vals)
        ax.plot([xmin, xmax], [xmin, xmax], "k--", alpha=0.5, linewidth=1.5, zorder=0, label="Identity")

        # CI bands around identity (robust)
        resid = (df["fc_pred"] - df["fc_obs"]).to_numpy(dtype=float)
        sigma = _robust_sigma(resid)

        z95 = 1.959963984540054
        z99 = 2.5758293035489004
        d95 = z95 * sigma
        d99 = z99 * sigma

        ax.plot([xmin, xmax], [xmin + d95, xmax + d95], color="gray", linestyle="--", lw=1.2, alpha=0.8,
                label="95% band")
        ax.plot([xmin, xmax], [xmin - d95, xmax - d95], color="gray", linestyle="--", lw=1.2, alpha=0.8)

        ax.plot([xmin, xmax], [xmin + d99, xmax + d99], color="gray", linestyle=":", lw=1.2, alpha=0.8,
                label="99% band")
        ax.plot([xmin, xmax], [xmin - d99, xmax - d99], color="gray", linestyle=":", lw=1.2, alpha=0.8)

        # metrics (identity RMSE + R2 of regression)
        x = df["fc_obs"].values
        y = df["fc_pred"].values
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
        r2 = r_value ** 2
        rmse = float(np.sqrt(np.mean((y - x) ** 2)))

        ax.text(
            0.05, 0.95,
            f"{title_suffix}:\n$R^2 = {r2:.3f}$\n$RMSE = {rmse:.3f}$\n$\\sigma_\\Delta={sigma:.3g}$",
            transform=ax.transAxes,
            va="top",
            fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray", linewidth=1)
        )

        # flag near/out 95% band and label (no circles)
        border_frac = 0.10
        near_lo = (1.0 - border_frac) * d95

        abs_resid = np.abs(resid)

        flag_out = abs_resid >= d95
        flag_near = (abs_resid >= near_lo) & (abs_resid < d95)

        # build label column (phospho includes psite)
        if "psite" in df.columns:
            df = df.copy()
            df["point_label"] = np.where(
                df["Type"] == "Phosphorylation",
                df["protein"].astype(str) + "|" + df["psite"].astype(str),
                df["protein"].astype(str)
            )
        else:
            df = df.copy()
            df["point_label"] = df["protein"].astype(str)

        df_out = df.loc[flag_out]
        df_near = df.loc[flag_near]

        _annotate_unique(ax, df_out, "fc_obs", "fc_pred", "point_label", max_labels=25)
        _annotate_unique(ax, df_near, "fc_obs", "fc_pred", "point_label", max_labels=15)

        ax.set_xlabel("Observed FC", fontsize=12, fontweight="bold")
        ax.set_ylabel("Predicted FC", fontsize=12, fontweight="bold")
        ax.set_title(f"Goodness of Fit: Global ODE Model{title_suffix}", fontsize=14, fontweight="bold", pad=15)

        ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="gray")
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.set_aspect("equal", adjustable="box")

        fig.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, out_name)
        plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        logger.info(f"[Output] Saved Goodness of Fit plot to: {out_path}")

    # ------------------------------------------------------------
    # 1) Build merged data (unchanged)
    # ------------------------------------------------------------
    mp = df_prot_obs.merge(df_prot_pred, on=["protein", "time"], suffixes=("_obs", "_pred"))
    mr = df_rna_obs.merge(df_rna_pred, on=["protein", "time"], suffixes=("_obs", "_pred"))
    mph = df_phos_obs.merge(df_phos_pred, on=["protein", "psite", "time"], suffixes=("_obs", "_pred"))

    mp = _standardize_merged_fc(mp)
    mr = _standardize_merged_fc(mr)
    mph = _standardize_merged_fc(mph)

    mp["Type"] = "Protein"
    mr["Type"] = "RNA"
    mph["Type"] = "Phosphorylation"

    combined = pd.concat([mp, mr, mph], ignore_index=True).dropna(subset=["fc_obs", "fc_pred"])

    # ------------------------------------------------------------
    # 2) Full combined plot
    # ------------------------------------------------------------
    _plot_one(
        combined,
        title_suffix=" (Overall)",
        out_name=f"{file_prefix}goodness_of_fit.png"
    )

    # ------------------------------------------------------------
    # 3) Per-modality plots
    # ------------------------------------------------------------
    for typ in ["Protein", "RNA", "Phosphorylation"]:
        sub = combined[combined["Type"] == typ].copy()
        if sub.empty:
            continue
        _plot_one(
            sub,
            title_suffix=f" ({typ})",
            out_name=f"{file_prefix}goodness_of_fit_{typ}.png"
        )


def annotate_parameter_tables(output_dir, param_status, sites_by_protein=None):
    """Add the parameter status (N22, P3 decision 5) to the exported parameter tables and write parameter_status.csv.

    model_parameters_genes.csv / _genes_psites.csv gain "Not_point_estimates" ("column: label; ..." for every value
    of that row that is not a point estimate, i.e. not "estimate (two-sided)" by a profile; empty otherwise);
    _genes_psites.csv also "Dp_status"; model_parameters_kinases.csv gains "Status" and "Is_estimate". Labels come
    from phoskintime.networkmodel.utils.parameter_status. sites_by_protein: {protein: list of sites} (idx order); without it,
    Dp_i names are matched by the prefix ``"Dp_i[<protein>_"``, which is ambiguous when one protein name is a prefix of
    another (P3 review D-5).

    Args:
        output_dir (str): Run output folder (tables that do not exist are skipped).
        param_status (pd.DataFrame): Parameter status (``parameter``, ``label``, optional ``is_estimate``).
        sites_by_protein (dict | None): Protein -> sites.
    """
    st = param_status.set_index("parameter")
    st.reset_index().to_csv(os.path.join(output_dir, "parameter_status.csv"), index=False)
    label = st["label"].to_dict()
    est = st["is_estimate"].astype(bool).to_dict() if "is_estimate" in st else {}
    col_group = {"Synthesis_A": "A_i", "mRNA_Degradation_B": "B_i", "Translation_C": "C_i",
                 "Protein_Degradation_D": "D_i", "De-Phosphorylation_E": "E_i"}

    def _row_flags(prot, columns, extra=()):
        out = []
        for col in columns:
            g = col_group.get(col)
            if g is None:
                continue
            lab = label.get(f"{g}[{prot}]")
            if lab is not None and not est.get(f"{g}[{prot}]", False):
                out.append(f"{col}: {lab}")
        if "Global_TF_Scale" in columns and "tf_scale" in label and not est.get("tf_scale", False):
            out.append(f"Global_TF_Scale: {label['tf_scale']}")
        out.extend(extra)
        return "; ".join(out)

    path = os.path.join(output_dir, "model_parameters_genes.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        flags = []
        for prot in df["Protein_Gene"]:
            if sites_by_protein is not None:
                own = {f"Dp_i[{prot}_{s}]" for s in sites_by_protein.get(prot, [])}
            else:
                own = {n for n in label if n.startswith(f"Dp_i[{prot}_")}
            dps = [f"{n}: {lab}" for n, lab in label.items() if n in own and not est.get(n, False)]
            flags.append(_row_flags(prot, df.columns, dps))
        df["Not_point_estimates"] = flags
        df.to_csv(path, index=False)
    path = os.path.join(output_dir, "model_parameters_genes_psites.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["Dp_status"] = [label.get(f"Dp_i[{p}_{s}]", "") if isinstance(s, str) else ""
                           for p, s in zip(df["Protein_Gene"], df["psite"])]
        df["Not_point_estimates"] = [_row_flags(p, df.columns) for p in df["Protein_Gene"]]
        df.to_csv(path, index=False)
    path = os.path.join(output_dir, "model_parameters_kinases.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["Status"] = [label.get(f"c_k[{k}]", "") for k in df["Kinase"]]
        df["Is_estimate"] = [bool(est.get(f"c_k[{k}]", False)) for k in df["Kinase"]]  # review m6
        df.to_csv(path, index=False)


def trajectory_table(df_prot_obs, df_rna_obs, df_phos_obs, df_pred_p, df_pred_r, df_pred_ph, state_series=None):
    """The rows of model_trajectories.csv (``export_results``): observed and predicted fold changes, outer-joined per
    type, sorted by type, protein, psite and time; the State series (``state_series``, when it has rows) follow with
    their ``state_pattern``."""
    def _merge_traj(obs_df, pred_df, on_cols, traj_type):
        obs = obs_df.rename(columns={"fc": "fc_obs"}).copy()
        pred = pred_df.rename(columns={"pred_fc": "fc_pred"}).copy()
        merged = obs.merge(pred, on=on_cols, how="outer")
        merged["type"] = traj_type
        if "psite" not in merged.columns:
            merged["psite"] = np.nan
        return merged

    merged_p = _merge_traj(df_prot_obs, df_pred_p, on_cols=["protein", "time"], traj_type="Protein")
    merged_r = _merge_traj(df_rna_obs, df_pred_r, on_cols=["protein", "time"], traj_type="RNA")
    merged_ph = _merge_traj(df_phos_obs, df_pred_ph, on_cols=["protein", "psite", "time"], traj_type="Phosphorylation")

    full_traj = pd.concat([merged_p, merged_r, merged_ph], ignore_index=True)
    full_traj = full_traj[["type", "protein", "psite", "time", "fc_obs", "fc_pred"]]
    full_traj = full_traj.sort_values(["type", "protein", "psite", "time"])
    if state_series is not None and len(state_series):  # bundle schema 1.4: the State series, after the marginals
        st = state_series.assign(type="Phosphorylation").sort_values(["protein", "psite", "state_pattern", "time"])
        full_traj = pd.concat([full_traj.assign(state_pattern=np.nan),
                               st[["type", "protein", "psite", "time", "fc_obs", "fc_pred", "state_pattern"]]],
                              ignore_index=True)
    return full_traj


def export_results(
        sys,
        idx,
        df_prot_obs,
        df_rna_obs,
        df_phos_obs,
        df_pred_p,
        df_pred_r,
        df_pred_ph,
        output_dir,
        param_status=None,
        state_series=None,
        trajectories=None,
):
    """Export fitted trajectories and the parameter tables.

    Writes to ``output_dir``: model_trajectories.csv (observed and predicted fold changes, outer-joined per type),
    model_parameters_genes.csv, model_parameters_genes_psites.csv and model_parameters_kinases.csv (from the
    parameters set on ``sys``); with ``param_status`` the tables are annotated (`annotate_parameter_tables`).

    Args:
        sys (System): The fitted model System.
        idx (Index): Network index.
        df_prot_obs (pd.DataFrame): Observed protein data.
        df_rna_obs (pd.DataFrame): Observed RNA data.
        df_phos_obs (pd.DataFrame): Observed phospho data.
        df_pred_p (pd.DataFrame): Predicted protein data (``pred_fc``).
        df_pred_r (pd.DataFrame): Predicted RNA data.
        df_pred_ph (pd.DataFrame): Predicted phospho data.
        output_dir (str): Output folder (created).
        param_status (pd.DataFrame | None): Parameter status for the annotation.
        state_series (pd.DataFrame | None): The State series (``sim.trajectory.measure_state_series``: rows of the
            MS input with a State, each predicted from the forms of its pattern). When it has rows they follow the
            marginal rows in model_trajectories.csv as type Phosphorylation with their ``state_pattern`` (a column
            that is empty for every other row); otherwise the file is as before, without that column.
        trajectories (pd.DataFrame | None): The rows of model_trajectories.csv, written as given instead of being
            built from the observed and predicted tables (a run over several conditions: one block per condition
            with its ``condition`` column, ``run.conditions_run``). None (the default) builds them as before.
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info("[Output] Exporting Trajectories...")
    if trajectories is None:
        full_traj = trajectory_table(df_prot_obs, df_rna_obs, df_phos_obs, df_pred_p, df_pred_r, df_pred_ph,
                                     state_series=state_series)
    else:
        full_traj = trajectories

    full_traj.to_csv(os.path.join(output_dir, "model_trajectories.csv"), index=False)

    logger.info("[Output] Exporting Parameters...")

    # --- Gene/protein-level parameters (one row per protein) ---
    N = len(idx.proteins)
    n_sites_total = int(np.sum(np.asarray(idx.n_sites, dtype=int)))

    def _group(gid, size):
        """A group of the System as an array (named parameters: a group the model lacks is NaN in these tables)."""
        v = getattr(sys, gid, None)
        if v is None or gid not in getattr(sys, "parameter_groups", (gid,)):
            return np.full(size, np.nan, dtype=float) if size else float("nan")
        if size == 0 and np.ndim(v) > 0:  # a per-entity group without entities (no kinase: c_k is empty)
            return np.asarray(v, dtype=float)
        return float(v) if size == 0 else np.asarray(v, dtype=float)

    A, B, C, D, E = (_group(g, N) for g in ("A_i", "B_i", "C_i", "D_i", "E_i"))
    Dp, ck, tf_scale = _group("Dp_i", n_sites_total), _group("c_k", len(idx.kinases)), _group("tf_scale", 0)

    dp_mean = np.full(N, np.nan, dtype=float)
    dp_min = np.full(N, np.nan, dtype=float)
    dp_max = np.full(N, np.nan, dtype=float)

    for i in range(N):
        ns = int(idx.n_sites[i])
        if ns > 0:
            s0 = int(idx.offset_s[i])
            dps = np.asarray(Dp[s0:s0 + ns], dtype=float)  # per-site Dp for this protein
            dp_mean[i] = float(np.mean(dps))
            dp_min[i] = float(np.min(dps))
            dp_max[i] = float(np.max(dps))

    df_params_genes = pd.DataFrame(
        {
            "Protein_Gene": idx.proteins,
            "Synthesis_A": A,
            "mRNA_Degradation_B": B,
            "Translation_C": C,
            "Protein_Degradation_D": D,
            "Phospho_Degradation_Dp_mean": dp_mean,
            "Phospho_Degradation_Dp_min": dp_min,
            "Phospho_Degradation_Dp_max": dp_max,
            "De-Phosphorylation_E": E,
            "Global_TF_Scale": np.full(N, tf_scale, dtype=float),
        }
    )

    df_params_genes.to_csv(os.path.join(output_dir, "model_parameters_genes.csv"), index=False)

    # --- Gene/protein x psite parameters (long format) ---
    # psites come from observed phos dataframe (can switch to df_pred_ph if preferred)
    psites_by_protein = (
        df_phos_obs[["protein", "psite"]]
        .dropna()
        .drop_duplicates()
        .groupby("protein")["psite"]
        .apply(lambda s: sorted(s.unique()))
        .to_dict()
    )

    rows = []
    for i, prot in enumerate(idx.proteins):
        ns = int(idx.n_sites[i])
        s0 = int(idx.offset_s[i])

        if ns == 0:
            # no sites -> one row with NaNs for site-specific values
            rows.append(
                {
                    "Protein_Gene": prot,
                    "psite": np.nan,
                    "Synthesis_A": A[i],
                    "mRNA_Degradation_B": B[i],
                    "Translation_C": C[i],
                    "Protein_Degradation_D": D[i],
                    "Phospho_Degradation_Dp": np.nan,
                    "De-Phosphorylation_E": E[i],
                    "Global_TF_Scale": tf_scale,
                }
            )
            continue

        # map psite -> local index j
        site_to_j = {ps: j for j, ps in enumerate(idx.sites[i])}

        psite_list = psites_by_protein.get(prot, [])
        for psite in psite_list:
            j = site_to_j.get(psite, None)
            dp_val = float(Dp[s0 + j]) if j is not None else np.nan

            rows.append(
                {
                    "Protein_Gene": prot,
                    "psite": psite,
                    "Synthesis_A": A[i],
                    "mRNA_Degradation_B": B[i],
                    "Translation_C": C[i],
                    "Protein_Degradation_D": D[i],
                    "Phospho_Degradation_Dp": dp_val,
                    "De-Phosphorylation_E": E[i],
                    "Global_TF_Scale": tf_scale,
                }
            )

    df_params_genes_psites = pd.DataFrame(rows)
    df_params_genes_psites.to_csv(
        os.path.join(output_dir, "model_parameters_genes_psites.csv"),
        index=False,
    )

    # --- Kinase parameters ---
    df_kin_params = pd.DataFrame(
        {
            "Kinase": idx.kinases,
            "Activity_Scale_ck": ck,
        }
    )
    df_kin_params.to_csv(os.path.join(output_dir, "model_parameters_kinases.csv"), index=False)

    if param_status is not None:
        annotate_parameter_tables(output_dir, param_status,  # N22 decision 5
                                  {p: list(s) for p, s in zip(idx.proteins, idx.sites)})

    logger.info(f"[Output] Exports saved to {output_dir}")


def export_assignments(sys, ids, times) -> np.ndarray:
    """Values of assignment rules of the System's SBML model at ``times``, as roadrunner computes them.

    The rules are the model's own (a kinase drive ``K_<k>``, a site drive ``S_<gene>_<site>``, a TF input, a synthesis
    rate): one solve from the System's initial state with the System's current parameters, reporting ``ids``. Correct
    between knots and for any formula the model has, unlike an interpolation of precomputed values.

    Args:
        sys (System): The System (its current parameters are used).
        ids (list[str]): Assignment-rule ids of the SBML model.
        times (array-like): Increasing times; the first is the start of the solve.

    Returns:
        np.ndarray: (len(times), len(ids)) float64.
    """
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    times = np.asarray(times, dtype=float)
    if not ids:
        return np.empty((times.size, 0))
    m = model_of(sys)
    rr = m.rr
    m.start(sys, float(times[0]), np.asarray(sys.y0(), dtype=float))
    rr.integrator.relative_tolerance = float(ODE_REL_TOL)
    rr.integrator.absolute_tolerance = float(ODE_ABS_TOL)
    rr.integrator.maximum_num_steps = int(ODE_MAX_STEPS)
    rr.timeCourseSelections = ["time"] + list(ids)
    if times.size == 1:
        return np.array([[float(rr[i]) for i in ids]])
    res = np.asarray(rr.simulate(times=[float(x) for x in times]), dtype=np.float64)
    return res[:, 1:]


def assignment_ids(idx, aid: str, per: str) -> list[str]:
    """The SBML ids of the assignment ``aid`` (model.assignments) in the index's order: per site
    ``<aid>_<gene>_<site>`` (W's row order), per protein ``<aid>_<gene>``, per kinase ``<aid>_<kinase>`` (K: the
    activity ``Kt_<kinase>``), global ``<aid>``."""
    if per == "site":
        return [sid(aid, p, str(s)) for i, p in enumerate(idx.proteins) for s in idx.sites[i]]
    if per == "protein":
        return [sid(aid, p) for p in idx.proteins]
    if per == "kinase":
        return [sid("Kt" if aid == "K" else aid, k) for k in idx.kinases]
    return [aid]


def exported_assignments(sys) -> list:
    """The System's mechanism file's assignments with ``export = true`` (model.assignments; v0.7.1's: S, synth)."""
    from phoskintime.networkmodel.model.assignments import DEFAULT

    return [a for a in (getattr(getattr(sys, "mechanism", None), "assignments", None) or DEFAULT) if a.export]


def export_S_rates(sys, idx, output_dir, filename="S_rates_picked.csv", long=True):
    """Export the phosphorylation rates S per site at the kinase knot times.

    S at every knot as the run's SBML model computes it, the mechanism file's ``[[assignments]]`` S (v0.7.1's:
    W · K with K = c_k times the drive): the rules ``S_<gene>_<site>`` read by roadrunner (`export_assignments`),
    rows in the site order of W.

    Args:
        sys (System): The model System.
        idx (Index): Network index.
        output_dir (str): Output folder (created).
        filename (str): CSV file name.
        long (bool): Long table (protein, psite, time, S) instead of one column ``S_t<time>`` per time.

    Returns:
        pd.DataFrame: The written table.

    Raises:
        RuntimeError: A site of ``idx`` has no site drive in the System's SBML model.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ---- S per site at the kinase knots: the SBML model's own assignment rules, read by roadrunner ----
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    times = np.asarray(sys.kin_grid, dtype=float)
    ids = assignment_ids(idx, "S", "site")
    known = set(model_of(sys).rr.model.getGlobalParameterIds()) | set(model_of(sys).rr.model.getFloatingSpeciesIds())
    missing = [i for i in ids if i not in known]
    if missing:
        raise RuntimeError(f"The SBML model has no site drive for {len(missing)} sites of the index ({missing[:5]}): "
                           "the index does not belong to this System.")
    S_mat = export_assignments(sys, ids, times).T  # (total_sites, n_knots)

    # ---- build (protein, psite) mapping in the exact row order of W / S_mat ----
    proteins = []
    psites = []
    for i, p in enumerate(idx.proteins):
        for s in idx.sites[i]:
            proteins.append(p)
            psites.append(s)

    if long:
        # long format: repeat each site across all time bins
        n_sites, n_bins = S_mat.shape
        df = pd.DataFrame({
            "protein": np.repeat(np.array(proteins, dtype=object), n_bins),
            "psite": np.repeat(np.array(psites, dtype=object), n_bins),
            "time": np.tile(times, n_sites),
            "S": S_mat.reshape(-1),
        })
    else:
        # wide format: one row per site, one column per time
        cols = [f"S_t{t:g}" for t in times]
        df = pd.DataFrame(S_mat, columns=cols)
        df.insert(0, "psite", psites)
        df.insert(0, "protein", proteins)

    out_path = os.path.join(output_dir, filename)
    df.to_csv(out_path, index=False)
    logger.info(f"[Output] Saved S rates to: {out_path}")
    return df


def plot_s_rates_report(
        csv_path: str | Path,
        out_pdf: str | Path = "S_rates_report.pdf",
        *,
        time_col: str = "time",
        value_col: str = "S",
        protein_col: str = "protein",
        psite_col: str = "psite",
        log_x: bool = True,
        # keep plots readable for many sites
        top_k_sites_per_protein: int | None = 24,  # rank by AUC and keep only top K per protein in "small multiples"
        max_sites_per_page: int = 12,  # small-multiples pagination
        ncols: int = 3,  # small-multiples grid columns
        normalize_per_site: bool = False,  # if True: plot S/Smax to compare kinetics
        heatmap_per_protein: bool = True,
        heatmap_cap_sites: int = 80,  # cap number of rows in a heatmap (rank by AUC)
        agg_duplicates: str = "mean",  # if repeated (protein,psite,time)
        dpi: int = 300,
) -> Path:
    """Write a PDF report of the phosphorylation rates from a CSV written by `export_S_rates` (long format).

    Pages: the top sites by AUC, then per protein small multiples of its sites (ranked by AUC) and, optionally, a
    heatmap.

    Args:
        csv_path (str | Path): The rates CSV.
        out_pdf (str | Path): Output PDF.
        time_col (str): Time column.
        value_col (str): Rate column.
        protein_col (str): Protein column.
        psite_col (str): Site column.
        log_x (bool): Log time axis.
        top_k_sites_per_protein (int | None): Sites per protein in the small multiples.
        max_sites_per_page (int): Small multiples per page.
        ncols (int): Grid columns.
        normalize_per_site (bool): Plot S / max(S).
        heatmap_per_protein (bool): Add a heatmap page per protein.
        heatmap_cap_sites (int): Maximum heatmap rows.
        agg_duplicates (str): Aggregation of repeated (protein, psite, time) rows.
        dpi (int): Resolution.

    Returns:
        Path: The PDF.

    Raises:
        ValueError: Required columns are missing.
    """
    csv_path = Path(csv_path)
    out_pdf = Path(out_pdf)

    df = pd.read_csv(csv_path)

    need = {protein_col, psite_col, time_col, value_col}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns {missing}. Got: {list(df.columns)}")

    # coerce + clean
    df = df[[protein_col, psite_col, time_col, value_col]].copy()
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[protein_col, psite_col, time_col, value_col])

    # aggregate duplicates (same protein, site, time)
    if agg_duplicates:
        df = (
            df.groupby([protein_col, psite_col, time_col], as_index=False)[value_col]
            .agg(agg_duplicates)
        )

    # sort
    df = df.sort_values([protein_col, psite_col, time_col])

    # compute AUC per (protein, psite) to rank sites
    def _auc(g: pd.DataFrame) -> float:
        t = g[time_col].to_numpy(dtype=float)
        y = g[value_col].to_numpy(dtype=float)
        if t.size < 2:
            return float(y[0]) if y.size else 0.0
        # trapezoid assumes t sorted
        return float(np.trapezoid(y, t))

    auc_df = (
        df.groupby([protein_col, psite_col], as_index=False)
        .apply(_auc)
        .reset_index()
    )
    # pandas groupby.apply output can be awkward depending on version
    if "level_0" in auc_df.columns and 0 in auc_df.columns:
        auc_df = auc_df.rename(columns={"level_0": protein_col, "level_1": psite_col, 0: "AUC"})
    elif 0 in auc_df.columns:
        auc_df = auc_df.rename(columns={0: "AUC"})
    elif "AUC" not in auc_df.columns:
        # fallback: rebuild robustly
        rows = []
        for (p, s), g in df.groupby([protein_col, psite_col]):
            rows.append((p, s, _auc(g)))
        auc_df = pd.DataFrame(rows, columns=[protein_col, psite_col, "AUC"])

    auc_df["AUC"] = pd.to_numeric(auc_df["AUC"], errors="coerce").fillna(0.0)
    auc_df = auc_df.sort_values(["AUC"], ascending=False)

    # early vs late means for global scatter
    tmin = float(df[time_col].min())
    tmax = float(df[time_col].max())
    # choose early/late cutoffs that match your grids
    early_cut = 2.0
    late_cut = 120.0

    early = (
        df[df[time_col] <= early_cut]
        .groupby([protein_col, psite_col])[value_col]
        .mean()
        .rename("early_S")
    )
    late = (
        df[df[time_col] >= late_cut]
        .groupby([protein_col, psite_col])[value_col]
        .mean()
        .rename("late_S")
    )
    el = pd.concat([early, late], axis=1).dropna().reset_index()

    # ---------- plotting helpers ----------
    def _apply_xscale(ax):
        if log_x:
            # avoid log(0): shift zeros to smallest positive tick if needed
            ax.set_xscale("symlog" if (df[time_col] == 0).any() else "log")

    def _small_multiples_for_protein(pdf: PdfPages, prot: str, sub: pd.DataFrame):
        # rank this protein's sites by AUC
        sub_auc = auc_df[auc_df[protein_col] == prot].sort_values("AUC", ascending=False)
        sites_ranked = sub_auc[psite_col].tolist()
        if top_k_sites_per_protein is not None:
            sites_ranked = sites_ranked[: int(top_k_sites_per_protein)]

        # paginate
        pages = max(1, math.ceil(len(sites_ranked) / max_sites_per_page))
        for page in range(pages):
            chunk = sites_ranked[page * max_sites_per_page: (page + 1) * max_sites_per_page]
            if not chunk:
                continue

            n = len(chunk)
            nrows = math.ceil(n / ncols)

            fig, axes = plt.subplots(
                nrows=nrows, ncols=ncols,
                figsize=(3.8 * ncols, 2.7 * nrows),
                squeeze=False
            )
            axes = axes.ravel()

            for ax_i, site in enumerate(chunk):
                ax = axes[ax_i]
                g = sub[sub[psite_col] == site]
                t = g[time_col].to_numpy(dtype=float)
                y = g[value_col].to_numpy(dtype=float)

                if normalize_per_site:
                    mx = float(np.max(y)) if y.size else 1.0
                    y = y / (mx if mx > 0 else 1.0)

                ax.plot(t, y, marker="o", linewidth=1.5, markersize=3)
                _apply_xscale(ax)
                ax.set_title(f"{prot}  {site}", fontsize=9)
                ax.grid(True, alpha=0.25)

                if ax_i % ncols == 0:
                    ax.set_ylabel("S" if not normalize_per_site else "S / max(S)")
                ax.set_xlabel("time")

            # turn off unused axes
            for j in range(n, len(axes)):
                axes[j].axis("off")

            fig.suptitle(
                f"{prot} — site time series"
                + (" (normalized)" if normalize_per_site else "")
                + (f" — page {page + 1}/{pages}" if pages > 1 else ""),
                fontsize=12
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig, dpi=dpi)
            plt.close(fig)

    def _heatmap_for_protein(pdf: PdfPages, prot: str, sub: pd.DataFrame):
        # pivot sites x times
        sub_auc = auc_df[auc_df[protein_col] == prot].sort_values("AUC", ascending=False)
        sites_ranked = sub_auc[psite_col].tolist()
        if heatmap_cap_sites is not None:
            sites_ranked = sites_ranked[: int(heatmap_cap_sites)]

        sub2 = sub[sub[psite_col].isin(sites_ranked)]
        piv = sub2.pivot(index=psite_col, columns=time_col, values=value_col)

        # reorder columns by time
        piv = piv.reindex(sorted(piv.columns), axis=1)

        # optionally normalize rows
        mat = piv.to_numpy(dtype=float)
        if normalize_per_site:
            row_max = np.nanmax(mat, axis=1)
            row_max[row_max <= 0] = 1.0
            mat = mat / row_max[:, None]

        fig, ax = plt.subplots(figsize=(10.5, max(3.5, 0.18 * mat.shape[0])))
        im = ax.imshow(mat, aspect="auto", interpolation="nearest")
        ax.set_title(
            f"{prot} — heatmap (top {len(sites_ranked)} sites by AUC)"
            + (" — normalized" if normalize_per_site else ""),
            fontsize=12
        )
        ax.set_ylabel("psite")
        ax.set_xlabel("time")

        # ticks
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels(piv.index.tolist(), fontsize=7)

        xt = piv.columns.to_list()
        ax.set_xticks(np.arange(len(xt)))
        ax.set_xticklabels([str(x) for x in xt], rotation=45, ha="right", fontsize=8)

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("S" if not normalize_per_site else "S / max(S)")

        fig.tight_layout()
        pdf.savefig(fig, dpi=dpi)
        plt.close(fig)

    # ---------- build PDF report ----------
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out_pdf) as pdf:
        # Page 1: AUC top sites (global)
        top_n = min(30, len(auc_df))
        top = auc_df.head(top_n).copy()
        labels = (top[protein_col].astype(str) + " " + top[psite_col].astype(str)).tolist()

        fig, ax = plt.subplots(figsize=(11, 0.35 * top_n + 2.5))
        ax.barh(range(top_n)[::-1], top["AUC"].to_numpy()[::-1])
        ax.set_yticks(range(top_n)[::-1])
        ax.set_yticklabels(labels[::-1], fontsize=8)
        ax.set_xlabel("AUC of S over time")
        ax.set_title(f"Top {top_n} sites by total signaling (AUC)")
        ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()
        pdf.savefig(fig, dpi=dpi)
        plt.close(fig)

        # Page 2: Early vs Late scatter (global)
        if not el.empty:
            fig, ax = plt.subplots(figsize=(7.5, 6.5))
            x = el["early_S"].to_numpy(dtype=float)
            y = el["late_S"].to_numpy(dtype=float)
            ax.scatter(x, y, s=20, alpha=0.7)
            lo = float(min(np.min(x), np.min(y)))
            hi = float(max(np.max(x), np.max(y)))
            ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
            ax.set_xlabel(f"Early mean S (t ≤ {early_cut})")
            ax.set_ylabel(f"Late mean S (t ≥ {late_cut})")
            ax.set_title("Early vs Late signaling per site")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            pdf.savefig(fig, dpi=dpi)
            plt.close(fig)

        # Per-protein pages
        for prot, sub in df.groupby(protein_col, sort=True):
            if heatmap_per_protein:
                _heatmap_for_protein(pdf, prot, sub)
            _small_multiples_for_protein(pdf, prot, sub)

    return out_pdf


def export_dense_diagnostics(sys, idx, output_dir, n_points=1001):
    """Write the kinase drive and all model states on a dense grid (diagnostic only, not used in the loss; N17).

    Kinase drive K(t)·c_k and all model states on a dense grid of ``n_points`` points over the kinase knot range, plus
    the knots themselves, written to ``<output>/diagnostics/`` (dense_kinase_drive.csv, dense_trajectories.csv).

    Args:
        sys (System): The model System.
        idx (Index): Network index.
        output_dir (str): Run output folder.
        n_points (int): Number of evenly spaced points.
    """
    from phoskintime.networkmodel.sim.trajectory import simulate_trajectory

    grid = np.asarray(sys.kin.grid, dtype=float)
    t = np.unique(np.concatenate([np.linspace(grid[0], grid[-1], int(n_points)), grid]))
    out = os.path.join(output_dir, "diagnostics")
    os.makedirs(out, exist_ok=True)
    drive = np.stack([np.asarray(sys.kin.eval(float(ti)), dtype=float) for ti in t], axis=0) * _kinase_gain(sys)
    pd.DataFrame(drive, columns=list(idx.kinases)).assign(time=t)[["time", *idx.kinases]].to_csv(
        os.path.join(out, "dense_kinase_drive.csv"), index=False)
    Y = simulate_trajectory(sys, t)
    from phoskintime.networkmodel.sim.time_resolved import state_names_of

    names = state_names_of(idx) if getattr(idx, "extras", ()) else []
    for i, p in enumerate(idx.proteins if not names else ()):
        st = int(idx.offset_y[i])
        width = (int(idx.offset_y[i + 1]) if i + 1 < idx.N else Y.shape[1]) - st
        names += [f"{p}:R"] + [f"{p}:state{k}" for k in range(width - 1)]
    pd.DataFrame(Y, columns=names).assign(time=t)[["time", *names]].to_csv(
        os.path.join(out, "dense_trajectories.csv"), index=False)
    logger.info("[Output] Saved dense diagnostic grid (%d points; not used in the loss) to %s", t.size, out)


def export_kinase_activities(sys, idx, output_dir, t_max=None, n_points=1001):
    """Export kinase activity trajectories (drive × fitted c_k) and plot the ten with the largest sum.

    The drive is the fit's PCHIP drive (`phoskintime.networkmodel.model.kinase_drive.KinaseDrive`, configured extrapolation) on
    ``n_points`` evenly spaced times from the first knot to ``t_max`` (default the last knot). Writes
    kinase_activities_dynamic.csv and kinase_activities_plot.png.

    Args:
        sys (System): The model System.
        idx (Index): Network index.
        output_dir (str): Output folder.
        t_max (float | None): End time.
        n_points (int): Number of times.
    """
    # The SAME drive as the fit (PCHIP through the knots, held after the last knot; N17), times the fitted c_k,
    # over the whole knot range by default (was: a separate linear interpolation up to 120 min).
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    orig_t = np.asarray(sys.kin.grid, dtype=float)
    t_grid = np.linspace(orig_t[0], orig_t[-1] if t_max is None else float(t_max), int(n_points))
    drive = KinaseDrive(orig_t, sys.kin.Kmat).evaluate_many(t_grid)  # (n_kinases, n_points)
    activities = drive * _kinase_gain(sys)[:, None]

    # Build DataFrame
    df_act = pd.DataFrame(np.array(activities).T, columns=idx.kinases)
    df_act.insert(0, "time", t_grid)

    # Save CSV
    save_path = os.path.join(output_dir, "kinase_activities_dynamic.csv")
    df_act.to_csv(save_path, index=False)
    logger.info(f"[Output] Saved dynamic kinase activities to {save_path}")

    # Plot Top 10 Active Kinases
    plt.figure(figsize=(12, 8))

    # Find kinases with highest integral (Area Under Curve)
    auc = df_act.drop("time", axis=1).sum()
    top_k = auc.nlargest(10).index

    for k in top_k:
        plt.plot(df_act["time"], df_act[k], label=k, linewidth=2)

    plt.title("Top 10 Kinase Activities Over Time (Effective)", fontsize=14)
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Activity (a.u.) = Abundance × c_k", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "kinase_activities_plot.png"), dpi=100)
    plt.close()


def export_residuals(sys, idx, df_prot, df_rna, df_phos, output_dir):
    """Simulate at the observed times and export residuals (predicted − observed).

    Writes residuals_analysis.png (residuals against time with bias and RMSE per modality) and residuals_table.csv.

    Args:
        sys (System): The fitted model System.
        idx (Index): Network index.
        df_prot (pd.DataFrame): Observed protein data.
        df_rna (pd.DataFrame): Observed RNA data.
        df_phos (pd.DataFrame): Observed phospho data.
        output_dir (str): Output folder.
    """
    # 1. Get Predictions on data timepoints
    # We need to extract the exact timepoints from the dataframes
    tp_p = df_prot["time"].unique()
    tp_r = df_rna["time"].unique()
    tp_ph = df_phos["time"].unique()

    dfp, dfr, dfph = simulate_and_measure(sys, idx, tp_p, tp_r, tp_ph)

    data_pairs = [
        ("Protein", df_prot, dfp, ["protein", "time"]),
        ("RNA", df_rna, dfr, ["protein", "time"]),
        ("Phospho", df_phos, dfph, ["protein", "psite", "time"])
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    all_residuals = []

    for ax, (name, df_obs, df_pred, merge_cols) in zip(axes, data_pairs):
        if df_obs.empty or df_pred is None:
            continue

        # Merge Obs and Pred
        merged = pd.merge(df_obs, df_pred, on=merge_cols, suffixes=("_obs", "_pred"))

        # Calculate Residuals
        # res = (Pred - Obs)
        merged["residual"] = merged["pred_fc"] - merged["fc"]

        # Plot Residuals vs Time
        sns.scatterplot(data=merged, x="time", y="residual", ax=ax, alpha=0.5)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_title(f"{name} Residuals")
        ax.set_ylabel("Error (Pred - Obs)")

        # Calculate Bias stats
        bias = merged["residual"].mean()
        rmse = np.sqrt((merged["residual"] ** 2).mean())
        ax.text(0.05, 0.9, f"Bias: {bias:.3f}\nRMSE: {rmse:.3f}", transform=ax.transAxes,
                bbox=dict(facecolor='white', alpha=0.8))

        all_residuals.append(merged)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "residuals_analysis.png"))
    plt.close()

    # Save raw residuals to CSV
    if all_residuals:
        full_res = pd.concat(all_residuals, ignore_index=True)
        full_res.to_csv(os.path.join(output_dir, "residuals_table.csv"), index=False)
        logger.info("[Output] Saved residual analysis.")
