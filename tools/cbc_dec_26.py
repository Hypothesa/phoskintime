#!/usr/bin/env python3
"""The CBC 2026 poster figures for any protein of a finished networkmodel run.

Usage::

    python tools/cbc_dec_26.py --run <run folder> [--proteins NAME ...] [--sites all|NAME ...] [--dense-points N]
        [--output cbc_dec_26] [--figures all|name ...] [--preview-png] [--conf config.toml]     (pixi task: cbc-dec-26)

Settings: ``proteins`` (a list or "all"), ``sites`` ("all" or a list of site names as in the run's tables),
``dense_points`` (points of the PCHIP curves), ``output`` (folder under the run), ``figures`` ("all" or a list of the
names in ``FIGURES``) and ``preview_png``. Their defaults are ``phoskintime.networkmodel.run.sections.CBC_DEC_26`` (the section was
removed from config.toml in v0.7.0); a ``--conf`` file with an ``[analysis.cbc_dec_26]`` section, and then the
command-line options, override them.

Inputs: only the run's own files. Tables are looked up in ``<run>/tables/`` first and then in the run folder itself
(both layouts exist); the steady-state tables in ``<run>/steady_state_summary/``, the multistart table in
``<run>/optimization/``, the posterior in ``<run>/mcmc/<protein>/`` (MCMC) and ``<run>/posterior/`` (Laplace). The
steady-state panel rebuilds the run's problem (``phoskintime.networkmodel.fit.problem.load_problem``) and simulates the System's SBML
model in roadrunner at θ̂ (``phoskintime.networkmodel.sim.simulate_sbml.simulate``) on the grid of
``phoskintime.networkmodel.uncertainty.steady_state_analysis.simulate_until_steady``; the model's configuration is the run's own config file
(``metadata.json`` resolved_config_path), or ``--conf`` when that file is gone.

A figure whose inputs are missing (no ``mcmc/<protein>/`` folder, no multistart table, ...) is skipped; the reason is
logged and recorded in ``<output>/reproduction_manifest.json`` together with the inputs (sha256), the figures written
and the settings used. The posterior bands, phase portraits and flux figures are drawn by
``phoskintime.networkmodel.analysis.posterior_ensemble``, not here.

This module draws only: every number in a figure is read from the run's tables (or, for the steady-state panel,
simulated with the run's own model and tolerances).

See Also:
    - PCHIP interpolation ([Fritsch and Carlson 1980](https://doi.org/10.1137/0717021)):
      [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
    - [Matplotlib](https://github.com/matplotlib/matplotlib) ([Hunter 2007](https://doi.org/10.1109/MCSE.2007.55)):
      [docs](https://matplotlib.org/stable/), [tutorial](https://matplotlib.org/stable/tutorials/index.html)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, PowerNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BLUE, RUST, PURPLE = "#14667d", "#a34c23", "#795897"
LAYER_STYLE = {"Phosphorylation": ("o", RUST), "Protein": ("s", BLUE), "RNA": ("^", PURPLE)}
SERIES_COLORS = [RUST, PURPLE, "#287962", "#9a7104", BLUE, "#b76a3b", "#3c3558", "#a62e63", "#007777", "#d0a600"]
KINASE_COLORS = ["#9a7104", RUST, "#7a5799", BLUE, "#287962", "#b76a3b", "#3c3558", "#8c5137", "#007777", "#a62e63",
                 "#224d26", "#d0a600", "#333333"]
Z95 = 1.959963984540054  # the Laplace summary's 97.5 % normal quantile (phoskintime.networkmodel.uncertainty.posterior_sbmlsim)

# The 15 figures, in drawing order: {stable name: what it shows}.
FIGURES = {
    "fit_dense": "dense PCHIP curve of the fitted fold change per phosphosite, with the observations",
    "site_drive": "modelled phosphorylation drive S(t) per phosphosite (PCHIP)",
    "goodness_of_fit": "fitted vs observed: all layers of the network, and the protein's own series",
    "residuals": "residuals by sample time and protein, per layer",
    "rmse": "RMSE by time per layer (phospho, protein, RNA) and per phosphosite",
    "multistart": "final objective of every multistart, the selected one marked",
    "drive_heatmap": "network-wide phosphorylation drive per site and time",
    "kinase_activity_vs_drive": "steady-state kinase activity against its summed site drive",
    "kinase_contributions": "each kinase's contribution to the protein's site drives",
    "dominant_kinase": "dominant kinase per site at steady state and its share of the drive",
    "kinase_leadership": "leading kinase per site and time, with the drive shares of switching sites",
    "relative_drive": "log2 change of every site's drive relative to its baseline",
    "error_by_protein": "share of the phosphosite squared error per protein, early and late",
    "posterior": "MCMC marginals in ln θ with the Laplace marginal dashed, and the run's corner plot",
    "steady_state": "the protein's states simulated to the steady-state horizon with the run's SBML model",
}

log = logging.getLogger("cbc_dec_26")


class Skip(Exception):
    """A figure cannot be drawn from this run (the message is the reason recorded in the manifest)."""


# ------------------------------------------------------------------------------------------------------ the run
@dataclass
class Run:
    """The run folder, the output folder and the inputs read so far ({path relative to the run: sha256})."""

    root: Path
    output: Path
    preview: bool = False
    inputs: dict = field(default_factory=dict)
    written: list = field(default_factory=list)
    _problem: object = None

    def find(self, name: str, *where: str) -> Path:
        """The first existing ``<run>/<where>/<name>`` (default places: ``tables/`` then the run folder)."""
        for sub in where or ("tables", "."):
            p = self.root / sub / name
            if p.is_file():
                return p
        raise Skip(f"input missing: {name} (looked in {', '.join(where or ('tables', '.'))})")

    def record(self, path: Path) -> Path:
        self.inputs[path.resolve().relative_to(self.root.resolve()).as_posix()] = hashlib.sha256(
            path.read_bytes()).hexdigest()
        return path

    def read(self, name: str, *where: str) -> pd.DataFrame:
        return pd.read_csv(self.record(self.find(name, *where)))

    def save(self, fig, name: str) -> str:
        fig.savefig(self.output / f"{name}.pdf", bbox_inches="tight", pad_inches=.08)
        if self.preview:
            fig.savefig(self.output / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        self.written.append(name + ".pdf")
        return name + ".pdf"


@dataclass
class Tables:
    """The run's core tables (see ``load_tables``)."""

    x: pd.DataFrame          # model_trajectories with residual and e2
    s: pd.DataFrame          # S_rates_picked with a site column
    m: pd.DataFrame          # S: site × time
    w: pd.DataFrame          # W: site × kinase
    activity: pd.DataFrame   # c_k u_k(t): kinase × time
    times: np.ndarray        # the kinase input times
    contrib: np.ndarray      # W_sk c_k u_k(t): site × kinase × time


def load_tables(run: Run) -> Tables:
    """Read the core tables and check them against each other: the kinase contributions W·(c_k u_k) sum to the
    exported drive S of every site at every time, the predictions are finite and so are the observations. Only
    observed rows are kept in ``x``."""
    x = run.read("model_trajectories.csv")
    if not np.isfinite(x["fc_pred"]).all():
        raise ValueError("Nonfinite predictions.")
    # rows with a prediction but no observation (e.g. data-driven TFs, whose series are inputs) carry no residual
    x = x[x.fc_obs.notna()].copy()
    x["residual"] = x.fc_pred - x.fc_obs
    x["e2"] = x.residual ** 2
    s = run.read("S_rates_picked.csv")
    s["site"] = s.protein + "_" + s.psite
    m = s.pivot(index="site", columns="time", values="S").sort_index()
    w = run.read("network_W_global.csv").pivot(index="Site", columns="Kinase", values="Weight").fillna(0)
    u = run.read("network_kinase_inputs.csv")
    u = u.set_index(u.columns[0])
    k = run.read("model_parameters_kinases.csv").set_index("Kinase").Activity_Scale_ck
    activity = u.mul(k, axis=0).reindex(w.columns)
    times = np.array([float(c[2:]) for c in u.columns])
    np.testing.assert_allclose(times, m.columns.to_numpy(dtype=float), err_msg="kinase input and S times differ")
    contrib = w.to_numpy()[:, :, None] * activity.to_numpy()[None, :, :]
    np.testing.assert_allclose(contrib.sum(axis=1), m.reindex(w.index), err_msg="W·(c_k u_k) does not sum to S")
    if not np.isfinite(x["fc_obs"]).all():
        raise ValueError("Nonfinite observations.")
    return Tables(x, s, m, w, activity, times, contrib)


# ---------------------------------------------------------------------------------------------------- helpers
def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "path.simplify": False,
    })


def fname(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))


def site_label(protein: str, psite: str) -> str:
    return f"{protein} {str(psite).replace('_', '')}"


def site_labels(index) -> list:
    return [v.replace("_", " ", 1).replace("_", "") for v in index]


def time_scale(times) -> dict:
    """Log time axis of the sampled times; the baseline (t = 0) is drawn at a separate position ``base``."""
    pos = np.unique(np.asarray(times, float)[np.asarray(times, float) > 0])
    lo, hi = pos.min(), pos.max()
    pick = pos if len(pos) <= 8 else pos[np.unique(np.round(np.linspace(0, len(pos) - 1, 7)).astype(int))]
    return {"base": lo * .44, "divider": lo * .68, "xlim": (lo * .34, hi * 1.17), "ticks": pick}


def display_time(t, sc) -> np.ndarray:
    return np.where(np.asarray(t, float) == 0, sc["base"], t)


def time_axis(ax, sc, bottom=True, unit="min") -> None:
    ax.set_xscale("log")
    ax.set_xlim(*sc["xlim"])
    ax.set_xticks([sc["base"], *sc["ticks"]], ["0*", *[f"{t:g}" for t in sc["ticks"]]])
    ax.tick_params(axis="x", labelbottom=bottom)
    ax.minorticks_off()
    ax.axvline(sc["divider"], color=".75", ls=":", lw=.7)
    ax.grid(axis="y", alpha=.2)
    if bottom:
        ax.set_xlabel(f"Time ({unit}, log scale) · 0* marks the separate baseline")


def pchip(t, y, n):
    """Dense PCHIP curve through the positive-time points; it must pass through every point."""
    keep = t > 0
    curve = PchipInterpolator(t[keep], y[keep])
    np.testing.assert_allclose(curve(t[keep]), y[keep])
    tt = np.geomspace(t[keep][0], t[keep][-1], int(n))
    return tt, curve(tt)


def highlight_ticks(labels, marked) -> None:
    for tick in labels:
        if tick.get_text() in marked:
            tick.set_color(RUST)
            tick.set_weight("bold")


def protein_sites(t: Tables, protein: str, sites) -> list:
    """The protein's phosphosites (observed or with a drive), filtered by the ``sites`` setting."""
    have = set(t.x.loc[(t.x.protein == protein) & (t.x.type == "Phosphorylation"), "psite"].dropna()) | set(
        t.s.loc[t.s.protein == protein, "psite"])
    return sorted(have if sites == "all" else have & set(sites))


def selected_site_keys(t: Tables, proteins, sites) -> set:
    return {f"{p}_{s}" for p in proteins for s in protein_sites(t, p, sites)}


def heat_axis(ax, index, columns, title) -> None:
    ax.invert_yaxis()
    ax.set_title(title, loc="left", weight="bold")
    ax.set_yticks(np.arange(len(index)) + .5, site_labels(index), fontsize=8)
    ax.set_xticks(np.arange(len(columns)) + .5, [f"{t:g}" for t in columns], rotation=55, ha="right", fontsize=8)
    ax.set_xlabel("Sampled time points (min)")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def rows_height(n, per=.2, extra=1.2, low=3.2) -> float:
    return max(low, per * n + extra)


# ------------------------------------------------------------------------------------------------ the figures
def fit_dense(run: Run, t: Tables, protein: str, cfg: dict) -> list:
    """1. Dense PCHIP curve of the fitted fold change of each phosphosite, with the observations."""
    sites = [s for s in protein_sites(t, protein, cfg["sites"])
             if ((t.x.protein == protein) & (t.x.psite == s)).any()]
    if not sites:
        raise Skip(f"{protein}: no observed phosphosite among the selected sites")
    sc = time_scale(t.x.time)
    fig, axs = plt.subplots(len(sites), 1, figsize=(6, 3.5 * len(sites)), sharex=True, layout="constrained",
                            squeeze=False)
    for j, (ax, site) in enumerate(zip(axs[:, 0], sites)):
        q = t.x[(t.x.protein == protein) & (t.x.psite == site)].sort_values("time")
        assert q.time.is_unique, f"{protein} {site}: repeated times"
        tm, y = q.time.to_numpy(float), q.fc_pred.to_numpy()
        tt, yy = pchip(tm, y, cfg["dense_points"])
        ax.plot(tt, yy, color=BLUE, label="Fitted (cubic interpolation)")
        ax.scatter(tm[tm > 0], y[tm > 0], color=BLUE, s=9, zorder=3)
        if (tm == 0).any():
            ax.scatter(sc["base"], y[tm == 0][0], color=BLUE, marker="s", s=24)
        ax.scatter(display_time(tm, sc), q.fc_obs, color=RUST, s=20, label="Observed", zorder=4)
        ax.set_title(site_label(protein, site), loc="left", weight="bold")
        ax.set_ylabel("Fold change")
        time_axis(ax, sc, j == len(sites) - 1)
    axs[0, 0].legend(frameon=False, fontsize=9)
    return [run.save(fig, f"{fname(protein)}_fit_dense")]


def site_drive(run: Run, t: Tables, protein: str, cfg: dict) -> list:
    """2. Modelled phosphorylation drive S(t) of each phosphosite (PCHIP through the exported times)."""
    sites = [s for s in protein_sites(t, protein, cfg["sites"]) if ((t.s.protein == protein) & (t.s.psite == s)).any()]
    if not sites:
        raise Skip(f"{protein}: no phosphosite drive among the selected sites")
    sc = time_scale(t.s.time)
    fig, axs = plt.subplots(len(sites), 1, figsize=(6, 3.5 * len(sites)), sharex=True, layout="constrained",
                            squeeze=False)
    for j, (ax, site) in enumerate(zip(axs[:, 0], sites)):
        q = t.s[(t.s.protein == protein) & (t.s.psite == site)].sort_values("time")
        tm, y = q.time.to_numpy(float), q.S.to_numpy()
        tt, yy = pchip(tm, y, cfg["dense_points"])
        ax.plot(tt, yy, color=BLUE)
        ax.scatter(display_time(tm, sc), y, s=15, color=BLUE)
        ax.set_ylim(0, max(float(np.max(y)), 1e-12) * 1.12)
        ax.set_ylabel(r"Modelled drive (min$^{-1}$)")
        ax.set_title(site_label(protein, site), loc="left", weight="bold")
        time_axis(ax, sc, j == len(sites) - 1)
    return [run.save(fig, f"{fname(protein)}_site_drive")]


def goodness_of_fit(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """3. Fitted vs observed fold change: every layer of the network (the selected proteins' largest residuals
    marked), then one figure per protein with each of its series (selected phosphosites, protein, RNA)."""
    files = []
    fig, ax = plt.subplots(figsize=(6.3, 6.1), layout="constrained")
    for name, (marker, color) in LAYER_STYLE.items():
        q = t.x[t.x.type == name]
        if len(q):
            ax.scatter(q.fc_obs, q.fc_pred, c=color, marker=marker, s=16, alpha=.55, linewidths=0,
                       label=f"{name} ({len(q)})")
    low = min(0.0, float(t.x[["fc_obs", "fc_pred"]].min().min()))
    limit = float(t.x[["fc_obs", "fc_pred"]].max().max()) * 1.05
    ax.plot([low, limit], [low, limit], "--", color=BLUE, lw=1, zorder=0)
    for j, gene in enumerate(proteins):
        q = t.x[t.x.protein == gene]
        row = q.loc[q.residual.abs().idxmax()]
        dx = 18 if row.fc_pred < row.fc_obs else -18
        ax.annotate(gene, (row.fc_obs, row.fc_pred), xytext=(dx, 14 - 9 * (j % 4)), textcoords="offset points",
                    ha="left" if dx > 0 else "right", fontsize=9, arrowprops={"arrowstyle": "->", "lw": .8})
    ax.set(xlim=(low, limit), ylim=(low, limit), xlabel="Observed fold change", ylabel="Fitted fold change")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.18)
    files.append(run.save(fig, "goodness_of_fit_all_layers"))
    for protein in proteins:
        series = [(site_label(protein, s), (t.x.protein == protein) & (t.x.psite == s))
                  for s in protein_sites(t, protein, cfg["sites"])]
        series += [(f"{protein} {kind.lower() if kind == 'Protein' else kind}", (t.x.protein == protein)
                    & (t.x.type == kind)) for kind in ("Protein", "RNA")]
        series = [(lab, mask) for lab, mask in series if mask.any()]
        if not series:
            continue
        fig, axs = plt.subplots(len(series), 1, figsize=(6, 3.68 * len(series)), layout="constrained", squeeze=False)
        for ax, (lab, mask) in zip(axs[:, 0], series):
            q = t.x[mask].sort_values("time")
            lo = min(q.fc_obs.min(), q.fc_pred.min())
            hi = max(q.fc_obs.max(), q.fc_pred.max())
            pad = .13 * (hi - lo) if hi > lo else .1 * max(abs(hi), 1.0)
            lim = (lo - pad, hi + pad)
            ax.plot(lim, lim, "--", color=BLUE, label="Perfect agreement")
            ax.scatter(q.fc_obs, q.fc_pred, color=RUST, s=22)
            for (_, row), offset in zip(q.nlargest(2, "e2").iterrows(), [(-10, 16), (8, -17)]):
                ax.annotate(f"{row.time:g} min", (row.fc_obs, row.fc_pred), xytext=offset,
                            textcoords="offset points", fontsize=9, ha="right" if offset[0] < 0 else "left",
                            arrowprops={"arrowstyle": "->", "lw": .85})
            ax.set(xlim=lim, ylim=lim, ylabel="Fitted fold change")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(axis="y", alpha=.22)
            ax.set_title(lab, loc="left", weight="bold")
        axs[0, 0].legend(frameon=False, fontsize=9)
        axs[-1, 0].set_xlabel("Observed fold change")
        files.append(run.save(fig, f"{fname(protein)}_goodness_of_fit"))
    return files


def residuals(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """4. Residuals (fitted − observed) by sample time and protein, one panel per layer."""
    kinds = [k for k in ("RNA", "Protein", "Phosphorylation") if (t.x.type == k).any()]
    times = sorted(t.x.time.unique())
    limit = float(t.x.residual.abs().max()) or 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#d5dadc")
    nrows = max(len(t.x[t.x.type == k].groupby(["protein", "psite"], dropna=False)) for k in kinds)
    fig, axs = plt.subplots(1, len(kinds), figsize=(4.4 * len(kinds), rows_height(nrows, .2, 2.0, 4.0)),
                            layout="constrained", squeeze=False)
    marked = set(proteins) | {site_label(p, s) for p in proteins for s in protein_sites(t, p, cfg["sites"])}
    for kind, ax in zip(kinds, axs[0]):
        q = t.x[t.x.type == kind].copy()
        q["row"] = q.protein
        if kind == "Phosphorylation":
            q["row"] = [site_label(p, s) for p, s in zip(q.protein, q.psite)]
        z = q.pivot(index="row", columns="time", values="residual").reindex(columns=times)
        assert z.count().sum() == len(q)
        im = ax.pcolormesh(np.arange(len(times) + 1), np.arange(len(z) + 1), np.ma.masked_invalid(z), cmap=cmap,
                           norm=norm, edgecolors="white", linewidth=.2)
        ax.invert_yaxis()
        ax.set_yticks(np.arange(len(z)) + .5, z.index, fontsize=8)
        ax.set_xticks(np.arange(len(times)) + .5, [f"{x:g}" for x in times], rotation=60, ha="right", fontsize=8)
        ax.set_title(kind, loc="left", weight="bold")
        ax.set_xlabel("Sample time (min)")
        ax.tick_params(length=0)
        highlight_ticks(ax.get_yticklabels(), marked)
    fig.colorbar(im, ax=axs[0].tolist(), shrink=.75, label="Residual (fitted − observed fold change)")
    return [run.save(fig, "residuals_by_time_and_protein")]


def rmse(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """5. RMSE by sample time for each layer (phosphosites, protein, RNA) and per phosphosite."""
    fig, (ax, b) = plt.subplots(1, 2, figsize=(11.5, max(3.65, .22 * t.s.site.nunique() + 1.4)),
                                width_ratios=[1.35, 1], layout="constrained")
    for name, (marker, color) in LAYER_STYLE.items():
        q = t.x[t.x.type == name]
        if not len(q):
            continue
        by_time = q.groupby("time").e2.mean()
        label = {"Phosphorylation": f"All {q.groupby(['protein', 'psite']).ngroups} fitted phosphosites"}.get(
            name, f"{name} ({q.protein.nunique()} proteins)")
        ax.plot(by_time.index, np.sqrt(by_time), marker=marker, color=color, ms=4,
                label=f"{label} · RMSE {np.sqrt(q.e2.mean()):.3g}")
    positive = np.sort(t.x.time.unique()[t.x.time.unique() > 0])
    ax.set_xscale("symlog", linthresh=float(positive.min()) if len(positive) else 1.0)
    ticks = [0.0, *time_scale(t.x.time)["ticks"]]
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks], rotation=45, ha="right")
    ax.minorticks_off()
    ax.set(xlabel="Time (min, symlog axis)", ylabel="RMSE (fold change)")
    ax.set_ylim(bottom=0)
    ax.set_title("RMSE per layer", loc="left", weight="bold")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    q = t.x[t.x.type == "Phosphorylation"]
    per = np.sqrt(q.groupby(["protein", "psite"]).e2.mean()).sort_values(ascending=False)
    labels = [site_label(p, s) for p, s in per.index]
    marked = {site_label(p, s) for p in proteins for s in protein_sites(t, p, cfg["sites"])}
    b.barh(np.arange(len(per)), per.to_numpy(), color=[RUST if lab in marked else BLUE for lab in labels], height=.6)
    b.set_yticks(np.arange(len(per)), labels, fontsize=8)
    b.invert_yaxis()
    b.set_xlabel("RMSE (fold change)")
    b.set_title("RMSE per phosphosite", loc="left", weight="bold")
    b.grid(axis="x", alpha=.22)
    b.set_axisbelow(True)
    highlight_ticks(b.get_yticklabels(), marked)
    return [run.save(fig, "rmse_by_layer_and_site")]


def multistart(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """6. Final objective of every multistart (failed starts without an objective are counted in the title)."""
    q = run.read("multistart_summary.csv", "optimization", "tables", ".")
    selected = q.selected_best.astype(str).str.lower() == "true"
    if selected.sum() != 1:
        raise ValueError("Expected one selected multistart solution.")
    best = q[selected].iloc[0]
    np.testing.assert_allclose(best.final_objective, q.final_objective.min())
    ok = q.final_objective.notna()
    fig, ax = plt.subplots(figsize=(6, 3.7), layout="constrained")
    ax.scatter(q.loc[~selected & ok, "start_id"], q.loc[~selected & ok, "final_objective"], color=BLUE, s=39)
    ax.scatter(best.start_id, best.final_objective, color=RUST, s=75)
    ax.annotate(f"Selected: {best.final_objective:.4g}", (best.start_id, best.final_objective), xytext=(4, 30),
                textcoords="offset points", ha="center", fontsize=10, arrowprops={"arrowstyle": "->", "lw": .85})
    ax.set_xticks(q.start_id)
    ax.set_xlim(q.start_id.min() - .5, q.start_id.max() + .5)
    ax.margins(y=.25)
    ax.set(xlabel="Start ID", ylabel="Final calibration objective")
    failed = int((~ok).sum())
    ax.set_title(f"{len(q)} starts" + (f" · {failed} without an objective (failed)" if failed else ""),
                 loc="left", fontsize=10)
    ax.grid(axis="y", alpha=.22)
    return [run.save(fig, "multistart_objective")]


def drive_heatmap(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """7. Network-wide phosphorylation drive per site and time (baseline in its own column)."""
    m = t.m.loc[t.m.median(axis=1).sort_values(ascending=False).index]
    times = m.columns.to_numpy(float)
    if times[0] != 0 or len(times) < 3:
        raise Skip("the drive table needs a baseline (t = 0) and at least two later times")
    lp = np.log(times[1:])
    edges = np.exp(np.r_[lp[0] - (lp[1] - lp[0]) / 2, (lp[:-1] + lp[1:]) / 2, lp[-1] + (lp[-1] - lp[-2]) / 2])
    fig, (b, ax) = plt.subplots(1, 2, figsize=(7.1, rows_height(len(m))), sharey=True, width_ratios=[.065, 1],
                                layout="constrained")
    norm = PowerNorm(.30, vmin=0, vmax=max(float(m.to_numpy().max()), 1e-12))
    for panel, xe, values in [(b, [0, 1], m.iloc[:, :1]), (ax, edges, m.iloc[:, 1:])]:
        im = panel.pcolormesh(xe, np.arange(len(m) + 1), values, cmap="viridis", norm=norm, edgecolors="white",
                              linewidth=.22)
        panel.tick_params(length=0)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(times[1:], [f"{x:g}" for x in times[1:]], rotation=55, ha="right", fontsize=8)
    ax.set_xlabel("Sample time (min, log scale)")
    ax.set_title("Network-wide phosphorylation drive", loc="left", weight="bold")
    b.set_xticks([.5], ["0"])
    b.set_xlabel("Baseline", fontsize=8)
    b.set_yticks(np.arange(len(m)) + .5, site_labels(m.index), fontsize=8)
    b.invert_yaxis()
    marked = set(site_labels(sorted(selected_site_keys(t, proteins, cfg["sites"]))))
    highlight_ticks(b.get_yticklabels(), marked)
    fig.colorbar(im, ax=[b, ax], pad=.02, label=r"Modelled drive (min$^{-1}$)", shrink=.8)
    return [run.save(fig, "network_drive_heatmap")]


def kinase_activity_vs_drive(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """8. Steady-state kinase activity K_k against its summed site drive Σ W K_k."""
    q = run.read("steady_state_kinase_drive.csv", "steady_state_summary", "tables")
    summed = t.w.sum().reindex(q.kinase).to_numpy() * q.Kt
    np.testing.assert_allclose(summed, q.phospho_drive_sum)
    fig, ax = plt.subplots(figsize=(6.5, 5.2), layout="constrained")
    ax.scatter(q.Kt, q.phospho_drive_sum, c=BLUE, s=32)
    label = pd.concat([q.nlargest(3, "Kt"), q.nlargest(3, "phospho_drive_sum")]).drop_duplicates("kinase")
    for j, row in enumerate(label.itertuples()):
        offset = [(-5, 8), (8, -12), (-10, 16), (14, 6)][j % 4]
        ax.annotate(row.kinase, (row.Kt, row.phospho_drive_sum), xytext=offset, textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left", fontsize=9, arrowprops={"arrowstyle": "-", "lw": .6})
    ax.margins(x=.1, y=.12)
    ax.set_xlabel(r"Steady-state kinase activity, $K_k$")
    ax.set_ylabel(r"Summed site drive, $\sum_{i,s}W_{(i,s),k}K_k$ (min$^{-1}$)")
    ax.grid(axis="y", alpha=.2)
    return [run.save(fig, "kinase_activity_vs_drive")]


def kinase_contributions(run: Run, t: Tables, protein: str, cfg: dict) -> list:
    """9. Each kinase's contribution W_sk c_k u_k(t) to the drive of the protein's sites (they sum to S)."""
    sites = [s for s in protein_sites(t, protein, cfg["sites"]) if f"{protein}_{s}" in t.w.index]
    if not sites:
        raise Skip(f"{protein}: no selected site has a kinase input")
    colors = {k: KINASE_COLORS[j % len(KINASE_COLORS)] for j, k in enumerate(t.w.columns)}
    sc = time_scale(t.times)
    fig, axs = plt.subplots(len(sites), 1, figsize=(6, 3.55 * len(sites)), sharex=True, layout="constrained",
                            squeeze=False)
    for j, (ax, site) in enumerate(zip(axs[:, 0], sites)):
        key = f"{protein}_{site}"
        weights = t.w.loc[key]
        values = t.activity.mul(weights, axis=0).loc[weights > 0]
        np.testing.assert_allclose(values.sum(), t.m.loc[key])
        later = t.times > 0
        for name, v in values.iterrows():
            ax.step(t.times[later], v.to_numpy()[later], where="post", lw=1.75, color=colors[name], label=name)
            ax.scatter(t.times[later], v.to_numpy()[later], color=colors[name], s=10)
            if (~later).any():
                ax.scatter(sc["base"], v.to_numpy()[~later][0], color=colors[name], marker="s", s=15)
        ax.set_ylim(0, max(float(values.to_numpy().max()), 1e-12) * 1.15)
        ax.set_ylabel(r"Kinase contribution (min$^{-1}$)")
        ax.set_title(site_label(protein, site), loc="left", weight="bold")
        ax.legend(frameon=False, ncol=5, fontsize=8, handlelength=1.3, columnspacing=.9)
        time_axis(ax, sc, j == len(sites) - 1)
    return [run.save(fig, f"{fname(protein)}_kinase_contributions")]


def dominant_kinase(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """10. Dominant kinase of every site at steady state and its share of the site's drive."""
    ref = run.read("steady_state_dominant_kinase_per_site.csv", "steady_state_summary", "tables").set_index("site")
    ss = run.read("steady_state_kinase_drive.csv", "steady_state_summary", "tables").set_index("kinase").Kt
    c = t.w.mul(ss.reindex(t.w.columns), axis=1).reindex(ref.index)
    np.testing.assert_allclose(c.max(axis=1), ref.dominant_contrib)
    np.testing.assert_array_equal(c.idxmax(axis=1), ref.dominant_kinase)
    ref["share"] = 100 * c.max(axis=1) / c.sum(axis=1)
    ref = ref.sort_index()
    fig, (ax, b) = plt.subplots(1, 2, figsize=(6, rows_height(len(ref), .22, 1.0, 3.0)), sharey=True,
                                width_ratios=[4, 1.25], layout="constrained")
    highlight = ref.index.isin(sorted(selected_site_keys(t, proteins, cfg["sites"])))
    colors = np.where(highlight, RUST, BLUE)
    ax.barh(np.arange(len(ref)), ref.share, color=colors, height=.57)
    ax.set(xlim=(0, 103), ylim=(len(ref) - .5, -.5), xlabel="Share of modelled site drive (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(np.arange(len(ref)), site_labels(ref.index), fontsize=8)
    ax.set_title("Phosphosite", loc="left", fontsize=10, weight="bold")
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    b.set_axis_off()
    b.set_xlim(0, 1)
    b.set_title("Dominant kinase", loc="left", fontsize=10, weight="bold")
    for j, (kinase, color) in enumerate(zip(ref.dominant_kinase, colors)):
        b.text(.025, j, kinase, color=color, va="center", fontsize=8)
    for tick, marked in zip(ax.get_yticklabels(), highlight):
        if marked:
            tick.set_color(RUST)
            tick.set_weight("bold")
    return [run.save(fig, "steady_state_dominant_kinase")]


def kinase_leadership(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """11. Leading kinase per site and time; side panels: the drive shares of up to three sites whose leader changes
    (the selected proteins' sites first), or of the selected sites when no site switches."""
    m = t.m.reindex(t.w.index)
    total = t.contrib.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 0, 100 * t.contrib / total, np.nan)
    lead = np.nan_to_num(share, nan=-1.0).argmax(axis=1)
    driven = np.isfinite(share).any(axis=1)
    used = np.unique(lead[driven])
    mapping = {k: j for j, k in enumerate(used)}
    palette = list(plt.get_cmap("tab20").colors) + ["#3c3558", "#8c5137", "#007777", "#d0a600", "#333333",
                                                    "#a62e63", "#224d26"]
    if len(used) > len(palette):
        raise Skip(f"{len(used)} leading kinases exceed the {len(palette)} colours of the leadership map")
    colors = {t.w.columns[k]: palette[j] for k, j in mapping.items()}
    keys = sorted(selected_site_keys(t, proteins, cfg["sites"]))
    nsw = {i: len(set(lead[i][driven[i]])) for i in range(len(m))}
    switching = [i for i in range(len(m)) if nsw[i] > 1]
    chosen = sorted(switching, key=lambda i: (m.index[i] not in keys, -nsw[i], m.index[i]))[:3]
    if not chosen:
        chosen = [m.index.get_loc(k) for k in keys if k in m.index][:3]
    nt = len(m.columns)
    side = max(len(chosen), 1)
    fig = plt.figure(figsize=(11.7, max(5.5, rows_height(len(m), .2, 1.5))), layout="constrained")
    gs = fig.add_gridspec(side + 2, 2, width_ratios=[1.48, 1], height_ratios=[1] * side + [.46, .32])
    ax = fig.add_subplot(gs[:side + 1, 0])
    z = np.ma.masked_less(np.vectorize(lambda k: mapping.get(k, -1))(lead), 0)
    z[~driven] = np.ma.masked
    cmap = ListedColormap(palette[:max(len(used), 1)])
    cmap.set_bad("#d5dadc")
    ax.pcolormesh(np.arange(nt + 1), np.arange(len(m) + 1), z, cmap=cmap, vmin=-.5, vmax=max(len(used), 1) - .5,
                  edgecolors="white", linewidth=.22)
    ordered = np.sort(np.nan_to_num(share, nan=0.0), axis=1)
    if ordered.shape[1] > 1:
        row, col = np.where((ordered[:, -1] - ordered[:, -2] < 5) & np.isfinite(share).any(axis=1))
        ax.scatter(col + .5, row + .5, facecolors="white", edgecolors="#222222", s=16, linewidth=.65)
    heat_axis(ax, m.index, m.columns, "Leading kinase by site and time")
    highlight_ticks(ax.get_yticklabels(), set(site_labels(keys)))
    for j, i in enumerate(chosen):
        a = fig.add_subplot(gs[j, 1])
        for k in np.unique(lead[i][driven[i]]):
            name = t.w.columns[k]
            a.plot(range(nt), share[i, k], marker="o", ms=3, color=colors[name], label=name)
        a.set_title(site_labels([m.index[i]])[0] + ("" if i in switching else " (no switch)"), loc="left",
                    weight="bold")
        a.set_ylabel("Drive share (%)")
        a.grid(axis="y", alpha=.2)
        a.set_xticks(range(nt), [f"{x:g}" for x in m.columns], rotation=55, ha="right", fontsize=7)
        if j < len(chosen) - 1:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel("Sampled time points (min)", fontsize=9)
        a.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    if not chosen:
        a = fig.add_subplot(gs[0, 1])
        a.axis("off")
        a.text(0, .5, "No site changes its leading kinase", fontsize=10)
    a = fig.add_subplot(gs[side:, 1])
    a.axis("off")
    handles = [Patch(facecolor=colors[t.w.columns[k]], label=t.w.columns[k]) for k in used]
    handles.append(plt.Line2D([], [], marker="o", mfc="white", mec="#222222", ls="", label="Lead margin < 5 pp"))
    a.legend(handles=handles, ncol=4, loc="center", frameon=False, fontsize=8, columnspacing=.9, handlelength=1.1)
    return [run.save(fig, "time_resolved_kinase_leadership")]


def relative_drive(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """12. log2(drive / baseline drive) per site and time (grey: no positive baseline), with the median drive."""
    m = t.m.reindex(t.w.index)
    order = m.median(axis=1).sort_values(ascending=False).index
    base = m.iloc[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.log2(m.div(base.where(base > 0), axis=0)).loc[order]
    relative = relative.where(np.isfinite(relative))
    fig, (ax, b) = plt.subplots(1, 2, figsize=(8.3, max(5.0, rows_height(len(m), .2, 1.8))), sharey=True,
                                width_ratios=[4, 1.17], layout="constrained")
    limit = float(np.nanmax(np.abs(relative.to_numpy()))) if relative.notna().any().any() else 1.0
    limit = limit or 1.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#d5dadc")
    im = ax.pcolormesh(np.arange(len(m.columns) + 1), np.arange(len(m) + 1), np.ma.masked_invalid(relative),
                       cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), edgecolors="white",
                       linewidth=.18)
    heat_axis(ax, order, m.columns, "Change in site drive relative to baseline")
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=.83, pad=.12, label="Log₂(drive / baseline drive)")
    med = m.median(axis=1).loc[order]
    keep = med > 0
    b.scatter(med[keep], np.arange(len(m))[keep.to_numpy()] + .5, c=BLUE, s=19)
    b.set_xscale("log")
    b.set_title("Median drive", fontsize=10, weight="bold")
    b.set_xlabel(r"min$^{-1}$ (log scale)")
    b.tick_params(axis="y", left=False, labelleft=False)
    b.grid(axis="x", alpha=.2)
    highlight_ticks(ax.get_yticklabels(), set(site_labels(sorted(selected_site_keys(t, proteins, cfg["sites"])))))
    return [run.save(fig, "relative_drive")]


def error_by_protein(run: Run, t: Tables, proteins: list, cfg: dict) -> list:
    """13. Share of the total phosphosite squared error per protein, split into the early samples (up to the fourth
    positive sample time) and the later ones."""
    q = t.x[t.x.type == "Phosphorylation"].copy()
    if not len(q):
        raise Skip("no phosphosite observations")
    pos = np.sort(q.time.unique()[q.time.unique() > 0])
    cut = float(pos[min(3, len(pos) - 1)])
    early_lab, late_lab = f"0–{cut:g} min", f"After {cut:g} min"
    q["window"] = np.where(q.time <= cut, early_lab, late_lab)
    errors = q.pivot_table(index="protein", columns="window", values="e2", aggfunc="sum", fill_value=0)
    errors = errors.reindex(columns=[early_lab, late_lab], fill_value=0)
    np.testing.assert_allclose(errors.to_numpy().sum(), q.e2.sum())
    total = q.e2.sum() or 1.0
    errors = errors.loc[errors.sum(axis=1).sort_values(ascending=False).index] / total * 100
    fig, ax = plt.subplots(figsize=(6.5, max(3.0, .35 * len(errors) + 1.4)), layout="constrained")
    early, late = errors[early_lab], errors[late_lab]
    y = np.arange(len(errors))
    ax.barh(y, early, color=RUST, label=early_lab)
    ax.barh(y, late, left=early, color=BLUE, label=late_lab)
    ax.invert_yaxis()
    ax.set_yticks(y, errors.index)
    ax.set_xlim(0, float((early + late).max()) * 1.18)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("Share of total phosphosite squared error (%)")
    ax.set_title("Where phosphosite calibration error accumulates", loc="left", weight="bold")
    for j in range(min(len(errors), 3 if len(errors) > 15 else len(errors))):
        tot = early.iloc[j] + late.iloc[j]
        ax.text(tot + .7, j, f"{tot:.1f}%", va="center", fontsize=9)
    highlight_ticks(ax.get_yticklabels(), set(proteins))
    ax.legend(loc="lower right", frameon=False)
    return [run.save(fig, "error_by_protein")]


def laplace_marginals(run: Run, protein: str | None = None) -> dict:
    """{parameter: (μ, s)} of the Laplace normal on ln θ that the MCMC job of ``protein`` targets: from
    ``mcmc/<protein>/laplace_vs_mcmc.csv`` (laplace_ln_mean, laplace_ln_sd: conditional on the parameters held at θ̂
    under scope "protein"); without it, the joint marginal from ``posterior/posterior_summary.csv`` (median = e^μ,
    q97.5 = e^(μ + z s)); empty without either."""
    if protein is not None:
        try:
            cmp_ = run.read("laplace_vs_mcmc.csv", f"mcmc/{protein}")
            if {"laplace_ln_mean", "laplace_ln_sd"} <= set(cmp_.columns):
                return {n: (float(m), float(s)) for n, m, s in zip(cmp_["parameter"], cmp_["laplace_ln_mean"],
                                                                   cmp_["laplace_ln_sd"]) if s > 0}
        except Skip:
            pass
    try:
        lap = run.read("posterior_summary.csv", "posterior")
    except Skip:
        return {}
    out = {}
    for name, med, hi in zip(lap["parameter"], lap["median"], lap["q97.5"]):
        if med > 0 and hi > med:
            mu = float(np.log(med))
            out[name] = (mu, (float(np.log(hi)) - mu) / Z95)
    return out


def posterior(run: Run, t: Tables, protein: str, cfg: dict) -> list:
    """14. MCMC marginals of the protein's parameters in ln θ (``mcmc/<protein>/posterior_samples.csv``), the Laplace
    marginal dashed, the best fit dotted; and the run's corner plot (``mcmc/<protein>/corner.*``, copied)."""
    folder = run.root / "mcmc" / protein
    if not folder.is_dir():
        raise Skip(f"no MCMC posterior for {protein} (mcmc/{protein}/ missing)")
    draws = run.read("posterior_samples.csv", f"mcmc/{protein}")
    summary = run.read("posterior_summary.csv", f"mcmc/{protein}").set_index("parameter")
    names = [c for c in draws.columns if c != "chain" and not c.startswith("ln ")]
    if not names:
        raise Skip(f"mcmc/{protein}/posterior_samples.csv has no parameter columns")
    ell = {}
    for nm in names:
        th = draws[nm].to_numpy(float)
        if f"ln {nm}" in draws:
            ell[nm] = draws[f"ln {nm}"].to_numpy(float)
            np.testing.assert_allclose(np.exp(ell[nm]), th, rtol=1e-8, err_msg=f"ln {nm} is not ln of {nm}")
        else:
            ell[nm] = np.log(th)
        if nm in summary.index:
            np.testing.assert_allclose(th.mean(), summary.loc[nm, "mean"], rtol=1e-6,
                                       err_msg=f"{nm}: samples and posterior_summary.csv disagree")
    lap = laplace_marginals(run, protein)
    diag = {}
    try:
        diag = json.loads(run.record(run.find("diagnostics.json", f"mcmc/{protein}")).read_text())
    except Skip:
        pass
    chains = draws.chain.nunique() if "chain" in draws else 1
    n = len(names)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.6 * nrow + 1.0), layout="constrained", squeeze=False)
    for ax, nm in zip(axs.flat, names):
        x = ell[nm]
        ax.hist(x, bins=40, density=True, color=BLUE, alpha=.35, label="MCMC")
        ax.hist(x, bins=40, density=True, histtype="step", color=BLUE, lw=1.2)
        if nm in lap:
            mu, s = lap[nm]
            grid = np.linspace(min(x.min(), mu - 4 * s), max(x.max(), mu + 4 * s), 400)
            ax.plot(grid, np.exp(-.5 * ((grid - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi)), "--", color=RUST, lw=1.3,
                    label="Laplace")
        if nm in summary.index and "best_fit" in summary and summary.loc[nm, "best_fit"] > 0:
            ax.axvline(np.log(summary.loc[nm, "best_fit"]), color="#222222", ls=":", lw=1, label="Best fit")
        ax.set_title(nm, loc="left", fontsize=9, weight="bold")
        ax.set_xlabel(f"ln {nm}", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    handles, labels = axs.flat[0].get_legend_handles_labels()
    for ax in list(axs.flat)[:n]:
        h, lab = ax.get_legend_handles_labels()
        if len(lab) > len(labels):
            handles, labels = h, lab
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    sub = f"{chains} chain(s) · {len(draws)} samples"
    if "max_split_rhat_minus_1" in diag:
        sub += f" · max split R̂ − 1 = {diag['max_split_rhat_minus_1']:.3g}"
    if not lap:
        sub += " · no Laplace posterior in the run"
    fig.suptitle(f"{protein} posterior (MCMC, ln θ)\n{sub}", x=0.01, ha="left", weight="bold", fontsize=11)
    files = [run.save(fig, f"{fname(protein)}_posterior_marginals")]
    for ext in ("pdf", "png"):
        src = folder / f"corner.{ext}"
        if src.is_file():
            run.record(src)
            shutil.copyfile(src, run.output / f"{fname(protein)}_corner.{ext}")
            run.written.append(f"{fname(protein)}_corner.{ext}")
            files.append(f"{fname(protein)}_corner.{ext}")
    return files


def rebuild(run: Run, model_conf: Path):
    """The run's problem with the System at θ̂ (built once)."""
    if run._problem is not None:
        return run._problem
    for name in ("spec.json", "theta_hat.npy"):
        p = run.root / "model_spec" / name
        if not p.is_file():
            raise Skip(f"input missing: model_spec/{name} (the run's problem cannot be rebuilt)")
        run.record(p)
    if "phoskintime.networkmodel.run.config" not in sys.modules:
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(model_conf)
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.fit.problem import ModelSpecError, load_problem

    P.set_mode_from_run(run.root)
    try:
        prob = load_problem(run.root)
    except (FileNotFoundError, ModelSpecError) as exc:
        raise Skip(f"the run's problem cannot be rebuilt: {exc}") from exc
    if prob.theta_hat is None:
        raise Skip("the run has no fitted θ̂ (model_spec/theta_hat.npy)")
    raw = np.asarray(prob.theta_hat, dtype=float)
    prob.sys.update(**unpack_params(raw[:prob.n_model], prob.slices))
    run._problem = prob
    return prob


def steady_state(run: Run, t: Tables, protein: str, cfg: dict, model_conf: Path) -> list:
    """15. mRNA, total protein and phosphorylated states of the protein, simulated with the run's SBML model in
    roadrunner (θ̂, the fit's tolerances) on the grid of the run's steady-state analysis, up to the time of
    ``steady_state_protein_summary.csv``; the end values are checked against that table."""
    ref = run.read("steady_state_protein_summary.csv", "steady_state_summary", "tables").set_index("protein")
    if protein not in ref.index:
        raise Skip(f"{protein} is not in steady_state_protein_summary.csv")
    ref = ref.loc[protein]
    t_end = float(ref["time"])
    prob = rebuild(run, model_conf)
    idx = prob.idx
    if hasattr(idx, "n_states"):
        raise Skip("combinatorial model: the protein's states are not one per site")
    proteins = list(map(str, idx.proteins))
    if protein not in proteins:
        raise Skip(f"{protein} is not a protein of the rebuilt model")
    from phoskintime.networkmodel.sim import simulate_sbml
    from phoskintime.networkmodel.run.config import ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL

    grid = np.r_[0.0, np.logspace(-3, np.log10(t_end), 999)]  # SteadyStateAnalysis.simulate_until_steady's grid
    Y = simulate_sbml.simulate(prob.sys, grid, rtol=float(ODE_REL_TOL), atol=float(ODE_ABS_TOL),
                               max_steps=int(ODE_MAX_STEPS))
    i = proteins.index(protein)
    st, ns = int(idx.offset_y[i]), int(idx.n_sites[i])
    R, P0, Q = Y[:, st], Y[:, st + 1], Y[:, st + 2: st + 2 + ns].T
    phos = Q.sum(axis=0)
    P = P0 + phos
    np.testing.assert_allclose([R[-1], P[-1], phos[-1]], ref[["R_ss", "P_total_ss", "P_phos_ss"]].astype(float),
                               rtol=4e-5, atol=1e-12,
                               err_msg=f"{protein}: simulation and steady_state_protein_summary.csv disagree")
    sites = list(map(str, idx.sites[i]))
    show = [s for s in sites if cfg["sites"] == "all" or s in cfg["sites"]]
    base, divider = 1e-3 * .25, 1e-3 * .5
    panels = [(f"{protein} mRNA", R), (f"{protein} total protein", P)]
    if ns:
        panels.append((f"{protein} phosphorylated states", phos))
    fig, axs = plt.subplots(len(panels), 1, figsize=(6, 2.67 * len(panels)), sharex=True, layout="constrained")
    for ax, (title, values) in zip(axs, panels):
        ax.plot(grid[1:], values[1:], color=BLUE, lw=1.7, label="Total phosphorylated")
        ax.scatter(base, values[0], color=BLUE, marker="s", s=15)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylabel("Concentration (a.u.)")
        ax.set_xscale("log")
        ax.set_xlim(base * .7, t_end * 1.24)
        ax.axvline(divider, ls=":", lw=.65, color=".7")
        ax.grid(axis="y", alpha=.2)
        ax.minorticks_off()
    if ns:
        for j, (site, values) in enumerate((s, Q[sites.index(s)]) for s in show):
            color = SERIES_COLORS[j % len(SERIES_COLORS)]
            axs[-1].plot(grid[1:], values[1:], color=color, lw=1.25, ls="--", label=str(site).replace("_", ""))
            axs[-1].scatter(base, values[0], s=10, color=color)
        axs[-1].legend(frameon=False, fontsize=8, loc="center right")
    decades = 10.0 ** np.arange(-3, int(np.floor(np.log10(t_end))) + 1)
    axs[-1].set_xticks([base, *decades], ["0*", *[f"$10^{{{int(np.log10(d))}}}$" if d not in (1, 10) else f"{d:g}"
                                                  for d in decades]])
    axs[-1].set_xlabel("Time (min, log scale) · 0* marks the separate baseline")
    return [run.save(fig, f"{fname(protein)}_steady_state")]


PER_PROTEIN = {"fit_dense": fit_dense, "site_drive": site_drive, "kinase_contributions": kinase_contributions,
               "posterior": posterior, "steady_state": steady_state}
NETWORK = {"goodness_of_fit": goodness_of_fit, "residuals": residuals, "rmse": rmse, "multistart": multistart,
           "drive_heatmap": drive_heatmap, "kinase_activity_vs_drive": kinase_activity_vs_drive,
           "dominant_kinase": dominant_kinase, "kinase_leadership": kinase_leadership,
           "relative_drive": relative_drive, "error_by_protein": error_by_protein}
assert set(PER_PROTEIN) | set(NETWORK) == set(FIGURES) and len(FIGURES) == 15


# ------------------------------------------------------------------------------------------------ settings and run
def figure_names(value) -> list:
    """The figures to draw, in drawing order; ValueError names any unknown figure and lists the valid ones."""
    if value == "all":
        return list(FIGURES)
    unknown = [v for v in value if v not in FIGURES]
    if unknown:
        raise ValueError(f"[analysis.cbc_dec_26] figures: unknown figure name(s) {unknown}; valid names are "
                         f"{list(FIGURES)} (or \"all\")")
    return [f for f in FIGURES if f in value]


def resolve_proteins(t: Tables, value) -> list:
    have = sorted(set(t.x.protein) | set(t.s.protein))
    if value == "all":
        return have
    unknown = [p for p in value if p not in have]
    if unknown:
        raise ValueError(f"[analysis.cbc_dec_26] proteins: {unknown} not in the run (its proteins: {have})")
    return list(value)


def check_sites(t: Tables, proteins: list, value) -> None:
    if value == "all":
        return
    have = {s for p in proteins for s in protein_sites(t, p, "all")}
    unknown = [s for s in value if s not in have]
    if unknown:
        raise ValueError(f"[analysis.cbc_dec_26] sites: {unknown} are not sites of {proteins} (their sites: "
                         f"{sorted(have)})")


def model_config(run_root: Path, conf: Path) -> Path:
    """The run's own config file (metadata.json resolved_config_path) when it still exists, else ``conf``."""
    meta = run_root / "metadata.json"
    if meta.is_file():
        p = json.loads(meta.read_text(encoding="utf-8")).get("resolved_config_path")
        if p and Path(p).is_file():
            return Path(p)
    log.warning("The run's config file is not available; the model is configured from %s.", conf)
    return conf


def draw(run_dir, cfg: dict, conf: Path | None = None) -> dict:
    """Draw the selected figures of ``run_dir`` with the ``[analysis.cbc_dec_26]`` settings ``cfg``; returns the
    manifest (also written to ``<run>/<output>/reproduction_manifest.json``)."""
    conf = Path(conf) if conf else REPO / "configs" / "config.toml"
    names = figure_names(cfg["figures"])
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"run folder not found: {root}")
    out = Path(cfg["output"])
    if out.is_absolute() or ".." in out.parts:
        raise ValueError(f"[analysis.cbc_dec_26] output must be a folder under the run, got {cfg['output']!r}")
    run = Run(root, root / out, bool(cfg["preview_png"]))
    run.output.mkdir(parents=True, exist_ok=True)
    style()
    t = load_tables(run)
    proteins = resolve_proteins(t, cfg["proteins"])
    check_sites(t, proteins, cfg["sites"])
    model_conf = model_config(root, conf)
    written, skipped = [], []
    for name in names:
        targets = proteins if name in PER_PROTEIN else [None]
        for protein in targets:
            log.info("Drawing %s%s", name, f" ({protein})" if protein else "")
            try:
                if name == "steady_state":
                    files = steady_state(run, t, protein, cfg, model_conf)
                elif protein is not None:
                    files = PER_PROTEIN[name](run, t, protein, cfg)
                else:
                    files = NETWORK[name](run, t, proteins, cfg)
            except Skip as why:
                log.warning("Skipped %s%s: %s", name, f" ({protein})" if protein else "", why)
                skipped.append({"figure": name, "protein": protein, "reason": str(why)})
                continue
            written.append({"figure": name, "protein": protein, "files": files})
    import scipy

    manifest = {
        "run": str(root), "output": str(run.output), "config_file": str(conf), "model_config_file": str(model_conf),
        "model_config_sha256": hashlib.sha256(model_conf.read_bytes()).hexdigest() if model_conf.is_file() else None,
        "config": {**cfg, "proteins_resolved": proteins, "figures_resolved": names},
        "inputs_sha256": dict(sorted(run.inputs.items())),
        "figures_written": written, "figures_skipped": skipped, "files": run.written,
        "versions": {m.__name__: m.__version__ for m in (np, pd, matplotlib, scipy)},
    }
    (run.output / "reproduction_manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                                           encoding="utf-8")
    log.info("Wrote %d file(s) to %s; %d figure(s) skipped.", len(run.written), run.output, len(skipped))
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="CBC 2026 poster figures of a networkmodel run ([analysis.cbc_dec_26]).")
    p.add_argument("--run", required=True, type=Path, help="the run folder")
    p.add_argument("--conf", type=Path, default=None,
                   help="config file (default: the repository's config.toml); an [analysis.cbc_dec_26] section in it "
                        "overrides the defaults")
    p.add_argument("--proteins", nargs="+", default=None,
                   help='proteins of the run, or "all" (default: phoskintime.networkmodel.run.sections.CBC_DEC_26)')
    p.add_argument("--sites", nargs="+", default=None, help='sites, or "all" (default)')
    p.add_argument("--dense-points", type=int, default=None, help="points of the PCHIP curves (default 10000)")
    p.add_argument("--output", default=None, help="folder under the run (default cbc_dec_26)")
    p.add_argument("--figures", nargs="+", default=None, help='figure names, or "all" (default)')
    p.add_argument("--preview-png", action="store_true", default=None, help="also write PNG previews")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    from phoskintime.networkmodel.run import sections

    conf = a.conf or REPO / "configs" / "config.toml"
    cfg = dict(sections.read(conf)["cbc_dec_26"])
    for key in ("proteins", "sites", "figures"):
        v = getattr(a, key)
        if v is not None:
            cfg[key] = v[0] if v in (["all"],) else v
    for key in ("dense_points", "output", "preview_png"):
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    cfg = sections.parse(cfg, sections.CBC_DEC_26, "analysis.cbc_dec_26")
    manifest = draw(a.run, cfg, conf)
    print(f"Created {len(manifest['files'])} file(s) in {manifest['output']}; "
          f"{len(manifest['figures_skipped'])} figure(s) skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
