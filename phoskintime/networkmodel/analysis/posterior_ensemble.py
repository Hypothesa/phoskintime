"""Dense posterior ensemble of a finished run (``phoskintime analyze ensemble --run <run folder>``; pixi task
``ensemble``; UPSTREAM_ZEUS_MCMC_PLAN section 4). Analysis and plotting only: every trajectory comes from the run's SBML
model in roadrunner (``phoskintime.networkmodel.sim.simulate_sbml``), and every observable uses the fit's formulas.

**Settings**: ``[analysis.ensemble]`` of ``--conf`` (default: the repository's configs/config.toml), read and validated by
``phoskintime.networkmodel.run.sections``: proteins, source (mcmc | laplace), horizon_h, n_points, spacing (log | linear), n_draws,
quantiles, sites, outputs (bands, phase, flux, smoothing, equations), chunk_points, seed.

**Draws**: ``source = "laplace"``: ``<run>/posterior/posterior_samples.csv`` (every parameter). ``source = "mcmc"``:
``<run>/mcmc/<protein>/posterior_samples.csv`` (a protein job samples the protein's own parameters; every other
parameter stays at the best fit θ̂, the conditional posterior the sampler drew from) or, for a network job,
``<run>/mcmc/network/posterior_samples.csv`` for every protein. A protein without either is refused (no silent fall
back to Laplace). ``n_draws`` rows are picked without replacement with ``seed`` (all rows when fewer exist). The best
fit θ̂ is simulated too and written as ``best_fit``; it is not one of the draws.

**Grid**: from the run's first solver time t0 to t0 + 60·horizon_h minutes, n_points points. "linear": evenly spaced.
"log": t0, then n_points − 1 points log-spaced in t − t0 from the first positive data time offset (the smallest solver
time after t0, minus t0) to the horizon. Beyond the last data time the kinase drive follows the run's
drive_extrapolation (model extrapolation, not data).

**Simulation**: per draw, the initial state is the fit's (``Objective.trajectory``: the data state, or the accepted rest
point under initial_condition_policy "steady_state_all"); the fold-change baselines are the draw's own values at the
run's baseline times. The grid is simulated in chunks of ``chunk_points`` points (all draws per chunk; each draw
continues from its state at the end of the previous chunk, so the memory is about n_draws × chunk_points × series × 8
bytes). A chunk restart re-initialises the integrator: the values agree with one pass within the ODE tolerances.

**Outputs** (``--out``, default ``<run>/analysis/ensemble/``; one folder per protein):

- bands: ``bands.csv`` (time_min, time_h; per series mRNA, protein, ``site <site>``: ``__best_fit`` and ``__q<q>``
  per quantile of the model fold change over the draws; no observation noise), ``bands.pdf/.png``;
- phase: ``phase_trajectories.csv`` (thinned to ≤ PLOT_POINTS times: per draw (−1 = best fit) the fold changes of
  mRNA, protein, the unmodified form P0, the modified pool and each site, and the network PCs),
  ``phase_portraits.pdf/.png`` (mRNA–protein, P0–modified pool, site–site), ``network_pca.pdf/.png`` and
  ``network_pca_loadings.csv`` (one PCA of the standardised best-fit states of the whole network; draws projected);
- flux: ``flux.csv`` (per site: the drive S(t) = Σ_k W_sk c_k K_k(t) (SBML ``S_<site>``), the phosphorylation flux (the
  rate of the SBML phosphorylation reaction(s) of the site, π·P0 in the distributive model) and each kinase's share
  W_sk·Kt_k(t) of the drive, as bands), ``flux.pdf/.png``;
- smoothing: ``smoothing.csv`` (each observation of the protein: observed fold change, the model's at the observed time
  as best fit and quantiles over the draws, residuals obs − median and ln obs − ln median, and, for
  log_fc_gaussian with estimated σ, posterior-predictive quantiles with the noise σ_m/√w), ``smoothing.pdf/.png``;
- equations: ``equations.tex`` (the protein's ODEs, reaction rates and assignment rules from the run's SBML via
  sbmlode, rendered with ``sbmlsim.report``; the fitted rate table and the kinase → site coefficient table) and
  ``equations.pdf`` when pdflatex (or the typst module) is available, else skipped with a warning.

``methods_and_diagnostics.json`` records the run, the config files, the draws used (file, rows, failures), the seed, the
grid, the tolerances, the versions and what was skipped and why. Entry points: ``run_ensemble``, ``main``.

See Also:
    - [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)):
      [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html)
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.24731998)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/uncertainty/)
    - [sbmlode](https://github.com/matthiaskoenig/sbmlode) ([König 2026](https://doi.org/10.5281/zenodo.24499802)):
      [docs](https://matthiaskoenig.github.io/sbmlode/), [tutorial](https://matthiaskoenig.github.io/sbmlode/formats/)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.22812584)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONF = ROOT / "configs" / "config.toml"
PLOT_POINTS = 1000  # thinned times of the phase trajectories, the PCA and the figures
PCA_COMPONENTS = 3
MAX_SITE_PAIRS = 6
EPS = 1e-12
TEAL, PALE, RUST, INK, GRID = "#126b81", "#a8cbd4", "#a6532e", "#29343b", "#e1e5e8"
LAYER_KEYS = {"protein": ("prot", "prot_base_idx"), "mrna": ("rna", "rna_base_idx"), "phospho": ("pho", "pho_base_idx")}


class EnsembleError(ValueError):
    """A request the ensemble cannot serve (the message names what is missing)."""


# ------------------------------------------------------------------------------------------------ pure helpers

def time_grid(t0: float, horizon_min: float, n_points: int, spacing: str, first_positive: float | None = None):
    """The dense grid: ``n_points`` times from ``t0`` to ``t0 + horizon_min`` (see the module docstring).

    ``first_positive`` is the first log-spaced offset after t0 (default horizon_min · 1e-4; clipped below the
    horizon)."""
    n = int(n_points)
    H = float(horizon_min)
    if n < 2 or not H > 0:
        raise EnsembleError(f"the grid needs n_points >= 2 and a positive horizon, got {n} and {H} min")
    if spacing == "linear":
        return float(t0) + np.linspace(0.0, H, n)
    if spacing != "log":
        raise EnsembleError(f"spacing must be 'log' or 'linear', got {spacing!r}")
    d1 = float(first_positive) if first_positive is not None and first_positive > 0 else H * 1e-4
    if d1 >= H:
        d1 = H * 1e-4
    off = np.array([H]) if n == 2 else np.geomspace(d1, H, n - 1)
    off[-1] = H
    return float(t0) + np.concatenate([[0.0], off])


def chunks(n: int, size: int) -> list[slice]:
    """Consecutive slices of ``range(n)`` of at most ``size`` points."""
    size = max(int(size), 1)
    return [slice(a, min(a + size, n)) for a in range(0, int(n), size)]


def quantile_band(values, quantiles) -> np.ndarray:
    """Quantiles over the first axis (the draws), ignoring NaN (failed draws): shape (len(quantiles), ...)."""
    v = np.asarray(values, dtype=float)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanquantile(v, np.asarray(quantiles, dtype=float), axis=0)


def qlabel(q: float) -> str:
    """Column suffix of a quantile, e.g. q0.025."""
    return f"q{float(q):g}"


def band_frame(times, best, draws, names, quantiles) -> pd.DataFrame:
    """One table of bands: time_min, time_h, and per series ``<name>__best_fit`` and ``<name>__q<q>``.

    ``best``: (T, S); ``draws``: (D, T, S)."""
    times = np.asarray(times, dtype=float)
    q = quantile_band(draws, quantiles) if np.asarray(draws).shape[0] else np.full((len(quantiles),) + np.shape(best),
                                                                                    np.nan)
    cols = {"time_min": times, "time_h": times / 60.0}
    for j, name in enumerate(names):
        cols[f"{name}__best_fit"] = np.asarray(best)[:, j]
        for k, qq in enumerate(quantiles):
            cols[f"{name}__{qlabel(qq)}"] = q[k][:, j]
    return pd.DataFrame(cols)


def select_draws(n_available: int, n_draws: int, seed: int) -> np.ndarray:
    """Sorted row indices: all rows when n_draws >= n_available, else n_draws without replacement (``seed``)."""
    if n_available <= 0:
        raise EnsembleError("the posterior samples file has no rows")
    if n_draws >= n_available:
        return np.arange(n_available)
    return np.sort(np.random.default_rng(int(seed)).choice(n_available, int(n_draws), replace=False))


def sampled_columns(df: pd.DataFrame) -> list[str]:
    """The physical-parameter columns of a posterior_samples.csv (not ``chain``, not the ``ln <name>`` columns)."""
    return [c for c in df.columns if c != "chain" and not str(c).startswith("ln ")]


def draws_to_raw(df: pd.DataFrame, rows, names: list, theta_hat_raw, to_raw) -> tuple[np.ndarray, list[str]]:
    """Raw θ of the selected rows: θ̂ with the sampled parameters (physical values in ``df``) replaced."""
    cols = sampled_columns(df)
    unknown = [c for c in cols if c not in names]
    if unknown:
        raise EnsembleError(f"posterior samples name parameters the run does not have: {unknown[:5]}")
    index = np.array([names.index(c) for c in cols], dtype=int)
    phys = df.iloc[np.asarray(rows, dtype=int)][cols].to_numpy(dtype=float)
    raw = np.tile(np.asarray(theta_hat_raw, dtype=float), (phys.shape[0], 1))
    if cols:
        try:  # the columns' θ positions (per-parameter coordinates, model.parameterisation)
            conv = to_raw(phys, index=index)
        except TypeError:  # a converter without positions
            conv = to_raw(phys)
        raw[:, index] = np.asarray(conv, dtype=float).reshape(phys.shape)
    return raw, cols


def state_value(Y, off: int, count: int, n_sites_p: int, layer: str, site: int, layout: str, *, forms=None,
                observables=None, table=None, pattern=None) -> np.ndarray:
    """The un-normalised model value of one observable at every row of ``Y`` (``objective_np._observable`` without
    the fold, vectorised over time): the states the model's observables (model.observables) sum for the layer.
    ``table`` is the protein's generated form table (model.form_table; None for a shipped set; loss data
    ``form_tables``), ``pattern`` a State row's pattern (``model.observables.row_pattern``)."""
    from phoskintime.networkmodel.fit.objective_np import _layout_forms
    from phoskintime.networkmodel.model.observables import Observables

    Y = np.asarray(Y, dtype=float)
    forms = forms if forms is not None else _layout_forms(layout)
    observables = observables if observables is not None else Observables.default()
    pos, mask = observables.positions(layer, forms, off, n_sites_p, site, table=table, pattern=pattern)
    if pos is None:
        return np.zeros(Y.shape[0])
    if mask is None:
        return Y[:, pos].sum(axis=1)
    return (Y[:, pos] * mask).sum(axis=1)


def fold(value, base, floor=None):
    """The model fold change of the fit (``baselines.model_fold_change``; ``floor``: the run's fc_floor)."""
    from phoskintime.networkmodel.data.baselines import FC_FLOOR, model_fold_change

    return model_fold_change(np.asarray(value, dtype=float), np.asarray(base, dtype=float),
                             FC_FLOOR if floor is None else floor)


def pca_basis(states, components: int = PCA_COMPONENTS):
    """One PCA of standardised states (rows = times): (center, scale, variable mask, basis (n, c), explained)."""
    data = np.asarray(states, dtype=float)
    center = data.mean(axis=0)
    scale = data.std(axis=0)
    magnitude = np.maximum(np.max(np.abs(data), axis=0), EPS)
    variable = scale > np.maximum(1e-10, 1e-6 * magnitude)
    std = np.where(variable, scale, 1.0)
    basis = np.zeros((data.shape[1], components))
    explained = np.zeros(components)
    if not variable.any():
        return center, std, variable, basis, explained
    z = (data - center) / std
    z[:, ~variable] = 0.0
    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    rank = min(components, vt.shape[0], int(variable.sum()))
    basis[:, :rank] = vt[:rank].T
    for j in range(rank):  # deterministic sign
        if basis[np.argmax(np.abs(basis[:, j])), j] < 0:
            basis[:, j] *= -1
    ev = sv ** 2 / max(float((sv ** 2).sum()), EPS)
    explained[:min(components, ev.size)] = ev[:components]
    return center, std, variable, basis, explained


def project(states, center, std, variable, basis):
    z = (np.asarray(states, dtype=float) - center) / std
    z[..., ~variable] = 0.0
    return z @ basis


# ------------------------------------------------------------------------------------------------ the run

def run_config(run: Path, explicit: str | None, conf: Path) -> Path:
    """The run's config file for ``phoskintime.networkmodel.run.config``: ``--run-conf``, else $PHOSKINTIME_NETWORKMODEL_CONFIG, else
    the ``--conf`` of the run's command.txt (when the file exists), else ``conf``."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("PHOSKINTIME_NETWORKMODEL_CONFIG")
    if env:
        return Path(env)
    cmd = run / "command.txt"
    if cmd.is_file():
        try:
            words = shlex.split(cmd.read_text(encoding="utf-8"))
        except ValueError:
            words = []
        if "--conf" in words and words.index("--conf") + 1 < len(words):
            p = Path(words[words.index("--conf") + 1])
            if p.is_file():
                return p
    return Path(conf)


def draw_sources(run: Path, source: str, proteins: list[str]) -> dict[str, list[str]]:
    """{posterior_samples.csv path: proteins it serves} (see the module docstring)."""
    if source == "laplace":
        f = run / "posterior" / "posterior_samples.csv"
        if not f.is_file():
            raise EnsembleError(f"source = \"laplace\" needs {f} (run the fit with posterior method laplace or mcmc)")
        return {str(f): list(proteins)}
    network = run / "mcmc" / "network" / "posterior_samples.csv"
    out: dict[str, list[str]] = {}
    for g in proteins:
        f = run / "mcmc" / g / "posterior_samples.csv"
        if f.is_file():
            out.setdefault(str(f), []).append(g)
        elif network.is_file():
            out.setdefault(str(network), []).append(g)
        else:
            raise EnsembleError(f"source = \"mcmc\": no MCMC draws for protein {g!r}: {f.parent} (or {network.parent}) "
                                f"does not hold posterior_samples.csv; run the sampler for it "
                                f"(pixi run posterior-mcmc --run {run}) or use source = \"laplace\"")
    return out


class Run:
    """A finished run rebuilt for the ensemble: the problem, its objective, the SBML model and the layout."""

    def __init__(self, run_dir: Path):
        from phoskintime.networkmodel.model import parameterisation as P
        from phoskintime.networkmodel.fit.problem import load_problem

        self.dir = Path(run_dir).resolve()
        P.set_mode_from_run(self.dir)
        self.P = P
        self.problem = load_problem(self.dir)
        if self.problem.theta_hat is None:
            raise EnsembleError(f"{self.dir} has no fitted θ̂ (model_spec/theta_hat.npy)")
        from phoskintime.networkmodel.run.config import DRIVE_EXTRAPOLATION, ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL
        from phoskintime.networkmodel.sim.simulate_sbml import model_of

        self.obj = self.problem.numpy_objective()
        self.sys = self.problem.sys
        self.idx = self.sys.idx
        self.model = model_of(self.sys)
        self.names = list(self.problem.parameter_names)
        self.theta_hat = np.asarray(self.problem.theta_hat, dtype=float)
        self.ld = self.problem.loss_data
        obs = getattr(self.idx, "observables", None)
        if obs is not None:  # the ensemble's series are plain fold changes (state_value / fold)
            obs.require_plain("the posterior ensemble")
        self.times = np.asarray(self.obj.time_grid, dtype=float)
        self.tol = {"rtol": float(ODE_REL_TOL), "atol": float(ODE_ABS_TOL), "max_steps": int(ODE_MAX_STEPS)}
        self.drive_extrapolation = str(DRIVE_EXTRAPOLATION)
        pm = np.asarray(self.ld["prot_map"], dtype=np.int64).reshape(-1, 2)
        self.offsets, self.counts = pm[:, 0], pm[:, 1]
        self.n_sites = np.asarray(self.ld.get("n_sites", self.counts), dtype=np.int64)
        self.layout = str(self.ld.get("state_layout", "standard"))
        from phoskintime.networkmodel.fit.objective_np import _forms_of, _observables_of

        self.forms, self.observables = _forms_of(self.ld), _observables_of(self.ld)
        self.n_state = len(self.model.state_map)
        self.base = {m: int(self.ld.get(k[1], 0)) for m, k in LAYER_KEYS.items()}
        self.reactions = list(self.model.rr.model.getReactionIds())
        self.global_ids = set(self.model.rr.model.getGlobalParameterIds())

    def params(self, raw):
        from phoskintime.networkmodel.model.params import unpack_params

        return unpack_params(np.asarray(raw, dtype=float)[: self.problem.n_model], self.problem.layout)

    def simulate(self, times, y0, extra: list[str]) -> np.ndarray:
        """The SBML model with the System's current parameters from ``y0`` at ``times`` (first = start): states in
        PhosKinTime's order, then the ``extra`` selections (``SbmlModel.simulate`` with more selections)."""
        m, rr = self.model, self.model.rr
        m.start(self.sys, float(times[0]), y0)
        integ = rr.integrator
        integ.relative_tolerance = self.tol["rtol"]
        integ.absolute_tolerance = self.tol["atol"]
        integ.maximum_num_steps = self.tol["max_steps"]
        rr.timeCourseSelections = ["time"] + list(m.state_map) + list(extra)
        return np.asarray(rr.simulate(times=[float(x) for x in times]), dtype=float)[:, 1:]

    def flux_ids(self, gene: str, site: str) -> list[str]:
        """Reaction ids of the phosphorylation of a site (one per pattern in the combinatorial model)."""
        from phoskintime.networkmodel.exchange.sbml import sid

        base = sid("rx", "phosphorylation", gene, site)
        pat = re.compile(rf"^{re.escape(base)}(_m\d+)?$")
        return [r for r in self.reactions if pat.match(r)]


# ------------------------------------------------------------------------------------------------ series

class Series:
    """The per-time series of the chosen proteins: one column each in the chunk arrays."""

    def __init__(self, run: Run, proteins: list[str], sites_req, skipped: list):
        from phoskintime.networkmodel.exchange.sbml import sid

        idx = run.idx
        self.items: list[dict] = []
        self.extra: list[str] = []
        self.by_protein: dict[str, dict[str, list[int]]] = {}
        self.sites: dict[str, list[str]] = {}
        W = run.sys.W_global.tocsr()
        for g in proteins:
            i = idx.proteins.index(g)
            all_sites = [str(s) for s in idx.sites[i]]
            chosen = all_sites if sites_req == "all" else [s for s in all_sites if s in sites_req]
            self.sites[g] = chosen
            groups = {"bands": [], "phase": [], "flux": []}
            off, cnt, nsp = int(run.offsets[i]), int(run.counts[i]), int(run.n_sites[i])
            tables = run.ld.get("form_tables") if hasattr(run.ld, "get") else None
            table = None if tables is None else tables[i]  # a generated form table (None: a shipped set)

            def add(group, table=table, **kw):
                kw["table"] = table
                self.items.append(kw)
                for gr in (group if isinstance(group, tuple) else (group,)):
                    groups[gr].append(len(self.items) - 1)

            add(("bands", "phase"), name="mRNA", kind="fc", layer="mrna", off=off, cnt=cnt, nsp=nsp, site=0)
            add(("bands", "phase"), name="protein", kind="fc", layer="protein", off=off, cnt=cnt, nsp=nsp, site=0)
            add("phase", name="P0", kind="p0", off=off, cnt=cnt, nsp=nsp)
            add("phase", name="modified pool", kind="pool", off=off, cnt=cnt, nsp=nsp)
            for s in chosen:
                j = all_sites.index(s)
                add(("bands", "phase"), name=f"site {s}", kind="fc", layer="phospho", off=off, cnt=cnt, nsp=nsp,
                    site=j)
            for s in chosen:
                j = all_sites.index(s)
                row = int(idx.offset_s[i]) + j
                s_id = sid("S", g, s)
                if s_id in run.global_ids:
                    add("flux", name=f"drive {s}", kind="extra", col=self._extra(s_id))
                else:
                    skipped.append({"what": f"flux: drive of {g} {s}", "why": f"{s_id} is not in the SBML model"})
                rx = run.flux_ids(g, s)
                if rx:
                    add("flux", name=f"flux {s}", kind="sum", cols=[self._extra(r) for r in rx], reactions=rx)
                else:
                    skipped.append({"what": f"flux: phosphorylation flux of {g} {s}",
                                    "why": f"no reaction {sid('rx', 'phosphorylation', g, s)}[_m<k>] in the model"})
                w_row = W.getrow(row)
                for k_idx in w_row.indices:
                    k = idx.kinases[int(k_idx)]
                    kt = sid("Kt", k)
                    if kt in run.global_ids:
                        add("flux", name=f"drive {s} from {k}", kind="contrib", row=row, k=int(k_idx),
                            col=self._extra(kt))
            self.by_protein[g] = groups

    def _extra(self, sid_: str) -> int:
        if sid_ not in self.extra:
            self.extra.append(sid_)
        return self.extra.index(sid_)

    @property
    def names(self) -> list[str]:
        return [it["name"] for it in self.items]

    def values(self, run: Run, out: np.ndarray, bases: dict, W) -> np.ndarray:
        """(T, n_series) from a simulation block ``out`` (states then extras) with the draw's baseline rows."""
        Y, E = out[:, : run.n_state], out[:, run.n_state:]
        res = np.empty((out.shape[0], len(self.items)))
        lay = run.layout
        from phoskintime.networkmodel.data.baselines import fc_floor_of

        fl = fc_floor_of(run.ld)  # the run's fc_floor
        for c, it in enumerate(self.items):
            kind = it["kind"]
            if kind == "fc":
                b = bases[it["layer"]][None, :]
                kw = {"forms": run.forms, "observables": run.observables, "table": it.get("table")}
                res[:, c] = fold(state_value(Y, it["off"], it["cnt"], it["nsp"], it["layer"], it["site"], lay, **kw),
                                 state_value(b, it["off"], it["cnt"], it["nsp"], it["layer"], it["site"], lay, **kw),
                                 fl)
            elif kind in ("p0", "pool"):
                b = bases["protein"][None, :]
                p0, p0b = Y[:, it["off"] + 1], b[:, it["off"] + 1]
                if kind == "p0":
                    res[:, c] = fold(p0, p0b, fl)
                else:
                    kw = {"forms": run.forms, "observables": run.observables, "table": it.get("table")}
                    tot = state_value(Y, it["off"], it["cnt"], it["nsp"], "protein", 0, lay, **kw)
                    totb = state_value(b, it["off"], it["cnt"], it["nsp"], "protein", 0, lay, **kw)
                    res[:, c] = fold(tot - p0, totb - p0b, fl)
            elif kind == "extra":
                res[:, c] = E[:, it["col"]]
            elif kind == "sum":
                res[:, c] = E[:, it["cols"]].sum(axis=1)
            elif kind == "contrib":
                res[:, c] = float(W[it["row"], it["k"]]) * E[:, it["col"]]
        return res


# ------------------------------------------------------------------------------------------------ figures

def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#4c555c",
                         "axes.linewidth": 0.8, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    return plt


def _save(fig, folder: Path, name: str, written: list) -> None:
    import matplotlib.pyplot as plt

    for ext in ("pdf", "png"):
        p = folder / f"{name}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        written.append(str(p))
    plt.close(fig)


def _time_axis(ax, spacing: str, grid_h):
    if spacing == "log":
        ax.set_xscale("log")
        ax.set_xlabel("time (h, log scale; t ≤ 0 not shown)")
    else:
        ax.set_xlabel("time (h)")
    ax.grid(axis="y")


def _grid_of_axes(plt, n: int, ncol: int = 3, w: float = 3.4, h: float = 2.5):
    ncol = max(1, min(ncol, n))
    nrow = max(1, math.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False, constrained_layout=True)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    return fig, axs.ravel()


def figure_bands(folder, protein, names, times_h, best, q, quantiles, obs, spacing, title, ylabel, written, name):
    """One panel per series: the band between the outer quantiles, the median and the best fit; data points."""
    plt = _style()
    fig, axs = _grid_of_axes(plt, len(names))
    lo, hi = int(np.argmin(quantiles)), int(np.argmax(quantiles))
    med = int(np.argmin(np.abs(np.asarray(quantiles) - 0.5)))
    keep = times_h > 0 if spacing == "log" else np.ones(times_h.size, bool)
    times_h, best, q = times_h[keep], best[keep], q[:, keep]
    lo_t, hi_t = (float(times_h[0]), float(times_h[-1])) if times_h.size else (0.0, 0.0)
    for j, (ax, nm) in enumerate(zip(axs, names)):
        ax.fill_between(times_h, q[lo][:, j], q[hi][:, j], color=PALE, alpha=0.7, lw=0,
                        label=f"{qlabel(quantiles[lo])[1:]}–{qlabel(quantiles[hi])[1:]} quantiles")
        if med not in (lo, hi):
            ax.plot(times_h, q[med][:, j], color=TEAL, lw=1.0, ls="--", label=f"{qlabel(quantiles[med])[1:]} quantile")
        ax.plot(times_h, best[:, j], color=TEAL, lw=1.6, label="best fit")
        o = obs.get(nm)
        if o is not None and len(o[0]):
            ot, ov = np.asarray(o[0], float), np.asarray(o[1], float)
            inside = (ot >= lo_t) & (ot <= hi_t)
            if inside.any():
                ax.scatter(ot[inside], ov[inside], s=12, color=RUST, zorder=4, label="data")
        ax.set_title(f"{protein} {nm}", loc="left")
        ax.set_ylabel(ylabel)
        _time_axis(ax, spacing, times_h)
    if names:
        axs[0].legend(loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    _save(fig, folder, name, written)


def figure_phase(folder, protein, cols, thin, draws_used, sites, obs_pairs, written):
    """Phase portraits: mRNA–protein, P0–modified pool, site–site pairs (best fit, draws, data pairs)."""
    plt = _style()
    pairs = [("mRNA", "protein"), ("P0", "modified pool")]
    pairs += [(f"site {a}", f"site {b}") for ia, a in enumerate(sites) for b in sites[ia + 1:]][:MAX_SITE_PAIRS]
    fig, axs = _grid_of_axes(plt, len(pairs), ncol=2, w=3.8, h=3.3)
    for ax, (x, y) in zip(axs, pairs):
        jx, jy = cols.index(x), cols.index(y)
        for d in range(1, thin.shape[0]):
            ax.plot(thin[d, :, jx], thin[d, :, jy], color=PALE, lw=0.6, alpha=0.35, rasterized=True)
        ax.plot(thin[0, :, jx], thin[0, :, jy], color=TEAL, lw=1.6, label="best fit")
        ax.scatter([thin[0, 0, jx]], [thin[0, 0, jy]], s=30, marker="s", color=TEAL, zorder=5, label="start")
        ax.scatter([thin[0, -1, jx]], [thin[0, -1, jy]], s=30, marker="D", color=RUST, zorder=5, label="end")
        o = obs_pairs.get((x, y))
        if o is not None and len(o[0]):
            ax.scatter(o[0], o[1], s=12, color=RUST, alpha=0.8, zorder=4, label="data pairs")
        ax.plot([], [], color=PALE, lw=2, label=f"draws ({draws_used})")
        ax.set_xlabel(f"{x} fold change")
        ax.set_ylabel(f"{y} fold change")
        ax.set_title(f"{protein}: {x} vs {y}", loc="left")
        ax.grid(axis="y")
    axs[0].legend(loc="best")
    _save(fig, folder, "phase_portraits", written)


def figure_pca(folder, protein, pcs, explained, written):
    plt = _style()
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.6), constrained_layout=True)
    for ax, j in zip(axs, (1, 2)):
        for d in range(1, pcs.shape[0]):
            ax.plot(pcs[d, :, 0], pcs[d, :, j], color=PALE, lw=0.6, alpha=0.35, rasterized=True)
        ax.plot(pcs[0, :, 0], pcs[0, :, j], color=TEAL, lw=1.6, label="best fit")
        ax.scatter([pcs[0, 0, 0]], [pcs[0, 0, j]], s=30, marker="s", color=TEAL, zorder=5)
        ax.scatter([pcs[0, -1, 0]], [pcs[0, -1, j]], s=30, marker="D", color=RUST, zorder=5)
        ax.set_xlabel(f"PC1 ({100 * explained[0]:.1f} % of the best-fit variance)")
        ax.set_ylabel(f"PC{j + 1} ({100 * explained[j]:.1f} %)")
        ax.grid(axis="y")
    axs[0].legend(loc="best")
    fig.suptitle(f"Network PCA (draws of {protein}'s posterior); a projection: loops or crossings are not "
                 "multistability", x=0.01, ha="left", fontsize=9.5)
    _save(fig, folder, "network_pca", written)


def figure_smoothing(folder, protein, table: pd.DataFrame, quantiles, written):
    plt = _style()
    series = list(dict.fromkeys(table["series"]))
    fig, axs = plt.subplots(len(series), 2, figsize=(8.2, 2.4 * len(series)), squeeze=False, constrained_layout=True)
    lo, hi = qlabel(min(quantiles)), qlabel(max(quantiles))
    for (ax, ar), s in zip(axs, series):
        t = table[table["series"] == s].sort_values("time_min")
        th = t["time_min"].to_numpy() / 60.0
        ax.fill_between(th, t[f"model__{lo}"], t[f"model__{hi}"], color=PALE, alpha=0.7, lw=0, step=None,
                        label="model band")
        ax.plot(th, t["model__best_fit"], color=TEAL, lw=1.4, marker="o", ms=2.5, label="best fit")
        ax.scatter(th, t["observed"], s=12, color=RUST, zorder=4, label="data")
        ax.set_title(f"{protein} {s}", loc="left")
        ax.set_ylabel("fold change")
        ax.set_xlabel("time (h)")
        ax.grid(axis="y")
        ar.axhline(0, color=INK, lw=0.8, ls=":")
        ar.scatter(th, t["log_residual"], s=12, color=RUST)
        ar.set_ylabel("ln obs − ln median")
        ar.set_xlabel("time (h)")
        ar.set_title("residual", loc="left")
        ar.grid(axis="y")
    axs[0][0].legend(loc="best")
    _save(fig, folder, "smoothing", written)


# ------------------------------------------------------------------------------------------------ equations

def _tex_lines(lhs: str, lines, dialect: str) -> str:
    if dialect == "latex":
        body = f"{lhs} &= {lines[0]}" + "".join(f" \\\\\n &\\quad {ln}" for ln in lines[1:])
        return f"\\begin{{aligned}}\n{body}\n\\end{{aligned}}"
    return f"{lhs} &= {lines[0]}" + "".join(f" \\\n &quad {ln}" for ln in lines[1:])


def write_equations(folder: Path, run: Run, protein: str, sites: list[str], table: pd.DataFrame, coeffs: pd.DataFrame,
                    sbml_path: Path, written: list, skipped: list) -> dict:
    """equations.tex (+ .pdf) of one protein from the run's SBML (sbmlode typeset; sbmlsim.report document)."""
    import libsbml
    from sbmlode import OdeSystem
    from sbmlsim.report.document import Document, Equation, Section, Table, p
    from sbmlsim.report.render import LaTeXRenderer, TypstRenderer

    from phoskintime.networkmodel.exchange.sbml import sid

    i = run.idx.proteins.index(protein)
    sl = run.idx.block(i)
    species = {run.model.state_map[k] for k in range(sl.start, sl.stop)}
    doc = libsbml.readSBMLFromFile(str(sbml_path))
    model = doc.getModel()
    rx_ids = set()
    for r in model.getListOfReactions():
        parts = {x.getSpecies() for x in list(r.getListOfReactants()) + list(r.getListOfProducts())}
        if parts & species:
            rx_ids.add(r.getId())
    kin = sorted({k for k in coeffs["kinase"]}) if len(coeffs) else []
    wanted = ({sid(x, protein) for x in ("Ptotal", "TFinput", "q", "synth", "A", "B", "C", "D", "E")}
              | {sid("S", protein, s) for s in run.idx.sites[i]} | {sid("Dp", protein, s) for s in run.idx.sites[i]}
              | {sid("Kt", k) for k in kin})
    system = OdeSystem.from_sbml(str(sbml_path))
    ts = {d: system.typeset(d) for d in ("latex", "typst")}

    def eqs(attr, keep):
        out = []
        for a, b in zip(getattr(ts["latex"], attr), getattr(ts["typst"], attr)):
            if a.variable is not None and keep(a.variable.sid):
                out.append(Equation(_tex_lines(a.lhs, a.lines, "latex"), _tex_lines(b.lhs, b.lines, "typst")))
        return tuple(out)

    odes = eqs("odes", lambda s: s in species)
    assigns = eqs("assignments", lambda s: s in wanted)
    rates = tuple(Equation(_tex_lines(a.symbol, a.lines, "latex"), _tex_lines(b.symbol, b.lines, "typst"))
                  for a, b in zip(ts["latex"].reactions, ts["typst"].reactions) if a.variable.sid in rx_ids)
    qcols = [c for c in table.columns if c.startswith("q")]
    rows = tuple(tuple([r["parameter"], f"{r['best_fit']:.4g}"] + [f"{r[c]:.4g}" for c in qcols])
                 for _, r in table.iterrows())
    crow = tuple((r["site"], r["kinase"], f"{r['W']:.4g}", f"{r['c_k_best_fit']:.4g}") for _, r in coeffs.iterrows())
    blocks = [p(f"Model equations of {protein} from the run's SBML model ({sbml_path.name}; written by sbmlode, "
                "typeset with sbmlsim.report). The kinase inputs K_k(t) are the PCHIP drive through the observed "
                "kinase fold changes (their piecewise polynomials are left out); Kt_k = c_k K_k.")]
    blocks.append(Section("Differential equations", odes or (p("none"),), level=1, label="sec:odes"))
    blocks.append(Section("Reaction rates", rates or (p("none"),), level=1, label="sec:rates"))
    blocks.append(Section("Assignment rules", assigns or (p("none"),), level=1, label="sec:rules"))
    tables = [Table((p("Fitted parameters: best fit and quantiles over the draws used").content),
                    tuple(["parameter", "best fit"] + qcols), rows or (tuple(["none", ""] + [""] * len(qcols)),),
                    label="tab:params")]
    if crow:
        tables.append(Table(p("Kinase → site coefficients W (the drive S = Σ_k W c_k K_k)").content,
                            ("site", "kinase", "W", "c_k best fit"), crow, label="tab:coeffs"))
    blocks.append(Section("Parameters", tuple(tables), level=1, label="sec:params"))
    document = Document(f"PhosKinTime fitted equations: {protein}", tuple(blocks))
    tex = folder / "equations.tex"
    tex.write_text(LaTeXRenderer().render_standalone(document), encoding="utf-8")
    written.append(str(tex))
    rec = {"tex": str(tex), "pdf": None, "engine": None, "n_odes": len(odes), "n_rates": len(rates),
           "n_assignments": len(assigns)}
    engine = shutil.which("pdflatex")
    if engine:
        ok = True
        for _ in range(2):  # longtable needs two passes
            proc = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=folder,
                                  capture_output=True, text=True, timeout=300)
            ok = ok and proc.returncode == 0
        for ext in (".aux", ".log", ".out"):
            (folder / f"equations{ext}").unlink(missing_ok=True)
        if ok and (folder / "equations.pdf").is_file():
            rec.update(pdf=str(folder / "equations.pdf"), engine="pdflatex")
            written.append(rec["pdf"])
        else:
            skipped.append({"what": f"equations.pdf of {protein}", "why": f"pdflatex failed: {proc.stdout[-400:]}"})
        return rec
    try:
        from sbmlsim.report.render import compile_pdf  # typst, through sbmlsim

        typ = folder / "equations.typ"
        typ.write_text(TypstRenderer().render(document), encoding="utf-8")
        compile_pdf(typ, folder / "equations.pdf")
        rec.update(pdf=str(folder / "equations.pdf"), engine="typst")
        written.append(rec["pdf"])
    except Exception as err:  # noqa: BLE001
        skipped.append({"what": f"equations.pdf of {protein}",
                        "why": f"no pdflatex on PATH and typst unavailable or failed ({err})"})
    return rec


# ------------------------------------------------------------------------------------------------ the ensemble

def _site_series(run: Run, i: int, s, row: int) -> str:
    """The series name of a phospho row: ``site <site>``, and a row with a State (data.io) ``site <site> [<state>]``
    (its pattern: ``model.observables.row_pattern``)."""
    name = f"site {run.idx.sites[i][int(s[row])]}"
    kinds = run.ld.get("pattern_pho") if hasattr(run.ld, "get") else None
    if kinds is None or int(kinds[row]) < 0:
        return name
    pat = run.ld["pho_patterns"][int(kinds[row])]
    return f"{name} [{'+'.join(f'{run.idx.sites[i][k]}:{st[0]}' for k, st in pat)}]"


def _observed(run: Run, protein: str) -> dict:
    """{series name: (times_h, observed fold changes)} of a protein."""
    i = run.idx.proteins.index(protein)
    out: dict[str, tuple] = {}
    for m, (key, _) in LAYER_KEYS.items():
        if f"obs_{key}" not in run.ld:
            continue
        p = np.asarray(run.ld[f"p_{key}"], dtype=int)
        t = np.asarray(run.ld[f"t_{key}"], dtype=int)
        o = np.asarray(run.ld[f"obs_{key}"], dtype=float)
        s = np.asarray(run.ld["s_pho"], dtype=int) if m == "phospho" else np.zeros_like(p)
        for row in np.flatnonzero(p == i):
            name = {"mrna": "mRNA", "protein": "protein"}.get(m) or _site_series(run, i, s, row)
            out.setdefault(name, ([], []))
            out[name][0].append(run.times[t[row]] / 60.0)
            out[name][1].append(o[row])
    return out


def _smoothing_rows(run: Run, protein: str, preds_best: dict, preds: list, sigmas: list, quantiles, rng):
    """smoothing.csv rows of a protein: the observations and the model at the observed times over the draws."""
    from phoskintime.networkmodel.data.baselines import fc_floor_of

    FC_FLOOR = fc_floor_of(run.ld)  # noqa: N806 (the run's fc_floor)
    i = run.idx.proteins.index(protein)
    rows = []
    for m, (key, _) in LAYER_KEYS.items():
        if m not in preds_best:
            continue
        p = np.asarray(run.ld[f"p_{key}"], dtype=int)
        t = np.asarray(run.ld[f"t_{key}"], dtype=int)
        s = np.asarray(run.ld["s_pho"], dtype=int) if m == "phospho" else np.zeros_like(p)
        sel = np.flatnonzero(p == i)
        if sel.size == 0:
            continue
        pb, obs, w = (np.asarray(x, dtype=float) for x in preds_best[m])
        D = np.array([d[m][0] if d is not None else np.full(pb.shape, np.nan) for d in preds])
        q = quantile_band(D[:, sel], quantiles) if D.size else np.full((len(quantiles), sel.size), np.nan)
        pred_q = None
        sig = [sg.get(m) if sg is not None else None for sg in sigmas]
        if D.size and all(x is not None for x in sig):
            sd = np.asarray(sig, dtype=float)[:, None] / np.sqrt(np.maximum(w[sel], EPS))[None, :]
            z = rng.standard_normal(sd.shape)
            pred_q = quantile_band(np.exp(np.log(np.maximum(D[:, sel], FC_FLOOR)) + sd * z), quantiles)
        med = int(np.argmin(np.abs(np.asarray(quantiles) - 0.5)))
        for k, r in enumerate(sel):
            name = {"mrna": "mRNA", "protein": "protein"}.get(m) or _site_series(run, i, s, r)
            row = {"protein": protein, "series": name, "layer": m, "time_min": float(run.times[t[r]]),
                   "observed": float(obs[r]), "weight": float(w[r]), "model__best_fit": float(pb[r])}
            for j, qq in enumerate(quantiles):
                row[f"model__{qlabel(qq)}"] = float(q[j, k])
            if pred_q is not None:
                for j, qq in enumerate(quantiles):
                    row[f"predictive__{qlabel(qq)}"] = float(pred_q[j, k])
            mq = float(q[med, k])
            row["residual"] = float(obs[r]) - mq
            row["log_residual"] = (math.log(obs[r]) - math.log(mq)) if obs[r] > 0 and mq > 0 else float("nan")
            rows.append(row)
    return rows


def _sigmas(run: Run, raw) -> dict | None:
    """{modality: σ_m} from θ (estimated σ only), else None; None also when a layer's noise is not normal on log
    (observation model "likelihood": the predictive band below draws ln-normal noise)."""
    nz = getattr(run.problem, "noise", None)
    if nz is not None and not getattr(nz, "gaussian_log", True):
        return None
    phys = np.asarray(run.P.to_physical_np(np.asarray(raw, dtype=float)), dtype=float)
    out = {}
    for m in LAYER_KEYS:
        nm = f"sigma[{m}]"
        if nm not in run.names:
            return None
        out[m] = float(phys[run.names.index(nm)])
    return out


def run_ensemble(run_dir, settings: dict, out_dir=None, *, conf_paths: dict | None = None, log=None) -> dict:
    """The ensemble of a finished run (see the module docstring); returns the methods-and-diagnostics record."""
    from phoskintime.networkmodel.fit.objective_np import predict_observables

    t_start = time.time()
    log_ = log.info if log is not None else (lambda *_a, **_k: None)
    run_dir = Path(run_dir).resolve()
    out = Path(out_dir) if out_dir else run_dir / "analysis" / "ensemble"
    out.mkdir(parents=True, exist_ok=True)
    outputs = list(settings["outputs"])
    quantiles = sorted(float(q) for q in settings["quantiles"])
    skipped: list[dict] = []
    written: list[str] = []

    run = Run(run_dir)
    idx = run.idx
    if settings["proteins"] == "all":
        if settings["source"] == "mcmc" and not (run_dir / "mcmc" / "network").is_dir():
            proteins = [g for g in idx.proteins if (run_dir / "mcmc" / g / "posterior_samples.csv").is_file()]
            if not proteins:
                raise EnsembleError(f"source = \"mcmc\": no protein of the run has MCMC draws in {run_dir / 'mcmc'}")
        else:
            proteins = list(idx.proteins)
    else:
        proteins = list(settings["proteins"])
        bad = [g for g in proteins if g not in idx.proteins]
        if bad:
            raise EnsembleError(f"proteins {bad} are not in the run's network; it has {list(idx.proteins)}")
    sites_req = settings["sites"]
    if sites_req != "all":
        known = {str(s) for g in proteins for s in idx.sites[idx.proteins.index(g)]}
        bad = [s for s in sites_req if s not in known]
        if bad:
            raise EnsembleError(f"sites {bad} are not sites of {proteins}; they have {sorted(known)}")

    t0 = float(run.times[0])
    positive = run.times[run.times > t0] - t0
    H = 60.0 * float(settings["horizon_h"])
    grid = time_grid(t0, H, int(settings["n_points"]), settings["spacing"],
                     float(positive[0]) if positive.size else None)
    T = grid.size
    thin_idx = np.unique(np.linspace(0, T - 1, min(T, PLOT_POINTS)).astype(int))
    sources = draw_sources(run_dir, settings["source"], proteins)
    sbml_path = run_dir / "problem" / "petab_v1" / "model.xml"
    rng_noise = np.random.default_rng(int(settings["seed"]) + 1)

    record = {"run": str(run_dir), "out": str(out), "config": conf_paths or {}, "settings": dict(settings),
              "source": settings["source"], "proteins": proteins, "seed": int(settings["seed"]),
              "grid": {"t0_min": t0, "horizon_h": float(settings["horizon_h"]), "end_min": float(grid[-1]),
                       "n_points": T, "spacing": settings["spacing"],
                       "first_positive_offset_min": float(grid[1] - grid[0]), "chunk_points": int(settings["chunk_points"]),
                       "n_chunks": len(chunks(T, settings["chunk_points"])), "plot_points": int(thin_idx.size),
                       "last_data_time_min": float(run.times[-1])},
              "tolerances": dict(run.tol), "drive_extrapolation": run.drive_extrapolation,
              "parameterisation": run.P.get_mode() if hasattr(run.P, "get_mode") else None,
              "observation_model": str(getattr(run.sys, "observation_model", "")),
              "versions": _versions(), "draw_sets": [], "skipped": skipped, "written": written,
              "notes": ["Bands are quantiles over the draws of the model fold change (no observation noise); the "
                        "smoothing table adds posterior-predictive quantiles with the noise σ_m/√w when σ is "
                        "estimated (log_fc_gaussian).",
                        "Chunks restart the integrator from each draw's state at the end of the previous chunk; "
                        "the values agree with one pass within the ODE tolerances.",
                        "Under source = mcmc with scope protein, the draws are the protein's conditional posterior: "
                        "every other parameter stays at the best fit.",
                        f"Beyond the last data time ({run.times[-1]:g} min) the kinase drive follows "
                        f"drive_extrapolation = {run.drive_extrapolation!r} (model extrapolation)."]}

    for src, prots in sources.items():
        df = pd.read_csv(src)
        rows = select_draws(len(df), int(settings["n_draws"]), int(settings["seed"]))
        raws, cols = draws_to_raw(df, rows, run.names, run.theta_hat, run.P.to_raw_np)
        raws = np.vstack([run.theta_hat[None, :], raws])  # draw 0: the best fit
        D = raws.shape[0]
        log_(f"[ensemble] {src}: {D - 1} draws for {prots}, {T} points in chunks of {settings['chunk_points']}")
        series = Series(run, prots, sites_req, skipped)
        ns = len(series.items)
        mem = (D * min(T, int(settings["chunk_points"])) * ns * 8)
        # per draw: initial state, baseline rows, observables at the observed times
        y_state = np.full((D, run.n_state), np.nan)
        bases, preds, sigmas, ok = [None] * D, [None] * D, [None] * D, np.zeros(D, bool)
        params, failures = [None] * D, []
        for d in range(D):
            try:
                _, Yg = run.obj.trajectory(raws[d])
                if not np.all(np.isfinite(Yg)):
                    raise RuntimeError("no accepted initial state / non-finite trajectory")
                y_state[d] = Yg[0]
                bases[d] = {m: Yg[run.base[m]] for m in LAYER_KEYS}
                preds[d] = predict_observables(Yg, run.ld, run.problem.data_mode)
                sigmas[d] = _sigmas(run, raws[d])
                params[d] = run.params(raws[d])
                ok[d] = True
            except Exception as err:  # noqa: BLE001  (a failed draw is recorded and left out)
                failures.append({"draw": d - 1, "row": int(rows[d - 1]) if d else None, "stage": "initial",
                                 "error": str(err)[:300]})
        if not ok[0]:
            raise EnsembleError(f"the best fit θ̂ cannot be simulated: {failures[0]['error']}")
        # network PCA basis from the best fit on the thinned grid
        pca = None
        if "phase" in outputs:
            with run.sys.hold():     # update and the simulation that reads it are one section (`System.hold`)
                run.sys.update(**params[0])
                nominal = run.simulate(grid[thin_idx], y_state[0], [])[:, : run.n_state]
            pca = pca_basis(nominal)
        thin_vals = np.full((D, thin_idx.size, ns), np.nan)
        thin_pcs = np.full((D, thin_idx.size, PCA_COMPONENTS), np.nan)
        plot_q = np.full((len(quantiles), thin_idx.size, ns), np.nan)
        files = {}
        for ci, sl in enumerate(chunks(T, int(settings["chunk_points"]))):
            a, b = sl.start, sl.stop
            ts = grid[a:b] if a == 0 else grid[a - 1:b]
            arr = np.full((D, b - a, ns), np.nan)
            for d in np.flatnonzero(ok):
                try:
                    # one draw's parameters and its simulation, held together: a second updater between the two
                    # would have this draw integrated with another draw's parameters and nothing would raise
                    with run.sys.hold():
                        run.sys.update(**params[d])
                        res = run.simulate(ts, y_state[d], series.extra)
                        weights = run.sys.W_global.tocsr()
                    if a > 0:
                        res = res[1:]
                    if not np.all(np.isfinite(res[:, : run.n_state])):
                        raise RuntimeError("non-finite states")
                    y_state[d] = res[-1, : run.n_state]
                    arr[d] = series.values(run, res, bases[d], weights)
                    in_chunk = (thin_idx >= a) & (thin_idx < b)
                    if in_chunk.any() and pca is not None:
                        thin_pcs[d, in_chunk] = project(res[thin_idx[in_chunk] - a, : run.n_state], *pca[:4])
                except Exception as err:  # noqa: BLE001
                    ok[d] = False
                    arr[d] = np.nan
                    failures.append({"draw": int(d) - 1, "row": int(rows[d - 1]) if d else None,
                                     "stage": f"chunk {ci}", "error": str(err)[:300]})
                    if d == 0:
                        raise EnsembleError(f"the best fit θ̂ failed in chunk {ci}: {err}") from err
            in_chunk = (thin_idx >= a) & (thin_idx < b)
            thin_vals[:, in_chunk] = arr[:, thin_idx[in_chunk] - a]
            if D > 1:
                plot_q[:, in_chunk] = quantile_band(arr[1:, thin_idx[in_chunk] - a], quantiles)
            for g in prots:
                for kind in ("bands", "flux"):
                    if kind not in outputs or not series.by_protein[g][kind]:
                        continue
                    sel = series.by_protein[g][kind]
                    frame = band_frame(grid[a:b], arr[0][:, sel], arr[1:][:, :, sel],
                                       [series.names[j] for j in sel], quantiles)
                    path = out / g / f"{kind}.csv"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    frame.to_csv(path, mode="w" if ci == 0 else "a", header=ci == 0, index=False)
                    files[str(path)] = True
        written.extend(files)
        n_ok = int(ok[1:].sum())
        rec = {"file": src, "proteins": prots, "rows_available": int(len(df)), "n_draws_requested":
               int(settings["n_draws"]), "rows_used": rows.tolist(), "sampled_parameters": cols,
               "draws_simulated": int(D - 1), "draws_ok": n_ok, "failures": failures,
               "series": series.names, "sbml_selections": series.extra,
               "memory_per_chunk_bytes": int(mem)}
        if n_ok == 0 and D > 1:
            skipped.append({"what": f"bands of {prots}", "why": "every draw failed; only the best fit is written"})
        record["draw_sets"].append(rec)
        pd.DataFrame(df.iloc[rows][cols].to_numpy(), columns=cols).assign(row=rows) \
            .to_csv(out / f"draws_used_{Path(src).parent.name}.csv", index=False)
        written.append(str(out / f"draws_used_{Path(src).parent.name}.csv"))

        # ---- per protein outputs
        th = grid[thin_idx] / 60.0
        for g in prots:
            folder = out / g
            folder.mkdir(parents=True, exist_ok=True)
            obs = _observed(run, g)
            groups = series.by_protein[g]
            if "bands" in outputs:
                sel = groups["bands"]
                figure_bands(folder, g, [series.names[j] for j in sel], th, thin_vals[0][:, sel], plot_q[:, :, sel],
                             quantiles, obs, settings["spacing"], f"{g}: posterior bands ({n_ok} draws, "
                             f"{settings['source']})", "fold change", written, "bands")
            if "flux" in outputs:
                sel = groups["flux"]
                if sel:
                    figure_bands(folder, g, [series.names[j] for j in sel], th, thin_vals[0][:, sel],
                                 plot_q[:, :, sel], quantiles, {}, settings["spacing"],
                                 f"{g}: kinase drive S(t) (1/min) and phosphorylation flux ({n_ok} draws)",
                                 "drive (1/min) or flux", written, "flux")
                else:
                    skipped.append({"what": f"flux of {g}", "why": "the protein has no chosen site"})
            if "phase" in outputs:
                sel = groups["phase"]
                names = [series.names[j] for j in sel]
                okd = np.flatnonzero(ok)
                frame = []
                for d in okd:
                    f = pd.DataFrame(thin_vals[d][:, sel], columns=[f"{n} FC" for n in names])
                    for c in range(PCA_COMPONENTS):
                        f[f"PC{c + 1}"] = thin_pcs[d, :, c]
                    f.insert(0, "time_h", th)
                    f.insert(0, "time_min", grid[thin_idx])
                    f.insert(0, "draw", int(d) - 1)
                    frame.append(f)
                p = folder / "phase_trajectories.csv"
                pd.concat(frame).to_csv(p, index=False)
                written.append(str(p))
                pairs = {}
                if "mRNA" in obs and "protein" in obs:
                    common = sorted(set(obs["mRNA"][0]) & set(obs["protein"][0]))
                    mo, po = dict(zip(*obs["mRNA"])), dict(zip(*obs["protein"]))
                    pairs[("mRNA", "protein")] = ([mo[t] for t in common], [po[t] for t in common])
                sites_g = series.sites[g]
                for ia, sa in enumerate(sites_g):
                    for sb in sites_g[ia + 1:]:
                        A, B = obs.get(f"site {sa}"), obs.get(f"site {sb}")
                        if A and B:
                            da, db = dict(zip(*A)), dict(zip(*B))
                            common = sorted(set(da) & set(db))
                            pairs[(f"site {sa}", f"site {sb}")] = ([da[t] for t in common], [db[t] for t in common])
                figure_phase(folder, g, names, thin_vals[okd][:, :, sel], len(okd) - 1, sites_g, pairs, written)
                center, std, variable, basis, explained = pca
                pd.DataFrame({"state": run.model.state_map, "center": center, "scale": std, "variable": variable,
                              **{f"PC{c + 1}": basis[:, c] for c in range(PCA_COMPONENTS)}}) \
                    .to_csv(folder / "network_pca_loadings.csv", index=False)
                written.append(str(folder / "network_pca_loadings.csv"))
                figure_pca(folder, g, thin_pcs[okd], explained, written)
                rec.setdefault("pca_explained_variance", explained.tolist())
            if "smoothing" in outputs:
                okl = [preds[d] if ok[d] else None for d in range(1, D)]
                sgl = [sigmas[d] if ok[d] else None for d in range(1, D)]
                rows_s = _smoothing_rows(run, g, preds[0], okl, sgl, quantiles, rng_noise)
                if rows_s:
                    tab = pd.DataFrame(rows_s)
                    tab.to_csv(folder / "smoothing.csv", index=False)
                    written.append(str(folder / "smoothing.csv"))
                    figure_smoothing(folder, g, tab, quantiles, written)
                    if not any(c.startswith("predictive__") for c in tab.columns):
                        skipped.append({"what": f"smoothing predictive quantiles of {g}",
                                        "why": "σ_m is not estimated in θ (observation model or noise_sigma)"})
                else:
                    skipped.append({"what": f"smoothing of {g}", "why": "the protein has no observations"})
            if "equations" in outputs:
                tab = _parameter_table(run, g, raws[1:][ok[1:]], quantiles)
                coeffs = _coefficients(run, g, series.sites[g])
                tab.to_csv(folder / "fitted_parameters.csv", index=False)
                coeffs.to_csv(folder / "kinase_site_coefficients.csv", index=False)
                written.extend([str(folder / "fitted_parameters.csv"), str(folder / "kinase_site_coefficients.csv")])
                src_sbml = sbml_path
                if not src_sbml.is_file():
                    src_sbml = folder / "simulation_model.xml"
                    src_sbml.write_text(run.model.sbml, encoding="utf-8")
                    skipped.append({"what": "the run's PEtab SBML", "why": f"{sbml_path} is missing; the equations "
                                    "use the simulation's SBML model (written as simulation_model.xml)"})
                try:
                    rec.setdefault("equations", {})[g] = write_equations(folder, run, g, series.sites[g], tab, coeffs,
                                                                         src_sbml, written, skipped)
                except Exception as err:  # noqa: BLE001
                    skipped.append({"what": f"equations of {g}", "why": f"{type(err).__name__}: {err}"})
    record["sbml"] = str(sbml_path) if sbml_path.is_file() else None
    record["wall_s"] = round(time.time() - t_start, 2)
    p = out / "methods_and_diagnostics.json"
    p.write_text(json.dumps(record, indent=1, default=_json_default), encoding="utf-8")
    log_(f"[ensemble] wrote {len(written)} files to {out} ({record['wall_s']} s)")
    return record


def _parameter_table(run: Run, protein: str, raws, quantiles) -> pd.DataFrame:
    """The protein's rate parameters (and the c_k of the kinases on its sites): best fit and quantiles over the
    draws (physical values)."""
    i = run.idx.proteins.index(protein)
    names = [n for n in run.names if n.endswith(f"[{protein}]") and not n.startswith("sigma")]
    names += [n for n in run.names if n.startswith("Dp_i[") and n[5:-1] in {f"{protein}_{s}" for s in run.idx.sites[i]}]
    W = run.sys.W_global.tocsr()
    kin = sorted({run.idx.kinases[int(k)] for j in range(len(run.idx.sites[i]))
                  for k in W.getrow(int(run.idx.offset_s[i]) + j).indices})
    names += [f"c_k[{k}]" for k in kin if f"c_k[{k}]" in run.names]
    cols = [run.names.index(n) for n in names]
    best = np.asarray(run.P.to_physical_np(run.theta_hat), dtype=float)[cols]
    rows = {"parameter": names, "best_fit": best}
    if len(raws):
        phys = np.asarray(run.P.to_physical_np(np.asarray(raws, dtype=float)), dtype=float)[:, cols]
        q = quantile_band(phys, quantiles)
        for k, qq in enumerate(quantiles):
            rows[qlabel(qq)] = q[k]
    else:
        for qq in quantiles:
            rows[qlabel(qq)] = np.full(len(names), np.nan)
    return pd.DataFrame(rows)


def _coefficients(run: Run, protein: str, sites: list[str]) -> pd.DataFrame:
    i = run.idx.proteins.index(protein)
    W = run.sys.W_global.tocsr()
    all_sites = [str(s) for s in run.idx.sites[i]]
    phys = np.asarray(run.P.to_physical_np(run.theta_hat), dtype=float)
    rows = []
    for s in sites:
        r = W.getrow(int(run.idx.offset_s[i]) + all_sites.index(s))
        for k, w in zip(r.indices, r.data):
            kn = run.idx.kinases[int(k)]
            ck = phys[run.names.index(f"c_k[{kn}]")] if f"c_k[{kn}]" in run.names else float("nan")
            rows.append({"site": s, "kinase": kn, "W": float(w), "c_k_best_fit": float(ck)})
    return pd.DataFrame(rows, columns=["site", "kinase", "W", "c_k_best_fit"])


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _versions() -> dict:
    import importlib.metadata as md
    import platform

    out = {"python": platform.python_version()}
    try:
        from phoskintime.common.results import package_version

        out["phoskintime"] = package_version()
    except Exception:  # noqa: BLE001
        out["phoskintime"] = None
    for pkg in ("libroadrunner", "sbmlsim", "sbmlode", "python-libsbml", "numpy", "pandas", "matplotlib"):
        try:
            out[pkg] = md.version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = None
    return out


# ------------------------------------------------------------------------------------------------ command line

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="phoskintime analyze ensemble",
                                description="Dense posterior ensemble of a finished run: bands, phase portraits, "
                                            "flux, smoothing and equations ([analysis.ensemble] of --conf).")
    p.add_argument("--run", required=True, help="the run folder")
    p.add_argument("--conf", default=None, help="config file with [analysis.ensemble] (default: the repository's "
                                                "config.toml)")
    p.add_argument("--run-conf", default=None, help="the run's config file for the network model (default: "
                                                    "$PHOSKINTIME_NETWORKMODEL_CONFIG, else the --conf of the run's "
                                                    "command.txt, else --conf)")
    p.add_argument("--out", default=None, help="output folder (default: <run>/analysis/ensemble)")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from phoskintime.networkmodel.run import sections

    run = Path(a.run).resolve()
    if not (run / "model_spec").is_dir():
        raise SystemExit(f"{run} is not a finished run (no model_spec/)")
    conf = Path(a.conf).resolve() if a.conf else DEFAULT_CONF
    settings = sections.read(conf)["ensemble"]
    rconf = run_config(run, a.run_conf, conf).resolve()
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(rconf)  # before phoskintime.networkmodel.run.config is imported
    os.environ.setdefault("MPLBACKEND", "Agg")
    from phoskintime.config.logconf import setup_logger

    log = setup_logger()
    try:
        rec = run_ensemble(run, settings, a.out, conf_paths={"ensemble": str(conf), "run": str(rconf)}, log=log)
    except EnsembleError as err:
        log.error(str(err))
        print(f"error: {err}")
        return 2
    print(json.dumps({"out": rec["out"], "draw_sets": [{k: d[k] for k in ("file", "proteins", "draws_ok")}
                                                       for d in rec["draw_sets"]],
                      "skipped": rec["skipped"]}, indent=1, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
