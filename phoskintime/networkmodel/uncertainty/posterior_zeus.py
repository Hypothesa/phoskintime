"""MCMC posterior of a finished fit with zeus (ensemble slice sampling; owner decision UPSTREAM_ZEUS_MCMC_PLAN).

**Target** (settled; KNOWN_ISSUES V28): log p(ℓ) = −(the run's objective at θ = exp ℓ), −∞ outside the ln bounds;
ℓ = ln θ, the normal prior on ℓ, no Jacobian term, so the fit's MAP, the Laplace posterior (``posterior_sbmlsim``)
and this sampler describe one density. The objective is PhosKinTime's own (``Problem.value``: the SBML model in
roadrunner, the data term of ``log_fc_gaussian`` and the prior). Allowed only with ``observation_model =
"log_fc_gaussian"`` and a priors file in mode "likelihood" or "none" (a "penalty" prior is a regulariser, not a
log-density). Before sampling, the target at θ̂ must equal minus the fit's recorded best objective (relative 1e-8).

**Scope** (``[networkmodel.posterior.mcmc]``): "protein" samples one protein's own estimated parameters (A, B, C, D,
E, its Dp, its c_k when it is a kinase; σ_m are shared and stay at θ̂) with every other parameter at θ̂ (a conditional
posterior), one job per protein of ``proteins``; "network" samples every estimated parameter jointly ("all" stands
for that one job). Every evaluation simulates the whole network.

**Start**: walkers from N(mean, start_scale² Σ) of the Laplace posterior (``<run>/posterior/posterior.json``), restricted
to the job's parameters; draws outside the bounds or with a non-finite density are drawn again.

**Seeds**: chain k (MPI rank r) draws everything from one ``numpy.random.Generator`` of seed + 1000 k + r: the start,
then the seeds of the global numpy and Python streams zeus draws from, set for the chain and restored after
(``zeus_streams``; KNOWN_ISSUES V63). One seed gives the same chains.

**Saving and resume**: each chain writes ``<run>/mcmc/<job>/chain_<k>_seg<s>.h5`` (``samples`` (steps, walkers,
dim), ``logprob``) every ``checkpoint_every`` steps (zeus ``SaveProgressCallback``). A rerun continues each chain from
its last saved walkers in a new segment; ``state.json`` records the settings, and a rerun with other settings is
refused.

**Stopping**: zeus callbacks: ``MinIterCallback(min_steps)``, ``AutocorrelationCallback`` (``convergence_act``,
``convergence_act_change``), split-R̂ below ``convergence_split_r`` (across chains under MPI, within the chain
otherwise), and ``max_steps``.

**Parallel**: without MPI, ``processes`` > 1 evaluates the walkers in a multiprocessing pool (spawned processes, each
building its own roadrunner model; zeus's multiprocessing route), and the chains run one after another. Under MPI,
``mpiexec -n N python -m phoskintime.networkmodel.uncertainty.posterior_zeus --run <run>`` (pixi task ``posterior-mcmc``):
``zeus.ChainManager(chains)`` splits the processes into ``chains`` chains, each with a pool of walker evaluations.

**Outputs** (``<run>/mcmc/<job>/``): posterior_samples.csv (θ and ℓ = ln θ, after burn-in and thinning, a ``chain``
column), posterior_summary.csv (the Laplace summary's columns plus ess, act, split_r), laplace_vs_mcmc.csv
(against the Laplace normal of the same target: conditional on the parameters held at θ̂ under scope "protein"),
diagnostics.json, corner.pdf/.png (ℓ; the Laplace 95 % ellipses on the 2-D panels; one figure per parameter group above
12 parameters), state.json. Entry points: ``run_mcmc``, ``main``.

See Also:
    - [zeus](https://github.com/minaskar/zeus) ([Karamanis et al. 2021](https://doi.org/10.1093/mnras/stab2867); [Karamanis and Beutler 2021](https://doi.org/10.1007/s11222-021-10038-2)):
      [docs](https://zeus-mcmc.readthedocs.io/en/latest/), [tutorial](https://zeus-mcmc.readthedocs.io/en/latest/cookbook.html)
    - [mpi4py](https://github.com/mpi4py/mpi4py) ([Dalcin and Fang 2021](https://doi.org/10.1109/MCSE.2021.3083216)):
      [docs](https://mpi4py.readthedocs.io/en/stable/), [tutorial](https://mpi4py.readthedocs.io/en/stable/tutorial.html)
    - [h5py](https://github.com/h5py/h5py):
      [docs](https://docs.h5py.org/en/stable/), [tutorial](https://docs.h5py.org/en/stable/quick.html)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.config.logconf import setup_logger

logger = setup_logger()

GROUP_ORDER = ("A_i", "B_i", "C_i", "D_i", "E_i", "Dp_i", "c_k", "tf_scale", "sigma")
CORNER_MAX = 12  # parameters per corner figure
CHI2_2_95 = 5.991464547107979  # chi-square(2) 95 % quantile (the Laplace ellipses)
REL_CHECK = 1e-8


# ----------------------------------------------------------------------------------------------- the run's density
_CACHE: dict = {}


def _problem(run_dir: str):
    """The run's rebuilt problem (one per process; roadrunner objects are not picklable, so every MPI process builds
    its own)."""
    key = str(Path(run_dir).resolve())
    if key not in _CACHE:
        from phoskintime.networkmodel.model import parameterisation as P
        from phoskintime.networkmodel.fit.problem import load_problem

        P.set_mode_from_run(Path(run_dir))
        _CACHE[key] = load_problem(Path(run_dir))
    return _CACHE[key]


@dataclass
class Layout:
    """The run's parameters in ℓ = ln θ: names, θ̂, the ln bounds and the free mask."""

    names: list
    ell_hat: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    free: np.ndarray
    raw_hat: np.ndarray


def layout(problem) -> Layout:
    from phoskintime.networkmodel.model import parameterisation as P

    names = list(problem.parameter_names)
    raw_hat = np.asarray(problem.theta_hat, dtype=float)
    phys = np.asarray(P.to_physical_np(raw_hat), dtype=float)
    lo = np.asarray(P.to_physical_np(np.asarray(problem.lower, float)), dtype=float)
    hi = np.asarray(P.to_physical_np(np.asarray(problem.upper, float)), dtype=float)
    fixed = np.asarray(getattr(problem, "fixed_mask", np.zeros(len(names), bool)), dtype=bool)
    n = len(names)
    fixed = fixed[:n] if fixed.size >= n else np.concatenate([fixed, np.zeros(n - fixed.size, bool)])
    with np.errstate(divide="ignore"):
        return Layout(names, np.log(phys[:n]), np.log(lo[:n]), np.log(hi[:n]), ~fixed & (hi[:n] > lo[:n]),
                      raw_hat)


class LogPosterior:
    """log p(ℓ_job) = −objective(θ̂ with the job's parameters at exp ℓ_job); −∞ outside the ln bounds or where the
    objective is not finite. Picklable (holds the run folder and the indices only)."""

    def __init__(self, run_dir, index):
        self.run_dir = str(run_dir)
        self.index = np.asarray(index, dtype=int)

    def __call__(self, ell):
        from phoskintime.networkmodel.model import parameterisation as P

        problem = _problem(self.run_dir)
        lay = _CACHE.setdefault(("layout", self.run_dir), layout(problem))
        ell = np.asarray(ell, dtype=float)
        if not np.all(np.isfinite(ell)) or np.any(ell < lay.lower[self.index]) or np.any(ell > lay.upper[self.index]):
            return -np.inf
        raw = lay.raw_hat.copy()
        raw[self.index] = np.asarray(P.to_raw_np(np.exp(ell), index=self.index), dtype=float)
        try:
            f = float(problem.value(raw))
        except Exception:  # noqa: BLE001  (a failed simulation is a point of zero density)
            return -np.inf
        return -f if np.isfinite(f) else -np.inf


def check_allowed(problem) -> None:
    """Refuse a run whose objective is not a log-density (see the module docstring)."""
    obs = str(getattr(problem.sys, "observation_model", "linear_fc_mse"))
    from phoskintime.networkmodel.fit.noise import is_likelihood

    if not is_likelihood(obs):
        raise ValueError("MCMC needs observation_model = \"log_fc_gaussian\" or \"likelihood\": the legacy data "
                         "term is not a likelihood (KNOWN_ISSUES N6).")
    prior = problem.prior
    if prior is not None and getattr(prior, "active", False) and prior.mode == "penalty":
        raise ValueError("MCMC needs a priors file in mode \"likelihood\" or \"none\": a \"penalty\" prior is a "
                         "regulariser, not a log-density, and exp(−penalty) has no probabilistic meaning.")
    if prior is not None and getattr(prior, "n_hyper", 0):
        raise ValueError("MCMC does not sample the pooling hyperparameters (fixed_tau).")


def job_index(lay: Layout, idx, job: str, scope: str) -> list[int]:
    """Indices of a job's parameters: a protein's own estimated ones (scope "protein") or every estimated one."""
    free = [i for i, f in enumerate(lay.free) if f]
    if scope == "network":
        return free
    sites = {g: set(map(str, idx.sites[i])) for i, g in enumerate(idx.proteins)}
    if job not in sites:
        raise ValueError(f"protein {job!r} is not in the run's network")
    # a protein's own parameters: every group's entry for it, its sites' and, for a kinase, its gain (named
    # parameters: any group of the model, by the entity in the name, not the fixed eight)
    own_entities = {job} | {f"{job}_{s}" for s in sites[job]}
    return [i for i in free if _entity(lay.names[i]) in own_entities and not str(lay.names[i]).startswith("sigma[")]


def _entity(name: str):
    """The entity of a parameter name ``group[entity]`` (None for a global one)."""
    name = str(name)
    return name[:-1].split("[", 1)[1] if "[" in name and name.endswith("]") else None


def jobs(problem, lay: Layout, settings: dict) -> dict[str, list[int]]:
    """{job name: parameter indices}: one per protein of ``proteins`` ("all": every protein with estimated
    parameters) under scope "protein", one job "network" otherwise. Proteins without estimated parameters are
    skipped (logged)."""
    if settings["scope"] == "network":
        return {"network": job_index(lay, problem.idx, "network", "network")}
    names = list(map(str, problem.idx.proteins)) if settings["proteins"] == "all" else list(settings["proteins"])
    out = {}
    for g in names:
        ix = job_index(lay, problem.idx, g, "protein")
        if ix:
            out[g] = ix
        else:
            logger.warning("[MCMC] %s has no estimated parameters; skipped.", g)
    return out


# --------------------------------------------------------------------------------------------------- the Laplace start
def laplace(run_dir: Path, lay: Layout, problem) -> tuple[np.ndarray, np.ndarray]:
    """The Laplace mean and covariance of ℓ in the run's parameter order (NaN / 0 where the Laplace posterior has no
    entry). Raises FileNotFoundError without ``posterior/posterior.json``."""
    from phoskintime.networkmodel.exchange.petab import name_map_of

    path = Path(run_dir) / "posterior" / "posterior.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: MCMC starts from the Laplace posterior ([networkmodel.posterior] "
                                "method = \"laplace\" or \"mcmc\" runs it).")
    post = json.loads(path.read_text(encoding="utf-8"))
    inv = {v: k for k, v in name_map_of(problem).items()}
    pos = {n: i for i, n in enumerate(lay.names)}
    n = len(lay.names)
    mean, cov = np.full(n, np.nan), np.zeros((n, n))
    where = []
    for j, pid in enumerate(post["pids"]):
        base = pid[3:] if pid.startswith("ln_") else pid
        name = inv.get(base) or (f"sigma[{base[6:]}]" if base.startswith("sigma_") else None)
        if name in pos:
            where.append((j, pos[name]))
            v = float(post["values"][j])
            mean[pos[name]] = v if pid.startswith("ln_") else math.log(v)
    C = np.asarray(post["covariance"], dtype=float)
    for a, ia in where:
        for b, ib in where:
            cov[ia, ib] = C[a, b]
    return mean, cov


def conditional_laplace(mean_all, cov_all, index, lay: Layout) -> tuple[np.ndarray, np.ndarray, str]:
    """The Laplace normal of a job's parameters J as the sampler targets them: conditional on every other estimated
    parameter K at θ̂ (scope "protein": μ_J + Σ_JK Σ_KK⁻¹ (ℓ̂_K − μ_K), Σ_JJ − Σ_JK Σ_KK⁻¹ Σ_KJ), or the joint one when
    J holds every covered parameter (scope "network"). Returns (mean, cov, "conditional" | "joint")."""
    index = list(index)
    covered = [i for i in range(len(lay.names)) if lay.free[i] and np.isfinite(mean_all[i])]
    K = [i for i in covered if i not in set(index)]
    mean, cov = mean_all[index].copy(), cov_all[np.ix_(index, index)].copy()
    if not K:
        return mean, cov, "joint"
    J = [i for i in index if np.isfinite(mean_all[i])]
    pos = [index.index(i) for i in J]
    S_JK, S_KK = cov_all[np.ix_(J, K)], cov_all[np.ix_(K, K)]
    A = np.linalg.lstsq(S_KK, S_JK.T, rcond=None)[0].T  # Σ_JK Σ_KK⁻¹
    mean[pos] = mean_all[J] + A @ (lay.ell_hat[K] - mean_all[K])
    cov[np.ix_(pos, pos)] = cov_all[np.ix_(J, J)] - A @ S_JK.T
    cov = 0.5 * (cov + cov.T)
    return mean, cov, "conditional"


def start_ball(target, mean, cov, lower, upper, nwalkers: int, scale: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Walkers from N(mean, scale² cov) inside the bounds with a finite density (``target`` evaluated)."""
    d = mean.size
    cov = np.asarray(cov, float) * float(scale) ** 2 + np.eye(d) * 1e-16
    X, Z = np.empty((nwalkers, d)), np.empty(nwalkers)
    k, tries = 0, 0
    while k < nwalkers:
        tries += 1
        if tries > 200 * nwalkers:
            raise RuntimeError("could not draw starting walkers with a finite density inside the bounds")
        x = rng.multivariate_normal(mean, cov, method="eigh")
        if np.any(x < lower) or np.any(x > upper):
            continue
        z = target(x)
        if np.isfinite(z):
            X[k], Z[k] = x, z
            k += 1
    return X, Z


# ------------------------------------------------------------------------------------------------- one chain, resumable
@contextmanager
def _as_is():
    yield


@contextmanager
def zeus_streams(rng, steps_done: int = 0):
    """Seed the two global streams zeus draws from, from ``rng``, for the length of the block, and put them back after.

    zeus (2.5) takes no generator: its sampler and moves draw from numpy's legacy global stream (``np.random``), and
    ``DifferentialMove`` picks its walker pairs with Python's ``random.sample`` (KNOWN_ISSUES V63: that unseeded stream
    made two runs with one seed differ). Both are seeded here from two draws of the chain's generator and the number
    of steps already saved (a resumed chain continues with other draws than its first segment), and restored on exit,
    so a run depends on its seed only and leaves the caller's global streams as it found them.
    """
    np_state, py_state = np.random.get_state(), random.getstate()
    a, b = (int(x) for x in rng.integers(0, 2 ** 63, size=2))
    np.random.seed(np.random.SeedSequence([a, int(steps_done)]).generate_state(4))
    random.seed(np.random.SeedSequence([b, int(steps_done)]).generate_state(1, dtype=np.uint64)[0].item())
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def _segments(folder: Path, k: int) -> list[Path]:
    return sorted(folder.glob(f"chain_{k}_seg*.h5"), key=lambda p: int(p.stem.split("seg")[1]))


def read_chain(folder: Path, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The saved samples (steps, walkers, dim) and log-probabilities (steps, walkers) of chain ``k``, all segments."""
    import h5py

    xs, ys = [], []
    for p in _segments(folder, k):
        with h5py.File(p, "r") as h:
            xs.append(np.asarray(h["samples"]))
            ys.append(np.asarray(h["logprob"]))
    if not xs:
        return np.empty((0, 0, 0)), np.empty((0, 0))
    return np.concatenate(xs), np.concatenate(ys)


def run_chain(target, folder: Path, k: int, *, X0, Z0, nwalkers: int, settings: dict, pool=None,
              chainmanager=None, rng=None) -> dict:
    """Run (or continue) chain ``k``; returns steps run now, the stop reason and zeus's counters. With ``rng`` (a
    ``numpy.random.Generator``), zeus's random draws come from it (``zeus_streams``); without, from the global
    streams as they are."""
    import zeus
    from zeus import callbacks as cb

    done, _ = read_chain(folder, k)
    steps_done = int(done.shape[0]) if done.size else 0
    if steps_done:  # resume from the last saved walkers
        x_last, z_last = read_chain(folder, k)
        X0, Z0 = x_last[-1], z_last[-1]
    remaining = int(settings["max_steps"]) - steps_done
    if remaining <= 0:
        return {"steps_now": 0, "steps_total": steps_done, "stopped_by": "max_steps (earlier run)"}
    seg = len(_segments(folder, k))
    moves = [zeus.moves.DifferentialMove()] if settings["moves"] == "differential" else \
        [(zeus.moves.DifferentialMove(), 0.8), (zeus.moves.GlobalMove(), 0.2)]
    sampler = zeus.EnsembleSampler(nwalkers, X0.shape[1], target, pool=pool, light_mode=bool(settings["light_mode"]),
                                   moves=moves, mu=1e3 if not steps_done else 1.0, verbose=False)
    every = int(settings["checkpoint_every"])
    r_cb = cb.ParallelSplitRCallback(ncheck=every, epsilon=float(settings["convergence_split_r"]),
                                     discard=float(settings["burn_in"]), chainmanager=chainmanager) \
        if chainmanager is not None else cb.SplitRCallback(ncheck=every, epsilon=float(settings["convergence_split_r"]),
                                                           discard=float(settings["burn_in"]))
    callbacks = [cb.SaveProgressCallback(str(folder / f"chain_{k}_seg{seg}.h5"), ncheck=every),
                 cb.MinIterCallback(nmin=max(1, int(settings["min_steps"]) - steps_done)),
                 cb.AutocorrelationCallback(ncheck=every, dact=float(settings["convergence_act_change"]),
                                            nact=int(settings["convergence_act"]), discard=float(settings["burn_in"])),
                 r_cb]
    t0 = time.perf_counter()
    # zeus's own progress bar, one per chain (owner's choice, 2026-12-18): a chain can run for hours
    with zeus_streams(rng, steps_done) if rng is not None else _as_is():
        sampler.run_mcmc(X0, nsteps=remaining, log_prob0=Z0, progress=True, callbacks=callbacks)
    steps_now = int(sampler.get_chain().shape[0])
    stopped = "convergence" if steps_now < remaining else "max_steps"
    saved = read_chain(folder, k)[0]
    return {"steps_now": steps_now, "steps_total": int(saved.shape[0]) if saved.size else 0, "stopped_by": stopped,
            "ncall": int(sampler.ncall), "efficiency": float(sampler.efficiency),
            "wall_seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------------------------------------------------- summaries
def split_rhat(chains: list[np.ndarray]) -> np.ndarray:
    """Split-R̂ per parameter over chains (each (steps, walkers, dim), after burn-in): every chain's walker means
    split in halves (Gelman et al., BDA3 11.4)."""
    parts = []
    for c in chains:
        m = c.mean(axis=1)  # (steps, dim): the ensemble mean per step
        h = m.shape[0] // 2
        if h >= 2:
            parts += [m[:h], m[h:2 * h]]
    if len(parts) < 2:
        return np.full(chains[0].shape[-1], np.nan)
    n = min(p.shape[0] for p in parts)
    P = np.stack([p[:n] for p in parts])  # (m, n, dim)
    W = P.var(axis=1, ddof=1).mean(axis=0)
    B = n * P.mean(axis=1).var(axis=0, ddof=1)
    var = (n - 1) / n * W + B / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(var / W)


def summarize(folder: Path, names: list, chains: list[np.ndarray], mean_l, cov_l, ell_hat, settings: dict) -> dict:
    """Write posterior_samples.csv, posterior_summary.csv and laplace_vs_mcmc.csv; return the diagnostics."""
    import zeus

    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import contraction_label  # noqa: F401  (same labels as Laplace)

    burn, thin = float(settings["burn_in"]), int(settings["thin"])
    kept = [c[int(c.shape[0] * burn)::thin] for c in chains if c.size]
    flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in kept])
    chain_col = np.concatenate([np.full(c.shape[0] * c.shape[1], k) for k, c in enumerate(kept)])
    act = np.asarray(zeus.AutoCorrTime(np.concatenate(kept, axis=1)), dtype=float)
    n_eff = flat.shape[0] / np.maximum(act * 1.0, 1.0) * thin
    rhat = split_rhat(kept)
    samples = pd.DataFrame(np.exp(flat), columns=names)
    for j, nme in enumerate(names):
        samples[f"ln {nme}"] = flat[:, j]
    samples.insert(0, "chain", chain_col)
    samples.to_csv(folder / "posterior_samples.csv", index=False)
    z = 1.959963984540054
    rows, cmp_rows = [], []
    for j, nme in enumerate(names):
        th = np.exp(flat[:, j])
        q = np.quantile(th, [0.025, 0.5, 0.975])
        rows.append({"parameter": nme, "group": nme.split("[")[0], "mean": float(th.mean()), "sd": float(th.std()),
                     "q2.5": float(q[0]), "median": float(q[1]), "q97.5": float(q[2]), "rhat": float(rhat[j]),
                     "ess": float(n_eff[j]), "act": float(act[j]), "split_r": float(rhat[j]),
                     "best_fit": float(math.exp(ell_hat[j]))})
        mu, s = float(mean_l[j]), float(math.sqrt(max(cov_l[j, j], 0.0)))
        lap = {"mean": math.exp(mu + s * s / 2), "sd": math.sqrt((math.exp(s * s) - 1) * math.exp(2 * mu + s * s)),
               "q2.5": math.exp(mu - z * s), "q97.5": math.exp(mu + z * s)}
        cmp_rows.append({"parameter": nme, **{f"laplace_{k}": v for k, v in lap.items()},
                         "laplace_ln_mean": mu, "laplace_ln_sd": s, "mcmc_ln_mean": float(flat[:, j].mean()),
                         "mcmc_ln_sd": float(flat[:, j].std()),
                         "mcmc_mean": float(th.mean()), "mcmc_sd": float(th.std()), "mcmc_q2.5": float(q[0]),
                         "mcmc_q97.5": float(q[2]),
                         "sd_ratio_mcmc_over_laplace": float(th.std() / lap["sd"]) if lap["sd"] > 0 else float("nan")})
    pd.DataFrame(rows).to_csv(folder / "posterior_summary.csv", index=False)
    pd.DataFrame(cmp_rows).to_csv(folder / "laplace_vs_mcmc.csv", index=False)
    return {"n_samples": int(flat.shape[0]), "act": act.tolist(), "ess": n_eff.tolist(), "split_rhat": rhat.tolist(),
            "max_split_rhat_minus_1": float(np.nanmax(np.abs(rhat - 1))) if np.isfinite(rhat).any() else None,
            "flat_ell": flat}


def corner(folder: Path, names: list, flat_ell: np.ndarray, mean_l, cov_l, ell_hat) -> list[str]:
    """corner.pdf/.png in ℓ (zeus.cornerplot, the best fit as truth, Laplace 95 % ellipses); one figure per parameter
    group when there are more than ``CORNER_MAX`` parameters."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import zeus
    from matplotlib.patches import Ellipse

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    groups = {"all": list(range(len(names)))}
    if len(names) > CORNER_MAX:
        groups = {}
        for j, n in enumerate(names):
            g = n.split("[")[0]
            g = "turnover" if g in ("A_i", "B_i", "C_i", "D_i", "E_i") else ("phospho" if g == "Dp_i" else
                                                                            ("kinase" if g == "c_k" else "other"))
            groups.setdefault(g, []).append(j)
    written = []
    for g, ix in groups.items():
        if len(ix) < 1:
            continue
        sub = flat_ell[:, ix]
        size = (max(4.0, 1.9 * len(ix)), max(4.0, 1.9 * len(ix)))
        if len(ix) == 1:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.hist(sub[:, 0], bins=60, density=True, color="#3b6ea8", alpha=0.6)
            s = math.sqrt(max(cov_l[ix[0], ix[0]], 0.0))
            xs = np.linspace(sub.min(), sub.max(), 300)
            if s > 0:
                ax.plot(xs, np.exp(-0.5 * ((xs - mean_l[ix[0]]) / s) ** 2) / (s * math.sqrt(2 * math.pi)), "k--",
                        lw=1, label="Laplace")
            ax.axvline(ell_hat[ix[0]], color="#b5452f", lw=1, label="best fit")
            ax.set_xlabel(f"ln {names[ix[0]]}")
            ax.legend(frameon=False)
        else:
            zeus.cornerplot(sub, labels=[f"ln {names[j]}" for j in ix], truth=ell_hat[ix], show_titles=True,
                            title_fmt=".3g", size=size)
            fig = plt.gcf()
            axes = np.asarray(fig.axes).reshape(len(ix), len(ix))
            for a in range(len(ix)):
                for b in range(a):
                    C = cov_l[np.ix_([ix[b], ix[a]], [ix[b], ix[a]])]
                    w, v = np.linalg.eigh(C)
                    if np.all(w > 0):
                        ang = math.degrees(math.atan2(v[1, 1], v[0, 1]))
                        axes[a, b].add_patch(Ellipse((mean_l[ix[b]], mean_l[ix[a]]), 2 * math.sqrt(CHI2_2_95 * w[1]),
                                                     2 * math.sqrt(CHI2_2_95 * w[0]), angle=ang, fill=False, ls="--",
                                                     lw=0.9, color="k"))
        stem = "corner" if g == "all" else f"corner_{g}"
        fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(stem)
    return written


# ---------------------------------------------------------------------------------------------------------- the driver
def _state(folder: Path, record: dict) -> None:
    """Write state.json, or refuse a resume whose settings differ from the recorded ones."""
    path = folder / "state.json"
    keys = ("parameters", "nwalkers", "seed", "scope", "walkers_per_dim", "chains", "moves", "light_mode",
            "checkpoint_every", "start_scale", "zeus")
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = sorted(k for k in keys if old.get(k) != record.get(k))
        if diff:
            raise ValueError(f"{folder}: the saved chains were run with other settings ({diff}); delete the folder or "
                             "use the recorded settings to resume.")
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")


def run_mcmc(run_dir, settings: dict, *, log=None, chainmanager=None, pool=None, rank: int = 0) -> dict:
    """Sample every job of ``settings`` (see the module docstring); returns {job: diagnostics}.

    Args:
        run_dir: The run folder (with posterior/posterior.json).
        settings (dict): ``[networkmodel.posterior.mcmc]`` (``phoskintime.networkmodel.run.sections``).
        log: Logger.
        chainmanager: zeus.ChainManager under MPI (chain index = its rank among chain masters), else None.
        pool: The walker pool of this chain under MPI.
        rank (int): MPI rank (seed offset).

    Raises:
        ValueError: If the run's objective is not a log-density, or a resume has other settings.

    See Also:
        - [zeus](https://github.com/minaskar/zeus) ([Karamanis et al. 2021](https://doi.org/10.1093/mnras/stab2867); [Karamanis and Beutler 2021](https://doi.org/10.1007/s11222-021-10038-2)):
          [docs](https://zeus-mcmc.readthedocs.io/en/latest/), [tutorial](https://zeus-mcmc.readthedocs.io/en/latest/cookbook.html)
    """
    import zeus

    log = log or logger
    run_dir = Path(run_dir)
    problem = _problem(str(run_dir))
    check_allowed(problem)
    lay = layout(problem)
    mean_all, cov_all = laplace(run_dir, lay, problem)
    # hard self-check: the target at θ̂ is minus the fit's recorded best objective
    s = pd.read_csv(run_dir / "optimization" / "multistart_summary.csv")
    f_best = float(s.loc[s["selected_best"].astype(bool), "final_objective"].iloc[0])
    f_hat = float(problem.value(lay.raw_hat))
    if abs(f_hat - f_best) > REL_CHECK * max(1.0, abs(f_best)):
        raise RuntimeError(f"MCMC self-check failed: the objective at θ̂ is {f_hat!r}, the fit recorded {f_best!r}")
    out = {}
    for job, index in jobs(problem, lay, settings).items():
        folder = run_dir / "mcmc" / job
        folder.mkdir(parents=True, exist_ok=True)
        target = LogPosterior(run_dir, index)
        names = [lay.names[i] for i in index]
        d = len(index)
        nwalkers = max(2, int(settings["walkers_per_dim"])) * d
        nwalkers += nwalkers % 2
        mean, cov, laplace_form = conditional_laplace(mean_all, cov_all, index, lay)
        if not np.all(np.isfinite(mean)):  # parameters the Laplace posterior did not cover: start at θ̂, small ball
            bad = ~np.isfinite(mean)
            mean[bad] = lay.ell_hat[index][bad]
            cov[np.ix_(bad, bad)] = np.diag(np.full(bad.sum(), 1e-4))
        k_chain = int(chainmanager.get_rank) if chainmanager is not None else None
        record = {"parameters": names, "nwalkers": nwalkers, "seed": int(settings["seed"]), "scope": settings["scope"],
                  "processes": int(settings.get("processes", 1)),
                  "walkers_per_dim": int(settings["walkers_per_dim"]), "chains": int(settings["chains"]),
                  "moves": settings["moves"], "light_mode": bool(settings["light_mode"]),
                  "checkpoint_every": int(settings["checkpoint_every"]), "start_scale": float(settings["start_scale"]),
                  "zeus": zeus.__version__}
        if rank == 0:
            _state(folder, record)
        # projected cost from three evaluations
        t0 = time.perf_counter()
        for _ in range(3):
            target(mean)
        per = (time.perf_counter() - t0) / 3
        evals = int(settings["min_steps"]) * nwalkers * (2.5 if settings["light_mode"] else 5.0) * int(settings["chains"])
        n_proc = (pool.size if pool is not None and hasattr(pool, "size") else 1) if chainmanager is not None \
            else int(settings.get("processes", 1))
        hours = per * evals / 3600.0 / max(1, n_proc)
        log.info("[MCMC] %s: %d parameters, %d walkers x %d chains; one evaluation %.3f s; >= %d steps projected "
                 "%.2f h.", job, d, nwalkers, int(settings["chains"]), per, int(settings["min_steps"]), hours)
        if hours > float(settings["max_hours"]):
            raise RuntimeError(f"MCMC {job}: the projected cost {hours:.1f} h exceeds max_hours "
                               f"{settings['max_hours']} (one evaluation {per:.3f} s, {evals:.3g} evaluations).")
        chain_ids = [k_chain] if k_chain is not None else list(range(int(settings["chains"])))
        runs = {}
        local_pool = None
        if chainmanager is None and int(settings.get("processes", 1)) > 1:  # zeus's multiprocessing route
            import multiprocessing as mp

            from phoskintime.common.workers import single_threaded_children

            with single_threaded_children():  # the workers start here, with one BLAS thread each
                local_pool = mp.get_context("spawn").Pool(int(settings["processes"]))
        for k in chain_ids:
            # every draw of the chain from this one generator: the start, then zeus's streams (zeus_streams; V63)
            rng = np.random.default_rng(int(settings["seed"]) + 1000 * k + int(rank))
            X0, Z0 = start_ball(target, mean, cov, lay.lower[index], lay.upper[index], nwalkers,
                                float(settings["start_scale"]), rng)
            runs[k] = run_chain(target, folder, k, X0=X0, Z0=Z0, nwalkers=nwalkers, settings=settings,
                                pool=pool if chainmanager is not None else local_pool, chainmanager=chainmanager,
                                rng=rng)
            log.info("[MCMC] %s chain %d: %d steps now (%d saved), stopped by %s.", job, k, runs[k]["steps_now"],
                     runs[k]["steps_total"], runs[k]["stopped_by"])
        if local_pool is not None:
            local_pool.close()
            local_pool.join()
        if chainmanager is not None:
            chainmanager.gather(runs, root=0)
            if rank != 0:
                continue
        chains = [read_chain(folder, k)[0] for k in range(int(settings["chains"]))]
        chains = [c for c in chains if c.size]
        if not chains:
            raise RuntimeError(f"MCMC {job}: no saved samples (fewer steps than checkpoint_every?)")
        diag = summarize(folder, names, chains, mean, cov, lay.ell_hat[index], settings)
        flat = diag.pop("flat_ell")
        figs = corner(folder, names, flat, mean, cov, lay.ell_hat[index])
        diag.update({"job": job, "parameters": names, "nwalkers": nwalkers, "chains": runs,
                     "steps_per_chain": [int(c.shape[0]) for c in chains], "seconds_per_evaluation": per,
                     "figures": figs, "settings": dict(settings), "laplace_form": laplace_form,
                     "laplace_note": "the Laplace comparison, the start and the corner ellipses use the Laplace normal "
                                     "conditional on the parameters held at θ̂ (scope protein) or the joint one "
                                     "(scope network)", "target": "−objective at θ = exp ℓ (normal prior on "
                     "ℓ, no Jacobian; KNOWN_ISSUES V28)", "self_check": {"objective_at_theta_hat": f_hat,
                                                                        "recorded_best": f_best}})
        (folder / "diagnostics.json").write_text(json.dumps(diag, indent=1, default=float), encoding="utf-8")
        out[job] = {k: diag[k] for k in ("parameters", "n_samples", "max_split_rhat_minus_1", "steps_per_chain")}
    return out


def main(argv=None) -> int:
    """Command line: ``python -m phoskintime.networkmodel.uncertainty.posterior_zeus --run <run> [--conf config.toml]`` (under ``mpiexec``
    for MPI). The settings are ``[networkmodel.posterior.mcmc]`` of the config file (default: the run's
    config_resolved settings are not used; give the file you want)."""
    from phoskintime.networkmodel.run import sections

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--run", required=True, help="run folder (with posterior/posterior.json)")
    p.add_argument("--conf", default=None, help="config file with [networkmodel.posterior.mcmc] (default: the "
                                                "repository's configs/config.toml)")
    a = p.parse_args(argv)
    from phoskintime.config_loader import _code_root

    # _code_root(), not parents[n] of this file: the package folder, wherever in it this module sits
    conf = Path(a.conf) if a.conf else _code_root() / "configs" / "config.toml"
    settings = sections.read(conf)["mcmc"]
    try:
        from mpi4py import MPI

        size = MPI.COMM_WORLD.Get_size()
    except ImportError:
        size = 1
    if size > 1:
        import zeus

        with zeus.ChainManager(int(settings["chains"])) as cm:
            out = run_mcmc(a.run, settings, chainmanager=cm, pool=cm.get_pool, rank=MPI.COMM_WORLD.Get_rank())
    else:
        out = run_mcmc(a.run, settings)
    if out:
        print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
