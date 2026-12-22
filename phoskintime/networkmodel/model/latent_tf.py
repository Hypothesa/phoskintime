"""Latent TFs: a time course for a TF without data (KNOWN_ISSUES V71; owner decision 2026-12-22).

``[networkmodel] data_drive_fallback = "latent"`` (opt-in; the default stays "drop") keeps an orphan TF without data
in the model with an unobserved activity: a PCHIP curve through K knots, the interpolation of the kinase drive
(``model.kinase_drive``).

- **Knots.** From the data: the distinct measured times of the TF's targets (every layer with data), capped at
  ``latent_tf_max_knots`` (default 6) by keeping the first, the last and evenly spaced times between. The first knot is
  the run's start time t₀; no time is built into the engine.
- **Values.** Fitted on the log scale (the engines estimate ln k), one parameter per knot after the first. The value
  at t₀ is fixed at fold change 1, so the TF starts at rest.
- **Prior.** A second-order random walk on ℓ_k = ln y_k: ℓ_k − 2ℓ_{k−1} + ℓ_{k−2} ~ N(0, 1/s), with ℓ_{−1} = ℓ_0 = 0
  (a flat history before the stimulus), s = ``latent_tf_smoothness``. The precision s DᵀD (D unit lower triangular)
  has full rank, so the prior is a proper multivariate normal N(0, (s DᵀD)⁻¹) on ℓ, truncated to the knots' bounds
  like every prior (its normaliser is a constant: nothing is fitted in it).
- **Conditions.** One curve per condition by default; ``latent_shared_across_conditions = true`` uses one curve for
  all.
- **Refusals.** A latent TF without a target with data has nothing that informs it (an error). Two latent TFs with
  the same targets cannot be told apart (an error that names them).

A latent TF is identifiable only through its targets: its curve is what the targets' data need, given the edges and
the other inputs. Its outputs say "unobserved (latent)" everywhere.

Entry points: ``plan`` (knots and refusals), ``entities`` (the parameter group's entities), ``for_condition`` (the
drive of one condition's System), ``symbolic_pchip`` (the SBML formulas), ``rw2_blocks`` (the prior), ``curve``.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

#: The parameter group of the knot values and its SBML prefix (``TFL_<tf>[_<condition>]_k<i>``).
GROUP = "tf_latent"
SBML = "TFL"
#: The label of a latent TF in every output.
LABEL = "unobserved (latent)"
#: The defaults of the config keys (``[networkmodel]``).
MAX_KNOTS = 6
SMOOTHNESS = 10.0
KNOT_BOUNDS = (0.01, 100.0)


class LatentTFError(ValueError):
    """A latent TF that cannot be fitted (the message names the TF)."""


def knot_times(times, t0: float, cap: int) -> np.ndarray:
    """The knots of one latent TF: t₀ and the distinct measured times of its targets after it, at most ``cap``
    (the first, the last and evenly spaced indices between).

    Args:
        times (array-like): The targets' measured times.
        t0 (float): The run's start time (the fixed knot).
        cap (int): The largest number of knots (>= 2).

    Returns:
        np.ndarray: Strictly increasing knots, the first t₀.
    """
    if int(cap) < 2:
        raise LatentTFError(f"latent_tf_max_knots must be at least 2, got {cap}")
    later = np.unique(np.asarray([float(t) for t in times if float(t) > float(t0)], dtype=float))
    grid = np.concatenate([[float(t0)], later])
    if grid.size > int(cap):
        keep = np.unique(np.round(np.linspace(0, grid.size - 1, int(cap))).astype(int))
        grid = grid[keep]
    return grid


def plan(tf_edges, latent, frames: dict, *, t0: float, cap: int = MAX_KNOTS, conditions=(), shared: bool = False,
         smoothness: float = SMOOTHNESS, bounds=KNOT_BOUNDS) -> dict:
    """The latent TFs of a run: their targets with data and their knots, after the refusals.

    Args:
        tf_edges (pd.DataFrame): The TF network of the model (``tf``, ``target``).
        latent (list): The orphan TFs without data that fall back to "latent".
        frames (dict): The observations the fit reads: ``protein``, ``mrna``, ``phospho`` (``protein``, ``time``).
        t0 (float): The run's start time.
        cap (int): ``latent_tf_max_knots``.
        conditions (tuple): The run's condition ids (one curve per condition unless ``shared``; one condition: one
            curve).
        shared (bool): ``latent_shared_across_conditions``.
        smoothness (float): ``latent_tf_smoothness`` (s, the RW2 precision on ln y).
        bounds (tuple): ``latent_tf_knot_bounds`` (fold change).

    Returns:
        dict: ``{"tfs": {tf: {"targets", "knots"}}, "conditions": [ids] or [], "shared", "smoothness", "bounds",
        "max_knots", "label"}`` (``conditions`` empty: one curve).

    Raises:
        LatentTFError: A TF without a target with data, two TFs with the same targets, or invalid settings.
    """
    smoothness = float(smoothness)
    lo, hi = (float(b) for b in bounds)
    if not smoothness > 0:
        raise LatentTFError(f"latent_tf_smoothness must be > 0, got {smoothness}")
    if not (0 < lo < 1 < hi):
        raise LatentTFError(f"latent_tf_knot_bounds must satisfy 0 < lower < 1 < upper (the start value 1 inside), "
                            f"got {list(bounds)}")
    measured = {}
    for layer in ("mrna", "protein", "phospho"):
        f = frames.get(layer)
        if f is None or len(f) == 0:
            continue
        f = f.dropna(subset=["time"])
        for p, t in zip(f["protein"].astype(str), f["time"].astype(float)):
            measured.setdefault(p, set()).add(float(t))
    tfs = {}
    for tf in sorted(map(str, latent)):
        targets = sorted(set(tf_edges.loc[tf_edges["tf"].astype(str) == tf, "target"].astype(str)))
        with_data = [g for g in targets if g in measured]
        if not with_data:
            raise LatentTFError(
                f"data_drive_fallback = \"latent\": TF {tf} has no target with data ({len(targets)} target(s): "
                f"{', '.join(targets[:10]) or 'none'}), so nothing informs its curve. Give a target data, use "
                "data_drive_fallback = \"drop\", or remove the TF.")
        times = sorted(set().union(*(measured[g] for g in with_data)))
        tfs[tf] = {"targets": with_data, "knots": knot_times(times, t0, cap).tolist()}
    by_targets = {}
    for tf, v in tfs.items():
        by_targets.setdefault(tuple(v["targets"]), []).append(tf)
    same = [names for names in by_targets.values() if len(names) > 1]
    if same:
        groups = "; ".join(f"{' and '.join(n)} (targets {', '.join(t)})" for t, n in by_targets.items() if len(n) > 1)
        raise LatentTFError(
            f"data_drive_fallback = \"latent\": latent TFs with identical target sets cannot be told apart: {groups}. "
            "Only their sum is informed by the data. Give one of them data, merge them, or use data_drive_fallback = "
            "\"drop\".")
    for tf, v in tfs.items():
        if len(v["knots"]) < 2:
            raise LatentTFError(f"data_drive_fallback = \"latent\": TF {tf}'s targets have no measured time after t0 "
                                f"= {t0:g}, so its curve has no knot to fit")
    conds = [] if shared or len(tuple(conditions)) <= 1 else [str(c) for c in conditions]
    return {"tfs": tfs, "conditions": conds, "shared": bool(shared), "smoothness": smoothness, "bounds": [lo, hi],
            "max_knots": int(cap), "label": LABEL}


def _curves(spec):
    """(tf, condition or None) of every curve, in θ order."""
    return [(tf, c) for tf in spec["tfs"] for c in (spec["conditions"] or [None])]


def entity(tf: str, cond, k: int) -> str:
    """The entity of knot ``k`` (1-based after the fixed t₀ knot): ``<tf>|k<k>`` or ``<tf>|<condition>|k<k>``."""
    return f"{tf}|k{k}" if cond is None else f"{tf}|{cond}|k{k}"


def entities(spec) -> list:
    """The parameter group's entities in θ order (one per fitted knot; none for a spec without latent TFs)."""
    if not spec or not spec.get("tfs"):
        return []
    return [entity(tf, c, k) for tf, c in _curves(spec) for k in range(1, len(spec["tfs"][tf]["knots"]))]


def sbml_id(ent: str) -> str:
    """The SBML parameter id of an entity (``exchange.sbml.sid`` of its parts)."""
    from phoskintime.networkmodel.exchange.sbml import sid

    return sid(SBML, *ent.split("|"))


def for_condition(spec, cond) -> SimpleNamespace | None:
    """The latent drive one condition's System reads: names, knots and the entities of each TF's curve."""
    if not spec or not spec.get("tfs"):
        return None
    use = None if not spec["conditions"] else str(cond)
    if use is not None and use not in spec["conditions"]:
        use = spec["conditions"][0]
    ents = {tf: [entity(tf, use, k) for k in range(1, len(v["knots"]))] for tf, v in spec["tfs"].items()}
    return SimpleNamespace(names=list(spec["tfs"]), knots={tf: list(v["knots"]) for tf, v in spec["tfs"].items()},
                           entities=ents, condition=use)


def values_of(sys_obj, tf: str) -> np.ndarray:
    """The knot values of ``tf``'s curve in the System's current parameters (the fixed 1 first)."""
    lat = sys_obj.tf_latent_drive
    pos = {e: k for k, e in enumerate(entities(sys_obj.tf_latent_spec))}
    vals = np.asarray(getattr(sys_obj, GROUP), dtype=float)
    return np.concatenate([[1.0], [vals[pos[e]] for e in lat.entities[tf]]])


def curve(knots, values, t, *, extrapolation: str = "hold", tau: float = 60.0) -> np.ndarray:
    """The latent TF's activity at times ``t`` (PCHIP through the knots; ``model.kinase_drive.KinaseDrive``)."""
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

    d = KinaseDrive(np.asarray(knots, float), np.atleast_2d(np.asarray(values, float)), extrapolation=extrapolation,
                    tau=tau)
    return np.asarray(d.evaluate_many(np.atleast_1d(np.asarray(t, float)))[0], dtype=float)


# ---- SBML ----------------------------------------------------------------------------------------------------------

def symbolic_pchip(times, levels, prefix: str, extrapolation: str = "hold", tau: float = 60.0):
    """The PCHIP curve through symbolic levels as SBML formulas (no units; time and values dimensionless).

    The slopes are the Fritsch–Carlson derivatives of ``model.kinase_drive.pchip_slopes`` written as piecewise
    expressions of the levels (the same cases in the same order), so the SBML curve is the drive's at every value
    of the knots. The curve is the cubic Hermite of ``exchange.sbml.piecewise_pchip``.

    Args:
        times (array-like): Knot times (at least two, strictly increasing).
        levels (list[str]): The level of each knot: an SBML id or a number as text.
        prefix (str): Prefix of the slope ids (``<prefix>_d<i>``).
        extrapolation (str): "hold" or "baseline".
        tau (float): Time constant of "baseline".

    Returns:
        tuple: ``(slopes, formula)``: ``{slope id: formula}`` (assignment rules, in knot order) and the curve.
    """
    from phoskintime.networkmodel.exchange.sbml import num

    t = np.asarray(times, dtype=float)
    n = t.size
    if n < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("a latent TF's curve needs at least two strictly increasing knots")
    y = [f"({v})" for v in levels]
    h = np.diff(t)
    m = [f"(({y[i + 1]} - {y[i]}) / {num(h[i])})" for i in range(n - 1)]
    d = [f"{prefix}_d{i}" for i in range(n)]
    slopes = {}
    if n == 2:
        slopes[d[0]] = m[0]
        slopes[d[1]] = m[0]
    else:
        def edge(h0, h1, m0, m1):
            dd = f"(((2 * {num(h0)} + {num(h1)}) * {m0} - {num(h0)} * {m1}) / {num(h0 + h1)})"
            # numpy's cases in order: 0 if sign(dd) != sign(m0); 3·m0 if sign(m0) != sign(m1) and |dd| > 3|m0|; dd
            # (only piecewise, leq, lt and abs: the functions the plan's own evaluator reads, exchange.sbml)
            return (f"piecewise(0, leq({dd} * {m0}, 0), piecewise(3 * {m0}, lt(3 * abs({m0}), abs({dd})), {dd}), "
                    f"leq({m0} * {m1}, 0), {dd})")

        slopes[d[0]] = edge(h[0], h[1], m[0], m[1])
        for k in range(1, n - 1):
            w1, w2 = 2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]
            # 1 / whmean = (w1 + w2) / (w1 / m0 + w2 / m1), written without dividing by a secant (no 1/0 when a
            # secant is zero; the branch is taken only when both have the same sign, where the two forms agree)
            slopes[d[k]] = (f"piecewise(0, leq({m[k - 1]} * {m[k]}, 0), {num(w1 + w2)} * {m[k - 1]} * {m[k]} / "
                            f"({num(w1)} * {m[k]} + {num(w2)} * {m[k - 1]}))")
        slopes[d[-1]] = edge(h[-1], h[-2], m[-1], m[-2])
    terms = [y[0], f"lt(time, {num(t[0])})"]
    for i in range(n - 1):
        u = f"(time - {num(t[i])})"
        c2 = f"((3 * {m[i]} - 2 * {d[i]} - {d[i + 1]}) / {num(h[i])})"
        c3 = f"(({d[i]} + {d[i + 1]} - 2 * {m[i]}) / {num(h[i] * h[i])})"
        expr = f"{y[i]} + {d[i]} * {u} + {c2} * {u} * {u} + {c3} * {u} * {u} * {u}"
        cond = f"lt(time, {num(t[i + 1])})" if i < n - 2 else f"leq(time, {num(t[i + 1])})"
        terms += [expr, cond]
    if extrapolation == "hold":
        terms.append(y[-1])
    elif extrapolation == "baseline":
        terms.append(f"1 + ({y[-1]} - 1) * exp(-(time - {num(t[-1])}) / {num(tau)})")
    else:
        raise ValueError(f"unknown drive_extrapolation {extrapolation!r}")
    return slopes, f"piecewise({', '.join(terms)})"


# ---- the prior -----------------------------------------------------------------------------------------------------

def rw2_matrix(n: int) -> np.ndarray:
    """D (n × n, unit lower triangular): (Dℓ)_k = ℓ_k − 2ℓ_{k−1} + ℓ_{k−2} with ℓ_{−1} = ℓ_0 = 0 (ℓ_1..ℓ_n fitted)."""
    D = np.eye(n)
    for k in range(1, n):
        D[k, k - 1] = -2.0
    for k in range(2, n):
        D[k, k - 2] = 1.0
    return D


def rw2_blocks(spec, names) -> list:
    """The RW2 terms of a run's latent TFs: per curve ``{"tf", "condition", "members" (parameter names in knot
    order), "strength"}``; ``names`` are θ's parameter names (``<group>[<entity>]``)."""
    if not spec or not spec.get("tfs"):
        return []
    have = set(names)
    out = []
    for tf, c in _curves(spec):
        members = [f"{GROUP}[{entity(tf, c, k)}]" for k in range(1, len(spec["tfs"][tf]["knots"]))]
        missing = [m for m in members if m not in have]
        if missing:
            raise LatentTFError(f"latent TF {tf}: knot parameters {missing} are not in θ")
        out.append({"tf": tf, "condition": c, "members": members, "strength": float(spec["smoothness"])})
    return out


def rw2_marginal_mass(n: int, strength: float, bounds) -> list:
    """Per knot: the mass of the RW2 prior's marginal N(0, cov_kk) on ln y inside ln bounds (the truncation's
    share, recorded as each row's ``mass_inside_bounds``)."""
    from scipy.stats import norm

    D = rw2_matrix(n)
    cov = np.linalg.inv(float(strength) * D.T @ D)
    sd = np.sqrt(np.diag(cov))
    lo, hi = np.log(float(bounds[0])), np.log(float(bounds[1]))
    return [float(norm.cdf(hi / s) - norm.cdf(lo / s)) for s in sd]


def manifest_record(spec) -> dict:
    """What a run records of its latent TFs (``metadata.json`` regulators, the bundle manifest)."""
    if not spec or not spec.get("tfs"):
        return {}
    return {"label": LABEL, "max_knots": spec["max_knots"], "smoothness": spec["smoothness"],
            "smoothness_prior": "RW2 on ln knot values, l_-1 = l_0 = 0, truncated to the knot bounds",
            "knot_bounds": spec["bounds"], "shared_across_conditions": spec["shared"],
            "conditions": list(spec["conditions"]),
            "tfs": {tf: {"targets": v["targets"], "knots": v["knots"], "fixed": {"time": v["knots"][0], "value": 1.0}}
                    for tf, v in spec["tfs"].items()}}
