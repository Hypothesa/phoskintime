"""Declarative prior architecture for networkmodel (PRIOR-A, Phase MX M0.3).

Three roles are kept apart:
- the objective prior: this module, specified in a priors file (``[networkmodel] prior_file``) and resolved at run
  time into one row per fitted parameter (priors_resolved.csv);
- initialisation: the existing log-uniform multistart inside the bounds, recorded as the file's ``[initialization]``
  section (descriptive; it does not drive the starts);
- bounds: unchanged (phoskintime.networkmodel.utils / config); the prior is validated against them.

Priors file schema (TOML):

    [global]
    mode = "penalty" | "likelihood" | "none"
    strength = <number> | "regularization_lambda"     # the config's lambda_prior
             | "pseudo_observation"                    # pseudo_observations × pseudo_observation_weight (DECISIONS_S2)
    aggregation = "mean" | "sum"                       # penalty mode: mean or sum (default) over the fitted parameters
    source = "..."                                     # required
    pseudo_observations = <number>                     # strength "pseudo_observation" only (default 1)
    noise_var = "design_delta" | {protein, mrna, phospho}             # see resolve_noise_var

    [initialization]                                   # recorded only
    family = "log_uniform"; within = "bounds"; source = "..."

    [group.<group>]                                    # group: c_k, A_i, ..., tf_scale, or a file's own group
    family = "normal" | "lognormal" | "halfnormal" | "flat" | "hierarchical_lognormal"
    center = <number> | "design_geomean" | "kinopt_beta"
    center_floor = <number>; center_fallback = <number>   # kinopt_beta only (floor, value when a kinase has none)
    width = <number> | "design_range/4" | "design_range/4_within_bounds"   # sd on the family's scale (sd_log on log)
    scale = "linear" | "log"
    pooling = "none" | "fixed_tau" | "empirical_bayes" # any group but a global one; ln θ ~ N(mu, tau²) over it
                                                       # fixed_tau: mu fitted on the tail of θ, tau fixed (key tau)
                                                       # empirical_bayes: mu, tau from an outer loop (empirical_bayes.py)
    group_by = "<file.csv>"                            # pooled groups: columns entity, subgroup (relative to the
                                                       # priors file); one (mu, tau) per subgroup, others "default"
    hyper_width = <number>                             # hierarchical_lognormal: sd_log of the group mean about center
    source = "..."                                     # required: where the value comes from

    [entity."<group>:<entity>"]                        # overrides for one parameter (same keys)

    [[laplacian]]                                      # opt-in graph-Laplacian (GMRF) term on one group (fit.graph_prior)
    group = "<group>"; graph = "shared_substrates" | "same_protein" | "site_chain" | "<edges.csv>"
    lam = <number > 0>; source = "..."                 # residuals sqrt(lam·w)·(ln θ_a − ln θ_b) per edge

Per parameter the family gives a standardized residual r:
    normal:      r = (s(θ) − s(c)) / w,  s = identity (scale "linear") or ln (scale "log")
    lognormal:   r = (ln θ − ln c) / w
    halfnormal:  r = θ / w
    flat:        no residual
    hierarchical_lognormal: r_i = (ln θ_i − m) / w for the group's entities, m = mean_i ln θ_i, plus one group
                 residual (m − mean_i ln c_i) / hyper_width.
Objective term:
    penalty:     strength · Σ r² / n   (aggregation "mean", n = number of fitted parameters) or strength · Σ r²
    likelihood:  −Σ log p(θ_i) with the families' normalized densities at widths w / sqrt(strength) (strength =
                 precision multiplier, pseudo-observations). lognormal and hierarchical_lognormal are the normal
                 density on ln θ (no 1/θ Jacobian; V28, owner decision 2026-12-02): its mode is the centre, and the
                 optimiser's estimate is the MAP in log coordinates. PEtab (parameterScaleNormal), NumPyro
                 (Normal on ln θ) and LK-2 (bayes.py) use the same density.
    none:        no term (the data-only objective).
Family "normal" on scale "linear" with width 1, aggregation "mean" and strength = regularization_lambda is the term
strength · mean((θ − centre)²), the form of the objective before PRIOR-A.

Main entry points: ``load_spec`` (read and validate a priors file), ``resolve`` (the per-parameter ``Prior``),
``Prior.term`` (the objective's prior term), ``Prior.to_csv`` / ``Prior.from_csv`` (priors_resolved.csv) and
``resolve_prior_path``.
"""
from __future__ import annotations

import csv
import hashlib
import math
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

#: Beyond this many sds from both bounds the truncation's normaliser is 1 to machine precision (Φ(−8.3) < 1e-16):
#: the closed forms of the untruncated pool are used unchanged there.
TRUNCATION_FAR = 8.3


def truncation_log_z(mu, sd, a, b):
    """log Z of N(mu, sd²) truncated to [a, b], Z = Φ((b − mu)/sd) − Φ((a − mu)/sd), elementwise and stable in the
    tails (``scipy.special.log_ndtr``). The normaliser of a truncated prior whose centre or width is fitted depends on
    them, so it belongs in the objective (owner decision 2026-12-22, KNOWN_ISSUES V73).

    Args:
        mu (float | array): Centre(s) on the truncated scale (ln θ for a pooled member).
        sd (float | array): Sd(s) on that scale.
        a (float | array): Lower bound(s) on that scale (−inf allowed).
        b (float | array): Upper bound(s) on that scale (+inf allowed).

    Returns:
        np.ndarray: log Z (≤ 0).
    """
    from scipy.special import log_ndtr

    al = (np.asarray(a, float) - np.asarray(mu, float)) / np.asarray(sd, float)
    be = (np.asarray(b, float) - np.asarray(mu, float)) / np.asarray(sd, float)
    al, be = np.broadcast_arrays(al, be)
    flip = al > 0.0  # both in the upper tail: Z = Φ(−α) − Φ(−β), computed on the mirrored side
    lo, hi = np.where(flip, -be, al), np.where(flip, -al, be)
    lhi, llo = log_ndtr(hi), log_ndtr(lo)
    with np.errstate(divide="ignore"):
        return lhi + np.log1p(-np.exp(llo - lhi))


def _far_from_bounds(mu, sd, a, b) -> bool:
    """Every member's interval is more than ``TRUNCATION_FAR`` sds away on both sides (Z = 1 in floating point)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all((np.asarray(mu) - a) / sd > TRUNCATION_FAR) and np.all((b - np.asarray(mu)) / sd > TRUNCATION_FAR))

#: the groups of the presets and the fitted λ (named parameters: a priors file may also name a mechanism file's own
#: groups, any identifier; an entry for a group the model does not have covers no parameter and is ignored)
GROUPS = ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale", "lambda_kin", "lambda_tf")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Groups a priors file need not name: without an entry they get a flat prior (the weight-smoothing λ when fitted).
IMPLICIT_FLAT = {"lambda_kin": "weight smoothing λ_kin (fitted, LK-1): flat in its box [1e-6, 1]",
                 "lambda_tf": "weight smoothing λ_tf (fitted, LK-1): flat in its box [1e-6, 1]"}
FAMILIES = ("normal", "lognormal", "halfnormal", "flat", "hierarchical_lognormal")
MODES = ("penalty", "likelihood", "none")
GLOBAL_KEYS = {"mode", "strength", "aggregation", "source", "pseudo_observations", "noise_var"}
INIT_KEYS = {"family", "within", "source", "n_starts"}
ENTRY_KEYS = {"family", "center", "center_floor", "center_fallback", "width", "scale", "pooling", "hyper_width",
              "tau", "mu_width", "group_by",
              "source"}
MIN_MASS = 0.95
#: the [[laplacian]] terms of a resolved prior, next to priors_resolved.csv (fit.graph_prior)
LAPLACIAN_FILE = "priors_laplacian.json"
POOLING_NOTE = ("pooling fixed_tau (owner pooling decisions): ln {group} ~ N(mu, tau^2), mu fitted on the tail of "
                "theta, tau fixed by the priors file; fixed {group} are not pooled")
EB_NOTE = "empirical Bayes pooling: ln θ ~ N(mu, tau^2) with mu, tau from the Laplace outer loop"
POOLING_MODES = ("none", "fixed_tau", "empirical_bayes")
REMOVED_POOLING = ("partial", "partial_estimated_tau")  # joint-MAP tau estimation: removed (POOLING_GENERAL 1)
FALLBACK_NOTE = "KinOpt β ≤ 0: not usable as centre"
OUTSIDE_NOTE = "KinOpt β outside the design box: not usable as centre"  # review M4 (positive β beyond the bounds)
RESOLVED_COLUMNS = ("parameter", "group", "entity", "family", "center", "width", "scale", "pooling", "hyper_width",
                    "source", "center_spec", "width_spec", "waiver", "mass_inside_bounds", "lower", "upper", "fixed",
                    "fixed_in_term")


class PriorSpecError(ValueError):
    """A priors file that does not validate."""


def parse_parameter_name(name: str) -> tuple[str, str]:
    """Split a parameter name into (group, entity).

    ``'A_i[ABL2]' -> ('A_i', 'ABL2')``; ``'tf_scale' -> ('tf_scale', '')``.

    Args:
        name (str): The parameter name.

    Returns:
        tuple[str, str]: The group and the entity ("" for a scalar parameter).
    """
    if "[" in name and name.endswith("]"):
        g, e = name[:-1].split("[", 1)
        return g, e
    return name, ""


def with_declared(spec: dict, mechanism, present=None) -> dict:
    """The spec with the prior of every parameter group the mechanism file declares (``[[parameters]] prior``) as
    its ``[group.<id>]`` entry. A priors file that names such a group is refused: the file's own prior is the one.

    ``present`` (the model's group ids, optional): a declared group without parameters in this model (``where`` keeps
    no entity, e.g. k_basal of a network without a site lacking kinase weight, N32) gets no entry."""
    declared = getattr(mechanism, "declared", None) or {}
    if not declared:
        return spec
    groups = dict(spec.get("group") or {})
    for gid, d in declared.items():
        if not d.get("prior"):  # estimate = false: held at its value, no prior
            continue
        if present is not None and gid not in present:
            continue
        if gid in groups or any(str(k).split(":", 1)[0] == gid for k in (spec.get("entity") or {})):
            raise PriorSpecError(f"the priors file names {gid!r}, a group the mechanism file declares with its own "
                                 "prior; remove it from one of them")
        _check_entry(Path(str(getattr(mechanism, "path", "mechanism"))), f"[[parameters]] {gid} prior", d["prior"])
        groups[gid] = dict(d["prior"])
    return {**spec, "group": groups}


def with_edges(spec: dict, mechanism) -> dict:
    """The spec with the entries of the edge sets with fitted weights (λ option 4, ``model.edges``): ``v_<set>`` flat
    (its density is the Dirichlet term, ``fit.dirichlet``) and ``kappa_<set>`` the prior the file gives κ. A priors
    file that names either group is refused: the mechanism file's declaration is the one."""
    from phoskintime.networkmodel.model.edges import estimated

    sets = estimated(mechanism) if mechanism is not None else []
    if not sets:
        return spec
    groups = dict(spec.get("group") or {})
    for s in sets:
        for gid in (s.weight_group, s.kappa_group):
            if gid in groups or any(str(k).split(":", 1)[0] == gid for k in (spec.get("entity") or {})):
                raise PriorSpecError(f"the priors file names {gid!r}, a group of the edge set {s.id!r} (λ option 4); "
                                     "its prior is the mechanism file's [[edges]] entry")
        groups[s.weight_group] = {"family": "flat",
                                  "source": f"λ option 4 ({s.id}): the Dirichlet term on ln v (fit.dirichlet)"}
        _check_entry(Path(str(getattr(mechanism, "path", "mechanism"))), f"[[edges]] {s.id} kappa.prior",
                     s.dirichlet.kappa_prior)
        groups[s.kappa_group] = dict(s.dirichlet.kappa_prior)
    return {**spec, "group": groups}


def with_latent(spec: dict, mechanism) -> dict:
    """The spec with the latent TFs' knot group flat (V71: their prior is the RW2 term, ``Prior.with_rw2``). A
    priors file that names the group is refused."""
    from phoskintime.networkmodel.model.latent_tf import GROUP

    if not getattr(mechanism, "latent_tf", False):
        return spec
    groups = dict(spec.get("group") or {})
    if GROUP in groups or any(str(k).split(":", 1)[0] == GROUP for k in (spec.get("entity") or {})):
        raise PriorSpecError(f"the priors file names {GROUP!r}, the latent TFs' knots (data_drive_fallback = "
                             "\"latent\"); their prior is the RW2 smoothness term (latent_tf_smoothness)")
    groups[GROUP] = {"family": "flat", "source": "latent TF knot (V71): the RW2 smoothness term on ln y "
                                                 "(model.latent_tf)"}
    return {**spec, "group": groups}


def load_spec(path) -> dict:
    """Read and validate a priors file (TOML; schema in the module docstring).

    Checks the top-level tables, the ``[global]`` keys, mode, source and aggregation, the ``[initialization]`` keys,
    and every group and entity entry (known keys, family, scale). Centres, widths and bounds are checked later, by
    ``resolve``.

    Args:
        path (str | Path): The priors file.

    Returns:
        dict: The parsed spec.

    Raises:
        FileNotFoundError: If the file does not exist.
        PriorSpecError: If the spec does not validate.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Priors file {p} not found ([networkmodel] prior_file).")
    with p.open("rb") as fh:
        spec = tomllib.load(fh)
    unknown = set(spec) - {"global", "initialization", "group", "entity", "laplacian"}
    if unknown:
        raise PriorSpecError(f"{p}: unknown top-level keys {sorted(unknown)}")
    g = spec.get("global") or {}
    bad = set(g) - GLOBAL_KEYS
    if bad:
        raise PriorSpecError(f"{p} [global]: unknown keys {sorted(bad)}")
    if g.get("mode") not in MODES:
        raise PriorSpecError(f"{p} [global] mode must be one of {MODES}, got {g.get('mode')!r}")
    if not g.get("source"):
        raise PriorSpecError(f"{p} [global]: 'source' is required")
    if g.get("aggregation", "sum") not in ("mean", "sum"):
        raise PriorSpecError(f"{p} [global] aggregation must be 'mean' or 'sum'")
    bad = set(spec.get("initialization") or {}) - INIT_KEYS
    if bad:
        raise PriorSpecError(f"{p} [initialization]: unknown keys {sorted(bad)}")
    for name, entry in (spec.get("group") or {}).items():
        if not _IDENT.match(str(name)):
            raise PriorSpecError(f"{p}: group {name!r} is not a parameter group id (a letter or _, then letters, "
                                 f"digits or _; the presets' groups: {GROUPS})")
        _check_entry(p, f"group.{name}", entry)
    for name, entry in (spec.get("entity") or {}).items():
        grp, _, ent = str(name).partition(":")
        if not _IDENT.match(grp) or (":" in str(name) and not ent):
            raise PriorSpecError(f"{p}: entity key {name!r} must be '<group>:<entity>', or a global group's id "
                                 "(such as 'tf_scale')")
        _check_entry(p, f"entity.{name}", entry)
    from phoskintime.networkmodel.fit.graph_prior import LaplacianError, check_entries

    try:
        spec["laplacian"] = check_entries(spec.get("laplacian"), str(p))
    except LaplacianError as err:
        raise PriorSpecError(str(err)) from None
    return spec


def _check_entry(p, where, entry):
    """Raise PriorSpecError for unknown keys, an unknown family or a scale other than linear/log in one entry."""
    if "waiver" in entry:
        raise PriorSpecError(f"{p} [{where}]: 'waiver' was removed (V73 (3), owner decision 2026-12-22): every prior "
                             f"is truncated to its bounds, and a prior you write must have at least {MIN_MASS:.0%} of "
                             "its mass inside them; widen or move it")
    bad = set(entry) - ENTRY_KEYS
    if bad:
        raise PriorSpecError(f"{p} [{where}]: unknown keys {sorted(bad)}")
    if "family" in entry and entry["family"] not in FAMILIES:
        raise PriorSpecError(f"{p} [{where}]: family must be one of {FAMILIES}, got {entry['family']!r}")
    if "scale" in entry and entry["scale"] not in ("linear", "log"):
        raise PriorSpecError(f"{p} [{where}]: scale must be 'linear' or 'log'")


def _phi(x):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _mass_inside(family, scale, c, w, lo, hi):
    """Prior probability mass inside ``[lo, hi]`` for the family, centre ``c`` and width ``w`` (1 for flat)."""
    if family == "flat":
        return 1.0
    if family == "halfnormal":
        return 2.0 * (_phi(hi / w) - _phi(lo / w))
    if family in ("lognormal", "hierarchical_lognormal") or scale == "log":
        return _phi((math.log(hi) - math.log(c)) / w) - _phi((math.log(lo) - math.log(c)) / w)
    return _phi((hi - c) / w) - _phi((lo - c) / w)


def resolve(spec: dict, parameter_names, lower, upper, *, fixed=None, kinopt_beta=None, regularization_lambda=None,
            pseudo_observation_weight=None, spec_path=None, calibration=None, graphs=None, scopes=None) -> "Prior":
    """Resolve a validated spec into a per-parameter Prior. ``lower``/``upper``: physical design bounds per parameter
    (before any fixing); ``fixed``: boolean mask of parameters held fixed (not validated; left out of the term).

    Per parameter, the group entry is overlaid by its entity entry (implicit flat for the weight-smoothing λ). Mode
    "none" makes every prior flat. The centre and width are resolved (``_resolve_center``, ``_resolve_width``) and,
    every prior is truncated to its bounds, and for every free unpooled parameter at least ``MIN_MASS`` of the prior
    mass must lie inside the bounds (V73 (3); the package's own priors too, owner decision 2026-12-22). Pools "fixed_tau" get one hyperparameter row each; members of "empirical_bayes" pools start at
    (mean ln design middle, width 1) with their independent values kept under "independent".

    Args:
        spec (dict): A spec from ``load_spec``.
        parameter_names (Sequence[str]): Fitted parameter names in θ order.
        lower (array-like): Physical lower bounds per parameter.
        upper (array-like): Physical upper bounds per parameter.
        fixed (array-like | None): Boolean mask of fixed parameters.
        kinopt_beta (dict | None): {kinase: KinOpt β} for the "kinopt_beta" centre.
        regularization_lambda (float | None): The config's lambda_prior, for strength "regularization_lambda".
        pseudo_observation_weight (float | None): Weight of one pseudo-observation, for strength
            "pseudo_observation".
        spec_path (str | Path | None): The priors file (recorded; base folder of ``group_by`` files).
        calibration (dict | None): Calibration record kept on the Prior (noise_var, kappa_1, ...).
        graphs (dict | None): ``fit.graph_prior.network_graphs`` of the model, for a ``[[laplacian]]`` built-in graph.
        scopes (dict | None): group -> per (``kinase``, ``protein``, ``site``), for the built-in graphs.

    Returns:
        Prior: The resolved prior.

    Raises:
        PriorSpecError: If the spec cannot be resolved for these parameters (uncovered or unknown parameter, missing
            source, invalid centre/width/pooling, centre outside the bounds, too little mass inside the bounds,
            unused entity entries, or a missing strength input).
    """
    g = spec["global"]
    mode = g["mode"]
    strength = g.get("strength", 1.0)
    if strength == "regularization_lambda":
        if regularization_lambda is None:
            raise PriorSpecError("strength = 'regularization_lambda' needs the config's lambda_prior")
        strength = float(regularization_lambda)
    elif strength == "pseudo_observation":
        if pseudo_observation_weight is None:
            raise PriorSpecError("strength = 'pseudo_observation' needs the run's pseudo_observation_weight "
                                 "(phoskintime.networkmodel.fit.priors.pseudo_observation_weight)")
        strength = float(g.get("pseudo_observations", 1.0)) * float(pseudo_observation_weight)
    strength = float(strength)
    if mode != "none" and not strength >= 0.0:
        raise PriorSpecError(f"strength must be >= 0, got {strength}")
    groups, entities = spec.get("group") or {}, spec.get("entity") or {}
    used_entities = set()
    subgroup_files = {}
    rows = []
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    fixed_mask = np.zeros(len(parameter_names), dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
    present = {parse_parameter_name(str(n))[0] for n in parameter_names}
    unknown = sorted(set(groups) - present - set(GROUPS))  # a preset group the model lacks: covers nothing, ignored
    if unknown:
        raise PriorSpecError(f"Priors file names unknown group(s) {unknown}: the model's groups are "
                             f"{sorted(present)} (an entry for a preset group the model does not have is ignored)")
    for k, name in enumerate(parameter_names):
        grp, ent = parse_parameter_name(str(name))
        if not _IDENT.match(grp):  # a mechanism file's own group carries its prior (with_declared) or the file's
            raise PriorSpecError(f"Parameter {name!r} belongs to no parameter group")
        key = f"{grp}:{ent}" if ent else grp
        entry = dict(groups.get(grp, {}))
        if not entry and grp in IMPLICIT_FLAT:
            entry = {"family": "flat", "source": IMPLICIT_FLAT[grp]}
        if key in entities:
            entry.update(entities[key])
            used_entities.add(key)
        if mode == "none":
            entry = {"family": "flat", "source": entry.get("source") or g["source"]}
        if "family" not in entry:
            raise PriorSpecError(f"Parameter {name!r} is not covered by the priors file (no group.{grp} or entity)")
        fam = entry["family"]
        if not entry.get("source"):
            raise PriorSpecError(f"Parameter {name!r}: 'source' is required")
        lo, hi = float(lower[k]), float(upper[k])
        fixed = bool(fixed_mask[k])
        scale = entry.get("scale", "log" if fam in ("lognormal", "hierarchical_lognormal") else "linear")
        if fam in ("lognormal", "hierarchical_lognormal") and scale != "log":
            raise PriorSpecError(f"Parameter {name!r}: family {fam} is on the log scale")
        c = w = float("nan")
        cspec, wspec = entry.get("center"), entry.get("width")
        note = None
        if fam != "flat":
            c, note = _resolve_center(name, grp, ent, entry, lo, hi, kinopt_beta, fam)
            w = _resolve_width(name, entry, lo, hi, scale, c)
            if not (w > 0.0 and math.isfinite(w)):
                raise PriorSpecError(f"Parameter {name!r}: width must be > 0, got {w}")
            if fixed:
                pass  # fixed parameter (lower == upper, e.g. no data influence): not validated, left out of the term
            elif fam != "halfnormal" and not (lo <= c <= hi):
                raise PriorSpecError(f"Parameter {name!r}: centre {c:.6g} outside the bounds [{lo:.6g}, {hi:.6g}]")
        pooling = entry.get("pooling", "group_mean" if fam == "hierarchical_lognormal" else "none")
        if pooling in REMOVED_POOLING:
            raise PriorSpecError(
                f"Parameter {name!r}: pooling = {pooling!r} (tau estimated jointly with the group members under MAP) "
                "was removed: it collapses tau to its lower bound. Use 'fixed_tau', or 'empirical_bayes' (mu and tau "
                "from a Laplace-approximate marginal likelihood; POOLING_GENERAL).")
        if pooling not in POOLING_MODES + ("group_mean",):
            raise PriorSpecError(f"Parameter {name!r}: pooling must be one of {POOLING_MODES}, got {pooling!r}")
        partial = pooling in ("fixed_tau", "empirical_bayes")
        if partial and not ent:
            raise PriorSpecError(f"Parameter {name!r}: {grp} is a single (global) parameter and cannot be pooled")
        if partial and fam != "lognormal":
            raise PriorSpecError(f"Parameter {name!r}: pooling = {pooling!r} needs family 'lognormal'")
        if partial and fixed:
            pooling, partial = "none", False  # no data influence (N24): not part of any pool
        pool = ""
        if partial:
            pool = grp
            if entry.get("group_by"):
                if entry["group_by"] not in subgroup_files:
                    subgroup_files[entry["group_by"]] = _read_subgroups(entry["group_by"], spec_path)
                pool = f"{grp}:{subgroup_files[entry['group_by']].get(ent, 'default')}"
        hw = float(entry.get("hyper_width", float("nan")))
        if fam == "hierarchical_lognormal" and not (hw > 0.0):
            raise PriorSpecError(f"Parameter {name!r}: hierarchical_lognormal needs hyper_width > 0")
        mass = float("nan") if (fixed or partial) else _mass_inside(fam, scale, c, w, lo, hi)
        # V73 (3), owner decision 2026-12-22: every prior is truncated to its bounds (the fit and the samplers stay
        # inside them; for a prior with a fixed centre and width the normalising constant does not depend on θ, so
        # the objective is unchanged). Every prior passes the mass check, the package's own included (owner decision
        # 2026-12-22: no exemption; a shipped prior that fails is a bug in the shipped file).
        if not (fixed or partial) and mass < MIN_MASS:
            raise PriorSpecError(f"Parameter {name!r}: only {mass:.3f} of the prior mass inside the bounds "
                                 f"[{lo:.6g}, {hi:.6g}] (< {MIN_MASS}); widen or move the prior")
        rows.append({"parameter": str(name), "group": grp, "entity": ent, "family": fam, "center": c, "width": w,
                     "scale": scale, "pooling": pooling, "pool": pool,
                     "hyper_width": hw, "source": (f"{note}; " if note else "") + str(entry["source"]),
                     "center_spec": "" if cspec is None else str(cspec), "width_spec": "" if wspec is None else str(wspec),
                     "waiver": "", "mass_inside_bounds": mass, "lower": lo, "upper": hi,
                     "fixed": fixed, "fixed_in_term": False})
    unused = sorted(set(entities) - used_entities)
    if unused:
        raise PriorSpecError(f"Priors file names entities that are not fitted parameters: {unused[:5]}")
    hyper = []
    if mode != "none":
        for pool_id, ks in _pool_members(rows, "fixed_tau").items():
            grp = rows[ks[0]]["group"]
            hyper.append(_pooling_hyper_row(pool_id, [rows[k] for k in ks], groups.get(grp, {})))
        for pool_id, ks in _pool_members(rows, "empirical_bayes").items():
            if len(ks) < 2:
                raise PriorSpecError(f"empirical_bayes pool {pool_id!r} needs at least two free members, "
                                     f"has {len(ks)}")
            mu0 = _mean_ln_middle([rows[k] for k in ks])
            for k in ks:  # start values of the outer loop: (mean ln design middle, tau0 = 1)
                rows[k]["independent"] = {key: rows[k][key] for key in ("center", "width", "source")}
                rows[k].update(center=math.exp(mu0), width=1.0,
                               source=f"{EB_NOTE} (start values); {rows[k]['source']}")
    lap = _resolve_laplacian(spec, rows, graphs, scopes, spec_path) if mode != "none" else []
    return Prior(rows=rows, mode=mode, strength=strength, aggregation=g.get("aggregation", "sum"),
                 source=str(g["source"]), initialization=dict(spec.get("initialization") or {}),
                 spec_path=None if spec_path is None else str(spec_path), hyper_rows=hyper,
                 calibration=dict(calibration or {}), laplacian=lap)


def _resolve_laplacian(spec, rows, graphs, scopes, spec_path) -> list:
    """The ``[[laplacian]]`` entries with their edges (parameter names) and checks on the members' own priors."""
    from phoskintime.networkmodel.fit.graph_prior import LaplacianError, edges

    free = [r["parameter"] for r in rows if not _excluded(r)]
    by_name = {r["parameter"]: r for r in rows}
    out = []
    for e in spec.get("laplacian") or []:
        try:
            ed = edges(e, free, per=(scopes or {}).get(e["group"]), graphs=graphs, spec_path=spec_path)
        except LaplacianError as err:
            raise PriorSpecError(str(err)) from None
        for name in sorted({x for a, b, _ in ed for x in (a, b)}):
            r = by_name[name]
            if r["pooling"] not in ("none", ""):
                raise PriorSpecError(f"[[laplacian]] {e['group']}: {name} is pooled ({r['pooling']}); a group takes "
                                     "a graph-Laplacian term or pooling, not both")
            if not (r["family"] == "lognormal" or (r["family"] == "normal" and r["scale"] == "log")):
                raise PriorSpecError(f"[[laplacian]] {e['group']}: {name} has family {r['family']!r} on scale "
                                     f"{r['scale']!r}; the Laplacian is singular, so every member needs its own "
                                     "proper prior on ln θ (family 'lognormal', or 'normal' with scale 'log')")
        out.append({"group": e["group"], "graph": e["graph"], "lam": float(e["lam"]), "source": e["source"],
                    "edges": [list(x) for x in ed]})
    return out


def _read_subgroups(value, spec_path) -> dict:
    """{entity: subgroup} from a ``group_by`` CSV (columns entity, subgroup), relative to the priors file's folder."""
    p = Path(value)
    if not p.is_absolute():
        p = (Path(spec_path).parent if spec_path else Path.cwd()) / p
    if not p.is_file():
        raise PriorSpecError(f"group_by file {p} not found")
    with p.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not {"entity", "subgroup"} <= set(rows[0]):
        raise PriorSpecError(f"group_by file {p} needs the columns 'entity' and 'subgroup'")
    return {r["entity"].strip(): r["subgroup"].strip() for r in rows}


def _pool_members(rows, pooling) -> dict:
    """{pool id: row indices} of the rows with this pooling (fixed parameters are never pooled)."""
    out = {}
    for k, r in enumerate(rows):
        if r.get("pooling") == pooling and not r.get("fixed"):  # older files keep fixed rows marked as pooled
            out.setdefault(r["pool"] or r["group"], []).append(k)
    return out


def _mean_ln_middle(rows) -> float:
    """Mean over the rows of the log of the geometric middle of their bounds."""
    return float(np.mean([0.5 * (math.log(r["lower"]) + math.log(r["upper"])) for r in rows]))


def _pool_label(pool_id, suffix) -> str:
    """``'c_k', 'mu' -> 'c_k_{}[mu]'``; ``'c_k:tyr' -> 'c_k_{}[tyr][mu]'`` (the ``{}`` is formatted by the caller)."""
    grp, _, sub = pool_id.partition(":")
    return f"{grp}_{{}}" + (f"[{sub}]" if sub else "") + f"[{suffix}]"


def _pooling_hyper_row(pool_id, pooled, entry):
    """Hyperparameter row of one pooling = "fixed_tau" pool: mu (row 'center' = mu0 = mean ln design middle of the
    members, in ln units; 'width' = the hyperprior sd s_mu, default the members' mean sd_log; 'hyper_width' = the FIXED
    tau, default 1.0; bounds = the physical box of exp(mu)). Fitted physical coordinate: exp(mu)."""
    grp = pooled[0]["group"]
    sbar = float(np.mean([r["width"] for r in pooled]))
    mu0 = _mean_ln_middle(pooled)
    s_mu = float(entry.get("mu_width", sbar))
    tau = float(entry.get("tau", 1.0))
    if not (tau > 0.0 and s_mu > 0.0):
        raise PriorSpecError(f"{pool_id} pooling fixed_tau: need tau > 0 and mu_width > 0")
    lo = float(min(r["lower"] for r in pooled))
    hi = float(max(r["upper"] for r in pooled))
    return {"group": f"{grp}_hyper", "pooling": "fixed_tau", "pool": pool_id, "hyper_width": tau, "waiver": "",
            "mass_inside_bounds": float("nan"), "fixed": False, "fixed_in_term": False, "center_spec": "design_middle",
            "width_spec": "mu_width" if "mu_width" in entry else f"mean {grp} width",
            "parameter": _pool_label(pool_id, "mu").format("hyper"), "entity": "mu", "family": "hyper_normal",
            "center": mu0, "width": s_mu, "scale": "log", "lower": lo, "upper": hi,
            "source": f"{POOLING_NOTE.format(group=grp)}; mu ~ N(mean ln design middle = {mu0:.6g}, sd_log = "
                      f"{s_mu:.6g}); tau = {tau:g} fixed; fitted coordinate exp(mu) in the {grp} design box "
                      f"[{lo:.6g}, {hi:.6g}]"}


MODALITIES = ("protein", "mrna", "phospho")
NOISE_VAR_RULES = ("design_delta",)


def resolve_noise_var(spec, delta=None) -> dict:
    """The residual-variance scale per modality behind one pseudo-observation (owner DECISIONS_S2 item 2).
    ``[global] noise_var`` = "design_delta" (default): delta² on the fitted fold-change scale for every modality,
    delta = the design-bound relative noise (phoskintime.networkmodel.utils.DESIGN_DELTA_ASSUMED = 0.1 unless replicate-derived);
    a table {protein, mrna, phospho}: explicit values. (The "pilot" rule, which never ran, was removed in v0.7.0.)
    Returns {"rule", "values", "delta" (design_delta only)}.

    Args:
        spec (dict): The priors spec.
        delta (float | None): Design delta; None uses ``utils.DESIGN_DELTA_ASSUMED``.

    Returns:
        dict: rule, values and delta as above.

    Raises:
        PriorSpecError: If noise_var is not a known rule or a valid table.
    """
    from phoskintime.networkmodel.utils import DESIGN_DELTA_ASSUMED

    nv = (spec.get("global") or {}).get("noise_var", "design_delta")
    if isinstance(nv, dict):
        bad = set(nv) - set(MODALITIES)
        if bad or not all(float(v) > 0.0 for v in nv.values()):
            raise PriorSpecError(f"noise_var table: keys from {MODALITIES} with positive values, got {nv}")
        return {"rule": "table", "values": {m: float(v) for m, v in nv.items()}, "delta": None}
    if nv == "design_delta":
        d = float(DESIGN_DELTA_ASSUMED if delta is None else delta)
        return {"rule": "design_delta", "values": {m: d * d for m in MODALITIES}, "delta": d}
    if nv == "pilot":
        raise PriorSpecError("[global] noise_var = \"pilot\" was removed in v0.7.0: use \"design_delta\" or a table "
                             "{protein, mrna, phospho}")
    raise PriorSpecError(f"[global] noise_var must be one of {NOISE_VAR_RULES} or a table, got {nv!r}")


def pseudo_observation_weight(noise_var, n_obs, lambdas=None) -> float:
    """Objective weight of ONE pseudo-observation (owner DECISIONS_S2 item 2):
    kappa_1 = mean over modalities with data (N_m > 0) and lambda_m > 0 of lambda_m · noise_var_m / N_m.
    The data term is Σ_m lambda_m (1/N_m) Σ e²; read as a Gaussian likelihood with variance noise_var_m, one
    observation's −log-likelihood unit e²/(2 noise_var_m) weighs 2 lambda_m noise_var_m / N_m in objective units, and a
    pseudo-observation adds r²/2, i.e. kappa_1 r².

    Args:
        noise_var (dict): {modality: noise_var_m}.
        n_obs (dict): {modality: N_m}.
        lambdas (dict | None): {modality: lambda_m}; absent modalities weigh 1.

    Returns:
        float: kappa_1.

    Raises:
        PriorSpecError: If no modality has data, lambda > 0 and a noise_var value.
    """
    lambdas = lambdas or {}
    terms = [float(lambdas.get(m, 1.0)) * float(noise_var[m]) / float(n) for m, n in n_obs.items()
             if n and m in noise_var and float(lambdas.get(m, 1.0)) > 0.0]
    if not terms:
        raise PriorSpecError("pseudo_observation_weight: no modality with data, lambda > 0 and a noise_var value")
    return float(sum(terms) / len(terms))


def with_ck_centre(spec: dict, centre: str) -> dict:
    """The priors spec with the c_k centre rule of ``[networkmodel] ck_prior_centre`` (DECISIONS_S6B 1; N38).

    "kinopt_beta": the spec as written. "design": every c_k entry (the group and per-kinase overrides) whose centre is
    the resolver "kinopt_beta" gets "design_geomean" (the geometric middle of the c_k design box) instead; numeric
    centres and other resolvers are kept. The runner records the rule in metadata ("priors" ck_prior_centre).

    Args:
        spec (dict): The priors spec (not modified).
        centre (str): "kinopt_beta" or "design".

    Returns:
        dict: ``spec`` itself for "kinopt_beta", else a modified deep copy.

    Raises:
        PriorSpecError: If ``centre`` is neither value.
    """
    import copy

    if centre == "kinopt_beta":
        return spec
    if centre != "design":
        raise PriorSpecError(f"ck_prior_centre must be 'kinopt_beta' or 'design', got {centre!r}")
    out = copy.deepcopy(spec)

    def _fix(entry):
        """Switch one entry's "kinopt_beta" centre to "design_geomean" (dropping floor and fallback)."""
        if isinstance(entry, dict) and entry.get("center") == "kinopt_beta":
            entry["center"] = "design_geomean"
            entry.pop("center_floor", None)
            entry.pop("center_fallback", None)
            entry["source"] = f"{entry.get('source', '')}; centre: design geometric middle (ck_prior_centre = design)"

    _fix((out.get("group") or {}).get("c_k"))
    for key, entry in (out.get("entity") or {}).items():
        if str(key).startswith("c_k:"):
            _fix(entry)
    return out


def _resolve_center(name, grp, ent, entry, lo, hi, kinopt_beta, fam):
    """(centre, note). kinopt_beta: β when β > 0 (or floored by center_floor, the legacy rule); when β ≤ 0 (without a
    floor) or missing, center_fallback: a number, or "design_geomean" (note FALLBACK_NOTE, owner DECISIONS_M2 1)."""
    c = entry.get("center", 0.0 if fam == "halfnormal" else None)
    if c is None:
        raise PriorSpecError(f"Parameter {name!r}: 'center' is required for family {fam}")
    if isinstance(c, (int, float)) and not isinstance(c, bool):
        return float(c), None
    if c == "design_geomean":
        return math.sqrt(lo * hi), None
    if c == "kinopt_beta":
        if grp != "c_k":
            raise PriorSpecError(f"Parameter {name!r}: center 'kinopt_beta' applies to c_k only")
        beta = (kinopt_beta or {}).get(ent)
        fb = entry.get("center_fallback")
        if fb == "design_geomean":
            if beta is not None and float(beta) > 0.0:
                if lo <= float(beta) <= hi:
                    return float(beta), f"KinOpt β = {float(beta):.6g}"
                return math.sqrt(lo * hi), (f"{OUTSIDE_NOTE} (β = {float(beta):.6g}, box [{lo:.6g}, {hi:.6g}]); "
                                            "design-range geometric middle")
            why = FALLBACK_NOTE + ("" if beta is not None else " (no KinOpt β)")
            return math.sqrt(lo * hi), f"{why}; design-range geometric middle"
        val = float(float("nan") if fb is None else fb) if beta is None else float(beta)
        if not math.isfinite(val):
            raise PriorSpecError(f"Parameter {name!r}: no KinOpt beta and no center_fallback")
        if "center_floor" in entry:
            val = max(float(entry["center_floor"]), val)
        return val, None
    raise PriorSpecError(f"Parameter {name!r}: unknown center resolver {c!r}")


#: The sd multiple that keeps MIN_MASS (0.95) of a normal's mass on the nearer side of its centre: Φ(1.96) - Φ(-∞) =
#: 0.975 ≥ 0.95 whatever the farther side holds.
_WITHIN_Z = 1.96
WIDTH_SPECS = ("design_range/4", "design_range/4_within_bounds")


def _resolve_width(name, entry, lo, hi, scale, c=float("nan")):
    """Width of one entry, on the family's scale (ln units on the log scale):

    - a number;
    - "design_range/4": a quarter of the box;
    - "design_range/4_within_bounds": a quarter of the box, narrowed so that the prior keeps at least MIN_MASS of its
      mass inside the bounds: ``min(range/4, d / 1.96)``, with ``d`` the distance from the centre ``c`` to the nearer
      bound (owner decision 2026-12-22, V73 (3): the shipped c_k prior, centred at KinOpt's β, failed the mass check
      for any β away from the box's geometric middle). A centre on a bound (``d = 0``) keeps range/4, and the mass
      check then refuses it.
    """
    w = entry.get("width")
    if isinstance(w, (int, float)) and not isinstance(w, bool):
        return float(w)
    if w in WIDTH_SPECS:
        log = scale == "log"
        quarter = (math.log(hi) - math.log(lo)) / 4.0 if log else (hi - lo) / 4.0
        if w == "design_range/4":
            return quarter
        if log:
            d = min(math.log(hi) - math.log(c), math.log(c) - math.log(lo)) if c > 0 else float("nan")
        else:
            d = min(hi - c, c - lo)
        return min(quarter, d / _WITHIN_Z) if (math.isfinite(d) and d > 0.0) else quarter
    raise PriorSpecError(f"Parameter {name!r}: width must be a number or one of {list(WIDTH_SPECS)}, got {w!r}")


def _is_true(v) -> bool:
    """A ``fixed`` flag as resolved (bool) or as read back from priors_resolved.csv (bool, "True", 1)."""
    return v is True or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 1) or str(v).strip().lower() == "true"


def _excluded(row) -> bool:
    """Whether a row is left out of the prior term: a fixed parameter, unless the run recorded fixed parameters inside
    the term (``fixed_in_term``: every run fitted before 2026-12-02, whose priors_resolved.csv lacks the column)."""
    return _is_true(row.get("fixed")) and not _is_true(row.get("fixed_in_term", False))


class PriorPlan:
    """The group structure of a prior's rows, built once (KNOWN_ISSUES V64): per (family, scale, group) of
    ``Prior._groups`` its row indices, the index array, the centre and width arrays and the values derived from them
    alone (ln c, the mean of ln c, whether every width is 1, the hyper width), and the number of rows in the term.

    The arrays are the ones ``Prior.residuals`` built at every evaluation, made by the same calls, so every term is
    bit-identical. ``current`` says whether the prior's rows are still the ones the plan was built from: the same list
    holding the same row dicts. A prior's rows are not changed in place: a change makes a new prior (``replace``,
    ``with_pool_values``, ``independent``; empirical Bayes), which builds its own plan; code that does change a row in
    place calls ``Prior.forget_plan``.
    """

    def __init__(self, prior: "Prior"):
        rows = prior.rows
        self.rows, self.items = rows, list(rows)
        self.n = len(rows)
        groups = {}
        for k, r in enumerate(rows):
            fam = r["family"]
            if _excluded(r):
                continue  # fixed (no data influence, N24/N31): not part of the prior term (owner decision 2026-12-02)
            if r.get("pooling") == "fixed_tau":
                continue  # pooled members: their term comes from _pooled() with the fitted mu
            key = (fam, r["scale"], r["group"] if fam == "hierarchical_lognormal" else "")
            groups.setdefault(key, []).append(k)
        self.groups = groups
        self.blocks = []
        for (fam, scale, _grp), ks in groups.items():
            if fam == "flat":
                continue
            c = np.asarray([rows[k]["center"] for k in ks], dtype=np.float64)
            w = np.asarray([rows[k]["width"] for k in ks], dtype=np.float64)
            block = {"family": fam, "scale": scale, "ks": ks, "index": None if ks == list(range(self.n)) else
                     np.asarray(ks), "c": c, "w": w, "unit_width": bool(np.all(w == 1.0))}
            if fam == "hierarchical_lognormal":
                block["mean_ln_c"] = float(np.mean(np.log(c)))
                block["hyper_width"] = float(rows[ks[0]]["hyper_width"])
            elif not (fam == "halfnormal" or (fam == "normal" and scale == "linear")):
                block["ln_c"] = np.log(c)
            self.blocks.append(block)
        self.n_free = sum(1 for r in rows if not _excluded(r))
        self.consts = {}  # (strength, laplacian identity) -> the constant of neg_log_density

    def current(self, prior: "Prior") -> bool:
        rows = prior.rows
        return rows is self.rows and len(rows) == len(self.items) and all(a is b for a, b in zip(rows, self.items))


@dataclass
class Prior:
    """Resolved prior, one row per fitted parameter (in parameter-vector order).

    Attributes:
        rows (list): One dict per fitted parameter (columns of ``RESOLVED_COLUMNS`` plus pool and, for
            empirical_bayes members, the independent values).
        mode (str): "penalty", "likelihood" or "none".
        strength (float): The prior strength.
        aggregation (str): "mean" or "sum" (penalty mode).
        source (str): The spec's global source.
        initialization (dict): The spec's ``[initialization]`` table (recorded only).
        spec_path (str | None): The priors file, or the priors_resolved.csv it was read from.
        hyper_rows (list): One row per fitted hyperparameter (pooling fixed_tau), on the tail of θ.
        calibration (dict): noise_var rule/values, kappa_1, n_obs, lambdas (DECISIONS_S2 2).
        pool_rows (list): empirical_bayes pools' mu and tau (recorded, not fitted coordinates).
    """
    rows: list
    mode: str
    strength: float
    aggregation: str
    source: str
    initialization: dict
    spec_path: str | None = None
    hyper_rows: list = field(default_factory=list)
    calibration: dict = field(default_factory=dict)  # noise_var rule/values, kappa_1, n_obs, lambdas (DECISIONS_S2 2)
    pool_rows: list = field(default_factory=list)  # empirical_bayes: the pools' mu and tau (not fitted coordinates)
    #: [[laplacian]] terms: {group, graph, lam, source, edges: [[parameter a, parameter b, weight]]} (fit.graph_prior)
    laplacian: list = field(default_factory=list)
    #: λ option 4 terms: {edge_set, kappa, rows: [{members, centre}]} (fit.dirichlet; set by ``with_dirichlet``)
    dirichlet: list = field(default_factory=list)
    #: latent TFs' smoothness terms (V71, model.latent_tf): {tf, condition, members, strength}; set by ``with_rw2``
    rw2: list = field(default_factory=list)

    @property
    def n(self) -> int:
        """Number of fitted parameters (rows)."""
        return len(self.rows)

    @property
    def n_hyper(self) -> int:
        """Number of fitted prior hyperparameters (on the tail of θ; pooling fixed_tau: exp(mu) per pool)."""
        return len(self.hyper_rows)

    def hyper_init(self):
        """Physical start values of the hyperparameters: exp(mu0), clipped into their bounds."""
        return np.asarray([min(max(math.exp(h["center"]), h["lower"]), h["upper"]) for h in self.hyper_rows],
                          dtype=np.float64)

    def hyper_bounds(self):
        """(lower, upper) physical bounds of the hyperparameters as float64 arrays."""
        return (np.asarray([h["lower"] for h in self.hyper_rows], dtype=np.float64),
                np.asarray([h["upper"] for h in self.hyper_rows], dtype=np.float64))

    def pools(self, pooling) -> dict:
        """{pool id: parameter indices} for pooling "fixed_tau" or "empirical_bayes"."""
        return _pool_members(self.rows, pooling) if self.mode != "none" else {}

    def initial_pool_values(self) -> dict:
        """{pool id: (mu, tau)} of the empirical_bayes pools as the rows hold them."""
        return {g: (math.log(self.rows[ks[0]]["center"]), float(self.rows[ks[0]]["width"]))
                for g, ks in self.pools("empirical_bayes").items()}

    def independent(self) -> "Prior":
        """The same prior with the empirical_bayes pooling switched off (the "none" prior of the outer loop's run 0)."""
        rows = [{**r, **r["independent"], "pooling": "none", "pool": ""} if "independent" in r else dict(r)
                for r in self.rows]
        return replace(self, rows=rows, pool_rows=[])

    def with_pool_values(self, values, iteration=None, shifts=None, flags=None) -> "Prior":
        """A copy with the empirical_bayes pools at the given (mu, tau): members become lognormal(exp(mu), tau)."""
        rows = [dict(r) for r in self.rows]
        pool_rows = []
        note = EB_NOTE + ("" if iteration is None else f", iteration {iteration}") + "".join(f"; {f}" for f in
                                                                                             (flags or []))
        for g, ks in self.pools("empirical_bayes").items():
            mu, tau = (float(v) for v in values[g])
            for k in ks:
                shift = (shifts or {}).get(rows[k]["parameter"])
                rows[k].update(center=math.exp(mu), width=tau, source=f"{note}; pool {g}" + (
                    "" if shift is None else f"; shift in ln vs pooling none {shift:+.6g}"))
            for what, v in (("mu", mu), ("tau", tau)):
                grp = rows[ks[0]]["group"]
                pool_rows.append({
                    "parameter": _pool_label(g, what).format("pool"), "group": f"{grp}_pool", "entity": what,
                    "family": "pool_value", "center": v, "width": float("nan"), "scale": "log",
                    "pooling": "empirical_bayes", "pool": g, "hyper_width": float("nan"), "source": note,
                    "center_spec": "", "width_spec": "", "waiver": "", "mass_inside_bounds": float("nan"),
                    "lower": float("nan"), "upper": float("nan"), "fixed": True, "fixed_in_term": False})
        return replace(self, rows=rows, pool_rows=pool_rows)

    def fallback_entities(self):
        """Parameters whose centre is the design-middle fallback (KinOpt β ≤ 0 or missing)."""
        return [r["parameter"] for r in self.rows if str(r["source"]).startswith((FALLBACK_NOTE, OUTSIDE_NOTE))]

    def without_term(self) -> "Prior":
        """Same layout (incl. hyperparameters), no prior term: the data-only objective of a run with this prior."""
        return Prior(rows=self.rows, mode="none", strength=self.strength, aggregation=self.aggregation,
                     source=self.source, initialization=self.initialization, spec_path=self.spec_path,
                     hyper_rows=self.hyper_rows, pool_rows=self.pool_rows, laplacian=self.laplacian,
                     dirichlet=self.dirichlet, rw2=self.rw2)

    def with_rw2(self, terms: list) -> "Prior":
        """This prior with the latent TFs' RW2 smoothness terms (``model.latent_tf.rw2_blocks``; V71, owner decision
        2026-12-22). Each is N(0, (s DᵀD)⁻¹) on the ln knot values, the same in both modes (its strength s is its
        own, not the priors file's); mode "none" or strength 0 is refused: the smoothness prior is part of the latent
        model. The members' own rows are flat; their ``mass_inside_bounds`` is the RW2 marginal's."""
        if not terms:
            return self
        if self.mode == "none" or self.strength == 0.0:
            raise PriorSpecError("data_drive_fallback = \"latent\": the latent TFs' smoothness prior (RW2) is part of "
                                 "their model; it needs a priors file in mode \"penalty\" or \"likelihood\" with "
                                 f"strength > 0, got mode {self.mode!r}, strength {self.strength:g}")
        from phoskintime.networkmodel.model.latent_tf import rw2_marginal_mass

        rows = [dict(r) for r in self.rows]
        pos = {r["parameter"]: k for k, r in enumerate(rows)}
        for t in terms:
            for name in t["members"]:
                if rows[pos[name]]["family"] != "flat":
                    raise PriorSpecError(f"{name}: a latent TF's knot takes the RW2 prior only; its row has family "
                                         f"{rows[pos[name]]['family']!r}")
            ks = [pos[m] for m in t["members"]]
            mass = rw2_marginal_mass(len(ks), t["strength"], (rows[ks[0]]["lower"], rows[ks[0]]["upper"]))
            for k, m in zip(ks, mass):
                rows[k]["mass_inside_bounds"] = m
        return replace(self, rows=rows, rw2=[dict(t) for t in terms])

    def _rw2_index(self):
        """Per RW2 term: (member row indices, D, sqrt(c)) with c the factor that makes the term ½ s ‖Dℓ‖² in this
        prior's units (penalty: s / (2κ); likelihood: s / strength), cached."""
        from phoskintime.networkmodel.model.latent_tf import rw2_matrix

        key = id(self.rw2), len(self.rw2), self.mode, self.strength, self.aggregation, self.n
        cache = self.__dict__.get("_rw2_cache")
        if cache is None or cache[0] != key:
            pos = {r["parameter"]: k for k, r in enumerate(self.rows)}
            out = []
            for t in self.rw2:
                ks = np.asarray([pos[m] for m in t["members"]], dtype=int)
                base = 2.0 * self._kappa() if self.mode == "penalty" else float(self.strength)
                out.append((ks, rw2_matrix(ks.size), math.sqrt(float(t["strength"]) / base)))
            cache = (key, out)
            self.__dict__["_rw2_cache"] = cache
        return cache[1]

    def _rw2_gaussian(self):
        """Per RW2 term: (member row indices, mean 0, covariance (s DᵀD)⁻¹) on ln θ (PEtab marginals, correlation)."""
        from phoskintime.networkmodel.model.latent_tf import rw2_matrix

        pos = {r["parameter"]: k for k, r in enumerate(self.rows)}
        out = []
        for t in self.rw2:
            ks = [pos[m] for m in t["members"]]
            D = rw2_matrix(len(ks))
            out.append((ks, np.zeros(len(ks)), np.linalg.inv(float(t["strength"]) * D.T @ D)))
        return out

    def _gaussian_blocks(self):
        """The multivariate normal terms on ln θ: the [[laplacian]] terms, then the latent TFs' RW2 terms."""
        return list(self._laplacian_gaussian()) + list(self._rw2_gaussian())

    def with_dirichlet(self, terms: list) -> "Prior":
        """This prior with the λ option 4 terms (``fit.dirichlet.blocks``). Only mode "likelihood" with strength 1
        takes them: the term is a log-density on ℓ = ln v, not a penalty, and it is not tempered."""
        if not terms:
            return self
        if self.mode != "likelihood":
            raise PriorSpecError(f"the model fits network weights with a Dirichlet prior (λ option 4): it needs a "
                                 f"priors file in mode \"likelihood\", got {self.mode!r}")
        if self.strength != 1.0:
            raise PriorSpecError(f"the Dirichlet term of λ option 4 is not scaled by strength: it needs strength = 1, "
                                 f"got {self.strength:g}")
        return replace(self, dirichlet=list(terms))

    @property
    def n_free(self) -> int:
        """Number of parameters in the prior term: the rows that are not fixed."""
        return self._plan().n_free

    @property
    def active(self) -> bool:
        """True when the prior contributes a term: mode not "none", strength not 0 and some family not flat."""
        return self.mode != "none" and self.strength != 0.0 and (any(r["family"] != "flat" for r in self.rows)
                                                                 or bool(self.laplacian) or bool(self.dirichlet)
                                                                 or bool(self.rw2))

    def _laplacian_index(self):
        """Per edge of every [[laplacian]] term: (row index a, row index b, sqrt(lam·w)), cached."""
        key = id(self.laplacian), len(self.laplacian)
        cache = self.__dict__.get("_lap_cache")
        if cache is None or cache[0] != key:
            pos = {r["parameter"]: k for k, r in enumerate(self.rows)}
            ia, ib, sw = [], [], []
            for t in self.laplacian:
                for a, b, w in t["edges"]:
                    ia.append(pos[a])
                    ib.append(pos[b])
                    sw.append(math.sqrt(float(t["lam"]) * float(w)))
            cache = (key, (np.asarray(ia, dtype=int), np.asarray(ib, dtype=int), np.asarray(sw, dtype=float)))
            self.__dict__["_lap_cache"] = cache
        return cache[1]

    def laplacian_blocks(self):
        """Per [[laplacian]] term: (member row indices, μ = ln centres, D = diag(1/w²), λL) on ln θ."""
        from phoskintime.networkmodel.fit.graph_prior import laplacian as _lap

        pos = {r["parameter"]: k for k, r in enumerate(self.rows)}
        out = []
        for t in self.laplacian:
            members = sorted({x for a, b, _ in t["edges"] for x in (a, b)}, key=pos.__getitem__)
            ks = [pos[m] for m in members]
            mu = np.log([self.rows[k]["center"] for k in ks])
            D = np.diag([1.0 / float(self.rows[k]["width"]) ** 2 for k in ks])
            out.append((ks, mu, D, _lap(members, t["edges"], t["lam"])))
        return out

    def _laplacian_gaussian(self):
        """Per [[laplacian]] term: (member row indices, mean, covariance) of its multivariate normal on ln θ, at the
        precision of this term (penalty: 2κ(D + λL), κ the strength per residual; likelihood: strength·(D + λL))."""
        if self.mode == "penalty":
            kappa = self.strength / self.n if self.aggregation == "mean" else self.strength
            scale = 2.0 * kappa
        else:
            scale = self.strength
        out = []
        for ks, mu, D, L in self.laplacian_blocks():
            Q = D + L
            cov = np.linalg.inv(scale * Q)
            mean = np.linalg.solve(Q, D @ mu)
            out.append((ks, mean, cov))
        return out

    def _plan(self) -> PriorPlan:
        """The rows' group structure (``PriorPlan``), built on first use and again when the rows change (V64)."""
        plan = self.__dict__.get("_prior_plan")
        if plan is None or not plan.current(self):
            plan = PriorPlan(self)
            self.__dict__["_prior_plan"] = plan
        return plan

    def forget_plan(self) -> None:
        """Drop the built group structure: the next evaluation builds it again (after changing a row in place)."""
        self.__dict__.pop("_prior_plan", None)

    def _groups(self):
        """Static index sets per (family, scale); hierarchical per parameter group."""
        return self._plan().groups

    def residuals(self, theta_physical):
        """Standardized residuals r (one per non-flat parameter, plus one per hierarchical group).

        Members of fixed_tau pools are left out (their term is ``_pooled``).

        Args:
            theta_physical (array-like): Physical parameter values in row order.

        Returns:
            Array: The residuals (empty when every family is flat).
        """
        th = np.asarray(theta_physical)
        parts = []
        for b in self._plan().blocks:  # the group structure, built once (V64); flat groups have no block
            fam, scale = b["family"], b["scale"]
            x = th if b["index"] is None else th[b["index"]]
            if fam == "halfnormal":
                d = x
            elif fam == "normal" and scale == "linear":
                d = x - b["c"]
            elif fam == "hierarchical_lognormal":
                lx = np.log(x)
                m = np.mean(lx)
                d = lx - m
                parts.append(np.reshape((m - b["mean_ln_c"]) / b["hyper_width"], (1,)))
            else:  # lognormal, or normal on the log scale
                d = np.log(x) - b["ln_c"]
            parts.append(d if b["unit_width"] else d / b["w"])
        if self.laplacian and self.mode != "none":  # √(λw)(ln θ_a − ln θ_b) per edge (fit.graph_prior)
            ia, ib, sw = self._laplacian_index()
            parts.append(sw * (np.log(th[ia]) - np.log(th[ib])))
        if self.rw2 and self.mode != "none":  # V71: sqrt(c) · D ln y per latent TF curve (model.latent_tf)
            for ks, D, c in self._rw2_index():
                parts.append(c * (D @ np.log(th[ks])))
        if not parts:
            return np.zeros((0,), dtype=th.dtype)
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _constant(self, strength) -> float:
        """The θ-free part of ``neg_log_density`` at this strength: the normalising constants of the families and of
        the [[laplacian]] terms. Computed once per strength and set of rows (V64), by the same additions in the same
        order as at every evaluation before."""
        plan = self._plan()
        key = (float(strength), id(self.laplacian), len(self.laplacian), id(self.rw2), len(self.rw2))
        if key in plan.consts:
            return plan.consts[key]
        const = 0.0
        ls = 0.5 * math.log(float(strength))
        for (fam, scale, _grp), ks in plan.groups.items():
            if fam == "flat":
                continue
            for k in ks:
                const += math.log(self.rows[k]["width"]) - ls + 0.5 * math.log(2.0 * math.pi)
                if fam == "halfnormal":
                    const -= math.log(2.0)
            if fam == "hierarchical_lognormal":
                const += math.log(self.rows[ks[0]]["hyper_width"]) - ls + 0.5 * math.log(2.0 * math.pi)
        for _ks, mu, D, L in self.laplacian_blocks():  # the members' density is N(m, (strength (D + λL))⁻¹)
            Q = D + L
            m = np.linalg.solve(Q, D @ mu)
            const -= 0.5 * (np.linalg.slogdet(Q)[1] - np.linalg.slogdet(D)[1])
            const -= 0.5 * float(strength) * float(mu @ D @ mu - m @ Q @ m)  # completing the square
        for t in self.rw2:  # N(0, (s DᵀD)⁻¹) on ln y, det DᵀD = 1: (n/2)(ln 2π − ln s); its truncation's normaliser
            n_k = len(t["members"])  # is a constant (nothing in it is fitted) and left out, as for every fixed prior
            const += 0.5 * n_k * (math.log(2.0 * math.pi) - math.log(float(t["strength"])))
        plan.consts[key] = const
        return const

    def neg_log_density(self, theta_physical, strength=1.0):
        """−Σ log p(θ_i) with normalized family densities whose widths are w/sqrt(strength) (strength = precision
        multiplier, i.e. pseudo-observations); flat: 0; lognormal and hierarchical_lognormal are the normal density on
        ln θ (no 1/θ Jacobian, V28): the minimiser is the MAP in log coordinates.

        Args:
            theta_physical (array-like): Physical parameter values in row order.
            strength (float): Precision multiplier.

        Returns:
            Array: The scalar −log density.

        Raises:
            NotImplementedError: If the prior has fixed_tau hyperparameters.
        """
        if self.n_hyper:
            raise NotImplementedError("mode 'likelihood' with fixed_tau pooling is not implemented")
        th = np.asarray(theta_physical)
        r = self.residuals(th)
        total = 0.5 * float(strength) * np.sum(r * r)
        const = self._constant(strength)
        if self.dirichlet and self.mode != "none":  # λ option 4: the Gamma-representation density on ℓ = ln v
            from phoskintime.networkmodel.fit.dirichlet import neg_log_density as _dir

            pos = {r["parameter"]: k for k, r in enumerate(self.rows)}
            total += _dir(self.dirichlet, lambda name: th[pos[name]])
        return total + const

    def _kappa(self) -> float:
        """The penalty's multiplier per squared residual (strength, or strength / n under aggregation "mean")."""
        return self.strength / self.n if self.aggregation == "mean" else self.strength

    def _pool_log_z(self, ks, mu, tau) -> float:
        """Σ_k log Z_k(mu) of a fixed_tau pool: each member's N(mu, τ_eff²) on ln θ truncated to its bounds, τ_eff
        the effective sd of the penalty term (``_sigma_eff``)."""
        sd = self._sigma_eff(tau)
        a = np.log([self.rows[k]["lower"] for k in ks])
        b = np.log([self.rows[k]["upper"] for k in ks])
        if _far_from_bounds(mu, sd, a, b):  # Z = 1 in floating point: the term is exactly the untruncated one
            return 0.0
        return float(np.sum(truncation_log_z(mu, sd, a, b)))

    def _pooled(self, theta_physical, hyper_physical):
        """pooling fixed_tau, in penalty units (the term is multiplied by κ = ``_kappa``), summed over the pools:
        Σ_k ((ln θ_k − mu)/tau)² + ((mu − mu0)/s_mu)² + Σ_k log Z_k(mu) / κ,  mu = ln(hyper), tau fixed.

        Z_k(mu) is the normaliser of member k's prior truncated to its bounds (owner decision 2026-12-22): it depends
        on the fitted mu, so it is part of the objective (a fixed constant would bias mu towards the bounds). The
        hyperprior on mu has a fixed centre and width, so its own normaliser is a constant and left out."""
        pools = _pool_members(self.rows, "fixed_tau")
        th, hyper = np.asarray(theta_physical), np.asarray(hyper_physical)
        total = 0.0
        kappa = self._kappa()
        for j, h in enumerate(self.hyper_rows):
            ks = pools[h.get("pool") or h["group"][: -len("_hyper")]]
            mu, tau = np.log(hyper[j]), float(h["hyper_width"])
            total = total + (np.sum(((np.log(th[np.asarray(ks)]) - mu) / tau) ** 2)
                             + ((mu - h["center"]) / h["width"]) ** 2)
            total = total + self._pool_log_z(ks, float(mu), tau) / kappa
        return total

    def term(self, theta_physical, hyper_physical=None):
        """The objective's prior term, or None when mode is 'none' / every family is flat.
        ``hyper_physical``: the fitted hyperparameters exp(mu) when the prior has them (pooling fixed_tau).

        Penalty mode: strength · Σ r² (aggregation "sum") or divided by the number of parameters ("mean"), with the
        fixed_tau pool terms added; likelihood mode: ``neg_log_density`` at this strength.

        Args:
            theta_physical (array-like): Physical parameter values in row order.
            hyper_physical (array-like | None): Physical hyperparameter values.

        Returns:
            float | None: The term, or None when the prior is not active.

        Raises:
            ValueError: If the prior has hyperparameters and ``hyper_physical`` is None.
        """
        if not self.active:
            return None
        if self.n_hyper and hyper_physical is None:
            raise ValueError("this prior has fitted hyperparameters (pooling fixed_tau): pass hyper_physical")
        if self.mode == "penalty":
            r = np.asarray(self.residuals(theta_physical))
            if not self.n_hyper:
                if self.aggregation == "mean":
                    return self.strength * (float(np.sum(r * r)) / max(self.n_free, 1))
                return self.strength * float(np.sum(r * r))
            total = float(np.sum(r * r)) + float(self._pooled(theta_physical, hyper_physical))
            return self.strength * (total / max(self.n_free, 1) if self.aggregation == "mean" else total)
        return self.neg_log_density(theta_physical, strength=self.strength)

    # ---- provenance ----
    def to_csv(self, path) -> str:
        """Write priors_resolved.csv; return its sha256.

        Rows: the parameters, then the hyperparameters, then the pool values, with mode, strength, aggregation and
        the calibration columns; a pool_id column only when something is pooled.

        Args:
            path (str | Path): The output file.

        Returns:
            str: The SHA-256 hex digest of the written file.
        """
        p = Path(path)
        # pool_id only when something is pooled: without pooling the file is unchanged.
        pooled = any(r.get("pool") for r in self.rows)
        with p.open("w", newline="", encoding="utf-8") as fh:
            cal = self.calibration or {}
            nv = cal.get("noise_var") or {}
            cal_cols = {"noise_var_rule": cal.get("noise_var_rule", ""),
                        **{f"noise_var_{m}": (repr(float(nv[m])) if m in nv else "") for m in MODALITIES},
                        "kappa_1": "" if cal.get("kappa_1") is None else repr(float(cal["kappa_1"]))}
            wr = csv.DictWriter(fh, fieldnames=list(RESOLVED_COLUMNS) + ["mode", "strength", "aggregation"]
                                + list(cal_cols) + (["pool_id"] if pooled else []))
            wr.writeheader()
            for r in list(self.rows) + list(self.hyper_rows) + list(self.pool_rows):
                wr.writerow({**{k: _fmt(r[k]) for k in RESOLVED_COLUMNS}, "mode": self.mode,
                             "strength": repr(float(self.strength)), "aggregation": self.aggregation, **cal_cols,
                             **({"pool_id": r.get("pool", "")} if pooled else {})})
        side = p.with_name(LAPLACIAN_FILE)
        if self.laplacian or self.rw2:  # the graph and RW2 terms do not fit the per-parameter rows: a sidecar
            import json

            side.write_text(json.dumps({"laplacian": self.laplacian, **({"rw2": self.rw2} if self.rw2 else {})},
                                       indent=1) + "\n", encoding="utf-8")
        else:
            side.unlink(missing_ok=True)
        return hashlib.sha256(p.read_bytes()).hexdigest()

    @classmethod
    def from_csv(cls, path) -> "Prior":
        """Read a run's priors_resolved.csv (rebuilds and profiles use the run's priors, never the current files).

        Args:
            path (str | Path): The CSV written by ``to_csv``.

        Returns:
            Prior: The prior (calibration not restored; initialization empty).

        Raises:
            PriorSpecError: If the file has no rows.
        """
        with Path(path).open(encoding="utf-8") as fh:
            raw = list(csv.DictReader(fh))
        if not raw:
            raise PriorSpecError(f"{path} is empty")
        num = ("center", "width", "hyper_width", "mass_inside_bounds", "lower", "upper")
        rows = []
        for r in raw:
            row = {k: (float(v) if k in num else (v == "True") if k in ("fixed", "fixed_in_term") else v)
                   for k, v in r.items() if k in RESOLVED_COLUMNS}
            if "fixed_in_term" not in r:  # a run fitted before 2026-12-02: its fixed parameters were in the term
                row["fixed_in_term"] = True
            grp = row["group"].removesuffix("_hyper").removesuffix("_pool")
            row["pool"] = r.get("pool_id") or (grp if row["pooling"] in ("fixed_tau", "empirical_bayes") else "")
            rows.append(row)
        hyper = [r for r in rows if r["group"].endswith("_hyper")]
        pool_rows = [r for r in rows if r["group"].endswith("_pool")]
        rows = [r for r in rows if not r["group"].endswith(("_hyper", "_pool"))]
        side = Path(path).with_name(LAPLACIAN_FILE)
        lap = []
        if side.is_file():
            import json

            got = json.loads(side.read_text(encoding="utf-8"))
            lap, rw2 = got.get("laplacian", []), got.get("rw2", [])
        else:
            rw2 = []
        return cls(rows=rows, mode=raw[0]["mode"], strength=float(raw[0]["strength"]),
                   aggregation=raw[0]["aggregation"], source="priors_resolved.csv", initialization={},
                   spec_path=str(path), hyper_rows=hyper, pool_rows=pool_rows, laplacian=lap, rw2=rw2)

    def metadata(self, csv_sha256=None) -> dict:
        """Provenance record for metadata.json: spec file and its SHA-256, resolved file and ``csv_sha256``, mode,
        strength, aggregation, source, initialization, parameter count, fallback centres, calibration and the
        hyperparameters."""
        spec_sha = None
        if self.spec_path and Path(self.spec_path).is_file():
            spec_sha = hashlib.sha256(Path(self.spec_path).read_bytes()).hexdigest()
        return {"spec_file": self.spec_path, "spec_sha256": spec_sha, "resolved_file": "priors_resolved.csv",
                "resolved_sha256": csv_sha256, "mode": self.mode, "strength": self.strength,
                "aggregation": self.aggregation, "source": self.source, "initialization": self.initialization,
                "n_parameters": self.n, "fallback_centres": self.fallback_entities(), "calibration": self.calibration,
                "hyperparameters": [{k: h[k] for k in ("parameter", "family", "center", "width", "lower", "upper",
                                                       "source")} for h in self.hyper_rows],
                **({"laplacian": [{"group": t["group"], "graph": t["graph"], "lam": t["lam"], "source": t["source"],
                                   "n_edges": len(t["edges"]), "file": LAPLACIAN_FILE} for t in self.laplacian]}
                   if self.laplacian else {}),
                **({"latent_tf_rw2": [{"tf": t["tf"], "condition": t["condition"], "strength": t["strength"],
                                       "n_knots": len(t["members"]), "file": LAPLACIAN_FILE} for t in self.rw2]}
                   if self.rw2 else {})}

    # ---- adapters (no new dependencies) ----
    def _sigma_eff(self, w):
        """sd of the normalized density whose −log equals this term (up to a constant) for one residual."""
        if self.mode == "penalty":
            kappa = self.strength / self.n if self.aggregation == "mean" else self.strength
            return w / math.sqrt(2.0 * kappa)
        return w / math.sqrt(self.strength)

    def to_petab(self):
        """PEtab v1 parameter-table rows (pandas DataFrame) with objective and initialization prior columns.
        parameterScale is 'log' (the multistart is log-uniform in the bounds: initializationPriorType
        parameterScaleUniform). Raises for families PEtab v1 cannot express (hierarchical_lognormal).

        Returns:
            pd.DataFrame: One row per parameter.

        Raises:
            ValueError: For fixed_tau hyperparameters or a hierarchical_lognormal family, or a Dirichlet term
                (λ option 4: PEtab has no Dirichlet prior).
        """
        import pandas as pd

        if self.dirichlet:
            from phoskintime.networkmodel.fit.dirichlet import refuse_petab

            raise ValueError(refuse_petab("the PEtab parameter table", [t["edge_set"] for t in self.dirichlet]))

        if self.n_hyper and self.mode != "penalty":
            raise ValueError("pooling fixed_tau (fitted hyperparameter mu) is defined in mode 'penalty' only")
        pooled = self.fixed_tau_marginals()
        if self.mode != "none":  # [[laplacian]] and RW2 members: the marginals of their multivariate normal on ln θ
            for ks, mean, cov in self._gaussian_blocks():
                for j, k in enumerate(ks):
                    pooled[self.rows[k]["parameter"]] = (float(mean[j]), float(math.sqrt(cov[j, j])))
        out = []
        for r in self.rows:
            fam, lo, hi = r["family"], r["lower"], r["upper"]
            row = {"parameterId": _petab_id(r["parameter"]), "parameterName": r["parameter"], "parameterScale": "log",
                   "lowerBound": lo, "upperBound": hi, "estimate": 1,
                   "initializationPriorType": "parameterScaleUniform",
                   "initializationPriorParameters": f"{math.log(lo)!r};{math.log(hi)!r}"}
            if r["parameter"] in pooled:  # fixed_tau member: its marginal prior (μ integrated out; petab_correlation)
                mu0, sd = pooled[r["parameter"]]
                row.update(objectivePriorType="parameterScaleNormal", objectivePriorParameters=f"{mu0!r};{sd!r}")
            elif self.mode == "none" or fam == "flat":
                row.update(objectivePriorType="uniform", objectivePriorParameters=f"{lo!r};{hi!r}")
            elif fam == "hierarchical_lognormal":
                raise ValueError(f"{r['parameter']}: hierarchical_lognormal has no PEtab v1 parameter-table form")
            else:
                s = self._sigma_eff(r["width"])
                if fam == "halfnormal":
                    row.update(objectivePriorType="normal", objectivePriorParameters=f"0.0;{s!r}")
                elif fam == "normal" and r["scale"] == "linear":
                    row.update(objectivePriorType="normal", objectivePriorParameters=f"{r['center']!r};{s!r}")
                else:  # lognormal or log-scale normal: the normal density on ln θ (parameterScale log; V28)
                    row.update(objectivePriorType="parameterScaleNormal",
                               objectivePriorParameters=f"{math.log(r['center'])!r};{s!r}")
            out.append(row)
        return pd.DataFrame(out)

    # ---- pooling fixed_tau as a correlated prior (PHASE_FINAL_ADD7 item 5) ----
    def _fixed_tau_pools(self):
        """[(hyper row, member row indices)] of the fixed_tau pools, in hyperparameter order."""
        pools = _pool_members(self.rows, "fixed_tau")
        return [(h, pools[h.get("pool") or h["group"][: -len("_hyper")]]) for h in self.hyper_rows]

    def fixed_tau_marginals(self) -> dict:
        """{member parameter: (mu0, sd)} of the fixed_tau pools with mu integrated out: ln θ_k ~ N(mu0, τ_eff² + s_eff²)
        (τ_eff, s_eff the effective sds of the penalty term, ``_sigma_eff``). With ``petab_correlation`` this is the
        exact Gaussian prior of the members; its MAP in θ equals the joint MAP over (θ, mu) of ``_pooled``."""
        out = {}
        for h, ks in self._fixed_tau_pools():
            sd = self._sigma_eff(math.sqrt(float(h["hyper_width"]) ** 2 + float(h["width"]) ** 2))
            for k in ks:
                out[self.rows[k]["parameter"]] = (float(h["center"]), float(sd))
        return out

    def petab_correlation(self) -> dict:
        """{(member a, member b): ρ} of the fixed_tau pools, ρ = s_mu² / (τ² + s_mu²) (the shared mu, integrated out),
        for sbmlsim's ``prior_correlation`` (a Gaussian copula of the members' marginal priors)."""
        pairs = {}
        for h, ks in self._fixed_tau_pools():
            tau, s = float(h["hyper_width"]), float(h["width"])
            rho = s * s / (tau * tau + s * s)
            names = [self.rows[k]["parameter"] for k in ks]
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    pairs[(a, b)] = rho
        if self.mode != "none":  # [[laplacian]], RW2: the correlation of the members' multivariate normal on ln θ
            for ks, _mean, cov in self._gaussian_blocks():
                sd = np.sqrt(np.diag(cov))
                corr = cov / np.outer(sd, sd)
                names = [self.rows[k]["parameter"] for k in ks]
                for i, a in enumerate(names):
                    for j in range(i + 1, len(names)):
                        if abs(corr[i, j]) > 1e-12:
                            pairs[(a, names[j])] = float(corr[i, j])
        return pairs

    def conditional_mu(self, theta_physical) -> np.ndarray:
        """The fitted hyperparameters exp(mu) that minimise ``_pooled`` for the members' values, within the
        hyperparameter's bounds. Without truncation the minimiser is mu = (Σ_k ln θ_k / τ² + mu0 / s_mu²) /
        (K / τ² + 1 / s_mu²); with the members' truncation normalisers (``_pooled``) it is found numerically from
        there (a bounded 1-D minimisation; the closed form when every member is far from its bounds)."""
        from scipy.optimize import minimize_scalar

        th = np.asarray(theta_physical, dtype=float)
        kappa = self._kappa()
        out = []
        for h, ks in self._fixed_tau_pools():
            tau, s = float(h["hyper_width"]), float(h["width"])
            tau2, s2 = tau ** 2, s ** 2
            x = np.log(th[np.asarray(ks)])
            mu = (np.sum(x) / tau2 + float(h["center"]) / s2) / (len(ks) / tau2 + 1.0 / s2)
            lo, hi = math.log(h["lower"]), math.log(h["upper"])
            a = np.log([self.rows[k]["lower"] for k in ks])
            b = np.log([self.rows[k]["upper"] for k in ks])
            if not _far_from_bounds(mu, self._sigma_eff(tau), a, b):
                def f(m):
                    return (float(np.sum(((x - m) / tau) ** 2)) + ((m - float(h["center"])) / s) ** 2
                            + self._pool_log_z(ks, m, tau) / kappa)

                mu = float(minimize_scalar(f, bounds=(lo, hi), method="bounded",
                                           options={"xatol": 1e-12}).x)
            out.append(min(max(math.exp(mu), h["lower"]), h["upper"]))
        return np.asarray(out, dtype=float)


def _fmt(v):
    """CSV cell of a value: str of a bool, repr of a float, the value otherwise."""
    if isinstance(v, bool):
        return str(v)
    return repr(float(v)) if isinstance(v, float) else v


def _petab_id(name: str) -> str:
    """PEtab identifier of a parameter name: non-alphanumerics replaced by underscores, outer underscores stripped."""
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def default_prior_file() -> Path:
    """priors_lognormal.toml (the shipped default since PRIOR-B): next to the code in a clone, in share/phoskintime when
    installed."""
    from phoskintime.config_loader import shipped_file

    return shipped_file("priors_lognormal.toml")


def resolve_prior_path(value, config_path=None) -> Path:
    """``[networkmodel] prior_file``: absolute, or relative to the config file's folder; empty -> priors_lognormal.toml.

    A relative path that is not a file next to the config file (or in the working directory when ``config_path`` is
    None) resolves against the folder of the default priors file (the repository root).

    Args:
        value (str | None): The configured prior_file.
        config_path (str | Path | None): The config file.

    Returns:
        Path: The priors file path.
    """
    if not value:
        return default_prior_file()
    p = Path(value)
    if p.is_absolute():
        return p
    base = Path(config_path).resolve().parent if config_path else Path.cwd()
    cand = base / p
    return cand if cand.is_file() else default_prior_file().parent / p
