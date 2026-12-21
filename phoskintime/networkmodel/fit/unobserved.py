"""TFs without data in the "state" fallback (KNOWN_ISSUES V29, owner decision 2026-12-21).

A TF without the drive's data (``tf_orphan_policy = "data_drive"``, ``data_drive_fallback = "state"``) keeps its own
mRNA and protein state, with the rates A_i, B_i, C_i, D_i of a protein. Nothing observes those states, so the fit
alone does not constrain them. The constraints, all on by default for that fallback:

1. Its states start at their steady state at the first time (initial_condition_policy "per_layer": a protein without
   a measurement there starts at rest; model.initial_conditions.rest_layers).
2. Its A–D get a prior from the measured proteins (``unobserved_rate_prior = "measured"``): a pilot fit with the
   run's prior, then per group g in A_i, B_i, C_i, D_i, over the proteins with data, m_g = mean ln θ̂ and
   s_g = max(sd ln θ̂, ``SD_FLOOR``); each unobserved TF's θ_g gets lognormal(exp m_g, s_g). The main fit starts from
   the pilot's optimum. The prior, the pilot's objective and the members are recorded (metadata ``unobserved``, and
   priors_resolved.csv). ``"file"``: the priors file's prior, as before.
3. Their parameters are labelled "unobserved" in parameter_status.csv and in the bundle's parameter labels, with
   their profile widths when profiles were run.
"""
from __future__ import annotations

import math

import numpy as np

GROUPS = ("A_i", "B_i", "C_i", "D_i")
SD_FLOOR = 0.25  # ln units: a prior no narrower than a factor of e^0.25 ≈ 1.28 per sd
LABEL = "unobserved (a TF without data, its own state; KNOWN_ISSUES V29)"
NOTE = "V29: lognormal from the measured proteins' fitted rates (pilot fit)"


def unobserved_tfs(tf_info: dict | None, proteins) -> list:
    """The state-fallback TFs of the run that are proteins of the model, in model order."""
    fell = {tf for tf, how in ((tf_info or {}).get("fallback") or {}).items() if how == "state"}
    return [p for p in proteins if p in fell]


def _entity(name: str):
    from phoskintime.networkmodel.fit.priors import parse_parameter_name

    return parse_parameter_name(name)


def measured_rate_prior(names, theta_physical, unobserved, *, exclude=(), sd_floor: float = SD_FLOOR) -> dict:
    """The data-driven prior of the unobserved TFs' rates from the measured proteins' fitted values.

    Args:
        names (list[str]): Parameter names in θ order (``A_i[GENE]``...).
        theta_physical (array-like): The pilot fit's θ̂ (physical).
        unobserved (Iterable[str]): The unobserved proteins.
        exclude (Iterable[str]): Proteins that are not measured either (the data-driven TFs: their rows are inputs).
        sd_floor (float): Smallest ln sd.

    Returns:
        dict: {"groups": {g: {"mu", "sd", "n_measured", "members"}}, "parameters": {name: (centre, width)}}.
    """
    theta = np.asarray(theta_physical, float)
    unobserved = set(unobserved)
    by_group: dict = {g: ([], []) for g in GROUPS}
    targets = []
    for j, name in enumerate(names):
        grp, ent = _entity(name)
        if grp not in by_group:
            continue
        if ent in unobserved:
            targets.append((name, grp))
        elif ent in set(exclude):
            continue
        elif np.isfinite(theta[j]) and theta[j] > 0:
            by_group[grp][0].append(math.log(theta[j]))
            by_group[grp][1].append(ent)
    groups, params = {}, {}
    for g, (vals, members) in by_group.items():
        if not vals:
            continue
        mu = float(np.mean(vals))
        sd = max(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, float(sd_floor))
        groups[g] = {"mu": mu, "sd": sd, "n_measured": len(vals), "members": members}
    for name, grp in targets:
        if grp in groups:
            params[name] = (math.exp(groups[grp]["mu"]), groups[grp]["sd"])
    return {"groups": groups, "parameters": params}


def with_measured_prior(prior, parameters: dict):
    """A copy of ``prior`` whose rows of ``parameters`` are lognormal(centre, width) with the V29 note."""
    from dataclasses import replace

    rows = [dict(r) for r in prior.rows]
    for r in rows:
        if r["parameter"] in parameters and not r.get("fixed"):
            c, w = parameters[r["parameter"]]
            r.update(family="lognormal", center=float(c), width=float(w), scale="log", pooling="none", pool="",
                     source=f"{NOTE}; ln centre {math.log(c):.6g}, sd {w:.6g}")
    return replace(prior, rows=rows)


def profile_widths(parameter_status, names) -> dict:
    """{parameter: ln(upper / lower) of its profile interval, or None when it was not profiled}."""
    out = {}
    if parameter_status is None:
        return {n: None for n in names}
    tab = parameter_status.set_index("parameter")
    for n in names:
        if n not in tab.index:
            out[n] = None
            continue
        lo, hi = float(tab.loc[n, "profile_lower"]), float(tab.loc[n, "profile_upper"])
        out[n] = math.log(hi / lo) if np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi > 0 else None
    return out
