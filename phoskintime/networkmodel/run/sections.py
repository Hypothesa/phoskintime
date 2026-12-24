"""The configuration sections of the posterior and the analyses (owner decision UPSTREAM_ZEUS_MCMC_PLAN section 2).

Sections and their keys (defaults equal ``config.toml``'s; ``tests/test_sections.py`` compares them; the
``[analysis.cbc_dec_26]`` section is not in ``config.toml`` since v0.7.0: its defaults are the tool's):

- ``[networkmodel.posterior]``: ``method`` ("none" | "laplace" | "mcmc"), ``laplace_draws``;
- ``[networkmodel.posterior.mcmc]``: the zeus sampler (``phoskintime.networkmodel.uncertainty.posterior_zeus``);
- ``[analysis.ensemble]``: the dense posterior ensemble (``phoskintime.networkmodel.analysis.posterior_ensemble``);
- ``[analysis.design]``: the candidate designs of the experiment-design report
  (``phoskintime.networkmodel.uncertainty.experiment_design``; #84);
- ``[analysis.cbc_dec_26]``: the poster figures (``tools/cbc_dec_26.py``).

Rules: every key has a type, allowed values or a range, and a default; a key not listed here is refused; nothing
depends on another key's value. ``read(path)`` returns all five sections validated, with defaults filled in.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SectionError(ValueError):
    """A section key or value that cannot be used (the message names the section and the key)."""


@dataclass(frozen=True)
class Key:
    """One key of a section: kind "choice" | "int" | "float" | "bool" | "str" | "names" (a list of names or "all") |
    "floats" (a list of floats) | "strs" (a list of strings) | "times" (a list of times >= 0, or "auto")."""

    kind: str
    default: Any
    help: str
    choices: tuple = ()
    low: float | None = None
    high: float | None = None


POSTERIOR = {
    "method": Key("choice", "none", "posterior after the fit: none | laplace (sbmlsim, normal on ln θ) | mcmc (zeus; "
                  "runs Laplace first, for the start)", choices=("none", "laplace", "mcmc")),
    "laplace_draws": Key("int", 1000, "independent draws written from the Laplace normal", low=1),
}
MCMC = {
    "proteins": Key("names", "all", "gene symbols, or \"all\" (every protein with estimated parameters)"),
    "scope": Key("choice", "protein", "protein: the protein's own rates, the rest fixed at the best fit "
                 "(conditional posterior) | network: every estimated parameter jointly", choices=("protein", "network")),
    "walkers_per_dim": Key("int", 4, "walkers = max(2, this) × dimension, rounded up to even", low=1),
    "chains": Key("int", 2, "independent chains (MPI: the processes are split into this many chains)", low=1),
    "processes": Key("int", 1, "without MPI: walker evaluations in a pool of this many processes (multiprocessing, "
                     "spawned; 1 = this process)", low=1),
    "start_scale": Key("float", 0.1, "start ball: Laplace mean ± start_scale × Laplace sd (ln θ)", low=0.0),
    "light_mode": Key("bool", True, "zeus light_mode (no expansions after tuning)"),
    "moves": Key("choice", "differential", "differential | differential+global (GlobalMove after burn-in)",
                 choices=("differential", "differential+global")),
    "min_steps": Key("int", 1000, "no stop before this many steps", low=1),
    "max_steps": Key("int", 20000, "hard stop", low=1),
    "convergence_act": Key("int", 50, "stop when the chain is longer than this many autocorrelation times", low=1),
    "convergence_act_change": Key("float", 0.01, "... and the autocorrelation time changes by less than this "
                                  "fraction", low=0.0),
    "convergence_split_r": Key("float", 0.01, "... and |split-R̂ − 1| across chains is below this", low=0.0),
    "burn_in": Key("float", 0.5, "fraction of each chain discarded in the summaries", low=0.0, high=0.99),
    "thin": Key("int", 1, "keep every thin-th step in the summaries and the corner plot", low=1),
    "checkpoint_every": Key("int", 100, "steps between saves to disk", low=1),
    "seed": Key("int", 0, "random seed; chain k on MPI rank r uses seed + 1000 k + r", low=0),
    "max_hours": Key("float", 24.0, "refuse to start if the measured cost projects past this", low=0.0),
}
ENSEMBLE = {
    "proteins": Key("names", "all", "gene symbols, or \"all\""),
    "source": Key("choice", "mcmc", "which posterior the draws come from: mcmc | laplace", choices=("mcmc", "laplace")),
    "horizon_h": Key("float", 72.0, "hours simulated", low=0.0),
    "n_points": Key("int", 10000, "dense grid points", low=2),
    "spacing": Key("choice", "log", "grid in time: log | linear", choices=("log", "linear")),
    "n_draws": Key("int", 500, "posterior draws propagated", low=1),
    "quantiles": Key("floats", [0.025, 0.5, 0.975], "band quantiles", low=0.0, high=1.0),
    "sites": Key("names", "all", "sites, e.g. [\"S_991\", \"S_1166\"], or \"all\""),
    "outputs": Key("strs", ["bands", "phase", "flux", "smoothing", "equations"], "any subset of bands, phase, flux, "
                   "smoothing, equations", choices=("bands", "phase", "flux", "smoothing", "equations")),
    "chunk_points": Key("int", 10000, "points per simulation chunk (memory bound)", low=2),
    "seed": Key("int", 0, "seed of the draw selection", low=0),
}
DESIGN = {
    "designs": Key("strs", ["D1", "D2", "D3", "D4", "D5", "D6"], "the candidate designs scored, any subset of D1 to D6",
                   choices=("D1", "D2", "D3", "D4", "D5", "D6")),
    "early_times": Key("times", "auto", "D1's extra protein and phospho times (min), or \"auto\": the midpoints of "
                       "the first half of the measured intervals", low=0.0),
    "late_times": Key("times", "auto", "D2's extra times of every series (min), or \"auto\": 2 and 4 times the "
                      "last measured time", low=0.0),
    "perturbation_factor": Key("float", 0.5, "D5: the factor a kinase gain c_k or a basal transcription A_i is "
                               "multiplied by in the second condition", low=0.01, high=0.99),
}
CBC_DEC_26 = {
    "proteins": Key("names", "all", "proteins of the run"),
    "sites": Key("names", "all", "sites, or \"all\""),
    "dense_points": Key("int", 10000, "points of the PCHIP curves", low=2),
    "output": Key("str", "cbc_dec_26", "folder under the run"),
    "figures": Key("names", "all", "figure names, or \"all\""),
    "preview_png": Key("bool", False, "also write PNG previews"),
}
SECTIONS = {("networkmodel", "posterior"): POSTERIOR, ("networkmodel", "posterior", "mcmc"): MCMC,
            ("analysis", "ensemble"): ENSEMBLE, ("analysis", "design"): DESIGN, ("analysis", "cbc_dec_26"): CBC_DEC_26}


def _value(where: str, k: Key, v):
    def bad(why: str):
        raise SectionError(f"[{where}] {why}")

    if k.kind == "choice":
        if v not in k.choices:
            bad(f"must be one of {list(k.choices)}, got {v!r}")
        return v
    if k.kind == "bool":
        if not isinstance(v, bool):
            bad(f"must be true or false, got {v!r}")
        return v
    if k.kind in ("int", "float"):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (k.kind == "int" and not isinstance(v, int)):
            bad(f"must be {'an integer' if k.kind == 'int' else 'a number'}, got {v!r}")
        if (k.low is not None and v < k.low) or (k.high is not None and v > k.high):
            bad(f"must be in [{k.low}, {k.high}], got {v!r}")
        return float(v) if k.kind == "float" else int(v)
    if k.kind == "str":
        if not isinstance(v, str) or not v:
            bad(f"must be a non-empty string, got {v!r}")
        return v
    if k.kind == "names":
        if v == "all" or (isinstance(v, list) and v and all(isinstance(x, str) and x for x in v)):
            return v
        bad(f"must be \"all\" or a non-empty list of names, got {v!r}")
    if k.kind == "floats":
        if not isinstance(v, list) or not v or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v):
            bad(f"must be a non-empty list of numbers, got {v!r}")
        if any((k.low is not None and x < k.low) or (k.high is not None and x > k.high) for x in v):
            bad(f"values must be in [{k.low}, {k.high}], got {v!r}")
        return [float(x) for x in v]
    if k.kind == "times":
        if v == "auto":
            return v
        if not isinstance(v, list) or not v or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v):
            bad(f"must be \"auto\" or a non-empty list of times, got {v!r}")
        if any(x < k.low for x in v):
            bad(f"times must be >= {k.low}, got {v!r}")
        return sorted({float(x) for x in v})
    if k.kind == "strs":
        if not isinstance(v, list) or not v or any(x not in k.choices for x in v):
            bad(f"must be a non-empty list of {list(k.choices)}, got {v!r}")
        return list(v)
    raise AssertionError(k.kind)


def parse(table: dict | None, schema: dict, name: str, *, sub: tuple = ()) -> dict:
    """One section, validated, defaults filled in.

    Args:
        table (dict | None): The TOML table (may hold the sub-tables named in ``sub``).
        schema (dict): {key: Key}.
        name (str): The section's name (for messages).
        sub (tuple): Names of sub-tables allowed in ``table`` (not keys of this section).

    Raises:
        SectionError: On an unknown key or an invalid value.
    """
    table = dict(table or {})
    unknown = sorted(k for k in table if k not in schema and k not in sub)
    if unknown:
        raise SectionError(f"[{name}] unknown key(s) {unknown}; allowed {sorted(schema)}")
    return {k: _value(f"{name}] {k}", key, table[k]) if k in table else key.default for k, key in schema.items()}


def from_toml(doc: dict) -> dict:
    """All five sections of a parsed config file: {"posterior", "mcmc", "ensemble", "design", "cbc_dec_26"}."""
    nm = (doc or {}).get("networkmodel", {}) or {}
    post = nm.get("posterior", {}) or {}
    an = (doc or {}).get("analysis", {}) or {}
    unknown = sorted(k for k in an if k not in ("ensemble", "design", "cbc_dec_26"))
    if unknown:
        raise SectionError(f"[analysis] unknown section(s) {unknown}; allowed ['cbc_dec_26', 'design', 'ensemble']")
    return {"posterior": parse(post, POSTERIOR, "networkmodel.posterior", sub=("mcmc",)),
            "mcmc": parse(post.get("mcmc"), MCMC, "networkmodel.posterior.mcmc"),
            "ensemble": parse(an.get("ensemble"), ENSEMBLE, "analysis.ensemble"),
            "design": parse(an.get("design"), DESIGN, "analysis.design"),
            "cbc_dec_26": parse(an.get("cbc_dec_26"), CBC_DEC_26, "analysis.cbc_dec_26")}


def read(path) -> dict:
    """``from_toml`` of a config file."""
    with Path(path).open("rb") as fh:
        return from_toml(tomllib.load(fh))
