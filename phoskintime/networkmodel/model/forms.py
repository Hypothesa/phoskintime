"""The forms of a protein: which sets of modified sites a protein can be in (mechanism format 2, ``[forms]``).

A mechanism file declares its forms with one key, ``[forms] sets``:

- ``singletons``: the unmodified form ``P`` and one form ``X_<site>`` per site, modified at that site only
  (the distributive and saturation files);
- ``prefixes``: the unmodified form ``P`` and one form per site ``X_<site>`` that carries the sites up to and including
  that one, in site order (the sequential file: the chain P -> X_1 -> X_2 ...);
- ``subsets``: one form ``M_<m>`` per subset of the sites, ``m`` a bit mask over the protein's sites (2^n forms; the
  combinatorial file).

Everything the library needs to know about a protein's states follows from that set, here and only here: the size of
a protein's block of the state vector, which states make up the total protein and the signal of a site, the SBML
species ids, the initial state from site occupancies. The state order is v0.7.1's (rule 1): per protein the mRNA R,
then the forms (``singletons`` / ``prefixes``: P, then one per site in site order; ``subsets``: masks 0 .. 2^n - 1).

``layout`` is the name the objective's observable code uses for each set (``standard``, ``sequential``,
``combinatorial``; ``data.cache`` ``state_layout``); the objective keeps its own arithmetic per layout.

Entry points: ``Forms.of(sets)``, ``SETS``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SETS = ("singletons", "prefixes", "subsets")
#: the objective's name of each form set (data.cache state_layout; fit.objective_np, analysis.posterior_ensemble)
LAYOUT = {"singletons": "standard", "prefixes": "sequential", "subsets": "combinatorial"}
#: the set of v0.7.1's family names (the converter of format-1 files and the records of a run)
OF_FAMILY = {"distributive": "singletons", "saturation": "singletons", "sequential": "prefixes",
             "combinatorial": "subsets"}

class FormsError(ValueError):
    """A ``[forms]`` declaration the library cannot build."""


@dataclass(frozen=True)
class Forms:
    """The forms of a mechanism (see the module docstring)."""

    sets: str

    @staticmethod
    def of(sets: str) -> "Forms":
        if sets not in SETS:
            raise FormsError(f"[forms] sets must be one of {list(SETS)}, got {sets!r}")
        return Forms(sets=str(sets))

    # ---- what the set is ---------------------------------------------------------------------------------------------
    @property
    def layout(self) -> str:
        return LAYOUT[self.sets]

    @property
    def by_mask(self) -> bool:
        """The forms are subsets (``M_<mask>``); otherwise P plus one ``X_<site>`` per site."""
        return self.sets == "subsets"

    # ---- sizes and positions ---------------------------------------------------------------------------------------
    def n_forms(self, n_sites: int) -> int:
        """Forms of a protein with ``n_sites`` sites."""
        n = int(n_sites)
        return (1 << n) if self.by_mask else 1 + n

    def block_size(self, n_sites: int) -> int:
        """States of a protein in the state vector: the mRNA and its forms."""
        return 1 + self.n_forms(n_sites)

    def forms_with_site(self, n_sites: int, s: int) -> list[int]:
        """Positions (0 = the first form) of the forms that carry site ``s``: the states of its signal."""
        n = int(n_sites)
        if self.by_mask:
            return [m for m in range(1 << n) if m & (1 << s)]
        if self.sets == "prefixes":
            return [1 + k for k in range(s, n)]
        return [1 + s]

    # ---- SBML ------------------------------------------------------------------------------------------------------
    def species(self, gene: str, sites: list) -> list[str]:
        """SBML ids of a protein's forms in state order (``exchange.sbml.sid``)."""
        from phoskintime.networkmodel.exchange.sbml import sid

        if self.by_mask:
            return [sid("M", gene, m) for m in range(1 << len(sites))]
        return [sid("P", gene)] + [sid("X", gene, s) for s in sites]

    # ---- the initial state -----------------------------------------------------------------------------------------
    def assign(self, y0, st: int, P_tot: float, site_mass, *, eps: float, gene=None) -> None:
        """Write a protein's forms into ``y0`` from the total protein and the site occupancies (masses), in place.

        ``singletons`` and ``subsets`` put a site's mass on the form that carries that site only and the rest on the
        unmodified form; ``prefixes`` take the differences of the (non-increasing) occupancies (N20).
        """
        site_mass = np.asarray(site_mass, dtype=np.float64)
        pho_sum = site_mass.sum()
        if self.by_mask:
            y0[st + 1] = max(P_tot - pho_sum, eps)
            for j, mass in enumerate(site_mass):
                if mass > 0:
                    y0[st + 1 + (1 << j)] = max(mass, eps)
        elif self.sets == "prefixes" and len(site_mass):
            from phoskintime.networkmodel.model.initial_conditions import sequential_states_from_occupancy

            states = sequential_states_from_occupancy(site_mass, gene=gene)
            y0[st + 1] = max(P_tot - float(states.sum()), eps)
            for j, mass in enumerate(states):
                y0[st + 2 + j] = max(mass, eps)
        else:
            y0[st + 1] = max(P_tot - pho_sum, eps)
            for j, mass in enumerate(site_mass):
                y0[st + 2 + j] = max(mass, eps)


def forms_of(obj=None) -> Forms:
    """The forms of a System, Index or Mechanism (``.forms`` / ``.mechanism.forms``), else the run's mechanism's."""
    for cand in (obj, getattr(obj, "mechanism", None), getattr(obj, "idx", None)):
        f = getattr(cand, "forms", None)
        if isinstance(f, Forms):
            return f
    return run_forms()


def run_forms() -> Forms:
    """The forms of the run's configured mechanism file (``[networkmodel.models] default_model`` / ``mechanism``)."""
    from phoskintime.networkmodel.run import config as _cfg

    f = getattr(_cfg, "FORMS", None)
    if isinstance(f, Forms):
        return f
    from phoskintime.networkmodel.model import mechanism as _m

    return _m.builtin(int(_cfg.MODEL)).forms


def forms_of_plan(plan) -> Forms:
    """The forms of an export plan: its mechanism record's ``forms``, else the form set of its family label or model
    code (a plan read back from an SBML file, ``app.sbgn``)."""
    rec = getattr(plan, "mechanism", None) or {}
    if isinstance(rec, dict) and rec.get("forms"):
        return Forms.of(rec["forms"])
    family = rec.get("family") if isinstance(rec, dict) else None
    if family in OF_FAMILY:
        return Forms.of(OF_FAMILY[family])
    code = int(getattr(plan, "model_code", 0) or 0)
    by_code = {0: "distributive", 1: "sequential", 2: "combinatorial", 4: "saturation"}
    return Forms.of(OF_FAMILY[by_code.get(code, "distributive")])
