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

Each set is a form table of ``model.form_table`` (``Forms.table(gene, sites)``): ``singletons`` is one binary site
group with ``order = "exclusive"``, ``prefixes`` ``sequential``, ``subsets`` ``combinatorial``, with v0.7.1's ids and
order. Instead of ``sets``, a file may declare the generator (V51): ``[ptm.<type>]`` (PTM types with several states),
``[[site_groups]]`` (orders per group of sites, initial-state rules) and ``[[crosstalk]]``; its Forms is
``Forms.generated(spec)`` (``sets = "generated"``) and each protein has a table of its own.

``layout`` is the name the objective's observable code uses for each set (``standard``, ``sequential``,
``combinatorial``, ``generated``; ``data.cache`` ``state_layout``); the objective keeps its own arithmetic per layout.

Entry points: ``Forms.of(sets)``, ``Forms.generated(spec)``, ``Forms.table``, ``SETS``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SETS = ("singletons", "prefixes", "subsets")
#: the ``sets`` of a generated table (model.form_table: ``[[site_groups]]``)
GENERATED = "generated"
#: the objective's name of each form set (data.cache state_layout; fit.objective_np, analysis.posterior_ensemble)
LAYOUT = {"singletons": "standard", "prefixes": "sequential", "subsets": "combinatorial"}
#: the set of v0.7.1's family names (the converter of format-1 files and the records of a run)
OF_FAMILY = {"distributive": "singletons", "saturation": "singletons", "sequential": "prefixes",
             "combinatorial": "subsets"}

class FormsError(ValueError):
    """A ``[forms]`` declaration the library cannot build."""


@dataclass(frozen=True)
class Forms:
    """The forms of a mechanism (see the module docstring): a shipped set (``sets``) or the generator's ``spec``
    (``sets = "generated"``, model.form_table)."""

    sets: str
    #: model.form_table.Spec of a generated table (``[[site_groups]]``); None for a shipped set
    spec: object = None
    #: model.templates.Templates: the file's species templates (``[[compartments]]``, ``[[transport]]``,
    #: ``[[complexes]]``), the states after the protein blocks (``Index.extras``); None: no templates (the presets)
    templates: object = None

    @staticmethod
    def of(sets: str) -> "Forms":
        if sets not in SETS:
            raise FormsError(f"[forms] sets must be one of {list(SETS)}, got {sets!r}")
        return Forms(sets=str(sets))

    @staticmethod
    def generated(spec) -> "Forms":
        """The forms of a file's generator (``[ptm.<type>]``, ``[[site_groups]]``, ``[[crosstalk]]``)."""
        return Forms(sets=GENERATED, spec=spec)

    # ---- what the set is ---------------------------------------------------------------------------------------------
    @property
    def layout(self) -> str:
        return LAYOUT.get(self.sets, GENERATED)

    @property
    def by_mask(self) -> bool:
        """The forms are subsets (``M_<mask>``); otherwise P plus one ``X_<site>`` per site."""
        return self.sets == "subsets"

    @property
    def is_generated(self) -> bool:
        """The forms come from the generator: per protein a table of its own (``table``), ids ``F_<gene>_<code>``."""
        return self.sets == GENERATED

    def table(self, gene, sites):
        """The protein's form table (model.form_table.FormTable): its forms in state order and the moves."""
        return _table(self, str(gene), tuple(map(str, sites)))

    def _preset(self, n_sites: int):
        if self.is_generated:
            raise FormsError("a generated form table depends on the protein and its sites: use Forms.table(gene, "
                             "sites) (or Index.table(i))")
        return _table(self, "", tuple(str(k) for k in range(int(n_sites))))

    # ---- sizes and positions ---------------------------------------------------------------------------------------
    def n_forms(self, n_sites: int) -> int:
        """Forms of a protein with ``n_sites`` sites (a shipped set)."""
        return self._preset(n_sites).n_forms

    def block_size(self, n_sites: int) -> int:
        """States of a protein in the state vector: the mRNA and its forms (a shipped set)."""
        return 1 + self.n_forms(n_sites)

    def forms_with_site(self, n_sites: int, s: int) -> list[int]:
        """Positions (0 = the first form) of the forms that carry site ``s``: the states of its signal."""
        return self._preset(n_sites).with_site(int(s))

    # ---- SBML ------------------------------------------------------------------------------------------------------
    def species(self, gene: str, sites: list) -> list[str]:
        """SBML ids of a protein's forms in state order (``exchange.sbml.sid``)."""
        from phoskintime.networkmodel.exchange.sbml import sid

        return self.table(gene, sites).ids(sid)

    # ---- the initial state -----------------------------------------------------------------------------------------
    def assign(self, y0, st: int, P_tot: float, site_mass, *, eps: float, gene=None, sites=None) -> None:
        """Write a protein's forms into ``y0`` from the total protein and the site occupancies (masses), in place,
        by each site group's initial rule (model.form_table.initial_amounts).

        The shipped sets: ``singletons`` and ``subsets`` put a site's mass on the form that carries that site only
        and the rest on the unmodified form (``single_site``); ``prefixes`` take the differences of the
        (non-increasing) occupancies (``chain``, N20).
        """
        from phoskintime.networkmodel.model.form_table import initial_amounts

        site_mass = np.asarray(site_mass, dtype=np.float64)
        if sites is None:
            if self.is_generated:
                raise FormsError("Forms.assign of a generated table needs the protein's sites")
            sites = [str(k) for k in range(site_mass.size)]
        table = self.table(gene if self.is_generated else "", sites)
        y0[st + 1: st + 1 + table.n_forms] = initial_amounts(table, P_tot, site_mass, eps=eps, gene=gene)


@lru_cache(maxsize=4096)
def _table(forms: Forms, gene: str, sites: tuple):
    from phoskintime.networkmodel.model.form_table import generate, preset_table

    if forms.is_generated:
        return generate(forms.spec, gene, sites)
    return preset_table(forms.sets, gene, sites)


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
    own = getattr(plan, "forms", None)
    if isinstance(own, Forms):  # the plan's own (make_plan): a generated table's spec
        return own
    rec = getattr(plan, "mechanism", None) or {}
    if isinstance(rec, dict) and rec.get("forms") == GENERATED:
        raise FormsError("the plan's forms are generated ([[site_groups]]) and it does not carry them; rebuild the "
                         "plan from its mechanism file")
    if isinstance(rec, dict) and rec.get("forms"):
        return Forms.of(rec["forms"])
    family = rec.get("family") if isinstance(rec, dict) else None
    if family in OF_FAMILY:
        return Forms.of(OF_FAMILY[family])
    from phoskintime.networkmodel.model.families import MODEL_NAMES

    code = getattr(plan, "model_code", None)
    if code not in MODEL_NAMES:  # no silent default family: the plan must say which forms it has
        raise FormsError(f"the plan names no forms, no known family ({family!r}) and no known model code ({code!r}); "
                         "rebuild the plan from its mechanism file")
    return Forms.of(OF_FAMILY[MODEL_NAMES[code]])
