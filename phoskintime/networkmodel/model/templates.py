"""Species templates: states outside a protein's block [R, forms...] (no-hardcoding phase 3c).

The state vector of v0.7.x is one block per protein, the mRNA and then the protein's forms (``model.forms``), and
``Index.offset_y`` is where each block starts. A species template adds states that are not in such a block. They come
after every protein's block, as one **extra block** at the end of the state vector:

    [R_0, forms_0...] [R_1, forms_1...] ... [R_{N-1}, forms_{N-1}...] | extra_0, extra_1, ...
                                                                        ^ Index.offset_c

so ``offset_y``, every block's size and the ``off + 1 + k`` arithmetic of the observables, the steady state, the
exports and the posterior stay as they are, also in a model that has extras. ``Index.offset_c`` is the first state
after the blocks (``state_dim`` without extras), and ``Index.extras`` describes each extra state:

- ``copy``: a copy of a protein's form in a second compartment (``[[compartments]]``, ``[[transport]]``);
- ``enzyme``: the free kinase of a kinase–substrate complex template (``[[complexes]]``);
- ``complex``: a kinase bound to a substrate form at one of its sites;
- ``species``: a species the mechanism file declares (``[[species]]``, KNOWN_ISSUES V51): a drug, a ligand, a
  scaffold, one state per model, with the initial amount the file gives; reactions of the file's scopes (and of the
  ``global`` scope, once per model) change and read it.

A model without templates has no extras (``offset_c == state_dim``): the presets' state vector is v0.7.1's.

What an observable sums: by default a protein's value is the sum over its forms in every compartment and in every
complex that carries the form (``Fold``: each copy and each complex adds its trajectory to the column of the form it
holds). ``fold_view`` returns that view of a trajectory, with the same columns, so the observables' positions read it
as before. A model without extras has no ``Fold`` and its trajectories are read as they are.

Entry points: ``Extra``, ``Fold``, ``fold_view``, ``blocks_end``, ``extras_of``.

The kinase–substrate complexes (``Complexes``) are the elementary binding, unbinding and catalysis steps E + S ⇌ C
→ E + P, written by mass action: each step's rate is its rate constant times the product of its reactants' amounts
(the rates of the file give them); with ``[[complexes]]`` the complexes are states of the model and nothing is
reduced. Reduced by the quasi-steady-state assumption on C (Briggs and Haldane 1925; when the reduction holds:
Segel and Slemrod 1989), this scheme gives the Michaelis–Menten rate kcat·E_T·P / (Km + P) in the substrate P, with
Km = (koff + kcat) / kon (``models/examples/kinase_complex.toml``, whose binding rate is kon·w with the edge weight
w, approaches it with Km = (koff + kcat) / (kon·w) at small E_T).

The shipped saturation family (``models/saturation.toml``) is not built from this scheme. Its rate laws are written
directly as rectangular hyperbolas in the state's own amount: modification S·P / (1 + P) and translation
C·R / (1 + R). The amounts P and R are dimensionless (fold-change units, ``exchange.sbml_model``), S = W·(c_k·K) is
the site's kinase inflow (1/min) and C the translation rate (1/min). Each rate is half its maximum S (or C) at
P = 1 (R = 1): the half-saturation constant is fixed at one unit of the amount and is not a parameter of the model.
This is therefore not Michaelis–Menten kinetics with a Km of its own. It has the algebraic form of the reduction
above only under the scaling Km = 1 (the amount measured in units of Km), with S in the place of kcat·E_T.
Compartments are SBML Level 3 compartments (``exchange.sbml_model``).

References:
    - Mass-action kinetics of reaction networks: Horn F., Jackson R. (1972) General mass action kinetics. Arch
      Ration Mech Anal 47: 81–116. https://doi.org/10.1007/BF00251225
    - Michaelis L., Menten M.L. (1913) Die Kinetik der Invertinwirkung. Biochem Z 49: 333–369 (no DOI); English
      translation: Johnson K.A., Goody R.S. (2011) The original Michaelis constant: translation of the 1913
      Michaelis–Menten paper. Biochemistry 50(39): 8264–8269. https://doi.org/10.1021/bi201284u
    - The quasi-steady-state derivation: Briggs G.E., Haldane J.B.S. (1925) A note on the kinetics of enzyme
      action. Biochem J 19(2): 338–339. https://doi.org/10.1042/bj0190338
    - When the reduction holds: Segel L.A., Slemrod M. (1989) The quasi-steady-state assumption: a case study in
      perturbation. SIAM Review 31(3): 446–477. https://doi.org/10.1137/1031091
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: the compartment of every species of a model without [[compartments]] (the SBML compartment "cell")
HOME = "cell"
#: the kinds of extra state
KINDS = ("copy", "enzyme", "complex", "species")


@dataclass(frozen=True)
class Extra:
    """One state of the extra block (see the module docstring).

    Attributes:
        kind (str): ``copy`` | ``enzyme`` | ``complex`` | ``species``.
        protein (int): The protein whose form the state holds (``copy``, ``complex``); -1 for an enzyme.
        form (int): The position (0 = the first form) of that form in the protein's table; -1 for an enzyme.
        compartment (str): The compartment the state is in.
        kinase (str): The kinase (``enzyme``, ``complex``); "" for a copy.
        site (int): The site the kinase is bound at (its index in the protein's site order; ``complex``), else -1.
        to (int): The form the catalysis makes (``complex``: the position after the site's modification), else -1.
        template (int): The index of the template in its section of the file (``[[transport]]`` / ``[[complexes]]`` /
            ``[[species]]``).
        species (str): The declared species' id (``species``), else "".
    """

    kind: str
    protein: int = -1
    form: int = -1
    compartment: str = ""
    kinase: str = ""
    site: int = -1
    to: int = -1
    template: int = 0
    species: str = ""


@dataclass(frozen=True)
class Fold:
    """How the extras add to the forms an observable reads (``fold_view``).

    Attributes:
        cols (np.ndarray): State index of each extra that holds a form (copies and complexes).
        bases (np.ndarray): State index of the form each of them holds (in its protein's block).
        compartments (tuple[str, ...]): The compartment of each of them.
        home (str): The compartment of the protein blocks.
        form_cols (np.ndarray): The state indices of every form of every block (not the mRNA): what an observable
            of another compartment than ``home`` does not read.
    """

    cols: np.ndarray
    bases: np.ndarray
    compartments: tuple
    home: str
    form_cols: np.ndarray


def blocks_end(idx) -> int:
    """The first state after the protein blocks (``Index.offset_c``; ``state_dim`` for an index without extras).

    Args:
        idx: The network's ``model.network.Index``.

    Returns:
        int: The state index where the extra block starts.
    """
    return int(getattr(idx, "offset_c", getattr(idx, "state_dim", 0)))


def extras_of(idx) -> tuple:
    """The extra states of an index (``Index.extras``; () for an index without them).

    Args:
        idx: The network's ``model.network.Index``.

    Returns:
        tuple[Extra, ...]: The extra states, in state order.
    """
    return tuple(getattr(idx, "extras", None) or ())


def fold_view(Y, fold: Fold | None, compartment: str = ""):
    """The trajectory ``Y`` (times × states, or one state vector) as an observable reads it.

    - ``fold`` None (no extras): ``Y`` itself;
    - ``compartment`` "" (the default): each copy and complex added to the column of the form it holds, so a form's
      column is that form in every compartment and complex;
    - ``compartment`` = the home compartment: the forms of the blocks and the complexes (which are in the home
      compartment), not the copies;
    - another compartment: only that compartment's copies, each in the column of its form (the other forms read 0).

    The extra columns themselves are left as they are.

    Args:
        Y (array-like): A trajectory (times × states) or one state vector.
        fold (Fold | None): The index's fold (`fold_of`).
        compartment (str): "" (every compartment), the home compartment, or another compartment.

    Returns:
        numpy.ndarray: The view, same shape as ``Y`` (``Y`` itself when ``fold`` is None).
    """
    if fold is None:
        return Y
    Y = np.asarray(Y, dtype=float)
    out = np.array(Y, dtype=float, copy=True)
    one = out.ndim == 1
    if one:
        out, Y = out[None, :], Y[None, :]
    comps = np.asarray(fold.compartments, dtype=object)
    if not compartment:
        take = np.ones(fold.cols.size, dtype=bool)
    elif compartment == fold.home:
        take = comps == fold.home
    else:
        out[:, fold.form_cols] = 0.0
        take = comps == compartment
    cols, bases = fold.cols[take], fold.bases[take]
    for c, b in zip(cols, bases):  # in state order (deterministic sums)
        out[:, b] += Y[:, c]
    return out[0] if one else out


def layer_view(Y, idx, layer: str):
    """``fold_view`` of ``Y`` for a data layer of the index's model (its ``[[observables]] compartment``).

    Args:
        Y (array-like): A trajectory or one state vector.
        idx: The network's ``model.network.Index``.
        layer (str): The data layer (``protein``, ``phospho``, ``mrna``, or a declared layer).

    Returns:
        numpy.ndarray: The view the layer's observables read (``Y`` without extras).
    """
    fold = getattr(idx, "fold", None) if extras_of(idx) else None
    if fold is None:
        return Y
    obs = getattr(idx, "observables", None)
    o = getattr(obs, "by_layer", {}).get(layer) if obs is not None else None
    return fold_view(Y, fold, getattr(o, "compartment", "") if o is not None else "")


def fold_columns(idx, cols, layer: str) -> list[int]:
    """The state indices whose sum is an observable that sums the block columns ``cols`` (``fold_view`` as a list of
    terms, for formulas: the PEtab observables). Without extras: ``cols`` itself.

    Args:
        idx: The network's ``model.network.Index``.
        cols (Iterable[int]): Block columns (forms) the observable sums.
        layer (str): The data layer (its ``[[observables]] compartment`` decides which copies count).

    Returns:
        list[int]: The block columns kept, then the extra columns that hold one of them.
    """
    cols = [int(c) for c in cols]
    fold = getattr(idx, "fold", None) if extras_of(idx) else None
    if fold is None:
        return cols
    obs = getattr(idx, "observables", None)
    o = getattr(obs, "by_layer", {}).get(layer) if obs is not None else None
    comp = getattr(o, "compartment", "") if o is not None else ""
    want = set(cols)
    comps = list(fold.compartments)
    if not comp:
        take = [True] * len(comps)
    elif comp == fold.home:
        take = [c == fold.home for c in comps]
    else:
        take = [c == comp for c in comps]
    form_cols = set(int(c) for c in fold.form_cols)
    out = [c for c in cols if not comp or comp == fold.home or c not in form_cols]
    return out + [int(c) for c, b, t in zip(fold.cols, fold.bases, take) if t and int(b) in want]


def fold_of(idx) -> Fold | None:
    """The Fold of an index with extras (``Index.fold``), None without them.

    Args:
        idx: The network's ``model.network.Index``.

    Returns:
        Fold | None: Which extra column adds to which form column.
    """
    extras = extras_of(idx)
    if not extras:
        return None
    off = blocks_end(idx)
    cols, bases, comps = [], [], []
    for n, e in enumerate(extras):
        if e.kind in ("copy", "complex"):
            cols.append(off + n)
            bases.append(int(idx.offset_y[e.protein]) + 1 + int(e.form))
            comps.append(e.compartment)
    form_cols = [int(idx.offset_y[i]) + 1 + k for i in range(int(idx.N))
                 for k in range(int(idx.block(i).stop - idx.block(i).start) - 1)]
    templates = getattr(getattr(idx, "forms", None), "templates", None)
    home = templates.home if templates is not None else HOME
    return Fold(np.asarray(cols, dtype=np.int64), np.asarray(bases, dtype=np.int64), tuple(comps), home,
                np.asarray(form_cols, dtype=np.int64))


def initial_of(idx) -> np.ndarray:
    """The initial amounts of the extra states: 0 for copies and complexes, ``enzyme_initial`` for a free kinase, the
    declared ``initial`` for a declared species.

    Args:
        idx: The network's ``model.network.Index``.

    Returns:
        numpy.ndarray: One amount per extra state.
    """
    extras = extras_of(idx)
    templates = getattr(getattr(idx, "forms", None), "templates", None)
    out = np.zeros(len(extras), dtype=np.float64)
    for n, e in enumerate(extras):
        if e.kind == "enzyme":
            out[n] = float(templates.complexes[e.template].enzyme_initial)
        elif e.kind == "species":
            out[n] = float(templates.species[e.template].initial)
    return out


def extra_names(idx) -> list[str]:
    """Names of the extra states in state order, for the diagnostic tables (``<protein>:copy<form>@<compartment>``,
    ``<kinase>:free``, ``<protein>:complex<form>.<site>@<kinase>``).

    Args:
        idx: The network's ``model.network.Index``.

    Returns:
        list[str]: One name per extra state.
    """
    out = []
    for e in extras_of(idx):
        if e.kind == "copy":
            out.append(f"{idx.proteins[e.protein]}:state{e.form}@{e.compartment}")
        elif e.kind == "enzyme":
            out.append(f"{e.kinase}:free")
        elif e.kind == "species":
            out.append(e.species)
        else:
            out.append(f"{idx.proteins[e.protein]}:state{e.form}.{idx.sites[e.protein][e.site]}@{e.kinase}")
    return out


# ---- the declarations ---------------------------------------------------------------------------------------------
class TemplateError(ValueError):
    """A ``[[compartments]]``, ``[[transport]]``, ``[[complexes]]`` or ``[[species]]`` entry the library cannot use."""


#: which forms of a protein a transport copies
TRANSPORT_FORMS = ("all", "unmodified", "modified")
#: the rate-law symbols of a transport (with the ``form`` scope's and the file's own per-protein symbols)
TRANSPORT_SYMBOLS = {"copy", "V", "V_home"}
#: the reaction scopes whose reactions a transport may repeat on the copies (``reactions = [kinds]``)
COPY_SCOPES = ("site", "state", "state_site", "form", "move")
#: the rate-law symbols of a complex template (with the ``move`` scope's and the file's own symbols)
COMPLEX_SYMBOLS = {"enzyme", "complex", "w", "K", "kinase"}
#: the species symbols of a complex template's rates
COMPLEX_SPECIES = {"enzyme", "complex", "from", "to", "K"}
_COMPLEX = {"id", "edges", "bind", "unbind", "catalysis", "enzyme_initial", "sbo", "go", "doc"}
_COMPARTMENT = {"id", "size", "doc"}
#: ``[protein_total]``: which compartments a protein's total reads (``Ptotal``, the TF activity); required with
#: ``[[compartments]]`` (owner decision: no default)
_PROTEIN_TOTAL = {"compartment", "doc"}
#: ``[protein_total] compartment``: every compartment (the forms and their copies), else one declared compartment
TOTAL_ALL = "all"
_TRANSPORT = {"id", "to", "forms", "proteins", "import", "export", "reactions", "sbo", "go", "doc"}
_SPECIES = {"id", "initial", "compartment", "name", "sbo", "doc"}
#: the SBML id prefix of a declared species (``sp_<id>``)
SPECIES_PREFIX = "sp"


@dataclass(frozen=True)
class Compartment:
    """One ``[[compartments]]`` entry: an SBML compartment of that id and size (dimensionless volume).

    Attributes:
        id (str): The SBML compartment id.
        size (float): Its size (> 0).
        doc (str): The entry's ``doc``.
    """

    id: str
    size: float = 1.0
    doc: str = ""


@dataclass(frozen=True)
class Species:
    """One ``[[species]]`` entry: a species of the model that is not a protein's mRNA or form (KNOWN_ISSUES V51).

    Its amount is a state of the model (dimensionless, as every amount), one per model, in the extra block. The
    file's reactions list it by its id among their reactants, products and modifiers, and their rates and the
    assignments read it as ``{<id>}``; a reaction of the ``global`` scope runs once per model.

    Attributes:
        id (str): The id (the rate symbol ``{<id>}``; SBML species ``sp_<id>``).
        initial (float): Its amount at the start (>= 0).
        compartment (str): Its compartment (a ``[[compartments]]`` id; "" for the home compartment).
        name (str): Its SBML name (default: the id).
        sbo (str): Its SBO term ("" for none).
        doc (str): The entry's ``doc``.
    """

    id: str
    initial: float
    compartment: str = ""
    name: str = ""
    sbo: str = ""
    doc: str = ""


@dataclass(frozen=True)
class Transport:
    """One ``[[transport]]`` entry: per protein, a copy of the chosen forms in compartment ``to``, with an import
    (home -> ``to``) and an export (``to`` -> home) reaction per copy, and the file's reactions of the kinds
    ``reactions`` repeated on the copies.

    Attributes:
        id (str): The entry's id.
        to (str): The compartment of the copies (not the home compartment).
        import_rate (str): The import rate template (home -> ``to``).
        export_rate (str): The export rate template (``to`` -> home).
        forms (str): ``all``, ``unmodified`` or ``modified`` (``TRANSPORT_FORMS``).
        proteins (tuple | None): The proteins with copies; None for every protein.
        reactions (tuple): Reaction kinds of the file repeated on the copies.
        sbo (str): The SBO term of the transport reactions.
        go (str | None): Their GO biological process.
        doc (str): The entry's ``doc``.
    """

    id: str
    to: str
    import_rate: str
    export_rate: str
    forms: str = "all"
    proteins: tuple | None = None
    reactions: tuple = ()
    sbo: str = "SBO:0000185"
    go: str | None = None
    doc: str = ""

    def selects(self, gene) -> bool:
        """Whether the transport copies this protein's forms.

        Args:
            gene (str): The protein.

        Returns:
            bool: True without a ``proteins`` list or when it names the protein.
        """
        return self.proteins is None or str(gene) in self.proteins

    def positions(self, table) -> list[int]:
        """The positions of the forms the transport copies.

        Args:
            table: The protein's ``model.form_table.FormTable`` (or a table with ``n_forms``).

        Returns:
            list[int]: Form positions (0 = the unmodified form).
        """
        n = int(table.n_forms)
        return {"all": list(range(n)), "unmodified": [0], "modified": list(range(1, n))}[self.forms]


@dataclass(frozen=True)
class Complexes:
    """One ``[[complexes]]`` entry: the kinase-driven modification of every site with edges in the set ``edges``
    replaced by mass action, per edge (kinase k -> site) and modification move (form ``from`` -> ``to``):

        Kfree_k + from  -> C          bind (rate ``bind``)
        C               -> Kfree_k + from   unbind (``unbind``)
        C               -> Kfree_k + to     catalysis (``catalysis``)

    with one free-kinase species per kinase (initial amount ``enzyme_initial``) and one complex per edge and move.
    ``pairs`` are the edges of a file's own set ((kinase, protein, site, weight), ...); None for ``site_kinases``
    (the run's kinase network). Each step is mass action (module docstring).

    Attributes:
        id (str): The entry's id.
        edges (str): The edge set (``site_kinases`` or a file's own set from kinases to sites).
        bind (str): The binding rate template.
        unbind (str): The unbinding rate template.
        catalysis (str): The catalysis rate template.
        enzyme_initial (float): The initial amount of each free kinase.
        pairs (tuple | None): The edges of a file's own set; None for ``site_kinases``.
        sbo (str): The SBO term of the reactions.
        go (str | None): Their GO biological process.
        doc (str): The entry's ``doc``.
    """

    id: str
    edges: str
    bind: str
    unbind: str
    catalysis: str
    enzyme_initial: float
    pairs: tuple | None = None
    sbo: str = ""
    go: str | None = None
    doc: str = ""

    def site_kinases(self, idx, interactions) -> dict:
        """{(protein index, site index): [kinases, sorted]} of the set's edges in the index.

        Args:
            idx: The network's ``model.network.Index``.
            interactions (pandas.DataFrame | None): The run's kinase edges (``protein``, ``psite``, ``kinase``), read
                for ``site_kinases``.

        Returns:
            dict: (protein index, site index) -> sorted kinases; edges to sites the index lacks are left out.
        """
        out: dict = {}
        if self.pairs is None:
            rows = [] if interactions is None else zip(interactions["protein"], interactions["psite"],
                                                       interactions["kinase"])
            items = [(str(k), str(p), str(s)) for p, s, k in rows if isinstance(s, str) or s == s]
        else:
            items = [(k, p, s) for k, p, s, _w in self.pairs]
        for k, p, s in items:
            i = idx.p2i.get(p)
            if i is None or s not in idx.sites[i]:
                continue
            out.setdefault((i, list(idx.sites[i]).index(s)), set()).add(k)
        return {key: sorted(v) for key, v in out.items()}

    def weight(self, kinase, gene, site):
        """The weight of an edge of a file's own set (None: the run's W, ``site_kinases``).

        Args:
            kinase (str): The kinase.
            gene (str): The protein.
            site (str): The site.

        Returns:
            float | None: The edge's weight (0.0 if the set has no such edge), or None for ``site_kinases``.
        """
        if self.pairs is None:
            return None
        return next((w for k, p, s, w in self.pairs if (k, p, s) == (kinase, gene, site)), 0.0)


@dataclass(frozen=True)
class Templates:
    """The species templates of a mechanism file (``Forms.templates``; see the module docstring).

    Attributes:
        compartments (tuple[Compartment, ...]): The compartments; the first is the home compartment.
        transport (tuple[Transport, ...]): The transport templates.
        complexes (tuple[Complexes, ...]): The complex templates (at most one).
        species (tuple[Species, ...]): The declared species (``[[species]]``), in file order.
    """

    compartments: tuple = ()
    transport: tuple = ()
    complexes: tuple = ()
    species: tuple = ()
    #: ``[protein_total] compartment``: the compartments a protein's ``sum(forms, ...)`` reads (Ptotal, and so the TF
    #: activity): ``all`` or a compartment id; "" without compartments (the protein blocks)
    total: str = ""

    def total_compartments(self) -> tuple:
        """The compartments the protein total reads, in declared order (``[protein_total]``).

        Returns:
            tuple[str, ...]: Compartment ids; the home compartment alone without ``[[compartments]]``.
        """
        if not self.compartments or not self.total:
            return (self.home,)
        if self.total == TOTAL_ALL:
            return tuple(c.id for c in self.compartments)
        return (self.total,)

    @property
    def home(self) -> str:
        """The compartment of the protein blocks: the first ``[[compartments]]`` entry (``cell`` without them).

        Returns:
            str: The compartment id.
        """
        return self.compartments[0].id if self.compartments else HOME

    def size(self, compartment: str) -> float:
        """The size of a declared compartment.

        Args:
            compartment (str): Its id.

        Returns:
            float: Its size.
        """
        return next(c.size for c in self.compartments if c.id == compartment)

    def texts(self) -> list[str]:
        """The rate templates (what they read: ``mechanism.unused_groups``).

        Returns:
            list[str]: The import and export rates, then the bind, unbind and catalysis rates.
        """
        out = [x for t in self.transport for x in (t.import_rate, t.export_rate)]
        return out + [x for c in self.complexes for x in (c.bind, c.unbind, c.catalysis)]

    def extras(self, idx, interactions=None) -> list:
        """The extra states of the index (``Index.extras``): per protein its copies (transport by transport, form by
        form), then the complex templates' states (``complex_extras``), then the declared species in file order.

        Args:
            idx: The network's ``model.network.Index``.
            interactions (pandas.DataFrame | None): The run's kinase edges (for ``[[complexes]]`` on
                ``site_kinases``).

        Returns:
            list[Extra]: The extra states in state order.

        Raises:
            TemplateError: Two transports to one compartment copy the same form of a protein.
        """
        out, seen = [], set()
        for i, gene in enumerate(idx.proteins):
            table = idx.table(i)
            for n, t in enumerate(self.transport):
                if not t.selects(gene):
                    continue
                for pos in t.positions(table):
                    key = (i, pos, t.to)
                    if key in seen:
                        raise TemplateError(f"[[transport]] {t.id!r}: protein {gene} has a copy of its form {pos} in "
                                            f"{t.to!r} already (two transports to one compartment share a form)")
                    seen.add(key)
                    out.append(Extra("copy", protein=i, form=pos, compartment=t.to, template=n))
        species = [Extra("species", compartment=x.compartment or self.home, template=n, species=x.id)
                   for n, x in enumerate(self.species)]
        return out + complex_extras(self, idx, interactions) + species


def complex_extras(templates, idx, interactions) -> list:
    """The free kinases and complexes of the ``[[complexes]]`` templates: per template its free kinases (the
    kinases with an edge, sorted), then per protein, per modification move of its table (``FormTable.moves``
    order) and per kinase of the move's site, one complex.

    Args:
        templates (Templates): The file's templates.
        idx: The network's ``model.network.Index``.
        interactions (pandas.DataFrame | None): The run's kinase edges.

    Returns:
        list[Extra]: The ``enzyme`` and ``complex`` states.
    """
    out = []
    for n, c in enumerate(templates.complexes):
        edges = c.site_kinases(idx, interactions)
        kinases = sorted({k for ks in edges.values() for k in ks})
        out += [Extra("enzyme", kinase=k, compartment=templates.home, template=n) for k in kinases]
        for i in range(int(idx.N)):
            table = idx.table(i)
            for mv in table.moves():
                if mv.kind != "modify":
                    continue
                for k in edges.get((i, int(mv.site)), ()):
                    out.append(Extra("complex", protein=i, form=int(mv.frm), compartment=templates.home, kinase=k,
                                     site=int(mv.site), to=int(mv.to), template=n))
    return out


def _text(e: dict, key: str, what: str, *, required: bool = True) -> str:
    v = e.get(key)
    if v is None and not required:
        return ""
    if not isinstance(v, str) or not v.strip():
        raise TemplateError(f"{what}: {key} must be a non-empty string, got {v!r}")
    return v


def _check_rate(text: str, allowed: set, species: set, listed: set, what: str, callable_) -> None:
    import re

    from phoskintime.networkmodel.model.formula import FormulaError, parse

    try:
        parse(text, template=True, where=what, functions=callable_)
    except FormulaError as err:
        raise TemplateError(str(err)) from None
    used = set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", text))
    bad = sorted(used - allowed)
    if bad:
        raise TemplateError(f"{what}: unknown symbol(s) {bad}; allowed {sorted(allowed)}")
    wrong = sorted((used & species) - listed)
    if wrong:
        raise TemplateError(f"{what}: reads the species {wrong}, which the reaction does not change (it reads "
                            f"{sorted(listed)})")


def parse_species(entries, where: str, reserved) -> tuple:
    """The ``[[species]]`` entries of a file (``Species``, file order). Raises TemplateError, naming the entry.

    Args:
        entries: The parsed ``[[species]]`` array (None or [] for none).
        where (str): The file (messages).
        reserved (Iterable[str]): Names an id cannot take: the scopes' symbols, the file's own parameter groups and
            assignments.

    Returns:
        tuple[Species, ...]: The declared species.
    """
    import math

    if not entries:
        return ()
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise TemplateError(f"{where}: [[species]] must be an array of tables")
    reserved = set(reserved)
    out = []
    for n, e in enumerate(entries, start=1):
        what = f"{where}: [[species]] #{n} ({e.get('id', '?')})"
        extra = sorted(set(e) - _SPECIES)
        if extra:
            raise TemplateError(f"{what}: unknown key(s) {extra}; allowed {sorted(_SPECIES)}")
        xid = e.get("id")
        if not isinstance(xid, str) or not xid.isidentifier() or xid.startswith("_"):
            raise TemplateError(f"{what}: id must be an identifier (the rate symbol {{id}}), got {xid!r}")
        if xid in reserved:
            raise TemplateError(f"{what}: id {xid!r} is already a symbol of the file (a scope's symbol, a parameter "
                                "group or an assignment)")
        if xid in {x.id for x in out}:
            raise TemplateError(f"{what}: species {xid!r} is declared twice")
        init = e.get("initial")
        if isinstance(init, bool) or not isinstance(init, (int, float)) or not math.isfinite(float(init)) \
                or float(init) < 0:
            raise TemplateError(f"{what}: initial must be a number >= 0 (the amount at the start), got {init!r}")
        comp = e.get("compartment", "")
        if not isinstance(comp, str):
            raise TemplateError(f"{what}: compartment must be a [[compartments]] id, got {comp!r}")
        for key in ("name", "sbo", "doc"):
            if not isinstance(e.get(key, ""), str):
                raise TemplateError(f"{what}: {key} must be a string, got {e.get(key)!r}")
        out.append(Species(xid, float(init), comp, str(e.get("name", "")), str(e.get("sbo", "")),
                           str(e.get("doc", ""))))
    return tuple(out)


def parse_templates(doc: dict, where: str, *, own: dict, callable_: dict, reactions, scope_symbols: dict,
                    species_symbols: set, ptm: dict | None = None, kinase_symbols: set = frozenset(), edges=(),
                    crosstalk=(), species=()) -> Templates | None:
    """The species templates of a file, or None when it declares none (``[[compartments]]``, ``[[transport]]``,
    ``[[complexes]]``). Raises TemplateError, naming the file and the entry.

    Args:
        doc (dict): The parsed mechanism file.
        where (str): The file (messages).
        own (dict): The file's own symbols per scope (``protein``, ``site``).
        callable_ (dict): The functions a rate may call (``[[functions]]``).
        reactions: The file's reactions (``mechanism.Reaction``).
        scope_symbols (dict): The rate-law symbols per scope (``mechanism.SYMBOLS``).
        species_symbols (set): The species symbols of the rates.
        ptm (dict | None): The file's ``[ptm]`` table (the modification kind the complexes replace).
        kinase_symbols (set): The kinase-scope symbols of the file.
        edges (tuple): The file's edge sets (``model.edges.parse_edges``).
        crosstalk (tuple): The file's crosstalk rules.
        species (tuple[Species, ...]): The file's declared species (``parse_species``).

    Returns:
        Templates | None: The templates.

    Raises:
        TemplateError: An unknown key, a bad id, size, compartment, form selection, reaction kind or rate, a
            transport without two compartments, more than one ``[[complexes]]`` entry, or complexes on fitted weights
            or on a modification the file restricts.
    """
    comps_doc, trans_doc = doc.get("compartments") or [], doc.get("transport") or []
    cplx_doc = doc.get("complexes") or []
    if "protein_total" in doc and not comps_doc:
        raise TemplateError(f"{where}: [protein_total] says which [[compartments]] a protein's total reads; the file "
                            "declares none")
    if not (comps_doc or trans_doc or cplx_doc or species):
        return None
    for key, val in (("compartments", comps_doc), ("transport", trans_doc), ("complexes", cplx_doc)):
        if not isinstance(val, list) or not all(isinstance(e, dict) for e in val):
            raise TemplateError(f"{where}: [[{key}]] must be an array of tables")
    comps = []
    for n, e in enumerate(comps_doc, start=1):
        what = f"{where}: [[compartments]] #{n} ({e.get('id', '?')})"
        extra = sorted(set(e) - _COMPARTMENT)
        if extra:
            raise TemplateError(f"{what}: unknown key(s) {extra}; allowed {sorted(_COMPARTMENT)}")
        cid = e.get("id")
        if not isinstance(cid, str) or not cid.isidentifier():
            raise TemplateError(f"{what}: id must be an identifier (the SBML compartment id), got {cid!r}")
        if cid in {c.id for c in comps}:
            raise TemplateError(f"{what}: compartment {cid!r} is declared twice")
        size = e.get("size", 1.0)
        if isinstance(size, bool) or not isinstance(size, (int, float)) or not float(size) > 0:
            raise TemplateError(f"{what}: size must be a positive number (the compartment's volume), got {size!r}")
        comps.append(Compartment(cid, float(size), str(e.get("doc", ""))))
    home = comps[0].id if comps else HOME
    kinds = {r.kind: r.per for r in reactions}
    transports = []
    for n, e in enumerate(trans_doc, start=1):
        what = f"{where}: [[transport]] #{n} ({e.get('id', '?')})"
        extra = sorted(set(e) - _TRANSPORT)
        if extra:
            raise TemplateError(f"{what}: unknown key(s) {extra}; allowed {sorted(_TRANSPORT)}")
        tid = e.get("id")
        if not isinstance(tid, str) or not tid.isidentifier():
            raise TemplateError(f"{what}: id must be an identifier, got {tid!r}")
        if tid in {t.id for t in transports}:
            raise TemplateError(f"{what}: transport {tid!r} is declared twice")
        to = e.get("to")
        if len(comps) < 2:
            raise TemplateError(f"{what}: a transport needs two [[compartments]] (the first is the home compartment "
                                "of the protein blocks)")
        if to not in {c.id for c in comps} or to == home:
            raise TemplateError(f"{what}: to must be a declared compartment other than the home compartment "
                                f"{home!r}, one of {[c.id for c in comps[1:]]}, got {to!r}")
        forms = e.get("forms", "all")
        if forms not in TRANSPORT_FORMS:
            raise TemplateError(f"{what}: forms must be one of {list(TRANSPORT_FORMS)}, got {forms!r}")
        proteins = e.get("proteins")
        if proteins is not None and (not isinstance(proteins, list) or not all(isinstance(p, str) for p in proteins)):
            raise TemplateError(f"{what}: proteins must be a list of protein names, got {proteins!r}")
        rx_kinds = e.get("reactions", [])
        if not isinstance(rx_kinds, list) or not all(isinstance(k, str) for k in rx_kinds):
            raise TemplateError(f"{what}: reactions must be a list of reaction kinds, got {rx_kinds!r}")
        bad = [k for k in rx_kinds if kinds.get(k) not in COPY_SCOPES]
        if bad:
            raise TemplateError(f"{what}: reactions {bad} are not reaction kinds of the file in a form or site scope "
                                f"({sorted(k for k, p in kinds.items() if p in COPY_SCOPES)})")
        allowed = scope_symbols["form"] | own["protein"] | TRANSPORT_SYMBOLS
        rates = {}
        for key, listed in (("import", {"form", "copy"}), ("export", {"form", "copy"})):
            rates[key] = _text(e, key, what)
            _check_rate(rates[key], allowed, species_symbols | {"copy"}, listed, f"{what}: {key}", callable_)
        transports.append(Transport(tid, str(to), rates["import"], rates["export"], forms=str(forms),
                                    proteins=tuple(proteins) if proteins is not None else None,
                                    reactions=tuple(rx_kinds), sbo=str(e.get("sbo", "SBO:0000185")),
                                    go=e.get("go"), doc=str(e.get("doc", ""))))
    complexes = _parse_complexes(cplx_doc, where, own=own, callable_=callable_, reactions=reactions,
                                 scope_symbols=scope_symbols, species_symbols=species_symbols, ptm=ptm or {},
                                 kinase_symbols=kinase_symbols, edges=edges, crosstalk=crosstalk)
    total = _protein_total(doc.get("protein_total"), where, comps) if comps else ""
    for x in species:
        if x.compartment and x.compartment not in {c.id for c in comps}:
            raise TemplateError(f"{where}: [[species]] {x.id}: compartment {x.compartment!r} is not a [[compartments]] "
                                f"entry ({[c.id for c in comps]})")
    return Templates(tuple(comps), tuple(transports), tuple(complexes), total=total, species=tuple(species))


def _protein_total(entry, where: str, comps) -> str:
    """``[protein_total] compartment`` of a file with ``[[compartments]]``: required (no default), ``all`` or a
    declared compartment."""
    ids = [c.id for c in comps]
    allowed = [TOTAL_ALL, *ids]
    lines = (f"\n    [protein_total]\n    compartment = \"{ids[0]}\"   # the home compartment's forms only (the model "
             f"before this key)\n    # compartment = \"{TOTAL_ALL}\"  # each form summed over every compartment (its "
             "copies too)")
    if entry is None:
        raise TemplateError(f"{where}: [[compartments]] #1 ({ids[0]}): a file with compartments must state which of "
                            f"them a protein's total reads (Ptotal, every sum(forms, ...) of an assignment, and so the TF "
                            f"activity of a TF): add{lines}\n(allowed values of compartment: {allowed})")
    if not isinstance(entry, dict):
        raise TemplateError(f"{where}: [protein_total] must be a table")
    extra = sorted(set(entry) - _PROTEIN_TOTAL)
    if extra:
        raise TemplateError(f"{where}: [protein_total]: unknown key(s) {extra}; allowed {sorted(_PROTEIN_TOTAL)}")
    value = entry.get("compartment")
    if value not in allowed:
        raise TemplateError(f"{where}: [protein_total] compartment must be one of {allowed}, got {value!r}:{lines}")
    return str(value)


def _parse_complexes(entries, where, *, own, callable_, reactions, scope_symbols, species_symbols, ptm,
                     kinase_symbols, edges, crosstalk) -> list:
    out = []
    if len(entries) > 1:
        raise TemplateError(f"{where}: [[complexes]]: one entry per file (the kinase-driven modification is replaced "
                            "once)")
    mod = ptm.get("modification")
    for n, e in enumerate(entries, start=1):
        what = f"{where}: [[complexes]] #{n} ({e.get('id', '?')})"
        extra = sorted(set(e) - _COMPLEX)
        if extra:
            raise TemplateError(f"{what}: unknown key(s) {extra}; allowed {sorted(_COMPLEX)}")
        cid = e.get("id")
        if not isinstance(cid, str) or not cid.isidentifier():
            raise TemplateError(f"{what}: id must be an identifier, got {cid!r}")
        set_id = e.get("edges", "site_kinases")
        pairs = None
        if set_id != "site_kinases":
            es = next((x for x in edges if x.id == set_id and not x.builtin), None)
            if es is None or es.source != "kinase" or es.target != "site":
                raise TemplateError(f"{what}: edges must be 'site_kinases' or a file's own [[edges]] set from kinases "
                                    f"to sites, got {set_id!r}")
            if es.estimated:
                raise TemplateError(f"{what}: the edge set {set_id!r} fits its weights (weights = \"dirichlet\"); "
                                    "complexes take given weights")
            pairs = tuple((str(x.source), str(x.target[0]), str(x.target[1]), float(x.weight)) for x in es.edges)
        elif any(x.id == "site_kinases" and x.estimated for x in edges):
            raise TemplateError(f"{what}: site_kinases fits its weights (weights = \"dirichlet\"); complexes take given "
                                "weights")
        kinase_driven = [r for r in reactions if r.modifiers == "site_kinases"]
        other = sorted({r.kind for r in kinase_driven if r.kind != mod})
        if other:
            raise TemplateError(f"{what}: the complexes replace the kinase-driven modification (kind {mod!r}); the "
                                f"file has other reactions with modifiers 'site_kinases' ({other})")
        filtered = [r.kind for r in kinase_driven if r.ptm or r.from_state or r.to_state or r.when == "bit_set"]
        if filtered:
            raise TemplateError(f"{what}: the modification reaction must cover every modification move (no ptm, "
                                "from_state or to_state filter)")
        if any(getattr(rule, "rate", "") and (getattr(rule, "kind", "") or mod) == mod
               and getattr(rule, "move", "modify") == "modify" for rule in crosstalk):
            raise TemplateError(f"{what}: a [[crosstalk]] rule gives a modification move its own rate; the complexes "
                                "replace that rate (leave the rule's rate out)")
        init = e.get("enzyme_initial")
        if isinstance(init, bool) or not isinstance(init, (int, float)) or not float(init) > 0:
            raise TemplateError(f"{what}: enzyme_initial must be a positive number (the free kinase's initial amount), "
                                f"got {init!r}")
        allowed = scope_symbols["move"] | own["protein"] | own["site"] | set(kinase_symbols) | COMPLEX_SYMBOLS
        rates = {}
        for key, listed in (("bind", {"enzyme", "from", "K"}), ("unbind", {"complex", "K"}),
                            ("catalysis", {"complex", "K"})):
            rates[key] = _text(e, key, what)
            _check_rate(rates[key], allowed, species_symbols | COMPLEX_SPECIES, listed, f"{what}: {key}", callable_)
        out.append(Complexes(cid, str(set_id), rates["bind"], rates["unbind"], rates["catalysis"], float(init),
                             pairs=pairs, sbo=str(e.get("sbo", "")), go=e.get("go"), doc=str(e.get("doc", ""))))
    return out
