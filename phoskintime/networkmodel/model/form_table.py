"""The form table of a protein: its forms and the moves between them, generated from the mechanism file (V51).

A protein's **forms** are the combinations of states its sites can be in. A site has the states of its PTM type
(``[ptm.<type>] states``, the first one unmodified); a binary site has two (``unmodified``, ``modified``). A form is
one digit per site (the index of the site's state), and its **code** is the mixed-radix number of those digits, the
first site (in site order) the least significant digit:

    code = d_0 + r_0 · (d_1 + r_1 · (d_2 + ...)),   r_k = the number of states of site k

so for binary sites the code is the bit mask of the modified sites (``M_<gene>_<mask>`` of ``[forms] sets =
"subsets"``). A protein's forms are kept in the order of their codes; that is the state order of its block (after
its mRNA).

The sites are split into **site groups** (``[[site_groups]]``); each group has an ``order``, which says which forms
of its sites exist:

- ``exclusive``: at most one site of the group is modified (the forms P and X_<site> of ``sets = "singletons"``);
- ``sequential``: a site is modified only after the sites before it (in site order) are at their last state, and
  demodified only before them (the chain P -> X_1 -> X_2 ... of ``sets = "prefixes"``);
- ``combinatorial``: every combination (``sets = "subsets"``); crosstalk rules may read the group's other sites;
- ``independent``: every combination, and no crosstalk rule reads two sites of the group (checked).

A **move** changes one site's state: ``modify`` (up: to a later state) or ``demodify`` (down). A PTM type's
``moves`` says which: ``star`` (the default: unmodified <-> each modified state) or ``chain`` (one state up or down,
me0 <-> me1 <-> me2 ...). Crosstalk rules (``[[crosstalk]]``) remove moves (``requires`` a state of another site,
``forbid`` one) and give moves their own rate. The forms are the ones reachable from the unmodified form through
the moves (breadth first), at most ``max_forms_per_protein`` per protein (default 4096) and ``max_states`` states
per model (default 10^5; ``[forms]``).

The four shipped form sets (``[forms] sets``) are tables of this kind with their own ids: ``singletons`` is one
binary group with ``order = "exclusive"``, ``prefixes`` ``sequential``, ``subsets`` ``combinatorial``; their tables
are built directly (no search) and give v0.7.1's positions, ids and moves, in v0.7.1's order.

Form ids: the shipped sets keep ``P_<gene>``, ``X_<gene>_<site>`` and ``M_<gene>_<mask>``. A generated table's
forms are ``F_<gene>_<code>`` (the code above); the plan records each form's states (``ExportPlan.form_states``).

Entry points: ``PtmType``, ``SiteGroup``, ``Crosstalk``, ``Spec``, ``preset_table``, ``generate``, ``FormTable``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

ORDERS = ("exclusive", "sequential", "combinatorial", "independent")
INITIAL = ("single_site", "independent_product", "chain")
MOVE_STYLES = ("star", "chain")
MOVE_KINDS = ("modify", "demodify")
#: the initial-state rule of a group that does not declare one (the shipped sets' rules: N20 for the chain); an
#: ``independent`` group has none and must state its own (owner decision, round 2 of the no-hardcoding run)
DEFAULT_INITIAL = {"exclusive": "single_site", "sequential": "chain", "combinatorial": "single_site"}
#: the size caps of a generated model (``[forms] max_forms_per_protein`` / ``max_states``)
MAX_FORMS_PER_PROTEIN = 4096
MAX_STATES = 100_000
#: the states of a binary site (the PTM type of a file without ``[ptm.<type>]`` tables)
BINARY_STATES = ("unmodified", "modified")


class FormTableError(ValueError):
    """A form table that cannot be built (the message names the protein, the group or the rule)."""


@dataclass(frozen=True)
class PtmType:
    """``[ptm.<name>]``: the states of a site of this type (the first one unmodified) and its moves.

    Attributes:
        name (str): The PTM type.
        states (tuple[str, ...]): Its states, the first one unmodified.
        moves (str): ``star`` or ``chain`` (``MOVE_STYLES``).
    """

    name: str
    states: tuple = BINARY_STATES
    moves: str = "star"

    @property
    def radix(self) -> int:
        """The number of states of a site of this type.

        Returns:
            int: ``len(states)``.
        """
        return len(self.states)

    def steps(self, d: int) -> list:
        """(target digit, move kind) of the moves from state ``d``, targets in increasing order.

        Args:
            d (int): The state index (0 = unmodified).

        Returns:
            list[tuple[int, str]]: ``star``: from 0 to every modified state, from a modified state back to 0;
                ``chain``: one state down and one up.

        Example:
            >>> PtmType("methylation", ("me0", "me1", "me2"), "chain").steps(1)
            [(0, 'demodify'), (2, 'modify')]
        """
        r = self.radix
        if self.moves == "chain":
            out = [(d - 1, "demodify")] if d > 0 else []
            return out + ([(d + 1, "modify")] if d + 1 < r else [])
        if d == 0:
            return [(k, "modify") for k in range(1, r)]
        return [(0, "demodify")]


#: the binary PTM type of the shipped sets and of a file without [ptm.<type>] tables
BINARY = PtmType("modification", BINARY_STATES, "star")


@dataclass(frozen=True)
class SiteGroup:
    """``[[site_groups]]``: which sites (of which proteins) form a group, their PTM type, order and initial rule.

    ``sites`` (site names) and ``residues`` (residue letters, the first letter of a site name) select sites; with
    neither the group takes every site no earlier group took. ``proteins`` limits it to those proteins.

    Attributes:
        id (str): The group's id.
        ptm (str): Its PTM type ("" = the file's first).
        order (str): ``exclusive``, ``sequential``, ``combinatorial`` or ``independent`` (``ORDERS``).
        initial (str): The initial-state rule ("" = ``DEFAULT_INITIAL`` of the order; required for ``independent``).
        sites (tuple | None): Site names it takes.
        residues (tuple | None): Residue letters it takes.
        proteins (tuple | None): The proteins it applies to.
    """

    id: str
    ptm: str = ""
    order: str = "combinatorial"
    initial: str = ""
    sites: tuple | None = None
    residues: tuple | None = None
    proteins: tuple | None = None

    @property
    def initial_rule(self) -> str:
        """The group's initial-state rule: its own, else the default of its order.

        Returns:
            str: ``single_site``, ``independent_product`` or ``chain``.

        Raises:
            FormTableError: An ``independent`` group without its own rule (it has no default).
        """
        if self.initial:
            return self.initial
        if self.order not in DEFAULT_INITIAL:
            raise FormTableError(f"site group {self.id!r}: order {self.order!r} has no default initial rule; state "
                                 f"initial (one of {list(INITIAL)})")
        return DEFAULT_INITIAL[self.order]

    def selects(self, gene: str, site: str) -> bool:
        """Whether the group takes this site of this protein (``proteins``, ``sites``, ``residues``).

        Args:
            gene (str): The protein.
            site (str): The site name (its first letter is the residue).

        Returns:
            bool: True when every given selector holds.
        """
        if self.proteins is not None and str(gene) not in self.proteins:
            return False
        if self.sites is not None and str(site) not in self.sites:
            return False
        if self.residues is not None and not (str(site)[:1].upper() in self.residues):
            return False
        return True


@dataclass(frozen=True)
class Crosstalk:
    """``[[crosstalk]]``: a rule about the moves of one site.

    ``requires`` / ``forbid``: (site, states) pairs: the move exists only from forms where every required site is in
    one of its states, and not from a form where a forbidden site is in one of its states. ``rate``: the rate of the
    move's reaction of kind ``kind`` (a rate template of the move scope). The rule applies to the proteins that have
    every site it names (and are in ``proteins``, when given).

    Attributes:
        site (str): The site whose moves the rule is about.
        move (str): ``modify`` or ``demodify``.
        to_state (str): The target state ("" = any).
        requires (tuple): (site, states) pairs that must hold.
        forbid (tuple): (site, states) pairs that must not hold.
        kind (str): The reaction kind whose rate ``rate`` replaces.
        rate (str): The move's own rate template ("" = the reaction's).
        proteins (tuple | None): The proteins it applies to.
    """

    site: str
    move: str = "modify"
    to_state: str = ""
    requires: tuple = ()
    forbid: tuple = ()
    kind: str = ""
    rate: str = ""
    proteins: tuple | None = None

    def names(self) -> set:
        """The sites the rule names.

        Returns:
            set[str]: ``site`` and the sites of ``requires`` and ``forbid``.
        """
        return {self.site} | {s for s, _ in self.requires} | {s for s, _ in self.forbid}


@dataclass(frozen=True)
class Spec:
    """The generator part of a mechanism file: PTM types, site groups, crosstalk rules and the size caps.

    Attributes:
        ptms (tuple[PtmType, ...]): The PTM types (the first is the default).
        groups (tuple[SiteGroup, ...]): The site groups, in file order.
        crosstalk (tuple[Crosstalk, ...]): The crosstalk rules.
        max_forms_per_protein (int): The cap on a protein's forms.
        max_states (int): The cap on the model's states.
    """

    ptms: tuple = (BINARY,)
    groups: tuple = ()
    crosstalk: tuple = ()
    max_forms_per_protein: int = MAX_FORMS_PER_PROTEIN
    max_states: int = MAX_STATES

    def ptm(self, name: str) -> PtmType:
        """A declared PTM type by name ("" = the first).

        Args:
            name (str): The PTM type.

        Returns:
            PtmType: The type.

        Raises:
            FormTableError: No such type.
        """
        if not name:
            return self.ptms[0]
        for p in self.ptms:
            if p.name == name:
                return p
        raise FormTableError(f"no PTM type {name!r}; declared {[p.name for p in self.ptms]}")


@dataclass(frozen=True)
class Move:
    """One move of a form table: positions ``frm`` -> ``to`` (0 = the first form), the site (its index in the
    protein's site order), the kind, the site's digits before and after, and the crosstalk rule giving its rate
    (its index in ``Spec.crosstalk``; -1: the reaction's own rate).

    Attributes:
        frm (int): The source form's position.
        to (int): The target form's position.
        site (int): The site's index.
        kind (str): ``modify`` or ``demodify``.
        from_digit (int): The site's state before.
        to_digit (int): The site's state after.
        rule (int): The crosstalk rule giving the rate, or -1.
    """

    frm: int
    to: int
    site: int
    kind: str
    from_digit: int
    to_digit: int
    rule: int = -1


@dataclass
class FormTable:
    """The forms of one protein (see the module docstring).

    Attributes:
        gene (str): The protein.
        sites (tuple[str, ...]): Its sites in site order.
        kind (str): ``singletons`` | ``prefixes`` | ``subsets`` (a shipped set) | ``generated``.
        radix (tuple[int, ...]): Number of states per site.
        ptms (tuple[PtmType, ...]): The PTM type of each site.
        group_of (tuple[int, ...]): Per site, the index of its group in ``groups``.
        groups (tuple[SiteGroup, ...]): The groups that have sites of the protein (in file order).
        codes (np.ndarray): The forms' codes in state order (increasing).
    """

    gene: str
    sites: tuple
    kind: str
    radix: tuple
    ptms: tuple
    group_of: tuple
    groups: tuple
    codes: np.ndarray
    _moves: list | None = None
    _position: dict | None = field(default=None, repr=False)

    # ---- the forms --------------------------------------------------------------------------------------------------
    @property
    def n_forms(self) -> int:
        """The number of forms.

        Returns:
            int: The size of the protein's block after its mRNA.
        """
        return int(self.codes.size)

    @property
    def n_sites(self) -> int:
        """The number of sites.

        Returns:
            int: ``len(sites)``.
        """
        return len(self.sites)

    def position(self, code: int) -> int | None:
        """The position of the form with ``code`` (None: not a form of the table).

        Args:
            code (int): The form's mixed-radix code.

        Returns:
            int | None: Its position in state order.
        """
        if self.kind == "subsets":
            return int(code) if 0 <= int(code) < self.n_forms else None
        if self._position is None:
            self._position = {int(c): k for k, c in enumerate(self.codes)}
        return self._position.get(int(code))

    def digits(self, pos: int) -> tuple:
        """The digits (state index per site) of the form at ``pos``: the mixed-radix code read back, the first site
        least significant.

        Args:
            pos (int): The form's position.

        Returns:
            tuple[int, ...]: One state index per site.
        """
        code, out = int(self.codes[pos]), []
        for r in self.radix:
            out.append(code % r)
            code //= r
        return tuple(out)

    def code_of(self, digits) -> int:
        """The mixed-radix code of a form's digits (module docstring).

        Args:
            digits (Sequence[int]): One state index per site.

        Returns:
            int: d_0 + r_0 · (d_1 + r_1 · (...)).
        """
        code, mult = 0, 1
        for d, r in zip(digits, self.radix):
            code += int(d) * mult
            mult *= r
        return code

    def states(self, pos: int) -> dict:
        """{site: state name} of the form at ``pos``.

        Args:
            pos (int): The form's position.

        Returns:
            dict[str, str]: Every site's state.
        """
        return {s: self.ptms[k].states[d] for k, (s, d) in enumerate(zip(self.sites, self.digits(pos)))}

    def modified(self, pos: int) -> dict:
        """{site: state name} of the sites of the form at ``pos`` that are not in their first state.

        Args:
            pos (int): The form's position.

        Returns:
            dict[str, str]: The modified sites' states.
        """
        return {self.sites[k]: self.ptms[k].states[d] for k, d in enumerate(self.digits(pos)) if d}

    def ids(self, sid) -> list:
        """SBML ids of the forms in state order (``sid`` = ``exchange.sbml.sid``).

        Args:
            sid (Callable): The id builder (``exchange.sbml.sid``).

        Returns:
            list[str]: ``P_``/``X_``/``M_`` ids for the shipped sets, ``F_<gene>_<code>`` for a generated table.
        """
        g = self.gene
        if self.kind == "subsets":
            return [sid("M", g, m) for m in range(self.n_forms)]
        if self.kind in ("singletons", "prefixes"):
            return [sid("P", g)] + [sid("X", g, s) for s in self.sites]
        return [sid("F", g, int(c)) for c in self.codes]

    def modified_sites(self, pos: int) -> list:
        """Indices of the sites not in their first state, in the form at ``pos``.

        Args:
            pos (int): The form's position.

        Returns:
            list[int]: Site indices, in site order.
        """
        if self.kind == "subsets":
            return [j for j in range(self.n_sites) if pos & (1 << j)]
        if self.kind == "singletons":
            return [] if pos == 0 else [pos - 1]
        if self.kind == "prefixes":
            return list(range(pos))
        return [k for k, d in enumerate(self.digits(pos)) if d]

    def with_site(self, s: int, state=None) -> list:
        """Positions of the forms whose site ``s`` is modified (``state`` None or ``"modified"``), in a given state
        (a state name or index), or unmodified (``"unmodified"`` / 0).

        Args:
            s (int): The site's index.
            state (str | int | None): The state to match.

        Returns:
            list[int]: Form positions, in state order.
        """
        s, n = int(s), self.n_sites
        if state is None or state == "modified":
            if self.kind == "subsets":
                return [m for m in range(1 << n) if m & (1 << s)]
            if self.kind == "prefixes":
                return [1 + k for k in range(s, n)]
            if self.kind == "singletons":
                return [1 + s]
            return [k for k in range(self.n_forms) if self.digits(k)[s] != 0]
        d = self.digit_of(s, state)
        return [k for k in range(self.n_forms) if self.digits(k)[s] == d]

    def digit_of(self, s: int, state) -> int:
        """The digit of a state of site ``s`` (its name, ``unmodified``, or an index).

        Args:
            s (int): The site's index.
            state (str | int): A state name, ``unmodified`` or an index.

        Returns:
            int: The state index.

        Raises:
            FormTableError: An unknown state name or an index out of range.
        """
        if isinstance(state, (int, np.integer)):
            d = int(state)
        elif state == "unmodified":
            d = 0
        else:
            names = self.ptms[s].states
            if state not in names:
                raise FormTableError(f"{self.gene} {self.sites[s]}: no state {state!r}; its PTM type "
                                     f"{self.ptms[s].name!r} has {list(names)}")
            d = names.index(state)
        if not 0 <= d < self.radix[s]:
            raise FormTableError(f"{self.gene} {self.sites[s]}: state index {d} out of range")
        return d

    def matching(self, pattern) -> list:
        """Positions of the forms matching ``pattern``: (site index, states) pairs, ``states`` a tuple of state
        names / ``modified`` / ``unmodified`` (any of them; every pair must hold).

        Args:
            pattern (Iterable[tuple[int, tuple]]): (site index, states) pairs.

        Returns:
            list[int]: Form positions, in state order.
        """
        out = []
        for k in range(self.n_forms):
            dig = self.digits(k)
            if all(any(_holds(self, s, dig[s], st) for st in states) for s, states in pattern):
                out.append(k)
        return out

    # ---- the moves --------------------------------------------------------------------------------------------------
    def moves_from(self, pos: int) -> list:
        """The moves from the form at ``pos``, by site (site order), then target state.

        Args:
            pos (int): The form's position.

        Returns:
            list[Move]: Its moves.
        """
        pos, n = int(pos), self.n_sites
        if self.kind == "subsets":
            out = []
            for j in range(n):
                bit = 1 << j
                if pos & bit:
                    out.append(Move(pos, pos ^ bit, j, "demodify", 1, 0))
                else:
                    out.append(Move(pos, pos | bit, j, "modify", 0, 1))
            return out
        return [m for m in self.moves() if m.frm == pos]

    def moves(self) -> list:
        """Every move, ordered by source form, site, then target state.

        Returns:
            list[Move]: The table's moves (computed once for the shipped sets ``singletons`` and ``prefixes``).
        """
        if self._moves is not None:
            return self._moves
        n = self.n_sites
        if self.kind == "subsets":
            return [m for pos in range(self.n_forms) for m in self.moves_from(pos)]
        if self.kind == "singletons":
            self._moves = sorted([Move(0, 1 + j, j, "modify", 0, 1) for j in range(n)]
                                 + [Move(1 + j, 0, j, "demodify", 1, 0) for j in range(n)],
                                 key=lambda m: (m.frm, m.site, m.to_digit))
        elif self.kind == "prefixes":
            self._moves = sorted([Move(j, 1 + j, j, "modify", 0, 1) for j in range(n)]
                                 + [Move(1 + j, j, j, "demodify", 1, 0) for j in range(n)],
                                 key=lambda m: (m.frm, m.site, m.to_digit))
        else:
            self._moves = []
        return self._moves

    def forward_move(self, s: int) -> Move:
        """The one modification of site ``s`` (the shipped sets ``singletons`` / ``prefixes``: per site one form
        carries it, reached from one form).

        Args:
            s (int): The site's index.

        Returns:
            Move: The move to the form that carries the site.

        Raises:
            FormTableError: The table is not ``singletons`` or ``prefixes``.
        """
        if self.kind not in ("singletons", "prefixes"):
            raise FormTableError(f"{self.gene}: per-site reactions need one form per site (sets singletons or "
                                 f"prefixes); this table is {self.kind!r} (use per = 'move')")
        return Move(0 if self.kind == "singletons" else int(s), 1 + int(s), int(s), "modify", 0, 1)


def _holds(table: FormTable, s: int, d: int, state) -> bool:
    if state == "modified":
        return d != 0
    return d == table.digit_of(s, state)


# ---- the shipped sets -----------------------------------------------------------------------------------------------
_PRESET_ORDER = {"singletons": "exclusive", "prefixes": "sequential", "subsets": "combinatorial"}


def code_array(codes) -> np.ndarray:
    """The forms' codes as an array: int64 while they fit, Python integers above (a protein with 64 or more binary
    sites: site j's bit is 2^j). Every reader takes ``int(code)``, so the two hold the same codes.

    Args:
        codes (Iterable[int]): The codes in state order.

    Returns:
        np.ndarray: dtype int64, or object when a code needs more than 63 bits.
    """
    codes = list(codes)
    try:
        return np.asarray(codes, dtype=np.int64)
    except OverflowError:
        return np.asarray(codes, dtype=object)


def preset_table(sets: str, gene: str, sites) -> FormTable:
    """The table of a shipped form set (``singletons``, ``prefixes``, ``subsets``): v0.7.1's forms in v0.7.1's order.

    Args:
        sets (str): ``singletons``, ``prefixes`` or ``subsets``.
        gene (str): The protein.
        sites (Sequence[str]): Its sites in site order.

    Returns:
        FormTable: Binary sites, codes 0 and 2^j (singletons), 2^j − 1 (prefixes) or 0 .. 2^n − 1 (subsets).

    Raises:
        FormTableError: Another set name.

    Example:
        >>> preset_table("prefixes", "A", ["S_1", "S_2"]).codes.tolist()
        [0, 1, 3]
    """
    sites = tuple(map(str, sites))
    n = len(sites)
    if sets == "subsets":
        if n >= 63:
            raise FormTableError(f"protein {gene}: {n} sites give 2^{n} forms under sets = \"subsets\"; use "
                                 "\"singletons\" or \"prefixes\", or fewer sites")
        codes = np.arange(1 << n, dtype=np.int64)
    elif sets == "singletons":
        codes = code_array([0] + [1 << j for j in range(n)])
    elif sets == "prefixes":
        codes = code_array([(1 << j) - 1 for j in range(n + 1)])
    else:
        raise FormTableError(f"no shipped form set {sets!r}")
    group = SiteGroup("sites", BINARY.name, _PRESET_ORDER[sets], DEFAULT_INITIAL[_PRESET_ORDER[sets]])
    return FormTable(gene=str(gene), sites=sites, kind=sets, radix=(2,) * n, ptms=(BINARY,) * n,
                     group_of=(0,) * n, groups=(group,) if n else (), codes=codes)


# ---- the generator --------------------------------------------------------------------------------------------------
def _assign_groups(spec: Spec, gene: str, sites: tuple):
    """(group index per site into the protein's groups, the protein's groups)."""
    used, idx = [], []
    for s in sites:
        g = next((n for n, grp in enumerate(spec.groups) if grp.selects(gene, s)), None)
        if g is None:
            raise FormTableError(f"protein {gene}: site {s} is in no [[site_groups]] entry (add a group without "
                                 "sites/residues to take the rest)")
        if g not in used:
            used.append(g)
        idx.append(g)
    order = sorted(used)
    return tuple(order.index(g) for g in idx), tuple(spec.groups[g] for g in order)


def group_size(order: str, radix) -> int:
    """Forms of one group alone (no crosstalk): its sites' state counts ``radix``.

    Args:
        order (str): The group's order.
        radix (Sequence[int]): The number of states of each of its sites.

    Returns:
        int: Π r (combinatorial, independent) or 1 + Σ (r − 1) (exclusive, sequential).
    """
    radix = [int(r) for r in radix]
    if order in ("combinatorial", "independent"):
        return int(np.prod(radix, dtype=object)) if radix else 1
    return 1 + sum(r - 1 for r in radix)


def generate(spec: Spec, gene: str, sites) -> FormTable:
    """The reachable forms of a protein and their moves (breadth first from the unmodified form).

    Args:
        spec (Spec): The generator part of the mechanism file.
        gene (str): The protein.
        sites (Sequence[str]): Its sites in site order.

    Returns:
        FormTable: The table (kind ``generated``), forms in code order.

    Raises:
        FormTableError: A site in no group, a rule naming an unknown state, or more forms than
            ``spec.max_forms_per_protein`` (the message names the protein, the largest group and the order that
            would shrink it).
    """
    gene, sites = str(gene), tuple(map(str, sites))
    n = len(sites)
    group_of, groups = _assign_groups(spec, gene, sites) if n else ((), ())
    ptms = tuple(spec.ptm(groups[g].ptm) for g in group_of)
    radix = tuple(p.radix for p in ptms)
    members = [[k for k in range(n) if group_of[k] == g] for g in range(len(groups))]
    site_index = {s: k for k, s in enumerate(sites)}
    rules = []  # (rule index, rule, site index, requires [(k, digits)], forbid [(k, digits)])
    for r_i, rule in enumerate(spec.crosstalk):
        if rule.proteins is not None and gene not in rule.proteins:
            continue
        if not rule.names() <= set(site_index):
            continue

        def digits_of(site, states, rule=rule):
            k = site_index[site]
            out = set()
            for st in states:
                if st == "modified":
                    out |= set(range(1, radix[k]))
                elif st == "unmodified":
                    out.add(0)
                elif st in ptms[k].states:
                    out.add(ptms[k].states.index(st))
                else:
                    raise FormTableError(f"[[crosstalk]] {rule.site} ({gene}): site {site} has no state {st!r}; its "
                                         f"PTM type {ptms[k].name!r} has {list(ptms[k].states)}")
            return frozenset(out)

        k = site_index[rule.site]
        if rule.to_state and rule.to_state not in ptms[k].states:
            raise FormTableError(f"[[crosstalk]] {rule.site} ({gene}): to_state {rule.to_state!r} is not a state of "
                                 f"its PTM type {ptms[k].name!r} ({list(ptms[k].states)})")
        req = [(site_index[s], digits_of(s, st)) for s, st in rule.requires]
        fb = [(site_index[s], digits_of(s, st)) for s, st in rule.forbid]
        for kk, _ in req + fb:
            if group_of[kk] == group_of[k] and groups[group_of[k]].order == "independent" and kk != k:
                raise FormTableError(f"[[crosstalk]] {rule.site} ({gene}): reads site {sites[kk]} of its own group "
                                     f"{groups[group_of[k]].id!r}, whose order is 'independent' (use 'combinatorial')")
        to_digit = ptms[k].states.index(rule.to_state) if rule.to_state else None
        rules.append((r_i, rule, k, req, fb, to_digit))

    def allowed(dig, k, d_to, kind):
        g = members[group_of[k]]
        order = groups[group_of[k]].order
        if order == "exclusive" and kind == "modify" and dig[k] == 0:
            if any(dig[j] for j in g if j != k):
                return False, -1
        elif order == "sequential":
            later = [j for j in g if j > k]
            if any(dig[j] for j in later):
                return False, -1
            if kind == "modify" and any(dig[j] != radix[j] - 1 for j in g if j < k):
                return False, -1
        rate = -1
        for r_i, rule, kk, req, fb, to_digit in rules:
            if kk != k or rule.move != kind or (to_digit is not None and to_digit != d_to):
                continue
            if any(dig[s] not in ok for s, ok in req) or any(dig[s] in bad for s, bad in fb):
                return False, -1
            if rule.rate and rate < 0:
                rate = r_i
        return True, rate

    start = (0,) * n
    seen = {start}
    queue = deque([start])
    raw_moves = []
    cap = int(spec.max_forms_per_protein)
    while queue:
        dig = queue.popleft()
        for k in range(n):
            for d_to, kind in ptms[k].steps(dig[k]):
                ok, rule = allowed(dig, k, d_to, kind)
                if not ok:
                    continue
                nxt = dig[:k] + (d_to,) + dig[k + 1:]
                raw_moves.append((dig, nxt, k, kind, dig[k], d_to, rule))
                if nxt not in seen:
                    seen.add(nxt)
                    if len(seen) > cap:
                        raise FormTableError(_cap_message(gene, groups, members, radix, cap))
                    queue.append(nxt)

    def code(dig):
        c, mult = 0, 1
        for d, r in zip(dig, radix):
            c += d * mult
            mult *= r
        return c

    codes = code_array(sorted(code(d) for d in seen))
    table = FormTable(gene=gene, sites=sites, kind="generated", radix=radix, ptms=ptms, group_of=group_of,
                      groups=groups, codes=codes)
    moves = [Move(table.position(code(a)), table.position(code(b)), k, kind, da, db, rule)
             for a, b, k, kind, da, db, rule in raw_moves]
    table._moves = sorted(moves, key=lambda m: (m.frm, m.site, m.to_digit))
    return table


def _cap_message(gene, groups, members, radix, cap) -> str:
    sizes = [(group_size(g.order, [radix[k] for k in m]), g, m) for g, m in zip(groups, members)]
    size, g, m = max(sizes, key=lambda x: x[0])
    alt = {o: group_size(o, [radix[k] for k in m]) for o in ("sequential", "exclusive")}
    hint = (f"order = 'sequential' or 'exclusive' would give it {alt['sequential']} forms"
            if g.order in ("combinatorial", "independent") else
            "split its sites into smaller groups, or forbid moves with [[crosstalk]]")
    return (f"protein {gene}: more than {cap} forms (max_forms_per_protein in [forms]); its largest site group "
            f"{g.id!r} ({len(m)} sites, order {g.order!r}) alone has {size}; {hint}")


# ---- the initial state ----------------------------------------------------------------------------------------------
def _group_amounts(table: FormTable, g: int, P_tot: float, site_mass, eps: float, gene) -> dict:
    """{digits of the group's sites: amount} of group ``g`` under its initial rule (see ``initial_amounts``)."""
    grp = table.groups[g]
    members = [k for k in range(table.n_sites) if table.group_of[k] == g]
    rule, order = grp.initial_rule, grp.order
    mass = site_mass[np.asarray(members, dtype=np.int64)] if len(members) != table.n_sites else site_mass
    zero = (0,) * len(members)
    out = {}
    if rule == "chain":
        if any(table.radix[k] != 2 for k in members):
            raise FormTableError(f"protein {gene}: site group {grp.id!r}: initial = 'chain' needs two-state sites; "
                                 "use initial = 'single_site'")
        from phoskintime.networkmodel.model.initial_conditions import sequential_states_from_occupancy

        states = sequential_states_from_occupancy(mass, gene=gene)
        out[zero] = max(P_tot - float(states.sum()), eps)
        for j, m in enumerate(states):
            out[tuple(1 if q <= j else 0 for q in range(len(members)))] = max(m, eps)
        return out
    if rule == "single_site":
        floor_all = order in ("exclusive", "sequential")  # v0.7.1: every form of P + one per site is floored
        out[zero] = max(P_tot - mass.sum(), eps)
        for q, m in enumerate(mass):
            if m > 0 or floor_all:
                out[tuple(1 if r == q else 0 for r in range(len(members)))] = max(m, eps)
        return out
    raise FormTableError(f"unknown initial rule {rule!r}")


def initial_amounts(table: FormTable, P_tot: float, site_mass, *, eps: float, gene=None) -> np.ndarray:
    """The amounts of a protein's forms at t0 from its total ``P_tot`` and its site masses (one per site), under each
    group's ``initial`` rule:

    - ``single_site``: a site's mass on the form with that site (in its first modified state) and no other, the rest
      of the total on the unmodified form (v0.7.1's ``singletons`` and ``subsets``); in an ``exclusive`` or
      ``sequential`` group every such form is floored at ``eps``, in the others a site without mass leaves its form 0;
    - ``chain``: the differences of the (non-increasing) occupancies on the chain's forms (v0.7.1's ``prefixes``,
      N20; two-state sites);
    - ``independent_product``: each site modified independently with its occupancy fraction (mass / total), the form's
      amount the total times the product (``combinatorial`` / ``independent`` groups).

    With several groups the groups are independent at t0: a form's amount is the total times the product of its
    groups' fractions. A positive mass on a form the table does not have (a ``single_site`` mass on a site that a
    ``sequential`` group or a crosstalk rule makes unreachable alone) is an error.

    Args:
        table (FormTable): The protein's table.
        P_tot (float): Its total protein at t0.
        site_mass (array-like): One modified amount per site.
        eps (float): The floor of the forms that are floored (see above).
        gene (str | None): The protein (messages).

    Returns:
        numpy.ndarray: One amount per form, in state order.

    Raises:
        FormTableError: A positive mass on a form the table does not have.
    """
    site_mass = np.asarray(site_mass, dtype=np.float64)
    n_groups = len(table.groups)
    out = np.zeros(table.n_forms, dtype=np.float64)
    if table.n_sites == 0:
        out[0] = max(P_tot - site_mass.sum(), eps)
        return out
    members = [[k for k in range(table.n_sites) if table.group_of[k] == g] for g in range(n_groups)]
    if n_groups == 1 and table.groups[0].initial_rule != "independent_product":
        for key, a in _group_amounts(table, 0, P_tot, site_mass, eps, gene).items():
            pos = table.position(table.code_of(key))
            if pos is None:
                _missing(table, 0, members[0], key, site_mass, gene)
            else:
                out[pos] = a
        return out
    amounts, product = [], []
    for g in range(n_groups):
        if table.groups[g].initial_rule == "independent_product":
            if table.groups[g].order not in ("combinatorial", "independent"):
                raise FormTableError(f"protein {gene}: site group {table.groups[g].id!r}: initial = "
                                     "'independent_product' needs order 'combinatorial' or 'independent'")
            product.append(g)
            amounts.append(None)
        else:
            amounts.append(_group_amounts(table, g, P_tot, site_mass, eps, gene))
    used = [set() for _ in range(n_groups)]
    for pos in range(table.n_forms):
        dig = table.digits(pos)
        value = None if n_groups == 1 else 1.0
        for g in range(n_groups):
            key = tuple(dig[k] for k in members[g])
            if g in product:
                f = 1.0
                for k, d in zip(members[g], key):
                    occ = min(max(float(site_mass[k]) / P_tot, 0.0), 1.0)
                    f *= occ if d == 1 else (1.0 - occ) if d == 0 else 0.0
                a = P_tot * f
            else:
                a = amounts[g].get(key)
                if a is None:
                    value = 0.0 if n_groups > 1 else None
                    break
                used[g].add(key)
            value = a if n_groups == 1 else value * (a / P_tot)
        if value is not None:
            out[pos] = value
    for g in range(n_groups):
        if amounts[g] is None:
            continue
        for key in amounts[g]:
            if key not in used[g]:
                _missing(table, g, members[g], key, site_mass, gene)
    return out


def _missing(table, g, members, key, site_mass, gene) -> None:
    """A form of the initial rule that the table does not have: an error when a site's mass was put on it."""
    if not any(key):
        return
    k = members[max(q for q, d in enumerate(key) if d)]
    if float(site_mass[k]) > 0:
        raise FormTableError(f"protein {gene}: site {table.sites[k]} has an initial mass, but its form under initial "
                             f"= {table.groups[g].initial_rule!r} is not a form of the model (group "
                             f"{table.groups[g].id!r}, order {table.groups[g].order!r}); choose another initial rule")
