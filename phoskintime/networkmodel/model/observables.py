"""The observables of a model: what each data layer measures (``[[observables]]`` of the mechanism file, KNOWN_ISSUES V51).

One entry per data layer says which states the layer's measurement is the sum of, and how it is normalised:

```toml
[[observables]]
layer = "mrna"          # per protein: the mRNA state
value = "R"
normalise = "fold_change"

[[observables]]
layer = "protein"       # per protein: the sum of its forms (its total)
value = "sum(forms)"

[[observables]]
layer = "phospho"       # per site: the sum of the forms that carry the site (model.forms.Forms.forms_with_site)
value = "sum(forms_with_site)"
```

``normalise`` (no-hardcoding phase 2) is

- ``fold_change`` (the default): the model value over its value at the layer's baseline time, floored as PhosKinTime's
  fold change (``data.baselines.model_fold_change``); ``baseline = <time>`` chooses that time for the layer (it then
  replaces the run's baseline time of the layer, ``Observables.baseline_times``);
- ``relative``: the value over ``reference`` (another value of the entity, at the same time), floored the same way:
  a site's occupancy fraction is ``value = "sum(forms_with_site)"``, ``reference = "sum(forms)"``;
- ``absolute``: the value itself, for data in the model's units (the layer's data must not be scaled:
  ``scaling_method`` "none" or "raw");
- ``none``: the value itself, unchecked.

``scale`` and ``offset`` (optional) name parameter groups of the file (``[[parameters]]``, per ``global`` or per the
layer's entity: ``protein``, and ``site`` for phospho); the observable is then ``scale · h + offset`` with h the
normalised value. They are fitted parameters like any other (θ, the parameter table, the priors, PEtab).

``[[observables.states]]`` (phospho only; KNOWN_ISSUES V55) gives the MS rows of one ``State`` another reference than
the layer's: ``state`` (a State as the MS input writes it: ``me2``, ``K_4:me2``), ``normalise = "relative"`` with a
``reference`` (``sum(forms)``: the protein, ``R``: the mRNA, at the same time), or ``normalise = "absolute"`` /
``"none"`` (the value itself). An entry applies to the rows whose pattern it names (``state_entry``). When the
problem is built, a State row whose reference has no mass under the data initial state (at most ``fc_floor``) is
refused (``fit.objective_np.unreferenced_state_rows``, ``StateReferenceError``); there is no default other reference.

The observation model of the run then compares the observable with the data. A file without ``[[observables]]`` gets
these three (``DEFAULT``), which are v0.7.1's.

This is the one definition of the observables. ``fit.objective_np`` (the objective), ``analysis.posterior_ensemble``,
``exchange.petab.series_formula`` (the PEtab observables) and ``model.unfitted`` (a model without data) read the state
positions from here (``Observables.positions`` / ``form_positions``), each with its own reduction as before, so the
numbers are v0.7.1's bit for bit (golden record). The values are a closed set: each names a set of forms, and a new
kind of observable is a new value here.

Entry points: ``Observables.of(mech)``, ``Observables.default()``, ``parse_observables`` (the loader).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

#: data layer -> the entity a row of it belongs to
LAYERS = {"mrna": "protein", "protein": "protein", "phospho": "site"}
#: value -> the layers it may describe; a phospho value may also be a pattern (``PATTERN``)
VALUES = {"R": ("mrna",), "sum(forms)": ("protein",), "sum(forms_with_site)": ("phospho",)}
#: ``sum(forms where site == <state>)``: the forms whose site is in ``<state>`` (a state name of the site's PTM type,
#: ``modified``: any state but the first, ``unmodified``: the first); ``sum(forms_with_site)`` is
#: ``sum(forms where site == modified)``
PATTERN = re.compile(r"^sum\(forms where site == ([A-Za-z_][A-Za-z0-9_]*)\)$")
#: the observable value of a data row with a State (the site at the row's state), whatever the layer declares
MODIFIED = "modified"
NORMALISE = ("fold_change", "relative", "absolute", "none")
#: normalise = "relative": the values a layer's observable may be divided by (the same protein's; a site's own protein)
REFERENCES = {"mrna": ("sum(forms)",), "protein": ("R",), "phospho": ("sum(forms)", "R")}
#: ``sheet``, ``bundle`` and ``where`` say which study data feed the layer (phoskintime.study; the engine reads the
#: canonical tables the study builds and ignores them)
STUDY_KEYS = {"sheet", "bundle", "where"}
_KEYS = {*STUDY_KEYS, "layer", "per", "value", "normalise", "doc", "noise", "transformation", "baseline", "reference", "scale",
         "offset", "compartment", "states"}
#: ``[[observables.states]]``: the keys of an entry, and the normalisations it may choose (not the layer's fold change:
#: an entry exists to give the rows of a State another reference, KNOWN_ISSUES V55)
_STATE_KEYS = {"state", "normalise", "reference", "doc"}
STATE_NORMALISE = ("relative", "absolute", "none")
#: a State as the MS input writes it (``data.io``): ``me2``, ``K_4:me2``, ``S_15:modified+T_18:modified``
_STATE_TEXT = re.compile(r"(?:[A-Za-z0-9_]+:)?[A-Za-z_][A-Za-z0-9_]*(?:\+(?:[A-Za-z0-9_]+:)?[A-Za-z_][A-Za-z0-9_]*)*")
#: the ``per`` a scale / offset group may have, per layer
SCALE_PER = {"mrna": ("global", "protein"), "protein": ("global", "protein"), "phospho": ("global", "protein", "site")}


class ObservablesError(ValueError):
    """An ``[[observables]]`` entry the library cannot use."""


class StateReferenceError(ValueError):
    """Measured State rows whose reference has no mass under the data initial state (KNOWN_ISSUES V55)."""


@dataclass(frozen=True)
class StateReference:
    """One ``[[observables.states]]`` entry: the rows of ``state`` normalised as ``normalise`` (``reference``)."""

    state: str
    normalise: str
    reference: str = ""
    doc: str = field(default="", compare=False)


@dataclass(frozen=True)
class Observable:
    """One ``[[observables]]`` entry."""

    layer: str
    value: str
    normalise: str = "fold_change"
    doc: str = field(default="", compare=False)  # a description: not part of what is measured
    #: the layer's PEtab noise model (observation model "likelihood", fit.noise.LayerNoise): "" = the run's
    noise: str = ""            # normal | laplace
    transformation: str = ""   # lin | log | log10
    #: normalise = "fold_change": the layer's baseline time (None: the run's)
    baseline: float | None = None
    #: normalise = "relative": the value the observable is divided by
    reference: str = ""
    #: parameter group ids: the observable is scale · h + offset ("": none)
    scale: str = ""
    offset: str = ""
    #: the compartment the layer measures (model.templates, ``[[compartments]]``): "" = the sum over every
    #: compartment and complex of the forms (a model without templates: its one compartment)
    compartment: str = ""
    #: ``[[observables.states]]`` (phospho): the State rows with another reference (StateReference); () = none
    states: tuple = ()

    @property
    def has_scale_offset(self) -> bool:
        return bool(self.scale or self.offset)

    @property
    def per(self) -> str:
        return LAYERS[self.layer]


DEFAULT = (Observable("mrna", "R"), Observable("protein", "sum(forms)"), Observable("phospho", "sum(forms_with_site)"))


def parse_observables(entries, where: str) -> tuple:
    """The ``[[observables]]`` entries of a file (``DEFAULT`` when there are none); raises ObservablesError."""
    if not entries:
        return DEFAULT
    if not isinstance(entries, list):
        raise ObservablesError(f"{where}: [[observables]] must be an array of tables")
    out = {}
    for n, e in enumerate(entries, start=1):
        what = f"{where}: [[observables]] #{n} ({e.get('layer', '?')})"
        extra = sorted(set(e) - _KEYS)
        if extra:
            raise ObservablesError(f"{what}: unknown key(s) {extra}; allowed {sorted(_KEYS)}")
        layer, value = e.get("layer"), e.get("value")
        if layer not in LAYERS:
            raise ObservablesError(f"{what}: layer must be one of {list(LAYERS)}, got {layer!r}")
        if layer in out:
            raise ObservablesError(f"{what}: layer {layer!r} is declared twice")
        if "per" in e and e["per"] != LAYERS[layer]:
            raise ObservablesError(f"{what}: per must be {LAYERS[layer]!r} for layer {layer!r}, got {e['per']!r}")
        if layer == "phospho" and isinstance(value, str) and site_state(value) is not None:
            pass  # a pattern (PATTERN): its state is checked against the sites' PTM types when the model is built
        elif value not in VALUES or layer not in VALUES[value]:
            allowed = [v for v, layers in VALUES.items() if layer in layers] + \
                (["sum(forms where site == <state>)"] if layer == "phospho" else [])
            raise ObservablesError(f"{what}: value must be one of {allowed} for layer {layer!r}, got {value!r}")
        norm = e.get("normalise", "fold_change")
        if norm not in NORMALISE:
            raise ObservablesError(f"{what}: normalise must be one of {list(NORMALISE)}, got {norm!r}")
        baseline = e.get("baseline")
        if baseline is not None:
            if norm != "fold_change":
                raise ObservablesError(f"{what}: baseline is the time of a fold change (normalise = 'fold_change')")
            if isinstance(baseline, bool) or not isinstance(baseline, (int, float)):
                raise ObservablesError(f"{what}: baseline must be a time in min, got {baseline!r}")
            baseline = float(baseline)
        reference = str(e.get("reference", ""))
        if (norm == "relative") != bool(reference):
            raise ObservablesError(f"{what}: reference (one of {list(REFERENCES[layer])}) is required for normalise "
                                   "= 'relative' and not allowed otherwise")
        if reference and reference not in REFERENCES[layer]:
            raise ObservablesError(f"{what}: reference must be one of {list(REFERENCES[layer])} for layer {layer!r}, "
                                   f"got {reference!r}")
        scale, offset = (str(e.get(k, "")) for k in ("scale", "offset"))
        for key, gid in (("scale", scale), ("offset", offset)):
            if gid and not gid.isidentifier():
                raise ObservablesError(f"{what}: {key} must name a [[parameters]] group, got {gid!r}")
        from phoskintime.networkmodel.fit.noise import DISTRIBUTIONS, TRANSFORMATIONS

        noise, trans = str(e.get("noise", "")), str(e.get("transformation", ""))
        if noise and noise not in DISTRIBUTIONS:
            raise ObservablesError(f"{what}: noise must be one of {list(DISTRIBUTIONS)}, got {noise!r}")
        if trans and trans not in TRANSFORMATIONS:
            raise ObservablesError(f"{what}: transformation must be one of {list(TRANSFORMATIONS)}, got {trans!r}")
        comp = e.get("compartment", "")
        if not isinstance(comp, str) or (comp and not comp.isidentifier()):
            raise ObservablesError(f"{what}: compartment must name a [[compartments]] entry, got {comp!r}")
        states = _parse_states(e.get("states"), what, layer)
        out[layer] = Observable(layer, value, norm, str(e.get("doc", "")), noise=noise, transformation=trans,
                                baseline=baseline, reference=reference, scale=scale, offset=offset, compartment=comp,
                                states=states)
    # a layer without an entry is not observed (no-hardcoding phase 2): its data are not fitted, not exported and
    # not in the trajectories (mRNA, protein and phospho are each optional; a file without [[observables]] has all)
    return tuple(out[layer] for layer in LAYERS if layer in out)


def _parse_states(entries, what: str, layer: str) -> tuple:
    """The ``[[observables.states]]`` entries of a layer (``StateReference``); raises ObservablesError."""
    if entries is None:
        return ()
    if layer != "phospho":
        raise ObservablesError(f"{what}: states (the rows of one State) belong to the phospho layer; the MS input's "
                               "State column has phospho rows only")
    if not isinstance(entries, list) or not all(isinstance(x, dict) for x in entries):
        raise ObservablesError(f"{what}: states must be an array of tables ([[observables.states]])")
    out, seen = [], set()
    for k, x in enumerate(entries, start=1):
        where = f"{what}: states #{k}"
        extra = sorted(set(x) - _STATE_KEYS)
        if extra:
            raise ObservablesError(f"{where}: unknown key(s) {extra}; allowed {sorted(_STATE_KEYS)}")
        state = x.get("state")
        if not isinstance(state, str) or not _STATE_TEXT.fullmatch(state.strip()):
            raise ObservablesError(f"{where}: state must be a State as the MS input writes it (me2, K_4:me2, "
                                   f"S_15:modified+T_18:modified), got {state!r}")
        state = state.strip()
        if state in seen:
            raise ObservablesError(f"{where}: state {state!r} is declared twice")
        seen.add(state)
        norm = x.get("normalise")
        if norm not in STATE_NORMALISE:
            raise ObservablesError(f"{where} ({state}): normalise must be one of {list(STATE_NORMALISE)}, got "
                                   f"{norm!r} (the layer's fold change is the reference these rows replace)")
        reference = str(x.get("reference", ""))
        if (norm == "relative") != bool(reference):
            raise ObservablesError(f"{where} ({state}): reference (one of {list(REFERENCES[layer])}) is required for "
                                   "normalise = 'relative' and not allowed otherwise")
        if reference and reference not in REFERENCES[layer]:
            raise ObservablesError(f"{where} ({state}): reference must be one of {list(REFERENCES[layer])}, got "
                                   f"{reference!r}")
        out.append(StateReference(state, str(norm), reference, str(x.get("doc", ""))))
    return tuple(out)


def state_entry(observable, pattern, sites) -> int:
    """The ``[[observables.states]]`` entry of a State row: the index into ``observable.states`` of the first entry
    whose State names the row's pattern (``row_pattern`` read at one of the pattern's sites), else -1.

    Args:
        observable (Observable): The phospho layer's entry.
        pattern (tuple): The row's pattern (``row_pattern``).
        sites (Sequence[str]): The protein's sites.

    Returns:
        int: The entry's index, -1 for none.
    """
    for n, ref in enumerate(getattr(observable, "states", ()) or ()):
        for k in sorted({int(s) for s, _ in pattern}):
            try:
                if row_pattern(ref.state, sites, k) == tuple(pattern):
                    return n
            except ObservablesError:  # a site the protein does not have
                break
    return -1


def state_observable(observable, n: int):
    """The observable of the State rows of ``observable.states[n]``: the layer's entry with that normalisation and
    reference (its value, compartment, noise, scale and offset are the layer's); ``observable`` for n < 0."""
    if n < 0:
        return observable
    import dataclasses

    ref = observable.states[n]
    return dataclasses.replace(observable, normalise=ref.normalise, reference=ref.reference, baseline=None, states=())


def site_state(value: str) -> str | None:
    """The state a per-site value selects: ``modified`` for ``sum(forms_with_site)``, ``<state>`` for a pattern
    ``sum(forms where site == <state>)``, None for a value that is not per site."""
    if value == "sum(forms_with_site)":
        return MODIFIED
    m = PATTERN.match(str(value))
    return m.group(1) if m else None


def row_pattern(state: str, sites, site: int) -> tuple:
    """The pattern of a data row's ``State`` (``data.io``): ``me2`` (the row's site in me2), ``K4:me2`` or
    ``S15:p+T18:p`` (every named site in its state), as ((site index, (state,)), ...).

    Raises:
        ObservablesError: A site the protein does not have.
    """
    out = []
    for part in str(state).split("+"):
        part = part.strip()
        name, _, st = part.rpartition(":")
        if not st:
            raise ObservablesError(f"State {state!r}: an empty state")
        k = int(site) if not name else (list(map(str, sites)).index(name) if name in map(str, sites) else None)
        if k is None:
            raise ObservablesError(f"State {state!r}: the protein has no site {name!r} ({list(map(str, sites))})")
        out.append((k, (st,)))
    return tuple(out)


def table_for(idx, i: int):
    """The form table of protein ``i`` for the observable positions: a generated table (model.form_table), else None
    (the shipped sets keep v0.7.1's arithmetic)."""
    forms = getattr(idx, "forms", None)
    return idx.table(i) if getattr(forms, "is_generated", False) else None


class Observables:
    """The observables of a model and the state positions they sum (see the module docstring)."""

    def __init__(self, entries=DEFAULT):
        self.entries = tuple(entries)
        self.by_layer = {o.layer: o for o in self.entries}

    @classmethod
    def default(cls) -> "Observables":
        return cls(DEFAULT)

    @classmethod
    def of(cls, mech) -> "Observables":
        """The observables of a mechanism (``Mechanism.observables``; the defaults for an object without them)."""
        return cls(getattr(mech, "observables", None) or DEFAULT)

    def __eq__(self, other):
        return isinstance(other, Observables) and self.entries == other.entries

    def __hash__(self):
        return hash(self.entries)

    def observed(self, layer: str) -> bool:
        """The model observes ``layer`` (its file declares it, or the file declares no [[observables]])."""
        return layer in self.by_layer

    @property
    def plain_fold_changes(self) -> bool:
        """Every layer a fold change over its baseline without scale or offset (v0.7.1's observables)."""
        return all(o.normalise == "fold_change" and not o.has_scale_offset for o in self.entries)

    def require_plain(self, what: str) -> None:
        """Raise NotImplementedError for ``what`` (an analysis) unless ``plain_fold_changes``."""
        if not self.plain_fold_changes:
            other = [o.layer for o in self.entries if o.normalise != "fold_change" or o.has_scale_offset]
            raise NotImplementedError(f"{what} computes plain fold changes; the layer(s) {other} declare another "
                                      "normalisation or a scale / offset ([[observables]])")

    @property
    def scale_offset_groups(self) -> list[str]:
        """The parameter groups the observables' scale and offset name, in layer order."""
        return [g for o in self.entries for g in (o.scale, o.offset) if g]

    def baseline_times(self, recorded: dict) -> dict:
        """``recorded`` (the run's baseline time per layer: protein, phospho, rna) with each ``baseline`` declared by
        a fold-change observable in place of the run's."""
        out = dict(recorded)
        for o in self.entries:
            if o.baseline is not None:
                out["rna" if o.layer == "mrna" else o.layer] = float(o.baseline)
        return out

    def value_positions(self, value: str, forms, off: int, n_sites: int, site: int = 0, *, table=None,
                        pattern=None):
        """``positions`` of a value (``VALUES`` or a pattern) rather than of a layer's declared one."""
        off = int(off)
        if value == "R":
            return np.array([off]), None
        n = int(n_sites)
        if value == "sum(forms)":
            return off + 1 + np.arange(table.n_forms if table is not None else forms.n_forms(n)), None
        if site >= n:
            return None, None
        state = site_state(value)
        if pattern is None and state == MODIFIED and not getattr(forms, "is_generated", False):
            if forms.by_mask:  # v0.7.1: every pattern, weighted by its bit for the site
                states = np.arange(forms.n_forms(n))
                return off + 1 + states, ((states >> int(site)) & 1).astype(float)
            return off + 1 + np.asarray(forms.forms_with_site(n, int(site)), dtype=int), None
        table = table if table is not None else _table(forms, n)
        if pattern is None:
            pattern = ((int(site), (state,)),)
        return off + 1 + np.asarray(table.matching(pattern), dtype=int), None

    def form_positions(self, layer: str, forms, n_sites: int, site: int = 0, *, table=None, pattern=None) -> list[int]:
        """Positions (0 = the protein's first form) of the forms the layer's observable sums; empty for mRNA (it is
        the protein's mRNA state, not a form) and for a site the protein does not have."""
        value = self.by_layer[layer].value
        if value == "R":
            return []
        if value == "sum(forms)":
            return list(range(table.n_forms if table is not None else forms.n_forms(int(n_sites))))
        if site >= int(n_sites):
            return []
        state = site_state(value)
        if pattern is None and state == MODIFIED and not getattr(forms, "is_generated", False):
            return list(forms.forms_with_site(int(n_sites), int(site)))
        table = table if table is not None else _table(forms, n_sites)
        return list(table.matching(pattern if pattern is not None else ((int(site), (state,)),)))

    def positions(self, layer: str, forms, off: int, n_sites: int, site: int = 0, *, table=None, pattern=None):
        """The state vector positions an observable sums, as v0.7.1's objective summed them.

        ``table`` is the protein's form table (needed for a generated one, ``table_for``); ``pattern`` a data row's
        State (``row_pattern``): the forms it names, in place of the layer's value.

        Returns:
            tuple: ``(positions, mask)``: ``positions`` (np.ndarray of int), ``mask`` (np.ndarray of float, the forms
            set ``subsets``: the observable is ``(Y[pos] * mask).sum()`` over all the protein's forms) or None (the
            observable is ``Y[pos].sum()``); ``(None, None)`` for a site the protein does not have (value 0).
        """
        return self.value_positions(self.by_layer[layer].value, forms, off, n_sites, site, table=table,
                                    pattern=pattern)

    def records(self) -> list[dict]:
        """The entries as plain dicts (spec.json, the bundle, the docs)."""
        return [{"layer": o.layer, "per": o.per, "value": o.value, "normalise": o.normalise,
                 **({k: getattr(o, k) for k in ("noise", "transformation", "baseline", "reference", "scale", "offset",
                                                 "compartment")
                     if getattr(o, k) not in ("", None)}),
                 **({"states": [{"state": r.state, "normalise": r.normalise,
                                 **({"reference": r.reference} if r.reference else {})} for r in o.states]}
                    if o.states else {})} for o in self.entries]


def _table(forms, n_sites):
    """The table of a shipped set (its positions depend on the number of sites only)."""
    if getattr(forms, "is_generated", False):
        raise ObservablesError("the observable of a generated form table needs the protein's table (table_for)")
    return forms.table("", [str(k) for k in range(int(n_sites))])
