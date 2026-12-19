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

``normalise`` is ``fold_change`` (the default): the model value over its value at the layer's baseline time, floored
as PhosKinTime's fold change (``data.baselines.model_fold_change``); the observation model of the run then compares it
with the data. A file without ``[[observables]]`` gets these three (``DEFAULT``), which are v0.7.1's.

This is the one definition of the observables. ``fit.objective_np`` (the objective), ``analysis.posterior_ensemble``,
``exchange.petab.series_formula`` (the PEtab observables) and ``model.unfitted`` (a model without data) read the state
positions from here (``Observables.positions`` / ``form_positions``), each with its own reduction as before, so the
numbers are v0.7.1's bit for bit (golden record). The values are a closed set: each names a set of forms, and a new
kind of observable is a new value here.

Entry points: ``Observables.of(mech)``, ``Observables.default()``, ``parse_observables`` (the loader).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: data layer -> the entity a row of it belongs to
LAYERS = {"mrna": "protein", "protein": "protein", "phospho": "site"}
#: value -> the layers it may describe
VALUES = {"R": ("mrna",), "sum(forms)": ("protein",), "sum(forms_with_site)": ("phospho",)}
NORMALISE = ("fold_change",)
_KEYS = {"layer", "per", "value", "normalise", "doc", "noise", "transformation"}


class ObservablesError(ValueError):
    """An ``[[observables]]`` entry the library cannot use."""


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
        if value not in VALUES or layer not in VALUES[value]:
            allowed = [v for v, layers in VALUES.items() if layer in layers]
            raise ObservablesError(f"{what}: value must be one of {allowed} for layer {layer!r}, got {value!r}")
        norm = e.get("normalise", "fold_change")
        if norm not in NORMALISE:
            raise ObservablesError(f"{what}: normalise must be one of {list(NORMALISE)}, got {norm!r}")
        from phoskintime.networkmodel.fit.noise import DISTRIBUTIONS, TRANSFORMATIONS

        noise, trans = str(e.get("noise", "")), str(e.get("transformation", ""))
        if noise and noise not in DISTRIBUTIONS:
            raise ObservablesError(f"{what}: noise must be one of {list(DISTRIBUTIONS)}, got {noise!r}")
        if trans and trans not in TRANSFORMATIONS:
            raise ObservablesError(f"{what}: transformation must be one of {list(TRANSFORMATIONS)}, got {trans!r}")
        out[layer] = Observable(layer, value, norm, str(e.get("doc", "")), noise=noise, transformation=trans)
    missing = sorted(set(LAYERS) - set(out))
    if missing:
        raise ObservablesError(f"{where}: [[observables]] has no entry for the layer(s) {missing}; declare every "
                               f"layer ({list(LAYERS)}) or none (the defaults)")
    return tuple(out[layer] for layer in LAYERS)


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

    def form_positions(self, layer: str, forms, n_sites: int, site: int = 0) -> list[int]:
        """Positions (0 = the protein's first form) of the forms the layer's observable sums; empty for mRNA (it is
        the protein's mRNA state, not a form) and for a site the protein does not have."""
        value = self.by_layer[layer].value
        if value == "R":
            return []
        if value == "sum(forms)":
            return list(range(forms.n_forms(int(n_sites))))
        if site >= int(n_sites):
            return []
        return list(forms.forms_with_site(int(n_sites), int(site)))

    def positions(self, layer: str, forms, off: int, n_sites: int, site: int = 0):
        """The state vector positions an observable sums, as v0.7.1's objective summed them.

        Returns:
            tuple: ``(positions, mask)``: ``positions`` (np.ndarray of int), ``mask`` (np.ndarray of float, the forms
            set ``subsets``: the observable is ``(Y[pos] * mask).sum()`` over all the protein's forms) or None (the
            observable is ``Y[pos].sum()``); ``(None, None)`` for a site the protein does not have (value 0).
        """
        value = self.by_layer[layer].value
        off = int(off)
        if value == "R":
            return np.array([off]), None
        n = int(n_sites)
        if value == "sum(forms)":
            return off + 1 + np.arange(forms.n_forms(n)), None
        if site >= n:
            return None, None
        if forms.by_mask:  # v0.7.1: every pattern, weighted by its bit for the site
            states = np.arange(forms.n_forms(n))
            return off + 1 + states, ((states >> int(site)) & 1).astype(float)
        return off + 1 + np.asarray(forms.forms_with_site(n, int(site)), dtype=int), None

    def records(self) -> list[dict]:
        """The entries as plain dicts (spec.json, the bundle, the docs)."""
        return [{"layer": o.layer, "per": o.per, "value": o.value, "normalise": o.normalise,
                 **({"noise": o.noise} if o.noise else {}),
                 **({"transformation": o.transformation} if o.transformation else {})} for o in self.entries]
