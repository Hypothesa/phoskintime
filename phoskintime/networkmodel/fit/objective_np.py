"""PhosKinTime's objective without JAX (owner decisions PHASE_FINAL_ADD4/ADD6: A, "replace and reorient when the numbers
are checked").

The trajectory is the System's SBML model in roadrunner (``phoskintime.networkmodel.sim.simulate_sbml``) on the problem's solver grid;
the observables, the data term and the prior term are the formulas of ``phoskintime.networkmodel.model.backend`` (predict_observables,
multimodal_loss_from_trajectory, likelihood_rows / log_fc_gaussian_nll, prior_term_from_theta) and of
``phoskintime.networkmodel.fit.noise`` (the σ_m prior) in numpy. ``tests/test_objective_np.py`` checks them against the JAX objective.

Pooling fixed_tau is covered in mode 'penalty' (the only mode it is defined in).

Entry point: ``Objective`` (``Objective(problem).value(theta)``, ``.terms(theta)``).
"""
from __future__ import annotations

import math

import numpy as np

LOG2PI = math.log(2.0 * math.pi)


# ---- observables (backend.predict_observables, numpy) ----

def _fold(value, base, floor=None):
    from phoskintime.networkmodel.data.baselines import FC_FLOOR, model_fold_change

    return model_fold_change(value, base, FC_FLOOR if floor is None else floor)


_FORMS_OF_LAYOUT = {}


def _forms_of(loss_data):
    """The Forms of the loss data (``forms``; older callers: from ``state_layout``)."""
    forms = loss_data.get("forms") if hasattr(loss_data, "get") else None
    if forms is not None:
        return forms
    return _layout_forms(str(loss_data.get("state_layout", "standard")))


def _layout_forms(layout: str):
    from phoskintime.networkmodel.model.forms import LAYOUT, Forms

    if layout not in _FORMS_OF_LAYOUT:
        _FORMS_OF_LAYOUT[layout] = Forms.of({v: k for k, v in LAYOUT.items()}[layout])
    return _FORMS_OF_LAYOUT[layout]


def _observables_of(loss_data):
    from phoskintime.networkmodel.model.observables import Observables

    obs = loss_data.get("observables") if hasattr(loss_data, "get") else None
    return obs if obs is not None else Observables.default()


def _observable(Y, off, count, n_sites_p, t, b, *, layer, site, layout, normalise, forms=None, observables=None,
                floor=None, table=None, pattern=None, observable=None):
    """One observable for one row: the states the model's observables (model.observables, [[observables]]) sum for
    the layer, at time index ``t``, normalised as the layer declares (``normalise`` False: the value itself): a fold
    change over time index ``b``, the value over its reference at ``t`` (relative), or the value (absolute, none).
    ``count`` is unused (the forms give the protein's block); ``layout`` names the forms when ``forms`` is not
    given. The scale and offset of an observable are applied by ``predict_observables``. ``table`` is the protein's
    generated form table (model.form_table; None for a shipped set), ``pattern`` a phospho row's State (the forms it
    names, ``model.observables.row_pattern``), ``observable`` the row's own observable (a State row's
    ``[[observables.states]]`` entry, ``model.observables.state_observable``; None: the layer's).

    The objective computes its rows with ``RowPlan`` (the same positions and arithmetic, the structure computed once,
    KNOWN_ISSUES V60); this one-row form is the reference its tests compare with."""
    from phoskintime.networkmodel.model.observables import Observables

    forms = forms if forms is not None else _layout_forms(layout)
    observables = observables if observables is not None else Observables.default()
    own = observable if observable is not None else observables.by_layer[layer]
    how = own.normalise if normalise else "none"
    fold = (lambda value, base: _fold(value, base, floor)) if how == "fold_change" else (lambda value, _base: value)
    pos, mask = observables.positions(layer, forms, off, n_sites_p, site, table=table, pattern=pattern)
    if pos is None:  # a site the protein does not have
        return 0.0
    if how == "relative":  # the value over its reference at the same time
        rpos, rmask = observables.value_positions(own.reference, forms, off, n_sites_p, site, table=table)
        value = Y[t, pos].sum() if mask is None else (Y[t, pos] * mask).sum()
        ref = Y[t, rpos].sum() if rmask is None else (Y[t, rpos] * rmask).sum()
        return _fold(value, ref, floor)
    if mask is None:
        return fold(Y[t, pos].sum(), Y[b, pos].sum())
    return fold((Y[t, pos] * mask).sum(), (Y[b, pos] * mask).sum())


def _floor_of(loss_data) -> float:
    """The run's fold-change floor (loss data ``fc_floor``, the run setting; default ``FC_FLOOR``)."""
    from phoskintime.networkmodel.data.baselines import fc_floor_of

    return fc_floor_of(loss_data)


_LAYERS = (("protein", "prot", "protein", "prot_base_idx"), ("mrna", "rna", "mrna", "rna_base_idx"),
           ("phospho", "pho", "phospho", "pho_base_idx"))

#: the loss-data entries a layer's row structure is read from (``RowPlan``), besides ``p_<key>`` and ``t_<key>``
_STRUCTURE_KEYS = ("prot_map", "n_sites", "state_layout", "forms", "observables", "form_tables", "pattern_pho",
                   "pho_patterns", "state_ref_pho", "s_pho")
#: a row's kinds (``RowPlan.kind``): a site the protein does not have (0.0), the value itself, a fold change over the
#: layer's baseline time, the value over its reference at the same time
_ZERO, _VALUE, _FOLD, _RELATIVE = 0, 1, 2, 3


class RowPlan:
    """The structure of one layer's rows (KNOWN_ISSUES V60): which states each data row sums, with which mask, over
    which reference, and how it is normalised. It depends on the model's structure and the data's rows only, never on
    θ, so an objective computes it once and reuses it at every evaluation (``RowPlans``).

    ``predict`` gives what ``_observable`` gives row by row, bit for bit: per row the same state values summed in the
    same order (numpy's pairwise sum of one row of a block, ``Y[t, P].sum(axis=1)``, is the sum of that row,
    ``Y[t, pos].sum()``), and the same fold change (``data.baselines.model_fold_change``, elementwise).

    Args:
        loss_data (Mapping): The loss arrays (``prepare_fast_loss_data``).
        key (str): The modality's key (``prot``, ``rna``, ``pho``).
        layer (str): The observable layer (``protein``, ``mrna``, ``phospho``).
        normalise (bool): Normalise as the layer declares (False: the value itself).
    """

    def __init__(self, loss_data, key: str, layer: str, *, normalise: bool):
        get = loss_data.get
        self.key, self.layer, self.normalise = key, layer, bool(normalise)
        names = (*_STRUCTURE_KEYS, f"p_{key}", f"t_{key}")
        #: the entries read, held so that ``current`` can tell a replaced entry (``is``) from the one read
        self.source = {k: get(k) for k in names}
        #: copies of the index arrays, so that ``current`` also sees an array changed in place
        self.copies = {k: np.array(v, copy=True) for k, v in self.source.items() if isinstance(v, np.ndarray)}
        #: the lists' items as read (a list changed in place)
        self.items = {k: tuple(v) for k, v in self.source.items() if isinstance(v, list)}
        pm = np.asarray(loss_data["prot_map"], dtype=np.int64).reshape(-1, 2)
        offsets, counts = pm[:, 0], pm[:, 1]
        n_sites = np.asarray(get("n_sites", counts), dtype=np.int64)
        forms, observables = _forms_of(loss_data), _observables_of(loss_data)
        p = np.asarray(loss_data[f"p_{key}"], dtype=np.int64)
        t = np.asarray(loss_data[f"t_{key}"], dtype=np.int64)
        s = np.asarray(loss_data["s_pho"], dtype=np.int64) if layer == "phospho" else np.zeros_like(p)
        tables = get("form_tables")
        if layer == "phospho" and get("pattern_pho") is not None:  # rows with a State (data.io)
            pats, kinds = loss_data["pho_patterns"], np.asarray(loss_data["pattern_pho"], dtype=np.int64)
        else:
            pats, kinds = (), np.full(p.size, -1, dtype=np.int64)
        own = _row_observables(loss_data, layer, observables, p.size)  # [[observables.states]] (KNOWN_ISSUES V55)
        #: the observable of the layer (its compartment: the species templates' view of the state, ``fold_view``)
        self.observable = observables.by_layer.get(layer)
        self.n = int(p.size)
        self.kind = np.zeros(self.n, dtype=np.int8)
        sums = []  # (row, which, positions, mask): which 0 = the value at t, 1 = at the baseline time, 2 = reference
        for r, (pi, ti, si, ki, oi) in enumerate(zip(p, t, s, kinds, own)):
            pi, si = int(pi), int(si)
            o = oi if oi is not None else observables.by_layer[layer]
            how = o.normalise if normalise else "none"
            table = None if tables is None else tables[pi]
            off, ns = int(offsets[pi]), int(n_sites[pi])
            pos, mask = observables.positions(layer, forms, off, ns, si, table=table,
                                              pattern=pats[int(ki)] if ki >= 0 else None)
            if pos is None:  # a site the protein does not have
                continue
            sums.append((r, 0, pos, mask))
            if how == "relative":  # the value over its reference at the same time
                rpos, rmask = observables.value_positions(o.reference, forms, off, ns, si, table=table)
                sums.append((r, 2, rpos, rmask))
                self.kind[r] = _RELATIVE
            elif how == "fold_change":
                sums.append((r, 1, pos, mask))
                self.kind[r] = _FOLD
            else:
                self.kind[r] = _VALUE
        self.t = t
        #: the rows of each kind
        self.value_rows = np.flatnonzero(self.kind == _VALUE)
        self.fold_rows = np.flatnonzero((self.kind == _FOLD) | (self.kind == _RELATIVE))
        #: the sums as blocks: per (which, number of states, masked) the rows, their times, the positions (rows x
        #: states) and the masks
        groups = {}
        for r, which, pos, mask in sums:
            pos = np.asarray(pos, dtype=np.int64).ravel()
            groups.setdefault((which, pos.size, mask is not None), []).append((r, pos, mask))
        self.groups = []
        for (which, size, masked), items in sorted(groups.items()):
            rows = np.array([r for r, _, _ in items], dtype=np.int64)
            P = np.array([q for _, q, _ in items], dtype=np.int64).reshape(rows.size, size)
            M = np.array([m for _, _, m in items], dtype=float).reshape(rows.size, size) if masked else None
            self.groups.append((which, rows, t[rows][:, None], P, M))

    def current(self, loss_data) -> bool:
        """The loss data's structure is still the one this plan was computed from: the same entries (``is``), the
        index arrays unchanged in place, the lists' items the same."""
        for k, v in self.source.items():
            if loss_data.get(k) is not v:
                return False
        for k, c in self.copies.items():
            if not np.array_equal(self.source[k], c):
                return False
        for k, items in self.items.items():
            now = self.source[k]
            if len(now) != len(items) or any(a is not b for a, b in zip(now, items)):
                return False
        return True

    def predict(self, Y, base: int, floor: float) -> np.ndarray:
        """The model observable of every row on the trajectory ``Y`` (the layer's view of the state), with the
        layer's baseline time index ``base`` and the fold-change floor ``floor`` (``_observable`` per row)."""
        num = np.zeros(self.n)
        den = np.zeros(self.n)
        Yb = None
        for which, rows, times, P, M in self.groups:
            if which == 1:
                Yb = Y[int(base)] if Yb is None else Yb
                G = Yb[P]
            else:
                G = Y[times, P]
            if M is not None:
                G = G * M
            (num if which == 0 else den)[rows] = G.sum(axis=1)
        pred = np.zeros(self.n, dtype=float)
        pred[self.value_rows] = num[self.value_rows]
        fr = self.fold_rows
        pred[fr] = _fold(num[fr], den[fr], floor)
        return pred


class RowPlans:
    """An objective's ``RowPlan`` per layer (KNOWN_ISSUES V60), each computed once and computed again only when the
    loss data's structure changes (``RowPlan.current``). An ``Objective`` holds its own (one per condition of a
    ``MultiConditionObjective``, each on its own loss data)."""

    def __init__(self):
        self._plans = {}

    def get(self, loss_data, key: str, layer: str, *, normalise: bool) -> RowPlan:
        k = (key, layer, bool(normalise))
        plan = self._plans.get(k)
        if plan is None or not plan.current(loss_data):
            plan = RowPlan(loss_data, key, layer, normalise=normalise)
            self._plans[k] = plan
        return plan

    def clear(self) -> None:
        """Forget every plan (the next evaluation computes them again)."""
        self._plans.clear()


def _rows(Y, loss_data, key, layer, base_key, *, normalise: bool, plans: RowPlans | None = None):
    """(model observable of every row, obs, w) of one modality: the fold change against the baseline time
    (``normalise``) or the unnormalised value h. ``plans`` (an objective's ``RowPlans``) holds the rows' structure;
    without it the structure is computed for this call."""
    plan = plans.get(loss_data, key, layer, normalise=normalise) if plans is not None else \
        RowPlan(loss_data, key, layer, normalise=normalise)
    b = int(loss_data.get(base_key, 0))
    floor = _floor_of(loss_data)
    fold = loss_data.get("fold") if hasattr(loss_data, "get") else None
    if fold is not None:  # the species templates' copies and complexes (model.templates): the layer's view of Y
        from phoskintime.networkmodel.model.templates import fold_view

        Y = fold_view(Y, fold, getattr(plan.observable, "compartment", ""))
    pred = plan.predict(Y, b, floor)
    return pred, np.asarray(loss_data[f"obs_{key}"], dtype=float), np.asarray(loss_data[f"w_{key}"], dtype=float)


def _row_observables(loss_data, layer, observables, n: int) -> list:
    """Per row the observable of a State row with an ``[[observables.states]]`` entry (``state_ref_pho``), else None
    (the layer's)."""
    refs = loss_data.get("state_ref_pho") if layer == "phospho" and hasattr(loss_data, "get") else None
    if refs is None:
        return [None] * n
    from phoskintime.networkmodel.model.observables import state_observable

    o = observables.by_layer[layer]
    by_ref = {int(r): state_observable(o, int(r)) for r in set(np.asarray(refs).tolist()) if int(r) >= 0}
    return [by_ref.get(int(r)) for r in refs]


def unreferenced_state_rows(loss_data, idx, y0, *, base_index: int, floor: float) -> list:
    """The State rows of the loss data whose reference has no mass under the initial state ``y0`` (KNOWN_ISSUES V55):
    the denominator of their observable would be the floor.

    A row's reference is its pattern at the phospho baseline time (``normalise = "fold_change"``; checked when that
    time is the first solver time, where the trajectory is ``y0``) or its ``reference`` value at the same time
    (``relative``, checked at the first time); ``absolute`` and ``none`` have none. The sums are the objective's
    (``_observable``: the same positions, the species templates' view of the state).

    Args:
        loss_data (Mapping): The loss arrays (``prepare_fast_loss_data``).
        idx: The network index (``proteins``, ``sites``).
        y0 (np.ndarray): The data initial state.
        base_index (int): The phospho baseline's index into the solver times.
        floor (float): The run's fc_floor.

    Returns:
        list[dict]: One per (protein, site, State, pattern): ``protein``, ``site``, ``state``, ``pattern``,
        ``normalise``, ``reference`` (a description), ``value``, ``time_index``; empty when every State row has one.
    """
    kinds = loss_data.get("pattern_pho") if hasattr(loss_data, "get") else None
    if kinds is None:
        return []
    from phoskintime.networkmodel.sim.trajectory import pattern_name

    observables = _observables_of(loss_data)
    forms = _forms_of(loss_data)
    kinds = np.asarray(kinds, dtype=np.int64)
    pats, texts = loss_data["pho_patterns"], loss_data.get("state_pho") or [""] * kinds.size
    p, s = (np.asarray(loss_data[k], dtype=np.int64) for k in ("p_pho", "s_pho"))
    own = _row_observables(loss_data, "phospho", observables, kinds.size)
    pm = np.asarray(loss_data["prot_map"], dtype=np.int64).reshape(-1, 2)
    n_sites = np.asarray(loss_data.get("n_sites", pm[:, 1]), dtype=np.int64)
    tables = loss_data.get("form_tables")
    Y = np.asarray(y0, dtype=float)[None, :]
    fold = loss_data.get("fold")
    out, seen = [], set()
    for r in np.flatnonzero(kinds >= 0):
        o = own[r] if own[r] is not None else observables.by_layer["phospho"]
        if o.normalise in ("absolute", "none") or (o.normalise == "fold_change" and int(base_index) != 0):
            continue
        pi, si, pat = int(p[r]), int(s[r]), pats[int(kinds[r])]
        key = (pi, si, texts[r], pat)
        if key in seen:
            continue
        seen.add(key)
        view = Y
        if fold is not None:
            from phoskintime.networkmodel.model.templates import fold_view

            view = fold_view(Y, fold, getattr(o, "compartment", ""))
        table = None if tables is None else tables[pi]
        off = int(pm[pi, 0])
        if o.normalise == "fold_change":
            pos, mask = observables.positions("phospho", forms, off, int(n_sites[pi]), si, table=table, pattern=pat)
            what = "the pattern at the phospho baseline time"
        else:  # relative
            pos, mask = observables.value_positions(o.reference, forms, off, int(n_sites[pi]), si, table=table)
            what = f"{o.reference} at the same time"
        if pos is None:
            continue
        value = float(view[0, pos].sum() if mask is None else (view[0, pos] * mask).sum())
        if value <= float(floor):
            sites = idx.sites[pi]
            out.append({"protein": str(idx.proteins[pi]), "site": str(sites[si]), "state": str(texts[r]),
                        "pattern": pattern_name(pat, sites), "normalise": o.normalise, "reference": what,
                        "value": value})
    return out


def refuse_unreferenced_state_rows(loss_data, idx, y0, *, base_index: int, time: float, floor: float,
                                   mechanism: str = "the mechanism file") -> None:
    """Raise ``StateReferenceError`` naming every State row of ``unreferenced_state_rows`` (with ``time``, the first
    solver time, where the references are checked) and how to fix it."""
    from phoskintime.networkmodel.model.observables import StateReferenceError

    bad = unreferenced_state_rows(loss_data, idx, y0, base_index=base_index, floor=floor)
    if not bad:
        return
    lines = [f'  - {b["protein"]} {b["site"]}, State "{b["state"]}" (pattern {b["pattern"]}): normalise = '
             f'"{b["normalise"]}", reference = {b["reference"]}, at t = {float(time):g} min: {b["value"]:g}'
             for b in bad]
    states = list(dict.fromkeys(b["state"] for b in bad))
    example = "\n".join(f'        [[observables.states]]\n        state = "{st}"\n'
                        '        normalise = "relative"     # the pattern over another layer\'s value at the same time\n'
                        '        reference = "sum(forms)"   # the protein (or "R": the mRNA); normalise = "absolute" '
                        'or "none": the value itself' for st in states)
    raise StateReferenceError(
        f"{len(bad)} measured State observable(s) have no reference: under the data initial state their pattern has "
        f"no mass (<= fc_floor = {float(floor):g}) at the reference, so each fold change would be divided by the floor "
        f"(about {1.0 / float(floor):g} times the model value) and dominate the fit (KNOWN_ISSUES V55):\n"
        + "\n".join(lines) + "\n"
        "Fix one of:\n"
        f"  - give these rows another reference in {mechanism}: after the phospho [[observables]] entry add, per "
        "State,\n" + example + "\n"
        "    (a file without [[observables]] declares the three layers mrna, protein and phospho, as "
        "models/distributive.toml does);\n"
        "  - or give the state mass at the start: a [[site_groups]] initial rule that seeds it;\n"
        "  - or remove these rows (or their State) from the MS input.")


def predict_observables(Y, loss_data, mode, params=None, *, plans: RowPlans | None = None) -> dict:
    """{modality: (pred, obs, w)} of the active modalities (backend.predict_observables with the network layout).

    ``params`` (group -> physical values, ``params.unpack_params``) gives the observables' scale and offset groups
    (``[[observables]] scale / offset``): pred = scale · h + offset. A model whose observables have them needs it.
    ``plans`` (an objective's ``RowPlans``) holds the rows' structure between calls (KNOWN_ISSUES V60); without it
    the structure is computed for this call. The values are the same either way, bit for bit.
    """
    Y = np.asarray(Y, dtype=float)
    observables = _observables_of(loss_data)
    out = {}
    for m, key, layer, base_key in _LAYERS:
        if not getattr(mode, f"fit_{m}", False):
            continue
        out[m] = _rows(Y, loss_data, key, layer, base_key, normalise=True, plans=plans)
        o = observables.by_layer.get(layer)
        if o is not None and o.has_scale_offset:
            out[m] = (_scale_offset(out[m][0], o, loss_data, key, layer, params),) + tuple(out[m][1:])
    return out


def _scale_offset(pred, o, loss_data, key, layer, params):
    """scale · pred + offset of one modality's rows (``[[observables]] scale / offset``; see ``predict_observables``).

    Raises:
        ValueError: ``params`` is None or lacks a group.
    """
    if params is None:
        raise ValueError(f"the {layer} observable has scale / offset parameters ({o.scale or '-'}, {o.offset or '-'}); "
                         "its prediction needs the parameters (predict_observables(..., params=unpack_params(...)))")
    p = np.asarray(loss_data[f"p_{key}"], dtype=np.int64)
    s = np.asarray(loss_data["s_pho"], dtype=np.int64) if layer == "phospho" else np.zeros_like(p)
    site_of = np.asarray(loss_data.get("site_offset", np.zeros(0)), dtype=np.int64)

    per_of = loss_data.get("observable_groups") or {}

    def per_row(gid):
        if gid not in params:
            raise ValueError(f"the {layer} observable's {gid!r} is not among the parameters {sorted(params)}")
        v = np.atleast_1d(np.asarray(params[gid], dtype=float))
        per = per_of.get(gid, "global" if v.size == 1 else None)
        if per == "global":
            return np.full(p.size, float(v[0]))
        if per == "protein":
            return v[p]
        if per == "site":  # the global site order (Index.offset_s)
            return v[site_of[p] + s]
        raise ValueError(f"the {layer} observable's {gid!r}: unknown per {per!r}")

    out = np.asarray(pred, dtype=float)
    if o.scale:
        out = per_row(o.scale) * out
    if o.offset:
        out = out + per_row(o.offset)
    return out


def _weighted_mse(pred, obs, w) -> float:
    return float(np.sum(w * (pred - obs) ** 2) / max(float(np.sum(w)), 1.0))


def linear_fc_mse(preds, weights) -> tuple[float, dict]:
    """Σ_m λ_m MSE_m (backend.multimodal_loss_from_trajectory)."""
    total, br = 0.0, {}
    for m, (pred, obs, w) in preds.items():
        loss = _weighted_mse(pred, obs, w)
        lam = weights.get("protein", 1.0) if m == "protein" else (
            weights.get("mrna", weights.get("rna", 1.0)) if m == "mrna" else weights.get("phospho", 1.0))
        total += float(lam) * loss
        br[m] = loss
    return total, br


def log_fc_gaussian(preds, rows, sigma, floor=None) -> tuple[float, dict]:
    """−log likelihood of the ln fold changes with σ_m given (backend._log_fc_gaussian); predictions floored at
    ``floor`` (the run's fc_floor; default ``FC_FLOOR``)."""
    from phoskintime.networkmodel.data.baselines import FC_FLOOR

    FC_FLOOR = FC_FLOOR if floor is None else float(floor)  # noqa: N806 (the name of the formula)
    total, br = 0.0, {}
    for m, r in rows.items():
        if m not in preds or r["n"] == 0:
            continue
        pred = preds[m][0][np.asarray(r["index"], dtype=np.int64)]
        resid = np.asarray(r["z"], float) - np.log(np.maximum(pred, FC_FLOOR))
        rss = float(np.sum(np.asarray(r["w"], float) * resid ** 2))
        n = float(r["n"])
        sig = float(sigma[m])
        nll = n * math.log(sig) + rss / (2.0 * sig * sig) + 0.5 * n * LOG2PI - 0.5 * r["sum_log_w"]
        total += nll
        br[m], br[f"sigma_{m}"], br[f"rss_{m}"], br[f"n_{m}"] = nll, sig, rss, n
    return total, br


def likelihood_nll(preds, rows, sigma, layers, floor=None) -> tuple[float, dict]:
    """−log likelihood of observation model "likelihood": each layer's PEtab noise model (``fit.noise``), σ_m given,
    without the transformations' Jacobians (constants). Normal on log is ``log_fc_gaussian``'s formula, bit for bit.

    Args:
        preds (dict): {modality: (pred, obs, w)} (``predict_observables``).
        rows (dict): The likelihood rows (``backend.likelihood_rows`` with the layers' noise).
        sigma (dict): σ_m per modality (the standard deviation or the Laplace scale of the transformed observable).
        layers (dict): {modality: fit.noise.LayerNoise}.
        floor (float | None): The run's fc_floor (default ``FC_FLOOR``).

    Returns:
        tuple: (total, breakdown): per modality its term, ``sigma_<m>``, ``n_<m>`` and ``rss_<m>`` (normal) or
        ``sad_<m>`` (laplace, Σ √w |r|).
    """
    from phoskintime.networkmodel.data.baselines import FC_FLOOR
    from phoskintime.networkmodel.fit.noise import DEFAULT_NOISE, nll_rows

    floor = FC_FLOOR if floor is None else float(floor)
    total, br = 0.0, {}
    for m, r in rows.items():
        if m not in preds or r["n"] == 0:
            continue
        noise = layers.get(m, DEFAULT_NOISE)
        pred = preds[m][0][np.asarray(r["index"], dtype=np.int64)]
        resid = np.asarray(r["z"], float) - noise.transform_model(pred, floor)
        sig = float(sigma[m])
        nll, stat = nll_rows(resid, r["w"], sig, noise, r["sum_log_w"])
        total += nll
        br[m], br[f"sigma_{m}"], br[f"n_{m}"] = nll, sig, float(r["n"])
        br[f"rss_{m}" if noise.distribution == "normal" else f"sad_{m}"] = stat
    return total, br


def _in_coordinates(method):
    """Run an Objective method in its problem's per-parameter coordinates (``Objective.coords``), so that a problem
    built later in the same process (another mechanism file, other coordinates) does not change this one."""
    import functools

    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self.P.using_coordinates(self.coords):
            return method(self, *args, **kwargs)

    return wrapped


class Objective:
    """PhosKinTime's objective of a ``phoskintime.networkmodel.fit.problem.Problem`` without JAX (see the module docstring)."""

    def __init__(self, problem, *, prior_off: bool = False):
        from phoskintime.networkmodel.model import parameterisation as P
        from phoskintime.networkmodel.model.backend import likelihood_rows
        from phoskintime.networkmodel.run import config as _run_config

        rc = _run_config.of(problem)  # the problem's own settings (issue #115)
        ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL = rc.ODE_ABS_TOL, rc.ODE_MAX_STEPS, rc.ODE_REL_TOL

        self.p = problem
        self.P = P
        #: the problem's per-parameter coordinates (Problem.coordinates; an older caller's object without them: those in
        #: effect now); every public method converts with them (``_in_coordinates``)
        self.coords = problem.coordinates if hasattr(problem, "coordinates") else P.get_coordinates()
        self.sys = problem.sys
        self.prior_off = bool(prior_off)
        #: Optional hook run between the parameter update and the solve, inside ``System.hold()`` -- how a
        #: condition's declared perturbations reach the model (phoskintime.networkmodel.data.conditions, issue #82).
        #: None (the default) changes nothing: a single-condition objective never calls it.
        self.param_hook = None
        self.ic_policy = str(getattr(self.sys, "ic_policy", "data"))
        if self.ic_policy not in ("data", "steady_state_all", "per_layer"):
            raise ValueError("initial_condition_policy must be 'per_layer', 'data' or 'steady_state_all', got "
                             f"{self.ic_policy!r}")
        prior = problem.prior
        if prior is not None and getattr(prior, "n_hyper", 0) and prior.mode != "penalty":
            raise NotImplementedError("pooling fixed_tau is defined in mode 'penalty' only")
        self.prior = None if prior_off or prior is None or not prior.active else prior
        self.obs_model = str(getattr(self.sys, "observation_model", "linear_fc_mse"))
        from phoskintime.networkmodel.model.backend import OBSERVATION_MODELS
        from phoskintime.networkmodel.fit.noise import NOISE_SIGMA_MODES

        if self.obs_model not in OBSERVATION_MODELS:
            raise ValueError(f"observation_model must be one of {OBSERVATION_MODELS}, got {self.obs_model!r}")
        # V13: the data term and the prior term must have the same units (nats or the legacy objective units)
        from phoskintime.networkmodel.fit.noise import is_likelihood

        self.is_likelihood = is_likelihood(self.obs_model)
        if self.prior is not None and self.is_likelihood and self.prior.mode == "penalty":
            raise ValueError(f"observation_model {self.obs_model!r} (nats) cannot be combined with a priors file in "
                             "mode 'penalty' (objective units): use mode 'likelihood' (priors_likelihood.toml) or "
                             "'none'.")
        if self.prior is not None and self.obs_model == "linear_fc_mse" and self.prior.mode == "likelihood":
            raise ValueError("observation_model 'linear_fc_mse' (objective units) cannot be combined with a priors file "
                             "in mode 'likelihood' (nats): use observation_model 'log_fc_gaussian' with it, or a priors "
                             "file in mode 'penalty' (priors_lognormal.toml) or 'none' with linear_fc_mse (V13).")
        if self.is_likelihood:
            noise_sigma = str(getattr(self.sys, "noise_sigma", "estimated"))
            if noise_sigma not in NOISE_SIGMA_MODES:
                raise ValueError(f"noise_sigma must be one of {NOISE_SIGMA_MODES}, got {noise_sigma!r}")
        lam = problem.lambdas
        self.weights = {"protein": lam.get("protein", 1.0), "rna": lam.get("rna", 1.0),
                        "phospho": lam.get("phospho", 1.0)}
        #: {modality: fit.noise.LayerNoise} of observation model "likelihood" (None: log_fc_gaussian / linear)
        self.layers = None
        if self.obs_model == "likelihood":
            nz = getattr(problem, "noise", None)
            self.layers = dict(getattr(nz, "layers", None) or {}) or \
                (problem.layer_noise() if hasattr(problem, "layer_noise") else {})
        self.rows = likelihood_rows(problem.loss_data, problem.data_mode, self.weights, noise=self.layers) \
            if self.is_likelihood else None
        # θ's layout: a Problem's ``layout``; an object of an older caller may still name it ``slices``
        layout = problem.layout if hasattr(problem, "layout") else problem.slices
        self.n_model = max(int(sl.stop) for sl in layout.values())
        # the interface of the JAX objective object (GlobalODEScalarObjective) that the PEtab export and the profiles
        # read
        self.layout, self.loss_data, self.data_mode = layout, problem.loss_data, problem.data_mode
        self.slices = self.layout  # the former name (internal readers of an Objective)
        self.time_grid = np.asarray(problem.solver_times, float)
        self.lambdas = dict(problem.lambdas)
        self.tol = {"rtol": float(ODE_REL_TOL), "atol": float(ODE_ABS_TOL), "max_steps": int(ODE_MAX_STEPS)}
        #: the structure of the data rows (state positions, masks, references, normalisation), computed at the first
        #: evaluation and reused at every later one (KNOWN_ISSUES V60); computed again when the loss data's structure
        #: changes (``RowPlan.current``)
        self.row_plans = RowPlans()

    @_in_coordinates
    def observable_params(self, theta):
        """The physical parameters at raw ``theta`` when an observable has a scale or offset (``predict_observables``),
        else None."""
        obs = _observables_of(self.p.loss_data)
        if not obs.scale_offset_groups:
            return None
        from phoskintime.networkmodel.model.params import unpack_params

        return unpack_params(np.asarray(theta, dtype=float)[: self.n_model], self.layout)

    @_in_coordinates
    def trajectory(self, theta):
        """(solver times, the SBML trajectory on them) at raw ``theta``. Under initial_condition_policy
        "steady_state_all" it starts at the accepted rest point under the drive held at the first solver time (as the
        JAX objective), and the trajectory is all NaN when there is none."""
        from phoskintime.common.initial_conditions import STEADY_STATE_TOL
        from phoskintime.networkmodel.model.params import unpack_params
        from phoskintime.networkmodel.sim.simulate_sbml import simulate, steady_state

        theta = np.asarray(theta, dtype=float)
        # the update and everything that reads it are one critical section: `update` writes the parameters into
        # the System in place, so a second thread updating between here and `simulate` would have this one
        # integrate its parameters instead, with nothing raised (`System.hold`)
        with self.sys.hold():
            self.sys.update(**unpack_params(theta[: self.n_model], self.layout))
            if self.param_hook is not None:  # issue #82: this condition's known parameter changes
                self.param_hook()
            y0 = None
            if self.ic_policy == "steady_state_all":
                tol = getattr(self.sys, "steady_state_tol", None)
                y0 = steady_state(self.sys, t0=float(self.time_grid[0]), guess=self.sys.data_y0(),
                                  tol=STEADY_STATE_TOL if tol is None else float(tol))
                if y0 is None:
                    return self.time_grid, np.full((self.time_grid.size, self.sys.idx.state_dim), np.nan)
            else:
                y0 = self.sys.data_y0()
            return self.time_grid, simulate(self.sys, self.time_grid, y0=y0, **self.tol)

    @_in_coordinates
    def terms(self, theta) -> dict:
        """objective, data_term, prior_term and the breakdown at raw ``theta``."""
        theta = np.asarray(theta, dtype=float)
        _, Y = self.trajectory(theta)
        preds = predict_observables(Y, self.p.loss_data, self.p.data_mode, params=self.observable_params(theta),
                                    plans=self.row_plans)
        sig = None
        if self.rows is None:
            data, br = linear_fc_mse(preds, self.weights)
        else:
            noise = self.p.noise
            if str(getattr(self.sys, "noise_sigma", "estimated")) == "estimated":
                sig = np.asarray(self.P.to_physical_np(theta[np.asarray(noise.index)], index=noise.index), float)
                sigma = {m: sig[k] for k, m in enumerate(noise.modalities)}
            else:
                sigma = dict(getattr(self.sys, "noise_delta", {}) or {})
            if self.layers is None:  # log_fc_gaussian, unchanged
                data, br = log_fc_gaussian(preds, self.rows, sigma, _floor_of(self.p.loss_data))
            else:
                data, br = likelihood_nll(preds, self.rows, sigma, self.layers, _floor_of(self.p.loss_data))
            for m, (pred, obs, w) in preds.items():
                br[f"mse_{m}"] = _weighted_mse(pred, obs, w)
        prior_term = self.prior_terms(theta, br, sig)
        total = data + prior_term
        return {"objective": total, "data_term": data, "prior_term": prior_term, "breakdown": br}

    @_in_coordinates
    def prior_terms(self, theta, br: dict | None = None, sig=None) -> float:
        """The prior term at raw ``theta``: the parameters' prior and, with an estimated σ, its prior.

        Split out of ``terms`` unchanged, so that an objective over several conditions can add it once instead of
        once per condition (phoskintime.networkmodel.data.conditions, issue #82). ``terms`` passes the σ it already read
        from θ; called on its own, σ is read here the same way.

        Args:
            theta (array-like): Raw θ.
            br (dict | None): Breakdown to fill ("prior", "noise_prior").
            sig (np.ndarray | None): The physical σ_m, when the caller already has them.

        Returns:
            float: The prior term (0.0 without a prior and without an estimated σ).
        """
        theta = np.asarray(theta, dtype=float)
        br = {} if br is None else br
        if sig is None and self.rows is not None and \
                str(getattr(self.sys, "noise_sigma", "estimated")) == "estimated":
            sig = np.asarray(self.P.to_physical_np(theta[np.asarray(self.p.noise.index)], index=self.p.noise.index),
                             float)
        prior_term = 0.0
        if self.prior is not None:
            rates = np.asarray(self.P.to_physical_np(theta[: self.n_model]), float)
            if self.prior.mode == "penalty":
                r = np.asarray(self.prior.residuals(rates), float)
                ss = float(np.sum(r * r))
                if self.prior.n_hyper:  # pooling fixed_tau: the pooled term at the fitted exp(mu) (tail of θ)
                    hyper = np.asarray(self.P.to_physical_np(theta[self.n_model:self.n_model + self.prior.n_hyper],
                                                             index=slice(self.n_model, None)), float)
                    ss += float(self.prior._pooled(rates, hyper))
                n = self.prior.n
                prior_term = self.prior.strength * (ss / n if self.prior.aggregation == "mean" else ss)
            else:
                prior_term = float(self.prior.neg_log_density(rates, strength=self.prior.strength))
            br["prior"] = prior_term
        if sig is not None and not self.prior_off:
            noise_term = float(self.p.noise.neg_log_prior(sig))
            br["noise_prior"] = noise_term
            prior_term += noise_term
            br["prior"] = prior_term
        return prior_term

    def _objective_raw(self, theta):
        """(objective, breakdown) at raw ``theta`` (the JAX objective object's form)."""
        r = self.terms(theta)
        return r["objective"], r["breakdown"]

    @_in_coordinates
    def residual_table(self, theta) -> dict:
        """Per-row residuals of the data term at raw ``theta``: {modality: DataFrame(series, time_index, obs, pred,
        residual, in_likelihood)} (``GlobalODEScalarObjective.residual_table`` on the SBML trajectory)."""
        import pandas as pd

        from phoskintime.networkmodel.model.backend import OBS_KEYS, likelihood_rows

        FC_FLOOR = _floor_of(self.loss_data)  # noqa: N806 (the run's fc_floor)
        _, Y = self.trajectory(theta)
        preds = predict_observables(Y, self.loss_data, self.data_mode, params=self.observable_params(theta),
                                    plans=self.row_plans)
        rows = likelihood_rows(self.loss_data, self.data_mode, self.weights, noise=self.layers)
        log_model = self.obs_model == "log_fc_gaussian"
        out = {}
        for m, (pred, obs, _w) in preds.items():
            key = OBS_KEYS[m]
            p = np.asarray(self.loss_data[f"p_{key}"])
            series = [f"{int(a)}|{int(b)}" for a, b in zip(p, self.loss_data["s_pho"])] if m == "phospho" else \
                [str(int(a)) for a in p]
            kinds = self.loss_data.get("pattern_pho") if m == "phospho" else None
            if kinds is not None:  # a row with a State is a series of its own: its pattern's number
                series = [x if int(k) < 0 else f"{x}|{int(k)}" for x, k in zip(series, kinds)]
            keep = np.zeros(pred.size, bool)
            if m in rows:
                keep[rows[m]["index"]] = True
            with np.errstate(divide="ignore", invalid="ignore"):
                if self.layers is not None:  # "likelihood": the layer's transformation, z − ẑ
                    from phoskintime.networkmodel.fit.noise import DEFAULT_NOISE

                    nz = self.layers.get(m, DEFAULT_NOISE)
                    res = nz.transform(obs) - nz.transform_model(pred, FC_FLOOR)
                else:
                    res = (np.log(obs) - np.log(np.maximum(pred, FC_FLOOR))) if log_model else (pred - obs)
            out[m] = pd.DataFrame({"series": series, "time_index": np.asarray(self.loss_data[f"t_{key}"], int),
                                   "obs": obs, "pred": pred, "residual": res, "in_likelihood": keep})
        return out

    @_in_coordinates
    def value(self, theta) -> float:
        """The objective at raw ``theta``."""
        return float(self.terms(theta)["objective"])
