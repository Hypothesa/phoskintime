"""The form table (model.form_table, V51 steps 1-3): the shipped sets are tables with v0.7.1's forms, ids, moves and
initial state, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.exchange.sbml import sid
from phoskintime.networkmodel.model.form_table import FormTableError, initial_amounts, preset_table
from phoskintime.networkmodel.model.forms import Forms


def _v071_with_site(sets, n, s):
    if sets == "subsets":
        return [m for m in range(1 << n) if m & (1 << s)]
    if sets == "prefixes":
        return [1 + k for k in range(s, n)]
    return [1 + s]


def _v071_assign(sets, P_tot, site_mass, eps, gene=None):
    """v0.7.1's Forms.assign (model.forms before V51), into a protein block of its own."""
    from phoskintime.networkmodel.model.initial_conditions import sequential_states_from_occupancy

    n = len(site_mass)
    y0 = np.zeros(1 + ((1 << n) if sets == "subsets" else 1 + n))
    st = 0
    site_mass = np.asarray(site_mass, dtype=np.float64)
    pho_sum = site_mass.sum()
    if sets == "subsets":
        y0[st + 1] = max(P_tot - pho_sum, eps)
        for j, mass in enumerate(site_mass):
            if mass > 0:
                y0[st + 1 + (1 << j)] = max(mass, eps)
    elif sets == "prefixes" and len(site_mass):
        states = sequential_states_from_occupancy(site_mass, gene=gene)
        y0[st + 1] = max(P_tot - float(states.sum()), eps)
        for j, mass in enumerate(states):
            y0[st + 2 + j] = max(mass, eps)
    else:
        y0[st + 1] = max(P_tot - pho_sum, eps)
        for j, mass in enumerate(site_mass):
            y0[st + 2 + j] = max(mass, eps)
    return y0[1:]


@pytest.mark.parametrize("sets", ["singletons", "prefixes", "subsets"])
def test_preset_tables_are_v071(sets):
    forms = Forms.of(sets)
    for n in range(0, 8):
        sites = [f"S{10 + k}" for k in range(n)]
        t = forms.table("G1", sites)
        assert t.n_forms == ((1 << n) if sets == "subsets" else 1 + n) == forms.n_forms(n)
        for s in range(n):
            assert t.with_site(s) == _v071_with_site(sets, n, s) == forms.forms_with_site(n, s)
        if sets == "subsets":
            assert t.ids(sid) == [sid("M", "G1", m) for m in range(1 << n)]
        else:
            assert t.ids(sid) == [sid("P", "G1")] + [sid("X", "G1", s) for s in sites]
        assert all(g.order == {"singletons": "exclusive", "prefixes": "sequential",
                               "subsets": "combinatorial"}[sets] for g in t.groups)


def test_preset_moves():
    t = preset_table("subsets", "G", ["a", "b", "c"])
    mv = t.moves_from(5)  # 0b101: a, c modified
    assert [(m.site, m.kind, m.to) for m in mv] == [(0, "demodify", 4), (1, "modify", 7), (2, "demodify", 1)]
    seq = preset_table("prefixes", "G", ["a", "b", "c"])
    assert [(seq.forward_move(j).frm, seq.forward_move(j).to) for j in range(3)] == [(0, 1), (1, 2), (2, 3)]
    single = preset_table("singletons", "G", ["a", "b", "c"])
    assert [(single.forward_move(j).frm, single.forward_move(j).to) for j in range(3)] == [(0, 1), (0, 2), (0, 3)]


@pytest.mark.parametrize("sets", ["singletons", "prefixes", "subsets"])
def test_initial_rules_are_v071_bit_for_bit(sets):
    rng = np.random.default_rng(7)
    forms = Forms.of(sets)
    for n in range(0, 7):
        for trial in range(20):
            mass = rng.uniform(0, 0.1, n) * (rng.uniform(size=n) > 0.3)
            P_tot = float(rng.uniform(0.2, 3.0))
            new = initial_amounts(forms.table("", [str(k) for k in range(n)]), P_tot, mass, eps=1e-9, gene="G")
            old = _v071_assign(sets, P_tot, mass, 1e-9, gene="G")
            assert new.tobytes() == old.tobytes(), (sets, n, trial)
            y0 = np.zeros(1 + new.size)
            forms.assign(y0, 0, P_tot, mass, eps=1e-9, gene="G")
            assert y0[1:].tobytes() == old.tobytes()


@pytest.mark.parametrize("sets", ["singletons", "prefixes"])
@pytest.mark.parametrize("n", [63, 64, 116])
def test_a_protein_with_64_or_more_sites_has_its_forms(sets, n):
    """#111: site j's bit is 2^j, past int64 from 64 sites on; the codes are then Python integers, the forms, ids,
    moves and initial state those of fewer sites."""
    sites = [f"S{k}" for k in range(n)]
    t = preset_table(sets, "G1", sites)
    assert t.codes.dtype == (np.int64 if n < 64 else object)
    assert t.n_forms == 1 + n and t.ids(sid) == [sid("P", "G1")] + [sid("X", "G1", s) for s in sites]
    assert [t.position(int(c)) for c in t.codes] == list(range(1 + n))
    for s in (0, n // 2, n - 1):
        assert t.with_site(s) == _v071_with_site(sets, n, s)
        assert t.forward_move(s).to == 1 + s
    mass = np.full(n, 0.001)
    y0 = initial_amounts(t, 1.0, mass, eps=1e-9, gene="G1")
    assert y0.tobytes() == _v071_assign(sets, 1.0, mass, 1e-9, gene="G1").tobytes()


def test_subsets_of_63_or_more_sites_are_refused_by_name():
    with pytest.raises(FormTableError, match="protein G1: 63 sites"):
        preset_table("subsets", "G1", [f"S{k}" for k in range(63)])
