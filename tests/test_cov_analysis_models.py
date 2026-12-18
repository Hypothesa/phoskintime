"""phoskintime.networkmodel.model.models: the numba right-hand-side kernels against independent reference implementations.

Compiled functions are not traced by coverage, so every kernel is evaluated both compiled and as Python
(``.py_func``); both must equal the reference written here from the docstrings. Under ``NUMBA_DISABLE_JIT=1`` --
how the coverage task measures -- ``@njit`` returns the plain function, which has no ``.py_func``; ``_py`` then
gives the function itself, so the test checks the one implementation there is.
"""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.model import models as M


def _py(fn):
    """The Python body of a numba function: ``.py_func`` when compiled, the function itself when not."""
    return getattr(fn, "py_func", fn)


def synth(A, scale, u_raw):
    u = u_raw / (1 + abs(u_raw))
    return A * (1 + scale * u / (1 + u + 1e-6)) if u >= 0 else A / (1 + scale * abs(u))


class Net:
    def __init__(self, n_sites, combinatorial=False, seed=0):
        rng = np.random.default_rng(seed)
        self.n_sites = np.asarray(n_sites, np.int32)
        N, S = len(n_sites), int(sum(n_sites))
        self.n_states = np.asarray([1 << n if combinatorial else 1 + n for n in n_sites], np.int32)
        self.offset_y = np.concatenate([[0], np.cumsum(1 + self.n_states)[:-1]]).astype(np.int32)
        self.offset_s = np.concatenate([[0], np.cumsum(self.n_sites)[:-1]]).astype(np.int32)
        self.A, self.B, self.C, self.D, self.E = (rng.uniform(0.1, 2.0, N) for _ in range(5))
        self.Dp = rng.uniform(0.1, 1.0, S)
        self.S = rng.uniform(0.1, 3.0, S)
        self.u = np.linspace(-2.0, 2.0, N)
        self.scale = 1.7
        self.y = rng.uniform(0.1, 2.0, int(np.sum(1 + self.n_states)))

    def args(self, **kw):
        p = {"A": self.A, "B": self.B, "C": self.C, "D": self.D, "Dp": self.Dp, "E": self.E, **kw}
        return p["A"], p["B"], p["C"], p["D"], p["Dp"], p["E"], self.scale, self.u, self.S

    def call(self, fn, **kw):
        dy = np.zeros_like(self.y)
        extra = (self.n_states,) if "combinatorial" in getattr(fn, "__name__", "") else ()
        fn(self.y, dy, *self.args(**kw), self.offset_y, self.offset_s, self.n_sites, *extra)
        return dy


def reference(net, kind):
    dy = np.zeros_like(net.y)
    for i in range(len(net.n_sites)):
        o, s0, ns = net.offset_y[i], net.offset_s[i], net.n_sites[i]
        R, P = net.y[o], net.y[o + 1]
        p = net.y[o + 2:o + 2 + ns]
        S, Dp = net.S[s0:s0 + ns], net.Dp[s0:s0 + ns]
        A, B, C, D, E = (x[i] for x in (net.A, net.B, net.C, net.D, net.E))
        dy[o] = synth(A, net.scale, net.u[i]) - B * R
        loss = E + Dp + D
        if kind == "distributive":
            dy[o + 1] = C * R - (D + S.sum()) * P + E * p.sum()
            dy[o + 2:o + 2 + ns] = S * P - loss * p
        elif kind == "saturating":
            f = S * P / (1 + P)
            dy[o + 1] = C * R / (1 + R) - D * P - f.sum() + E * p.sum()
            dy[o + 2:o + 2 + ns] = f - loss * p
        else:  # sequential chain P0 <-> P1 <-> ... <-> Pn
            chain = np.concatenate([[P], p])
            d = np.zeros(ns + 1)
            d[0] = C * R - D * P
            d[1:] = -(Dp + D) * p
            for j in range(ns):
                flux = S[j] * chain[j] - E * chain[j + 1]
                d[j] -= flux
                d[j + 1] += flux
            dy[o + 1:o + 2 + ns] = d
    return dy


@pytest.mark.parametrize("u", [-3.0, -0.2, 0.0, 0.4, 50.0])
def test_synthesis_rate(u):
    for fn in (M.calculate_synthesis_rate, _py(M.calculate_synthesis_rate)):
        assert fn(2.0, 1.5, u) == pytest.approx(synth(2.0, 1.5, u), rel=1e-12)
    assert (_py(M.calculate_synthesis_rate)(2.0, 1.5, u) >= 2.0) == (u >= 0)


@pytest.mark.parametrize("kind, kernel", [("distributive", M.distributive_rhs), ("sequential", M.sequential_rhs),
                                          ("saturating", M.saturating_rhs)])
@pytest.mark.parametrize("sites", [(0, 1, 2, 4), (3, 0, 1)])
def test_kernels_match_the_reference(kind, kernel, sites):
    net = Net(sites, seed=len(sites))
    want = reference(net, kind)
    assert np.allclose(net.call(kernel), want, rtol=1e-10, atol=1e-12)
    assert np.allclose(net.call(_py(kernel)), want, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("kernel", [M.distributive_rhs, M.sequential_rhs, M.saturating_rhs])
def test_without_losses_phosphorylation_conserves_protein(kernel):
    net = Net((0, 1, 3), seed=4)
    z = np.zeros(3)
    dy = net.call(_py(kernel), C=z, D=z, Dp=np.zeros(4))
    for i in range(3):
        block = dy[net.offset_y[i] + 1: net.offset_y[i] + 1 + net.n_states[i]]
        assert block.sum() == pytest.approx(0.0, abs=1e-12)


def combinatorial_reference(net):
    dy = np.zeros_like(net.y)
    for i in range(len(net.n_sites)):
        o, s0, ns = net.offset_y[i], net.offset_s[i], int(net.n_sites[i])
        R = net.y[o]
        P = net.y[o + 1:o + 1 + net.n_states[i]]
        dy[o] = synth(net.A[i], net.scale, net.u[i]) - net.B[i] * R
        d = np.zeros(len(P))
        d[0] += net.C[i] * R
        for m in range(len(P)):
            bits = [j for j in range(ns) if m >> j & 1]
            d[m] -= (net.D[i] + sum(net.Dp[s0 + j] for j in bits)) * P[m]
            for j in range(ns):
                other = m ^ (1 << j)
                rate = net.E[i] if m >> j & 1 else net.S[s0 + j]
                d[m] -= rate * P[m]
                d[other] += rate * P[m]
        dy[o + 1:o + 1 + len(P)] = d
    return dy


@pytest.mark.parametrize("sites", [(0, 1, 2), (3, 0)])
def test_combinatorial_kernel_matches_the_reference(sites):
    net = Net(sites, combinatorial=True, seed=7)
    net.y[net.offset_y[-1] + 1 + net.n_states[-1] - 1] = 0.0  # an empty state is skipped in the dephospho loop
    want = combinatorial_reference(net)
    for fn in (M.combinatorial_rhs, _py(M.combinatorial_rhs)):
        dy = np.zeros_like(net.y)
        fn(net.y, dy, *net.args(), net.offset_y, net.offset_s, net.n_sites, net.n_states)
        assert np.allclose(dy, want, rtol=1e-10, atol=1e-12)


@pytest.mark.xfail(strict=True, reason="combinatorial_rhs adds into dy for proteins with sites (phoskintime/networkmodel/model/models.py"
                                       " 'dy[idx_P0] += Ci * R' and the state loops) although its docstring says the "
                                       "entries are written and the other kernels overwrite them")
def test_combinatorial_kernel_overwrites_a_used_buffer():
    net = Net((2,), combinatorial=True, seed=1)
    dy = np.full_like(net.y, 5.0)
    M.combinatorial_rhs(net.y, dy, *net.args(), net.offset_y, net.offset_s, net.n_sites, net.n_states)
    assert np.allclose(dy, combinatorial_reference(net))


def test_bit_index():
    for j in range(8):
        assert _py(M._bit_index_from_lsb)(1 << j) == j == M._bit_index_from_lsb(1 << j)


@pytest.mark.parametrize("ns", [0, 1, 3, 5])
def test_random_transitions_are_the_hypercube_edges(ns):
    edges = list(M.iter_random_transitions_for_sites(ns))
    assert len(edges) == M.count_random_transitions_for_sites(ns) == (ns * 2 ** (ns - 1) if ns else 0)
    assert len(set(edges)) == len(edges)
    for frm, to, j in edges:
        assert not frm >> j & 1 and to == frm | 1 << j
    assert edges == sorted(edges, key=lambda e: (e[0], e[2]))


def test_dense_transition_arrays_respect_the_threshold():
    idx = type("I", (), {"N": 4, "n_sites": np.array([2, 5, 0, 1])})()
    frm, to, site, off, n, dense = M.build_random_transitions(idx, dense_threshold_sites=4)
    assert list(dense) == [True, False, True, True]
    assert list(n) == [4, 80, 0, 1] and list(off) == [0, 4, 4, 4]
    assert len(frm) == 5 and list(zip(frm[off[3]:], to[off[3]:], site[off[3]:])) == [(0, 1, 0)]
    assert frm.dtype == np.int32
