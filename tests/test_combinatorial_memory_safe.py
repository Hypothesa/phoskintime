import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.sim.trajectory import combinatorial_site_signals_streaming


@pytest.mark.parametrize("n_sites", [2, 3, 4])
def test_streaming_bit_extraction_matches_dense(n_sites):
    rng = np.random.default_rng(123 + n_sites)
    states = rng.normal(size=(5, 1 << n_sites))
    m = np.arange(1 << n_sites, dtype=np.uint32)[:, None]
    j = np.arange(n_sites, dtype=np.uint32)[None, :]
    bits = ((m >> j) & 1).astype(np.float64)
    expected = states @ bits
    actual = combinatorial_site_signals_streaming(states, n_sites)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_tiny_combinatorial_smoke_signals():
    states = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 5.0, 7.0]])
    signals = combinatorial_site_signals_streaming(states, 2)
    expected = np.array([[6.0, 7.0], [10.0, 12.0]])
    np.testing.assert_allclose(signals, expected, rtol=0.0, atol=1e-12)


def test_memory_guard_message(monkeypatch):
    import phoskintime.networkmodel.model.network as network

    from phoskintime.networkmodel.model.forms import Forms

    monkeypatch.setattr(network, "COMBINATORIAL_MAX_STATES_PER_PROTEIN", 4)
    interactions = pd.DataFrame(
        {"protein": ["P", "P", "P"], "psite": ["S1", "S2", "S3"], "kinase": ["K", "K", "K"]}
    )
    with pytest.raises(MemoryError, match="MODEL=2 scales"):
        network.Index(interactions, forms=Forms.of("subsets"))
