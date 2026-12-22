"""N31 (DECISIONS_N31 4): tf_orphan_policy = data_drive, the only policy since v0.7.0 (proxy, state and drop were
removed, owner decision 2026-12-02), one shared implementation for the runner and the rebuild. N32 (DECISIONS_WEIGHTS 3): weight smoothing, λ in [0, 1], default 0.

Without JAX (PHASE_FINAL_ADD6): the data-drive check reads the TF input of the run's SBML model (roadrunner,
phoskintime.networkmodel.sim.simulate_sbml) instead of the removed JAX right-hand side's P_vec."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KIN = pd.DataFrame({"protein": ["ABL2", "ABL2", "MAPK3"], "psite": ["Y_439", "S_620", "T_202"],
                    "kinase": ["ABL2", "CDK1", "MAPK3"], "alpha": [1.0, 0.0, 0.0]})
TF = pd.DataFrame({"tf": ["NKX3-1", "TP53", "TP53", "NR1H3", "ZZZ"],
                   "target": ["ABL2", "ABL2", "MAPK3", "ABL2", "NOWHERE"],
                   "alpha": [0.7, 3e-17, 0.15, 0.26, 1.0]})
TIMES = [4.0, 8.0, 16.0]
RNA = pd.DataFrame([{"protein": p, "time": t, "fc": 1.0 + 0.1 * i} for p in ("ABL2", "MAPK3", "TP53", "NKX3-1")
                    for i, t in enumerate(TIMES)])
EMPTY = pd.DataFrame(columns=["protein", "time", "fc"])
PHO = pd.DataFrame(columns=["protein", "psite", "time", "fc"])


def _apply(policy, **kw):
    from phoskintime.networkmodel.data.tf_orphans import apply_orphan_policy

    return apply_orphan_policy(TF, KIN, EMPTY, PHO, RNA, policy=policy, kin_beta_map={"ABL2": 0.5, "MAPK3": 0.2},
                               tf_beta_map={"TP53": 1.0}, **kw)


def _edges(df):
    return sorted((r.tf, r.target, float(r.alpha)) for r in df.itertuples())


def test_data_drive_uses_the_tfs_own_measurement_and_drops_tfs_without_it(caplog):
    with caplog.at_level(logging.WARNING):
        df, info = _apply("data_drive", measurement="mrna", fallback="drop")
    assert {t for t, _, _ in _edges(df)} == {"NKX3-1", "TP53"}
    assert sorted(info["driven"]) == ["NKX3-1", "TP53"] and info["driven"]["TP53"]["measurement"] == "mrna"
    np.testing.assert_allclose(info["drive_grid"], TIMES)
    np.testing.assert_allclose(info["drive_values"]["TP53"], [1.0, 1.1, 1.2])
    assert "NR1H3" in caplog.text
    df, info = _apply("data_drive", measurement="protein", fallback="drop")  # no TF protein data at all
    assert df.empty and info["driven"] == {}


def test_data_drive_fallback_state_keeps_tfs_without_data_as_their_own_state(caplog):
    """DECISIONS_S6 3b, V29 (round 4): "drop" (default) | "state"; one warning per fallback. "state" only for a TF
    that a TF edge regulates: NR1H3 regulated by TP53 keeps its state; without that edge the run is refused."""
    from phoskintime.networkmodel.data.tf_orphans import apply_orphan_policy

    regulated = pd.concat([TF, pd.DataFrame({"tf": ["TP53"], "target": ["NR1H3"], "alpha": [0.4]})], ignore_index=True)
    prot = pd.DataFrame([{"protein": "NR1H3", "time": t, "fc": 1.0} for t in TIMES])  # in the model, no mRNA

    def _go(tf, **kw):
        return apply_orphan_policy(tf, KIN, prot, PHO, RNA, policy="data_drive", kin_beta_map={},
                                   tf_beta_map={"TP53": 1.0}, measurement="mrna", **kw)

    with caplog.at_level(logging.WARNING):
        df, info = _go(regulated, fallback="state")
    assert {t for t, _, _ in _edges(df)} == {"NKX3-1", "TP53", "NR1H3"}
    assert sorted(info["driven"]) == ["NKX3-1", "TP53"] and info["fallback"] == {"NR1H3": "state"}
    assert sum("NR1H3" in r.message and "fallback" in r.message for r in caplog.records) == 1
    with pytest.raises(ValueError, match=r"NR1H3 has none.*data_drive_fallback = \"drop\""):
        _go(TF, fallback="state")  # nothing regulates NR1H3: its state would be a constant
    zero = regulated.assign(alpha=np.where(regulated["target"] == "NR1H3", 0.0, regulated["alpha"]))
    with pytest.raises(ValueError, match="NR1H3 has none"):  # a zero-weight edge regulates nothing
        _go(zero, fallback="state")
    df, info = _go(TF)  # the default: drop, every edge listed with its reason
    assert info["fallback"] == {"NR1H3": "drop"} and "NR1H3" not in {t for t, _, _ in _edges(df)}
    assert ("NR1H3", "ABL2") in {(a, b) for a, b, _ in info["dropped_edges"]}
    with pytest.raises(ValueError, match="data_drive_fallback"):
        _apply("data_drive", fallback="guess")


def test_unknown_or_removed_policy_and_measurement_raise():
    with pytest.raises(ValueError, match="tf_orphan_policy"):
        _apply("guess")
    for removed in ("proxy", "state", "drop"):  # removed in v0.7.0: a finished proxy run cannot be rebuilt
        with pytest.raises(ValueError, match="removed in v0.7.0"):
            _apply(removed)
    with pytest.raises(ValueError, match="measurement"):
        _apply("data_drive", measurement="x")


def test_index_never_redirects_an_orphan_and_beta_comes_from_the_tf():
    from phoskintime.networkmodel.model.build_matrix import build_tf_matrix
    from phoskintime.networkmodel.model.network import Index

    interactions = pd.DataFrame({"protein": ["A", "A", "K1"], "psite": ["S_1", "T_2", "Y_3"],
                                 "kinase": ["K1", "K2", "K2"]})
    tf = pd.DataFrame({"tf": ["O", "A"], "target": ["K1", "A"], "alpha": [0.5, 1.0]})
    idx = Index(interactions, tf_interactions=tf, kin_beta_map={"K1": 9.0}, tf_beta_map={"O": 1.0})
    assert idx.proxy_map == {} and idx.p2i["O"] != idx.p2i["K1"]
    M = build_tf_matrix(tf, idx, tf_beta_map={"O": -0.4}, kin_beta_map={"O": 9.0}).toarray()
    assert M[idx.p2i["K1"], idx.p2i["O"]] == pytest.approx(-0.2)


def _tf_inputs(sys, model_id, t, y):
    """TFinput of every protein in the System's SBML model at (t, y), and the model."""
    from phoskintime.networkmodel.exchange.sbml import sid
    from phoskintime.networkmodel.sim.simulate_sbml import SbmlModel

    sm = SbmlModel(sys, model_id)
    sm.rates(sys, t, y)  # sets parameters, time and state
    return np.array([sm.rr[sid("TFinput", g)] for g in sys.idx.proteins]), sm


@pytest.mark.parametrize("model_id", [0, 2], ids=["distributive", "combinatorial"])
def test_driven_tf_activity_comes_from_the_data_drive(model_id):
    """The driven TF's activity in the TF input is the PCHIP drive through its data; every other activity (kinase
    drive c_k·K(t) for kinases, total protein otherwise) is unchanged: TFinput = TF @ P_vec / tf_deg."""
    from phoskintime.networkmodel.exchange.sbml import sid
    from phoskintime.networkmodel.model.kinase_drive import KinaseDrive
    from phoskintime.networkmodel.sim.simulate_sbml import PARAM_KEYS
    from tests.small_systems import _make_sys, _random_params

    rng = np.random.default_rng(5)
    sys = _make_sys(model_id, rng)
    idx = sys.idx
    idx.sites = [[f"S{j}" for j in range(int(n))] for n in idx.n_sites]
    idx.proxy_map = {}
    par = _random_params(sys, rng)
    for k in PARAM_KEYS:
        setattr(sys, k, np.atleast_1d(np.asarray(par[k], float)) if k != "tf_scale" else float(par[k]))
    sys.data_y0 = lambda: np.ones(idx.state_dim)
    sys.y0 = sys.data_y0
    y = rng.uniform(0.1, 2.0, idx.state_dim)
    t = 3.0
    Kt = KinaseDrive(sys.kin.grid, sys.kin.Kmat).evaluate(t) * par["c_k"]
    P_vec = np.zeros(idx.N)
    for i, p in enumerate(idx.proteins):
        off = int(idx.offset_y[i])
        if p in idx.k2i:
            P_vec[i] = Kt[idx.k2i[p]]
        elif model_id == 2:
            P_vec[i] = y[off + 1: off + 1 + idx.n_states[i]].sum()
        else:
            P_vec[i] = y[off + 1: off + 2 + idx.n_sites[i]].sum()
    tf = sys.tf_mat.toarray()
    base, _ = _tf_inputs(sys, model_id, t, y)
    np.testing.assert_allclose(base, tf @ P_vec / sys.tf_deg, rtol=1e-12, atol=1e-15)
    driven = [i for i, p in enumerate(idx.proteins) if p not in idx.k2i][:1]
    grid, values = np.array([0.0, 2.0, 8.0]), np.array([[1.0, 2.0, 0.5]])
    sys.tf_drive = SimpleNamespace(protein_index=np.array(driven), names=[idx.proteins[i] for i in driven], grid=grid,
                                   values=values)
    got, sm = _tf_inputs(sys, model_id, t, y)
    i = driven[0]
    drive = float(KinaseDrive(grid, values).evaluate(t)[0])
    assert sm.rr[sid("TFD", idx.proteins[i])] == pytest.approx(drive, rel=1e-12)
    P_vec[i] = drive
    np.testing.assert_allclose(got, tf @ P_vec / sys.tf_deg, rtol=1e-12, atol=1e-15)
    assert np.any(tf[:, i] != 0) and not np.allclose(got, base)  # the drive does reach a target


# ---- N32 weight smoothing -------------------------------------------------------------------------------------

ROWS = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3])
WTS = np.array([1.0, 0.0, 0.0, 0.25, 0.75, 0.0, 0.0, 1.0, -0.5])


def test_smoothing_preserves_row_sums_keeps_zero_edges_and_is_the_identity_at_zero(caplog):
    from phoskintime.networkmodel.data.tf_orphans import smooth_rows

    same, stats = smooth_rows(WTS, ROWS, 0.0, zero_rows="keep", what="W")
    assert same is not WTS and np.array_equal(same, WTS) and stats["zero_before"] == stats["zero_after"] == 4
    with caplog.at_level(logging.WARNING):
        out, stats = smooth_rows(WTS, ROWS, 0.1, zero_rows="keep", what="W")
    np.testing.assert_allclose(out[:3], [0.9 + 0.1 / 3, 0.1 / 3, 0.1 / 3])
    for r in range(3):
        assert out[ROWS == r].sum() == pytest.approx(WTS[ROWS == r].sum())
    assert out.size == WTS.size and stats["zero_after"] == 2 and stats["rows_all_zero"] == 1
    np.testing.assert_array_equal(out[7:], WTS[7:])  # a row with a negative weight is left as it is
    assert stats["rows_negative"] == 1 and "negative" in caplog.text
    uniform, _ = smooth_rows(WTS, ROWS, 1.0, zero_rows="keep", what="W")
    np.testing.assert_allclose(uniform[:3], 1.0 / 3)
    np.testing.assert_allclose(uniform[3:5], 0.5)


def test_all_zero_tf_rows_become_uniform_with_a_warning_when_smoothing_is_on(caplog):
    from phoskintime.networkmodel.data.tf_orphans import smooth_rows

    with caplog.at_level(logging.WARNING):
        out, _ = smooth_rows(WTS, ROWS, 0.3, zero_rows="uniform", what="TF")
    np.testing.assert_allclose(out[5:7], 0.5)
    assert "all weights zero" in caplog.text
    same, _ = smooth_rows(WTS, ROWS, 0.0, zero_rows="uniform", what="TF")
    np.testing.assert_array_equal(same, WTS)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        smooth_rows(WTS, ROWS, 1.5, zero_rows="keep", what="W")


def test_smooth_networks_changes_only_the_weights(caplog):
    """DECISIONS_S6 3d: an all-zero kinase-site row also gets uniform weights when λ_kin > 0 (one warning each)."""
    from phoskintime.networkmodel.data.tf_orphans import smooth_networks

    with caplog.at_level(logging.WARNING):
        kin, tf, record = smooth_networks(KIN, TF.iloc[:4].assign(tf="X"), {"X": 2.0}, lambda_kin=0.5,
                                          lambda_tf=0.0)
    assert list(kin.columns) == list(KIN.columns) and len(kin) == len(KIN)
    assert tf["alpha"].tolist() == TF.iloc[:4]["alpha"].tolist()
    np.testing.assert_allclose(kin["alpha"], [1.0, 1.0, 1.0])  # single-edge rows; the two all-zero rows -> uniform
    assert record["lambda_kin"] == 0.5 and record["kin"]["zero_before"] == 2 and record["kin"]["zero_after"] == 0
    assert sum("all weights zero" in r.message for r in caplog.records) == 2
    same, _, _ = smooth_networks(KIN, None, {}, lambda_kin=0.0)
    assert same is KIN


def test_config_keys():
    import phoskintime.networkmodel.run.config as nm_config
    from phoskintime.config_loader import load_config_toml

    cfg = load_config_toml("configs/config.toml")
    assert (cfg.tf_orphan_policy, cfg.tf_data_drive_measurement, cfg.weight_smoothing_kin,
            cfg.weight_smoothing_tf, cfg.data_drive_fallback) == ("data_drive", "mrna", 0.0, 0.0, "drop")
    assert nm_config.TF_ORPHAN_POLICY == "data_drive"  # default since v0.7.0 (owner decision 2026-12-02)


def test_a_finished_run_rebuilds_with_state_for_an_unregulated_tf(caplog):
    """V29's refusal is a rule for new runs (owner decision 2026-12-22): the rebuild of a run made before it
    (finished_run, from fit.problem.load_problem / load_run_system) keeps the unregulated TF in its own state, with a
    warning, as the run did."""
    from phoskintime.networkmodel.data.tf_orphans import apply_orphan_policy

    prot = pd.DataFrame([{"protein": "NR1H3", "time": t, "fc": 1.0} for t in TIMES])

    def _go(**kw):
        return apply_orphan_policy(TF, KIN, prot, PHO, RNA, policy="data_drive", kin_beta_map={},
                                   tf_beta_map={"TP53": 1.0}, measurement="mrna", fallback="state", **kw)

    with pytest.raises(ValueError, match="NR1H3 has none"):
        _go()
    with caplog.at_level(logging.WARNING):
        df, info = _go(finished_run=True)
    assert info["fallback"] == {"NR1H3": "state"} and "NR1H3" in {t for t, _, _ in _edges(df)}
    assert any("rebuild of a finished run" in r.message and "NR1H3" in r.message for r in caplog.records)
