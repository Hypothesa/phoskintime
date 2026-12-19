"""The MS input's State column (V51 step 6): a row with a State is fitted against the forms of its pattern; an empty
State is the site's marginal, as before (model.observables, data.io, data.cache, fit.objective_np)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.data.baselines import FC_FLOOR
from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
from phoskintime.networkmodel.fit.objective_np import linear_fc_mse, predict_observables
from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.network import Index
from phoskintime.networkmodel.model.observables import ObservablesError, row_pattern

MODE = SimpleNamespace(fit_phospho=True, fit_protein=False, fit_mrna=False)
GRID = np.array([0.0, 5.0, 10.0, 30.0])


def _ms(tmp_path, rows, state=True):
    cols = ["GeneID", "Psite", *(["State"] if state else []), "x1", "x2", "x3"]
    path = tmp_path / "ms.csv"
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def test_read_ms_keeps_the_state_of_a_row(tmp_path):
    from phoskintime.networkmodel.data.io import read_ms

    path = _ms(tmp_path, [["H3", "", "", 1, 2, 3], ["H3", "K_4", "", 1, 1.5, 2], ["H3", "K_4", "me2", 2, 3, 5]])
    prot, pho = read_ms(path, time_points=[0, 5, 10], scaling_method="fc_start")
    assert list(pho.columns) == ["protein", "psite", "time", "fc", "state"]
    assert sorted(set(pho["state"])) == ["", "me2"]
    me2 = pho[pho["state"] == "me2"].sort_values("time")["fc"].to_numpy()
    assert me2 == pytest.approx([1.0, 1.5, 2.5])  # its own series: scaled by its own first value
    assert len(prot) == 3


def test_an_empty_state_column_is_dropped(tmp_path):
    from phoskintime.networkmodel.data.io import read_ms

    with_col = read_ms(_ms(tmp_path, [["A", "S_1", "", 1, 2, 3]]), time_points=[0, 5, 10], scaling_method="fc_start")
    without = read_ms(_ms(tmp_path, [["A", "S_1", 1, 2, 3]], state=False), time_points=[0, 5, 10],
                      scaling_method="fc_start")
    pd.testing.assert_frame_equal(with_col[1], without[1])
    assert "state" not in with_col[1].columns


@pytest.mark.parametrize("rows, match", [([["A", "", "me2", 1, 2, 3]], "no Psite"),
                                          ([["A", "S_1", "me 2", 1, 2, 3]], "not a pattern")])
def test_read_ms_refuses_a_bad_state(tmp_path, rows, match):
    from phoskintime.networkmodel.data.io import InputError, read_ms

    with pytest.raises(InputError, match=match):
        read_ms(_ms(tmp_path, rows), time_points=[0, 5, 10], scaling_method="fc_start")


def test_row_patterns():
    sites = ["S_15", "T_18", "K_4"]
    assert row_pattern("me2", sites, 2) == ((2, ("me2",)),)
    assert row_pattern("K_4:me2", sites, 0) == ((2, ("me2",)),)
    assert row_pattern("S_15:modified+T_18:modified", sites, 0) == ((0, ("modified",)), (1, ("modified",)))
    with pytest.raises(ObservablesError, match="no site 'Y_1'"):
        row_pattern("Y_1:p", sites, 0)


def _fold(v, b):
    return max(v, FC_FLOOR) / max(b, FC_FLOOR)


def _hand_mse(pred, obs, w):
    return float(np.sum(w * (pred - obs) ** 2) / max(float(np.sum(w)), 1.0))


def test_the_objective_of_state_rows_equals_a_hand_computation():
    mech = M.load(M.MODELS_DIR / "examples" / "methylation_chain.toml")
    kin = pd.DataFrame({"protein": ["H3", "H3"], "psite": ["K_4", "K_9"], "kinase": ["KMT", "KMT"]})
    idx = Index(kin, forms=mech.forms)
    assert idx.state_dim == 1 + 16  # H3: R and its 16 forms (KMT is a kinase only)
    h3 = idx.p2i["H3"]
    off, table = int(idx.offset_y[h3]), idx.table(h3)
    rows = [("H3", "K_4", t, fc, st) for t, fc, st in
            [(0.0, 1.0, ""), (10.0, 1.7, ""), (30.0, 2.2, ""), (0.0, 1.0, "me2"), (10.0, 1.4, "me2"),
             (30.0, 0.8, "K_9:me3"), (10.0, 1.1, "K_4:me1+K_9:modified")]]
    df_pho = pd.DataFrame(rows, columns=["protein", "psite", "time", "fc", "state"])
    ld = prepare_fast_loss_data(idx, None, None, df_pho, GRID)
    ld["pho_base_idx"] = 0
    assert list(ld["pattern_pho"]) == [-1, -1, -1, 0, 0, 1, 2]
    rng = np.random.default_rng(3)
    Y = rng.uniform(0.05, 1.0, size=(GRID.size, idx.state_dim))
    pred, obs, w = predict_observables(Y, ld, MODE)["phospho"]

    def total(t, keep):
        return sum(Y[t, off + 1 + k] for k in range(table.n_forms) if keep(table.digits(k)))

    tix = {0.0: 0, 10.0: 2, 30.0: 3}
    rules = [lambda d: d[0] != 0] * 3 + [lambda d: d[0] == 2] * 2 + [lambda d: d[1] == 3] + \
        [lambda d: d[0] == 1 and d[1] != 0]
    hand = np.array([_fold(total(tix[t], keep), total(0, keep)) for (_, _, t, _, _), keep in zip(rows, rules)])
    assert pred == pytest.approx(hand, rel=1e-14)
    total_loss, _ = linear_fc_mse({"phospho": (pred, obs, w)}, {"phospho": 1.0})
    assert total_loss == pytest.approx(_hand_mse(hand, df_pho["fc"].to_numpy(), np.ones(len(rows))), rel=1e-13)


def test_a_preset_reads_a_multi_site_state():
    """subsets: ``S_1:modified+S_2:modified`` is the doubly modified form; the marginal rows keep v0.7.1's
    multiply-and-sum."""
    mech = M.builtin(2)
    kin = pd.DataFrame({"protein": ["A", "A"], "psite": ["S_1", "S_2"], "kinase": ["K", "K"]})
    idx = Index(kin, forms=mech.forms)
    a = idx.p2i["A"]
    off = int(idx.offset_y[a])
    df = pd.DataFrame([("A", "S_1", 10.0, 1.3, ""), ("A", "S_1", 10.0, 1.6, "S_1:modified+S_2:modified")],
                      columns=["protein", "psite", "time", "fc", "state"])
    ld = prepare_fast_loss_data(idx, None, None, df, GRID)
    ld["pho_base_idx"] = 0
    Y = np.random.default_rng(1).uniform(0.1, 1.0, size=(GRID.size, idx.state_dim))
    pred = predict_observables(Y, ld, MODE)["phospho"][0]
    marg = lambda t: Y[t, off + 2] + Y[t, off + 4]  # noqa: E731 (masks 1, 3 carry S_1)
    assert pred[0] == pytest.approx(_fold(marg(2), marg(0)), rel=1e-14)
    assert pred[1] == pytest.approx(_fold(Y[2, off + 4], Y[0, off + 4]), rel=1e-14)


def test_without_state_rows_the_loss_data_are_v071s():
    mech = M.builtin(0)
    kin = pd.DataFrame({"protein": ["A", "A"], "psite": ["S_1", "S_2"], "kinase": ["K", "K"]})
    idx = Index(kin, forms=mech.forms)
    df = pd.DataFrame([("A", "S_1", 10.0, 1.3)], columns=["protein", "psite", "time", "fc"])
    ld = prepare_fast_loss_data(idx, None, None, df, GRID)
    assert ld["pattern_pho"] is None and ld["pho_patterns"] == [] and ld["form_tables"] is None


def _pattern_file(tmp_path, base, value):
    text = base.read_text(encoding="utf-8")
    assert 'value = "sum(forms_with_site)"' in text
    path = tmp_path / f"{base.stem}_pattern.toml"
    path.write_text(text.replace('value = "sum(forms_with_site)"', f'value = "{value}"', 1), encoding="utf-8")
    return path


@pytest.mark.parametrize("family", [0, 2])
def test_the_modified_pattern_is_the_forms_with_site_alias(tmp_path, family):
    """``sum(forms where site == modified)`` on a shipped family reads the same forms as ``sum(forms_with_site)``:
    the predictions are bit-identical."""
    from phoskintime.networkmodel.model.observables import Observables

    base = M.MODELS_DIR / f"{[k for k, v in M.MODEL_CODES.items() if v == family][0]}.toml"
    mech = M.load(_pattern_file(tmp_path, base, "sum(forms where site == modified)"))
    shipped = M.builtin(family)
    kin = pd.DataFrame({"protein": ["A", "A", "A"], "psite": ["S_1", "S_2", "T_5"], "kinase": ["K", "K", "K"]})
    df = pd.DataFrame([("A", s, t, 1.0 + t / 30) for s in ("S_1", "T_5") for t in GRID],
                      columns=["protein", "psite", "time", "fc"])
    out = []
    for m in (shipped, mech):
        idx = Index(kin, forms=m.forms)
        idx.observables = Observables.of(m)
        ld = prepare_fast_loss_data(idx, None, None, df, GRID)
        ld["pho_base_idx"] = 0
        Y = np.random.default_rng(5).uniform(0.1, 1.0, size=(GRID.size, idx.state_dim))
        out.append(predict_observables(Y, ld, MODE)["phospho"][0])
    assert np.array_equal(out[0], out[1])


def test_a_pattern_names_a_state_of_the_file(tmp_path):
    base = M.MODELS_DIR / "examples" / "methylation_chain.toml"
    assert M.load(_pattern_file(tmp_path, base, "sum(forms where site == me3)")).observables
    with pytest.raises(M.MechanismError, match="names the state 'me9'"):
        M.load(_pattern_file(tmp_path, base, "sum(forms where site == me9)"))
    with pytest.raises(M.MechanismError, match="names the state 'me2'"):
        M.load(_pattern_file(tmp_path, M.MODELS_DIR / "distributive.toml", "sum(forms where site == me2)"))


def test_a_pattern_observable_reads_the_forms_of_its_state(tmp_path):
    from phoskintime.networkmodel.model.observables import Observables

    mech = M.load(_pattern_file(tmp_path, M.MODELS_DIR / "examples" / "methylation_chain.toml",
                                "sum(forms where site == me3)"))
    kin = pd.DataFrame({"protein": ["H3", "H3"], "psite": ["K_4", "K_9"], "kinase": ["KMT", "KMT"]})
    idx = Index(kin, forms=mech.forms)
    idx.observables = Observables.of(mech)
    off, table = int(idx.offset_y[0]), idx.table(0)
    df = pd.DataFrame([("H3", "K_9", t, 1.0) for t in GRID], columns=["protein", "psite", "time", "fc"])
    ld = prepare_fast_loss_data(idx, None, None, df, GRID)
    ld["pho_base_idx"] = 0
    Y = np.random.default_rng(9).uniform(0.1, 1.0, size=(GRID.size, idx.state_dim))
    pred = predict_observables(Y, ld, MODE)["phospho"][0]
    me3 = lambda t: sum(Y[t, off + 1 + k] for k in range(table.n_forms) if table.digits(k)[1] == 3)  # noqa: E731
    assert pred == pytest.approx([_fold(me3(t), me3(0)) for t in range(GRID.size)], rel=1e-14)
