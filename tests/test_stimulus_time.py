"""stimulus_time (#112, owner decision 2026-12-23): data without a t = 0 sample start at the stimulus, from the steady
state, with every data drive 1 there (fold changes against a control).

- the setting heads every time grid, adds no observation, and needs observable_reference = control;
- the TF data drives get the knot (stimulus_time, 1);
- a study without a t = 0 column and with stimulus_time = 0 predicts what the same study with a typed t = 0 column
  of 1 predicts, within solver tolerance, and its first sample can differ from 1;
- study check warns when the data start after 0 and no stimulus time is set.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from phoskintime.config_loader import stimulus_grids, stimulus_time_of
from phoskintime.networkmodel.data.tf_orphans import drive_knots

CONTROL = {"observable_reference": "control"}


@pytest.mark.parametrize("raw", ["", None, "  "])
def test_without_a_stimulus_time_the_grids_are_unchanged(raw):
    assert stimulus_time_of({"stimulus_time": raw, **CONTROL}) is None
    grids = (np.array([5.0, 60.0]), np.array([30.0]))
    assert all(a is b for a, b in zip(stimulus_grids(None, *grids), grids))


def test_the_stimulus_time_heads_every_grid_that_starts_later():
    prot, rna, pho, empty = stimulus_grids(0.0, np.array([5.0, 60.0]), np.array([30.0, 60.0]), np.array([0.0, 5.0]),
                                           np.zeros(0))
    assert prot.tolist() == [0.0, 5.0, 60.0] and rna.tolist() == [0.0, 30.0, 60.0]  # layers may start apart
    assert pho.tolist() == [0.0, 5.0] and empty.size == 0  # already there; nothing to head


@pytest.mark.parametrize("cfg, match", [
    ({"stimulus_time": 0}, "observable_reference"),
    ({"stimulus_time": "soon", **CONTROL}, "a time"),
    ({"stimulus_time": -5, **CONTROL}, ">= 0"),
])
def test_a_stimulus_time_is_refused_where_it_has_no_meaning(cfg, match):
    with pytest.raises(ValueError, match=match):
        stimulus_time_of(cfg)


def test_a_stimulus_after_the_first_sample_is_refused():
    with pytest.raises(ValueError, match="after the first measured time"):
        stimulus_grids(10.0, np.array([5.0, 60.0]))


def test_the_tf_data_drives_are_1_at_the_stimulus():
    series = {"T": pd.Series([1.4, 1.2], index=[5.0, 60.0]), "U": pd.Series([1.0, 0.8], index=[0.0, 60.0])}
    grid, values = drive_knots(series, 0.0)
    assert grid.tolist() == [0.0, 5.0, 60.0]
    assert values["T"][0] == 1.0 and values["T"][1] == pytest.approx(1.4)
    assert values["U"].tolist() == pytest.approx([1.0, 1.0 - 0.2 * 5 / 60, 0.8])  # its own t = 0 value is kept
    assert drive_knots(series)[0].tolist() == [0.0, 5.0, 60.0] and drive_knots(series)[1]["T"][0] == 1.4  # held


def _study(root, name, *, drop0: bool, stimulus):
    from tests.study_synthetic import write_study

    r = write_study(root / name)
    if drop0:
        book = pd.ExcelFile(r / "data.xlsx")
        sheets = {k: pd.read_excel(book, sheet_name=k) for k in book.sheet_names}
        with pd.ExcelWriter(r / "data.xlsx") as xw:
            for k, v in sheets.items():
                (v if k == "meta" else v.drop(columns=[c for c in v.columns if str(c) in ("0", "0.0")])).to_excel(
                    xw, sheet_name=k, index=False)
    text = (r / "config.toml").read_text(encoding="utf-8")
    for key, value in (("observable_reference", '"control"'), ("scaling_method", '"none"'),
                       ("initial_condition_policy", '"steady_state_all"')):
        text, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text, count=1)
        assert n == 1, key
    if stimulus is not None:
        text = text.replace("\n[networkmodel]\n", f"\n[networkmodel]\nstimulus_time = {stimulus}\n", 1)
    (r / "config.toml").write_text(text, encoding="utf-8")
    return r


def test_no_t0_column_with_a_stimulus_time_predicts_as_a_typed_t0_column(tmp_path):
    from phoskintime import study
    from phoskintime.networkmodel.run import api

    probs = {}
    for name, drop0, stim in (("typed", False, None), ("stimulus", True, 0)):
        chk = study.check(_study(tmp_path, name, drop0=drop0, stimulus=stim), work_dir=tmp_path / f"{name}_w")
        assert chk["ok"], chk["validation"]["errors"]
        assert not [w for w in chk["validation"]["warnings"] if "no sample at time 0" in w]
        probs[name] = api.problem(chk["run_config"], [], work_dir=tmp_path / f"{name}_p")
    typed, stim = probs["typed"], probs["stimulus"]
    assert list(typed.parameter_names) == list(stim.parameter_names)
    theta = np.asarray(typed.theta_start, float)
    np.testing.assert_allclose(np.asarray(stim.theta_start, float), theta, rtol=1e-12)
    a, b = typed.numpy_objective().residual_table(theta), stim.numpy_objective().residual_table(theta)
    for layer in a:
        ta, tb = typed.solver_times[a[layer]["time_index"]], stim.solver_times[b[layer]["time_index"]]
        assert tb.min() > 0  # no observation at the stimulus time
        rows = a[layer][ta > 0].reset_index(drop=True)
        assert len(rows) == len(b[layer])
        np.testing.assert_allclose(b[layer]["pred"], rows["pred"], rtol=1e-6, atol=1e-9)
        first = b[layer]["pred"][tb == tb.min()]
        assert np.abs(first - 1).max() > 1e-6, layer  # the first sample is an observation, not the reference


def test_study_check_warns_when_the_data_start_after_0(tmp_path):
    from phoskintime import study

    chk = study.check(_study(tmp_path, "late", drop0=True, stimulus=None), work_dir=tmp_path / "w")
    warned = [w for w in chk["validation"]["warnings"] if "no sample at time 0" in w]
    assert warned and "stimulus_time" in warned[0] and "protein 0.5" in warned[0]
