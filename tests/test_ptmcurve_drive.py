"""T2.2 (#83): the kinase drive from a ptmcurve bundle (``[[inputs]] kind = "ptmcurve"``; CONTRACTS.md §3).

The bundle here is written by the test (format 3: metadata.json, curves.csv, samples.csv with ptmcurve's columns);
no data of a study.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import inputs as I
from phoskintime.networkmodel.model import mechanism as M

TIMES = [0.0, 5.0, 10.0, 30.0, 60.0]
MEAN = {"K1": [10.0, 11.0, 12.0, 11.5, 10.5], "K2": [8.0, 8.0, 9.0, 9.5, 9.0]}  # log2 intensities
SD = 0.1


def _bundle(folder, *, value_type="log2_intensity", fmt=3, ref_time=None, contrasts=None, samples=True,
            conditions=("control",)):
    """``ref_time``: metadata.json statistics.ref_time; ``contrasts``: {site_id: ref_time} written as contrasts.csv."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"package": "ptmcurve", "version": "0.5.1", "format_version": fmt, "grid": TIMES, "ref_time": None,
            "dataset": {"time_unit": "min", "value_type": value_type}}
    if ref_time is not None:
        meta["statistics"] = {"ref_time": ref_time}
    if contrasts is not None:
        pd.DataFrame([{"site_id": k, "condition": c, "ref_time": v} for k, v in contrasts.items()
                      for c in conditions]).to_csv(folder / "contrasts.csv", index=False)
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    rows, srows = [], []
    for cond in conditions:
        for k, m in MEAN.items():
            for t, v in zip(TIMES, m):
                rows.append({"site_id": f"P_{k}", "condition": cond, "time": t, "mean": v, "sd": SD,
                             "velocity_mean": 0.0, "velocity_sd": 0.0, "interpolated": "false",
                             "extrapolated": "false"})
                for s in range(3):
                    srows.append({"site_id": f"P_{k}", "condition": cond, "sample": s, "time": t,
                                  "value": v + 0.05 * (s - 1)})
    pd.DataFrame(rows).to_csv(folder / "curves.csv", index=False)
    if samples:
        pd.DataFrame(srows).to_csv(folder / "samples.csv", index=False)
    return folder


def _entry(**kw):
    return {"id": "kinase_drive", "kind": "ptmcurve", "bundle": "curves", "series": {"K1": "P_K1", "K2": "P_K2"}, **kw}


def _parse(tmp_path, **kw):
    return I.parse_inputs([_entry(**kw)], "test", base=tmp_path)["kinase_drive"]


def test_the_mean_curve_as_fold_changes_at_the_curve_grid(tmp_path):
    _bundle(tmp_path / "curves")
    inp = _parse(tmp_path)
    assert inp.kind == "ptmcurve" and inp.grid == tuple(TIMES)
    for k, m in MEAN.items():  # log2 intensity: 2^(v - v(ref)), ref the curve's first time
        assert np.allclose(inp.values_of(k), np.exp2(np.asarray(m) - m[0]))
    assert inp.covers("K1") and not inp.covers("K3")
    o = inp.origin
    assert (o["package"], o["version"], o["format_version"], o["curve"]) == ("ptmcurve", "0.5.1", 3, "mean")
    assert set(o["sha256"]) == {"metadata.json", "curves.csv"} and o["noise_mode"] == "default"
    band = o["band"]["by_kinase"]["K1"]
    assert np.allclose(band["lower"], np.exp2(np.asarray(MEAN["K1"]) - I.Z_BAND * SD - MEAN["K1"][0]))
    assert all(lo < m < hi for lo, m, hi in zip(band["lower"], band["mean"], band["upper"]))


def test_a_draw_reads_that_sample(tmp_path):
    _bundle(tmp_path / "curves")
    inp = _parse(tmp_path, draw=2)
    assert inp.origin["curve"] == "sample 2" and "samples.csv" in inp.origin["sha256"]
    # sample 2 = mean + 0.05 (log2): a fold change of its own value at the reference, 1 there as the data's
    assert np.allclose(inp.values_of("K2"), np.exp2(np.asarray(MEAN["K2"]) - MEAN["K2"][0]))
    assert inp.values_of("K2")[0] == pytest.approx(1.0)


def test_the_bundles_reference_time_and_value_types(tmp_path):
    _bundle(tmp_path / "curves", ref_time=10.0)  # statistics.ref_time
    inp = _parse(tmp_path)
    assert np.allclose(inp.values_of("K1"), np.exp2(np.asarray(MEAN["K1"]) - MEAN["K1"][2]))
    assert inp.origin["reference_time"] == {"by_kinase": {"K1": 10.0, "K2": 10.0},
                                            "from": "metadata.json statistics.ref_time"}
    _bundle(tmp_path / "per", contrasts={"P_K1": 5.0, "P_K2": 30.0})  # contrasts.csv, per series
    inp = I.parse_inputs([_entry(bundle="per")], "test", base=tmp_path)["kinase_drive"]
    assert np.allclose(inp.values_of("K1"), np.exp2(np.asarray(MEAN["K1"]) - MEAN["K1"][1]))
    assert np.allclose(inp.values_of("K2"), np.exp2(np.asarray(MEAN["K2"]) - MEAN["K2"][3]))
    _bundle(tmp_path / "late", contrasts={"P_K1": 120.0, "P_K2": 0.0})
    with pytest.raises(I.InputError, match="outside its curve"):
        I.parse_inputs([_entry(bundle="late")], "test", base=tmp_path)
    _bundle(tmp_path / "fc", value_type="log2_fc")
    inp = I.parse_inputs([_entry(bundle="fc")], "test", base=tmp_path)["kinase_drive"]
    assert np.allclose(inp.values_of("K1"), np.exp2(MEAN["K1"]))


@pytest.mark.parametrize(("kw", "setup", "match"), [
    ({}, {"fmt": 2}, "format_version 2"),
    ({"draw": 0}, {"samples": False}, "smooth --samples N"),
    ({"draw": 7}, {}, "no sample 7"),
    ({"series": {"K1": "P_X"}}, {}, "no curve for K1"),
    ({}, {"conditions": ("control", "tgfb")}, "name one with condition"),
    ({"condition": "other"}, {}, "condition 'other' is not in the bundle"),
    ({}, {"value_type": "linear_fc"}, None),  # positive: accepted
    ({"draw": -1}, {}, "draw must be"),
    ({"kinases": ["K1"]}, {}, "no kinases"),
    ({"knots": [0, 1]}, {}, "takes no value, grid, knots or values"),
])
def test_what_is_refused(tmp_path, kw, setup, match):
    _bundle(tmp_path / "curves", **setup)
    if match is None:
        assert _parse(tmp_path, **kw).values_of("K1")[0] == MEAN["K1"][0]
        return
    with pytest.raises(I.InputError, match=match):
        _parse(tmp_path, **kw)


def test_ptmcurve_keys_need_the_kind():
    with pytest.raises(I.InputError, match="are for kind 'ptmcurve'"):
        I.parse_inputs([{"id": "kinase_drive", "kind": "pchip", "knots": [0, 1], "values": [1, 1], "draw": 1}], "t")


def test_a_missing_bundle_is_refused(tmp_path):
    with pytest.raises(I.InputError, match="metadata.json not found"):
        _parse(tmp_path)


def _file(tmp_path) -> "Path":  # noqa: F821
    text = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    path = tmp_path / "with_curves.toml"
    path.write_text(text + '''
[[inputs]]
id = "kinase_drive"
kind = "ptmcurve"
bundle = "curves"
series = { K1 = "P_K1", K2 = "P_K2" }
source = "ptmcurve"
''', encoding="utf-8")
    return path


def test_the_model_is_driven_by_the_curves(tmp_path):
    from tests.test_unfitted import VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    _bundle(tmp_path / "curves")
    mech = M.load(_file(tmp_path))
    inp = mech.inputs["kinase_drive"]
    kin, tf = _example_edges()
    model = U.build(mech, kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    import roadrunner

    rr = roadrunner.RoadRunner(str(model.write(tmp_path / "out")))
    for t in (0.0, 7.5, 30.0, 45.0):
        rr.reset()
        if t:
            rr.simulate(0.0, t, 3)
        for k in ("K1", "K2"):
            assert rr[f"K_{k}"] == pytest.approx(float(I.levels(inp, k, [t])[0]), rel=1e-9)
    assert I.record(inp)["origin"]["series"] == {"K1": "P_K1", "K2": "P_K2"}


def test_a_run_records_the_curve_as_a_prescribed_input(tmp_path):
    from tests.synthetic_network import run_networkmodel

    _bundle(tmp_path / "curves")
    out, _conf, rc = run_networkmodel(tmp_path / "run", flags=["--mechanism", str(_file(tmp_path))])
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-4000:]
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    rec = meta["kinase_drive_input"]
    assert rec["kind"] == "ptmcurve" and rec["role"] == "input" and rec["observed"] is False
    assert rec["origin"]["curve"] == "mean" and rec["origin"]["band"]["level"] == 0.95
    k = pd.read_csv(out / "network_kinase_inputs.csv", index_col=0)
    assert np.allclose(k.loc["K1"].iloc[0], 1.0)


def test_the_bundles_noise_mode_is_recorded(tmp_path):
    folder = _bundle(tmp_path / "curves")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    meta["noise"] = {"mode": "per_series"}  # ptmcurve smooth --noise per_series: sd includes a per-series factor
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert _parse(tmp_path).origin["noise_mode"] == "per_series"
