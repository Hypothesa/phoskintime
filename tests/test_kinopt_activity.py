"""The kinopt_activity input (T1's root kinases, owner decision 2026-12-19): KinOpt's β-weighted mean of a kinase's
protein and own-site fold changes as its drive knots."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model.inputs import InputError, parse_inputs
from phoskintime.networkmodel.model.network import KinaseDataError, KinaseInput

GRID = np.array([0.0, 5.0, 10.0])


def _inp(**extra):
    return parse_inputs([{"id": "kinase_drive", "kind": "kinopt_activity", **extra}], "test")["kinase_drive"]


def _frames():
    prot = pd.DataFrame({"protein": ["R"] * 3 + ["M"] * 3, "time": [*GRID, *GRID], "fc": [1, 2, 3, 1, 1, 1]})
    # R's own sites: S_1 on the protein grid, T_2 at other times (PCHIP onto the grid, held outside)
    sites = pd.DataFrame({"protein": ["R"] * 5, "psite": ["S_1"] * 3 + ["T_2"] * 2,
                          "time": [0.0, 5.0, 10.0, 0.0, 20.0], "fc": [1.0, 4.0, 2.0, 1.0, 3.0]})
    return prot, sites


def test_a_root_kinase_is_the_beta_weighted_mean_of_its_series():
    prot, sites = _frames()
    kin = KinaseInput(["M", "R"], prot, grid=GRID, inputs=_inp(), sites=sites, kinase_beta={"R": -0.4, "M": 1.0},
                      site_beta={("R", "S_1"): 1.2, ("R", "T_2"): 0.2}, proteins=["M"])
    t2 = np.interp(GRID, [0.0, 20.0], [1.0, 3.0])  # two points: PCHIP is the line
    want = (-0.4 * np.array([1, 2, 3]) + 1.2 * np.array([1, 4, 2]) + 0.2 * t2) / (-0.4 + 1.2 + 0.2)
    assert np.allclose(kin.Kmat[1], want, rtol=1e-12)
    assert np.array_equal(kin.Kmat[0], [1, 1, 1])  # M is a protein of the model: its protein data
    assert kin.kinopt_activity == {"R": {"protein": -0.4, "sites": {"S_1": 1.2, "T_2": 0.2}}}


def test_the_kinases_key_selects_the_weighted_kinases():
    prot, sites = _frames()
    kin = KinaseInput(["M", "R"], prot, grid=GRID, inputs=_inp(kinases=["M"]), sites=sites,
                      kinase_beta={"R": 1.0}, site_beta={("R", "S_1"): 1.0}, proteins=[])
    assert kin.kinopt_activity == {}  # M has no site β: its protein data (logged)
    assert np.array_equal(kin.Kmat[1], [1, 2, 3])  # R is not covered: its protein data


def test_without_site_beta_a_kinase_reads_its_protein_data(caplog):
    prot, sites = _frames()
    log = logging.getLogger("test_kinopt_activity")
    with caplog.at_level(logging.WARNING, logger="test_kinopt_activity"):
        kin = KinaseInput(["M", "R"], prot, grid=GRID, inputs=_inp(), sites=sites, kinase_beta={"R": 1.0},
                          site_beta={("Q", "S_9"): 1.0}, proteins=[], log=log)
    assert np.array_equal(kin.Kmat, [[1, 1, 1], [1, 2, 3]])
    assert "no site β" in caplog.text


def test_site_data_alone_drive_a_kinase_without_protein_data():
    _, sites = _frames()
    empty = pd.DataFrame(columns=["protein", "time", "fc"])
    kin = KinaseInput(["R"], empty, grid=GRID, inputs=_inp(), sites=sites, kinase_beta={"R": 0.5},
                      site_beta={("R", "S_1"): 0.5}, proteins=[])
    assert np.allclose(kin.Kmat[0], [1.0, 4.0, 2.0])
    assert kin.kinopt_activity["R"]["protein"] is None


def test_errors():
    prot, sites = _frames()
    with pytest.raises(KinaseDataError, match="needs KinOpt"):
        KinaseInput(["R"], prot, grid=GRID, inputs=_inp(), sites=sites, kinase_beta={}, site_beta={}, proteins=[])
    with pytest.raises(KinaseDataError, match="sum to"):
        KinaseInput(["R"], prot, grid=GRID, inputs=_inp(), sites=sites, kinase_beta={"R": -1.0},
                    site_beta={("R", "S_1"): 1.0}, proteins=[])
    with pytest.raises(InputError, match="takes no value"):
        _inp(values=[1.0, 2.0])


def test_the_example_run_uses_it(tmp_path):
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.run import api

    text = (M.MODELS_DIR / "examples" / "site_weighted_activity.toml").read_text(encoding="utf-8")
    assert text.count('kind = "kinopt_activity"') == 1  # T1 declares it (root kinases); here for K1 as well
    text = text.replace('kind = "kinopt_activity"', 'kind = "kinopt_activity"\nkinases = ["K1"]')
    path = tmp_path / "t1_activity.toml"
    path.write_text(text.replace('name = "site_weighted_activity"', 'name = "t1_activity"', 1), encoding="utf-8")
    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(path)], work_dir=tmp_path / "w")
    kin = prob.sys.kin
    # the example workbook: K1 -0.4 (protein row) and 1.4 (its site T_3); both series are in the example data
    assert kin.kinopt_activity == {"K1": {"protein": -0.4, "sites": {"T_3": 1.4}}}
    assert np.isfinite(prob.value(np.asarray(prob.theta_start, float)))


def test_t1_drives_its_root_kinases_by_it(tmp_path):
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(M.MODELS_DIR / "examples" / "site_weighted_activity.toml")],
                       work_dir=tmp_path / "w")
    assert prob.sys.mechanism.inputs["kinase_drive"].kind == "kinopt_activity"
    # K2, the example's root kinase, has no site β in the workbook: its protein data (logged); K1 is modelled
    assert prob.sys.kin.kinopt_activity == {}
