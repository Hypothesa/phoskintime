"""#85: the phosphosite that drives a data-driven TF, chosen by the user (``tf_data_drive_site``).

Under ``tf_data_drive_measurement = "phospho"`` a TF of the TF network that is not a protein with phosphosites in the
kinase network is driven by its own phospho data: the mean over its measured sites, or the one site the study's
config.toml names (``[networkmodel.tf_data_drive_site] TF = "S_1"``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.data.tf_orphans import apply_orphan_policy, condition_drive
from phoskintime.networkmodel.run import options as O

TIMES = [0.0, 10.0, 30.0]


def _frames():
    kin = pd.DataFrame({"protein": ["A"], "psite": ["S_1"], "kinase": ["K1"], "alpha": [1.0]})
    tf = pd.DataFrame({"tf": ["T", "T"], "target": ["A", "K1"]})
    prot = pd.DataFrame({"protein": ["A"] * 3, "time": TIMES, "fc": [1.0, 1.2, 1.1]})
    rna = pd.DataFrame({"protein": ["A"] * 3 + ["T"] * 3, "time": TIMES * 2, "fc": [1.0, 0.9, 0.8, 1.0, 1.1, 1.3]})
    pho = pd.DataFrame({"protein": ["T"] * 6, "psite": ["S_5"] * 3 + ["Y_9"] * 3, "time": TIMES * 2,
                        "fc": [1.0, 2.0, 4.0, 1.0, 1.0, 1.0]})
    return tf, kin, prot, pho, rna


def _drive(**kw):
    tf, kin, prot, pho, rna = _frames()
    return apply_orphan_policy(tf, kin, prot, pho, rna, measurement="phospho", **kw)


def test_without_a_choice_the_drive_is_the_mean_over_the_sites():
    _, info = _drive()
    assert info["driven"]["T"] == {"measurement": "phospho", "psites": ["S_5", "Y_9"]}
    assert np.allclose(info["drive_values"]["T"], [1.0, 1.5, 2.5])


def test_the_chosen_site_drives_the_tf_and_is_recorded():
    _, info = _drive(sites={"T": "S_5"})
    assert info["driven"]["T"] == {"measurement": "phospho", "psites": ["S_5"], "site": "S_5"}
    assert np.allclose(info["drive_values"]["T"], [1.0, 2.0, 4.0])
    _, other = _drive(sites={"T": "Y_9"})
    assert np.allclose(other["drive_values"]["T"], [1.0, 1.0, 1.0])


def test_a_site_without_data_is_refused_with_the_tfs_sites():
    with pytest.raises(ValueError, match=r"T has no phospho data for 'S_7'; its measured sites are \['S_5', 'Y_9'\]"):
        _drive(sites={"T": "S_7"})


def test_a_named_tf_without_phospho_data_is_refused():
    tf, kin, prot, pho, rna = _frames()
    with pytest.raises(ValueError, match=r"T has no phospho data for 'S_5'; its measured sites are \[\]"):
        apply_orphan_policy(tf, kin, prot, pho.iloc[0:0], rna, measurement="phospho", sites={"T": "S_5"})


def test_a_tf_that_is_not_driven_is_refused():
    with pytest.raises(ValueError, match="A is not a TF driven by its own data"):
        _drive(sites={"A": "S_1"})


def test_a_choice_needs_the_phospho_measurement():
    tf, kin, prot, pho, rna = _frames()
    with pytest.raises(ValueError, match='needs tf_data_drive_measurement = "phospho"'):
        apply_orphan_policy(tf, kin, prot, pho, rna, measurement="mrna", sites={"T": "S_5"})


def test_each_condition_is_driven_by_the_chosen_site():
    _, info = _drive(sites={"T": "S_5"})
    _, _, _, pho, _ = _frames()
    cond = pho.assign(fc=pho["fc"] * 2.0)
    out = condition_drive(info, {"phospho": cond}, condition="c2")
    assert np.allclose(out["drive_values"]["T"], [2.0, 4.0, 8.0])
    with pytest.raises(ValueError, match="no phospho data for its chosen site 'S_5'"):
        condition_drive(info, {"phospho": cond[cond["psite"] == "Y_9"]}, condition="c2")


@pytest.mark.parametrize(("value", "want"), [
    ({}, {}), ("", {}), ({"SMAD3": " S_423 "}, {"SMAD3": "S_423"}),
    ("SMAD3:S_423, JUN:S_63", {"SMAD3": "S_423", "JUN": "S_63"}),
])
def test_the_option_reads_a_table_or_the_command_line(value, want):
    opt = next(o for o in O.OPTIONS if o.key == "tf_data_drive_site")
    assert O.coerce(opt, value) == want


@pytest.mark.parametrize("value", ["SMAD3", "SMAD3:S_1,SMAD3:S_2", {"SMAD3": 1}, ["SMAD3"]])
def test_a_bad_option_value_is_refused(value):
    opt = next(o for o in O.OPTIONS if o.key == "tf_data_drive_site")
    with pytest.raises(O.OptionError, match="tf_data_drive_site"):
        O.coerce(opt, value)


def test_the_config_table_reaches_the_run_options():
    opts = O.parse_config({"tf_data_drive_measurement": "phospho", "tf_data_drive_site": {"SMAD3": "S_423"}})
    assert opts["tf_data_drive_site"] == {"SMAD3": "S_423"}
    assert O.parse_config({})["tf_data_drive_site"] == {}


def test_the_command_line_flag(tmp_path):
    import argparse

    parser = argparse.ArgumentParser()
    O.add_arguments(parser, {})
    args = parser.parse_args(["--tf-data-drive-site", "SMAD3:S_423"])
    assert O.effective(args)["tf_data_drive_site"] == {"SMAD3": "S_423"}
