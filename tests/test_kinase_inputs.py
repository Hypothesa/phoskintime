"""A kinase without protein data (owner decision V52): an error, unless the mechanism file declares an input for it.

``model.network.KinaseInput`` reads each kinase's protein fold changes; a kinase the mechanism file's
``[[inputs]] kinase_drive`` covers (``kinases = [...]``, a row of a table input, or every kinase) gets the input
instead, and a kinase with neither is refused (``KinaseDataError``) -- v0.7.1 set its drive to 1 with a warning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.inputs import InputError, parse_inputs
from phoskintime.networkmodel.model.network import KinaseDataError, KinaseInput

GRID = np.array([0.0, 5.0, 10.0])
DATA = pd.DataFrame({"protein": ["K1"] * 3, "time": GRID, "fc": [1.0, 2.0, 1.5]})


def _input(**entry):
    return parse_inputs([{"id": "kinase_drive", **entry}], "x")["kinase_drive"]


def test_a_kinase_without_data_or_input_is_refused():
    with pytest.raises(KinaseDataError, match=r"\['K2'\].*never 1.*\[\[inputs\]\]"):
        KinaseInput(["K1", "K2"], DATA, grid=GRID)


def test_a_kinase_with_data_reads_its_data():
    kin = KinaseInput(["K1"], DATA, grid=GRID)
    np.testing.assert_array_equal(kin.Kmat, [[1.0, 2.0, 1.5]])
    assert kin.prescribed == []


def test_a_declared_input_covers_the_kinase_without_data():
    inp = _input(kind="expr", value="1 + t / 10", grid=[0, 10], kinases=["K2"])
    kin = KinaseInput(["K1", "K2"], DATA, grid=GRID, inputs=inp)
    np.testing.assert_array_equal(kin.Kmat[0], [1.0, 2.0, 1.5])  # K1: its data
    np.testing.assert_allclose(kin.Kmat[1], [1.0, 1.5, 2.0])  # K2: the input
    assert kin.prescribed == ["K2"]


def test_a_table_input_covers_its_rows():
    inp = _input(kind="table", knots=[0, 10], values={"K2": [1, 3]})
    assert inp.covers("K2") and not inp.covers("K1")
    kin = KinaseInput(["K1", "K2"], DATA, grid=GRID, inputs=inp)
    np.testing.assert_allclose(kin.Kmat[1], [1.0, 2.0, 3.0])


def test_an_input_without_kinases_covers_every_kinase():
    inp = _input(kind="expr", value="2", grid=[0, 10])
    kin = KinaseInput(["K1", "K2"], DATA, grid=GRID, inputs=inp)  # K1's data are not read
    np.testing.assert_array_equal(kin.Kmat, 2.0)


def test_bad_kinase_lists_are_errors():
    with pytest.raises(InputError, match="non-empty list"):
        _input(kind="expr", value="1", grid=[0, 1], kinases=[])
    with pytest.raises(InputError, match="no values in the table"):
        _input(kind="table", knots=[0, 1], values={"K1": [1, 1]}, kinases=["K1", "K2"])


def test_validate_inputs_names_the_kinase_and_accepts_a_declared_input(tmp_path):
    """The example project with K2's protein rows removed: under kinase_data_fallback = "error" refused, by default
    (drop, owner decision 2026-12-22) accepted with K2 reported; with an input declared for K2: accepted."""
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    ms = tmp_path / "proj" / "data" / "ms.csv"
    df = pd.read_csv(ms)
    df[~((df["GeneID"] == "K2") & (df["Psite"].isna()))].to_csv(ms, index=False)
    report = api.validate_inputs(conf, ["--kinase-data-fallback", "error"])
    assert not report.ok and any("K2" in e and "[[inputs]]" in e for e in report.errors), report.errors
    report = api.validate_inputs(conf)
    assert report.ok and any("kinase" in w for w in report.warnings), (report.errors, report.warnings)

    mech = tmp_path / "proj" / "mech.toml"
    mech.write_text((M.MODELS_DIR / "distributive.toml").read_text()
                    + '\n[[inputs]]\nid = "kinase_drive"\nkind = "expr"\nvalue = "1 + 0.5 * exp(-0.1 * t)"\n'
                      'grid = [0, 10, 60]\nkinases = ["K2"]\n')
    report = api.validate_inputs(conf, ["--mechanism", str(mech)])
    assert report.ok, report.errors
