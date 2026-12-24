"""TFOpt#31 (owner decision 2026-12-24): a declared drive for TFs without data, ``[[inputs]] tf_drive``.

- The parser: ``per = "tf"``, the kinds expr/table/pchip/ptmcurve, the scope ``tfs``, an activity above 0.
- The regulators: a TF without data that the drive covers keeps its edges and follows the curve, scaled to 1 at the
  run's reference time; a named TF with data, a modelled protein or a name outside the network is refused.
- The model: the SBML species ``TFD_<tf>`` is the input's own formula; the simulated drive is the declared curve.
- The record: metadata ``regulators.declared_drive``, the bundle's prescribed rows.
- The default (no tf_drive) is unchanged: such a TF loses its edges (data_drive_fallback = "drop").
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.data import tf_orphans as O
from phoskintime.networkmodel.model.inputs import InputError, levels, parse_inputs, record, sbml_formula

ROOT = Path(__file__).resolve().parents[1]


def _tf_drive(**entry):
    return parse_inputs([{"id": "tf_drive", **entry}], "test")["tf_drive"]


# ---- the parser ----

def test_the_tf_drive_is_per_tf_with_its_own_scope():
    inp = _tf_drive(kind="pchip", knots=[0, 30, 60], values={"T": [2.0, 3.0, 1.0]})
    assert inp.per == "tf" and inp.covers("T") and not inp.covers("U") and inp.scope is None
    named = _tf_drive(kind="expr", value="1 + t / 60", grid=[0, 60], tfs=["T"])
    assert named.scope == ("T",) and named.covers("T") and not named.covers("U")
    assert _tf_drive(kind="table", knots=[0, 60], values=[1.0, 2.0]).covers("any TF")
    assert record(named)["tfs"] == ["T"] and record(named)["per"] == "tf"


@pytest.mark.parametrize("entry, message", [
    ({"kind": "data"}, "kind must be one of"),
    ({"kind": "kinopt_activity"}, "kind must be one of"),
    ({"kind": "table", "knots": [0, 1], "values": [1.0, 0.0]}, "above 0"),
    ({"kind": "expr", "value": "1 - t / 30", "grid": [0, 60]}, "above 0"),
    ({"kind": "table", "knots": [0, 1], "values": [1.0, 1.0], "kinases": ["T"]}, "tfs, not kinases"),
    ({"kind": "table", "knots": [0, 1], "values": [1.0, 1.0], "gain": "none"}, "gain is for the kinase_drive"),
    ({"kind": "table", "knots": [0, 1], "values": [1.0, 1.0], "per": "kinase"}, "per must be 'tf'"),
    ({"kind": "table", "knots": [0, 1], "values": {"T": [1.0, 1.0]}, "tfs": ["T", "U"]}, "have no values"),
])
def test_a_tf_drive_the_model_cannot_use_is_refused(entry, message):
    with pytest.raises(InputError, match=message):
        _tf_drive(**entry)


def test_tfs_belongs_to_the_tf_drive_only():
    with pytest.raises(InputError, match="tfs is for the tf_drive"):
        parse_inputs([{"id": "kinase_drive", "kind": "table", "knots": [0, 1], "values": [1.0, 1.0], "tfs": ["T"]}],
                     "test")


def test_scaling_divides_the_curve_and_its_sbml_formula_alike():
    inp = _tf_drive(kind="expr", value="2 + exp(-t / 30)", grid=[0, 120]).scaled({"T": 3.0})
    t = np.array([0.0, 15.0, 90.0])
    assert np.allclose(levels(inp, "T", t), (2.0 + np.exp(-t / 30.0)) / 3.0, rtol=0, atol=1e-15)
    assert sbml_formula(inp, "T").endswith(") / 3") and record(inp)["value_at_reference"] == {"T": 3.0}
    tab = _tf_drive(kind="pchip", knots=[0, 30, 60], values=[2.0, 4.0, 3.0]).scaled({"T": 2.0})
    assert np.allclose(levels(tab, "T", [0.0, 30.0, 60.0]), [1.0, 2.0, 1.5], rtol=0, atol=1e-15)


# ---- the regulators ----

def _net(tf_edges, *, rna=(), kin=(("A", "S1", "K"),)):
    """A kinase network, a TF network and mRNA data of the named proteins (times 0, 30, 60)."""
    df_kin = pd.DataFrame(kin, columns=["protein", "psite", "kinase"])
    df_tf = pd.DataFrame(tf_edges, columns=["tf", "target"])
    rows = [{"protein": p, "time": t, "fc": 1.0 + t / 100} for p in rna for t in (0.0, 30.0, 60.0)]
    df_rna = pd.DataFrame(rows, columns=["protein", "time", "fc"])
    empty = pd.DataFrame(columns=["protein", "psite", "time", "fc"])
    return df_tf, df_kin, empty.drop(columns="psite"), empty, df_rna


def _apply(tf_edges, declared, *, rna=("A", "T1"), reference_time=0.0, **kw):
    df_tf, df_kin, df_prot, df_pho, df_rna = _net(tf_edges, rna=rna)
    return O.apply_orphan_policy(df_tf, df_kin, df_prot, df_pho, df_rna, declared=declared,
                                 reference_time=reference_time, **kw)


EDGES = [("T1", "A"), ("T2", "A"), ("T3", "A")]  # T1 has mRNA data; T2 and T3 have none


def test_a_tf_without_data_follows_the_declared_drive_and_keeps_its_edges():
    model, info = _apply(EDGES, _tf_drive(kind="expr", value="2 + t / 60", grid=[0, 60]), reference_time=30.0)
    assert sorted(info["declared"]) == ["T2", "T3"] and sorted(info["driven"]) == ["T1"]
    assert not info["fallback"] and not info["dropped_edges"]
    assert set(model["tf"]) == {"T1", "T2", "T3"}
    assert info["declared"]["T2"]["value_at_reference"] == pytest.approx(2.5)
    assert levels(info["declared_input"], "T2", [30.0])[0] == pytest.approx(1.0, abs=1e-15)
    rec = O.run_record({**info, "smoothing": {}})["declared_drive"]
    assert rec["reference_time"] == 30.0 and sorted(rec["tfs"]) == ["T2", "T3"]
    assert rec["input"]["value"] == "2 + t / 60" and rec["input"]["value_at_reference"]["T3"] == pytest.approx(2.5)


def test_without_a_tf_drive_the_tf_without_data_loses_its_edges():
    model, info = _apply(EDGES, None)
    assert set(model["tf"]) == {"T1"} and sorted(info["fallback"]) == ["T2", "T3"] and not info["declared"]
    assert "declared_drive" not in O.run_record({**info, "smoothing": {}})


def test_a_named_scope_drives_only_its_tfs():
    model, info = _apply(EDGES, _tf_drive(kind="table", knots=[0, 60], values=[1.0, 2.0], tfs=["T3"]))
    assert list(info["declared"]) == ["T3"] and info["fallback"] == {"T2": "drop"}
    assert set(model["tf"]) == {"T1", "T3"}


@pytest.mark.parametrize("tfs, message", [
    (["T1"], "has mrna data that drive it"),
    (["A"], "modelled protein"),
    (["X"], "not a TF of the TF network"),
])
def test_a_named_tf_the_drive_cannot_take_is_refused(tfs, message):
    edges = [*EDGES, ("A", "T1")]  # A: a protein with sites (a modelled protein) that is also a TF
    with pytest.raises(ValueError, match=message):
        _apply(edges, _tf_drive(kind="table", knots=[0, 60], values=[1.0, 2.0], tfs=tfs))


def test_a_drive_at_zero_at_the_reference_time_is_refused():
    inp = _tf_drive(kind="expr", value="exp(-50 * (t - 60) ** 2)", grid=[59, 60, 61])  # above 0 on its grid
    with pytest.raises(ValueError, match="at the reference time"):
        _apply(EDGES, inp, reference_time=0.0)


def test_the_bundle_marks_a_declared_tfs_protein_as_prescribed(tmp_path):
    from phoskintime.common.bundle.build import _prescribed

    meta = {"regulators": {"declared_drive": {"tfs": {"T2": {"measurement": "mrna", "value_at_reference": 1.0}}}}}
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert _prescribed(tmp_path) == {("protein", "T2", None)}


# ---- the model ----

def _mechanism(tmp_path, block: str) -> Path:
    path = tmp_path / "tf_drive.toml"
    path.write_text((ROOT / "models" / "distributive.toml").read_text(encoding="utf-8") + "\n" + block,
                    encoding="utf-8")
    return path


DRIVE = '[[inputs]]\nid = "tf_drive"\nkind = "expr"\nvalue = "2 + exp(-t / 30)"\ngrid = [0, 240]\n'


@pytest.fixture(scope="module")
def problem(tmp_path_factory):
    from phoskintime.networkmodel.run import api

    work = tmp_path_factory.mktemp("tf_drive")
    conf = api.write_example(work / "project", n_starts=2, cores=1)
    mech = _mechanism(work, DRIVE)
    return api.problem(conf, ["--mechanism", str(mech)], work_dir=work / "w")


def _plan(problem):
    from phoskintime.networkmodel.exchange.sbml import make_plan
    from phoskintime.networkmodel.sim.simulate_sbml import _parameters

    return make_plan(problem.sys, _parameters(problem.sys))


def test_the_example_s_tfs_without_mrna_follow_the_declared_drive(problem):
    dec = problem.sys.tf_declared_drive
    assert dec.names == ["T2", "T3"]  # T2 has no data, T3 no mRNA; T1 keeps its data drive
    assert list(problem.sys.tf_drive.names) == ["T1"]
    idx = problem.sys.idx
    tf = problem.sys.tf_mat.tocsc()
    for name in ("T2", "T3"):  # their edges stay: a column with weight in the TF matrix
        assert abs(tf[:, idx.p2i[name]]).sum() > 0
    tp = problem.settings["time_points"]
    t0 = min(float(np.min(tp[k])) for k in ("protein", "rna", "phospho"))
    assert dec.input.divisors["T2"] == pytest.approx(2.0 + math.exp(-t0 / 30.0), rel=1e-15)


def test_the_sbml_drive_is_the_declared_curve_scaled_to_1(problem):
    import roadrunner

    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    dec = problem.sys.tf_declared_drive
    plan = _plan(problem)
    assert set(plan.declared_tf_drives) == {"TFD_T2", "TFD_T3"} and "TFD_T1" in plan.tf_drives
    rr = roadrunner.RoadRunner(model_of(problem.sys).sbml)
    out = rr.simulate(0.0, 240.0, 9, ["time", "TFD_T2", "TFD_T3"])
    t = np.asarray(out[:, 0])
    want = (2.0 + np.exp(-t / 30.0)) / dec.input.divisors["T2"]
    assert np.allclose(out[:, 1], want, rtol=1e-12, atol=0) and np.allclose(out[:, 2], want, rtol=1e-12, atol=0)


def test_the_sbml_export_labels_and_annotates_the_declared_drive(problem, tmp_path):
    from phoskintime.networkmodel.exchange.sbgn import _species_roles
    from phoskintime.networkmodel.exchange.uniprot import symbols_of

    plan = _plan(problem)
    roles = _species_roles(plan)
    assert roles["TFD_T2"]["kind"] == "tf_declared" and roles["TFD_T1"]["kind"] == "tf_drive"
    assert {"T1", "T2", "T3"} <= set(symbols_of(plan))


# ---- a run ----

def test_a_run_with_a_tf_drive_fits_records_it_and_exports_to_petab(tmp_path):
    from phoskintime.networkmodel.exchange.petab import export
    from tests.synthetic_network import run_networkmodel

    mech = _mechanism(tmp_path, DRIVE)
    out, _conf, rc = run_networkmodel(tmp_path / "run", flags=["--mechanism", str(mech)])
    assert rc == 0, (out / "run.log").read_text()[-3000:] if (out / "run.log").exists() else rc
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    rec = meta["regulators"]["declared_drive"]
    assert sorted(rec["tfs"]) == ["T2", "T3"] and rec["input"]["kind"] == "expr"
    assert math.isclose(rec["tfs"]["T2"]["value_at_reference"], 2.0 + math.exp(-rec["reference_time"] / 30.0),
                        rel_tol=1e-12)
    assert not any(e[0] in ("T2", "T3") for e in meta["regulators"]["dropped_edges"])
    ref = export(out, tmp_path / "petab")
    assert ref["observable_self_check_max_rel"] <= 1e-10 and ref["rhs_check"]["max_abs_rhs_error"] < 1e-8
    assert "TF declared drive T2" in (tmp_path / "petab" / "model.xml").read_text(encoding="utf-8")
