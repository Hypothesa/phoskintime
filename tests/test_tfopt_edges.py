"""TFOpt and this run fit the same TF edges (issue #107, owner decision 2026-12-22): tf_orphans.compare_tfopt_edges.

On the targets in a TFOpt bundle's edge_weights, the network's TF edges TFOpt did not fit must be the edges this run
dropped there. A difference is refused unless allow_network_mismatch = true (recorded; bundle warning
tf_edges_mismatch_allowed), as for KinOpt's kinase edges."""
from __future__ import annotations

import re

import pandas as pd
import pytest

from phoskintime.networkmodel.data.tf_orphans import TARGET_NOT_IN_MODEL, compare_tfopt_edges

NETWORK = [("T1", "A"), ("T2", "A"), ("T1", "B"), ("T3", "K1"), ("A", "B")]


def test_the_same_edges_match():
    rec = compare_tfopt_edges(NETWORK, {("A", "T1")}, [("T2", "A", "orphan TF without data")])
    assert rec == {"status": "match", "targets": 1, "only_tfopt": [], "only_phoskintime": []}


def test_an_edge_tfopt_fitted_and_this_run_dropped_is_refused():
    with pytest.raises(ValueError, match=r"only by PhosKinTime \[\['T2', 'A'\]\].*allow_network_mismatch"):
        compare_tfopt_edges(NETWORK, {("A", "T1"), ("A", "T2")}, [("T2", "A", "orphan TF without data")])


def test_an_edge_tfopt_left_out_and_this_run_kept_is_refused():
    with pytest.raises(ValueError, match=r"left out only by TFOpt \[\['T2', 'A'\]\]"):
        compare_tfopt_edges(NETWORK, {("A", "T1")}, [])


def test_with_the_override_the_difference_is_recorded():
    rec = compare_tfopt_edges(NETWORK, {("A", "T1")}, [], allow=True)
    assert rec["status"] == "mismatch_allowed" and rec["only_tfopt"] == [["T2", "A"]] and rec["only_phoskintime"] == []


def test_targets_tfopt_did_not_fit_and_targets_not_modelled_are_not_compared():
    dropped = [("T1", "B", "orphan TF without data"), ("T3", "K1", TARGET_NOT_IN_MODEL), ("T9", "A", TARGET_NOT_IN_MODEL)]
    rec = compare_tfopt_edges(NETWORK, {("A", "T1"), ("A", "T2")}, dropped)
    assert rec["status"] == "match" and rec["targets"] == 1


def test_ids_are_compared_case_and_space_insensitive():
    rec = compare_tfopt_edges([(" t1", "a"), ("T2", "A ")], {("A", "T1")}, [("t2", "a", "orphan")])
    assert rec["status"] == "match"


def test_a_run_refuses_a_tfopt_bundle_that_fits_an_edge_it_drops(tmp_path, monkeypatch):
    """Through the engine: in the example project T2 has no data and its edge T2 -> A is dropped (the default
    data_drive_fallback). A TFOpt bundle that fitted T2 -> A is INVALID; allow_network_mismatch = true takes it,
    recorded; a bundle that fitted only T1 -> A matches."""
    import tests.test_external_bundles as tb
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "project", n_starts=1, cores=1)
    base = conf.read_text()

    def use(tfs, name, allow=False):
        tables = {"edge_weights": pd.DataFrame({"mrna": ["A"] * len(tfs), "tf": tfs, "alpha": [1 / len(tfs)] * len(tfs)}),
                  "regulator_weights": pd.DataFrame({"tf": tfs, "component": [None] * len(tfs),
                                                     "beta": [1.0] * len(tfs), "source": ["protein"] * len(tfs)})}
        monkeypatch.setattr(tb, "_tables", lambda tool: {k: v.copy() for k, v in tables.items()})
        bundle = tb._bundle(tmp_path / name, "TFOpt")
        text = re.sub(r'(?m)^tfopt\s*=.*$', f'tfopt = "{bundle}"', base, count=1)
        if allow:
            text = re.sub(r"(?m)^\[networkmodel\]\n", "[networkmodel]\nallow_network_mismatch = true\n", text, count=1)
        conf.write_text(text)
        return api.validate_inputs(conf)

    rep = use(["T1", "T2"], "both")
    assert not rep.ok and any("fit different TF edges" in str(e) and "['T2', 'A']" in str(e) for e in rep.errors)
    rep = use(["T1", "T2"], "both_allowed", allow=True)
    assert rep.ok, rep.errors
    rec = rep.counts["tfopt_tf_edges"]
    assert rec["status"] == "mismatch_allowed" and rec["only_phoskintime"] == [["T2", "A"]], rec
    rep = use(["T1"], "t1")
    assert rep.ok and rep.counts["tfopt_tf_edges"]["status"] == "match", rep.errors


def test_the_bundle_warns_when_the_override_was_used():
    from phoskintime.common.bundle.build import metadata_warnings

    allowed = {"status": "mismatch_allowed", "targets": 1, "only_tfopt": [], "only_phoskintime": [["T2", "A"]]}
    codes = [w["code"] for w in metadata_warnings({"inputs_report": {"tfopt_tf_edges": allowed}})]
    assert codes == ["tf_edges_mismatch_allowed"]
    msg = metadata_warnings({"inputs_report": {"tfopt_tf_edges": allowed}})[0]["message"]
    assert "['T2', 'A']" in msg and "allow_network_mismatch" in msg
    assert metadata_warnings({"inputs_report": {"tfopt_tf_edges": {"status": "match"}}}) == []
    assert metadata_warnings({}) == []
