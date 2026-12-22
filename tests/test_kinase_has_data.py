"""The ecosystem definition of a kinase with data (owner decision 2026-12-22, KinOpt's): its protein or any of its
phosphosites is measured. A kinase with phosphosite data only is driven by KinOpt's β-weighted mean of its own sites
(T1, the rule of the kinopt_activity input); without KinOpt's site β it is dropped with the reason "phosphosite data
only; no drive", listed apart from the kinases without any data. A KinOpt run bundle must fit the same kinase edges."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.data.tf_orphans import (SITES_ONLY_REASON, compare_kinopt_fallback,
                                                      kinases_without_data)
from phoskintime.networkmodel.model.network import KinaseDataError, KinaseInput

GRID = np.array([0.0, 5.0, 10.0])

# K1: protein measured; K2: only its site S_9 measured, with KinOpt β; K3: only its site T_4 measured, no β;
# K4: nothing measured. Each phosphorylates one site of A.
EDGES = pd.DataFrame({"protein": ["A"] * 4, "psite": ["S_1", "S_2", "S_3", "S_4"], "kinase": ["K1", "K2", "K3", "K4"],
                      "alpha": [1.0] * 4})
PROT = pd.DataFrame({"protein": ["K1"] * 3, "time": GRID, "fc": [1.0, 2.0, 3.0]})
SITES = pd.DataFrame({"protein": ["K2"] * 3 + ["K3"] * 3, "psite": ["S_9"] * 3 + ["T_4"] * 3,
                      "time": [*GRID, *GRID], "fc": [1.0, 4.0, 2.0, 1.0, 1.5, 1.2]})
BETA = {("K2", "S_9"): 0.8}


def test_the_shared_definition_keeps_a_kinase_with_sites_and_lists_the_one_without_a_drive():
    kept, rec = kinases_without_data(EDGES, PROT, "drop", sites=SITES, site_beta=BETA, has_data="protein_or_sites")
    assert sorted(kept["kinase"]) == ["K1", "K2"]
    assert rec["sites_driven"] == ["K2"]
    assert rec["kinases"] == ["K4"]  # without any data
    assert rec["kinases_sites_only"] == ["K3"]  # listed apart: phosphosite data only; no drive
    assert sorted(e[2] for e in rec["dropped_edges"]) == ["K3", "K4"]


def test_protein_only_is_the_former_rule():
    kept, rec = kinases_without_data(EDGES, PROT, "drop", sites=SITES, site_beta=BETA, has_data="protein")
    assert list(kept["kinase"]) == ["K1"]
    assert rec["kinases"] == ["K2", "K3", "K4"] and rec["kinases_sites_only"] == [] and rec["sites_driven"] == []
    with pytest.raises(ValueError, match="kinase_has_data"):
        kinases_without_data(EDGES, PROT, "drop", has_data="sites")


def test_under_error_a_kinase_driven_by_its_sites_is_not_an_error():
    kept, rec = kinases_without_data(EDGES.iloc[:2], PROT, "error", sites=SITES, site_beta=BETA,
                                     has_data="protein_or_sites")
    assert rec["sites_driven"] == ["K2"] and len(kept) == 2
    kin = KinaseInput(["K1", "K2"], PROT, grid=GRID, sites=SITES, site_beta=BETA, proteins=["A"],
                      site_driven=rec["sites_driven"])
    assert kin.kinopt_activity == {"K2": {"protein": None, "sites": {"S_9": 0.8}}}


def test_a_kinase_with_sites_only_is_driven_by_its_beta_weighted_sites():
    kin = KinaseInput(["K1", "K2"], PROT, grid=GRID, sites=SITES, site_beta={("K2", "S_9"): 0.8, ("K2", "T_7"): 5.0},
                      proteins=["A"], site_driven=["K2"])
    assert np.allclose(kin.Kmat[1], [1.0, 4.0, 2.0], rtol=1e-12)  # one measured site: its series (T_7 has no data)
    assert np.array_equal(kin.Kmat[0], [1.0, 2.0, 3.0])  # K1: its protein data, as before
    with pytest.raises(KinaseDataError, match="K2"):  # without site_driven K2 has no drive: an error, as before
        KinaseInput(["K1", "K2"], PROT, grid=GRID, sites=SITES, site_beta=BETA, proteins=["A"])


# ---- the comparison with a KinOpt run bundle's kinase_data (KinOpt be8c749, contract 1.1) ----------------------------
def _record(dropped):
    """KinOpt's kinase_data with the dropped (kinase, protein, residue, position) edges, in study ids."""
    return {"fallback": "drop", "dropped_edges": [{"source_id": k, "target_id": f"{p}-{r}-{n}-phospho"}
                                                  for k, p, r, n in dropped]}


def _own():
    _, rec = kinases_without_data(EDGES, PROT, "drop", sites=SITES, site_beta=BETA, has_data="protein_or_sites")
    return rec


FITTED = {("A", "S_1"), ("A", "S_2")}  # KinOpt's edge_weights: the sites it fitted


def test_the_same_edges_match_and_a_sites_only_kinase_is_an_expected_difference():
    out = compare_kinopt_fallback(_record([("K4", "A", "S", 4)]), _own(), FITTED)
    assert out["status"] == "match" and out["only_kinopt"] == [] and out["only_phoskintime"] == []
    # K3 (phosphosite data only, no β) loses A S_3 here; KinOpt kept it: expected, not refused
    out = compare_kinopt_fallback(_record([("K4", "A", "S", 4)]), _own(), FITTED | {("A", "S_3")})
    assert out["status"] == "match" and out["expected"] == [["A", "S_3", "K3"]]


def test_other_edges_are_refused_and_the_override_records_them():
    rec = _record([("K4", "A", "S", 4), ("K1", "A", "S", 1)])  # KinOpt also dropped K1, which has data here
    with pytest.raises(ValueError, match=r"fit different kinase edges.*\['A', 'S_1', 'K1'\].*allow_network_mismatch"):
        compare_kinopt_fallback(rec, _own(), FITTED)
    out = compare_kinopt_fallback(rec, _own(), FITTED, allow=True)
    assert out["status"] == "mismatch_allowed" and out["only_kinopt"] == [["A", "S_1", "K1"]]
    # an edge this run dropped on a site KinOpt fitted, which KinOpt kept, is refused too
    with pytest.raises(ValueError, match=r"only by PhosKinTime \[\['A', 'S_4', 'K4'\]\]"):
        compare_kinopt_fallback(_record([]), _own(), FITTED | {("A", "S_4")})


def test_a_bundle_without_kinase_data_is_not_compared_and_a_malformed_one_is_refused():
    assert compare_kinopt_fallback(None, _own(), FITTED) == {"status": "not_compared"}
    for bad in ({"dropped_edges": []}, {"fallback": "drop", "dropped_edges": "x"},
                {"fallback": "drop", "dropped_edges": [{"source_id": "K1"}]}, ["K1"]):
        with pytest.raises(ValueError, match="is not"):
            compare_kinopt_fallback(bad, _own(), FITTED)
    with pytest.raises(ValueError, match="dropped_edges"):
        compare_kinopt_fallback({"fallback": "drop", "dropped_edges": [{"source_id": "K 1", "target_id": "A"}]},
                                _own(), FITTED)


def test_the_reason_is_named():
    assert SITES_ONLY_REASON == "phosphosite data only; no drive"


# ---- a kinase with a declared drive (owner decision 2026-12-22) ------------------------------------------------------
def _declared(kinases):
    from phoskintime.networkmodel.model.inputs import parse_inputs

    return parse_inputs([{"id": "kinase_drive", "kind": "expr", "value": "1 + t / 10", "grid": [0, 10],
                         "kinases": kinases}],
                        "test")["kinase_drive"]


# site A S_1: K1 (KinOpt fitted it) and D (declared drive, KinOpt did not fit it); A S_2: K1 only; B S_5: D only
DECL_EDGES = pd.DataFrame({"protein": ["A", "A", "A", "B"], "psite": ["S_1", "S_1", "S_2", "S_5"],
                           "kinase": ["K1", "D", "K1", "D"], "alpha": [0.7, 1.0, 0.4, 1.0]})
KINOPT_EDGES = {("A", "S_1", "K1"), ("A", "S_2", "K1")}


def test_a_site_with_a_declared_kinase_kinopt_did_not_fit_takes_the_default_weights():
    from phoskintime.networkmodel.data.tf_orphans import declared_drive_sites

    out, rec = declared_drive_sites(DECL_EDGES, _declared(["D"]), KINOPT_EDGES)
    assert rec == {"kinases": ["D"], "sites": [["A", "S_1"]], "weights": "default", "not_fitted": [["B", "S_5"]]}
    assert list(out["alpha"]) == [1.0, 1.0, 0.4, 1.0]  # A S_1: every edge 1.0; A S_2 keeps KinOpt's; B S_5 unfitted
    assert list(DECL_EDGES["alpha"]) == [0.7, 1.0, 0.4, 1.0]  # not changed in place
    kept, rec = declared_drive_sites(DECL_EDGES, _declared(["D"]), KINOPT_EDGES, use_kinopt=True)
    assert rec["weights"] == "kinopt" and rec["sites"] == [["A", "S_1"]] and list(kept["alpha"]) == [0.7, 1.0, 0.4, 1.0]
    # no declared input, a data input, or no KinOpt result: nothing to do
    for inp, edges in ((None, KINOPT_EDGES), (_declared(["D"]), set())):
        out, rec = declared_drive_sites(DECL_EDGES, inp, edges)
        assert rec["sites"] == [] and out is DECL_EDGES
    # KinOpt fitted D too (it has data there): KinOpt's α are complete
    out, rec = declared_drive_sites(DECL_EDGES, _declared(["D"]), KINOPT_EDGES | {("A", "S_1", "D")})
    assert rec["sites"] == [] and list(out["alpha"]) == [0.7, 1.0, 0.4, 1.0]


def test_a_declared_kinase_kinopt_dropped_is_exempt_from_the_comparison():
    own = _own()
    rec = _record([("K4", "A", "S", 4), ("D", "A", "S", 1)])  # KinOpt dropped D; the run keeps it (declared)
    with pytest.raises(ValueError, match="fit different kinase edges"):
        compare_kinopt_fallback(rec, own, FITTED)  # without the exemption: refused
    out = compare_kinopt_fallback(rec, own, FITTED, declared=["D"])
    assert out["status"] == "match" and out["declared_drive"] == ["D"] and out["only_kinopt"] == []
