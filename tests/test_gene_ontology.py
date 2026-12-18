"""R2: the model's GO annotations against the Gene Ontology itself
(``phoskintime.networkmodel.exchange.gene_ontology``, goatools; owner decision 2026-12-18).

identifiers.org only checks the *shape* of a ``go/GO:0006351`` (``combine.annotation_report``). These tests cover
what it cannot see: a deprecated term, a term merged into another, and a term from the wrong namespace.

Every test but ``test_the_real_ontology_accepts_the_terms_the_model_writes`` (gated by PHOSKINTIME_NETWORK=1) runs
against a small ontology written into ``tmp_path``, so the suite downloads nothing and never reads the user's cache.
"""
import json
import os

import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.exchange import gene_ontology as go
from phoskintime.networkmodel.exchange import sbml_model as sm
from tests.test_export_petab import Sys

#: A small ontology: a current term with a secondary id, an obsolete one with its replacement, an obsolete one with
#: "consider", and a molecular_function.
STUB_OBO = """format-version: 1.2
data-version: releases/2026-01-01

[Term]
id: GO:0006351
name: DNA-templated transcription
namespace: biological_process
alt_id: GO:0006350

[Term]
id: GO:0006412
name: translation
namespace: biological_process

[Term]
id: GO:0000003
name: obsolete reproduction
namespace: biological_process
is_obsolete: true
replaced_by: GO:0022414

[Term]
id: GO:0006894
name: obsolete membrane targeting
namespace: biological_process
is_obsolete: true
consider: GO:0055107
consider: GO:0055108

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function
"""


@pytest.fixture(autouse=True)
def _stub_ontology(tmp_path, monkeypatch):
    """Point the module at a small ontology in tmp_path and clear the per-process cache around every test."""
    obo = tmp_path / "go-basic.obo"
    obo.write_text(STUB_OBO, encoding="utf-8")
    monkeypatch.setattr(go, "obo_path", lambda: obo)
    monkeypatch.setattr(go, "_stale", lambda path: False)        # never download in the suite
    monkeypatch.setattr(go, "_DAG", None, raising=False)
    monkeypatch.setattr(go, "_DAG_FAILED", False, raising=False)
    yield obo
    go._DAG, go._DAG_FAILED = None, False


def test_a_current_biological_process_passes():
    rep = go.check(["GO:0006351", "GO:0006412"])
    assert rep["checked"] and rep["ok"] and not rep["problems"]
    assert rep["terms"] == {"GO:0006351": "DNA-templated transcription", "GO:0006412": "translation"}


def test_an_unknown_term_is_a_problem():
    rep = go.check(["GO:9999999"])
    assert rep["ok"] is False
    assert rep["problems"] == [{"id": "GO:9999999", "problem": "not a term of this ontology release"}]


def test_an_obsolete_term_is_reported_with_what_replaces_it():
    """The point of the check: identifiers.org accepts a deprecated id without a word."""
    rep = go.check(["GO:0000003"])
    assert rep["ok"] is False
    (problem,) = rep["problems"]
    assert problem["problem"] == "obsolete" and problem["replaced_by"] == "GO:0022414"


def test_an_obsolete_term_reports_the_terms_to_consider():
    rep = go.check(["GO:0006894"])
    (problem,) = rep["problems"]
    assert problem["problem"] == "obsolete" and problem["consider"] == ["GO:0055107", "GO:0055108"]
    assert "replaced_by" not in problem


def test_a_secondary_id_names_the_primary_one():
    """``GO:0006350`` was merged into ``GO:0006351``: it resolves, but the primary id is the one to write."""
    rep = go.check(["GO:0006350"])
    assert rep["ok"] is False
    (problem,) = rep["problems"]
    assert problem["problem"] == "a secondary id" and problem["primary_id"] == "GO:0006351"


def test_a_term_from_another_namespace_is_a_problem():
    rep = go.check(["GO:0003674"])
    assert rep["ok"] is False
    assert "molecular_function" in rep["problems"][0]["problem"]
    assert go.check(["GO:0003674"], namespace=None)["ok"] is True  # any namespace accepted


def test_a_go_prefix_and_duplicates_are_accepted():
    """``model_go_ids`` yields bare ids, but a caller may pass the annotation's own ``go/GO:...`` form."""
    rep = go.check(["go/GO:0006351", "GO:0006351", " GO:0006412 "])
    assert rep["n"] == 2 and rep["ok"]


def test_no_terms_is_not_a_failure():
    rep = go.check([])
    assert rep["n"] == 0 and rep["ok"] and rep["checked"] is False


def test_an_unavailable_ontology_does_not_block_the_export(monkeypatch):
    """Offline, with nothing cached: reported as unchecked, ``ok`` stays True."""
    monkeypatch.setattr(go, "_stale", lambda path: True)
    rep = go.check(["GO:0006351"], download=False)
    assert rep["checked"] is False and rep["ok"] is True and not rep["problems"]


def test_a_broken_ontology_file_does_not_raise(tmp_path, monkeypatch):
    bad = tmp_path / "broken.obo"
    bad.write_bytes(b"\x00\x01 not an ontology")
    monkeypatch.setattr(go, "obo_path", lambda: bad)
    rep = go.check(["GO:0006351"])
    assert rep["ok"] is True  # unchecked, never fatal


def test_the_go_ids_of_a_written_model_are_found(tmp_path):
    """``model_go_ids`` reads the ids back out of the SBML the run writes."""
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0)
    xml = tmp_path / "model.xml"
    assert sm.write_sbml(plan, s, xml)["errors"] == 0
    ids = go.model_go_ids(xml)
    assert ids and all(i.startswith("GO:") and len(i) == 10 for i in ids), ids
    assert ids == sorted(set(ids))
    # the reaction processes the writer annotates
    assert {"GO:0006351", "GO:0006412", "GO:0030163"} <= set(ids), ids


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_NETWORK") != "1",
                    reason="downloads the Gene Ontology: set PHOSKINTIME_NETWORK=1")
def test_the_real_ontology_accepts_the_terms_the_model_writes(tmp_path, monkeypatch):
    """Against the real release: every GO term the writer puts in a model is current and a biological process."""
    monkeypatch.undo()  # the real obo_path and staleness check
    go._DAG, go._DAG_FAILED = None, False
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0)
    xml = tmp_path / "model.xml"
    assert sm.write_sbml(plan, s, xml)["errors"] == 0
    rep = go.model_report(xml)
    assert rep["checked"], "the ontology could not be loaded"
    assert rep["ok"], json.dumps(rep["problems"], indent=1)
