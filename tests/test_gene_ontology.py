"""R2: the model's GO annotations against the Gene Ontology
(``phoskintime.networkmodel.exchange.gene_ontology``, pymetadata/OLS; owner decision 2026-12-18).

identifiers.org only checks the *shape* of a ``go/GO:0006351`` (``combine.annotation_report``). These tests cover
what it cannot see: a deprecated term, a term merged into another, a term from the wrong namespace, and one GO does
not define.

Every test but ``test_the_real_service_accepts_the_terms_the_model_writes`` (gated by PHOSKINTIME_NETWORK=1) answers
from a stubbed OLS response, so the suite makes no request. The stubs have the shape of the real answers, recorded
from OLS: ``is_obsolete``, ``term_replaced_by``, ``is_defining_ontology`` and an ``annotation`` mapping whose keys
OLS spells with spaces (``has obsolescence reason``) or underscores (``has_obo_namespace``).
"""
import json
import os

import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.exchange import gene_ontology as go
from phoskintime.networkmodel.exchange import sbml_model as sm
from tests.test_export_petab import Sys


def _ok(label, namespace=go.PROCESS, defining=True):
    """An OLS answer for a current term."""
    return {"errors": [], "warnings": [], "label": label, "obo_id": "GO:0000000", "is_obsolete": False,
            "term_replaced_by": None, "is_defining_ontology": defining,
            "annotation": {"has_obo_namespace": [namespace]}}


#: OLS answers, with the shape recorded from the service (see the module docstring).
ANSWERS = {
    "GO:0006351": _ok("DNA-templated transcription"),
    "GO:0006412": _ok("translation"),
    # obsolete, with a replacement
    "GO:0000003": {"errors": [], "warnings": [], "label": "obsolete reproduction", "obo_id": "GO:0000003",
                   "is_obsolete": True, "term_replaced_by": "GO_0022414", "is_defining_ontology": True,
                   "annotation": {"has_obo_namespace": [go.PROCESS]}},
    # obsolete, with terms to consider instead of a replacement
    "GO:0006894": {"errors": [], "warnings": [], "label": "obsolete membrane targeting", "obo_id": "GO:0006894",
                   "is_obsolete": True, "term_replaced_by": None, "is_defining_ontology": True,
                   "annotation": {"has_obo_namespace": [go.PROCESS],
                                  "consider": ["http://purl.obolibrary.org/obo/GO_0006893",
                                               "http://purl.obolibrary.org/obo/GO_0055107"]}},
    # a secondary id GO:0006351 absorbed: obsolete with the obsolescence reason "terms merged"
    "GO:0006350": {"errors": [], "warnings": [], "label": "GO_0006350", "obo_id": "GO:0006350", "is_obsolete": True,
                   "term_replaced_by": "GO_0006351", "is_defining_ontology": True,
                   "annotation": {"has obsolescence reason": [f"http://purl.obolibrary.org/obo/{go.MERGED}"],
                                  "term replaced by": ["http://purl.obolibrary.org/obo/GO_0006351"]}},
    "GO:0003674": _ok("molecular_function", namespace="molecular_function"),
    "GO:0005575": _ok("imported term", defining=False),
    # a term OLS does not know: pymetadata reports it as a warning, not an error
    "GO:9999999": {"errors": [], "warnings": ["Term 'GO:9999999' is not on OLS."]},
    # the service could not answer: an error, which must never be a verdict
    "GO:0000001": {"errors": ["connection failed"], "warnings": []},
}


@pytest.fixture(autouse=True)
def _stub_ols(monkeypatch):
    """Answer every lookup from ANSWERS and record what was asked, so no test reaches OLS."""
    asked: list[str] = []

    class _Stub:
        @staticmethod
        def query_ols(ontology, term):
            asked.append(term)
            assert ontology == go.ONTOLOGY, ontology
            return dict(ANSWERS.get(term, {"errors": [], "warnings": []}))

    monkeypatch.setattr(go, "_query", lambda: _Stub())
    monkeypatch.setattr(go, "_QUERY", None, raising=False)
    return asked


def test_a_current_biological_process_passes():
    rep = go.check(["GO:0006351", "GO:0006412"])
    assert rep["checked"] and rep["ok"] and not rep["problems"] and not rep["unchecked"]
    assert rep["terms"] == {"GO:0006351": "DNA-templated transcription", "GO:0006412": "translation"}
    assert rep["service"] == go.SERVICE


def test_a_term_the_ontology_does_not_know_is_a_problem():
    """pymetadata turns a 404 into a warning; that is a wrong id, not an unreachable service."""
    rep = go.check(["GO:9999999"])
    assert rep["ok"] is False and not rep["unchecked"]
    assert rep["problems"] == [{"id": "GO:9999999", "problem": "not a term of the Gene Ontology"}]


def test_an_obsolete_term_is_reported_with_what_replaces_it():
    """The point of the check: identifiers.org accepts a deprecated id without a word."""
    rep = go.check(["GO:0000003"])
    assert rep["ok"] is False
    (problem,) = rep["problems"]
    assert problem["problem"] == "obsolete" and problem["replaced_by"] == "GO:0022414"


def test_an_obsolete_term_reports_the_terms_to_consider():
    """GO gives ``consider`` when no single term replaces the obsolete one; the IRIs become compact ids."""
    rep = go.check(["GO:0006894"])
    (problem,) = rep["problems"]
    assert problem["problem"] == "obsolete" and problem["consider"] == ["GO:0006893", "GO:0055107"]
    assert "replaced_by" not in problem


def test_a_secondary_id_names_the_primary_one():
    """``GO:0006350`` was merged into ``GO:0006351``: GO marks it obsolete with the reason "terms merged"."""
    rep = go.check(["GO:0006350"])
    assert rep["ok"] is False
    (problem,) = rep["problems"]
    assert problem["problem"] == "a secondary id another term absorbed"
    assert problem["primary_id"] == "GO:0006351"


def test_a_term_from_another_namespace_is_a_problem():
    rep = go.check(["GO:0003674"])
    assert rep["ok"] is False
    assert "molecular_function" in rep["problems"][0]["problem"]
    assert go.check(["GO:0003674"], namespace=None)["ok"] is True  # any namespace accepted


def test_a_term_go_does_not_define_is_a_problem():
    """An id GO only imports is not GO's own term, however well formed it is."""
    rep = go.check(["GO:0005575"])
    assert rep["ok"] is False and "not defined by the Gene Ontology" in rep["problems"][0]["problem"]


def test_an_unreachable_service_is_not_a_verdict():
    """An error (not a warning) means we cannot tell: unchecked, and ``ok`` stays True."""
    rep = go.check(["GO:0000001"])
    assert rep["unchecked"] == ["GO:0000001"]
    assert rep["ok"] is True and not rep["problems"] and rep["checked"] is False


def test_a_reachable_and_an_unreachable_term_together():
    """One term answered and one not: the answered one is still judged, the other only listed."""
    rep = go.check(["GO:0006351", "GO:0000001"])
    assert rep["checked"] is True and rep["ok"] is True
    assert rep["terms"] == {"GO:0006351": "DNA-templated transcription"}
    assert rep["unchecked"] == ["GO:0000001"]


def test_an_empty_answer_is_not_a_verdict():
    """An ontology OLS does not serve answers with neither message nor fields; that is not a wrong term."""
    rep = go.check(["GO:0123456"])
    assert rep["unchecked"] == ["GO:0123456"] and rep["ok"] is True


def test_nothing_is_asked_when_offline(_stub_ols):
    rep = go.check(["GO:0006351"], online=False)
    assert _stub_ols == [], "a request was made with online=False"
    assert rep["checked"] is False and rep["ok"] is True and rep["unchecked"] == ["GO:0006351"]


def test_a_go_prefix_and_duplicates_are_accepted(_stub_ols):
    """``model_go_ids`` yields bare ids, but a caller may pass the annotation's own ``go/GO:...`` form."""
    rep = go.check(["go/GO:0006351", "GO:0006351", " GO:0006412 "])
    assert rep["n"] == 2 and rep["ok"]
    assert sorted(set(_stub_ols)) == ["GO:0006351", "GO:0006412"], _stub_ols


def test_no_terms_is_not_a_failure():
    rep = go.check([])
    assert rep["n"] == 0 and rep["ok"] and rep["checked"] is False


def test_a_service_that_raises_does_not_stop_the_export(monkeypatch):
    class _Boom:
        @staticmethod
        def query_ols(ontology, term):
            raise RuntimeError("offline")

    monkeypatch.setattr(go, "_query", lambda: _Boom())
    rep = go.check(["GO:0006351"])
    assert rep["ok"] is True and rep["unchecked"] == ["GO:0006351"]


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
                    reason="queries the EBI's OLS: set PHOSKINTIME_NETWORK=1")
def test_the_real_service_accepts_the_terms_the_model_writes(tmp_path, monkeypatch):
    """Against the real service: every GO term the writer puts in a model is current, a biological process, and
    defined by GO."""
    monkeypatch.undo()  # the real OLS query
    go._QUERY = None
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0)
    xml = tmp_path / "model.xml"
    assert sm.write_sbml(plan, s, xml)["errors"] == 0
    rep = go.model_report(xml)
    assert rep["checked"], "the service could not be reached"
    assert rep["ok"], json.dumps(rep["problems"], indent=1)
    assert not rep["unchecked"], rep["unchecked"]
