"""R2: the proteins' UniProt accessions in the model's annotations
(``phoskintime.networkmodel.exchange.uniprot``, owner decision 2026-12-18).

No test here reaches the network except ``test_uniprot_is_resolved_against_the_live_service``, which is gated by
PHOSKINTIME_NETWORK=1: the search is stubbed and the cache is redirected into ``tmp_path``, so the suite never
queries UniProt and never touches the user's real pymetadata cache.
"""
import os

import pytest

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.exchange import combine as cb
from phoskintime.networkmodel.exchange import sbml_model as sm
from phoskintime.networkmodel.exchange import uniprot as up
from tests.test_export_petab import Sys


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    """Redirect pymetadata's cache into tmp_path: the suite must not read or write the user's own cache."""
    import pymetadata

    monkeypatch.setattr(pymetadata, "CACHE_PATH", tmp_path / "cache", raising=False)
    return tmp_path / "cache"


@pytest.fixture
def _no_verify(monkeypatch):
    """Skip the UniprotQuery verification (it is a second request); the verification has its own tests."""
    monkeypatch.setattr(up, "_verified", lambda symbol, accession: True)


def _stub_search(monkeypatch, answers: dict[str, list[str]], calls: list | None = None):
    """Replace the UniProt search with a fixed answer, recording the chunks it was asked for."""
    def fake(symbols):
        if calls is not None:
            calls.append(list(symbols))
        return {s: answers[s] for s in symbols if s in answers}

    monkeypatch.setattr(up, "_search", fake)


def test_the_symbols_of_a_plan_are_its_genes_kinases_and_tf_drives():
    """Exactly the symbols ``sbml_model._annotations`` looks up, so nothing is queried that cannot be annotated."""
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0)
    got = up.symbols_of(plan)
    assert got == sorted(set(got)), "symbols must be unique and sorted"
    assert set(got) >= {str(g) for g in plan.genes}
    assert set(got) >= {str(k) for k in plan.kinases}
    assert "" not in got


def test_a_symbol_resolves_once_and_is_then_answered_from_the_cache(monkeypatch, _no_verify):
    """The second run of the same input set makes no request (``pymetadata.cache``)."""
    calls: list = []
    _stub_search(monkeypatch, {"EGFR": ["P00533"]}, calls)

    assert up.accessions(["EGFR"]) == {"EGFR": "P00533"}
    assert calls == [["EGFR"]]
    assert up.accessions(["EGFR"]) == {"EGFR": "P00533"}
    assert calls == [["EGFR"]], "the cached symbol was queried again"


def test_a_symbol_uniprot_does_not_know_is_not_queried_twice(monkeypatch, _no_verify):
    """A negative answer is cached too, so an unknown symbol costs one request per cache lifetime, not one a run."""
    calls: list = []
    _stub_search(monkeypatch, {}, calls)

    assert up.accessions(["NOT_A_GENE"]) == {}
    assert up.accessions(["NOT_A_GENE"]) == {}
    assert calls == [["NOT_A_GENE"]], calls


def test_an_ambiguous_symbol_is_left_unresolved(monkeypatch, _no_verify):
    """Two reviewed human entries: the model keeps the HGNC symbol rather than a guessed accession."""
    _stub_search(monkeypatch, {"AMBIG": ["P11111", "Q22222"], "EGFR": ["P00533"]})
    assert up.accessions(["AMBIG", "EGFR"]) == {"EGFR": "P00533"}


def test_a_failing_search_is_not_fatal(monkeypatch):
    """Offline or rate-limited, resolution returns what it has and the export goes on."""
    def boom(symbols):
        raise RuntimeError("service unavailable")

    monkeypatch.setattr(up, "_search", boom)
    assert up.accessions(["EGFR", "MAPK1"]) == {}


def test_nothing_is_queried_when_offline(monkeypatch, _no_verify):
    """``online=False`` answers from the cache alone and makes no request."""
    calls: list = []
    _stub_search(monkeypatch, {"EGFR": ["P00533"]}, calls)

    assert up.accessions(["EGFR"], online=False) == {}
    assert calls == []
    up.accessions(["EGFR"])                       # fills the cache
    assert up.accessions(["EGFR"], online=False) == {"EGFR": "P00533"}
    assert len(calls) == 1


def test_symbols_are_asked_for_in_chunks(monkeypatch, _no_verify):
    """A failed chunk costs only its own symbols, so the request size is bounded."""
    monkeypatch.setattr(up, "CHUNK", 3)
    calls: list = []
    _stub_search(monkeypatch, {}, calls)

    up.accessions([f"G{i}" for i in range(7)])
    assert [len(c) for c in calls] == [3, 3, 1], calls


def test_verification_rejects_an_accession_of_another_gene(monkeypatch):
    """pymetadata's ``UniprotQuery`` disagreeing means the accession is not written."""
    from pymetadata.webservices.uniprot import UniprotQuery

    monkeypatch.setattr(UniprotQuery, "query", staticmethod(lambda a, **k: {"genes": ["SOMETHINGELSE"]}))
    assert up._verified("EGFR", "P00533") is False
    _stub_search(monkeypatch, {"EGFR": ["P00533"]})
    assert up.accessions(["EGFR"]) == {}


def test_verification_keeps_the_accession_when_the_service_cannot_answer(monkeypatch):
    """An empty record is not a disagreement: the search already restricted the entry to a reviewed human one."""
    from pymetadata.webservices.uniprot import UniprotQuery

    monkeypatch.setattr(UniprotQuery, "query", staticmethod(lambda a, **k: {}))
    assert up._verified("EGFR", "P00533") is True

    def raises(a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(UniprotQuery, "query", staticmethod(raises))
    assert up._verified("EGFR", "P00533") is True


def test_the_accessions_are_written_and_are_valid_annotations(tmp_path):
    """The mapping reaches the file as ``identifiers.org/uniprot:<accession>`` and passes the registry check that
    gates the archive (``combine.annotation_report``)."""
    s = Sys(0)
    plan = ex.make_plan(s, s.p, model_code=0)
    mapping = {"EGFR": "P00533", "MAPK1": "P28482"}

    bare = tmp_path / "bare.xml"
    assert sm.write_sbml(plan, s, bare)["errors"] == 0
    before = cb.annotation_report(bare)
    assert "uniprot" not in before["collections"]

    full = tmp_path / "full.xml"
    assert sm.write_sbml(plan, s, full, uniprot=mapping)["errors"] == 0
    after = cb.annotation_report(full)
    assert not after["invalid"] and after["valid"] == after["n"]
    assert after["collections"]["uniprot"] > 0
    assert after["n"] > before["n"], "the accessions added no annotation"
    text = full.read_text(encoding="utf-8")
    for accession in mapping.values():
        assert f"identifiers.org/uniprot:{accession}" in text


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_NETWORK") != "1",
                    reason="queries UniProt: set PHOSKINTIME_NETWORK=1")
def test_uniprot_is_resolved_against_the_live_service():
    """The real lookup, on two symbols whose accessions this suite already pins elsewhere
    (``tests/standards/test_sbml_gate1.py``)."""
    got = up.accessions(["EGFR", "MAPK1", "NOT_A_REAL_GENE_XYZ"])
    assert got == {"EGFR": "P00533", "MAPK1": "P28482"}
