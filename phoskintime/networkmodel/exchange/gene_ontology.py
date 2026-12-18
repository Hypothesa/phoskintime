"""The model's GO annotations against the Gene Ontology itself (pymetadata/OLS; R2, owner decision 2026-12-18).

``phoskintime.networkmodel.exchange.sbml_model`` annotates each reaction kind with a GO biological process
(``GO_PROCESS``, and a mechanism file may name its own ``go``). identifiers.org tells us a ``go/GO:0006351`` is
*shaped* like a GO term (``combine.annotation_report``), and nothing more: an id that was deprecated, merged into
another term, or belongs to ``molecular_function`` passes that check unchanged. This module answers the question the
registry cannot:

- the term **exists** in the Gene Ontology,
- it is **not obsolete** (and, when it is, what GO says to use instead: ``term_replaced_by``, else ``consider``),
- it is not a **secondary id** another term absorbed (GO marks a merged id obsolete with the obsolescence reason
  ``IAO_0000227`` and the term that replaced it),
- its **namespace** is the one the annotation claims -- a reaction's process is a ``biological_process``,
- GO itself **defines** it (``is_defining_ontology``), rather than importing it from another ontology,
- and it reports the term's **label**, so a name in the code can be checked against the ontology's own wording.

This asks the EBI's Ontology Lookup Service through pymetadata, which the project already depends on
(``pymetadata.webservices.ols.OLSQuery``): one shared HTTP client with retries and a backoff, and the answers kept on
disk for ``CACHE_DURATION_ONTOLOGY``, as for the UniProt accessions
(``phoskintime.networkmodel.exchange.uniprot``). Nothing but pymetadata is needed and no ontology file is downloaded.

pymetadata separates the two failures that matter here: a term OLS does not know comes back as a **warning** (the id
is wrong), while a service that cannot answer comes back as an **error** (we cannot tell). So being offline is never
a failure -- those terms are listed under ``unchecked`` and ``ok`` stays True -- while a term that is genuinely
wrong does set ``ok`` False, and that gates the archive.

References:
    - [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.24630578)):
      [annotations](https://matthiaskoenig.github.io/pymetadata/annotations/)
    - [EBI OLS4](https://www.ebi.ac.uk/ols4), [Gene Ontology](http://geneontology.org/)
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

#: The OLS ontology id.
ONTOLOGY = "go"
#: The namespace a reaction's biological process must be in.
PROCESS = "biological_process"
#: OBO's obsolescence reason "terms merged": the id is a secondary one its replacement absorbed.
MERGED = "IAO_0000227"
#: The service the check names in its report.
SERVICE = "EBI OLS4 (pymetadata)"

_QUERY: Any = None


def _query():
    """The shared OLS query object (``pymetadata.webservices.ols``), created on first use."""
    global _QUERY

    if _QUERY is None:
        from pymetadata.webservices.ols import ONTOLOGIES, OLSQuery

        _QUERY = OLSQuery(ontologies=ONTOLOGIES)
    return _QUERY


def _compact(value: Any) -> str:
    """``http://purl.obolibrary.org/obo/GO_0022414`` or ``GO_0022414`` -> ``GO:0022414``.

    Args:
        value (Any): An IRI, a short form or a compact id.

    Returns:
        str: The compact id, or the value unchanged when it is not a GO term.
    """
    text = str(value).strip().rsplit("/", 1)[-1]
    match = re.fullmatch(r"GO[:_](\d{7})", text)
    return f"GO:{match.group(1)}" if match else text


def _annotation(response: dict, *keys: str) -> list[str]:
    """One of an OLS response's annotation fields as a list (OLS spells some with spaces, some with underscores)."""
    annotation = response.get("annotation") or {}
    for key in keys:
        if annotation.get(key):
            value = annotation[key]
            return [str(v) for v in (value if isinstance(value, (list, tuple)) else [value])]
    return []


def _problem(go_id: str, response: dict, namespace: str | None) -> dict[str, Any] | None:
    """What is wrong with one term, or None when nothing is.

    Args:
        go_id (str): The GO id as the model writes it.
        response (dict): The OLS response (``query_ols``).
        namespace (str | None): The namespace the term must be in; None accepts any.

    Returns:
        dict | None: ``{"id", "problem", ...}`` or None.
    """
    label = response.get("label")
    if response.get("is_obsolete"):
        instead = _compact(response["term_replaced_by"]) if response.get("term_replaced_by") else ""
        if not instead:
            replaced = _annotation(response, "term replaced by", "term_replaced_by")
            instead = _compact(replaced[0]) if replaced else ""
        reasons = [_compact(r) for r in _annotation(response, "has obsolescence reason",
                                                    "has_obsolescence_reason")]
        merged = MERGED in reasons
        out: dict[str, Any] = {
            "id": go_id,
            "problem": "a secondary id another term absorbed" if merged else "obsolete",
            "name": str(label or ""),
        }
        if instead:
            out["primary_id" if merged else "replaced_by"] = instead
        consider = sorted({_compact(c) for c in _annotation(response, "consider")})
        if consider and not instead:
            out["consider"] = consider
        return out

    found = _annotation(response, "has_obo_namespace", "has obo namespace")
    if namespace and found and found[0] != namespace:
        return {"id": go_id, "problem": f"namespace is {found[0]}, expected {namespace}", "name": str(label or "")}
    if response.get("is_defining_ontology") is False:
        return {"id": go_id, "problem": "not defined by the Gene Ontology (imported from another ontology)",
                "name": str(label or "")}
    return None


def check(go_ids: Iterable[str], *, namespace: str | None = PROCESS, online: bool = True) -> dict[str, Any]:
    """Check GO ids against the Gene Ontology through OLS.

    Args:
        go_ids (Iterable[str]): GO ids, as ``GO:0006351`` (a ``go/`` prefix is accepted and stripped).
        namespace (str | None): The namespace every term must be in; None accepts any.
        online (bool): Ask OLS (answers already cached are reused). False: ask nothing and report the terms as
            unchecked -- what the test suite and an offline build use.

    Returns:
        dict: ``{"checked", "n", "ok", "terms": {id: label}, "problems": [...], "unchecked": [...], "service"}``.
        ``checked`` is True when at least one term was answered. ``ok`` is False only for a term that is missing,
        obsolete, secondary, in the wrong namespace or not defined by GO -- never because the service was
        unreachable, so an export does not depend on the network.
    """
    ids = sorted({str(g).strip().removeprefix("go/").removeprefix("GO/") for g in go_ids if str(g).strip()})
    out: dict[str, Any] = {"checked": False, "n": len(ids), "ok": True, "terms": {}, "problems": [],
                           "unchecked": [], "service": SERVICE}
    if not ids:
        return out
    if not online:
        out["unchecked"] = list(ids)
        logger.info("[GO] %d term(s) not checked (offline)", len(ids))
        return out

    try:
        query = _query()
    except Exception as exc:  # noqa: BLE001 - an unavailable service is reported, never fatal
        logger.warning("[GO] the ontology service is unavailable (%s); the GO terms are not checked", exc)
        out["unchecked"] = list(ids)
        return out

    for go_id in ids:
        try:
            response = query.query_ols(ontology=ONTOLOGY, term=go_id)
        except Exception as exc:  # noqa: BLE001 - same
            logger.debug("[GO] %s could not be checked: %s", go_id, exc)
            out["unchecked"].append(go_id)
            continue
        if not isinstance(response, dict) or response.get("errors"):
            # the service could not answer (offline, an error response): we cannot tell, so we do not judge
            out["unchecked"].append(go_id)
            continue
        if any("not on OLS" in str(w) for w in response.get("warnings") or []):
            out["problems"].append({"id": go_id, "problem": "not a term of the Gene Ontology"})
            continue
        if not response.get("label") and not response.get("obo_id"):
            out["unchecked"].append(go_id)  # an empty answer is not a verdict
            continue
        out["terms"][go_id] = str(response.get("label") or "")
        problem = _problem(go_id, response, namespace)
        if problem is not None:
            out["problems"].append(problem)

    out["checked"] = bool(out["terms"] or out["problems"])
    out["ok"] = not out["problems"]
    if out["unchecked"]:
        logger.info("[GO] %d of %d term(s) checked; %d could not be reached", len(ids) - len(out["unchecked"]),
                    len(ids), len(out["unchecked"]))
    return out


def model_go_ids(sbml_path) -> list[str]:
    """Every GO term the SBML file's annotations name (``go/GO:...`` / ``identifiers.org/GO:...``).

    Args:
        sbml_path (str | Path): The SBML file.

    Returns:
        list[str]: The sorted, unique GO ids.
    """
    text = Path(sbml_path).read_text(encoding="utf-8")
    return sorted({f"GO:{number}" for number in re.findall(r"GO[:_](\d{7})", text)})


def model_report(sbml_path, *, online: bool = True) -> dict[str, Any]:
    """``check`` on the GO terms of an SBML file (the archive's model).

    Args:
        sbml_path (str | Path): The SBML file.
        online (bool): Ask OLS.

    Returns:
        dict: The report of ``check``.
    """
    return check(model_go_ids(sbml_path), online=online)
