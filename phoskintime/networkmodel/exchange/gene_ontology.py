"""The model's GO annotations against the Gene Ontology itself (goatools; R2, owner decision 2026-12-18).

``phoskintime.networkmodel.exchange.sbml_model`` annotates each reaction kind with a GO biological process
(``GO_PROCESS``, and a mechanism file may name its own ``go``). identifiers.org tells us a ``go/GO:0006351`` is
*shaped* like a GO term (``combine.annotation_report``), and nothing more: an id that was deprecated, merged into
another term, or belongs to ``molecular_function`` passes that check unchanged. This module answers the question the
registry cannot:

- the term **exists** in the ontology release,
- it is **not obsolete** (and, when it is, what GO says to use instead: ``replaced_by``, else ``consider``),
- the id is the term's **primary** id and not a secondary one it was merged into (``alt_ids``),
- its **namespace** is the one the annotation claims -- a reaction's process is a ``biological_process``,
- and it reports the term's **name**, so a label in the code can be checked against the ontology's own wording.

The ontology (``go-basic.obo``) is downloaded by goatools and kept in pymetadata's cache directory, beside the
UniProt answers (``phoskintime.networkmodel.exchange.uniprot``), and re-fetched when it is older than
``CACHE_DURATION_ONTOLOGY``. It is parsed once per process.

Not being able to check is not a failure: offline, with no ontology cached, ``check`` reports ``checked: False`` and
leaves ``ok`` True, so an export does not depend on the network. A term that is genuinely wrong does set ``ok``
False, and that gates the archive.

References:
    - [goatools](https://github.com/tanghaibao/goatools) ([Klopfenstein et al. 2018](https://doi.org/10.1038/s41598-018-28948-z)):
      [docs](https://tanghaibao.github.io/goatools/)
    - [Gene Ontology](http://geneontology.org/)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

#: The ontology file goatools downloads (``goatools.base.download_go_basic_obo``).
OBO_FILE = "go-basic.obo"
#: Cache directory under ``pymetadata.CACHE_PATH``, beside the UniProt answers.
CACHE_DIR = "phoskintime_go"
#: The namespace a reaction's biological process must be in.
PROCESS = "biological_process"
#: The optional OBO fields needed to say what replaced an obsolete term.
OPTIONAL_ATTRS = ("replaced_by", "consider")

#: The parsed ontology, per process (parsing ~52k terms is not repeated for every file of an archive).
_DAG: Any = None
_DAG_FAILED = False


def obo_path() -> Path:
    """Where the ontology is kept (pymetadata's cache directory)."""
    import pymetadata

    return Path(pymetadata.CACHE_PATH) / CACHE_DIR / OBO_FILE


def _stale(path: Path) -> bool:
    """Whether the cached ontology is missing or older than pymetadata's ontology cache duration."""
    import time

    from pymetadata.cache import CACHE_DURATION_ONTOLOGY

    if not path.is_file() or path.stat().st_size == 0:
        return True
    return (time.time() - path.stat().st_mtime) / 3600.0 > CACHE_DURATION_ONTOLOGY


def ontology(*, download: bool = True):
    """The Gene Ontology as a goatools ``GODag``, or None when it is not available.

    Obsolete terms are loaded on purpose: an annotation that names one must be reported as obsolete, which is only
    possible if the term is in the graph (``load_obsolete=True``).

    Args:
        download (bool): Fetch ``go-basic.obo`` when it is missing or stale. False: use the cached file alone.

    Returns:
        goatools.obo_parser.GODag | None: The ontology, or None when goatools or the file is unavailable.
    """
    global _DAG, _DAG_FAILED

    if _DAG is not None or _DAG_FAILED:
        return _DAG
    path = obo_path()
    try:
        if _stale(path):
            if not download:
                logger.info("[GO] no ontology cached and no download asked for: the GO terms are not checked")
                _DAG_FAILED = True
                return None
            from goatools.base import download_go_basic_obo

            path.parent.mkdir(parents=True, exist_ok=True)
            download_go_basic_obo(str(path), prt=None)
        from goatools.obo_parser import GODag

        dag = GODag(str(path), optional_attrs=set(OPTIONAL_ATTRS), load_obsolete=True, prt=None)
        if not len(dag):
            # goatools parses a truncated or corrupt file into an empty graph without raising; taking that as the
            # ontology would report every annotation as "not a term" and fail every export
            logger.warning("[GO] %s holds no terms (truncated or corrupt); the GO terms are not checked", path)
            _DAG_FAILED = True
            return None
        _DAG = dag
        logger.info("[GO] ontology loaded: %d terms (%s)", len(_DAG), path)
    except Exception as exc:  # noqa: BLE001 - an unavailable ontology is reported, never fatal
        logger.warning("[GO] the ontology could not be loaded (%s); the GO terms are not checked", exc)
        _DAG_FAILED = True
        return None
    return _DAG


def check(go_ids: Iterable[str], *, namespace: str | None = PROCESS, download: bool = True) -> dict[str, Any]:
    """Check GO ids against the ontology.

    Args:
        go_ids (Iterable[str]): GO ids, as ``GO:0006351`` (a ``go/`` prefix is accepted and stripped).
        namespace (str | None): The namespace every term must be in; None accepts any.
        download (bool): Fetch the ontology when it is missing or stale.

    Returns:
        dict: ``{"checked", "n", "ok", "terms": {id: name}, "problems": [{"id", "problem", ...}], "release"}``.
        ``checked`` is False when the ontology was not available, and then ``ok`` is True: an export must not depend
        on the network. ``ok`` is False only for a term that is missing, obsolete, secondary or in the wrong
        namespace.
    """
    ids = [str(g).strip().removeprefix("go/").removeprefix("GO/") for g in go_ids]
    ids = sorted({g for g in ids if g})
    out: dict[str, Any] = {"checked": False, "n": len(ids), "ok": True, "terms": {}, "problems": []}
    if not ids:
        return out
    dag = ontology(download=download)
    if dag is None:
        return out

    out["checked"] = True
    out["release"] = str(getattr(dag, "version", "") or "")
    for go_id in ids:
        term = dag.get(go_id)
        if term is None:
            out["problems"].append({"id": go_id, "problem": "not a term of this ontology release"})
            continue
        out["terms"][go_id] = str(term.name)
        if getattr(term, "is_obsolete", False):
            instead = str(getattr(term, "replaced_by", "") or "")
            consider = sorted(str(c) for c in (getattr(term, "consider", None) or ()))
            problem: dict[str, Any] = {"id": go_id, "problem": "obsolete", "name": str(term.name)}
            if instead:
                problem["replaced_by"] = instead
            if consider:
                problem["consider"] = consider
            out["problems"].append(problem)
            continue
        primary = str(getattr(term, "item_id", go_id))
        if primary != go_id:
            # the id is one this term absorbed (``alt_ids``): it resolves, but the primary id is the one to write
            out["problems"].append({"id": go_id, "problem": "a secondary id", "primary_id": primary,
                                    "name": str(term.name)})
            continue
        if namespace and str(term.namespace) != namespace:
            out["problems"].append({"id": go_id, "problem": f"namespace is {term.namespace}, expected {namespace}",
                                    "name": str(term.name)})
    out["ok"] = not out["problems"]
    return out


def model_go_ids(sbml_path) -> list[str]:
    """Every GO term the SBML file's annotations name (``go/GO:...`` / ``identifiers.org/GO:...``).

    Args:
        sbml_path (str | Path): The SBML file.

    Returns:
        list[str]: The sorted, unique GO ids.
    """
    import re

    text = Path(sbml_path).read_text(encoding="utf-8")
    return sorted({f"GO:{number}" for number in re.findall(r"GO[:_](\d{7})", text)})


def model_report(sbml_path, *, download: bool = True) -> dict[str, Any]:
    """``check`` on the GO terms of an SBML file (the archive's model).

    Args:
        sbml_path (str | Path): The SBML file.
        download (bool): Fetch the ontology when it is missing or stale.

    Returns:
        dict: The report of ``check``.
    """
    return check(model_go_ids(sbml_path), download=download)
