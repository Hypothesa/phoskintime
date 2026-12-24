"""Gene symbol -> UniProt accession for the model's protein annotations (R2, owner decision 2026-12-18).

``phoskintime.networkmodel.exchange.sbml_model.build_model`` annotates a protein with its UniProt entry when it is
given one (``uniprot=``); this module is what finds it, so every run's SBML carries the accession and not only the
HGNC symbol.

Everything that talks to the network or to the disk cache here is pymetadata's:

- ``pymetadata.webservices.webservice.get_json`` makes the request -- one shared ``httpx2`` client with retries, an
  exponential backoff for the transient answers of a web service, redirects and a timeout.
- ``pymetadata.cache`` keeps the answers on disk (``pymetadata.CACHE_PATH``, switched by ``pymetadata.CACHE_USE``),
  so a second run of the same input set resolves nothing again. A symbol UniProt does not know is cached too, as
  ``{"accession": None}``, so it is not asked for again either. When UniProt cannot be reached, cached content is
  used however old it is (``read_json_cache_fallback``), as pymetadata's own queries do.
- ``pymetadata.webservices.uniprot.UniprotQuery`` verifies what the search returned: the entry must be active and
  must list the symbol among its genes.

pymetadata's UniProt service answers *accession -> protein* and has no *symbol -> accession* lookup, so the search
itself goes to UniProtKB's own search endpoint, restricted to reviewed (Swiss-Prot) human entries and matched on the
exact primary gene name. A symbol with more than one reviewed human entry is left unresolved rather than guessed:
the model then carries its HGNC symbol alone, which is what it carried before.

Nothing here is fatal. Offline, rate-limited, or with the service down, resolution returns what it has (possibly
nothing) and the export goes on; every annotation that *is* written is validated against the identifiers.org
registry afterwards by ``phoskintime.networkmodel.exchange.combine.annotation_report``, which gates the archive.

References:
    - [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)):
      [annotations](https://matthiaskoenig.github.io/pymetadata/annotations/)
    - [UniProtKB search](https://www.uniprot.org/help/api_queries)
"""
from __future__ import annotations

import logging
from typing import Any, Iterable

logger = logging.getLogger(__name__)

#: UniProtKB's search endpoint (pymetadata wraps the entry endpoint only).
SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
#: NCBI taxonomy id of Homo sapiens; the models are human (the SBML model carries ``taxonomy/9606``).
ORGANISM_ID = "9606"
#: Symbols per request. UniProt takes long queries, but a failed chunk only costs its own symbols.
CHUNK = 80
#: Cache directory under ``pymetadata.CACHE_PATH``; separate from pymetadata's own ``uniprot/`` entry cache.
CACHE_DIR = "phoskintime_uniprot_symbols"


def symbols_of(plan) -> list[str]:
    """The gene symbols a plan's annotations can carry a UniProt accession for.

    Args:
        plan: The export plan (``phoskintime.networkmodel.exchange.sbml.make_plan``).

    Returns:
        list[str]: The sorted, unique symbols of the plan's genes, kinases and TF drives -- exactly the symbols
        ``sbml_model._annotations`` looks up in the ``uniprot`` mapping.
    """
    out = {str(g) for g in getattr(plan, "genes", ())}
    out |= {str(k) for k in getattr(plan, "kinases", ())}
    out |= {str(key)[4:] for key in getattr(plan, "tf_drives", {}) or {}}
    out |= {str(key)[4:] for key in getattr(plan, "declared_tf_drives", None) or {}}  # TFOpt#31
    return sorted(s for s in out if s)


def _cache_path(symbol: str):
    """The cache file of one symbol (``pymetadata.cache``)."""
    from pathlib import Path

    import pymetadata
    from pymetadata.cache import cache_file

    return cache_file(Path(pymetadata.CACHE_PATH) / CACHE_DIR, symbol)


def _cached(symbol: str) -> dict | None:
    """The cached answer for a symbol, or None when there is none worth using."""
    import contextlib

    from pymetadata.cache import CACHE_DURATION_ONTOLOGY, read_json_cache

    with contextlib.suppress(OSError, ValueError):  # absent, outdated or corrupt
        data = read_json_cache(cache_path=_cache_path(symbol), max_age=CACHE_DURATION_ONTOLOGY)
        if data:
            return data
    return None


def _store(symbol: str, accession: str | None) -> None:
    """Cache the answer for a symbol, ``None`` included (so an unknown symbol is asked for once)."""
    import contextlib

    from pymetadata.cache import write_json_cache

    with contextlib.suppress(OSError, ValueError, TypeError):
        write_json_cache(data={"symbol": symbol, "accession": accession}, cache_path=_cache_path(symbol))


def _search(symbols: list[str]) -> dict[str, list[str]]:
    """Reviewed human accessions per symbol, from UniProtKB's search endpoint through pymetadata's HTTP client.

    Args:
        symbols (list[str]): The symbols of one chunk.

    Returns:
        dict[str, list[str]]: Symbol (as given) -> the accessions whose primary gene name is that symbol. A symbol
        with no reviewed human entry is absent.

    Raises:
        pymetadata.webservices.webservice.WebserviceError: If the service cannot answer (the caller falls back).
    """
    from pymetadata.webservices.webservice import get_json

    terms = " OR ".join(f"gene_exact:{s}" for s in symbols)
    query = f"({terms}) AND organism_id:{ORGANISM_ID} AND reviewed:true"
    url = f"{SEARCH_URL}?query={_quote(query)}&fields=accession,gene_primary&format=json&size=500"
    data = get_json(url)
    found: dict[str, list[str]] = {}
    wanted = {s.upper(): s for s in symbols}
    for entry in (data or {}).get("results", []) if isinstance(data, dict) else []:
        accession = entry.get("primaryAccession")
        if not accession:
            continue
        for gene in entry.get("genes") or []:
            name = ((gene.get("geneName") or {}).get("value") or "").strip()
            key = wanted.get(name.upper())
            if key is not None:  # the primary gene name is one of the symbols asked for
                found.setdefault(key, []).append(str(accession))
    return found


def _quote(value: str) -> str:
    """Percent-encode a query value."""
    from urllib.parse import quote

    return quote(value, safe="")


def _verified(symbol: str, accession: str) -> bool:
    """Whether pymetadata's UniProt service confirms the accession: an active entry that lists the symbol.

    An unreachable service returns an empty record, which is not a disagreement, so the accession is kept: the
    search already restricted it to a reviewed human entry with that exact primary gene name.
    """
    from pymetadata.webservices.uniprot import UniprotQuery

    try:
        info = UniprotQuery.query(accession)
    except Exception as exc:  # noqa: BLE001 - verification never breaks an export
        logger.debug("[UniProt] %s (%s) could not be verified: %s", symbol, accession, exc)
        return True
    if not info:
        return True  # offline or nothing cached: keep what the search found
    genes = {str(g).strip().upper() for g in info.get("genes") or []}
    if genes and symbol.strip().upper() not in genes:
        logger.warning("[UniProt] %s resolved to %s, whose genes are %s: not annotated", symbol, accession,
                       ", ".join(sorted(genes)) or "none")
        return False
    return True


def accessions(symbols: Iterable[str], *, online: bool = True, verify: bool = True) -> dict[str, str]:
    """Resolve gene symbols to UniProt accessions, from the cache and -- for the rest -- from UniProt.

    Args:
        symbols (Iterable[str]): Gene symbols (``symbols_of``).
        online (bool): Ask UniProt for the symbols the cache does not answer. False: the cache alone, no request.
        verify (bool): Confirm each accession with pymetadata's ``UniprotQuery`` (active entry, lists the symbol).

    Returns:
        dict[str, str]: Symbol -> accession, for the symbols that resolved to exactly one reviewed human entry.
        Symbols that did not resolve are absent, and the model carries their HGNC symbol alone.
    """
    wanted = sorted({str(s).strip() for s in symbols if str(s).strip()})
    if not wanted:
        return {}

    out: dict[str, str] = {}
    todo: list[str] = []
    for symbol in wanted:
        hit = _cached(symbol)
        if hit is None:
            todo.append(symbol)
        elif hit.get("accession"):
            out[symbol] = str(hit["accession"])

    if todo and online:
        resolved, ambiguous, unknown = 0, 0, 0
        for start in range(0, len(todo), CHUNK):
            chunk = todo[start:start + CHUNK]
            try:
                found = _search(chunk)
            except Exception as exc:  # noqa: BLE001 - a chunk that cannot be resolved is not an error of the export
                logger.warning("[UniProt] %d symbol(s) could not be resolved (%s); their proteins keep their HGNC "
                               "symbol alone", len(chunk), exc)
                continue
            for symbol in chunk:
                candidates = sorted(set(found.get(symbol, [])))
                if len(candidates) == 1 and (not verify or _verified(symbol, candidates[0])):
                    out[symbol] = candidates[0]
                    _store(symbol, candidates[0])
                    resolved += 1
                elif len(candidates) > 1:
                    # not guessed: the model carries the HGNC symbol, which is unambiguous
                    logger.warning("[UniProt] %s has %d reviewed human entries (%s): not annotated", symbol,
                                   len(candidates), ", ".join(candidates))
                    ambiguous += 1
                else:
                    _store(symbol, None)
                    unknown += 1
        logger.info("[UniProt] %d of %d symbol(s) annotated (%d from the cache, %d unknown, %d ambiguous)",
                    len(out), len(wanted), len(wanted) - len(todo), unknown, ambiguous)
    elif todo:
        logger.info("[UniProt] %d of %d symbol(s) annotated from the cache; %d not looked up (offline)",
                    len(out), len(wanted), len(todo))
    return out


def for_plan(plan, **kwargs: Any) -> dict[str, str]:
    """``accessions(symbols_of(plan))``: the mapping ``build_model``'s ``uniprot`` takes."""
    return accessions(symbols_of(plan), **kwargs)
