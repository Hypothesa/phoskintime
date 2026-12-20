"""COMBINE archive (OMEX) of a model and the check of its annotations, with pymetadata (R2, owner decision
PHASE_FINAL_ADD4).

- ``annotation_report``: every MIRIAM annotation (CV term) of an SBML file, normalised to an identifiers.org compact
  identifier and validated against the identifiers.org registry with pymetadata (``RDFAnnotation.validate``: the
  collection exists and the term matches its pattern). The registry is downloaded once and cached by pymetadata.
- ``write_omex``: a COMBINE archive with ``manifest.xml`` (``pymetadata.omex``), each file with its format as an
  identifiers.org or purl media-type URI; the SBML model is the master entry.
- ``validate_omex``: read the archive back: every file is listed in the manifest with a known format, the master is
  one SBML file, and every SBML file of the archive passes libsbml's consistency checks without errors.

pymetadata does not write OMEX metadata (RDF); the archive's ``README.md`` and the SBML model's history and notes carry
the creators, licence and provenance.

See Also:
    - [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)):
      [docs](https://matthiaskoenig.github.io/pymetadata/), [tutorial](https://matthiaskoenig.github.io/pymetadata/omex/)
    - [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)):
      [docs](https://co.mbine.org/standards/omex/)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: suffix -> name of a ``pymetadata.omex.EntryFormat`` member, or a URI
FORMATS = {
    ".xml": "SBML_L3V2",
    ".sbgn": "SBGN",
    ".sedml": "SEDML_L1V4",
    ".cellml": "CELLML",
    ".rdf": "XML",
    ".md": "MARKDOWN",
    ".txt": "PLAIN",
    ".csv": "CSV",
    ".tsv": "TSV",
    ".png": "PNG",
    ".svg": "SVG",
    ".pdf": "PDF",
    ".yaml": "https://purl.org/NET/mediatypes/application/x-yaml",
    ".json": "https://purl.org/NET/mediatypes/application/json",
    # netCDF has no COMBINE specification and no IANA registration (the registry has no netcdf type, only the HDF
    # Group's application/vnd.hdfgroup.hdf5); application/x-netcdf is the media type the MIME databases map .nc to
    # (freedesktop shared-mime-info, /etc/mime.types) and follows pymetadata's own x- types for CDF and HDF.
    ".nc": "https://purl.org/NET/mediatypes/application/x-netcdf",
}


@dataclass(frozen=True)
class Entry:
    """A file of an archive.

    Attributes:
        path: The file on disk.
        location: Its location in the archive, e.g. ``./model/model.xml``.
        format: A key of ``FORMATS``' values (an ``EntryFormat`` member name) or a URI; by default from the suffix.
        master: Whether it is the master entry.
    """

    path: Path
    location: str
    format: str | None = None
    master: bool = False


def _format_uri(fmt: str) -> str:
    from pymetadata.omex import EntryFormat

    if fmt.startswith(("http://", "https://")):
        return fmt
    return EntryFormat[fmt].value


def entry_format(path: Path, fmt: str | None = None) -> str:
    """The format URI of a file: ``fmt`` if given, else from its suffix (``FORMATS``).

    Raises:
        ValueError: For a suffix without a known format.
    """
    if fmt is None:
        suffix = Path(path).suffix.lower()
        if suffix not in FORMATS:
            raise ValueError(f"no COMBINE format for {path} (known suffixes: {sorted(FORMATS)})")
        fmt = FORMATS[suffix]
    return _format_uri(fmt)


def annotation_report(sbml_path) -> dict[str, Any]:
    """Validate every MIRIAM annotation of an SBML file against the identifiers.org registry (pymetadata).

    Args:
        sbml_path (str | Path): The SBML file.

    Returns:
        dict: ``{"n", "valid", "invalid": [{"element", "qualifier", "resource"}], "collections": {name: count}}``.
    """
    import libsbml
    from pymetadata.core.annotation import RDFAnnotation
    from pymetadata.core.miriam import BQB, BQM

    doc = libsbml.readSBMLFromFile(str(sbml_path))
    model = doc.getModel()
    elements = [model, *model.getListOfSpecies(), *model.getListOfReactions(), *model.getListOfParameters(),
                *model.getListOfCompartments()]
    n, invalid, collections = 0, [], {}
    for el in elements:
        for k in range(el.getNumCVTerms()):
            cv = el.getCVTerm(k)
            if cv.getQualifierType() == libsbml.BIOLOGICAL_QUALIFIER:
                qname = libsbml.BiolQualifierType_toString(cv.getBiologicalQualifierType())
                qualifier = BQB[_bqb_name(qname)]
            else:
                qname = libsbml.ModelQualifierType_toString(cv.getModelQualifierType())
                qualifier = BQM[_bqm_name(qname)]
            for j in range(cv.getNumResources()):
                resource = cv.getResourceURI(j)
                n += 1
                ann = RDFAnnotation(qualifier=qualifier, resource=resource, validate=False)
                ok = bool(ann.validate())
                collections[ann.collection] = collections.get(ann.collection, 0) + 1
                if not ok:
                    invalid.append({"element": el.getId() or el.getElementName(), "qualifier": qname,
                                    "resource": resource})
    return {"n": n, "valid": n - len(invalid), "invalid": invalid, "collections": collections}


def _bqb_name(qname: str) -> str:
    """libsbml's ``isVersionOf`` -> pymetadata's ``IS_VERSION_OF``."""
    import re

    return re.sub(r"(?<!^)(?=[A-Z])", "_", qname).upper()


def _bqm_name(qname: str) -> str:
    return _bqb_name(qname)


def write_omex(path, entries: list[Entry]) -> Path:
    """Write a COMBINE archive.

    Args:
        path (str | Path): The ``.omex`` file (replaced if it exists).
        entries (list[Entry]): The files; exactly one master, an SBML file.

    Returns:
        Path: The archive.

    Raises:
        ValueError: Without exactly one master, or a master that is not SBML.

    See Also:
        - [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)):
          [docs](https://matthiaskoenig.github.io/pymetadata/), [tutorial](https://matthiaskoenig.github.io/pymetadata/omex/)
        - [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)):
          [docs](https://co.mbine.org/standards/omex/)
    """
    from pymetadata.omex import ManifestEntry, Omex

    masters = [e for e in entries if e.master]
    if len(masters) != 1 or Path(masters[0].path).suffix.lower() != ".xml":
        raise ValueError("an archive needs exactly one master entry, the SBML model")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    omex = Omex()
    for e in entries:
        omex.add_entry(entry_path=Path(e.path),
                       entry=ManifestEntry(location=e.location, format=entry_format(e.path, e.format),
                                           master=e.master))
    omex.to_omex(omex_path=path)
    return path


def validate_omex(path) -> dict[str, Any]:
    """Read an archive back and check it (see the module docstring).

    Returns:
        dict: ``{"path", "entries": [{"location", "format", "master"}], "errors": [...], "sbml": {location:
        {"errors", "warnings"}}}``.
    """
    import tempfile

    from pymetadata.omex import Omex

    from phoskintime.networkmodel.exchange.sbml_model import validate_sbml

    path = Path(path)
    errors: list[str] = []
    if not Omex.is_omex(path):
        return {"path": str(path), "entries": [], "errors": [f"{path} is not a COMBINE archive"], "sbml": {}}
    # the manifest as written (pymetadata's reader adds entries for files the manifest does not list)
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(path) as zf:
        files = {n for n in zf.namelist() if not n.endswith("/")}
        if "manifest.xml" not in files:
            return {"path": str(path), "entries": [], "errors": ["no manifest.xml"], "sbml": {}}
        root = ET.fromstring(zf.read("manifest.xml"))
    entries = [{"location": c.get("location", ""), "format": c.get("format", ""),
                "master": str(c.get("master", "false")).lower() == "true"} for c in root if c.tag.endswith("content")]
    listed = {_strip(e["location"]) for e in entries}
    omex = Omex.from_omex(path)
    for name in sorted(files - listed - {"manifest.xml"}):
        errors.append(f"file not in the manifest: {name}")
    for name in sorted(listed - files - {""}):
        errors.append(f"manifest entry without a file: {name}")
    known = {_format_uri(v) for v in FORMATS.values()} | {
        "http://identifiers.org/combine.specifications/omex", "http://identifiers.org/combine.specifications/omex-manifest",
        "https://identifiers.org/combine.specifications/omex", "https://identifiers.org/combine.specifications/omex-manifest"}
    for e in entries:
        if e["format"] not in known and "omex" not in e["format"]:
            errors.append(f"unknown format {e['format']} of {e['location']}")
    masters = [e for e in entries if e["master"]]
    if len(masters) != 1 or "sbml" not in masters[0]["format"]:
        errors.append(f"the master entry must be one SBML file, got {masters}")
    sbml = {}
    with tempfile.TemporaryDirectory() as tmp:
        for e in entries:
            if "sbml" in e["format"]:
                f = omex.get_path(e["location"])
                local = Path(tmp) / Path(e["location"]).name
                local.write_bytes(Path(f).read_bytes())
                v = validate_sbml(local)
                sbml[e["location"]] = {"errors": v["errors"], "warnings": v["warnings"]}
                if v["errors"]:
                    errors.append(f"{e['location']}: {v['errors']} SBML errors")
    omex.close()
    return {"path": str(path), "entries": entries, "errors": errors, "sbml": sbml}


def _strip(location: str) -> str:
    """``./a/b.xml`` -> ``a/b.xml``; ``.`` -> ``""``."""
    return location[2:] if location.startswith("./") else ("" if location in (".", "./") else location)


def main(argv=None) -> int:
    """``python -m phoskintime.networkmodel.exchange.combine <archive.omex>``: validate an archive and print the result."""
    import argparse

    ap = argparse.ArgumentParser(description="Validate a COMBINE archive (pymetadata).")
    ap.add_argument("archive", type=Path)
    args = ap.parse_args(argv)
    res = validate_omex(args.archive)
    print(json.dumps(res, indent=2))
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
