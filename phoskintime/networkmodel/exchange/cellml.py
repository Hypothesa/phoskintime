"""CellML export of a PhosKinTime SBML model (R5, owner decision PHASE_FINAL_ADD4), with sbml2cellml and libcellml.

The SBML model (``phoskintime.networkmodel.exchange.sbml_model.write_sbml``) is converted to CellML 2.0 by sbml2cellml
(``convert_sbml2cellml``: one component ``sbml`` holding every compartment, parameter and species; assignment rules
become equations, reactions the rates of the species' differential equations, events become CellML resets) and the
result is checked as sbml2cellml documents it: libcellml's Validator (the CellML specification) and Analyser (every
variable defined exactly once), ``sbml2cellml.cellml.validate_model``.

Nothing is hidden: every warning sbml2cellml logs during the conversion (a construct it does not convert, e.g. an
event whose math is not valid CellML or a formula with a delay; an initial value that is not set) is returned in
``unconverted`` with its message, and every libcellml issue is returned by level.

Entry point: ``write_cellml``. Command line: ``python -m phoskintime.networkmodel.exchange.cellml <model.xml> <model.cellml>``.

See Also:
    - [sbml2cellml](https://github.com/matthiaskoenig/sbml2cellml) ([König 2026](https://doi.org/10.5281/zenodo.24485925)):
      [docs](https://matthiaskoenig.github.io/sbml2cellml/), [tutorial](https://matthiaskoenig.github.io/sbml2cellml/conversion/)
    - [libCellML](https://github.com/cellml/libcellml) ([libCellML Contributors 2026](https://doi.org/10.5281/zenodo.23490502)):
      [docs](https://libcellml.org/)
    - [CellML](https://github.com/cellml/cellml-specification) ([Clerx et al. 2020](https://doi.org/10.1515/jib-2020-0021)):
      [docs](https://www.cellml.org/specifications)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any


class _Collect(logging.Handler):
    """Collects the warnings sbml2cellml logs during one conversion."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record.getMessage())


def write_cellml(sbml_path, out_path, *, metadata: bool = True) -> dict[str, Any]:
    """Convert an SBML file to CellML 2.0 and validate it.

    Args:
        sbml_path (str | Path): The SBML file.
        out_path (str | Path): The CellML file to write (sbml2cellml also writes ``<stem>.rdf`` with the names,
            notes, SBO terms, annotations and history of the SBML elements when ``metadata``).
        metadata (bool): Write the RDF metadata next to the CellML file.

    Returns:
        dict: ``path``; ``errors`` and ``warnings`` (libcellml Validator and Analyser issues as text, by level);
        ``unconverted`` (the warnings sbml2cellml logged during the conversion: constructs not converted and
        defaults it used); ``variables`` (number of CellML variables); ``tool`` (sbml2cellml and libcellml versions).

    Raises:
        sbml2cellml.sbml2cellml.SBML2CellMLConversionError: If the SBML file cannot be converted at all.

    See Also:
        - [sbml2cellml](https://github.com/matthiaskoenig/sbml2cellml) ([König 2026](https://doi.org/10.5281/zenodo.24485925)):
          [docs](https://matthiaskoenig.github.io/sbml2cellml/), [tutorial](https://matthiaskoenig.github.io/sbml2cellml/conversion/)
        - [libCellML](https://github.com/cellml/libcellml) ([libCellML Contributors 2026](https://doi.org/10.5281/zenodo.23490502)):
          [docs](https://libcellml.org/)
    """
    try:
        import libcellml
        import sbml2cellml
        from sbml2cellml import cellml as c2
        from sbml2cellml.sbml2cellml import convert_sbml2cellml
    except ImportError as exc:  # most often libcellml's wheel and the environment's libxml2 (KNOWN_ISSUES V32)
        raise RuntimeError(
            f"the CellML export needs libcellml and sbml2cellml, which did not import ({exc}). On Linux this is "
            "usually libcellml's wheel asking for libxml2.so.2 while the environment ships a higher soname: the "
            "pixi activation links it (tools/pixi_activate_linux.sh), so run through `pixi run` or `pixi shell`. "
            "Every other export (SBML, PEtab, SBGN, the archive) works without it."
        ) from exc

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handler = _Collect()
    log = logging.getLogger("sbml2cellml")
    log.addHandler(handler)
    try:
        model = convert_sbml2cellml(Path(sbml_path), out_path, validate=False, metadata=metadata)
    finally:
        log.removeHandler(handler)
    issues = c2.validate_model(model)
    error_level = libcellml.Issue.Level.ERROR
    errors = [c2.format_issue(i) for i in issues if i.level() == error_level]
    warnings = [c2.format_issue(i) for i in issues if i.level() != error_level]
    n_vars = sum(model.component(k).variableCount() for k in range(model.componentCount()))
    return {"path": str(out_path), "errors": errors, "warnings": warnings, "unconverted": handler.records,
            "variables": int(n_vars),
            "tool": {"sbml2cellml": sbml2cellml.__version__, "libcellml": libcellml.versionString()}}


def main(argv=None) -> int:
    """Convert ``argv[0]`` (SBML) to ``argv[1]`` (CellML) and print the result; exit 1 on CellML errors."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 2:
        print("usage: python -m phoskintime.networkmodel.exchange.cellml <model.xml> <model.cellml>", file=sys.stderr)
        return 2
    res = write_cellml(argv[0], argv[1])
    print(json.dumps(res, indent=2))
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
