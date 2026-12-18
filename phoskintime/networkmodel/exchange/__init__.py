"""Exports of a finished run to exchange formats (``phoskintime export <format> ...``).

- ``sbml``: the fitted model as SBML at θ̂, every model family (the written SBML is checked against the reaction plan,
  verify_rhs).
- ``petab``: a PEtab v1 problem (SBML, observables, measurements, parameters) for AMICI / pyPESTO
  (validation/petab/compare_amici.py).
- ``standards``: one COMBINE archive with the SBML model, its equations, SBGN maps, CellML, sbmlsim experiments
  (timecourse, design D5) and the same experiments as SED-ML, a global sensitivity and the PEtab v2 problem, each
  checked (``phoskintime.networkmodel.exchange.standards``).

Writers used by them: ``sbml_model`` (sbmlutils), ``combine`` (pymetadata), ``sbgn`` (libsbgnpy), ``cellml``
(sbml2cellml), ``experiments`` (sbmlsim), ``sedml`` (libsedml).
"""
from __future__ import annotations

#: name -> (module, one-line description)
EXPORTS = {
    "sbml": ("phoskintime.networkmodel.exchange.sbml", "The fitted model as SBML, checked against its reaction plan."),
    "petab": ("phoskintime.networkmodel.exchange.petab", "A PEtab v1 problem for AMICI/pyPESTO (validation/petab)."),
    "standards": ("phoskintime.networkmodel.exchange.standards",
                  "One COMBINE archive: SBML, equations, SBGN, CellML, sbmlsim and SED-ML experiments, "
                  "sensitivity, PEtab."),
    "webapp": ("phoskintime.networkmodel.exchange.webapp",
               "A portable interactive app of the run: a folder that opens in any browser, served statically."),
}


def run_export(name: str, argv=(), **kwargs) -> int:
    """Run the export ``name`` (a key of `EXPORTS`) with its options; returns the exit code.

    The export runs as a ``python -m <module>`` subprocess through ``phoskintime.networkmodel.analysis.run_module``.

    Args:
        name (str): Export name, a key of ``EXPORTS``.
        argv: Command-line arguments for the export module.
        **kwargs: Passed to ``run_module`` (``cwd`` and ``subprocess.run`` options).

    Returns:
        int: Exit code of the subprocess.

    Raises:
        KeyError: If ``name`` is not a known export.
    """
    from phoskintime.networkmodel.analysis import run_module

    if name not in EXPORTS:
        raise KeyError(f"unknown export {name!r}; known: {', '.join(EXPORTS)}")
    return run_module(EXPORTS[name][0], argv, **kwargs)
