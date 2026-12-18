"""The SBML copy an sbmlsim-web app simulates: the run's model with what the panels read added to it.

A run's ``model/model.xml`` is the fitted model and is never changed (hard rule 1): ``enriched`` returns a **copy**
with the quantities the panels draw, so nothing is computed in the browser's JavaScript:

- the site occupancies ``Xsite_<gene>_<site>`` (``explorer.with_site_occupancy``): in the sequential and
  combinatorial families a phosphosite is the sum of the states that carry it, so without these rules a panel would
  draw a raw chain state or pattern, the error fixed in the Explorer by 3e119c0;
- one parameter per knob of the experiment page, with the rules that apply it, so a knob moves a parameter and the
  engine does the rest.

``write`` writes that copy beside the export and checks the run's own file is byte-identical afterwards.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

#: the knob parameters the experiment page sets, with their neutral value. The two ``_target`` parameters carry the
#: index of the selected kinase or gene (``app.panels.experiment_knobs``), the two ``_fraction`` parameters how much
#: of it is removed; 0 everywhere is the unperturbed fitted model.
KNOB_DEFAULTS = {"inhibit_target": 0.0, "inhibit_fraction": 0.0,
                 "knockdown_target": 0.0, "knockdown_fraction": 0.0}


def enriched(model, *, knobs: bool = True) -> str:
    """The model's SBML with the occupancy rules and, with ``knobs``, the knob parameters.

    Args:
        model: A ``FittedModel`` (the run's fitted model).
        knobs (bool): Also declare the knob parameters of the experiment page.

    Returns:
        str: The SBML document, as text. The input model is not modified.
    """
    import libsbml

    from phoskintime.networkmodel.app.explorer import with_site_occupancy

    out = with_site_occupancy(model)  # returns a new FittedModel; the run's file is untouched
    if not knobs:
        return out.sbml
    doc = libsbml.readSBMLFromString(out.sbml)
    m = doc.getModel()
    if m is None:
        return out.sbml
    for pid, value in KNOB_DEFAULTS.items():
        if m.getElementBySId(pid) is not None:
            continue
        p = m.createParameter()
        p.setId(pid)
        p.setName(pid.replace("_", " "))
        p.setConstant(True)
        p.setValue(float(value))
        p.setUnits("dimensionless")
    return libsbml.writeSBMLToString(doc)


def write(model, out_dir, *, name: str = "model.xml", run_file=None, knobs: bool = True) -> Path:
    """Write ``enriched`` into ``out_dir`` and return its path.

    Args:
        model: The run's fitted model.
        out_dir (Path): The export folder (created when missing).
        name (str): The file name of the copy.
        run_file (Path | None): The run's own ``model/model.xml``; when given, its sha256 is checked before and
            after, so a bug that wrote into the run folder fails loudly.
        knobs (bool): Declare the knob parameters.

    Returns:
        Path: The written copy.

    Raises:
        RuntimeError: The run's model file changed while the copy was written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    before = _sha256(run_file)
    path = out_dir / name
    path.write_text(enriched(model, knobs=knobs), encoding="utf-8")
    after = _sha256(run_file)
    if before != after:
        raise RuntimeError(f"the run's model file changed while writing {path}: {run_file}")
    return path


def _sha256(path) -> str | None:
    """The sha256 of a file, or None when there is none to check."""
    if path is None:
        return None
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
