"""Load a fitted model: its SBML, nothing else.

Accepted sources:

- an SBML file (``.xml``);
- a COMBINE archive (``.omex``, ``phoskintime export standards``): its ``model.xml``;
- a run bundle (``.pkt`` folder or ``.pkt.zip``): ``provenance/model/model.xml``;
- a run folder: ``model/model.xml`` (written at the end of every fit) or ``sbml_reactions/networkmodel_reactions.xml``
  (``phoskintime export sbml``).

See Also:
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
    - [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)):
      [docs](https://co.mbine.org/standards/omex/)
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

#: where a run folder keeps its SBML model, in order of preference
RUN_MODELS = ("model/model.xml", "sbml_reactions/networkmodel_reactions.xml")
BUNDLE_MODEL = "provenance/model/model.xml"


class ModelError(ValueError):
    """A source without a usable model, or a target that the model does not have."""


def sbml_id(name: str) -> str:
    """A gene, kinase or site name as it appears in SBML ids (non-alphanumerics become ``_``)."""
    return re.sub(r"[^A-Za-z0-9_]", "_", str(name))


@dataclass
class FittedModel:
    """A fitted model: the SBML text and where it came from.

    Attributes:
        sbml (str): The SBML document.
        source (str): The file or folder it was read from.
        sha256 (str): Hash of the SBML text (lineage of experiment bundles).
        parameters (dict): Constant parameters and their values.
        species (list): Species ids that are not boundary species (the states).
        kinases (list): Kinase ids (``K_<kinase>`` species).
        genes (list): Gene ids (``R_<gene>`` species).
        times (tuple): The run's observed times (minutes, sorted, with 0), read from its
            ``observations_scaled/*.csv`` when the source is a run folder; empty otherwise. The default output times of
            an experiment (no times are built into the engine: round-4 principle check).
    """

    sbml: str
    source: str
    sha256: str
    parameters: dict = field(default_factory=dict)
    species: list = field(default_factory=list)
    kinases: list = field(default_factory=list)
    genes: list = field(default_factory=list)
    times: tuple = ()

    @classmethod
    def from_sbml(cls, text: str, source: str = "<string>") -> "FittedModel":
        """Read the ids and values of an SBML document."""
        import libsbml

        doc = libsbml.readSBMLFromString(text)
        m = doc.getModel()
        if m is None:
            raise ModelError(f"{source}: not an SBML model")
        params = {p.getId(): float(p.getValue()) for p in m.getListOfParameters() if p.getConstant() and p.isSetValue()}
        ids = [s.getId() for s in m.getListOfSpecies()]
        return cls(sbml=text, source=str(source), sha256=hashlib.sha256(text.encode()).hexdigest(),
                   parameters=params,
                   species=[s.getId() for s in m.getListOfSpecies() if not s.getBoundaryCondition()],
                   kinases=[i[2:] for i in ids if i.startswith("K_")],
                   genes=[i[2:] for i in ids if i.startswith("R_")])

    def rules(self) -> dict:
        """Assignment rules as L3 formulas, by variable."""
        import libsbml

        m = libsbml.readSBMLFromString(self.sbml).getModel()
        return {r.getVariable(): libsbml.formulaToL3String(r.getMath()) for r in m.getListOfRules()
                if r.isAssignment()}


def _zip_member(path: Path, wanted) -> str | None:
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        for w in wanted:
            for n in sorted(names, key=len):
                if n == w or n.endswith("/" + w):
                    return zf.read(n).decode("utf-8")
    return None


def observed_times(run_dir) -> tuple:
    """The sorted observed times of a run folder (minutes, 0 included), from ``observations_scaled/*.csv``.

    Returns:
        tuple: Empty when the folder has no observation tables.
    """
    import pandas as pd

    seen = set()
    for name in ("phospho", "protein", "rna"):
        f = Path(run_dir) / "observations_scaled" / f"{name}.csv"
        if f.is_file():
            try:
                seen |= {float(t) for t in pd.read_csv(f, usecols=["time"])["time"].dropna()}
            except (OSError, ValueError, KeyError):
                continue
    return tuple(sorted(seen | {0.0})) if seen else ()


def load(source) -> FittedModel:
    """Load the fitted model of ``source`` (see the module docstring).

    Raises:
        ModelError: If the source holds no model.
    """
    p = Path(source)
    if not p.exists():
        raise ModelError(f"{p}: not found")
    if p.is_file() and zipfile.is_zipfile(p):
        text = _zip_member(p, (BUNDLE_MODEL, "model.xml"))
        if text is None:
            raise ModelError(f"{p}: the archive or bundle holds no model.xml")
        return FittedModel.from_sbml(text, str(p))
    if p.is_file():
        return FittedModel.from_sbml(p.read_text(encoding="utf-8"), str(p))
    for rel in (BUNDLE_MODEL, "model.xml", *RUN_MODELS):
        f = p / rel
        if f.is_file():
            model = FittedModel.from_sbml(f.read_text(encoding="utf-8"), str(f))
            model.times = observed_times(p)
            return model
    raise ModelError(f"{p}: no SBML model ({', '.join(RUN_MODELS)}); for an older run use "
                     "`phoskintime export sbml --run <run>` first")
