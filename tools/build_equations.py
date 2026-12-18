#!/usr/bin/env python3
"""Generate the equation pages of the model families from their SBML models (R4, owner decision PHASE_FINAL_ADD4).

For each model family (0 distributive, 1 sequential, 2 combinatorial, 4 saturation) this builds the SBML model of one
small synthetic network with PhosKinTime's own exporter (``phoskintime.networkmodel.exchange.sbml.make_plan`` with the family's
built-in mechanism file, written by ``phoskintime.networkmodel.exchange.sbml_model.write_sbml``) and renders its ODE system as
Markdown with sbmlode (``OdeSystem.from_sbml(...).render("markdown")``). No equation is written by hand: the pages show
exactly what the SBML model says.

Writes ``docs/Documentation/equations/<family>.md`` and ``<family>.xml`` (the SBML model) per family, plus
``index.md``. The folder is generated (git-ignored); ``pixi run -e docs docs-build`` and ``docs-serve`` run this tool
first.

The synthetic network: two proteins, EGFR (sites T_693 and Y_1172) and MAPK1 (site T_185), both also kinases; EGFR
phosphorylates all three sites and MAPK1 the first EGFR site; MAPK1 activates EGFR's transcription and EGFR represses
MAPK1's. Parameter values and initial states are invented (fixed numbers and a fixed seed), so the pages are the same
on every build except for the generator's version and commit in the model notes.

Usage:
    pixi run python tools/build_equations.py [--out DIR]

See Also:
    - [sbmlode](https://github.com/matthiaskoenig/sbmlode) ([König 2026](https://doi.org/10.5281/zenodo.24499802)):
      [docs](https://matthiaskoenig.github.io/sbmlode/), [tutorial](https://matthiaskoenig.github.io/sbmlode/formats/)
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "Documentation" / "equations"
FAMILIES = {0: "distributive", 1: "sequential", 2: "combinatorial", 4: "saturation"}
TITLES = {0: "Distributive (model 0)", 1: "Sequential (model 1)", 2: "Combinatorial (model 2)",
          4: "Saturation (model 4)"}
SUMMARY = {
    0: "one form X per site; each site is modified from P and returns to P",
    1: "a chain P → X₁ → X₂ … in residue order; X_j has j sites modified",
    2: "one form M_m per modification pattern m (a bit mask over the sites; M₀ unmodified)",
    4: "as distributive, with saturating translation C·R/(1+R) and modification S·P/(1+P)",
}


class _Kinases:
    """Kinase drive knots: times (min) and fold changes of the two kinases."""

    grid = np.array([0.0, 1.0, 4.0, 10.0])
    Kmat = np.array([[1.0, 2.0, 2.5, 1.2], [1.0, 1.5, 3.0, 0.8]])


class SyntheticSystem:
    """The System interface ``make_plan`` and ``write_sbml`` read, for the synthetic network of one family."""

    def __init__(self, model_code: int, seed: int = 0):
        sites = [["T_693", "Y_1172"], ["T_185"]]
        n_states = [(1 << len(s)) if model_code == 2 else 1 + len(s) for s in sites]
        offset_y = np.array([0, 1 + n_states[0]])
        self.idx = SimpleNamespace(proteins=["EGFR", "MAPK1"], kinases=["EGFR", "MAPK1"], sites=sites, N=2,
                                   total_sites=3, state_dim=int(offset_y[-1] + 1 + n_states[1]), offset_y=offset_y,
                                   offset_s=np.array([0, 2]), n_sites=np.array([2, 1], dtype=np.int32),
                                   n_states=np.array(n_states, dtype=np.int32), p2i={"EGFR": 0, "MAPK1": 1},
                                   k2i={"EGFR": 0, "MAPK1": 1}, proxy_map={})
        self.kin = _Kinases()
        self.W_global = csr_matrix([[.5, .15], [.4, 0], [.3, 0]])  # site x kinase weights
        self.tf_mat = csr_matrix([[0, .4], [-.2, 0]])  # MAPK1 activates EGFR, EGFR represses MAPK1
        self.tf_deg = np.array([.4, .2])
        self._y0 = np.random.default_rng(seed).uniform(0.2, 1.5, size=self.idx.state_dim)
        self.p = dict(A_i=np.array([.0235, .4]), B_i=np.array([.02, .5]), C_i=np.array([.1, .7]),
                      D_i=np.array([.014, .12]), E_i=np.array([.56, .7]), Dp_i=np.array([.12, .01, .04]),
                      c_k=np.array([.06, .5]), tf_scale=1.377)

    def y0(self):
        return self._y0


def family_page(model_code: int, out: Path) -> Path:
    """Write ``<family>.xml`` and ``<family>.md`` of one model family; returns the page."""
    from sbmlode import OdeSystem

    from phoskintime.networkmodel.exchange import sbml as ex
    from phoskintime.networkmodel.exchange import sbml_model as sm

    name = FAMILIES[model_code]
    system = SyntheticSystem(model_code)
    plan = ex.make_plan(system, system.p, model_code=model_code)
    xml = out / f"{name}.xml"
    validation = sm.write_sbml(plan, system, xml)
    if validation["errors"]:
        raise RuntimeError(f"{xml}: the SBML model has {validation['errors']} validation errors")
    body = OdeSystem.from_sbml(xml).render("markdown")
    lines = body.splitlines()
    if lines and lines[0].startswith("# "):  # sbmlode's own title; the page has its own
        lines = lines[1:]
    head = [
        f"# {TITLES[model_code]}",
        "",
        f"Per protein: mRNA R, unmodified protein P and {SUMMARY[model_code]}. Reactions and rate laws from "
        f"`models/{name}.toml` ([Mechanism files](../mechanisms.md)).",
        "",
        "!!! note \"Generated page\"",
        "    The equations below are generated from the SBML model of a small synthetic network (EGFR with sites",
        "    T_693 and Y_1172, MAPK1 with site T_185; invented parameter values) by sbmlode, not written by hand.",
        f"    The SBML model: [{name}.xml]({name}.xml).",
        "",
    ]
    page = out / f"{name}.md"
    page.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    return page


def index_page(out: Path) -> Path:
    """Write ``index.md``: what the pages are and the list of families."""
    import sbmlode

    rows = "\n".join(f"| [{TITLES[c]}]({FAMILIES[c]}.md) | `models/{FAMILIES[c]}.toml` | {SUMMARY[c]} |"
                     for c in FAMILIES)
    text = f"""# Model equations

The ODE system of each model family, generated from its SBML model during the documentation build
(`tools/build_equations.py`). The SBML model is the one PhosKinTime builds from the family's mechanism file
([Mechanism files](../mechanisms.md)) for a small synthetic network; sbmlode {sbmlode.__version__} (König M., sbmlode:
ordinary differential equations of SBML models, https://doi.org/10.5281/zenodo.23179199) writes its species,
parameters, rules, reactions and ODE system. A run's own equations come from its own SBML model
(`phoskintime export sbml --run <run folder>`).

| family | mechanism file | per protein |
|---|---|---|
{rows}

The kinase drive K_k(t) is the PCHIP curve through the measured kinase fold changes, written as piecewise cubic
polynomials; the kinase activity is Kt_k = c_k·K_k.

## States and observed phosphosites

A phosphosite is measured as its occupancy: the amount of the protein that carries the site, in every form that
carries it. The fit compares the data with the fold change of that sum against its value at the phospho baseline
time (usually 0), not with a single state. Which states carry site j of a protein depends on the family:

| family | states carrying site j | its occupancy |
|---|---|---|
| distributive, saturation | X_j (the site's own form) | X_j |
| sequential | X_j and every later state of the chain (X_j has sites 1…j modified, so the later states carry site j too) | X_j + X_(j+1) + … + X_n |
| combinatorial | every pattern M_m whose mask m has the bit of site j | sum of M_m over the masks with bit j |

So in the sequential and combinatorial models a single state is not a site. In the sequential chain the later states
start near 0, and the fold change of such a state alone can reach 10⁴ to 10⁷ while the site's occupancy changes by a
few percent. The PEtab export writes these sums as its phospho observables (`phoskintime.networkmodel.exchange.petab`,
`series_formula`). The app's Experiment Explorer adds them as variables `Xsite_<gene>_<site>` (an assignment rule per
site, read from the model's phosphorylation reactions; the model's dynamics are unchanged) and shows them, with the
observed points, as the phosphosites; the raw states stay available as states ("chain state" in the sequential
model).
"""
    page = out / "index.md"
    page.write_text(text, encoding="utf-8")
    return page


def main(argv=None) -> int:
    """Command-line entry point; returns 0."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT, help=f"output folder (default {OUT.relative_to(ROOT)})")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for code in FAMILIES:
        print("equations:", family_page(code, out))
    print("equations:", index_page(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
