"""Conservation laws of a compiled model: the left null space of its stoichiometry matrix.

A conservation law is a vector ``l`` with ``l^T N = 0`` (``N``: species × reactions, the reaction-driven species
only): the weighted total ``l^T y`` does not change in time. The shipped mechanism files have none (every species is
made and degraded); a file without the protein's synthesis or decay has one per pool. ``exchange.sbml.make_plan``
records them in the plan (``plan.conservation_laws``), the run's ``metadata.json`` (``model.conservation_laws``) and
the SBML notes, and the steady-state solve (``sim.simulate_sbml.SbmlModel.steady_state``) takes its method from
them: without laws roadrunner's moiety analysis is off; with laws the totals are set from the actual initial state.

References:
    - Conservation laws as the left null space of the stoichiometry matrix: Reder C. (1988) Metabolic control
      theory: a structural approach. J Theor Biol 135(2): 175–201. https://doi.org/10.1016/S0022-5193(88)80073-0
    - Computing them in software: Sauro H.M., Ingalls B. (2004) Conservation analysis in biochemical networks:
      computational issues for software writers. Biophys Chem 109(1): 1–15.
      https://doi.org/10.1016/j.bpc.2003.08.009; for large networks Vallabhajosyula R.R., Chickarmane V., Sauro
      H.M. (2006) Conservation analysis of large biochemical networks. Bioinformatics 22(3): 346–353.
      https://doi.org/10.1093/bioinformatics/bti800
"""
from __future__ import annotations

import numpy as np

#: exact (rational) null space up to this many species; above it the SVD basis (floating point)
EXACT_MAX_SPECIES = 400


def stoichiometry(plan) -> tuple[list[str], np.ndarray]:
    """(species, N): the species that reactions change (not those set by a rule) and their stoichiometry matrix
    (each reactant -1, each product +1, as ``exchange.sbml_model`` writes the reactions).

    Args:
        plan (phoskintime.networkmodel.exchange.sbml.ExportPlan): The reaction plan.

    Returns:
        tuple[list[str], numpy.ndarray]: The species (in plan order, those set by an assignment or rate rule left
            out) and N (species × reactions).
    """
    ruled = set(plan.assignments) | set(getattr(plan, "rate_rules", {}) or {})
    species = [s for s in plan.species if s not in ruled]
    pos = {s: i for i, s in enumerate(species)}
    N = np.zeros((len(species), len(plan.reactions)))
    for j, r in enumerate(plan.reactions):
        for s in r.reactants:
            if s in pos:
                N[pos[s], j] -= 1.0
        for s in r.products:
            if s in pos:
                N[pos[s], j] += 1.0
    return species, N


def conservation_laws(plan) -> list[dict[str, float]]:
    """The conservation laws of a plan, one ``{species: coefficient}`` per law (non-zero coefficients only).

    Exact (sympy, reduced row echelon form of the left null space, integer-scaled) up to ``EXACT_MAX_SPECIES``
    species, else an orthonormal SVD basis rounded to 12 digits. No law: ``[]``, decided by the rank of N.
    Without reactions every species is its own law.

    Args:
        plan (phoskintime.networkmodel.exchange.sbml.ExportPlan): The reaction plan.

    Returns:
        list[dict[str, float]]: One law per basis vector of the left null space of N.
    """
    species, N = stoichiometry(plan)
    if not species:
        return []
    if N.shape[1] == 0:
        return [{s: 1.0} for s in species]
    rank = int(np.linalg.matrix_rank(N))
    if rank == len(species):
        return []
    if len(species) <= EXACT_MAX_SPECIES:
        import sympy

        basis = sympy.Matrix(N.astype(int).T).nullspace()
        out = []
        for v in basis:
            den = sympy.ilcm(*[sympy.fraction(x)[1] for x in v]) if len(v) else 1
            out.append({species[i]: float(x * den) for i, x in enumerate(v) if x != 0})
        return out
    from scipy.linalg import null_space

    L = null_space(N.T)
    return [{species[i]: round(float(x), 12) for i, x in enumerate(col) if abs(x) > 1e-12} for col in L.T]
