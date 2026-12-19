"""Conservation laws of a compiled model: the left null space of its stoichiometry matrix.

A conservation law is a vector ``l`` with ``l^T N = 0`` (``N``: species × reactions, the reaction-driven species
only): the weighted total ``l^T y`` does not change in time. The shipped mechanism files have none (every species is
made and degraded); a file without the protein's synthesis or decay has one per pool. ``exchange.sbml.make_plan``
records them in the plan (``plan.conservation_laws``), the run's ``metadata.json`` (``model.conservation_laws``) and
the SBML notes, and the steady-state solve (``sim.simulate_sbml.SbmlModel.steady_state``) takes its method from
them: without laws roadrunner's moiety analysis is off; with laws the totals are set from the actual initial state.
"""
from __future__ import annotations

import numpy as np

#: exact (rational) null space up to this many species; above it the SVD basis (floating point)
EXACT_MAX_SPECIES = 400


def stoichiometry(plan) -> tuple[list[str], np.ndarray]:
    """(species, N): the species that reactions change (not those set by a rule) and their stoichiometry matrix
    (each reactant -1, each product +1, as ``exchange.sbml_model`` writes the reactions)."""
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
