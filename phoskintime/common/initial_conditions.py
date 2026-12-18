"""The steady-state tolerance of the network model (T1.2 pre-equilibration).

The rest point is computed and accepted on the run's SBML model (``phoskintime.networkmodel.sim.simulate_sbml.steady_state``: residual
<= ``STEADY_STATE_TOL``, positivity, stability); the former JAX Newton solve was removed in v0.7.0.
"""
from __future__ import annotations



# ---- nonlinear all-state steady state (T1.2 pre-equilibration) -------------------------------------------------

STEADY_STATE_TOL = 1e-8
