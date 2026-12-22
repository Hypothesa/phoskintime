"""N10: System.rhs is retired; diagnostics use the right-hand side of the System's SBML model (rhs_value). The
numba kernels that were kept as test oracles were removed with mechanism format 2 (the golden record pins the
SBML model)."""
import inspect

import pytest


def test_system_rhs_raises():
    from phoskintime.networkmodel.model.network import System

    with pytest.raises(NotImplementedError, match="N10"):
        System.rhs(object(), 0.0, None)


def test_steady_state_uses_the_sbml_rhs():
    import phoskintime.networkmodel.uncertainty.steady_state_analysis as ss

    src = inspect.getsource(ss)
    assert "rhs_value(sys, t_last, y_last)" in src and "sys.rhs(" not in src
