"""N10: System.rhs is retired; diagnostics use the right-hand side of the System's SBML model (rhs_value); numba
kernels stay as test oracles."""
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


def test_numba_kernels_still_available_as_oracles():
    from phoskintime.networkmodel.model.models import combinatorial_rhs, distributive_rhs, sequential_rhs  # noqa: F401
