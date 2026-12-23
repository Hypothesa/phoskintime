"""The fit engines (phoskintime.networkmodel.fit.ENGINES): each fit_engine choice has its module, and the scipy engine
(#109) takes the sbmlsim engine's refusals plus algorithms other than least squares."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from phoskintime.networkmodel import fit
from phoskintime.networkmodel.run.options import OPTIONS


def test_every_engine_choice_has_a_module_with_its_entry_points():
    choices = next(o for o in OPTIONS if o.key == "fit_engine").choices
    assert set(choices) == set(fit.ENGINES)
    for name in ("sbmlsim", "scipy"):  # pypesto needs the amici environment
        module = fit.engine(name)
        assert callable(module.fit) and callable(module.unsupported) and module.RUNS_DIR.startswith("optimization/")
    assert fit.engine("scipy").RUNS_DIR != fit.engine("sbmlsim").RUNS_DIR
    with pytest.raises(KeyError):
        fit.engine("jax")


@pytest.mark.parametrize("algorithm, refused", [("least_square", False), ("differential_evolution", True)])
def test_the_scipy_engine_fits_least_squares_only(monkeypatch, algorithm, refused):
    from phoskintime.networkmodel.fit import fit_scipy, fit_sbmlsim

    monkeypatch.setattr(fit_sbmlsim, "unsupported", lambda problem_def, eff: [])
    why = fit_scipy.unsupported(SimpleNamespace(), {"options": {"fit_algorithm": algorithm}})
    assert bool(why) is refused and (not refused or "least_square" in why[0])
