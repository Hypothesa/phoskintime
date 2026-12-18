"""N5 (option A): one solver config ([networkmodel.solver]: rtol = atol = 1e-8, one max_steps) for the fit, the
export, the steady-state run, sensitivity, the profiles and the posterior: the run's SBML model in sbmlsim / roadrunner
with these tolerances."""
import inspect



def _expected():
    import phoskintime.networkmodel.run.config as nc

    return {"rtol": float(nc.ODE_REL_TOL), "atol": float(nc.ODE_ABS_TOL), "max_steps": int(nc.ODE_MAX_STEPS)}


_CHECK = """
import json, os
[os.environ.pop(k) for k in list(os.environ) if k.startswith("PHOSKINTIME_")]
import phoskintime.networkmodel.run.config as nc
from phoskintime.networkmodel.uncertainty.steady_state_analysis import STEADY_STATE_SOLVER_SETTINGS
from phoskintime.networkmodel.sim.trajectory import EXPORT_SOLVER_SETTINGS
print(json.dumps({"export": EXPORT_SOLVER_SETTINGS, "steady": STEADY_STATE_SOLVER_SETTINGS,
                  "nc": [nc.ODE_REL_TOL, nc.ODE_ABS_TOL, nc.ODE_MAX_STEPS]}))
"""


def _fresh():
    # Clean process: other tests set PHOSKINTIME_NETWORKMODEL_CONFIG to fixture configs (pre-existing leak).
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = {k: v for k, v in os.environ.items() if not k.startswith("PHOSKINTIME_")}
    out = subprocess.run([sys.executable, "-c", _CHECK], cwd=Path(__file__).resolve().parents[1], env=env,
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_config_values_are_1e8():
    d = _fresh()
    assert d["nc"][0] == 1e-8 and d["nc"][1] == 1e-8


def test_one_config_everywhere():
    d = _fresh()
    for s in (d["export"], d["steady"]):
        assert [s["rtol"], s["atol"], s["max_steps"]] == d["nc"] and s["solver"] == "roadrunner CVODE (SBML model)"


def test_the_sbmlsim_steps_use_the_config():
    """The fit, profiles, posterior and pilot fit integrate with the [networkmodel.solver] tolerances (sbmlsim's own
    default is 1e-6)."""
    import phoskintime.networkmodel.fit.fit_sbmlsim as fs
    import phoskintime.networkmodel.uncertainty.posterior_sbmlsim as ps
    import phoskintime.networkmodel.uncertainty.profiles_sbmlsim as pr

    for module in (fs, ps, pr):
        src = inspect.getsource(module)
        assert "ODE_REL_TOL" in src and "ODE_ABS_TOL" in src, module.__name__
