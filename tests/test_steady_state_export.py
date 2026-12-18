"""V45: under initial_condition_policy = "steady_state_all" the exported model starts from the rest state the fit uses,
so simulating model/model.xml reproduces the fit's own predictions. Runs the runner once on the synthetic network."""
import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel import sim
from tests.synthetic_network import run_networkmodel


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("v45")
    out, _conf, rc = run_networkmodel(base / "run", flags=["--initial-condition-policy", "steady_state_all"])
    assert rc == 0, (base / "run" / "run.log").read_text()[-3000:]
    return out


def test_the_fitted_model_reproduces_the_fit_from_its_rest_state(run):
    model = sim.load(run)
    traj = pd.read_csv(run / "model_trajectories.csv")
    protein = traj[traj.type == "Protein"]
    times = sorted(set(protein.time) | {0.0})
    res = sim.simulate(model, sim.preset("timecourse", model, times=times)).trajectories
    worst = 0.0
    for gene, group in protein.groupby("protein"):
        got = res[res.variable == f"Ptotal_{sim.model.sbml_id(gene)}"].set_index("time")["fold_change"]
        worst = max(worst, float(np.max(np.abs(got.loc[group.time].to_numpy() / group.fc_pred.to_numpy() - 1.0))))
    assert worst < 1e-5


def test_the_time_resolved_export_agrees_with_the_fit(run, tmp_path):
    import json

    from phoskintime.networkmodel.sim.time_resolved import export_time_resolved

    out = export_time_resolved(run, out_dir=tmp_path / "tr")
    assert json.loads((out / "metadata.json").read_text())["fit_check"]["within_bound"]
