"""S and K read from the System's SBML model (the mechanism file's [[assignments]]) equal v0.7.1's Python
arithmetic, S = W (c_k * drive), to 1e-12 relative: at the kinase knots (``S_rates_picked.csv``) and at the steady
state (``steady_state_S_all.csv``, ``steady_state_kinase_drive.csv``). The last-bit differences are counted, not
hidden (owner decision 2026-12-19: 1e-12 relative is the tolerance)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests import cov_analysis_helpers as H

RTOL = 1e-12


@pytest.fixture(scope="module")
def system():
    problem = H.synthetic_problem()
    H.at_theta_hat(problem)
    return problem.sys, problem.sys.idx


def _ulps(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return np.abs(a.view(np.int64) - b.view(np.int64))


def test_the_rates_at_the_knots_are_v071s(tmp_path, system):
    from phoskintime.networkmodel.run.export import export_S_rates

    sys_, idx = system
    grid = np.asarray(sys_.kin_grid, float)
    want = sys_.W_global @ (np.asarray(sys_.kin.Kmat, float) * np.asarray(sys_.c_k, float)[:, None])
    wide = export_S_rates(sys_, idx, str(tmp_path), filename="w.csv", long=False)
    got = wide.iloc[:, 2:].to_numpy()
    assert got.shape == (want.shape[0], grid.size)
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=0)
    print(f"S at the knots: {int((_ulps(got, want) > 0).sum())} of {got.size} values differ in the last bits "
          f"(max {int(_ulps(got, want).max())} ulp)")


def test_the_steady_state_tables_are_v071s(tmp_path, system):
    from phoskintime.networkmodel.uncertainty import steady_state_analysis as SSA

    sys_, idx = system
    t, Y = SSA.simulate_until_steady(sys_, t_max=500.0, n_points=40)
    SSA.plot_steady_state_all(t, Y, sys_, idx, str(tmp_path))
    d = tmp_path / "steady_state_summary"
    Kt = np.asarray(sys_.kin.eval(float(t[-1])), float) * np.asarray(sys_.c_k, float)
    S_all = np.asarray(sys_.W_global.dot(Kt))
    got_S = pd.read_csv(d / "steady_state_S_all.csv")["S_all"].to_numpy()
    np.testing.assert_allclose(got_S, S_all, rtol=RTOL, atol=0)
    kin = pd.read_csv(d / "steady_state_kinase_drive.csv").set_index("kinase").loc[list(idx.kinases)]
    np.testing.assert_allclose(kin["Kt"], Kt, rtol=RTOL, atol=0)
    print(f"steady state: S_all {int((_ulps(got_S, S_all) > 0).sum())} of {got_S.size}, "
          f"Kt {int((_ulps(kin['Kt'], Kt) > 0).sum())} of {Kt.size} differ in the last bits")


def test_assignment_ids_follow_the_index(system):
    from phoskintime.networkmodel.run.export import assignment_ids, exported_assignments

    sys_, idx = system
    assert assignment_ids(idx, "K", "kinase") == [f"Kt_{k}" for k in idx.kinases]
    assert len(assignment_ids(idx, "S", "site")) == sys_.W_global.shape[0]
    assert [a.id for a in exported_assignments(sys_)] == ["S", "synth"]
