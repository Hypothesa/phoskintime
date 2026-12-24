"""#84: the candidate designs come from the study (``[analysis.design]``) or from the run's own time grid, and a
design's predicted Fisher information is the information of a problem whose data include the design's rows
(the synthetic validation: the refit's problem on the extended data, at the same θ)."""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.uncertainty import experiment_design as ED


def test_auto_early_times_are_midpoints_of_the_first_half():
    t = [0.0, 1.0, 4.0, 16.0, 64.0]  # 4 intervals: the first 2
    assert ED.auto_early_times(t) == (0.5, 2.0)
    assert ED.auto_early_times([0.0, 2.0, 8.0]) == (1.0,)  # 2 intervals: the first
    assert ED.auto_early_times([5.0]) == ()
    assert ED.auto_early_times([-60.0, -30.0, 0.0, 10.0]) == (-45.0, -15.0)  # arithmetic where an end is <= 0


def test_auto_late_times_extend_the_last_time():
    assert ED.auto_late_times([0.0, 30.0, 960.0]) == (1920.0, 3840.0)
    assert ED.auto_late_times([0.0]) == ()


def test_the_settings_file_of_a_run(tmp_path):
    from phoskintime.networkmodel.analysis.design_report import design_settings
    from phoskintime.networkmodel.run.sections import DESIGN

    run = tmp_path / "run"
    run.mkdir()
    st, src = design_settings(run)  # no command.txt: the defaults
    assert src is None and st == {k: key.default for k, key in DESIGN.items()}
    conf = tmp_path / "study.toml"
    conf.write_text('[analysis.design]\nearly_times = [3, 1.5]\ndesigns = ["D1", "D6"]\n', encoding="utf-8")
    (run / "command.txt").write_text(f"phoskintime run --conf {conf}\n", encoding="utf-8")
    st, src = design_settings(run)  # the config the run was made with
    assert src == str(conf) and st["early_times"] == [1.5, 3.0] and st["designs"] == ["D1", "D6"]
    other = tmp_path / "other.toml"
    other.write_text("[analysis.design]\nperturbation_factor = 0.2\n", encoding="utf-8")
    st, src = design_settings(run, other)  # --conf wins
    assert src == str(other) and st["perturbation_factor"] == 0.2 and st["early_times"] == "auto"
    other.write_text("[analysis.design]\ndesigns = [\"D2\"]\n[analysis.ensemble]\nn_draws = 0\n", encoding="utf-8")
    assert design_settings(run, other)[0]["designs"] == ["D2"]  # another section's bad value is not this report's
    other.write_text("[analysis.design]\nlate_times = []\n", encoding="utf-8")
    from phoskintime.networkmodel.run.sections import SectionError

    with pytest.raises(SectionError, match="late_times"):
        design_settings(run, other)


SIGMA = {"protein": 0.1, "mrna": 0.15, "phospho": 0.12}


def _problem(tmp_path, name, protein_times):
    from tests.synthetic_network import RNA_TIMES, write_network, write_network_config

    from phoskintime.networkmodel.run import api

    folder = tmp_path / name
    paths = write_network(folder / "net", 6, seed=3, protein_times=protein_times)
    conf = write_network_config(folder / "net", paths, protein_times=protein_times, rna_times=RNA_TIMES)
    return api.problem(conf, [], work_dir=folder / "work")


@pytest.fixture(scope="module")
def two_problems(tmp_path_factory):
    from tests.synthetic_network import PROTEIN_TIMES

    tmp = tmp_path_factory.mktemp("design")
    current = _problem(tmp, "current", PROTEIN_TIMES)
    early = ED.design_times(current)["D1"]
    extended = _problem(tmp, "extended", sorted(set(PROTEIN_TIMES) | set(early)))
    return current, extended, early


def test_d1_auto_times_are_new_and_early(two_problems):
    from tests.synthetic_network import PROTEIN_TIMES

    current, _, early = two_problems
    assert early and not set(early) & set(PROTEIN_TIMES) and max(early) < np.median(PROTEIN_TIMES) * 4
    seen = ED._measured(current)  # each layer's own times, not the solver grid (RNA has 15 min, protein not)
    assert list(seen["protein"]) == list(seen["phospho"]) == PROTEIN_TIMES and 15.0 not in seen["protein"]
    assert early == ED.auto_early_times(PROTEIN_TIMES)


def test_the_prediction_is_the_information_of_the_extended_data(two_problems):
    """D1 scored on the current problem = the Fisher information of the problem whose data have D1's times."""
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import central_jacobian, sensitivity_matrix

    current, extended, early = two_problems
    theta = np.asarray(current.theta_start, float)
    assert theta.shape == np.asarray(extended.theta_start).shape
    base = sensitivity_matrix(current, theta, SIGMA)
    free = base["free"]
    rows, grid, absolute = ED.extra_rows(current, "D1", {"D1": early, "D2": ()})
    f = ED.design_rows_function(current, rows, grid, absolute=absolute)
    S_pred = np.vstack([base["S"], central_jacobian(f, theta, free) / np.asarray([SIGMA[m] for m, *_ in rows])[:, None]])
    S_ext = sensitivity_matrix(extended, theta, SIGMA)["S"]
    assert S_pred.shape == S_ext.shape
    F_cur, F_pred, F_ext = base["S"].T @ base["S"], S_pred.T @ S_pred, S_ext.T @ S_ext
    # equal up to the solver's and the finite differences' error on two output grids (measured: 1.8e-4)
    assert np.linalg.norm(F_pred - F_ext) / np.linalg.norm(F_ext) < 1e-3

    def log_det(F):  # a ridge of 1e-6 of the mean eigenvalue: the flat directions stay finite
        return np.linalg.slogdet(F + 1e-6 * np.trace(F) / len(F) * np.eye(len(F)))[1]

    gain_pred, gain_ext = log_det(F_pred) - log_det(F_cur), log_det(F_ext) - log_det(F_cur)
    assert gain_ext > 1.0 and abs(gain_pred - gain_ext) < 0.01 * gain_ext  # measured: 0.07 %


def test_scores_record_the_settings(two_problems):
    current, _, early = two_problems
    theta = np.asarray(current.theta_start, float)
    res = ED.score_designs(current, theta, SIGMA, settings={"designs": ["D1", "D2"], "early_times": [2.5],
                                                             "late_times": "auto", "perturbation_factor": 0.5})
    st = res["settings"]
    assert st["designs"] == ["D1", "D2"] and st["times"]["D1"] == [2.5] and st["times_from"] == {
        "D1": "config", "D2": "auto"}
    assert res["D1"]["times"] == [2.5] and res["D2"]["times"] == [1920.0, 3840.0]
    assert set(res) == {"current", "settings", "D1", "D2"}
