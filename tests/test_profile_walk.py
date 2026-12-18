"""The profile walk with restarts (phoskintime.networkmodel.uncertainty.profile_walk, KNOWN_ISSUES V44), on analytic refits."""
import json
import os

import numpy as np
import pytest

from phoskintime.networkmodel.uncertainty import profile_walk as W


def _two_valleys(tasks):
    """Profile of parameter 0 with one nuisance parameter z. Valley A (z near 0, where the reference lies) rises fast
    with x; valley B (z near 3) rises slowly. A warm start stays in A; only a restart far enough in z finds B."""
    out = []
    for t in tasks:
        x = t.value
        in_b = t.start[1] > 1.5
        cost = 0.05 * x ** 2 if in_b else 4.0 * x ** 2
        u = np.array([x, 3.0 if in_b else 0.0])
        out.append(W.Refit(cost=float(cost), u=u, ok=True))
    return out


def _walk(restarts, **kw):
    settings = W.WalkSettings(restarts=restarts, jitter=(0.5, 3.0), **kw)
    return W.walk(_two_valleys, u_ref=np.zeros(2), lower=np.array([-4.0, -4.0]), upper=np.array([4.0, 4.0]),
                  indices=[0], cost_ref=0.0, threshold=0.5, factor=1.0, seed=42, settings=settings)


def _end(res, side):
    pts = [p for p in res.points if p.side == side and p.ok]
    return max(pts, key=lambda p: abs(p.u[0]))


def test_a_warm_start_alone_stays_in_its_valley_and_restarts_leave_it():
    narrow = _walk(0)
    assert abs(_end(narrow, "above").u[0]) < 0.6  # 4 x^2 crosses 0.5 at 0.354
    wide = _walk(8)
    assert abs(_end(wide, "above").u[0]) > 2.5  # 0.05 x^2 crosses 0.5 at 3.16
    assert abs(_end(wide, "below").u[0]) > 2.5


def test_a_side_walks_until_it_crosses_or_reaches_its_bound():
    res = _walk(0)
    for side in ("below", "above"):
        pts = [p for p in res.points if p.side == side and (p.ok or not _end_ok)]
        assert len(pts) >= 2 and pts[-1].delta >= 0.5
        assert res.stopped[(0, side)] == "crossed"
    flat = W.walk(lambda ts: [W.Refit(cost=0.0, u=np.array([t.value, 0.0]), ok=True) for t in ts], u_ref=np.zeros(2),
                  lower=np.array([-4.0, -4.0]), upper=np.array([4.0, 4.0]), indices=[0], cost_ref=0.0, threshold=0.5,
                  factor=1.0, seed=1, settings=W.WalkSettings(restarts=1))
    assert flat.stopped == {(0, "below"): "bound", (0, "above"): "bound"}
    assert _end(flat, "above").u[0] == 4.0 and _end(flat, "below").u[0] == -4.0


def test_the_starts_depend_only_on_seed_parameter_side_step_and_restart():
    a = W.jitter_start(np.zeros(5), np.full(5, -9.0), np.full(5, 9.0), 0, (0.5, 2.0), seed=42, key=(3, 1, 7, 2))
    b = W.jitter_start(np.zeros(5), np.full(5, -9.0), np.full(5, 9.0), 0, (0.5, 2.0), seed=42, key=(3, 1, 7, 2))
    c = W.jitter_start(np.zeros(5), np.full(5, -9.0), np.full(5, 9.0), 0, (0.5, 2.0), seed=42, key=(3, 1, 7, 3))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    clipped = W.jitter_start(np.zeros(5), np.full(5, -0.1), np.full(5, 0.1), 0, (9.0,), seed=1, key=(0, 0, 0, 1))
    assert np.all(np.abs(clipped) <= 0.1)


def test_a_point_below_the_reference_stops_the_walk():
    def better(tasks):
        return [W.Refit(cost=-1.0 if t.value > 0.3 else t.value ** 2, u=np.array([t.value, 0.0]), ok=True)
                for t in tasks]

    kw = dict(u_ref=np.zeros(2), lower=np.array([-4.0, -4.0]), upper=np.array([4.0, 4.0]), indices=[0], cost_ref=0.0,
              threshold=100.0, factor=1.0, seed=1, settings=W.WalkSettings(restarts=1))
    res = W.walk(better, abort_below=1e-5, **kw)
    assert res.beat is not None and res.beat.delta == -1.0
    assert res.stopped[(0, "above")] == "below reference"
    assert W.walk(better, abort_below=None, **kw).beat is None  # last refinement round: every side finishes


def test_failed_refits_shorten_the_step_and_end_the_side():
    def failing(tasks):
        return [W.Refit(cost=0.0, u=np.array([t.value, 0.0]), ok=t.value <= 0.25) for t in tasks]

    res = W.walk(failing, u_ref=np.zeros(2), lower=np.array([-4.0, -4.0]), upper=np.array([4.0, 4.0]), indices=[0],
                 cost_ref=0.0, threshold=0.5, factor=1.0, seed=1, settings=W.WalkSettings(restarts=0))
    assert res.stopped[(0, "above")] == "failed"
    assert 0.2 < _end(res, "above").u[0] <= 0.25  # halved down to min_step before giving up
    assert res.stopped[(0, "below")] == "bound"


@pytest.mark.parametrize("bad", [dict(restarts=-1), dict(jitter=()), dict(min_step=0.0)])
def test_settings_are_checked(bad):
    with pytest.raises(ValueError):
        W.WalkSettings(**bad)


@pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="end-to-end runner runs: set PHOSKINTIME_E2E=1")
def test_one_worker_and_several_give_identical_profiles(tmp_path, monkeypatch):
    """Owner requirement: the seeds are per (parameter, side, step, restart), so the number of workers changes
    nothing."""
    import pandas as pd

    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import run_profiles
    from tests.synthetic_network import run_networkmodel

    out, conf, rc = run_networkmodel(tmp_path / "run")
    assert rc == 0, (tmp_path / "run" / "run.log").read_text()[-3000:]
    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", str(conf))
    one = run_profiles(out, [0, 1], cores=1, out_dir=tmp_path / "one", restarts=3)
    many = run_profiles(out, [0, 1], cores=4, out_dir=tmp_path / "many", restarts=3)
    pd.testing.assert_frame_equal(one["summary"], many["summary"], check_exact=True)
    rec = json.loads((tmp_path / "many" / "profiles" / "profile_walk.json").read_text())
    assert rec["workers"] == 4 and rec["seed"] == one["walk"]["seed"] and rec["walk"] == "restarts"
