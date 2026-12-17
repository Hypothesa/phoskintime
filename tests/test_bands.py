"""The error-band kernels: both routes, against answers known without them.

The point of these is that neither kernel is checked against the other alone. A linear model is the one case
where the delta method is *exact*, so on a linear-Gaussian problem both routes must agree with each other and
with the closed form -- which pins A's percentiles, B's propagation and the covariance all at once.
"""
import json

import numpy as np
import pytest

from phoskintime.networkmodel.sim import bands as B


@pytest.fixture()
def log_coordinate():
    """Put the process in the log coordinate and put it back.

    `phoskintime.networkmodel.parameterisation` holds the mode globally per process, so a test that sets it
    and walks away changes what every later test differentiates in.
    """
    from phoskintime.networkmodel import parameterisation as coordinate

    before = coordinate.get_mode()
    coordinate.set_mode("log")
    try:
        yield coordinate
    finally:
        coordinate.set_mode(before)


def test_the_normal_quantile_is_the_one_everybody_quotes():
    assert B.z_for(0.9) == pytest.approx(1.6448536269514722)
    assert B.z_for(0.95) == pytest.approx(1.959963984540054)
    for bad in (0.0, 1.0, -0.1, 1.2):
        with pytest.raises(B.BandError):
            B.z_for(bad)


def test_central_differences_find_the_jacobian_of_a_known_function():
    """y(t, theta) = theta0 * exp(-theta1 * t), whose derivatives are on paper."""
    t = np.linspace(0.0, 5.0, 40)

    def simulate(theta):
        return {"y": theta[0] * np.exp(-theta[1] * t), "flat": np.full_like(t, theta[2])}

    theta = np.array([2.0, 0.3, 7.0])
    free = np.array([True, True, True])
    got = B.jacobian(simulate, theta, free)
    exact = np.stack([np.exp(-theta[1] * t),                      # d/dtheta0
                      -theta[0] * t * np.exp(-theta[1] * t),      # d/dtheta1
                      np.zeros_like(t)], axis=1)                  # d/dtheta2
    assert got["y"].shape == (40, 3)
    assert np.allclose(got["y"], exact, rtol=1e-5, atol=1e-7)
    # the flat curve depends on the third coordinate alone, and exactly linearly
    assert np.allclose(got["flat"][:, 2], 1.0)
    assert np.allclose(got["flat"][:, :2], 0.0)


def test_only_the_free_coordinates_are_differentiated():
    t = np.linspace(0.0, 1.0, 5)
    seen = []

    def simulate(theta):
        seen.append(theta.copy())
        return {"y": theta[0] * t + theta[1]}

    got = B.jacobian(simulate, np.array([1.0, 2.0, 3.0]), np.array([True, False, True]))
    assert got["y"].shape == (5, 2), "a fixed coordinate still got a column"
    assert len(seen) == 1 + 2 * 2, "a fixed coordinate was simulated anyway"


def test_the_delta_band_is_exact_for_a_linear_model():
    """y = A theta exactly, so Var[y] = A Sigma A^T with no approximation left to make."""
    rng = np.random.default_rng(7)
    nt, k = 12, 5
    A = rng.standard_normal((nt, k))
    root = rng.standard_normal((k, k))
    cov = root @ root.T
    theta = rng.standard_normal(k)
    y = A @ theta
    low, mid, high = B.delta_band(y, A, cov, level=0.9, log_state=False)
    sd = np.sqrt(np.einsum("ti,ij,tj->t", A, cov, A))
    z = B.z_for(0.9)
    assert np.allclose(mid, y)
    assert np.allclose(low, y - z * sd)
    assert np.allclose(high, y + z * sd)
    assert np.all(high >= low)


def test_the_two_routes_agree_where_the_delta_method_is_exact():
    """A against B on a linear-Gaussian problem: the one place both must give the same answer.

    If the ensemble's percentiles and the propagated variance disagree here, one of them is wrong -- there is
    no modelling error left to blame, because a linear map of a Gaussian is Gaussian.
    """
    rng = np.random.default_rng(11)
    nt, k, m = 10, 4, 20000
    A = rng.standard_normal((nt, k))
    root = rng.standard_normal((k, k))
    cov = root @ root.T
    theta = rng.standard_normal(k)

    draws = rng.multivariate_normal(theta, cov, size=m)
    curves = np.einsum("tk,mk->mt", A, draws)
    a_low, a_mid, a_high = B.percentile_band(curves, level=0.9)
    b_low, b_mid, b_high = B.delta_band(A @ theta, A, cov, level=0.9, log_state=False)

    width = b_high - b_low
    assert np.allclose(a_mid, b_mid, atol=0.05 * width)
    assert np.allclose(a_low, b_low, rtol=0.0, atol=0.05 * width)
    assert np.allclose(a_high, b_high, rtol=0.0, atol=0.05 * width)


def test_the_percentile_band_brackets_the_median_and_survives_gaps():
    y = np.array([[1.0, 2.0, np.nan, 4.0],
                  [2.0, 3.0, np.nan, 5.0],
                  [3.0, 4.0, 1.0, np.inf]])
    low, mid, high = B.percentile_band(y, level=0.9)
    assert np.all(low[:2] <= mid[:2]) and np.all(mid[:2] <= high[:2])
    assert np.isnan(low[2]), "one finite member is not a band"
    assert np.isfinite(mid[3]), "an infinite member should not poison the whole time point"
    with pytest.raises(B.BandError):
        B.percentile_band(np.array([[1.0, 2.0]]))


def test_the_log_state_band_stays_positive_where_the_symmetric_one_would_not():
    """A fold change is positive; a band two standard deviations wide around 1 is not, unless it is taken in log."""
    y = np.array([1.0, 1.0, 1.0])
    jac = np.array([[1.0], [1.0], [1.0]])
    cov = np.array([[1.0]])                      # sd = 1 against a value of 1
    plain_low, _, _ = B.delta_band(y, jac, cov, log_state=False)
    log_low, _, log_high = B.delta_band(y, jac, cov, log_state=True)
    assert np.all(plain_low < 0.0), "the test is pointless unless the symmetric band goes negative"
    assert np.all(log_low > 0.0)
    assert np.all(log_high > y)
    # the log band is asymmetric about the curve, multiplicatively symmetric instead
    assert np.allclose(log_low * log_high, y * y)


def test_a_shrunk_covariance_is_usable_where_the_plain_one_is_singular():
    """Five members in 308 dimensions span four directions: the plain covariance has a null space to fall into."""
    rng = np.random.default_rng(3)
    thetas = rng.standard_normal((5, 40))
    plain = B.covariance(thetas, shrink=0.0)
    shrunk = B.covariance(thetas, shrink=0.1)
    assert np.linalg.matrix_rank(plain) <= 4
    assert np.linalg.matrix_rank(shrunk) == 40
    assert np.allclose(np.diag(plain), np.diag(shrunk)), "shrinking must not move the variances"
    assert np.allclose(shrunk, shrunk.T)
    assert np.all(np.linalg.eigvalsh(shrunk) > 0)
    with pytest.raises(B.BandError):
        B.covariance(thetas[:1])
    with pytest.raises(B.BandError):
        B.covariance(thetas, shrink=1.5)


def test_only_the_coordinates_that_move_are_kept():
    """A fixed parameter has zero variance, and no shrinking lifts a zero: it must be dropped, not shrunk."""
    ens = np.array([[1.0, 5.0, 2.0],
                    [1.0, 6.0, 3.0],
                    [1.0, 7.0, 9.0]])
    mask = B.varying(ens)
    assert mask.tolist() == [False, True, True]
    full = B.covariance(ens, shrink=0.1)
    assert np.linalg.eigvalsh(full).min() == pytest.approx(0.0, abs=1e-12), "the fixed column keeps a null space"
    sub = B.covariance(ens[:, mask], shrink=0.1)
    assert np.all(np.linalg.eigvalsh(sub) > 0), "dropping the fixed column should make it positive definite"
    with pytest.raises(B.BandError):
        B.varying(np.array([1.0, 2.0]))


def _run(tmp_path, *, successes=("True", "True", "False"), names=("a", "b")):
    run = tmp_path / "run"
    (run / "model_spec").mkdir(parents=True)
    (run / "optimization").mkdir(parents=True)
    (run / "model_spec" / "spec.json").write_text(json.dumps({"parameter_names": list(names)}), encoding="utf-8")
    np.save(run / "model_spec" / "theta_hat.npy", np.arange(len(names), dtype=float))
    np.save(run / "model_spec" / "fixed_mask.npy", np.zeros(len(names), dtype=bool))
    head = "start_id,seed,success," + ",".join(names) + ",selected_best\n"
    rows = "".join(f"{i},{i},{ok}," + ",".join(str(float(i + j)) for j in range(len(names))) + ",False\n"
                   for i, ok in enumerate(successes))
    (run / "optimization" / "multistart_parameters.csv").write_text(head + rows, encoding="utf-8")
    return run


def test_the_ensemble_is_read_in_the_order_of_the_parameter_names(tmp_path):
    run = _run(tmp_path, names=("b", "a"))     # deliberately not alphabetical: the spec's order is the order
    theta_hat, thetas, names, free = B.read_ensemble(run)
    assert names == ["b", "a"]
    assert thetas.shape == (2, 2), "the start the optimiser abandoned was kept"
    assert np.allclose(thetas, [[0.0, 1.0], [1.0, 2.0]])
    assert theta_hat.shape == (2,) and free.tolist() == [True, True]
    everything = B.read_ensemble(run, converged_only=False)[1]
    assert everything.shape == (3, 2)


def test_a_run_without_a_multistart_says_so_instead_of_inventing_a_band(tmp_path):
    run = _run(tmp_path)
    (run / "optimization" / "multistart_parameters.csv").unlink()
    with pytest.raises(B.BandError, match="multistart_parameters"):
        B.read_ensemble(run)
    run2 = _run(tmp_path / "two", successes=("True", "False", "False"))
    with pytest.raises(B.BandError, match="at least two"):
        B.read_ensemble(run2)


def test_the_ensemble_curves_come_back_one_row_per_member():
    t = np.linspace(0.0, 1.0, 6)
    thetas = np.array([[1.0, 0.0], [2.0, 0.5], [3.0, 1.0]])
    got = B.ensemble_curves(lambda th: {"y": th[0] * np.exp(-th[1] * t)}, thetas)
    assert got["y"].shape == (3, 6)
    assert np.allclose(got["y"][0], 1.0)
    assert np.allclose(got["y"][2], 3.0 * np.exp(-t))
    with pytest.raises(B.BandError):
        B.ensemble_curves(lambda th: {"y" if th[0] == 1.0 else "z": t}, thetas)


def _sbml(tmp_path, ids=("k1", "k2", "k3")):
    """A model with a few parameters and nothing else, for the distrib writer."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId("tiny")
    for i, pid in enumerate(ids, start=1):
        p = model.createParameter()
        p.setId(pid)
        p.setValue(float(i))
        p.setConstant(True)
    path = tmp_path / "tiny.xml"
    assert libsbml.writeSBMLToFile(doc, str(path)) == 1
    return path


def test_the_formulas_are_lognormal_for_positive_parameters():
    import pandas as pd

    frame = pd.DataFrame({"k1": [1.0, 2.0, 4.0],         # positive: lognormal
                          "k2": [-1.0, 0.0, 1.0],        # straddles zero: normal
                          "k3": [5.0, 5.0, 5.0]})        # fixed: no distribution at all
    got = B.distribution_formulas(frame)
    assert set(got) == {"k1", "k2"}, "a parameter that does not move was given a distribution"
    assert got["k1"].startswith("lognormal(")
    assert got["k2"].startswith("normal(")
    # the lognormal's mu is the mean of the logs, not the log of the mean
    mu = float(got["k1"][len("lognormal("):].split(",")[0])
    assert mu == pytest.approx(np.log([1.0, 2.0, 4.0]).mean())


def test_the_distributions_round_trip_through_sbmlsim(tmp_path):
    """Written by us, read back by the library that will sample them -- the only check that matters."""
    from sbmlsim.simulation.sampling import parameter_distributions
    from sbmlsim.simulation.sampling.model_distributions import uncertainty_name

    src = _sbml(tmp_path)
    dst = tmp_path / "with_distrib.xml"
    formulas = {"k1": "lognormal(0.5, 0.25)", "k2": "normal(2.0, 0.5)"}
    assert B.write_distributions(src, dst, formulas, name="multistart") == 2
    back = parameter_distributions(dst)
    assert set(back) == {"k1", "k2"}
    assert uncertainty_name(dst) == "multistart", "a band carries no provenance"
    # the input is a record and is never touched
    assert not parameter_distributions(src)
    with pytest.raises(B.BandError, match="no parameter"):
        B.write_distributions(src, tmp_path / "x.xml", {"nope": "normal(1, 1)"})


def test_a_model_with_distributions_declares_the_namespace_the_panels_look_for(tmp_path):
    """`panels.model_uncertainty` keys off the distrib namespace URI, so the writer must emit it."""
    from phoskintime.networkmodel.app import panels as P

    dst = tmp_path / "ns.xml"
    B.write_distributions(_sbml(tmp_path), dst, {"k1": "lognormal(0.0, 0.1)"})
    assert P.DISTRIB_NS in dst.read_text(encoding="utf-8")
    assert P.model_uncertainty(None, carries=True) is not None
    assert P.model_uncertainty(None, carries=False) is None


def test_a_run_without_an_ensemble_gets_no_band_instead_of_a_made_up_one(tmp_path):
    from phoskintime.networkmodel.sim import panels_bundle

    assert panels_bundle.write_bands(None, tmp_path / "nothing.xml") == 0
    empty = tmp_path / "bare"
    empty.mkdir()
    assert panels_bundle.write_bands(empty, _sbml(tmp_path)) == 0


def _bundle_json(tmp_path, parameters, rows):
    """A bundle.json with one panel that carries an uncertainty block of `rows` draws."""
    d = tmp_path / "bundle"
    d.mkdir()
    payload = {"answers": {"default": {"panels": {
        "p1": {"run": {"uncertainty": {"fit": "multistart", "level": 0.9, "parameters": list(parameters),
                                       "draws": [[0.0] * len(parameters) for _ in range(rows)]}}},
        "p2": {"run": {}},                      # a panel with no band at all
    }}}}
    (d / "bundle.json").write_text(json.dumps(payload), encoding="utf-8")
    return d


def test_the_bundle_draws_become_the_ensembles_own_rows(tmp_path):
    """The export draws from independent marginals; the ensemble's rows carry the correlation that makes the
    band narrow. Measured on the TNBC run, the independent band was 59-120x the correlated one."""
    from phoskintime.networkmodel.sim import panels_bundle

    run = _run(tmp_path, successes=("True",) * 4, names=("c_k[EGFR]", "c_k[MAPK1]"))
    bundle = _bundle_json(tmp_path, ["ck_EGFR", "ck_MAPK1"], rows=3)
    assert panels_bundle.seed_ensemble_draws(bundle, run) == 1

    got = json.loads((bundle / "bundle.json").read_text())
    block = got["answers"]["default"]["panels"]["p1"]["run"]["uncertainty"]
    assert len(block["draws"]) == 3, "the number of draws the block asked for must not change"
    assert block["fit"] == "multistart ensemble", "the band no longer says where it came from"
    assert all(row != [0.0, 0.0] for row in block["draws"]), "the placeholder rows were never replaced"
    # the rows must be rows of the ensemble, not a product of its marginals: each one as it was simulated
    ensemble = {tuple(r) for r in B.multistart_draws(run)[["ck_EGFR", "ck_MAPK1"]].to_numpy().tolist()}
    assert {tuple(r) for r in block["draws"]} <= ensemble
    assert "uncertainty" not in got["answers"]["default"]["panels"]["p2"]["run"]


def test_a_block_the_ensemble_cannot_cover_is_left_exactly_as_it_was(tmp_path):
    """Half an ensemble is worse than none: a band of mixed provenance would be silently wrong."""
    from phoskintime.networkmodel.sim import panels_bundle

    run = _run(tmp_path, successes=("True", "True"), names=("c_k[EGFR]",))
    bundle = _bundle_json(tmp_path, ["ck_EGFR", "ck_NOT_IN_THE_RUN"], rows=2)
    before = (bundle / "bundle.json").read_text()
    assert panels_bundle.seed_ensemble_draws(bundle, run) == 0
    assert (bundle / "bundle.json").read_text() == before
    # and a run with no ensemble at all leaves it alone too
    assert panels_bundle.seed_ensemble_draws(bundle, tmp_path / "nowhere") == 0
    assert panels_bundle.seed_ensemble_draws(bundle, None) == 0


def test_the_sparse_jacobian_matches_the_dense_one_and_skips_dead_columns(log_coordinate):
    """Same differences as `central_jacobian`, minus the columns that are structurally zero.

    The screen keeps a column whose difference is *exactly* zero out of the fine pass. Exact zeros are
    structural -- a curve of one gene cannot depend on another gene's parameter -- while a small-but-nonzero
    column is a real sensitivity and must survive.
    """
    from phoskintime.networkmodel.sensitivity_matrix import central_jacobian

    t = np.linspace(0.0, 4.0, 9)
    calls = {"fine": 0, "screen": 0}

    def fun(raw):
        calls["fine"] += 1
        k = np.exp(raw)
        return k[0] * np.exp(-k[1] * t) + 1e-9 * k[2]      # k[3] appears nowhere: a dead column

    def screen(raw):
        calls["screen"] += 1
        k = np.exp(raw)
        return np.array([k[0] * np.exp(-k[1] * 1.0) + 1e-9 * k[2]])

    theta = np.log(np.array([2.0, 0.3, 1.0, 5.0]))
    free = np.array([True, True, True, True])

    dense = central_jacobian(fun, theta, free)
    calls["fine"] = 0
    sparse, kept, screened = B.sparse_jacobian(fun, theta, free, screen=screen)

    assert screened == 1, "the parameter the function ignores was not screened out"
    assert kept.tolist() == [0, 1, 2]
    assert calls["fine"] == 2 * 3, "the fine pass differenced a column the screen had already killed"
    assert calls["screen"] == 2 * 4
    # the kept columns are the dense ones, to the last bit: the screen changes what is computed, not how
    assert np.allclose(sparse, dense[:, kept], rtol=0, atol=0)
    # the tiny-but-real third column survives
    assert np.any(sparse[:, 2] != 0.0)


def test_the_jacobian_map_hook_is_used_and_serial_by_default(log_coordinate):
    """Parallelism is opt-in: `solve` mutates the problem in place, so a default thread pool would race it."""
    seen = {"n": 0}

    def map_fn(worker, items):
        seen["n"] += 1
        return [worker(i) for i in items]

    fun = lambda raw: np.exp(raw)[:2]
    theta = np.log(np.array([1.0, 2.0]))
    B.sparse_jacobian(fun, theta, np.array([True, True]))
    assert seen["n"] == 0, "the default must not reach for a pool"
    B.sparse_jacobian(fun, theta, np.array([True, True]), map_fn=map_fn)
    assert seen["n"] == 1
    with pytest.raises(B.BandError, match="no free parameter"):
        B.sparse_jacobian(fun, theta, np.array([False, False]))


def test_a_run_without_a_posterior_says_what_to_run(tmp_path):
    """The covariance of the fit is a step of the fit, not something this module can conjure."""
    run = tmp_path / "run"
    (run / "posterior").mkdir(parents=True)
    with pytest.raises(B.BandError, match="posterior.json"):
        B.posterior_covariance(run)
    try:
        B.posterior_covariance(run)
    except B.BandError as e:
        assert "run_posterior" in str(e), "the message does not name what writes it"
        assert "log_fc_gaussian" in str(e), "the message does not name the blocker"
