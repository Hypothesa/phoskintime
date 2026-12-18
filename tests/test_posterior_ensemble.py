"""phoskintime.networkmodel.analysis.posterior_ensemble (UPSTREAM_ZEUS_MCMC_PLAN sections 4 and 8).

Unit tests need no run: the grid (t = 0, log and linear spacing), the quantile bands, chunked tables equal to one
pass, the draw selection and the raw θ of the draws, the vectorised observables against the fit's, the PCA, the
draw sources and the registries. The end-to-end test (PHOSKINTIME_E2E=1) builds a synthetic run with a Laplace
posterior and runs the ensemble with source "laplace", 1 h, 200 points, 5 draws, every output, protein A; the
100 000-point chunking test also needs PHOSKINTIME_SLOW=1.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.analysis import posterior_ensemble as pe

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------ grid

def test_linear_grid_spans_the_horizon_from_t0():
    g = pe.time_grid(0.0, 60.0, 7, "linear")
    assert g.size == 7 and g[0] == 0.0 and g[-1] == pytest.approx(60.0)
    assert np.allclose(np.diff(g), 10.0)


def test_log_grid_keeps_t0_and_is_log_spaced_after_it():
    g = pe.time_grid(0.0, 4320.0, 200, "log", first_positive=0.5)
    assert g.size == 200 and g[0] == 0.0 and g[1] == pytest.approx(0.5) and g[-1] == 4320.0
    assert np.all(np.diff(g) > 0)
    r = np.diff(np.log(g[1:]))
    assert np.allclose(r, r[0])


def test_log_grid_from_a_nonzero_start_and_edge_cases():
    g = pe.time_grid(-10.0, 100.0, 50, "log", first_positive=1.0)
    assert g[0] == -10.0 and g[1] == pytest.approx(-9.0) and g[-1] == pytest.approx(90.0)
    assert list(pe.time_grid(0.0, 60.0, 2, "log", first_positive=0.5)) == [0.0, 60.0]
    g = pe.time_grid(0.0, 60.0, 10, "log", first_positive=600.0)  # first data time past the horizon
    assert g[1] == pytest.approx(60.0 * 1e-4) and g[-1] == 60.0
    g = pe.time_grid(0.0, 60.0, 10, "log")
    assert np.all(np.diff(g) > 0)
    with pytest.raises(pe.EnsembleError):
        pe.time_grid(0.0, 0.0, 10, "log")
    with pytest.raises(pe.EnsembleError):
        pe.time_grid(0.0, 60.0, 10, "cubic")


def test_chunks_cover_the_grid_once():
    for n, size in ((10, 3), (10, 10), (10, 20), (100000, 10000)):
        parts = pe.chunks(n, size)
        idx = np.concatenate([np.arange(n)[s] for s in parts])
        assert np.array_equal(idx, np.arange(n)) and max(s.stop - s.start for s in parts) <= size


# ------------------------------------------------------------------------------------------------ bands

def test_quantile_band_ignores_failed_draws():
    v = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan], [5.0, 6.0]])
    q = pe.quantile_band(v, [0.0, 0.5, 1.0])
    assert np.allclose(q, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


def test_chunked_band_tables_equal_one_pass():
    rng = np.random.default_rng(0)
    T, D, S = 1003, 17, 3
    times = np.linspace(0, 60, T)
    best, draws = rng.normal(size=(T, S)), rng.lognormal(size=(D, T, S))
    names, qs = ["mRNA", "protein", "site S_1"], [0.025, 0.5, 0.975]
    one = pe.band_frame(times, best, draws, names, qs)
    parts = pd.concat([pe.band_frame(times[s], best[s], draws[:, s], names, qs) for s in pe.chunks(T, 100)],
                      ignore_index=True)
    pd.testing.assert_frame_equal(one, parts)
    assert list(one.columns[:4]) == ["time_min", "time_h", "mRNA__best_fit", "mRNA__q0.025"]


# ------------------------------------------------------------------------------------------------ draws

def test_select_draws_is_seeded_and_capped():
    a = pe.select_draws(100, 5, 3)
    assert np.array_equal(a, pe.select_draws(100, 5, 3)) and len(set(a)) == 5 and np.all(np.diff(a) > 0)
    assert not np.array_equal(a, pe.select_draws(100, 5, 4))
    assert np.array_equal(pe.select_draws(4, 10, 0), np.arange(4))
    with pytest.raises(pe.EnsembleError):
        pe.select_draws(0, 3, 0)


def test_draws_replace_only_the_sampled_parameters():
    names = ["A_i[A]", "B_i[A]", "c_k[K1]", "sigma[protein]"]
    hat = np.array([0.1, 0.2, 0.3, 0.4])
    df = pd.DataFrame({"chain": [0, 0, 1], "B_i[A]": [1.0, 2.0, 3.0], "ln B_i[A]": np.log([1.0, 2.0, 3.0])})
    raw, cols = pe.draws_to_raw(df, [0, 2], names, hat, np.log)
    assert cols == ["B_i[A]"]
    assert np.allclose(raw[:, [0, 2, 3]], hat[[0, 2, 3]]) and np.allclose(raw[:, 1], np.log([1.0, 3.0]))
    with pytest.raises(pe.EnsembleError):
        pe.draws_to_raw(pd.DataFrame({"chain": [0], "nope": [1.0]}), [0], names, hat, np.log)


# ------------------------------------------------------------------------------------------------ observables

@pytest.mark.parametrize("layout", ["standard", "sequential", "combinatorial"])
def test_dense_observables_equal_the_fits(layout):
    from phoskintime.networkmodel.fit.objective_np import _observable

    rng = np.random.default_rng(1)
    n_sites = 3
    count = (1 << n_sites) if layout == "combinatorial" else n_sites
    off = 2
    width = off + 1 + count + (0 if layout == "combinatorial" else 1)
    Y = rng.lognormal(size=(9, width))
    b = 4
    for layer, sites in (("mrna", [0]), ("protein", [0]), ("phospho", range(n_sites))):
        for site in sites:
            v = pe.state_value(Y, off, count, n_sites, layer, site, layout)
            fc = pe.fold(v, pe.state_value(Y[b:b + 1], off, count, n_sites, layer, site, layout))
            ref = [_observable(Y, off, count, n_sites, t, b, layer=layer, site=site, layout=layout, normalise=True)
                   for t in range(Y.shape[0])]
            assert np.allclose(fc, ref, rtol=0, atol=1e-14), (layer, site)


def test_pca_projects_the_fit_onto_its_own_axes():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 1, 200)[:, None]
    X = np.hstack([np.sin(3 * t), np.cos(2 * t), t ** 2, np.full_like(t, 5.0)]) + 1e-3 * rng.normal(size=(200, 4))
    X[:, 3] = 5.0  # a constant state is left out
    center, std, variable, basis, explained = pe.pca_basis(X)
    assert not variable[3] and explained.sum() == pytest.approx(1.0, abs=0.02)
    pcs = pe.project(X, center, std, variable, basis)
    assert pcs.shape == (200, 3) and np.allclose(pcs.mean(axis=0), 0, atol=1e-10)
    assert np.all(np.diff(pcs.var(axis=0)) <= 1e-12)


# ------------------------------------------------------------------------------------------------ run files

def test_draw_sources_refuse_a_protein_without_mcmc_draws(tmp_path):
    (tmp_path / "mcmc" / "A").mkdir(parents=True)
    (tmp_path / "mcmc" / "A" / "posterior_samples.csv").write_text("chain\n0\n")
    out = pe.draw_sources(tmp_path, "mcmc", ["A"])
    assert list(out.values()) == [["A"]]
    with pytest.raises(pe.EnsembleError, match="mcmc.*B"):
        pe.draw_sources(tmp_path, "mcmc", ["A", "B"])
    with pytest.raises(pe.EnsembleError, match="laplace"):
        pe.draw_sources(tmp_path, "laplace", ["A"])
    (tmp_path / "mcmc" / "network").mkdir()
    (tmp_path / "mcmc" / "network" / "posterior_samples.csv").write_text("chain\n0\n")
    out = pe.draw_sources(tmp_path, "mcmc", ["A", "B"])
    assert sorted(sum(out.values(), [])) == ["A", "B"] and len(out) == 2


def test_run_config_resolution(tmp_path, monkeypatch):
    monkeypatch.delenv("PHOSKINTIME_NETWORKMODEL_CONFIG", raising=False)
    conf = tmp_path / "ens.toml"
    run_conf = tmp_path / "run.toml"
    run_conf.write_text("")
    assert pe.run_config(tmp_path, None, conf) == conf
    (tmp_path / "command.txt").write_text(f"runner.py --conf {run_conf} --seed 3")
    assert pe.run_config(tmp_path, None, conf) == run_conf
    monkeypatch.setenv("PHOSKINTIME_NETWORKMODEL_CONFIG", "/x/env.toml")
    assert pe.run_config(tmp_path, None, conf) == Path("/x/env.toml")
    assert pe.run_config(tmp_path, "/x/explicit.toml", conf) == Path("/x/explicit.toml")


def test_the_analysis_is_registered_for_the_command_line_and_the_app(tmp_path):
    from phoskintime.networkmodel.analysis import ANALYSES
    from phoskintime.networkmodel.app import backend

    assert ANALYSES["ensemble"][0] == "phoskintime.networkmodel.analysis.posterior_ensemble"
    assert backend.RUN_ANALYSES["ensemble"][0] == "analysis"
    argv = backend.analysis_argv("ensemble", tmp_path, tmp_path / "analysis" / "ensemble", tmp_path / "c.toml")
    a = pe.build_parser().parse_args(argv)
    assert Path(a.run) == tmp_path and Path(a.conf) == tmp_path / "c.toml"


# ------------------------------------------------------------------------------------------------ end to end

E2E = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1", reason="runs the runner: PHOSKINTIME_E2E=1")
SLOW = pytest.mark.skipif(os.environ.get("PHOSKINTIME_E2E") != "1" or os.environ.get("PHOSKINTIME_SLOW") != "1",
                          reason="100 000 points: PHOSKINTIME_E2E=1 PHOSKINTIME_SLOW=1")


def _ensemble_toml(path: Path, **kw) -> Path:
    s = {"proteins": ["A"], "source": "laplace", "horizon_h": 1.0, "n_points": 200, "spacing": "log", "n_draws": 5,
         "quantiles": [0.025, 0.5, 0.975], "sites": "all",
         "outputs": ["bands", "phase", "flux", "smoothing", "equations"], "chunk_points": 10000, "seed": 0, **kw}
    path.write_text("[analysis.ensemble]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in s.items()),
                    encoding="utf-8")
    return path


def _ensemble(run: Path, conf: Path, run_conf: Path, out: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PHOSKINTIME_NETWORKMODEL_CONFIG": str(run_conf), "MPLBACKEND": "Agg"}
    return subprocess.run([sys.executable, "-m", "phoskintime.networkmodel.analysis.posterior_ensemble", "--run", str(run),
                           "--conf", str(conf), "--out", str(out)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=1800)


@pytest.fixture(scope="module")
def laplace_run(tmp_path_factory):
    from tests.synthetic_network import run_networkmodel

    folder = tmp_path_factory.mktemp("ensemble_run")
    out, conf, rc = run_networkmodel(folder, flags=["--seed", "3", "--observation-model", "log_fc_gaussian",
                                                    "--prior-file", str(ROOT / "configs" / "priors_likelihood.toml"),
                                                    "--posterior-method", "laplace"],
                                     settings={"n_starts": 2, "laplace_draws": 50})
    assert rc == 0, (folder / "run.log").read_text()[-3000:]
    assert (out / "posterior" / "posterior_samples.csv").is_file()
    return out, conf, folder


@E2E
def test_the_ensemble_writes_every_output_on_a_synthetic_run(laplace_run):
    out, conf, folder = laplace_run
    ens = _ensemble_toml(folder / "ens.toml")
    dest = folder / "ens_one"
    proc = _ensemble(out, ens, conf, dest)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    a = dest / "A"
    for name in ("bands", "flux", "smoothing", "phase_portraits", "network_pca"):
        assert (a / f"{name}.pdf").is_file() and (a / f"{name}.png").is_file(), name
    assert b"/Type3" not in (a / "bands.pdf").read_bytes()  # pdf.fonttype 42: TrueType, no Type 3 fonts
    bands = pd.read_csv(a / "bands.csv")
    assert len(bands) == 200 and bands["time_min"].iloc[0] == 0.0 and bands["time_min"].iloc[-1] == pytest.approx(60)
    for s in ("mRNA", "protein", "site S_1", "site S_2"):
        assert {f"{s}__best_fit", f"{s}__q0.025", f"{s}__q0.5", f"{s}__q0.975"} <= set(bands.columns)
    lo, hi = bands["site S_1__q0.025"], bands["site S_1__q0.975"]
    assert np.all(lo <= hi + 1e-12) and np.all(np.isfinite(bands.to_numpy()))
    flux = pd.read_csv(a / "flux.csv")
    assert {"drive S_1__best_fit", "flux S_1__best_fit"} <= set(flux.columns)
    sm = pd.read_csv(a / "smoothing.csv")
    assert {"observed", "model__best_fit", "residual", "log_residual"} <= set(sm.columns)
    # the dense best fit at an observed time equals the fit's observable there
    row = sm[(sm["series"] == "protein") & (sm["time_min"] == 0.5)].iloc[0]
    dense = bands.loc[np.isclose(bands["time_min"], 0.5), "protein__best_fit"].iloc[0]
    assert dense == pytest.approx(row["model__best_fit"], rel=1e-5)
    ph = pd.read_csv(a / "phase_trajectories.csv")
    assert set(ph["draw"]) == {-1, 0, 1, 2, 3, 4} and {"PC1", "mRNA FC", "P0 FC"} <= set(ph.columns)
    assert (a / "equations.tex").is_file() and "\\frac{\\mathrm{d} R_{\\mathrm{A}}}" in (a / "equations.tex").read_text()
    rec = json.loads((dest / "methods_and_diagnostics.json").read_text())
    assert rec["source"] == "laplace" and rec["seed"] == 0 and rec["grid"]["n_points"] == 200
    assert rec["draw_sets"][0]["draws_ok"] == 5 and len(rec["draw_sets"][0]["rows_used"]) == 5
    assert set(rec["tolerances"]) == {"rtol", "atol", "max_steps"} and rec["versions"]["sbmlsim"]
    eq = rec["draw_sets"][0]["equations"]["A"]
    assert eq["n_odes"] >= 3
    if eq["pdf"] is None:
        assert any("equations.pdf" in s["what"] for s in rec["skipped"])
    else:
        assert Path(eq["pdf"]).is_file()


@E2E
def test_chunked_simulation_agrees_with_one_pass(laplace_run):
    out, conf, folder = laplace_run
    res = {}
    for chunk in (37, 200):
        ens = _ensemble_toml(folder / f"ens_{chunk}.toml", chunk_points=chunk, outputs=["bands", "flux"])
        proc = _ensemble(out, ens, conf, folder / f"chunk_{chunk}")
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        res[chunk] = pd.read_csv(folder / f"chunk_{chunk}" / "A" / "bands.csv")
    a, b = res[37].to_numpy(), res[200].to_numpy()
    assert a.shape == b.shape
    assert np.allclose(a, b, rtol=1e-4, atol=1e-8)


@SLOW
def test_a_100000_point_grid_in_chunks(laplace_run):
    out, conf, folder = laplace_run
    ens = _ensemble_toml(folder / "ens_big.toml", horizon_h=72.0, n_points=100000, n_draws=2, chunk_points=10000,
                         outputs=["bands", "flux"])
    proc = _ensemble(out, ens, conf, folder / "big")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    bands = pd.read_csv(folder / "big" / "A" / "bands.csv")
    assert len(bands) == 100000 and bands["time_min"].iloc[-1] == pytest.approx(72 * 60)
    assert np.all(np.diff(bands["time_min"]) > 0) and np.all(np.isfinite(bands.to_numpy()))
    rec = json.loads((folder / "big" / "methods_and_diagnostics.json").read_text())
    assert rec["grid"]["n_chunks"] == 10
