"""phoskintime.networkmodel.analysis.posterior_ensemble on one synthetic fit with a Laplace posterior (in-process; short grid,
few draws)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.analysis import posterior_ensemble as pe
from tests import cov_analysis_helpers as H


@pytest.fixture(scope="module")
def run():
    return H.synthetic_run()


@pytest.fixture
def mode(run):
    with H.run_mode(run[0]) as P:
        yield P


def settings(**kw):
    return {"proteins": ["A"], "source": "laplace", "horizon_h": 1.0, "n_points": 60, "spacing": "log",
            "n_draws": 3, "quantiles": [0.025, 0.5, 0.975], "sites": "all",
            "outputs": ["bands", "flux"], "chunk_points": 25, "seed": 0, **kw}


@pytest.fixture(scope="module")
def full(run, tmp_path_factory):
    """One ensemble with every output, through the command."""
    import contextlib
    import io

    folder = tmp_path_factory.mktemp("ensemble")
    s = settings(proteins=["A", "T1"], outputs=["bands", "phase", "flux", "smoothing", "equations"])
    conf = folder / "ens.toml"
    conf.write_text("[analysis.ensemble]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in s.items()),
                    encoding="utf-8")
    out = folder / "out"
    text = io.StringIO()
    with H.run_mode(run[0]), contextlib.redirect_stdout(text):
        rc = pe.main(["--run", str(run[0]), "--conf", str(conf), "--run-conf", str(run[1]), "--out", str(out)])
    assert rc == 0, text.getvalue()[-3000:]
    return out, json.loads((out / "methods_and_diagnostics.json").read_text()), text.getvalue()


def test_every_output_is_written(full):
    out, rec, printed = full
    a = out / "A"
    for name in ("bands", "flux", "smoothing", "phase_portraits", "network_pca"):
        assert (a / f"{name}.png").read_bytes()[:4] == b"\x89PNG", name
        assert (a / f"{name}.pdf").read_bytes()[:4] == b"%PDF", name
    assert all(Path(f).is_file() for f in rec["written"])
    assert '"draws_ok": 3' in printed
    assert rec["proteins"] == ["A", "T1"] and rec["grid"]["n_points"] == 60 and rec["grid"]["n_chunks"] == 3
    d = rec["draw_sets"][0]
    assert d["draws_ok"] == d["draws_simulated"] == 3 and not d["failures"] and len(d["rows_used"]) == 3


def test_bands_flux_and_phase_values(full, run, mode):
    out, rec, _ = full
    a = out / "A"
    bands = pd.read_csv(a / "bands.csv")
    assert len(bands) == 60 and bands["time_min"].iloc[-1] == pytest.approx(60.0)
    for s in ("mRNA", "protein", "site S_1", "site S_2"):
        if s != "mRNA":  # the mRNA baseline is the first RNA time, not t = 0
            assert bands[f"{s}__best_fit"].iloc[0] == pytest.approx(1.0, abs=1e-6)  # fold change at the baseline
        assert np.all(bands[f"{s}__q0.025"] <= bands[f"{s}__q0.975"] + 1e-12)
    flux = pd.read_csv(a / "flux.csv")
    from_kinases = [c for c in flux.columns if c.startswith("drive S_2 from ") and c.endswith("__best_fit")]
    assert from_kinases and np.allclose(flux[from_kinases].sum(axis=1), flux["drive S_2__best_fit"], rtol=1e-6)
    ph = pd.read_csv(a / "phase_trajectories.csv")
    assert set(ph["draw"]) == {-1, 0, 1, 2}
    best = ph[ph["draw"] == -1]
    assert np.allclose(best["protein FC"], bands["protein__best_fit"], rtol=1e-6)
    load = pd.read_csv(a / "network_pca_loadings.csv")
    gram = load[["PC1", "PC2", "PC3"]].to_numpy().T @ load[["PC1", "PC2", "PC3"]].to_numpy()
    assert np.allclose(gram, np.eye(3), atol=1e-8)


def test_smoothing_and_parameter_tables(full, run, mode):
    out, rec, _ = full
    a = out / "A"
    problem = H.synthetic_problem()
    sm = pd.read_csv(a / "smoothing.csv")
    assert np.allclose(sm["residual"], sm["observed"] - sm["model__q0.5"])
    assert np.allclose(sm["log_residual"], np.log(sm["observed"]) - np.log(sm["model__q0.5"]))
    assert np.all(sm["predictive__q0.025"] <= sm["predictive__q0.975"])
    pars = pd.read_csv(a / "fitted_parameters.csv").set_index("parameter")
    phys = dict(zip(problem.parameter_names, mode.to_physical_np(problem.theta_hat)))
    for name in ("A_i[A]", "Dp_i[A_S_2]", "c_k[K2]"):
        assert pars.loc[name, "best_fit"] == pytest.approx(phys[name], rel=1e-9)
    used = pd.read_csv(out / "draws_used_posterior.csv")
    assert pars.loc["A_i[A]", "q0.5"] == pytest.approx(np.median(used["A_i[A]"]), rel=1e-9)
    co = pd.read_csv(a / "kinase_site_coefficients.csv")
    W = problem.sys.W_global.toarray()
    idx = problem.sys.idx
    for r in co.itertuples():
        row = int(idx.offset_s[0]) + list(idx.sites[0]).index(r.site)
        assert r.W == pytest.approx(W[row, idx.k2i[r.kinase]])
    tex = (a / "equations.tex").read_text()
    assert "R_{\\mathrm{A}}" in tex and "PhosKinTime fitted equations: A" in tex
    eq = rec["draw_sets"][0]["equations"]["A"]
    assert eq["n_odes"] == 4 and eq["n_rates"] > 0
    if shutil.which("pdflatex"):
        assert eq["engine"] in ("pdflatex", None)
        assert (eq["pdf"] is None) == any(s["what"] == "equations.pdf of A" for s in rec["skipped"])


def test_a_protein_without_sites_or_data_is_reported_as_skipped(full):
    out, rec, _ = full
    what = {s["what"] for s in rec["skipped"]}
    assert {"flux of T1", "smoothing of T1"} <= what
    assert (out / "T1" / "bands.csv").is_file() and not (out / "T1" / "flux.csv").exists()


def test_chunks_agree_with_one_pass_and_linear_grid(tmp_path, run, mode):
    res = {}
    for chunk in (7, 100):
        pe.run_ensemble(run[0], settings(spacing="linear", chunk_points=chunk, n_points=31, sites=["S_1"],
                                         n_draws=2), tmp_path / str(chunk))
        res[chunk] = pd.read_csv(tmp_path / str(chunk) / "A" / "bands.csv")
    assert list(res[7].columns) == list(res[100].columns) and "site S_2__best_fit" not in res[7]
    assert np.allclose(np.diff(res[7]["time_min"]), 2.0)
    assert np.allclose(res[7].to_numpy(), res[100].to_numpy(), rtol=1e-4, atol=1e-8)


@pytest.fixture
def mcmc(run):
    """MCMC-style draws in the run folder (protein A), removed afterwards."""
    samples = pd.read_csv(run[0] / "posterior" / "posterior_samples.csv")
    cols = [c for c in samples.columns if c.endswith("[A]") and not c.startswith("ln ")]
    folder = run[0] / "mcmc"
    assert not folder.exists()

    def write(name, frame=None):
        (folder / name).mkdir(parents=True, exist_ok=True)
        (samples[cols].head(2) if frame is None else frame).to_csv(folder / name / "posterior_samples.csv",
                                                                    index=False)
        return folder / name / "posterior_samples.csv"

    write.samples, write.cols = samples, cols
    yield write
    shutil.rmtree(folder, ignore_errors=True)


def test_mcmc_draws_of_one_protein_and_a_draw_that_fails(tmp_path, run, mode, mcmc):
    bad = mcmc.samples[mcmc.cols].head(3).copy()
    bad.iloc[1, 0] = np.nan
    src = mcmc("A", bad)
    rec = pe.run_ensemble(run[0], settings(source="mcmc", proteins="all", outputs=["bands", "smoothing"],
                                           n_draws=10), tmp_path)
    assert rec["proteins"] == ["A"]  # only the protein with draws
    d = rec["draw_sets"][0]
    assert d["file"] == str(src) and d["rows_available"] == 3 and d["draws_ok"] == 2
    assert [(f["draw"], f["row"], f["stage"]) for f in d["failures"]] == [(1, 1, "initial")]
    assert np.isfinite(pd.read_csv(tmp_path / "A" / "bands.csv").to_numpy()).all()


def test_network_draws_serve_every_protein(tmp_path, run, mode, mcmc):
    mcmc("network", mcmc.samples.head(2))
    rec = pe.run_ensemble(run[0], settings(source="mcmc", proteins="all", outputs=["bands"], n_points=5), tmp_path)
    assert rec["proteins"] == list(H.synthetic_problem().sys.idx.proteins) and len(rec["draw_sets"]) == 1
    assert all((tmp_path / g / "bands.csv").is_file() for g in rec["proteins"])


@pytest.mark.parametrize("change, message", [
    ({"proteins": ["Z"]}, "not in the run's network"),
    ({"sites": ["Q_9"]}, "not sites of"),
    ({"source": "mcmc", "proteins": "all"}, "no protein of the run has MCMC draws"),
    ({"source": "mcmc"}, "no MCMC draws for protein 'A'"),
])
def test_requests_that_cannot_be_served(tmp_path, run, mode, change, message):
    with pytest.raises(pe.EnsembleError, match=message):
        pe.run_ensemble(run[0], settings(**change), tmp_path)


def test_a_best_fit_that_cannot_be_simulated(tmp_path, run, mode, monkeypatch):
    original = pe.Run.__init__

    def broken(self, run_dir):
        original(self, run_dir)
        self.theta_hat = np.full_like(self.theta_hat, np.nan)

    monkeypatch.setattr(pe.Run, "__init__", broken)
    with pytest.raises(pe.EnsembleError, match="cannot be simulated"):
        pe.run_ensemble(run[0], settings(), tmp_path)


@pytest.mark.parametrize("failing_call", [1, 2])
def test_a_failure_inside_a_chunk(tmp_path, run, mode, monkeypatch, failing_call):
    """Call 1 is the best fit (fatal), call 2 the first draw (recorded, the draw is left out)."""
    original, calls = pe.Run.simulate, []

    def simulate(self, times, y0, extra):
        calls.append(1)
        out = original(self, times, y0, extra)
        return np.full_like(out, np.nan) if len(calls) == failing_call else out

    monkeypatch.setattr(pe.Run, "simulate", simulate)
    s = settings(outputs=["bands"], n_draws=1)
    if failing_call == 1:
        with pytest.raises(pe.EnsembleError, match="best fit θ̂ failed in chunk 0"):
            pe.run_ensemble(run[0], s, tmp_path)
        return
    rec = pe.run_ensemble(run[0], s, tmp_path)
    assert rec["draw_sets"][0]["draws_ok"] == 0
    assert rec["draw_sets"][0]["failures"][0]["stage"] == "chunk 0"
    assert any(x["why"].startswith("every draw failed") for x in rec["skipped"])
    bands = pd.read_csv(tmp_path / "A" / "bands.csv")
    assert bands["protein__q0.5"].isna().all() and bands["protein__best_fit"].notna().all()


@pytest.mark.parametrize("latex", ["fails", "typst", "nothing", "broken equations"])
def test_equation_pdf_fallbacks(tmp_path, run, mode, monkeypatch, latex):
    import sbmlsim.report.render as render

    if latex == "fails":
        monkeypatch.setattr(pe.shutil, "which", lambda name: "/bin/false")
    else:
        monkeypatch.setattr(pe.shutil, "which", lambda name: None)
    if latex == "nothing":
        def refuse(*a, **k):
            raise RuntimeError("no typst")

        monkeypatch.setattr(render, "compile_pdf", refuse)
    if latex == "broken equations":
        def boom(*a, **k):
            raise KeyError("x")

        monkeypatch.setattr(pe, "write_equations", boom)
    rec = pe.run_ensemble(run[0], settings(outputs=["equations"], n_draws=1, n_points=3), tmp_path)
    why = " ".join(s["why"] for s in rec["skipped"])
    if latex == "broken equations":
        assert "KeyError" in why and "equations" not in rec["draw_sets"][0]
        return
    eq = rec["draw_sets"][0]["equations"]["A"]
    assert (tmp_path / "A" / "equations.tex").is_file()
    if latex == "fails":
        assert eq["pdf"] is None and "pdflatex failed" in why
    elif latex == "nothing":
        assert eq["pdf"] is None and "no typst" in why
    else:
        assert eq["engine"] in ("typst", None)
        assert (eq["pdf"] is not None and Path(eq["pdf"]).read_bytes()[:4] == b"%PDF") or "typst" in why


def test_missing_petab_sbml_uses_the_simulation_model(tmp_path, run, mode, monkeypatch):
    target = run[0] / "problem" / "petab_v1" / "model.xml"
    original = Path.is_file
    seen = []

    def is_file(self):
        if self == target.resolve() and seen:  # after the run was rebuilt (its files are verified there)
            return False
        return original(self)

    init = pe.Run.__init__

    def loaded(self, run_dir):
        init(self, run_dir)
        seen.append(1)

    monkeypatch.setattr(pe.Run, "__init__", loaded)
    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.setattr(pe.shutil, "which", lambda name: "/bin/false")
    rec = pe.run_ensemble(run[0], settings(outputs=["equations"], n_draws=1, n_points=3), tmp_path)
    assert (tmp_path / "A" / "simulation_model.xml").read_text().startswith("<?xml")
    assert rec["sbml"] is None and any(s["what"] == "the run's PEtab SBML" for s in rec["skipped"])


def test_command_errors(tmp_path, run, mode, capsys):
    with pytest.raises(SystemExit, match="not a finished run"):
        pe.main(["--run", str(tmp_path)])
    conf = tmp_path / "c.toml"
    conf.write_text('[analysis.ensemble]\nproteins = ["Z"]\nsource = "laplace"\n', encoding="utf-8")
    assert pe.main(["--run", str(run[0]), "--conf", str(conf), "--run-conf", str(run[1]), "--out",
                    str(tmp_path / "o")]) == 2
    assert "error: proteins ['Z']" in capsys.readouterr().out


def test_ensemble_helpers(tmp_path):
    f = pe.band_frame([0.0], np.array([[1.0]]), np.zeros((0, 1, 1)), ["a"], [0.5])
    assert np.isnan(f["a__q0.5"][0])
    with pytest.raises(pe.EnsembleError, match="no rows"):
        pe.select_draws(0, 3, 0)
    with pytest.raises(pe.EnsembleError, match="does not have"):
        pe.draws_to_raw(pd.DataFrame({"zz": [1.0]}), [0], ["a"], [0.0], np.log)
    with pytest.raises(pe.EnsembleError, match="laplace"):
        pe.draw_sources(tmp_path, "laplace", ["A"])
    center, std, variable, basis, explained = pe.pca_basis(np.ones((4, 3)))
    assert not variable.any() and not basis.any() and not explained.any()
    assert pe._json_default(np.int64(1)) == 1 and pe._json_default(np.float32(0.5)) == 0.5
    assert pe._json_default(np.arange(2)) == [0, 1] and pe._json_default(tmp_path) == str(tmp_path)
