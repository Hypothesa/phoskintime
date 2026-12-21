"""V53: experiment design from a declared measurement plan (uncertainty.design_file)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests import cov_analysis_helpers as H


def _ids(problem, rows):
    """PhosKinTime's PEtab observable ids of design rows (m, p, s, t)."""
    from phoskintime.networkmodel.uncertainty.design_file import _series_of

    inv = {v: k for k, v in _series_of(problem.sys.idx).items()}
    return [inv[(m, int(p), int(s))] for m, p, s, _ in rows]


def _write(tmp, oids, times, a, b=0.0, n=None, om="log_fc_gaussian", **extra):
    tmp.mkdir(parents=True, exist_ok=True)
    tr = "log" if om == "log_fc_gaussian" else "lin"
    pd.DataFrame({"observableId": sorted(set(oids)), "observableTransformation": tr,
                  "noiseFormula": [f"noiseParameter1_{o} + noiseParameter2_{o} * abs({o})" for o in sorted(set(oids))]}
                 ).to_csv(tmp / "obs.tsv", sep="\t", index=False)
    a = np.broadcast_to(np.asarray(a, dtype=float), (len(oids),))
    m = pd.DataFrame({"observableId": oids, "simulationConditionId": "c0", "time": times,
                      "noiseParameters": [f"{float(x)!r};{float(b)!r}" for x in a]})
    if n is not None:
        m["replicates"] = n
    m.to_csv(tmp / "meas.tsv", sep="\t", index=False)
    lines = ['format = "phoskintime-design/1"', f'observation_model = "{om}"', 'measurements = "meas.tsv"',
             'observables = "obs.tsv"']
    for k, v in extra.items():
        lines.append(f"{k} = {v!r}".replace("'", '"').replace("True", "true").replace("False", "false"))
    (tmp / "design.toml").write_text("\n".join(lines) + "\n")
    return tmp / "design.toml"


def _loss_rows(problem):
    """The loss data's rows as design rows, with their weights."""
    from phoskintime.networkmodel.model.backend import OBS_KEYS, likelihood_rows

    lam = {k: problem.lambdas.get(k, 1.0) for k in ("protein", "rna", "phospho")}
    ld, times = problem.loss_data, np.asarray(problem.solver_times, dtype=float)
    out = []
    for m, r in likelihood_rows(ld, problem.data_mode, lam).items():
        key, mod = OBS_KEYS[m], m
        for k, w in zip(r["index"], r["w"]):
            s = int(ld["s_pho"][k]) if m == "phospho" else -1
            out.append(((mod, int(ld[f"p_{key}"][k]), s, float(times[int(ld[f"t_{key}"][k])])), float(w), m))
    return out


@pytest.fixture(scope="module")
def problem():
    p = H.synthetic_problem()
    H.at_theta_hat(p)
    return p


def test_parity_with_score_designs(problem, tmp_path):
    """The loss rows (a = σ/√w, b = 0) plus D2's rows give score_designs' Δ log det of D2 (1e-9 relative).

    1e-9 since sbmlutils 0.28's SBML writer (owner decision 2026-12-20; it was 1e-10): both scorers take central
    differences, on different simulation grids, and with the writer's numbers they agree to 4.9e-10 at the θ̂ of the
    old fit and 5.7e-10 at the new one, where libSBML's writer gave 1.1e-11 (bisected: sbmlsim-core 0.99 alone keeps
    1.1e-11; sbmlutils 0.28 with it gives 4.9e-10; sbmlsim 0.84 and libRoadRunner change nothing).
    """
    from phoskintime.networkmodel.uncertainty import design_file as DF
    from phoskintime.networkmodel.uncertainty import experiment_design as ED

    sigma = {"protein": 0.2, "mrna": 0.3, "phospho": 0.25}
    ref = ED.score_designs(problem, problem.theta_hat, sigma, names=problem.parameter_names, designs=("D2",))
    loss = _loss_rows(problem)
    rows = [r for r, *_ in loss]
    a = [sigma[m] / np.sqrt(w) for _, w, m in loss]
    cur = DF.score(_write(tmp_path / "cur", _ids(problem, rows), [t for *_, t in rows], a), problem)
    assert cur["log_det_F"] == pytest.approx(ref["current"]["log_det_F"], rel=1e-9)
    extra, _, _ = ED.extra_rows(problem, "D2")
    both = rows + extra
    new = DF.score(_write(tmp_path / "d2", _ids(problem, both), [t for *_, t in both],
                          a + [sigma[m] for m, *_ in extra]), problem)
    assert new["log_det_F"] - cur["log_det_F"] == pytest.approx(ref["D2"]["delta_log_det"], rel=1e-9)
    assert new["label"] == "local at θ = the run's θ̂" and new["n_rows"] == len(both)


def test_replicates_noise_and_ds(problem, tmp_path):
    from phoskintime.networkmodel.uncertainty import design_file as DF

    rows = [r for r, *_ in _loss_rows(problem)]
    oids, times = _ids(problem, rows), [t for *_, t in rows]
    one = DF.score(_write(tmp_path / "a", oids, times, 0.2), problem)
    four = DF.score(_write(tmp_path / "b", oids, times, 0.2, n=4), problem)
    half = DF.score(_write(tmp_path / "c", oids, times, 0.1), problem)
    k = len(one["parameters"])
    assert four["log_det_F"] == pytest.approx(half["log_det_F"], rel=1e-12)
    assert four["log_det_F"] == pytest.approx(one["log_det_F"] + k * np.log(4), rel=1e-9)
    assert four["n_measurements"] == 4 * len(rows)
    rel = DF.score(_write(tmp_path / "d", oids, times, 0.2, b=0.5), problem)
    assert rel["log_det_F"] < one["log_det_F"]  # σ = a + b|y| >= a
    group = one["parameters"][0].split("[")[0]
    ds = DF.score(_write(tmp_path / "e", oids, times, 0.2, interest=[group]), problem)
    assert ds["interest"] and all(n.split("[")[0] == group for n in ds["interest"])
    # Ds: log det F = log det F_nn + log det(F_ii - F_in F_nn^-1 F_ni)
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 4))
    F = A.T @ A
    nn = np.linalg.slogdet(F[1:, 1:])[1]
    assert DF._schur_log_det(F, [0]) + nn == pytest.approx(np.linalg.slogdet(F)[1], rel=1e-10)
    assert np.isfinite(ds["ds_log_det"])
    fixed = DF.score(_write(tmp_path / "f", oids, times, 0.2, fixed=[group]), problem)
    assert not any(n.split("[")[0] == group for n in fixed["parameters"])
    base = DF.score(_write(tmp_path / "g", oids, times, 0.2, baseline_noise=True), problem)
    assert base["baseline_noise_log_det"] <= base["log_det_F"] + 1e-9 and "delta method" in base["baseline_noise_note"]


@pytest.mark.parametrize("change, message", [
    (lambda d: (d / "design.toml").write_text((d / "design.toml").read_text().replace("log_fc_gaussian", "mse")),
     "observation_model must be"),
    (lambda d: (d / "obs.tsv").write_text((d / "obs.tsv").read_text().replace(" + noiseParameter2", " * noiseParameter2")),
     "noiseFormula must be"),
    (lambda d: (d / "meas.tsv").write_text((d / "meas.tsv").read_text().replace(";0.0", "")), "both required"),
    (lambda d: (d / "meas.tsv").write_text((d / "meas.tsv").read_text().replace("0.2;", "0.0;")), "a > 0"),
    (lambda d: pd.read_csv(d / "meas.tsv", sep="\t").assign(measurement=np.nan).to_csv(d / "meas.tsv", sep="\t",
                                                                                         index=False),
     "no measurements"),
    (lambda d: (d / "design.toml").write_text((d / "design.toml").read_text() + "budget = 3\n"), "unknown key"),
])
def test_a_bad_design_file_is_refused(tmp_path, change, message):
    from phoskintime.networkmodel.uncertainty import design_file as DF

    path = _write(tmp_path, ["obs_mrna_A", "obs_mrna_A"], [0.0, 30.0], 0.2)
    change(tmp_path)
    with pytest.raises(DF.DesignError, match=message):
        DF.read(path)


def test_no_design_file_stops_and_the_run_s_model_is_checked(problem, tmp_path):
    from phoskintime.networkmodel.uncertainty import design_file as DF

    with pytest.raises(DF.DesignError, match="no design file"):
        DF.read(None)
    rows = [r for r, *_ in _loss_rows(problem)][:3]
    with pytest.raises(DF.DesignError, match="not the run's"):
        DF.score(_write(tmp_path / "a", _ids(problem, rows), [t for *_, t in rows], 0.2, om="linear_fc_mse"),
                 problem)
    with pytest.raises(DF.DesignError, match="no observable"):
        DF.score(_write(tmp_path / "b", ["obs_mrna_NOPE"], [0.0], 0.2), problem)
    with pytest.raises(DF.DesignError, match="interest names no"):
        DF.score(_write(tmp_path / "c", _ids(problem, rows), [t for *_, t in rows], 0.2, interest=["nope"]), problem)


def test_a_model_without_data(tmp_path):
    """The example network of phoskintime build, scored at its own values (no data, no run)."""
    from phoskintime.networkmodel.uncertainty import design_file as DF
    from tests.test_unfitted import VALUES, _example_edges, _mechanism
    from phoskintime.networkmodel.model import unfitted as U

    kin, tf = _example_edges()
    model = U.build(_mechanism(tmp_path), kin, tf, parameters=VALUES,
                    provenance={g: "estimate" for g in VALUES})
    gene = model.sys.idx.proteins[0]
    oids = [f"obs_mrna_{gene}"] * 3 + [f"obs_protein_{gene}"] * 3
    res = DF.score(_write(tmp_path / "d", oids, [0.0, 30.0, 120.0] * 2, 0.1), model)
    assert res["label"] == "local at θ = the model's values" and res["n_rows"] == 6
    assert res["parameters"] and res["n_measurements"] == 6
    assert np.isfinite(res["singular_values"]).all()


def test_the_design_report_scores_a_design_file(problem, tmp_path):
    """phoskintime analyze design --design FILE: the plan's score sits next to D1-D6 in experiment_design.json."""
    import json

    from phoskintime.networkmodel.analysis import design_report as dr

    run, _ = H.synthetic_run()
    rows = [r for r, *_ in _loss_rows(problem)][:6]
    path = _write(tmp_path / "d", _ids(problem, rows), [t for *_, t in rows], 0.2, interest=["c_k"])
    with H.run_mode(run):
        res = dr.analyse_run(run, tmp_path / "out", 0, 0, 1e-6, design=path)
    sc = res["design_file"]["score"]
    assert sc["label"] == "local at θ = the given θ" and sc["n_rows"] == 6 and "ds_log_det" in sc
    saved = json.loads((tmp_path / "out" / "experiment_design.json").read_text())
    assert saved["design_file"]["path"] == str(path)
