"""V71 (owner decision 2026-12-22): a time course for TFs without data, data_drive_fallback = "latent" (opt-in).

- The knots: the targets' measured times, capped, t₀ first and fixed at 1 (model.latent_tf.plan).
- The refusals: a latent TF without a target with data; two latent TFs with identical target sets (named).
- The SBML curve: the Fritsch–Carlson PCHIP of the kinase drive, at every value of the knots.
- The RW2 prior: N(0, (s DᵀD)⁻¹) on the ln knots; its density, PEtab marginals and correlations.
- Recovery: synthetic data where a hidden TF drives its target; fitting only the latent knots recovers the hidden
  curve within its band (the Laplace posterior of the fit, written by run.latent_outputs).
- The default (drop) has no latent group: old runs and the goldens are unchanged (their own tests).
"""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phoskintime.networkmodel.model import latent_tf as L

ROOT = Path(__file__).resolve().parents[1]


def _frames(**times):
    """Observation tables with the given proteins' times (mRNA layer)."""
    rows = [{"protein": p, "time": t} for p, ts in times.items() for t in ts]
    return {"mrna": pd.DataFrame(rows, columns=["protein", "time"]), "protein": None, "phospho": None}


def _edges(*pairs):
    return pd.DataFrame(pairs, columns=["tf", "target"])


# ---- knots and refusals ----

def test_knots_are_the_targets_times_capped_with_t0_first():
    spec = L.plan(_edges(("T", "A"), ("T", "B")), ["T"], _frames(A=[0, 1, 2, 4], B=[0, 8, 16, 32, 64]), t0=0.0,
                  cap=5)
    knots = spec["tfs"]["T"]["knots"]
    assert knots[0] == 0.0 and knots[-1] == 64.0 and len(knots) == 5 and np.all(np.diff(knots) > 0)
    assert set(knots) <= {0, 1, 2, 4, 8, 16, 32, 64}
    assert L.plan(_edges(("T", "A")), ["T"], _frames(A=[0, 3, 9]), t0=0.0)["tfs"]["T"]["knots"] == [0.0, 3.0, 9.0]
    assert L.entities(spec) == ["T|k1", "T|k2", "T|k3", "T|k4"]


def test_a_latent_tf_without_a_target_with_data_is_refused():
    with pytest.raises(L.LatentTFError, match=r"TF T has no target with data .*B"):
        L.plan(_edges(("T", "B")), ["T"], _frames(A=[0, 1]), t0=0.0)


def test_latent_tfs_with_identical_targets_are_refused_and_named():
    with pytest.raises(L.LatentTFError, match=r"cannot be told apart: T1 and T2 \(targets A, B\)"):
        L.plan(_edges(("T1", "A"), ("T1", "B"), ("T2", "B"), ("T2", "A"), ("T3", "A")), ["T1", "T2", "T3"],
               _frames(A=[0, 1, 2], B=[0, 5]), t0=0.0)


def test_one_curve_per_condition_unless_shared():
    edges, frames = _edges(("T", "A")), _frames(A=[0, 1, 2])
    per = L.plan(edges, ["T"], frames, t0=0.0, conditions=("c1", "c2"))
    shared = L.plan(edges, ["T"], frames, t0=0.0, conditions=("c1", "c2"), shared=True)
    assert L.entities(per) == ["T|c1|k1", "T|c1|k2", "T|c2|k1", "T|c2|k2"]
    assert L.entities(shared) == ["T|k1", "T|k2"]
    assert L.for_condition(per, "c2").entities["T"] == ["T|c2|k1", "T|c2|k2"]
    assert L.for_condition(shared, "c2").entities["T"] == ["T|k1", "T|k2"]
    assert L.sbml_id("T|c2|k1") == "TFL_T_c2_k1"


# ---- the SBML curve ----

def _evaluate(expr: str, env: dict) -> float:
    def piecewise(*a):
        for i in range(0, len(a) - 1, 2):
            if a[i + 1]:
                return a[i]
        return a[-1]

    ns = {"piecewise": piecewise, "lt": lambda a, b: a < b, "leq": lambda a, b: a <= b, "abs": abs,
          "exp": math.exp, **{k: np.float64(v) for k, v in env.items()}}
    with np.errstate(all="ignore"):
        return float(eval(expr.replace("^", "**"), ns))  # noqa: S307  (the formula this module wrote)


def test_the_sbml_curve_is_the_drives_pchip_at_every_knot_value():
    from phoskintime.networkmodel.model.kinase_drive import pchip_slopes

    rng = np.random.default_rng(7)
    worst = 0.0
    for trial in range(120):
        n = int(rng.integers(2, 7))
        t = np.cumsum(rng.uniform(0.5, 30.0, n))
        y = np.exp(rng.normal(0.0, 1.0, n))
        if trial % 4 == 0 and n > 2:
            y[1] = y[0]  # flat stretches: the zero-slope cases
        ids = [f"y{i}" for i in range(n)]
        slopes, formula = L.symbolic_pchip(t, ids, "s")
        env = dict(zip(ids, y))
        for k, e in slopes.items():
            env[k] = _evaluate(e, env)
        d = pchip_slopes(t, y)[0]
        worst = max(worst, max(abs(env[f"s_d{i}"] - d[i]) / max(1.0, abs(d[i])) for i in range(n)))
        for tt in np.linspace(t[0] - 1.0, t[-1] + 5.0, 25):
            v = _evaluate(formula, {**env, "time": tt})
            ref = float(L.curve(t, y, tt)[0])
            worst = max(worst, abs(v - ref) / max(1.0, abs(ref)))
    assert worst < 1e-12
    assert not re.search(r"\b(and|gt|or)\(", formula)  # only what the plan's evaluator reads (exchange.sbml)


# ---- the RW2 prior ----

def test_rw2_density_is_the_normal_with_precision_s_dtd():
    from phoskintime.networkmodel.fit.priors import Prior

    n, s = 4, 7.5
    rows = [{"parameter": f"tf_latent[T|k{k}]", "group": "tf_latent", "family": "flat", "center": 1.0,
             "width": 1.0, "scale": "log", "pooling": "none", "lower": 0.01, "upper": 100.0, "fixed": False,
             "fixed_in_term": False, "source": "test", "mass_inside_bounds": float("nan")} for k in range(1, n + 1)]
    pr = Prior(rows=rows, mode="likelihood", strength=1.0, aggregation="sum", source="test", initialization={},
               spec_path="")
    pr = pr.with_rw2([{"tf": "T", "condition": None, "members": [r["parameter"] for r in rows], "strength": s}])
    x = np.array([1.3, 0.7, 2.0, 1.1])
    D = L.rw2_matrix(n)
    Q = s * D.T @ D
    ell = np.log(x)
    want = 0.5 * ell @ Q @ ell + 0.5 * n * math.log(2 * math.pi) - 0.5 * np.linalg.slogdet(Q)[1]
    assert math.isclose(float(pr.neg_log_density(x, strength=1.0)), want, rel_tol=1e-12)
    table = pr.to_petab()
    cov = np.linalg.inv(Q)
    sd = [float(v.split(";")[1]) for v in table["objectivePriorParameters"]]
    assert np.allclose(sd, np.sqrt(np.diag(cov)), rtol=1e-12)
    corr = pr.petab_correlation()
    assert math.isclose(corr[("tf_latent[T|k1]", "tf_latent[T|k2]")], cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]),
                        rel_tol=1e-12)
    assert all(0.0 < r["mass_inside_bounds"] <= 1.0 for r in pr.rows)
    with pytest.raises(Exception, match="RW2"):
        Prior(rows=rows, mode="none", strength=1.0, aggregation="sum", source="t", initialization={},
              spec_path="").with_rw2(pr.rw2)


def test_the_default_table_has_no_latent_group():
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = M.builtin(0)
    assert L.GROUP not in ParameterTable.of(mech).ids
    import dataclasses

    assert ParameterTable.of(dataclasses.replace(mech, latent_tf=True)).ids[-1] == L.GROUP


# ---- recovery on synthetic data ----

HIDDEN = np.array([1.0, 1.5, 2.6, 2.2, 1.2, 1.0])  # T2's hidden activity at its knots (fold change)


@pytest.fixture(scope="module")
def recovered(tmp_path_factory):
    """The example project with T2 (no data, target A) latent: data simulated with T2's hidden curve and noise
    (sd 0.1 on ln FC, seeded), then only the latent knots fitted; the Laplace posterior of that fit as draws."""
    from scipy.optimize import minimize

    from phoskintime.networkmodel.fit.objective_np import Objective, predict_observables
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.run import api, latent_outputs
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import contraction_label

    work = tmp_path_factory.mktemp("latent")
    conf = api.write_example(work / "project", n_starts=2, cores=1)
    p = api.problem(conf, ["--data-drive-fallback", "latent", "--observation-model", "log_fc_gaussian",
                           "--noise-sigma", "fixed", "--prior-file", str(ROOT / "configs" / "priors_likelihood.toml")],
                    work_dir=work / "w")
    names = [str(n) for n in p.parameter_names]
    J = np.array([names.index(n) for n in names if n.startswith(f"{L.GROUP}[")])
    knots = p.sys.tf_latent_spec["tfs"]["T2"]["knots"]
    assert len(knots) == HIDDEN.size
    obj = Objective(p)
    truth = np.asarray(p.theta_start, float).copy()
    phys = np.ones(J.size)
    t2 = [names.index(f"{L.GROUP}[T2|k{k}]") for k in range(1, HIDDEN.size)]
    for k, j in enumerate(t2, start=1):
        phys[list(J).index(j)] = HIDDEN[k]
    truth[J] = P.to_raw_np(phys, index=J)
    _, Y = obj.trajectory(truth)
    preds = predict_observables(Y, p.loss_data, p.data_mode)
    rng = np.random.default_rng(11)
    for m, key in (("protein", "obs_prot"), ("rna", "obs_rna"), ("phospho", "obs_pho")):
        if m in preds:
            pred = np.asarray(preds[m][0], float)
            p.loss_data[key] = pred * np.exp(0.1 * rng.standard_normal(pred.size))
    obj = Objective(p)

    def f(z):
        th = truth.copy()
        th[J] = z
        return obj.value(th)

    z0 = P.to_raw_np(np.ones(J.size), index=J)
    lo, hi = P.to_raw_np(np.full(J.size, 0.01), index=J), P.to_raw_np(np.full(J.size, 100.0), index=J)
    fit = minimize(f, z0, method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"maxiter": 400})
    z = fit.x
    h = 1e-3  # the Laplace posterior of ln y (the knots' raw coordinate is ln y): central-difference Hessian
    H = np.zeros((z.size, z.size))
    for a in range(z.size):
        for b in range(a, z.size):
            e_a, e_b = np.eye(z.size)[a] * h, np.eye(z.size)[b] * h
            H[a, b] = H[b, a] = (f(z + e_a + e_b) - f(z + e_a - e_b) - f(z - e_a + e_b) + f(z - e_a - e_b)) / (4 * h * h)
    cov = np.linalg.inv(H)
    draws = np.exp(np.random.default_rng(3).multivariate_normal(z, cov, size=4000, method="eigh"))
    run = work / "run"
    (run / "posterior").mkdir(parents=True)
    lat_names = [names[j] for j in J]
    pd.DataFrame(draws, columns=lat_names).assign(chain=0).to_csv(run / "posterior" / "posterior_samples.csv",
                                                                   index=False)
    D = L.rw2_matrix(HIDDEN.size - 1)
    prior_var = np.diag(np.linalg.inv(10.0 * D.T @ D))
    labels = []
    for j, n in enumerate(lat_names):
        c = 1.0 - cov[j, j] / prior_var[int(n.rsplit("|k", 1)[1].rstrip("]")) - 1]
        labels.append({"parameter": n, "identifiability": contraction_label(c)})
    pd.DataFrame(labels).to_csv(run / "posterior" / "posterior_summary.csv", index=False)
    theta_hat = truth.copy()
    theta_hat[J] = z
    rec = latent_outputs.write(run, p.sys, names, P.to_physical_np(theta_hat, "logaddexp"))
    return {"run": run, "rec": rec, "knots": knots, "fit": fit}


def test_the_latent_curve_recovers_the_hidden_tf_within_its_band(recovered):
    kn = pd.read_csv(recovered["run"] / "latent_tfs" / "knots.csv")
    t2 = kn[(kn["tf"] == "T2") & ~kn["fixed"]].sort_values("knot")
    assert recovered["fit"].success
    assert (t2["band"] == "posterior").all()
    inside = (t2["lower"].to_numpy() <= HIDDEN[1:]) & (HIDDEN[1:] <= t2["upper"].to_numpy())
    assert inside.all(), t2[["time", "value", "lower", "upper"]].assign(hidden=HIDDEN[1:])
    cv = pd.read_csv(recovered["run"] / "latent_tfs" / "curves.csv")
    c2 = cv[cv["tf"] == "T2"]
    hidden = L.curve(recovered["knots"], HIDDEN, c2["time"].to_numpy())
    assert np.mean((c2["lower"] <= hidden + 1e-12) & (hidden <= c2["upper"] + 1e-12)) >= 0.95


def test_the_outputs_label_the_tf_and_report_each_knots_identifiability(recovered):
    kn = pd.read_csv(recovered["run"] / "latent_tfs" / "knots.csv")
    assert set(kn["label"]) == {L.LABEL}
    first = kn[kn["knot"] == 0]
    assert first["fixed"].all() and (first["value"] == 1.0).all()
    fitted = kn[~kn["fixed"]]
    assert fitted["identifiability"].notna().all() and (fitted["identifiability"] != "").all()
    assert set(recovered["rec"]["identifiability"]) == {f"{r.tf}|{r.condition}|k{r.knot}"
                                                       for r in fitted.itertuples()}


# ---- the bundle: schema 1.7 ----

def test_a_run_with_latent_tfs_is_bundled_as_1_7_and_its_record_matches_the_schema(tmp_path, recovered):
    import json

    from phoskintime.common.bundle.build import described_fields, schema_for
    from phoskintime.common.bundle.contract import SUPPORTED_SCHEMAS, load_contract, validate_manifest

    spec = L.plan(_edges(("T", "A")), ["T"], _frames(A=[0, 1, 2]), t0=0.0)
    record = {**L.manifest_record(spec), **recovered["rec"]}
    run = tmp_path / "run"
    run.mkdir()
    (run / "metadata.json").write_text(json.dumps({"latent_tfs": record}), encoding="utf-8")
    assert described_fields(run) == ["latent_tfs"] and schema_for(run) == "1.7"
    assert {"1.6", "1.7"} <= set(SUPPORTED_SCHEMAS)
    schema = load_contract("1.7")["manifest_schema"]
    assert validate_manifest(record, schema["properties"]["latent_tfs"], schema) == []
    bad = {**record, "smoothness": 0.0, "knot_bounds": [0.01, 1.0, 100.0]}
    errors = validate_manifest(bad, schema["properties"]["latent_tfs"], schema)
    assert any("smoothness" in e for e in errors) and any("knot_bounds" in e for e in errors)
    study = {"name": "s", "label": "network", "mechanism": "mechanism.toml", "data": "data.xlsx",
             "network": "network.csv", "files_sha256": {"data.xlsx": "0" * 64}, "network_storage": "reference"}
    assert validate_manifest(study, schema["properties"]["study"], schema) == []
    assert validate_manifest({**study, "files_sha256": {"x": "nope"}}, schema["properties"]["study"], schema)
    removed = {"c_k": {"reason": "no kinase", "estimated": False, "value": None}}
    assert validate_manifest(removed, schema["properties"]["removed_parameters"], schema) == []


def test_the_parameter_diagnostics_label_the_latent_knots(tmp_path):
    """vis found it (2026-12-22): run_parameter_diagnostics stopped with KeyError 'knot' after the fit of a latent run.
    The knots are now labelled by their entities (<tf>|k<i>) with entity type latent_tf_knot, and their raw names
    are the parameter table's."""
    from phoskintime.networkmodel.insights import build_parameter_names, run_parameter_diagnostics
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.model.params import unpack_params

    conf = api.write_example(tmp_path / "project", n_starts=2, cores=1)
    p = api.problem(conf, ["--data-drive-fallback", "latent"], work_dir=tmp_path / "w")
    theta = np.asarray(p.theta_start, float)
    n = max(sl.stop for sl in p.slices.values())
    params = unpack_params(theta[:n], p.slices)
    run_parameter_diagnostics(params=params, idx=p.idx, slices=p.slices, theta=theta[:n],
                              lower=np.asarray(p.lower)[:n], upper=np.asarray(p.upper)[:n],
                              output_dir=tmp_path / "run")
    tidy = pd.read_csv(tmp_path / "run" / "insights" / "parameters" / "physical_parameters_tidy.csv")
    knots = tidy[tidy["parameter_group"] == L.GROUP]
    assert set(knots["entity_type"]) == {"latent_tf_knot"}
    assert list(knots["entity"]) == L.entities(p.sys.tf_latent_spec)
    names = build_parameter_names(p.idx, p.slices)
    assert [x for x in names if x.startswith(f"{L.GROUP}[")] == [f"{L.GROUP}[{e}]" for e in
                                                                 L.entities(p.sys.tf_latent_spec)]
