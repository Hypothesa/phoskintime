"""PRIOR-A (Phase MX M0.3): declarative priors file -> per-parameter Prior; a linear-scale normal prior with mean
aggregation is strength * mean((theta - centre)^2); mode = "none" gives no term (the data-only objective); validation; provenance; the PEtab adapter.

Without JAX (PHASE_FINAL_ADD6/ADD7): the gradient/jit checks of the term, the NumPyro adapter (Prior.to_numpyro) and
the JAX objective builder (backend.make_simple_objective) were removed with that machinery; the term is checked in numpy
and the objective's prior handling through phoskintime.networkmodel.fit.objective_np.Objective."""
import math

import numpy as np
import pytest

NAMES = ["c_k[K0]", "c_k[K1]", "A_i[P0]", "A_i[P1]", "B_i[P0]", "B_i[P1]", "C_i[P0]", "C_i[P1]", "D_i[P0]",
         "D_i[P1]", "Dp_i[P0_S1]", "Dp_i[P1_T2]", "Dp_i[P1_Y3]", "E_i[P0]", "E_i[P1]", "tf_scale"]
LO = np.full(len(NAMES), 1e-4)
HI = np.full(len(NAMES), 9.0)
CENTRES = np.array([0.3, 1.0, 1.0, 1.0, 0.05, 0.05, 0.5, 0.5, 0.05, 0.05, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0])
BETA = {"K0": 0.3, "K1": None}  # K1 has no KinOpt beta -> fallback 1.0
LAM = 0.1
GROUP_CENTRES = {"A_i": 1.0, "B_i": 0.05, "C_i": 0.5, "D_i": 0.05, "Dp_i": 0.1, "E_i": 1.0, "tf_scale": 1.0}
# a penalty on the linear scale: normal, unit width, mean over all parameters, strength = the config's lambda_prior
LINEAR = ('[global]\nmode = "penalty"\nstrength = "regularization_lambda"\naggregation = "mean"\nsource = "s"\n'
          '[group.c_k]\nfamily = "normal"\nscale = "linear"\ncenter = "kinopt_beta"\ncenter_floor = 0.01\n'
          'center_fallback = 1.0\nwidth = 1.0\nsource = "s"\n'
          + "".join(f'[group.{g}]\nfamily = "normal"\nscale = "linear"\ncenter = {c}\nwidth = 1.0\nsource = "s"\n'
                    '' for g, c in GROUP_CENTRES.items()))


@pytest.fixture
def no_mass_check(monkeypatch):
    """These tests check the prior term's arithmetic on test priors (width 1 near the lower bound 1e-4). The mass check
    for priors a user writes (V73 (3)) is tested in test_validation; here it is off."""
    from phoskintime.networkmodel.fit import priors

    monkeypatch.setattr(priors, "MIN_MASS", 0.0)


def _spec(tmp_path, text):
    p = tmp_path / "p.toml"
    p.write_text(text)
    return p


def _linear(tmp_path):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    path = _spec(tmp_path, LINEAR)
    return resolve(load_spec(path), NAMES, LO, HI, kinopt_beta={k: v for k, v in BETA.items() if v is not None},
                   regularization_lambda=LAM, spec_path=path)


def test_linear_normal_resolves_to_its_centres(tmp_path, no_mass_check):
    pr = _linear(tmp_path)
    assert pr.mode == "penalty" and pr.aggregation == "mean" and pr.strength == LAM and pr.n == len(NAMES)
    np.testing.assert_array_equal([r["center"] for r in pr.rows], CENTRES)
    assert all(r["width"] == 1.0 and r["family"] == "normal" and r["scale"] == "linear" for r in pr.rows)
    assert all(r["source"] for r in pr.rows)


def test_linear_normal_term_is_bit_identical_to_the_mean_square_formula(tmp_path, no_mass_check):
    pr = _linear(tmp_path)
    d0 = CENTRES

    def old(x):  # strength * mean((theta - centre)^2)
        d = x[: d0.size] - d0
        return float(LAM) * np.mean(d * d)

    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform(1e-4, 9.0, len(NAMES))
        assert np.asarray(pr.term(x)) == np.asarray(old(x))


def test_mode_none_has_no_term(tmp_path):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    p = _spec(tmp_path, '[global]\nmode = "none"\nsource = "data-only"\n')
    pr = resolve(load_spec(p), NAMES, LO, HI)
    assert pr.term(np.ones(len(NAMES))) is None and not pr.active


def test_zero_strength_has_no_term(tmp_path, no_mass_check):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    pr = resolve(load_spec(_spec(tmp_path, LINEAR)), NAMES, LO, HI, kinopt_beta={"K0": 0.3}, regularization_lambda=0.0)
    assert pr.term(np.ones(len(NAMES))) is None


@pytest.mark.parametrize("text, match", [
    ('[global]\nmode = "penalty"\nsource = "s"\n[group.A_i]\nfamily = "normal"\ncenter = 1.0\nwidth = 1.0\n'
     'source = "s"\n', "not covered"),
    ('[global]\nmode = "penalty"\nsource = "s"\nbogus = 1\n', "unknown keys"),
    ('[global]\nmode = "penalty"\nsource = "s"\n[group.X_i]\nfamily = "flat"\nsource = "s"\n', "unknown group"),
    ('[global]\nmode = "sometimes"\nsource = "s"\n', "mode must be"),
    ('[global]\nmode = "penalty"\n', "source"),
])
def test_spec_errors(tmp_path, text, match):
    from phoskintime.networkmodel.fit.priors import PriorSpecError, load_spec, resolve

    with pytest.raises(PriorSpecError, match=match):
        resolve(load_spec(_spec(tmp_path, text)), NAMES, LO, HI)


def _all_groups(entry):
    return "".join(f"[group.{g}]\n{entry}\n" for g in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"))


def test_validation_centre_mass_width_entities(tmp_path):
    from phoskintime.networkmodel.fit.priors import PriorSpecError, load_spec, resolve

    head = '[global]\nmode = "penalty"\nsource = "s"\n'
    ok = 'family = "lognormal"\ncenter = "design_geomean"\nwidth = "design_range/4"\nsource = "s"\n'
    pr = resolve(load_spec(_spec(tmp_path, head + _all_groups(ok))), NAMES, LO, HI)
    assert all(r["mass_inside_bounds"] >= 0.95 for r in pr.rows)  # +-2 sd inside the bounds
    r0 = pr.rows[0]
    assert math.isclose(r0["center"], math.sqrt(1e-4 * 9.0)) and math.isclose(r0["width"], math.log(9.0 / 1e-4) / 4)
    with pytest.raises(PriorSpecError, match="outside the bounds"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok.replace('"design_geomean"', "20.0")))), NAMES, LO, HI)
    with pytest.raises(PriorSpecError, match="prior mass"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok.replace('"design_range/4"', "5.0")))), NAMES, LO, HI)
    waived = ok.replace('"design_range/4"', "5.0") + 'waiver = "wide on purpose"\n'
    with pytest.raises(PriorSpecError, match="'waiver' was removed"):  # V73 (3): no waivers
        load_spec(_spec(tmp_path, head + _all_groups(waived)))
    with pytest.raises(PriorSpecError, match="width must be > 0"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok.replace('"design_range/4"', "0.0")))), NAMES, LO, HI)
    extra = '[entity."A_i:NOPE"]\nfamily = "flat"\nsource = "s"\n'
    with pytest.raises(PriorSpecError, match="not fitted parameters"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok) + extra)), NAMES, LO, HI)


def test_entity_override_and_fixed_parameters(tmp_path):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    head = '[global]\nmode = "penalty"\nsource = "s"\n'
    ok = 'family = "lognormal"\ncenter = "design_geomean"\nwidth = "design_range/4"\nsource = "s"\n'
    ent = '[entity."tf_scale"]\nfamily = "flat"\nsource = "flat unless justified"\n'
    fixed = np.zeros(len(NAMES), dtype=bool)
    fixed[1] = True  # fixed (no data influence): kept in the term, not validated
    pr = resolve(load_spec(_spec(tmp_path, head + _all_groups(ok) + ent)), NAMES, LO, HI, fixed=fixed)
    assert pr.rows[-1]["family"] == "flat" and math.isnan(pr.rows[1]["mass_inside_bounds"]) and pr.rows[1]["fixed"]
    fixed[2] = True  # A_i[P0]: a centre outside the bounds of a fixed parameter is not an error
    out = '[entity."A_i:P0"]\nfamily = "lognormal"\ncenter = 20.0\nwidth = 1.0\nsource = "s"\n'
    pr = resolve(load_spec(_spec(tmp_path, head + _all_groups(ok) + ent + out)), NAMES, LO, HI, fixed=fixed)
    assert pr.rows[2]["center"] == 20.0


def test_resolved_csv_round_trip(tmp_path, no_mass_check):
    from phoskintime.networkmodel.fit.priors import Prior

    pr = _linear(tmp_path)
    sha = pr.to_csv(tmp_path / "priors_resolved.csv")
    assert len(sha) == 64
    back = Prior.from_csv(tmp_path / "priors_resolved.csv")
    x = np.random.default_rng(1).uniform(1e-4, 9.0, len(NAMES))
    assert np.asarray(back.term(x)) == np.asarray(pr.term(x))
    assert [r["parameter"] for r in back.rows] == NAMES
    meta = pr.metadata(sha)
    assert meta["resolved_sha256"] == sha and meta["spec_sha256"] and meta["mode"] == "penalty"


def _mixed(tmp_path, mode):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    txt = (f'[global]\nmode = "{mode}"\nstrength = 2.0\naggregation = "sum"\nsource = "s"\n'
           + "".join(f"[group.{g}]\nfamily = \"lognormal\"\ncenter = \"design_geomean\"\nwidth = \"design_range/4\"\n"
                     f"source = \"s\"\n" for g in ("A_i", "B_i", "C_i", "D_i"))
           + '[group.c_k]\nfamily = "normal"\ncenter = 1.0\nwidth = 2.0\nsource = "s"\n'
           + '[group.Dp_i]\nfamily = "halfnormal"\nwidth = 3.0\nsource = "s"\n'
           + '[group.E_i]\nfamily = "normal"\nscale = "log"\ncenter = 0.5\nwidth = 1.5\nsource = "s"\n'
           + '[group.tf_scale]\nfamily = "flat"\nsource = "s"\n')
    return resolve(load_spec(_spec(tmp_path, txt)), NAMES, LO, HI)


@pytest.mark.parametrize("mode", ["penalty", "likelihood"])
def test_petab_translation_matches_the_term(tmp_path, mode, no_mass_check):
    """−Σ log p_PEtab(θ) − term(θ) is the same constant for every θ inside the bounds."""
    from scipy import stats

    pr = _mixed(tmp_path, mode)
    tab = pr.to_petab()
    assert {"objectivePriorType", "objectivePriorParameters", "initializationPriorType",
            "initializationPriorParameters", "parameterScale", "lowerBound", "upperBound"} <= set(tab.columns)
    assert (tab["initializationPriorType"] == "parameterScaleUniform").all()

    def nlp(x):
        s = 0.0
        for xi, (_, r) in zip(x, tab.iterrows()):
            a, b = (float(v) for v in r["objectivePriorParameters"].split(";"))
            t = r["objectivePriorType"]
            if t == "normal":
                s -= stats.norm.logpdf(xi, a, b)
            elif t == "parameterScaleNormal":
                s -= stats.norm.logpdf(math.log(xi), a, b)
            elif t == "logNormal":
                s -= stats.norm.logpdf(math.log(xi), a, b) - math.log(xi)
            elif t == "uniform":
                s -= stats.uniform.logpdf(xi, a, b - a)
            else:
                raise AssertionError(t)
        return s

    rng = np.random.default_rng(3)
    diffs = []
    for _ in range(8):
        x = np.exp(rng.uniform(np.log(LO), np.log(HI)))
        diffs.append(nlp(x) - float(pr.term(x)))
    assert np.ptp(diffs) <= 1e-9 * max(1.0, abs(diffs[0]))


def test_hierarchical_lognormal_partial_pooling(tmp_path):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    txt = ('[global]\nmode = "penalty"\nsource = "s"\n'
           + "".join(f"[group.{g}]\nfamily = \"flat\"\nsource = \"s\"\n"
                     for g in ("A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"))
           + '[group.c_k]\nfamily = "hierarchical_lognormal"\ncenter = 0.3\nwidth = 1.0\nhyper_width = 2.0\n'
             'source = "s"\n')
    pr = resolve(load_spec(_spec(tmp_path, txt)), NAMES, LO, HI)
    x = np.full(len(NAMES), 0.5)
    x[0], x[1] = 0.2, 0.8
    r = np.asarray(pr.residuals(x))
    m = 0.5 * (math.log(0.2) + math.log(0.8))
    np.testing.assert_allclose(sorted(r), sorted([(m - math.log(0.3)) / 2.0, math.log(0.2) - m, math.log(0.8) - m]))
    with pytest.raises(ValueError, match="hierarchical"):
        pr.to_petab()


def test_objective_prior_through_the_interface(tmp_path, no_mass_check):
    """objective_np.Objective: prior=None and a mode-"none" Prior give the same (data-only) objective, bit for bit;
    a linear-scale Prior adds exactly its term to the data terms. The data term depends on θ only through the
    trajectory, so a fixed trajectory stands in for the SBML simulation here."""
    from types import SimpleNamespace

    from phoskintime.networkmodel.model.backend import detect_data_mode
    from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
    from phoskintime.networkmodel.fit.objective_np import Objective
    from phoskintime.networkmodel.model.parameterisation import to_physical_np
    from phoskintime.networkmodel.fit.priors import load_spec, resolve
    from tests.dummy_fixtures import networkmodel_dummy_frames

    idx, df_prot, df_rna, df_pho, time_grid = networkmodel_dummy_frames(include_rna=True, include_phospho=True)
    loss_data = prepare_fast_loss_data(idx, df_prot, df_rna, df_pho, time_grid)
    mode = detect_data_mode(loss_data=loss_data)
    Y = np.random.default_rng(5).uniform(0.5, 1.5, (time_grid.size, 6))
    names = ["A_i[a]", "B_i[a]"]
    lo, hi = np.full(2, 1e-3), np.full(2, 5.0)
    none = resolve(load_spec(_spec(tmp_path, '[global]\nmode = "none"\nsource = "s"\n')), names, lo, hi)
    leg_txt = ('[global]\nmode = "penalty"\nstrength = 0.1\naggregation = "mean"\nsource = "s"\n'
               '[group.A_i]\nfamily = "normal"\ncenter = 1.0\nwidth = 1.0\nsource = "s"\n'
               '[group.B_i]\nfamily = "normal"\ncenter = 0.05\nwidth = 1.0\nsource = "s"\n')
    leg = resolve(load_spec(_spec(tmp_path, leg_txt)), names, lo, hi)

    def objective(prior):
        problem = SimpleNamespace(sys=SimpleNamespace(), prior=prior, lambdas={}, loss_data=loss_data,
                                  data_mode=mode, slices={"A_i": slice(0, 1), "B_i": slice(1, 2)},
                                  solver_times=time_grid, noise=None)
        ob = Objective(problem)
        ob.trajectory = lambda theta: (time_grid, Y)
        return ob

    th = np.asarray([0.1, 0.2])
    r0, rn, rl = (objective(p).terms(th) for p in (None, none, leg))
    assert r0["objective"] == rn["objective"] and "prior" not in rn["breakdown"]
    rates = to_physical_np(th)
    assert rl["breakdown"]["prior"] == leg.term(rates)
    assert rl["objective"] == r0["objective"] + leg.term(rates)


def test_hierarchical_hyper_residual_uses_the_mean_log_centre(tmp_path):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    txt = ('[global]\nmode = "penalty"\nsource = "s"\n'
           + "".join(f"[group.{g}]\nfamily = \"flat\"\nsource = \"s\"\n"
                     for g in ("A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"))
           + '[group.c_k]\nfamily = "hierarchical_lognormal"\ncenter = "kinopt_beta"\ncenter_fallback = 1.0\n'
             'width = 1.0\nhyper_width = 2.0\nsource = "s"\n')
    pr = resolve(load_spec(_spec(tmp_path, txt)), NAMES, LO, HI, kinopt_beta={"K0": 0.3})  # K1 -> fallback 1.0
    x = np.full(len(NAMES), 0.5)
    x[0], x[1] = 0.2, 0.8
    r = np.asarray(pr.residuals(x))
    m = 0.5 * (math.log(0.2) + math.log(0.8))
    hyper = (m - 0.5 * (math.log(0.3) + math.log(1.0))) / 2.0
    assert np.any(np.isclose(r, hyper, rtol=0, atol=1e-15))


def test_every_prior_passes_the_mass_check_shipped_ones_too(tmp_path):
    """V73 (3), owner decision 2026-12-22: every prior is truncated to its bounds and must keep MIN_MASS of its mass
    inside them; a copy of a prior the package ships gets no exemption."""
    import json
    import tomllib

    from phoskintime.networkmodel.fit.priors import PriorSpecError, load_spec, resolve
    from phoskintime.networkmodel.model.mechanism import MODELS_DIR

    shipped = next(p["prior"] for p in tomllib.loads((MODELS_DIR / "distributive.toml").read_text())["parameters"]
                   if p["id"] == "k_basal")

    def text(entry):
        body = "".join(f"{k} = {json.dumps(v)}\n" for k, v in entry.items())
        return ('[global]\nmode = "penalty"\nstrength = 1.0\naggregation = "sum"\nsource = "s"\n'
                f'[group.k_basal]\n{body}')

    names, lo, hi = ["k_basal[P0_S1]"], np.array([0.02]), np.array([0.5])
    # the former shipped k_basal prior (centre 0.1, width 2.0) on a box too narrow for its width: refused, no exemption
    former = {**shipped, "center": 0.1, "width": 2.0}
    with pytest.raises(PriorSpecError, match="prior mass"):
        resolve(load_spec(_spec(tmp_path, text(former))), names, lo, hi)
    # the shipped one takes its centre and width from the bounds (owner decision 2026-12-22): it passes on any box
    assert shipped["center"] == "design_geomean" and shipped["width"] == "design_range/4"
    resolve(load_spec(_spec(tmp_path, text(shipped))), names, lo, hi)


def test_within_bounds_width_keeps_95_percent_of_the_mass_inside(tmp_path):
    """c_k's shipped width (owner decision 2026-12-22): range/4, narrowed to d/1.96 for a centre a distance d from the
    nearer bound, so the mass check passes for any centre strictly inside the box; at the middle it is range/4."""
    import math

    from phoskintime.networkmodel.fit.priors import MIN_MASS, _mass_inside, _resolve_width

    lo, hi = 1.0975e-4, 5.0
    entry = {"width": "design_range/4_within_bounds"}
    quarter = (math.log(hi) - math.log(lo)) / 4.0
    assert _resolve_width("p", entry, lo, hi, "log", math.sqrt(lo * hi)) == quarter
    for c in (1.0, 4.9, 2e-4, 0.01):
        w = _resolve_width("p", entry, lo, hi, "log", c)
        assert 0.0 < w <= quarter and _mass_inside("lognormal", "log", c, w, lo, hi) >= MIN_MASS, c
    assert _resolve_width("p", {"width": "design_range/4"}, lo, hi, "log", 1.0) == quarter
