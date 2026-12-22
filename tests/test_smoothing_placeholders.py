"""λ option 1 (owner decision 2026-12-19): with the weight-smoothing λ fitted, a mechanism file's own S and TFinput
write the smoothed weight themselves with ``{w0}``, ``{w1}`` and ``{lambda_kin}`` / ``{lambda_tf}``; ``{deg}`` is
then TF(λ)'s degree. Written as v0.7.1's blend, they give the shipped rewrite's right-hand side."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.model import mechanism as M
from tests.test_export_petab import Sys

OWN_S = "sum(site_kinases, ({w0} + {lambda_kin} * ({w1} - {w0})) * {K})"
OWN_TF = "(sum(regulators, ({w0} + {lambda_tf} * ({w1} - {w0})) * {driver})) / ({deg})"
SHIPPED_S = "sum(site_kinases, ({w}) * {K})"
SHIPPED_TF = "(sum(regulators, ({w}) * {driver})) / ({deg})"


def _mechanism(tmp_path, s=SHIPPED_S, tf=SHIPPED_TF):
    text = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    assert text.count(f'formula = "{SHIPPED_S}"') == 1 and text.count(f'formula = "{SHIPPED_TF}"') == 1
    text = text.replace(f'formula = "{SHIPPED_S}"', f'formula = "{s}"').replace(
        f'formula = "{SHIPPED_TF}"', f'formula = "{tf}"')
    path = tmp_path / "own.toml"
    path.write_text(text, encoding="utf-8")
    return M.load(path)


def _system(lam, which):
    s = Sys(0)
    W0, TF0 = s.W_global.copy(), s.tf_mat.copy()
    # W1 adds an edge W0 does not have: the sets run over both targets' edges
    w1 = W0.toarray() * [[2.0, 0.5]]
    w1[w1 == 0] = 0.3
    W1, TF1 = csr_matrix(w1), csr_matrix(TF0.toarray() * 3.0)
    s.smoothing_targets = {"W0": W0, "W1": W1, "TF0": TF0, "TF1": TF1}
    if "lambda_kin" in which:
        s.W_global = csr_matrix(W0.toarray() + lam * (W1.toarray() - W0.toarray()))
    if "lambda_tf" in which:
        s.tf_mat = csr_matrix(TF0.toarray() + lam * (TF1.toarray() - TF0.toarray()))
        s.tf_deg = np.maximum(np.abs(s.tf_mat.toarray()).sum(axis=1), 1e-12)
    return s


@pytest.mark.parametrize("which", [("lambda_kin",), ("lambda_tf",), ("lambda_kin", "lambda_tf")])
def test_a_files_own_blend_equals_the_shipped_rewrite(tmp_path, which):
    lam = 0.35
    s = _system(lam, which)
    fitted = {**s.p, **{k: lam for k in which}}
    shipped = ex.make_plan(s, fitted, model_code=0, mechanism=_mechanism(tmp_path))
    own = ex.make_plan(s, fitted, model_code=0, mechanism=_mechanism(
        tmp_path, OWN_S if "lambda_kin" in which else SHIPPED_S, OWN_TF if "lambda_tf" in which else SHIPPED_TF))
    y = s.y0() + 0.2
    assert own.assignments != shipped.assignments or which == ()  # the file's own formulas, not the rewrite
    for other in (lam, 0.8):  # the λ is a parameter of the rules: the two agree away from the fitted value too
        for plan in (shipped, own):
            plan.parameters.update({k: other for k in which})
        np.testing.assert_allclose(ex.evaluate_reaction_plan_rhs(own, s, 2.0, y),
                                   ex.evaluate_reaction_plan_rhs(shipped, s, 2.0, y), rtol=1e-12)


def test_a_files_own_s_without_its_lambda_is_refused(tmp_path):
    s = _system(0.35, ("lambda_kin",))
    mech = _mechanism(tmp_path, s="sum(site_kinases, ({w}) * {K}) * 1")
    with pytest.raises(ValueError, match=r"does not read \{lambda_kin\}"):
        ex.make_plan(s, {**s.p, "lambda_kin": 0.35}, model_code=0, mechanism=mech)


def test_the_lambda_placeholders_exist_only_when_it_is_fitted(tmp_path):
    s = Sys(0)
    with pytest.raises(ValueError, match="lambda_kin"):
        ex.make_plan(s, s.p, model_code=0, mechanism=_mechanism(tmp_path, OWN_S))
