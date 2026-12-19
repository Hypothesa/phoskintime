"""K, the kinase's activity, is an [[assignments]] entry (model.assignments): the default ``{ck} * {drive}`` is
v0.7.1's K = c_k * PCHIP (the golden record checks the compiled SBML of the shipped files); a file's own K replaces
it, and ``if_protein(a, b)`` chooses per kinase when the model is compiled."""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.assignments import AssignmentError, parse_assignments

EXAMPLES = M.MODELS_DIR / "examples"
OWN_K = '"{ck} * if_protein({protein.act}, {drive})"'


def _t1_with_own_k(tmp_path):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    text = (EXAMPLES / "site_weighted_activity.toml").read_text(encoding="utf-8")
    text = text.replace('formula = "{ck} * {drive}"', f"formula = {OWN_K}", 1)
    text = text.replace('formula = "sum(site_kinases, ({w}) * {K} * {kinase.act})"',
                        'formula = "sum(site_kinases, ({w}) * {K})"', 1)
    path = tmp_path / "own_k.toml"
    path.write_text(text + EXPR, encoding="utf-8")
    vals = {**VALUES, "beta0": 1.0, "beta_site": 1.0}
    kin, tf = _example_edges()
    model = U.build(path, kin, tf, parameters=vals, provenance={g: "user" for g in vals})
    import roadrunner

    return roadrunner.RoadRunner(str(model.write(tmp_path / "out_own_k")))


def test_the_shipped_files_declare_the_default_k():
    for name in ("distributive", "sequential", "combinatorial", "saturation"):
        k = [a for a in M.load(M.MODELS_DIR / f"{name}.toml").assignments if a.id == "K"]
        assert len(k) == 1 and k[0].formula == "{ck} * {drive}" and k[0].per == "kinase"


def test_a_files_k_replaces_the_drive_of_a_modelled_kinase(tmp_path):
    rr = _t1_with_own_k(tmp_path)
    # K1 is a protein of the example network: Kt_K1 = ck_K1 * act_K1 (its drive is not read); K2 is not: ck * drive
    for _ in range(2):
        assert rr["Kt_K1"] == pytest.approx(rr["ck_K1"] * rr["act_K1"], rel=1e-12)
        assert rr["Kt_K2"] == pytest.approx(rr["ck_K2"] * rr["K_K2"], rel=1e-12)
        assert rr["S_A_S_2"] == pytest.approx(rr["Kt_K1"] + rr["Kt_K2"], rel=1e-12)
        assert np.isfinite(np.asarray(rr.simulate(0.0, 30.0, 7))).all()


@pytest.mark.parametrize("formula, message", [
    ("{drive}", "gain"),
    ("{ck} * {K}", "itself"),
])
def test_a_k_without_its_gain_or_reading_itself_is_refused(formula, message):
    with pytest.raises(AssignmentError, match=message):
        parse_assignments([{"id": "K", "per": "kinase", "formula": formula}], "x")


def test_if_protein_is_for_kinase_assignments_only():
    with pytest.raises(AssignmentError, match="per = 'kinase'"):
        parse_assignments([{"id": "Z", "per": "site", "formula": "if_protein(1, 2)"}], "x")


def test_if_protein_chooses_when_the_model_is_compiled():
    from phoskintime.networkmodel.model.assignments import _if_protein

    f = "{ck} * if_protein({protein.act} * if_protein(2, 3), {drive}) + my_if_protein(1)"
    assert _if_protein(f, True) == "{ck} * ({protein.act} * (2)) + my_if_protein(1)"
    assert _if_protein(f, False) == "{ck} * ({drive}) + my_if_protein(1)"
