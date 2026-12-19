"""[[assignments]] (KNOWN_ISSUES V50): the derived quantities S, Ptotal, TFinput, q and synth declared in the file.

The shipped files write v0.7.1's formulas; ``exchange.sbml.make_plan`` expands them to v0.7.1's strings (the golden
record checks the SBML math). A file can replace one of them or add new ones; here they compile to SBML and the
model computes what the file says.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.assignments import (DEFAULT, Assignment, AssignmentError, expand, is_shipped,
                                                        parse_assignments)

S_SHIPPED = 'formula = "sum(site_kinases, ({w}) * {K})"'


# ---- the expansion --------------------------------------------------------------------------------------------------
def test_sum_prod_and_empty_sets():
    edges = [{"w": 2.0, "K": "K_a"}, {"w": -0.5, "K": "K_b"}]
    assert expand("sum(site_kinases, ({w}) * {K})", {}, {"site_kinases": edges}) == "(2.0) * K_a + (-0.5) * K_b"
    assert expand("prod(site_kinases, {K})", {}, {"site_kinases": edges}) == "K_a * K_b"
    assert expand("sum(site_kinases, {K})", {}, {"site_kinases": []}) == "0"
    assert expand("prod(site_kinases, {K})", {}, {"site_kinases": []}) == "1"
    # inside a formula the expansion keeps its precedence; alone or in its own parentheses it is written as is
    assert expand("sum(site_kinases, {K}) / 2", {}, {"site_kinases": edges}) == "(K_a + K_b) / 2"
    assert expand("(sum(site_kinases, {K})) / 2", {}, {"site_kinases": edges}) == "(K_a + K_b) / 2"


def test_sign_filters_and_abs_w():
    edges = [{"w": 2.0, "K": "K_a"}, {"w": -0.5, "K": "K_b"}]
    f = "sum(site_kinases[w > 0], ({w}) * {K}) / (1 + sum(site_kinases[w < 0], ({abs_w}) * {K}))"
    assert expand(f, {}, {"site_kinases": edges}) == "(2.0) * K_a / (1 + (0.5) * K_b)"


def test_placeholders_of_the_scope():
    assert expand("{A} * (1 + {q})", {"A": "A_g", "q": "q_g"}, {}) == "A_g * (1 + q_g)"
    with pytest.raises(AssignmentError, match=r"unknown placeholder \{Z\}"):
        expand("{Z} + 1", {"A": "A_g"}, {})
    with pytest.raises(AssignmentError, match="reads one of the sets"):
        expand("sum(kinases, {K})", {}, {})
    with pytest.raises(AssignmentError, match="needs a set and a term"):
        expand("sum(site_kinases)", {}, {"site_kinases": []})


# ---- the loader -----------------------------------------------------------------------------------------------------
def test_the_shipped_files_declare_the_defaults():
    for fam in ("distributive", "sequential", "combinatorial", "saturation"):
        assert M.load(M.MODELS_DIR / f"{fam}.toml").assignments == DEFAULT
    assert parse_assignments([], "x") == DEFAULT
    assert all(is_shipped(a) for a in DEFAULT)


def test_a_file_replaces_one_and_adds_another():
    out = parse_assignments([{"id": "S", "per": "site", "formula": "prod(site_kinases, {K})"},
                             {"id": "Pphos", "per": "protein", "formula": "sum(forms, {state}) - {P}"}], "x")
    ids = [a.id for a in out]
    assert ids == ["K", "S", "Ptotal", "TFinput", "q", "synth", "Pphos"]
    assert out[1].formula == "prod(site_kinases, {K})" and not is_shipped(out[1])


@pytest.mark.parametrize("entries, message", [
    ([{"id": "S", "per": "protein", "formula": "1"}], "S is per site"),
    ([{"id": "x", "per": "gene", "formula": "1"}], "per must be one of"),
    ([{"id": "x_y", "per": "site", "formula": "1"}], "letters and digits"),
    ([{"id": "A", "per": "protein", "formula": "1"}], "already a parameter group"),
    ([{"id": "x", "per": "protein", "formula": "sum(site_kinases, {K})"}], "read per site, not per protein"),
    ([{"id": "x", "per": "site", "formula": "1", "colour": 1}], "unknown key"),
    ([{"id": "x", "per": "site", "formula": "1"}, {"id": "x", "per": "site", "formula": "2"}], "declared twice"),
    ([{"id": "x", "per": "site", "formula": " "}], "non-empty"),
])
def test_bad_assignments_are_refused(entries, message):
    with pytest.raises(AssignmentError, match=message):
        parse_assignments(entries, "x", parameter_ids=["A", "B", "C", "D", "E", "ck", "tf_scale", "Dp"])


def test_the_loader_refuses_a_bad_assignment(tmp_path):
    f = tmp_path / "m.toml"
    f.write_text((M.MODELS_DIR / "distributive.toml").read_text().replace(S_SHIPPED, 'formula = "sum(nope, {K})"'))
    with pytest.raises(M.MechanismError, match="reads one of the sets"):
        M.load(f)


# ---- compiled -------------------------------------------------------------------------------------------------------
def _model(tmp_path, text):
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    path = tmp_path / "custom.toml"
    path.write_text(text + EXPR, encoding="utf-8")
    kin, tf = _example_edges()
    model = U.build(path, kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    import roadrunner

    return roadrunner.RoadRunner(str(model.write(tmp_path / "out")))


@pytest.mark.parametrize("family", ["distributive", "combinatorial"])
def test_a_replaced_and_a_new_assignment_compile_and_compute(tmp_path, family):
    text = (M.MODELS_DIR / f"{family}.toml").read_text(encoding="utf-8").replace(
        S_SHIPPED, 'formula = "prod(site_kinases, {K})"')
    text += '''
[[assignments]]
id = "Pmod"
per = "protein"
formula = "sum(forms, {state}) / {Ptotal}"
doc = "a test quantity: 1 at every time"
'''
    rr = _model(tmp_path, text)
    for end in (None, 30.0):  # at the start, then after a simulation (the values at its last time)
        if end is not None:
            assert np.isfinite(np.asarray(rr.simulate(0.0, end, 7))).all()
        # S of A's site S_2 (kinases K1 and K2): the product of their drives, not the sum
        assert rr["S_A_S_2"] == pytest.approx(rr["Kt_K1"] * rr["Kt_K2"], rel=1e-12)
        assert rr["Pmod_A"] == pytest.approx(1.0, rel=1e-12)


def test_the_smoothing_lambda_needs_the_shipped_assignment():
    from phoskintime.networkmodel.exchange.sbml import smoothing_expressions

    custom = tuple(Assignment("S", "site", "prod(site_kinases, {K})") if a.id == "S" else a for a in DEFAULT)
    sys_obj = SimpleNamespace(smoothing_targets={"W1": object()}, mechanism=SimpleNamespace(assignments=custom))
    with pytest.raises(ValueError, match=r"lambda_kin is fitted.*S does not read \{lambda_kin\}"):
        smoothing_expressions(SimpleNamespace(), sys_obj, {"lambda_kin": 0.5})
