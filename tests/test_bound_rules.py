"""Parameter bounds from the mechanism file (mechanism v2, step 3): the expression language, the rule evaluator, and
the parity of the four built-in files with v0.7.1's reference_bounds.calculate_bio_bounds on every branch of its rules."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from phoskintime.networkmodel.model import bound_rules as br
from phoskintime.networkmodel.model import mechanism as mech
from phoskintime.networkmodel.model.expressions import ExpressionError, parse
from tests.test_design_bounds import GRIDS
from tests.mechanism_files import written_out
from tests import reference_bounds as rb  # v0.7.1's bounds: the parity reference

CODES = {"distributive": 0, "sequential": 1, "combinatorial": 2, "saturation": 4}


# ---- the expression language ----------------------------------------------------------------------------------------
def test_expressions_evaluate_in_written_order():
    assert parse("2 * 3 + 4").evaluate({}) == 10.0
    assert parse("2 ^ 3").evaluate({}) == 8.0 and parse("2 ** 3").evaluate({}) == 8.0
    assert parse("-x ^ 2").evaluate({"x": 3.0}) == -9.0
    assert parse("clip(0.1 / v, 5, 15)").evaluate({"v": 0.001}) == 15.0
    assert parse("if_else(v <= 0, 15, 0.1 / v)").evaluate({"v": 0.0}) == 15.0  # the branch not taken is not run
    assert parse("B.lower * 2").evaluate({"B": {"lower": 1.5}}) == 3.0
    assert parse("var(k)").evaluate({"k": np.array([1.0, 3.0])}) == 1.0
    assert parse(0.5).evaluate({}) == 0.5
    assert parse("B.lower").names == frozenset({"B.lower"}) and parse("var(k) + a").arrays == frozenset({"k"})


@pytest.mark.parametrize("text", ["__import__('os')", "x.y.z", "f(1)", "lambda: 1", "[1, 2]", "x[0]", "'a'",
                                  "True", "a if b else c", "1 < x < 2", "min(1)", "var(1 + x)", "clip(1, 2)",
                                  "x and y", "", "min", "exp(x, y)", "max(a=1, b=2)"])
def test_anything_outside_the_language_is_refused(text):
    with pytest.raises(ExpressionError):
        parse(text)


def test_evaluation_errors_name_the_expression():
    with pytest.raises(ExpressionError, match="unknown name 'q'"):
        parse("q + 1").evaluate({})
    with pytest.raises(ExpressionError, match="1 / x"):
        parse("1 / x").evaluate({"x": 0.0})
    with pytest.raises(ExpressionError, match="unknown reference"):
        parse("B.upper").evaluate({"B": {"lower": 1.0}})


# ---- the rules ------------------------------------------------------------------------------------------------------
def _q(has_data=True, **extra):
    v = {"k_min_rna": 0.01, "k_max_rna": 1.0, "R_lo": 0.5, "R_hi": 2.0, "tf_edges": 1.0}
    v.update(extra)
    return br.Quantities(values=v, has_data=has_data)


def test_coupled_rules_are_evaluated_in_dependency_order_and_recorded():
    rules = {"A": br.rule("A", "B.lower * R_lo", "B.upper * R_hi"), "B": br.rule("B", "k_min_rna", "k_max_rna")}
    out, rec = br.evaluate(rules, _q())
    assert out == {"B": (0.01, 1.0), "A": (0.01 * 0.5, 1.0 * 2.0)}
    assert rec["A"] == {"lower_rule": "B.lower * R_lo", "upper_rule": "B.upper * R_hi", "lower": 0.005, "upper": 2.0,
                        "data": "data", "doc": ""}


def test_a_cycle_an_unknown_group_or_name_is_an_error():
    with pytest.raises(br.BoundRuleError, match="cycle: A -> B -> A"):
        br.evaluate({"A": br.rule("A", "B.lower", "1"), "B": br.rule("B", "A.lower", "1")}, _q())
    with pytest.raises(br.BoundRuleError, match="have no rule"):
        br.evaluate({"A": br.rule("A", "C.lower", "1")}, _q())
    with pytest.raises(br.BoundRuleError, match="unknown name 'R_mid'"):
        br.rule("A", "R_mid", "1")
    with pytest.raises(br.BoundRuleError, match="lower or"):
        br.rule("A", "B.middle", "1")


def test_absent_groups_are_left_out_before_evaluation_with_no_retry():
    """V73 (1), owner decision 2026-12-22: groups with no parameter in the network are removed before the rules run;
    a rule may name their bounds in a branch it does not take, and a rule that uses them is an error at once (one
    evaluation, no second pass without the failing group)."""
    rules = {"A": br.rule("A", "if_else(tf_edges > 0, 1 + T.lower, 1)", "if_else(tf_edges > 0, 1 + T.upper, 2)")}
    out, _ = br.evaluate(rules, _q(tf_edges=0.0), absent=frozenset({"T"}))
    assert out == {"A": (1.0, 2.0)} and "T" not in out  # the branch not taken never reads T's NaN
    with pytest.raises(br.BoundRuleError, match="nan"):
        br.evaluate(rules, _q(tf_edges=1.0), absent=frozenset({"T"}))
    with pytest.raises(br.BoundRuleError, match="have no rule"):  # without absent: an unknown group
        br.evaluate(rules, _q(tf_edges=0.0))


def test_mechanism_bounds_evaluates_once_without_the_empty_groups(monkeypatch):
    """utils.mechanism_bounds: the groups with no entities are taken out before the single br.evaluate call."""
    from phoskintime.networkmodel import utils

    calls = []
    real = br.evaluate

    def spy(rules, q, *, absent=frozenset()):
        calls.append((set(rules), set(absent)))
        return real(rules, q, absent=absent)

    monkeypatch.setattr(br, "evaluate", spy)
    idx, df_prot, df_rna, tf, kin = _case(tf_density="none")
    idx.tfs = []  # a network without TF edges: tf_scale has no parameter
    got, _ = utils.mechanism_bounds(mech.builtin(CODES["distributive"]), idx, df_prot, df_rna, tf, kin,
                                    time_points=GRIDS)
    assert "tf_scale" not in got
    assert len(calls) == 1, calls
    rules, absent = calls[0]
    assert "tf_scale" in absent and not (rules & absent)


def test_without_data_a_data_rule_needs_bounds_without_data():
    r = br.rule("A", "R_lo", "R_hi")
    with pytest.raises(br.BoundRuleError, match="no data: give the group bounds_without_data"):
        br.evaluate({"A": r}, _q(has_data=False))
    r = br.rule("A", "R_lo", "R_hi", lower_without_data="0.2", upper_without_data="5")
    out, rec = br.evaluate({"A": r}, _q(has_data=False))
    assert out["A"] == (0.2, 5.0) and rec["A"]["data"] == "no data" and rec["A"]["lower_rule"] == "0.2"
    assert br.evaluate({"A": r}, _q())[0]["A"] == (0.5, 2.0)  # with data: the data rule
    with pytest.raises(br.BoundRuleError, match="needs both"):
        br.rule("A", "1", "2", lower_without_data="1")


def test_a_non_finite_or_inverted_bound_is_an_error():
    with pytest.raises(br.BoundRuleError, match="lower 2 > upper 1"):
        br.evaluate({"A": br.rule("A", "2", "1")}, _q())
    with pytest.raises(br.BoundRuleError, match="evaluates to inf"):
        br.evaluate({"A": br.rule("A", "1", "1e308 * R_hi * 10")}, _q())
    with pytest.raises(br.BoundRuleError, match="math range error"):  # an overflow inside a function
        br.evaluate({"A": br.rule("A", "1", "exp(1000.0 * R_hi)")}, _q())


def test_the_loader_takes_any_groups_but_every_group_the_rates_read(tmp_path):
    # named parameters (phase 1): a file declares the groups it has, any subset, but every group its formulas read
    text = written_out("distributive")  # the skeleton written out: the file's own [[parameters]] are all of them
    head = text.split("\n# ---- parameter bounds")[0]
    (tmp_path / "none.toml").write_text(head)
    m = mech.load(tmp_path / "none.toml")
    assert m.bounds == {} and set(mech.bound_rules_of(m)) == {*mech.PARAMETER_GROUPS, "k_basal"}
    one = head + ('\n[[parameters]]\nid = "B_i"\nper = "protein"\nsbml = "B"\n'
                  'bounds = { lower = "k_min_rna", upper = "k_max_rna" }\n')
    (tmp_path / "one.toml").write_text(one)
    with pytest.raises(mech.MechanismError, match=r"rate reads \{C\} \(C_i\), a parameter group the file does not declare; add its \[\[parameters\]\]"):
        mech.load(tmp_path / "one.toml")
    (tmp_path / "bad.toml").write_text(head + '\n[[parameters]]\nid = "B_i"\nbounds = { lower = "R_mid", upper = "1" }\n')
    with pytest.raises(mech.MechanismError, match="unknown name 'R_mid'"):
        mech.load(tmp_path / "bad.toml")
    (tmp_path / "key.toml").write_text(head + '\n[[parameters]]\nid = "B_i"\ncolour = 1\n')
    with pytest.raises(mech.MechanismError, match="unknown key"):
        mech.load(tmp_path / "key.toml")


# ---- parity with v0.7.1 ---------------------------------------------------------------------------------------------
def _case(*, tf_density="sparse", var="normal", rna="data", n_sites=(3, 1), prot="data"):
    idx = SimpleNamespace(N=2, n_sites=list(n_sites), kinases=["K1", "K2"], proteins=["P1", "P2"],
                          sites=[[f"S_{i + 1}" for i in range(n)] for n in n_sites])  # no tfs: tf_scale kept
    df_prot = pd.DataFrame({"fc": [1.0, 1.2, 0.8]}) if prot == "data" else pd.DataFrame({"fc": []})
    df_rna = {"data": pd.DataFrame({"fc": [1.0, 1.5, 0.6]}), "empty": pd.DataFrame({"fc": []}),
              "high": pd.DataFrame({"fc": [3.0, 0.1, np.nan, -1.0]})}[rna]
    tf = {"none": np.zeros((2, 2)), "sparse": np.array([[0.0, 1.0], [0.0, 0.0]]),
          "dense": np.array([[1.0, -1.0], [2.0, 1.0]])}[tf_density]
    kmat = {"normal": 1.0 + 0.1 * np.array([[0.0, 1.0, -1.0], [0.0, 0.5, 0.5]]), "flat": np.ones((2, 3)),
            "wild": np.array([[0.1, 9.0, 0.5], [3.0, 0.2, 7.0]])}[var]
    return idx, df_prot, df_rna, sp.csr_matrix(tf), SimpleNamespace(Kmat=kmat)


CASES = [dict(), dict(tf_density="none"), dict(tf_density="dense"), dict(var="flat"), dict(var="wild"),
         dict(rna="empty"), dict(rna="high"), dict(prot="empty"), dict(n_sites=(1, 1)), dict(n_sites=(0, 5))]


@pytest.mark.parametrize("family", list(CODES))
@pytest.mark.parametrize("case", CASES, ids=[",".join(f"{k}={v}" for k, v in c.items()) or "base" for c in CASES])
def test_the_built_in_rules_equal_calculate_bio_bounds_bit_for_bit(monkeypatch, family, case):
    import phoskintime.networkmodel.utils as u

    monkeypatch.setattr(rb, "MODEL", CODES[family])
    idx, df_prot, df_rna, tf, kin = _case(**case)
    ref = rb.calculate_bio_bounds(idx, df_prot, df_rna, tf, kin, time_points=GRIDS)
    m = mech.builtin(CODES[family])
    got, rec = u.mechanism_bounds(m, idx, df_prot, df_rna, tf, kin, time_points=GRIDS)
    assert "check" not in rec  # v0.7.4: no cross-check in the run
    for g in mech.PARAMETER_GROUPS:
        assert got[g] == (float(ref[g][0]), float(ref[g][1])), g  # exact: the same float operations


@pytest.mark.parametrize("family", list(CODES))
def test_the_built_in_files_have_bounds_without_data(family):
    idx, _, _, tf, _ = _case()
    q = br.quantities(idx, tf_mat=tf, time_points=GRIDS, has_data=False)
    out, rec = br.evaluate(mech.builtin(CODES[family]).bounds, q)
    assert set(out) == {*mech.PARAMETER_GROUPS, "k_basal"} and all(r["data"] == "no data" for r in rec.values())
    assert all(0 < lo <= hi for lo, hi in out.values())
    assert out["c_k"][1] == 15.0


def test_a_file_with_other_rules_is_used(tmp_path, monkeypatch):
    import phoskintime.networkmodel.utils as u

    text = (mech.MODELS_DIR / "distributive.toml").read_text()
    text = text.replace('bounds = { lower = "if_else(tf_density < 2, 0.5, 0.1)", upper = "if_else(tf_density < 2, '
                        '5.0, 2.5)" }', 'bounds = { lower = "0.5", upper = "3" }')
    (tmp_path / "mine.toml").write_text(text)
    idx, df_prot, df_rna, tf, kin = _case()
    got, rec = u.mechanism_bounds(mech.load(tmp_path / "mine.toml"), idx, df_prot, df_rna, tf, kin, time_points=GRIDS)
    assert got["tf_scale"] == (0.5, 3.0)
    monkeypatch.setattr(rb, "MODEL", 0)
    ref = rb.calculate_bio_bounds(idx, df_prot, df_rna, tf, kin, time_points=GRIDS)
    differ = {g for g in got if g in ref and got[g] != (float(ref[g][0]), float(ref[g][1]))}
    assert differ == {"tf_scale", "A_i"}  # A_i reads tf_scale.upper
