"""[[bounds]] and the bounds table (model.bound_select; owner decision 2026-12-19)."""
from __future__ import annotations

import numpy as np
import pytest

from phoskintime.networkmodel.model import bound_select as bs
from phoskintime.networkmodel.model.bound_rules import Quantities
from phoskintime.networkmodel.model.parameter_table import ParameterTable


class Idx:
    proteins = ["TP53", "MDM2"]
    sites = [["S15", "S20"], ["S166"]]
    kinases = ["AKT1", "ATM"]


def _params():
    t = ParameterTable.default()
    slices, n = {}, 0
    sizes = {"protein": 2, "kinase": 2, "site": 3, "global": 1}
    for g in t.groups:
        if g.where == "no_kinase":  # k_basal (N32): no site of Idx lacks kinase weight
            continue
        slices[g.id] = slice(n, n + sizes[g.per])
        n += sizes[g.per]
    # sites x kinases: AKT1 -> TP53_S15 and MDM2_S166, ATM -> TP53_S15, TP53_S20
    W = np.array([[0.5, 0.5], [0.0, 1.0], [1.0, 0.0]])
    return bs.describe(t, slices, Idx(), W), {g.id: (1e-6, 10.0) for g in t.groups}


def _resolve(entries, table=()):
    params, groups = _params()
    parsed = list(bs.parse_entries(entries, "f.toml")) + list(table)
    return bs.resolve(parsed, params, groups, Quantities(values={"k_max_protein": 3.0})), params


def _row(res, name):
    return next(r for r in res.rows if r["parameter"] == name)


def test_levels_instance_over_selector_over_symbol_over_rule():
    res, _ = _resolve([
        {"symbol": "E", "lower": "1e-4", "upper": "5", "reason": "symbol"},
        {"symbol": "E", "select": {"protein": ["TP53"]}, "upper": 2, "reason": "selector"},
        {"id": "E_TP53", "lower": "0.01", "reason": "instance"},
    ])
    tp53, mdm2 = _row(res, "E_i[TP53]"), _row(res, "E_i[MDM2]")
    assert (tp53["lower"], tp53["upper"], tp53["level"]) == (0.01, 2.0, "instance")
    assert (mdm2["lower"], mdm2["upper"], mdm2["level"]) == (1e-4, 5.0, "symbol")
    assert _row(res, "A_i[TP53]")["level"] == "rule" and _row(res, "A_i[TP53]")["upper"] == 10.0


def test_selectors():
    res, _ = _resolve([
        {"symbol": "Dp", "select": {"edge": {"kinase": "AKT1"}}, "upper": "0.2", "reason": "edge"},
        {"select": {"id": "Dp_TP53_*", "site": "S20"}, "upper": 0.5, "reason": "glob and site"},
        {"select": {"id_regex": "^ck_(AKT1)$"}, "lower": "k_max_protein / 30", "reason": "regex, vocabulary"},
        {"select": {"tag": "kinase_gain", "kinase": "ATM"}, "upper": "c_k.upper / 2", "reason": "tag, ref"},
    ])
    assert _row(res, "Dp_i[TP53_S15]")["upper"] == 0.2 and _row(res, "Dp_i[MDM2_S166]")["upper"] == 0.2
    assert _row(res, "Dp_i[TP53_S20]")["upper"] == 0.5
    assert _row(res, "c_k[AKT1]")["lower"] == pytest.approx(0.1)
    assert _row(res, "c_k[ATM]")["upper"] == 5.0 and _row(res, "c_k[AKT1]")["upper"] == 10.0


def test_fix_and_its_precedence():
    res, _ = _resolve([
        {"symbol": "B", "fix": 0.05, "reason": "held"},
        {"id": "B_i[MDM2]", "upper": 1, "reason": "a bound at a more specific level replaces the fix"},
    ])
    assert _row(res, "B_i[TP53]")["fixed"] == 0.05 and _row(res, "B_i[MDM2]")["fixed"] is None
    assert list(res.fixed.values()) == [0.05]


def test_the_table_wins_at_equal_level(tmp_path):
    path = tmp_path / "b.csv"
    path.write_text("id,lower,upper,fix,reason\nE_TP53,,3,,table\nDp_*,,,0.1,glob fix\n", encoding="utf-8")
    rows, rec = bs.read_table(path)
    assert [r.level for r in rows] == [1, 2] and rec["rows"] == 2 and len(rec["sha256"]) == 64
    res, _ = _resolve([{"id": "E_TP53", "upper": 4, "reason": "file"}], rows)
    assert _row(res, "E_i[TP53]")["upper"] == 3.0 and "row 2" in _row(res, "E_i[TP53]")["source"]
    assert _row(res, "Dp_i[TP53_S20]")["fixed"] == 0.1


@pytest.mark.parametrize("entries, match", [
    ([{"symbol": "E", "select": {"protein": "XYZ"}, "upper": 1, "reason": "r"}], "matches no parameter"),
    ([{"symbol": "E", "upper": 1, "reason": "a"}, {"symbol": "E_i", "upper": 2, "reason": "b"}], "same level"),
    ([{"id": "E_TP53", "lower": 2, "upper": 1, "reason": "r"}], ">= upper"),
    ([{"id": "E_TP53", "lower": 1, "upper": 1, "reason": "r"}], ">= upper"),
    ([{"id": "E_TP53", "fix": 0, "reason": "r"}], "> 0"),
    ([{"symbol": "E", "fix": 1, "reason": "a"}, {"symbol": "E", "upper": 2, "reason": "b"}], "fixes it"),
])
def test_errors(entries, match):
    with pytest.raises(bs.BoundSelectError, match=match):
        _resolve(entries)


@pytest.mark.parametrize("entry, match", [
    ({"symbol": "E", "upper": 1}, "reason is required"),
    ({"symbol": "E", "reason": "r"}, "lower, upper or fix"),
    ({"symbol": "E", "fix": 1, "upper": 2, "reason": "r"}, "takes no lower"),
    ({"id": "E_TP53", "symbol": "E", "upper": 1, "reason": "r"}, "without symbol"),
    ({"select": {"colour": "red"}, "upper": 1, "reason": "r"}, "unknown selector"),
    ({"symbol": "E", "upper": "R_middle", "reason": "r"}, "unknown name"),
    ({"symbol": "E", "upper": 1, "reason": "r", "why": "x"}, "unknown key"),
])
def test_parse_errors(entry, match):
    with pytest.raises(bs.BoundSelectError, match=match):
        bs.parse_entries([entry], "f.toml")


def test_a_run_applies_them_and_bounds_show_lists_them(tmp_path):
    from typer.testing import CliRunner

    from phoskintime.config.cli import app
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model.params import _to_phys
    from phoskintime.networkmodel.run import api

    text = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    text += '''
[[bounds]]
symbol = "E"
select = { protein = "A" }
upper = "0.5"
reason = "test: narrowed"

[[bounds]]
id = "B_B"
fix = 0.07
reason = "test: held"
'''
    path = tmp_path / "with_bounds.toml"
    path.write_text(text.replace('name = "distributive"', 'name = "with_bounds"', 1), encoding="utf-8")
    conf = api.write_example(tmp_path / "proj")
    prob = api.problem(conf, ["--mechanism", str(path)], work_dir=tmp_path / "w")
    names = list(prob.parameter_names)
    e, b = names.index("E_i[A]"), names.index("B_i[B]")
    assert _to_phys(np.array([prob.upper[e]]))[0] == pytest.approx(0.5, rel=1e-12)
    assert prob.fixed_mask[b] and prob.lower[b] == prob.upper[b] == prob.theta_start[b]
    assert _to_phys(np.array([prob.theta_start[b]]))[0] == pytest.approx(0.07, rel=1e-12)
    assert prob.zero_influence["fixed_by_bounds"] == ["B_i[B]"]
    assert "B_i[B]" not in prob.zero_influence["names"]  # not labelled "not identifiable"
    rec = prob.bound_record["overrides"]
    assert [p["parameter"] for p in rec["parameters"]] == ["B_i[B]", "E_i[A]"]  # θ order

    res = CliRunner().invoke(app, ["bounds", "show", str(conf), "--mechanism", str(path), "--changed",
                                   "--out", str(tmp_path / "b.csv")])
    assert res.exit_code == 0, res.output
    assert "E_i[A]" in res.output and "B_i[B]" in res.output and "A_i[A]" not in res.output
    assert (tmp_path / "b.csv").is_file()


def test_validate_reports_a_bad_bounds_table(tmp_path):
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    missing = api.validate_inputs(conf, ["--bounds-table", str(tmp_path / "none.csv")])
    assert any("bounds_table" in e and "not found" in e for e in missing.errors)
    bad = tmp_path / "bad.csv"
    bad.write_text("id,upper\nE_A,1\n", encoding="utf-8")
    report = api.validate_inputs(conf, ["--bounds-table", str(bad)])
    assert any("bounds_table" in e and "reason" in e for e in report.errors)
