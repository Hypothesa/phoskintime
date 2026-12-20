"""The formula language (model.formula; owner decision Q3, 2026-12-19): parser, order-preserving printer, SymPy."""
from __future__ import annotations

import random

import pytest

from phoskintime.networkmodel.model import formula as F
from tests.mechanism_files import written_out


@pytest.mark.parametrize("text, col, match", [
    ("a + * b", 5, "unexpected '\\*'"),
    ("log(x)", 1, "use ln"),
    ("a + foo(b)", 5, "unknown function 'foo'"),
    ("exp(a, b)", 1, "takes 1 argument"),
    ("(a + b", 7, "expected '\\)'"),
    ("a $ b", 3, "unexpected character"),
    ("a < b < c", 7, "do not chain"),
    ("{S} * P", 1, "placeholder"),
    ("sum(s, w)", 1, "only in templates"),
    ("", 1, "empty"),
])
def test_errors_give_the_position(text, col, match):
    with pytest.raises(F.FormulaError, match=match) as err:
        F.parse(text, where="rate of x")
    assert err.value.pos == col - 1
    assert f"at column {col}" in str(err.value) and str(err.value).startswith("rate of x: ")
    assert str(err.value).splitlines()[-1] == "    " + " " * (col - 1) + "^"


def test_names_can_be_restricted():
    with pytest.raises(F.FormulaError, match="unknown name 'q'"):
        F.parse("k * q", names={"k"})
    assert F.names_of(F.parse("k * time", names={"k"})) == {"k", "time"}


def test_templates():
    t = F.parse("sum(site_kinases[w > 0], ({w}) * {K}) / ({deg} * {protein.act}) + if_protein(1, 2)", template=True)
    assert F.to_text(t) == "sum(site_kinases[w > 0], {w} * {K}) / ({deg} * {protein.act}) + if_protein(1, 2)"
    assert {"{w}", "{K}", "{deg}", "{protein.act}"} <= F.names_of(t)


def test_order_and_kind_are_kept():
    for text in ("1 + q + 0.000001", "a - b", "a / b", "a * b^-1", "a + -1 * b", "1e-12", "1.", "c - (a - b)",
                 "a^b^c", "(a^b)^c", "-a^b", "2 * -x", "piecewise(1, lt(t1, 2), 3)", "0.1 per_min * X",
                 "(time / 1 min)"):
        out = F.check(text)
        assert F.same_math(out, text), (text, out)
    assert F.check("1 + q + 0.000001") == "1 + q + 0.000001"  # not q + 1.000001
    assert F.check("((a) * (b))") == "a * b"


def test_sympy_is_unevaluated():
    import sympy as sp

    e = F.to_sympy(F.parse("1 + q + 0.000001"))
    assert isinstance(e, sp.Add) and len(e.args) == 2  # (1 + q) + 1e-6, nothing folded
    x = sp.Symbol("x")
    d = F.to_sympy(F.parse("k * x / (K + x)"), {"x": x})
    assert sp.simplify(sp.diff(d, x) - sp.Symbol("k") * sp.Symbol("K") / (sp.Symbol("K") + x) ** 2) == 0


# ---- randomised round trips ----------------------------------------------------------------------------------------
NAMES = ("a", "b", "k_1", "X_TP53_S15", "time")
NUMS = ("0", "1", "2", "0.5", "1.", ".25", "1e-12", "2.5E3", "0.000001")


def _tree(rng, depth, kind="num"):
    """A random well-typed tree: arithmetic on numbers, comparisons and and() as conditions."""
    if kind == "bool":
        if depth == 0 or rng.random() < 0.7:
            return F.Call(rng.choice(("lt", "geq")), (_tree(rng, depth - 1), _tree(rng, depth - 1)))
        return F.Call("and", (_tree(rng, depth - 1, "bool"), _tree(rng, depth - 1, "bool")))
    if depth <= 0 or rng.random() < 0.25:
        return F.Num(rng.choice(NUMS)) if rng.random() < 0.4 else F.Name(rng.choice(NAMES))
    r = rng.random()
    if r < 0.5:
        return F.Binary(rng.choice("+-*/^"), _tree(rng, depth - 1), _tree(rng, depth - 1))
    if r < 0.6:
        return F.Unary("-", _tree(rng, depth - 1))
    fn = rng.choice(("abs", "exp", "ln", "sqrt", "pow", "max", "piecewise"))
    if fn == "piecewise":
        pieces = []
        for _ in range(rng.randint(1, 2)):
            pieces += [_tree(rng, depth - 1), _tree(rng, depth - 1, "bool")]
        return F.Call(fn, tuple(pieces + [_tree(rng, depth - 1)]))
    n = {"pow": 2, "max": rng.randint(1, 3)}.get(fn, 1)
    return F.Call(fn, tuple(_tree(rng, depth - 1) for _ in range(n)))


def _reference(node):
    """Every operation in its own parentheses: the grouping no reader can mistake."""
    if isinstance(node, (F.Num, F.Name)):
        return F.to_text(node)
    if isinstance(node, F.Unary):
        return f"({node.op}({_reference(node.arg)}))"
    if isinstance(node, F.Binary):
        return f"(({_reference(node.left)}) {node.op} ({_reference(node.right)}))"
    return f"{node.name}({', '.join(_reference(a) for a in node.args)})"


@pytest.mark.parametrize("seed", range(20))
def test_random_trees_round_trip(seed):
    rng = random.Random(seed)
    for _ in range(50):
        tree = _tree(rng, rng.randint(1, 5))
        text = F.to_text(tree)
        again = F.parse(text)
        assert again == tree, (text, again)                       # printer and parser are inverse
        assert F.to_text(again) == text                           # the printer is a fixed point
        assert F.same_math(text, _reference(tree)), text          # libsbml reads the grouping we meant
        F.to_sympy(again)                                         # and SymPy can be built from it


def test_the_shipped_files_formulas_parse_as_templates():
    import tomllib

    from phoskintime.networkmodel.model import mechanism as M

    files = sorted(M.MODELS_DIR.glob("*.toml")) + sorted((M.MODELS_DIR / "examples").glob("*.toml"))
    n = 0
    for path in files:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
        for r in doc.get("reactions", []):
            F.parse(r["rate"], template=True, where=f"{path.name} {r['kind']}")
            n += 1
        for a in doc.get("assignments", []):
            F.parse(a["formula"], template=True, where=f"{path.name} {a['id']}")
            n += 1
    assert n > 50


def test_a_file_with_a_bad_rate_is_refused_with_the_position(tmp_path):
    from phoskintime.networkmodel.model import mechanism as M

    text = written_out("distributive")  # protein_decay written out (the skeleton's)
    assert 'rate = "{D} * {P}"' in text
    path = tmp_path / "bad.toml"
    path.write_text(text.replace('rate = "{D} * {P}"', 'rate = "log({D}) * {P}"', 1), encoding="utf-8")
    with pytest.raises(M.MechanismError, match="use ln") as err:
        M.load(path)
    assert "at column 1" in str(err.value) and "protein_decay" in str(err.value)


@pytest.mark.parametrize("code", [0, 1, 2])
def test_every_formula_the_plan_writes_keeps_its_math(code):
    import phoskintime.networkmodel.exchange.sbml as ex
    from tests.test_export_petab import Sys

    plan = ex.make_plan(Sys(code), Sys(code).p, model_code=code)
    texts = [r.formula for r in plan.reactions] + list(plan.assignments.values())
    assert texts
    for t in texts:
        out = F.check(t)
        assert F.same_math(out, t), t


# ---- named functions -----------------------------------------------------------------------------------------------
def test_named_functions_parse_and_expand():
    import sympy as sp

    fns = F.parse_functions([{"id": "sat", "args": ["x", "K"], "formula": "2 * mm(x, K)", "doc": "twice mm"},
                             {"id": "sat2", "args": ["y"], "formula": "sat(y, 1) + hill(y, 2, 3)"}], "f.toml")
    allf = {**F.builtins(), **fns}
    tree = F.parse("sat2(P) * k", functions=allf)
    assert F.calls_of(tree) == {"sat2"}
    assert [f.id for f in F.needed({"sat2"}, allf)] == ["hill", "mm", "sat", "sat2"]
    assert F.lambda_text(fns["sat"]) == "lambda(x, K, 2 * mm(x, K))"
    P, k = sp.symbols("P k")
    e = F.to_sympy(tree, {"P": P, "k": k}, functions=allf)
    want = (2 * P / (1 + P) + P ** 3 / (2 ** 3 + P ** 3)) * k
    assert sp.simplify(e - want) == 0


@pytest.mark.parametrize("entries, match", [
    ([{"id": "f", "args": ["x"], "formula": "x * y"}], "unknown name 'y'"),
    ([{"id": "f", "args": ["x"], "formula": "x * time"}], "only its arguments"),
    ([{"id": "f", "args": ["x"], "formula": "g(x)"}, {"id": "g", "args": ["x"], "formula": "x"}], "unknown function"),
    ([{"id": "f", "args": ["x"], "formula": "f(x)"}], "unknown function 'f'"),
    ([{"id": "hill", "args": ["x"], "formula": "x"}], "already a function"),
    ([{"id": "f", "args": ["x", "x"], "formula": "x"}], "distinct"),
    ([{"id": "f", "args": ["x"], "formula": "mm(x)"}], "takes 2 argument"),
])
def test_function_errors(entries, match):
    with pytest.raises((F.FormulaError, ValueError), match=match):
        F.parse_functions(entries, "f.toml")


def test_a_file_function_becomes_an_sbml_function_definition(tmp_path):
    import roadrunner

    from tests.test_unfitted import EXPR, VALUES, _example_edges

    from phoskintime.networkmodel.model import unfitted as U

    text = written_out("distributive")  # protein_decay written out (the skeleton's)
    text = text.replace('rate = "{D} * {P}"', 'rate = "{D} * sat({P}, 2) * 3"', 1)
    text = text.replace('name = "distributive"', 'name = "with_functions"', 1)
    text += '\n[[functions]]\nid = "sat"\nargs = ["x", "K"]\nformula = "x / (K + x)"\ndoc = "saturation"\n'
    path = tmp_path / "fn.toml"
    path.write_text(text + EXPR, encoding="utf-8")
    kin, tf = _example_edges()
    model = U.build(path, kin, tf, parameters=VALUES, provenance={g: "estimate" for g in VALUES})
    out = model.write(tmp_path / "out")
    sbml = out.read_text(encoding="utf-8") if hasattr(out, "read_text") else open(out).read()
    assert "<functionDefinition" in sbml and 'id="sat"' in sbml and 'id="mm"' not in sbml
    rr = roadrunner.RoadRunner(str(out))
    rid = next(r for r in rr.model.getReactionIds() if r.startswith("rx_protein_decay_"))
    gene = rid[len("rx_protein_decay_"):]
    P, D = rr[f"P_{gene}"], rr[f"D_{gene}"]
    assert rr[rid] == pytest.approx(D * P / (2 + P) * 3, rel=1e-12)


def test_the_shipped_sbml_has_no_function_definitions(tmp_path):
    import roadrunner  # noqa: F401  (the export below is the shipped one)

    import phoskintime.networkmodel.exchange.sbml as ex
    from tests.test_export_petab import Sys

    plan = ex.make_plan(Sys(0), Sys(0).p, model_code=0)
    assert plan.functions == {}
