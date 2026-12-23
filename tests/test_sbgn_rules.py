"""The SBGN rules in linear time (exchange.sbgn_rules): the issues of libsbgnpy's own check, on valid and on mutated
maps, from rules without whole-document scans and without predicates in their contexts."""
from __future__ import annotations

import copy
import random

import pytest

pytest.importorskip("libsbgnpy")

import libsbgnpy as L  # noqa: E402
from lxml import etree  # noqa: E402

import phoskintime.networkmodel.exchange.sbml as ex  # noqa: E402
from phoskintime.networkmodel.exchange import sbgn, sbgn_rules  # noqa: E402
from tests.test_export_petab import Sys  # noqa: E402

LANGUAGES = (L.MapLanguage.PROCESS_DESCRIPTION, L.MapLanguage.ACTIVITY_FLOW, L.MapLanguage.ENTITY_RELATIONSHIP)
ISO = {"iso": sbgn_rules.ISO}


@pytest.mark.parametrize("context, expected", [
    ("/*", ("/*", "")),
    ("//*[@id]", ("*", "(@id)")),
    ("sbgn:arc", ("sbgn:arc", "")),
    ("sbgn:glyph[@class='and']/sbgn:port/sbgn:state",
     ("sbgn:glyph/sbgn:port/sbgn:state", "boolean(ancestor::*[2][@class='and'])")),
    ("/sbgn:sbgn/sbgn:map/sbgn:glyph[ @class = 'a' or\n @class = 'b']",
     ("/sbgn:sbgn/sbgn:map/sbgn:glyph", "( @class = 'a' or @class = 'b')")),
    ("sbgn:arc[key('pkt-id', @source)[self::sbgn:glyph]]", ("sbgn:arc", "(key('pkt-id', @source)[self::sbgn:glyph])")),
])
def test_a_context_loses_its_predicates_to_a_condition(context, expected):
    assert sbgn_rules.unpredicated(context) == expected


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_rules_scan_nothing_and_match_without_predicates(language):
    tree = sbgn_rules.rules_tree(language)
    for rule in tree.iter(f"{{{sbgn_rules.ISO}}}rule"):
        assert "[" not in rule.get("context"), rule.get("context")
    scans = [e.get(a) for e in tree.iter() for a in ("test", "value", "select") if "//" in (e.get(a) or "")]
    assert scans == []  # every whole-document lookup went through a key


def test_every_rewrite_still_finds_its_lookup():
    """A rewrite that matches nothing means libsbgnpy wrote a rule differently: still correct, but slow again."""
    import re

    from libsbgnpy.schematron import RULES

    text = "".join(p.read_text(encoding="utf-8") for p in RULES.values())
    assert [pat for pat, _ in sbgn_rules.REWRITES if not re.search(pat, text)] == []


def _maps(tmp_path):
    out = []
    for model in (0, 1, 2, 4):
        s = Sys(model)
        sbgn.write_sbgn(ex.make_plan(s, s.p, model_code=model), tmp_path, stem=f"m{model}")
        out += [tmp_path / f"m{model}_pd.sbgn", tmp_path / f"m{model}_af.sbgn"]
    return out


PD_GLYPHS = ("macromolecule", "simple chemical", "process", "omitted process", "association", "dissociation",
             "source and sink", "complex", "and", "or", "not", "compartment", "phenotype", "biological activity")
ARCS = ("consumption", "production", "modulation", "stimulation", "catalysis", "inhibition", "necessary stimulation",
        "logic arc", "equivalence arc", "positive influence", "negative influence", "unknown influence")


def _mutate(tree, rng):
    """1-4 rule-breaking edits: classes, dangling or clashing ids, missing ports, duplicate arcs, nesting, orphans."""
    m = tree.getroot().find("{*}map")
    for _ in range(rng.randint(1, 4)):
        ids = [e for e in m.iter() if e.get("id")]
        arcs, glyphs, ports = list(m.iter("{*}arc")), list(m.iter("{*}glyph")), list(m.iter("{*}port"))
        op = rng.randrange(8)
        if op == 0 and arcs:
            rng.choice(arcs).set("class", rng.choice(ARCS))
        elif op == 1 and glyphs:
            rng.choice(glyphs).set("class", rng.choice(PD_GLYPHS))
        elif op in (2, 3) and arcs:
            rng.choice(arcs).set("target" if op == 2 else "source", rng.choice([e.get("id") for e in ids] + ["x"]))
        elif op == 4 and len(ids) > 1:
            a, b = rng.sample(ids, 2)
            a.set("id", b.get("id"))
        elif op == 5 and ports:
            p = rng.choice(ports)
            p.getparent().remove(p)
        elif op == 6 and arcs:
            m.append(copy.deepcopy(rng.choice(arcs)))
        elif op == 7 and len(glyphs) > 1:
            a, b = rng.sample(glyphs, 2)
            if a not in b.iter() and b.getparent() is not None:
                a.set("class", "complex")
                b.getparent().remove(b)
                a.append(b)
    return tree


def test_the_issues_are_libsbgnpys_on_valid_and_on_broken_maps(tmp_path):
    maps = _maps(tmp_path)
    for f in maps:  # the exported maps: no issue under either
        assert sbgn_rules.validate_schematron(f) == L.validate_schematron(f) == [], f.name
    rng, broken = random.Random(11), set()
    for i in range(80):
        f = tmp_path / f"mutant_{i}.sbgn"
        _mutate(etree.parse(str(rng.choice(maps))), rng).write(str(f), xml_declaration=True, encoding="UTF-8")
        expected = L.validate_schematron(f)
        assert sbgn_rules.validate_schematron(f) == expected, f.name
        broken |= {issue.rule_id for issue in expected}
    assert len(broken) >= 15  # the mutants break many different rules, not one
