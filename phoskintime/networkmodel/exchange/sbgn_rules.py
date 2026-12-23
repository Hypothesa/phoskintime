"""The SBGN schematron rules of libsbgnpy, checked in linear time (``validate_schematron``).

libsbgnpy checks a map against the rules of libsbgn (Apache-2.0, ``libsbgnpy/schema/sbgn_*.sch``) with lxml's ISO
Schematron, i.e. libxslt. Two things make that quadratic in the size of the map, so the check of one protein with 116
sites took 9 of the 16 minutes of its run:

1. the rules look up glyphs and arcs with whole-document scans, ``//sbgn:glyph[@id = $source]``, once per arc or
   glyph;
2. libxslt matches a rule context with a predicate, ``sbgn:glyph[@class = 'process']``, by walking the siblings of
   every node, and the glyphs and arcs of a map are siblings.

This module reads libsbgnpy's own rule files and changes only how they find things, not what they require:

1. every whole-document lookup becomes an XSLT key (``KEYS``; the lookups in ``REWRITES``), a hash lookup;
2. the predicate of every rule context moves into the rule's assertions (``unpredicated``): ``context="X[C]"`` with
   ``test="T"`` becomes ``context="X"`` with ``test="not(C) or (T)"``. This is the same check because every pattern
   of the rules has exactly one rule (``rules_tree`` refuses another file), so no later rule of the pattern could
   take a node that fails C.

The rules stay libsbgnpy's file, changed in memory when compiled; nothing of them is copied into PhosKinTime. A lookup
that a later libsbgnpy writes differently is left as it is: still correct, only slower. The issues are the ones of
``libsbgnpy.validate_schematron``, in the same order (tests/test_sbgn_rules.py compares both on mutated maps).

Entry point: ``validate_schematron``.

See Also:
    - [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) ([König 2026](https://doi.org/10.5281/zenodo.25067948)):
      [docs](https://matthiaskoenig.github.io/libsbgnpy/)
    - [ISO Schematron in lxml](https://lxml.de/validation.html#id2)
"""
from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from lxml import etree, isoschematron

ISO = "http://purl.oclc.org/dsdl/schematron"
XSL = "http://www.w3.org/1999/XSL/Transform"

#: the indexes of the lookups: every element by id, the arcs by source, by target and by both, the glyphs by class
KEYS = """
\t<xsl:key name="pkt-id" match="*[@id]" use="@id"/>
\t<xsl:key name="pkt-src" match="sbgn:arc" use="@source"/>
\t<xsl:key name="pkt-tgt" match="sbgn:arc" use="@target"/>
\t<xsl:key name="pkt-src-tgt" match="sbgn:arc" use="concat(@source, ' ', @target)"/>
\t<xsl:key name="pkt-class" match="sbgn:glyph" use="@class"/>
"""
#: the value a rule looks up: one of its variables or the ids of the context's ports
_V = r"(\$[\w-]+|current\(\)/sbgn:port/@id)"
#: (whole-document lookup, the same lookup through a key), applied in this order
REWRITES = (
    (r"count\(//@id\[\. = current\(\)/@id\]\)", "count(key('pkt-id', current()/@id))"),
    (r"//\*/@id\[\. = (\$\w+)\]", r"key('pkt-id', \1)"),
    (rf"//sbgn:glyph\[@id={_V}\]", r"key('pkt-id', \1)[self::sbgn:glyph]"),
    (rf"//sbgn:port\[@id={_V} or @id={_V}\]", r"(key('pkt-id', \1) | key('pkt-id', \2))[self::sbgn:port]"),
    (rf"//sbgn:port\[@id={_V}\]", r"key('pkt-id', \1)[self::sbgn:port]"),
    (rf"//sbgn:arc\[\(\./@class = ('[\w ]+')\) and \(\./@source = {_V}\)\]", r"key('pkt-src', \2)[@class = \1]"),
    (rf"//sbgn:arc\[\(\./@class = ('[\w ]+')\) and \(\./@target = {_V}\)\]", r"key('pkt-tgt', \2)[@class = \1]"),
    (rf"//sbgn:arc\[\(\./@target = {_V}\) or \(\./@source = {_V}\)\]", r"(key('pkt-tgt', \1) | key('pkt-src', \2))"),
    (rf"//sbgn:arc\[\./@source = {_V}\]", r"key('pkt-src', \1)"),
    # the distinct targets of a port's arcs: the first arc of each (source, target) pair, in document order
    (rf"//sbgn:arc\[@source = {_V}\]\[@target\]\[not\(@target = preceding::sbgn:arc\[@source = \1\]/@target\)\]",
     r"key('pkt-src', \1)[@target][generate-id() = generate-id(key('pkt-src-tgt', concat(@source, ' ', @target))[1])]"),
    (rf"//sbgn:arc\[@source = {_V}\]", r"key('pkt-src', \1)"),
    (rf"//sbgn:arc\[@source = {_V} or @target = {_V}\]", r"(key('pkt-src', \1) | key('pkt-tgt', \2))"),
    (r"//sbgn:arc\[\((\s*@class = '[\w ]+' or(?:\s*@class = '[\w ]+' or)*\s*@class = '[\w ]+')\) and "
     r"\(@source = (\$\w+) or @target = \2\)\]", r"(key('pkt-src', \2) | key('pkt-tgt', \2))[\1]"),
    (r"count\(//sbgn:glyph\[@class='compartment'\]\)", "count(key('pkt-class', 'compartment'))"),
    (r"sbgn:arc\[@source = //sbgn:glyph\[@class='complex'\]/sbgn:glyph/@id\]",
     "sbgn:arc[key('pkt-id', @source)[self::sbgn:glyph][parent::sbgn:glyph[@class='complex']]]"),
    (r"//sbgn:glyph\[@class='complex'\]/sbgn:glyph\[not\(@class='complex'\)\]/@id",
     "key('pkt-class', 'complex')/sbgn:glyph[not(@class='complex')]/@id"),
)


def _split(text: str, sep: str = "/") -> list[str]:
    """The top-level pieces of an XPath pattern, split at ``sep`` outside brackets and parentheses."""
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch in "[(") - (ch in "])")
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur]


def _step(step: str) -> tuple[str, list[str]]:
    """(name test, predicates) of one step of a pattern, e.g. ``sbgn:glyph[@class='and']``."""
    i = step.find("[")
    if i < 0:
        return step, []
    preds, depth, cur = [], 0, ""
    for ch in step[i:]:
        if ch == "[" and depth == 0:
            depth, cur = 1, ""
            continue
        depth += (ch in "[(") - (ch in "])")
        if depth == 0:
            preds.append(cur)
        else:
            cur += ch
    return step[:i], preds


def unpredicated(context: str) -> tuple[str, str]:
    """A rule context without predicates, and the condition they become.

    Args:
        context (str): The rule's context, e.g. ``sbgn:glyph[@class='and']/sbgn:port/sbgn:state``.

    Returns:
        tuple[str, str]: The context without predicates (``sbgn:glyph/sbgn:port/sbgn:state``) and the condition on
        the context node that the predicates test (``boolean(ancestor::*[2][@class='and'])``; ``""``: none).

    Example:
        >>> unpredicated("//*[@id]")
        ('*', '(@id)')
    """
    context = " ".join(context.split())
    absolute = context.startswith("/") and not context.startswith("//")
    body = context[2:] if context.startswith("//") else context[1:] if absolute else context
    steps = [_step(s) for s in _split(body)]
    conds = [f"({p})" if up == 0 else f"boolean(ancestor::*[{up}][{p}])"
             for up, (_, preds) in enumerate(reversed(steps)) for p in preds]
    return ("/" if absolute else "") + "/".join(name for name, _ in steps), " and ".join(conds)


def rules_tree(language) -> etree._Element:
    """libsbgnpy's rules of a map language, with keyed lookups and contexts without predicates (module docstring).

    Args:
        language (libsbgnpy.sbgn.MapLanguage): The map's language.

    Returns:
        lxml.etree._Element: The rewritten ISO Schematron schema.

    Raises:
        ValueError: A pattern of the file has not exactly one rule (the move of a predicate would change it).
    """
    from libsbgnpy.schematron import RULES

    text = RULES[language].read_text(encoding="utf-8")
    for pattern, replacement in REWRITES:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"(<iso:ns [^>]*/>)", lambda m: m.group(1) + KEYS, text, count=1)
    tree = etree.XML(text.encode("utf-8"))
    for pattern in tree.iter(f"{{{ISO}}}pattern"):
        if len(pattern.findall(f"{{{ISO}}}rule")) != 1:
            raise ValueError(f"{RULES[language].name}: pattern {pattern.get('id')!r} has not exactly one rule")
    for rule in tree.iter(f"{{{ISO}}}rule"):
        context, condition = unpredicated(rule.get("context"))
        if condition:
            rule.set("context", context)
            for test in rule.iter(f"{{{ISO}}}assert", f"{{{ISO}}}report"):
                negated = etree.QName(test).localname == "assert"
                test.set("test", f"not({condition}) or ({test.get('test')})" if negated
                         else f"({condition}) and ({test.get('test')})")
    return tree


@cache
def _validator(language) -> etree.XSLT:
    """The compiled rules of a map language (libsbgnpy's ``_validator`` with ``rules_tree``)."""
    schematron = isoschematron.Schematron(rules_tree(language), phase="basic", validate_schema=False,
                                          store_xslt=True)
    xslt = schematron.validator_xslt
    # the generated walk applies the patterns to the attributes too, as a union that libxml2 sorts by sibling walks;
    # no rule has an attribute context
    for walk in xslt.iter(f"{{{XSL}}}apply-templates"):
        if walk.get("select") == "@*|*":
            walk.set("select", "*")
    return etree.XSLT(xslt)


def validate_schematron(path: str | Path) -> list:
    """The schematron issues of an SBGN file: ``libsbgnpy.validate_schematron`` in linear time.

    Without libsbgnpy's helpers (another version), libsbgnpy's own function.

    Args:
        path (str | Path): The SBGN-ML file.

    Returns:
        list[libsbgnpy.schematron.Issue]: The broken rules, in the order of the maps and of the rules.
    """
    try:
        from libsbgnpy.io import SBGN_NAMESPACE, parse_xml, upconvert_tree
        from libsbgnpy.schematron import _issues, _single_map
        from libsbgnpy.specification import language_of
    except ImportError:
        from libsbgnpy import validate_schematron as slow

        return slow(Path(path))
    root = upconvert_tree(parse_xml(Path(path).read_bytes()))
    issues: list = []
    for sbgn_map in root.iterchildren(f"{{{SBGN_NAMESPACE}}}map"):
        language = language_of(sbgn_map.get("version"), sbgn_map.get("language"))
        if language is not None:
            issues.extend(_issues(_validator(language)(_single_map(root, sbgn_map)).getroot()))
    return issues
