"""The four shipped model families compute what v0.7.1 computed (mechanism v2 refactor, step 1).

``tests/golden/v0_7_1/<family>/`` holds v0.7.1's record of each family on the synthetic network: the canonical SBML
math, dy/dt and the Jacobian at two states, the objective at two parameter vectors, the predicted observables, the
evaluated bounds and ``S_rates_picked.csv`` (``tests/golden/capture.py`` says what each file holds). The record was
captured at v0.7.1 (``d2d8ba4``), deterministically (two captures are byte-identical).

Rules (the refactor brief, §7.1):
- text (ids, formulas, CSV header and labels, names) must be identical;
- every number must be identical, except where a change of the order of floating-point operations is approved: then
  at most ``RTOL`` relative. The test reports how many numbers are not bit-identical, and the largest deviation.

Regenerate the record only for an owner-approved change of the numbers: ``python -m tests.golden.capture``.
"""
from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.golden.capture import FAMILIES, run_family

GOLDEN = Path(__file__).resolve().parent / "golden" / "v0_7_1"
FILES = ("sbml.json", "rhs.json", "objective.json", "observables.json", "bounds.json", "s_rates.json")
RTOL = 1e-12
#: The records were captured on one CPU. numpy's exp and log loops differ in the last bit between CPUs (AVX512 against
#: AVX2: a start value of 1.0 is 0.9999999999999999 on one, 1.0 on the other), so the export and likelihood records
#: compare their numbers within RTOL relative or ATOL absolute (owner decision 2026-12-21, PR #104's CI): the text
#: stays exact. ATOL covers a number that is 0 on one CPU and one ulp away on the other.
ATOL = 1e-15


def compare(golden, new, path="$", *, rtol=RTOL, atol=0.0, report=None):
    """Differences between two JSON records: a list of messages (empty: equal under the rules above).

    A number passes when it equals the golden one, or within ``rtol`` relative or ``atol`` absolute. ``report``
    (dict) collects ``n_numbers``, ``n_not_identical`` and ``max_rel`` over the numbers compared.
    """
    report = {} if report is None else report
    report.setdefault("n_numbers", 0)
    report.setdefault("n_not_identical", 0)
    report.setdefault("max_rel", 0.0)
    out = []
    if isinstance(golden, bool) or isinstance(new, bool) or golden is None or new is None:
        if golden != new or type(golden) is not type(new):
            out.append(f"{path}: {golden!r} != {new!r}")
        return out
    if isinstance(golden, (int, float)) and isinstance(new, (int, float)):
        report["n_numbers"] += 1
        a, b = float(golden), float(new)
        if a == b or (math.isnan(a) and math.isnan(b)):
            return out
        report["n_not_identical"] += 1
        rel = abs(a - b) / max(abs(a), abs(b)) if (math.isfinite(a) and math.isfinite(b)) else math.inf
        report["max_rel"] = max(report["max_rel"], rel)
        if rel > rtol and not abs(a - b) <= atol:
            out.append(f"{path}: {a!r} != {b!r} (relative {rel:.3g} > {rtol:g}, absolute {abs(a - b):.3g} > {atol:g})")
        return out
    if type(golden) is not type(new):
        return [f"{path}: type {type(golden).__name__} != {type(new).__name__}"]
    if isinstance(golden, dict):
        if set(golden) != set(new):
            gone, added = sorted(set(golden) - set(new)), sorted(set(new) - set(golden))
            out.append(f"{path}: keys removed {gone[:10]}, added {added[:10]}")
        for k in sorted(set(golden) & set(new)):
            out += compare(golden[k], new[k], f"{path}.{k}", rtol=rtol, atol=atol, report=report)
        return out
    if isinstance(golden, list):
        if len(golden) != len(new):
            return [f"{path}: length {len(golden)} != {len(new)}"]
        for i, (g, n) in enumerate(zip(golden, new)):
            out += compare(g, n, f"{path}[{i}]", rtol=rtol, atol=atol, report=report)
        return out
    if isinstance(golden, str) and "\n" in golden:  # the CSV: cell by cell, numbers by the number rule
        return out + _compare_csv(golden, new, path, rtol=rtol, atol=atol, report=report)
    if golden != new:
        out.append(f"{path}: {golden!r} != {new!r}")
    return out


def _cells(line: str) -> list:
    """A CSV or TSV line's cells; a cell of ``;``-separated numbers (a PEtab prior's parameters) is split too."""
    out = []
    for cell in re.split(r"[,\t]", line):
        parts = cell.split(";")
        out += parts if len(parts) > 1 and all(_is_number(x) for x in parts) else [cell]
    return out


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _compare_csv(golden: str, new: str, path: str, *, rtol: float, atol: float = 0.0, report: dict) -> list:
    gl, nl = golden.splitlines(), new.splitlines()
    if len(gl) != len(nl):
        return [f"{path}: {len(gl)} lines != {len(nl)}"]
    out = []
    for i, (g, n) in enumerate(zip(gl, nl)):
        gc, nc = _cells(g), _cells(n)
        if len(gc) != len(nc):
            out.append(f"{path} line {i}: {g!r} != {n!r}")
            continue
        for j, (x, y) in enumerate(zip(gc, nc)):
            try:
                xf, yf = float(x), float(y)
            except ValueError:
                if x != y:
                    out.append(f"{path} line {i} col {j}: {x!r} != {y!r}")
                continue
            out += compare(xf, yf, f"{path} line {i} col {j}", rtol=rtol, atol=atol, report=report)
    return out


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    """Today's record of every family, captured in parallel (one process per family)."""
    out = tmp_path_factory.mktemp("golden_now")
    with ThreadPoolExecutor(max_workers=len(FAMILIES)) as pool:
        list(pool.map(lambda f: run_family(f, out / f), FAMILIES))
    return out


def test_the_record_is_complete():
    for fam in FAMILIES:
        for name in FILES:
            assert (GOLDEN / fam / name).is_file(), f"missing {fam}/{name}"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("name", FILES)
def test_the_family_computes_what_v0_7_1_computed(captured, family, name):
    golden = json.loads((GOLDEN / family / name).read_text(encoding="utf-8"))
    new = json.loads((captured / family / name).read_text(encoding="utf-8"))
    report = {}
    diffs = compare(golden, new, report=report)
    print(f"{family}/{name}: {report.get('n_numbers', 0)} numbers, {report.get('n_not_identical', 0)} not "
          f"bit-identical, max relative {report.get('max_rel', 0.0):.3g}")
    assert not diffs, f"{family}/{name}: {len(diffs)} differences:\n" + "\n".join(diffs[:40])


def test_the_comparison_rules():
    rep = {}
    assert compare({"a": [1.0, "x"]}, {"a": [1.0, "x"]}, report=rep) == [] and rep["n_not_identical"] == 0
    assert compare(1.0, 1.0 + 1e-15) == []
    assert compare(1.0, 1.0 + 1e-9)
    assert compare("a+b", "b+a")  # formulas are text: a reordering is a change to review
    assert compare({"a": 1}, {"b": 1})
    assert compare([1.0], [1.0, 2.0])
    assert compare("t,S\n0.0,1.0\n", "t,S\n0.0,1.0000000000000002\n") == []
    assert compare("t,S\n0.0,1.0\n", "t,X\n0.0,1.0\n")
