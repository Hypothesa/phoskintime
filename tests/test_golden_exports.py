"""The exports of the four shipped families are what they were before the no-hardcoding phases.

``tests/golden/exports/<family>/petab.json`` holds the PEtab v1 export of each family on the synthetic network at
θ_start, linear and log parameters (``tests/golden/capture_exports.py``), captured at the head of phase 0. Every text
must be identical and every number within ``RTOL`` relative or ``ATOL`` absolute (``tests/test_golden_mechanism.py``):
numpy's exp and log differ in the last bit between CPUs (AVX512 and AVX2), and the record was captured on one. On
that CPU the numbers are bit-identical; the test prints how many are not. The phases change how parameters, layers
and observables are declared, not what a shipped family exports.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.golden.capture import FAMILIES
from tests.golden.capture_exports import OUT as GOLDEN, run_family
from tests.test_golden_mechanism import ATOL, RTOL, compare


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    out = tmp_path_factory.mktemp("exports_now")
    with ThreadPoolExecutor(max_workers=len(FAMILIES)) as pool:
        list(pool.map(lambda f: run_family(f, out / f), FAMILIES))
    return out


def test_the_record_is_complete():
    for fam in FAMILIES:
        rec = json.loads((GOLDEN / fam / "petab.json").read_text(encoding="utf-8"))
        for scale in ("linear", "log"):
            assert {"parameters.tsv", "observables.tsv", "measurements.tsv", "conditions.tsv", "model.xml",
                    "problem.yaml"} <= set(rec[scale]), (fam, scale)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_family_exports_what_it_exported(captured, family):
    golden = json.loads((GOLDEN / family / "petab.json").read_text(encoding="utf-8"))
    new = json.loads((Path(captured) / family / "petab.json").read_text(encoding="utf-8"))
    report = {}
    diffs = compare(golden, new, rtol=RTOL, atol=ATOL, report=report)
    print(f"{family}: {report.get('n_numbers', 0)} numbers, {report.get('n_not_identical', 0)} not bit-identical")
    assert not diffs, f"{family}: {len(diffs)} differences:\n" + "\n".join(diffs[:40])
