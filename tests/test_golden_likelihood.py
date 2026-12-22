"""The observation model ``log_fc_gaussian`` of the four shipped families is what it was before phase 2.

``tests/golden/likelihood/<family>/likelihood_<noise_sigma>.json`` holds the objective term by term at two points and
the PEtab v1 export of each family under ``log_fc_gaussian`` (``tests/golden/capture_likelihood.py``), captured at the
head of phase 2 before the observation code changed. Every text must be identical and every number within ``RTOL``
relative or ``ATOL`` absolute (``tests/test_golden_mechanism.py``; bit-identical on the CPU that captured the record).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.golden.capture import FAMILIES
from tests.golden.capture_likelihood import OUT as GOLDEN, SIGMA_MODES, run_family
from tests.test_golden_mechanism import ATOL, RTOL, compare

CASES = [(f, m) for f in FAMILIES for m in SIGMA_MODES]


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    out = tmp_path_factory.mktemp("likelihood_now")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda c: run_family(c[0], c[1], out / c[0]), CASES))
    return out


def test_the_record_is_complete():
    for fam, mode in CASES:
        rec = json.loads((GOLDEN / fam / f"likelihood_{mode}.json").read_text(encoding="utf-8"))
        assert {"at_theta_start", "at_theta_2", "petab"} <= set(rec), (fam, mode)
        for scale in ("linear", "log"):
            assert {"parameters.tsv", "observables.tsv", "measurements.tsv", "model.xml"} <= set(rec["petab"][scale])
        obs = rec["petab"]["linear"]["observables.tsv"]
        assert "\tlog\t" in obs, (fam, mode)  # the log transformation of log_fc_gaussian


@pytest.mark.parametrize("family,noise_sigma", CASES)
def test_the_likelihood_is_what_it_was(captured, family, noise_sigma):
    name = f"likelihood_{noise_sigma}.json"
    golden = json.loads((GOLDEN / family / name).read_text(encoding="utf-8"))
    new = json.loads((Path(captured) / family / name).read_text(encoding="utf-8"))
    report = {}
    diffs = compare(golden, new, rtol=RTOL, atol=ATOL, report=report)
    print(f"{family}/{noise_sigma}: {report.get('n_numbers', 0)} numbers, {report.get('n_not_identical', 0)} not "
          "bit-identical")
    assert not diffs, f"{family}/{noise_sigma}: {len(diffs)} differences:\n" + "\n".join(diffs[:40])
