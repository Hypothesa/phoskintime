"""KNOWN_ISSUES V60: the objective's row structure is computed once per objective, and every number stays what it was.

``tests/golden/objective_rows/<case>.json`` (``tests/golden/capture_objective_rows.py``) holds, per case and per θ
(θ_start, the golden records' second θ, 20 seeded draws inside the bounds), ``float.hex`` of the objective, the data
term, the prior term and the breakdown, and a SHA-256 of each modality's predictions, captured at 9818788 before the
change. A fresh capture must be identical, every number bit for bit, on the CPU level the records were captured at
(``tests/golden/cpu.py``). On another level numpy's exp and log differ in the last bit (at random θ the objective by
up to 1.7e-10 relative), so the comparison is skipped there: the record proves a refactor, on the machine that made
it (owner decision 2026-12-21, PR #104's CI).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tests.golden import cpu
from tests.golden.capture_objective_rows import CASES, OUT, run_case


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    out = tmp_path_factory.mktemp("objective_rows_now")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda c: run_case(c, out), CASES))
    return out


def test_the_record_is_complete():
    for case in CASES:
        rec = json.loads((OUT / f"{case}.json").read_text(encoding="utf-8"))
        assert rec["n_theta"] == 22 == len(rec["at"]), case
        assert not any("error" in a for a in rec["at"]), case
        assert all(set(a["pred_sha256"]) for a in rec["at"]), case


@pytest.mark.skipif(not cpu.same_as_capture(), reason="bit-identical only at the CPU level the record was captured at (tests/golden/cpu.py); numpy's exp and log "
                           "differ in the last bit on others")
@pytest.mark.parametrize("case", CASES)
def test_the_objective_is_bit_identical(captured, case):
    golden = json.loads((OUT / f"{case}.json").read_text(encoding="utf-8"))
    new = json.loads((captured / f"{case}.json").read_text(encoding="utf-8"))
    assert new["theta_sha256"] == golden["theta_sha256"], f"{case}: other θ"
    diffs = [(k, g, n) for k, (g, n) in enumerate(zip(golden["at"], new["at"])) if g != n]
    assert not diffs, f"{case}: {len(diffs)} of {len(golden['at'])} θ differ; first: {diffs[0]}"


@pytest.mark.parametrize("length", [*range(0, 40), 63, 64, 65, 127, 128, 129, 255, 256, 257, 1024])
def test_a_row_sum_of_a_block_is_the_sum_of_the_row(length):
    """The objective sums each row's states as one block (``Y[t, P].sum(axis=1)``) where it summed them row by row
    (``Y[t, pos].sum()``): numpy's pairwise sum over the contiguous last axis is the same additions in the same order,
    so the values are bit-identical. A numpy that changed this would fail here before it changed an objective."""
    rng = np.random.default_rng(length)
    Y = rng.lognormal(0.0, 3.0, size=(9, 2000)) * rng.choice([1.0, -1.0, 1e-12, 1e12, 0.0], size=(9, 2000))
    P = rng.integers(0, 2000, size=(17, length))
    T = rng.integers(0, 9, size=17)
    M = rng.random((17, length))
    G = Y[T[:, None], P]
    block, masked = G.sum(axis=1), (G * M).sum(axis=1)
    for r in range(17):
        assert Y[T[r], P[r]].sum().hex() == block[r].hex()
        assert (Y[T[r], P[r]] * M[r]).sum().hex() == masked[r].hex()
