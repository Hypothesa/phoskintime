"""KNOWN_ISSUES V64: the prior's group structure is built once per prior, and every number stays what it was.

``tests/golden/prior_groups/distributive.json`` (``tests/golden/capture_prior_groups.py``) holds, per prior variant
(penalty sum and mean, likelihood at two strengths, mode none, mixed families with hierarchical groups and fixed rows,
empirical-Bayes pools before and after ``with_pool_values``, a fixed_tau pool, a [[laplacian]] term) and per θ (22),
``float.hex`` of ``Prior.term``, ``Prior.neg_log_density``, a SHA-256 of ``Prior.residuals`` and the objective's terms
with that prior, and the prior-off objective, captured before the change. A fresh capture must be identical on the
CPU level the record was captured at (``tests/golden/cpu.py``). On another level numpy's exp and log differ in the last
bit, so the comparison is skipped there: the record proves a refactor, on the machine that made it (owner decision
2026-12-21, PR #104's CI).
"""
from __future__ import annotations

import json

import pytest

from tests.golden import cpu
from tests.golden.capture_prior_groups import OUT, run


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    return json.loads(run(tmp_path_factory.mktemp("prior_groups_now") / "distributive.json").read_text("utf-8"))


def test_the_record_is_complete():
    rec = json.loads(OUT.read_text(encoding="utf-8"))
    assert rec["n_theta"] == 22 == len(rec["prior_off"])
    assert len(rec["variants"]) == 14
    for name, at in rec["variants"].items():
        assert len(at) == 22 and not any("error" in a for a in at), name


@pytest.mark.skipif(not cpu.same_as_capture(), reason="bit-identical only at the CPU level the record was captured at (tests/golden/cpu.py); numpy's exp and log "
                           "differ in the last bit on others")
def test_every_number_is_bit_identical(captured):
    golden = json.loads(OUT.read_text(encoding="utf-8"))
    assert captured["theta_sha256"] == golden["theta_sha256"], "other θ"
    assert captured["prior_off"] == golden["prior_off"], "the prior-off objective differs"
    for name, at in golden["variants"].items():
        new = captured["variants"][name]
        diffs = [k for k, (g, n) in enumerate(zip(at, new)) if g != n]
        assert not diffs, f"{name}: {len(diffs)} of {len(at)} θ differ; first: {at[diffs[0]]} vs {new[diffs[0]]}"
