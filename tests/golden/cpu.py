"""The CPU level a golden record was captured at, as numpy dispatches its loops.

numpy's exp and log loops differ in the last bit between CPU levels (AVX512, ``X86_V4``, against AVX2, ``X86_V3``):
a start value of 1.0 comes back as 0.9999999999999999 on one and 1.0 on the other. The bit-identical refactor records
(prior groups, objective rows) are checked only at the level they were captured at and skipped on others; the goldens
compare numbers within ``RTOL`` relative or ``ATOL`` absolute everywhere (``tests/test_golden_mechanism.py``). Owner
decisions 2026-12-21, PR #104's CI. ``NPY_DISABLE_CPU_FEATURES=X86_V4`` runs numpy at CI's level on an AVX512 machine.
"""
from __future__ import annotations

#: The dispatch target of the machine (a Skylake Xeon, AVX512_SKX) that captured ``tests/golden/prior_groups/`` and ``tests/golden/objective_rows/``.
CAPTURED_AT = "X86_V4"


def level() -> str:
    """numpy's highest dispatch target this CPU runs (``__cpu_dispatch__``, in numpy's order: ``X86_V3``, ``X86_V4``,
    ``AVX512_ICL``, ``AVX512_SPR`` on x86), or its baseline if it runs none.

    Not the x86-64 level alone: PR #104's second CI run had AVX512 (``X86_V4``) on a newer CPU, where numpy's
    ``AVX512_ICL``/``AVX512_SPR`` loops gave other start values than the Skylake machine that captured the records.
    """
    from numpy._core import _multiarray_umath as m

    found = [k for k in m.__cpu_dispatch__ if m.__cpu_features__.get(k)]
    return found[-1] if found else (m.__cpu_baseline__[-1] if m.__cpu_baseline__ else "other")


def same_as_capture() -> bool:
    """Whether numpy dispatches to the target the bit-identical records were captured at."""
    return level() == CAPTURED_AT
