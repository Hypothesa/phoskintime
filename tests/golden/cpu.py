"""The CPU level a golden record was captured at, as numpy dispatches its loops.

numpy's exp and log loops differ in the last bit between CPU levels (AVX512, ``X86_V4``, against AVX2, ``X86_V3``):
a start value of 1.0 comes back as 0.9999999999999999 on one and 1.0 on the other. The bit-identical refactor records
(prior groups, objective rows) are checked only at the level they were captured at and skipped on others; the goldens
compare numbers within ``RTOL`` relative or ``ATOL`` absolute everywhere (``tests/test_golden_mechanism.py``). Owner
decisions 2026-12-21, PR #104's CI. ``NPY_DISABLE_CPU_FEATURES=X86_V4`` runs numpy at CI's level on an AVX512 machine.
"""
from __future__ import annotations

#: The level of the machine that captured ``tests/golden/prior_groups/`` and ``tests/golden/objective_rows/``.
CAPTURED_AT = "X86_V4"


def level() -> str:
    """numpy's highest x86-64 level in use here (``X86_V4``, ``X86_V3``, ...), or ``"other"`` off x86."""
    from numpy._core import _multiarray_umath as m

    found = [k for k, on in m.__cpu_features__.items() if on and k.startswith("X86_V")]
    return max(found, key=lambda k: int(k[5:])) if found else "other"


def same_as_capture() -> bool:
    """Whether numpy runs at the level the bit-identical records were captured at."""
    return level() == CAPTURED_AT
