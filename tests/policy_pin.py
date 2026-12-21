"""Pin a test project's config to ``initial_condition_policy = "data"`` (v0.7.2's default).

The tests that use it compare against values recorded before N18 made ``per_layer`` the default (owner decision
2026-12-21), or test something the start policy does not concern; the per-layer rule has its own tests
(``tests/test_per_layer_initial_state.py``)."""
from __future__ import annotations

import re
from pathlib import Path


def pin_data(conf):
    """Rewrite ``conf``'s initial_condition_policy line to "data"; return ``conf``."""
    path = Path(conf)
    text, n = re.subn(r'(?m)^initial_condition_policy\s*=.*$', 'initial_condition_policy = "data"',
                      path.read_text(encoding="utf-8"), count=1)
    assert n == 1, f"{path}: no initial_condition_policy line"
    path.write_text(text, encoding="utf-8")
    return conf
