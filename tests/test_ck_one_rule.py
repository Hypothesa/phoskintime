"""Pre-merge item 3: one c_k upper rule for all models, clip(0.1/var(Kmat), 5, 15). A model-specific limit is allowed
only as an entry of tests.reference_bounds.CK_MODEL_LIMITS (v0.7.1's reference) with its documented reason; no other per-model override."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_design_bounds import GRIDS, _inputs
from tests import reference_bounds as rb  # v0.7.1's bounds: the parity reference



def _ck_hi(monkeypatch, model, var=0.01):
    monkeypatch.setattr(rb, "MODEL", model)
    idx, df_prot, df_rna, tf_mat, _ = _inputs()
    a = np.sqrt(var)
    kin = SimpleNamespace(Kmat=np.array([[1 + a, 1 - a], [1 - a, 1 + a]]))
    return rb.calculate_bio_bounds(idx, df_prot, df_rna, tf_mat, kin, time_points=GRIDS)["c_k"][1]



@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_one_rule_unless_documented(monkeypatch, model):
    rule = float(np.clip(0.1 / 0.01, 5.0, 15.0))
    limits = rb.CK_MODEL_LIMITS
    for m, entry in limits.items():
        assert isinstance(entry["max"], float) and len(entry["reason"]) > 20, (m, entry)
    expected = min(rule, limits[model]["max"]) if model in limits else rule
    assert np.isclose(_ck_hi(monkeypatch, model), expected, rtol=1e-12)
