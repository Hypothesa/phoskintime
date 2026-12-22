"""KNOWN_ISSUES V54: the steady-state summary's ``P_phos_ss`` sums every form in which a site is modified.

For ``[forms] sets = "subsets"`` (the combinatorial file) a protein with ns sites has 2^ns forms; v0.7.x summed the
masks 1 .. ns only, so with ns >= 2 it missed forms with more than one modified site (ns = 2: mask 3). The fix reads
the forms that carry each site from the form table (``FormTable.with_site``). Here ``P_phos_ss`` is checked against a
sum over the forms whose SBML id names a modified site, computed independently from the bit masks of the ids, and the
three other shipped families give the v0.7.x values exactly (``==``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_bundle_1_4 import EXPR

KIN = pd.DataFrame({"protein": ["A", "A", "A", "B"], "psite": ["S_1", "S_2", "S_3", "Y_7"], "kinase": "K1",
                    "alpha": 1.0})
TF = pd.DataFrame({"tf": ["T1"], "target": ["A"], "alpha": 1.0})


def _model(tmp_path, family):
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model import unfitted as U
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = tmp_path / f"{family}.toml"
    mech.write_text((M.MODELS_DIR / f"{family}.toml").read_text() + EXPR)
    groups = [g.id for g in ParameterTable.of(M.load(mech)).groups]
    given = {g: 0.1 for g in groups}
    return U.build(mech, KIN, TF, parameters=given, provenance={g: "estimate" for g in given},
                   kinase_source="uniform")


def _summary(tmp_path, sys, y):
    from phoskintime.networkmodel.uncertainty.steady_state_analysis import plot_steady_state_all

    plot_steady_state_all(np.array([0.0, 1.0]), np.vstack([y, y]), sys, sys.idx, str(tmp_path))
    return pd.read_csv(tmp_path / "steady_state_summary" / "steady_state_protein_summary.csv").set_index("protein")


def _state(sys, seed=3):
    return np.random.default_rng(seed).uniform(0.1, 1.0, size=sys.idx.state_dim)


def test_combinatorial_p_phos_sums_every_form_with_a_modified_site(tmp_path):
    from phoskintime.networkmodel.model.forms import Forms

    model = _model(tmp_path, "combinatorial")
    sys, idx = model.sys, model.sys.idx
    y = _state(sys)
    ss = _summary(tmp_path, sys, y)
    a = idx.p2i["A"]
    assert int(idx.n_sites[a]) == 3
    off = int(idx.offset_y[a])
    ids = Forms.of("subsets").species("A", list(idx.sites[a]))  # M_A_<mask>, masks 0 .. 7
    assert len(ids) == 8
    masks = [int(s.rsplit("_", 1)[1]) for s in ids]
    named = [k for k, m in enumerate(masks) if m != 0]  # every form that names a modified site
    expect = sum(float(y[off + 1 + k]) for k in named)
    row = ss.loc["A"]
    assert row["P_phos_ss"] == pytest.approx(expect, rel=1e-15)
    assert row["P_unphos_ss"] == y[off + 1]
    assert row["P_total_ss"] == pytest.approx(float(y[off + 1: off + 9].sum()), rel=1e-15)
    # the v0.7.x value (masks 1 .. ns) is lower: it leaves out masks 3, 5, 6, 7
    assert row["P_phos_ss"] > float(np.sum(y[off + 2: off + 5])) + 0.3
    b = idx.p2i["B"]  # one site: masks 0, 1, as before
    ob = int(idx.offset_y[b])
    assert ss.loc["B", "P_phos_ss"] == float(np.sum(y[ob + 2: ob + 3]))


@pytest.mark.parametrize("family", ["distributive", "sequential", "saturation"])
def test_other_families_are_unchanged(tmp_path, family):
    model = _model(tmp_path, family)
    sys, idx = model.sys, model.sys.idx
    y = _state(sys)
    ss = _summary(tmp_path, sys, y)
    for i, p in enumerate(idx.proteins):
        st, ns = int(idx.offset_y[i]), int(idx.n_sites[i])
        old = float(np.sum(y[st + 2: st + 2 + ns])) if ns > 0 else 0.0  # v0.7.x's arithmetic
        assert ss.loc[p, "P_phos_ss"] == old
        assert ss.loc[p, "P_total_ss"] == float(y[st + 1] + old)
        assert ss.loc[p, "phos_fraction"] == old / (float(y[st + 1] + old) + 1e-12)
