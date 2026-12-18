"""DECISIONS_C1_FINAL items 2-3.

Item 2 (C1F-2): the data-only reference is refitted from theta-hat and the best kept multistart solutions; the best
usable start is kept (usable: converged, KKT <= 1e-6, or near_converged, <= 1e-5). Profile points: converged or
near_converged are usable; a side built on near-converged points (or a near-converged reference) gives a label
"... (approximate: near-converged)"; "not assessed" only without a usable reference or with < 2 usable points.
Item 3 (C1F-3): profile interval (threshold crossings), value_fit, value_data_only, fit_inside_interval; outside ->
status "... ; fitted value set by the prior" and not a point estimate. Since DECISIONS_S3 item 1 the verdict is exact
(data(theta-hat_fit) - f_ref <= threshold), not from the profile interval (tests/test_fit_inside_exact.py).
"""
import numpy as np
import pandas as pd

from tests.test_parameter_status import _case


def _prof(below, above, st_b=None, st_a=None, center=1.0):
    nb, na = len(below), len(above)
    gb = center * 10.0 ** (-np.arange(1, nb + 1) / 3.0)
    ga = center * 10.0 ** (np.arange(1, na + 1) / 3.0)
    return pd.DataFrame({
        "side": ["below"] * nb + ["above"] * na,
        "grid_value_physical": list(gb) + list(ga),
        "objective_value": list(below) + list(above),
        "convergence_status": list(st_b or ["converged"] * nb) + list(st_a or ["converged"] * na),
        "parameter_name": "p"})


# ---------------------------------------------------------------- item 2
def test_reference_selection_keeps_best_usable_start():
    from phoskintime.networkmodel.uncertainty.profiles_sbmlsim import select_reference

    recs = [{"start": "theta_hat", "f": 0.50, "status": "not_converged"},
            {"start": "ms1", "f": 0.40, "status": "near_converged"},
            {"start": "ms2", "f": 0.45, "status": "converged"},
            {"start": "ms3", "f": 0.30, "status": "not_converged"}]
    assert select_reference(recs)["start"] == "ms1"
    assert select_reference([{"start": "a", "f": 0.1, "status": "not_converged"}]) is None


def test_near_converged_points_count_and_mark_the_label_approximate():
    from phoskintime.networkmodel.utils import identifiability_from_profile

    p = _prof([1.2, 2.0], [1.3, 3.0], st_b=["near_converged", "converged"])
    out = identifiability_from_profile(p, f_ref=1.0, threshold=0.1)
    assert out["label"] == "estimate (two-sided) (approximate: near-converged)"
    assert out["n_usable"] == {"below": 2, "above": 2}
    # all converged and a converged reference: no suffix
    assert identifiability_from_profile(_prof([1.2, 2.0], [1.3, 3.0]), f_ref=1.0, threshold=0.1)["label"] == \
        "estimate (two-sided)"
    # a near-converged reference makes every label approximate
    assert identifiability_from_profile(_prof([1.2, 2.0], [1.3, 3.0]), f_ref=1.0, threshold=0.1,
                                        reference_status="near_converged")["label"].endswith(
        "(approximate: near-converged)")


def test_not_converged_points_are_not_usable():
    from phoskintime.networkmodel.utils import identifiability_from_profile

    p = _prof([1.2, 2.0], [1.3, 3.0], st_b=["not_converged", "converged"])
    assert identifiability_from_profile(p, f_ref=1.0, threshold=0.1)["label"] == \
        "upper limit only (lower side not assessed)"


# ---------------------------------------------------------------- item 3
def test_profile_interval_from_threshold_crossings():
    from phoskintime.networkmodel.utils import identifiability_from_profile

    # below: d = 0.05 at 10^-1/3, 0.15 at 10^-2/3 -> crossing of 0.1 halfway in log10: 10^-0.5
    # above: d = 0.3 at 10^1/3 -> crossing between the centre (d = 0) and the first point: 10^(1/9)
    p = _prof([1.05, 1.15], [1.3, 3.0])
    out = identifiability_from_profile(p, f_ref=1.0, threshold=0.1, center_physical=1.0, bounds_physical=(1e-3, 1e3))
    lo, hi = out["interval"]
    assert np.isclose(lo, 10 ** -0.5) and np.isclose(hi, 10 ** (1 / 9))
    # a flat side (its walk reaches the bound: 10^-9/3) extends to its bound; an unassessed side gives NaN
    flat = identifiability_from_profile(_prof([1.0] * 9, [1.3, 3.0]), f_ref=1.0, threshold=0.1, center_physical=1.0,
                                        bounds_physical=(1e-3, 1e3))
    assert flat["interval"][0] == 1e-3
    na = identifiability_from_profile(_prof([1.0], [1.3, 3.0]), f_ref=1.0, threshold=0.1, center_physical=1.0,
                                      bounds_physical=(1e-3, 1e3))
    assert np.isnan(na["interval"][0])


def test_parameter_status_reports_fit_inside_interval():
    """Columns of item 3; the verdict itself is exact since DECISIONS_S3 item 1 (tests/test_fit_inside_exact.py)."""
    from phoskintime.networkmodel.utils import parameter_status

    d, names, slices, th, xl, xu = _case()
    v_k1 = float(np.logaddexp(0.0, th[names.index("c_k[K1]")]))
    ident = {"c_k[K1]": "estimate (two-sided)", "tf_scale": "estimate (two-sided)"}
    prof = {"c_k[K1]": {"value_data_only": v_k1 * 1.1, "lower": v_k1 / 2, "upper": v_k1 * 2},
            "tf_scale": {"value_data_only": 3.0, "lower": 2.5, "upper": 4.0}}
    st = parameter_status(names, th, xl, xu, slices, d, fixed_names=["c_k[K3]"], identifiability=ident,
                          profile_info=prof, fit_gap={"data_fit": 1.2, "f_ref": 1.0, "threshold": 0.1}
                          ).set_index("parameter")
    for c in ("value_fit", "value_data_only", "profile_lower", "profile_upper", "fit_inside_interval"):
        assert c in st.columns
    tf = st.loc["tf_scale"]
    assert tf["fit_inside_interval"] == False  # noqa: E712
    assert "fitted value set by the prior" in tf["status"] and "fitted value set by the prior" in tf["label"]
    assert not tf["is_estimate"]
    assert st.loc["tf_scale", "profile_lower"] == 2.5 and st.loc["c_k[K1]", "value_data_only"] == v_k1 * 1.1
    assert pd.isna(st.loc["c_k[K3]", "fit_inside_interval"])


def test_a_side_reaching_its_bound_below_the_threshold_is_unbounded():
    """Owner decision 2026-12-02 (Part E): sbmlsim's adaptive profile steps to the box bound in one step when the
    profile is flat; that side counts as flat (unbounded), not "not assessed"."""
    from phoskintime.networkmodel.utils import identifiability_from_profile

    lo_b = 1e-3
    p = pd.DataFrame({"side": ["below", "above", "above"], "grid_value_physical": [lo_b, 10 ** (1 / 3), 10 ** (2 / 3)],
                      "objective_value": [1.02, 1.3, 3.0], "convergence_status": ["converged"] * 3})
    out = identifiability_from_profile(p, f_ref=1.0, threshold=0.1, center_physical=1.0, bounds_physical=(lo_b, 1e3))
    assert out["sides"]["below"] == "flat" and out["label"].startswith("upper limit only")
    assert out["interval"][0] == lo_b
    # the single point at the bound rises above the threshold: still not assessed (the crossing is unknown)
    p.loc[0, "objective_value"] = 1.5
    assert identifiability_from_profile(p, f_ref=1.0, threshold=0.1, center_physical=1.0,
                                        bounds_physical=(lo_b, 1e3))["sides"]["below"] == "not assessed"
    # a single point not at the bound: not assessed, as before
    p.loc[0, ["grid_value_physical", "objective_value"]] = [0.1, 1.02]
    assert identifiability_from_profile(p, f_ref=1.0, threshold=0.1, center_physical=1.0,
                                        bounds_physical=(lo_b, 1e3))["sides"]["below"] == "not assessed"


def test_a_side_whose_reference_sits_on_the_bound_is_flat():
    """Owner decision 2026-12-02 (final verification): a side with no room (the reference is on the bound) is flat;
    all 6 "not assessed" labels of B5 came from such sides."""
    from phoskintime.networkmodel.utils import identifiability_from_profile

    p = pd.DataFrame({"side": ["above", "above"], "grid_value_physical": [1.0, 1e3], "objective_value": [1.01, 1.02],
                      "convergence_status": ["converged"] * 2})
    kw = dict(f_ref=1.0, threshold=0.1, center_physical=1e-3, bounds_physical=(1e-3, 1e3))
    out = identifiability_from_profile(p, **kw)
    assert out["sides"] == {"below": "flat", "above": "flat"} and out["label"] == "not identifiable (flat)"
    assert out["interval"] == (1e-3, 1e3)
    p.loc[1, "objective_value"] = 1.5  # the other side rises: bounded above only
    assert identifiability_from_profile(p, **kw)["label"] == "upper limit only"
    # the upper bound is treated the same way
    q = p.assign(side="below", grid_value_physical=[1.0, 1e-3], objective_value=[1.3, 3.0])
    assert identifiability_from_profile(q, **{**kw, "center_physical": 1e3})["label"] == "lower limit only"
    # near but not on the bound, without points: not assessed, as before
    assert identifiability_from_profile(p, **{**kw, "center_physical": 1.001e-3})["sides"]["below"] == "not assessed"


def test_a_side_is_flat_only_if_it_reaches_its_bound():
    """Owner decision 2026-12-02: a walk that stops short of the box bound below the threshold (e.g. on a failed
    refit) shows nothing beyond its last point: that side is "not assessed", not unbounded."""
    from phoskintime.networkmodel.utils import identifiability_from_profile

    p = pd.DataFrame({"side": ["below", "below", "above", "above", "above"],
                      "grid_value_physical": [0.1, 1e-3, 2.0, 5.0, 8.0],
                      "objective_value": [1.2, 2.0, 1.01, 1.08, 1.2],
                      "convergence_status": ["converged"] * 4 + ["failed"]})
    kw = dict(f_ref=1.0, threshold=0.1, center_physical=1.0, bounds_physical=(1e-3, 1e3))
    out = identifiability_from_profile(p, **kw)
    assert out["sides"]["above"] == "not assessed" and out["label"] == "lower limit only (upper side not assessed)"
    assert np.isnan(out["interval"][1])
    p.loc[3, "grid_value_physical"] = 1e3  # the same profile reaching the bound: flat
    out = identifiability_from_profile(p, **kw)
    assert out["sides"]["above"] == "flat" and out["label"] == "lower limit only" and out["interval"][1] == 1e3
