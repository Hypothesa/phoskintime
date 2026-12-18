"""P1 (orchestration audit): one identifiability report for the runner and the milestone profiles.

``phoskintime.networkmodel.utils.identifiability_report`` gives the labels (with the unstable-reference override,
DECISIONS_C1_REFINE A), the profile intervals, the rebuild check (data term at theta-hat from the rebuild vs the
fit; a mismatch sets every label to "not assessed") and the fit-inside-interval verdict (only with a usable
reference, DECISIONS_S3 item 1). The runner's former inline block is the reference behaviour: ``_legacy_runner`` below
is a verbatim copy of it (runner.py before P1), and the report must reproduce its labels, intervals, fit gap and
metadata for the same inputs. ``milestone_profiles.labels`` used to ignore the refinement, skip the rebuild check and
evaluate the verdict whatever the reference status; it now reads the refinement record and the fit's data term from
the run folder and gives the runner's labels and verdict.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest


def _inv_sp(y):
    y = np.asarray(y, dtype=float)
    return y + np.log(-np.expm1(-y))


NAMES = ["p0", "p1", "p2", "p3"]
PHYS = [1.0, 2.0, 0.5, 3.0]


def _prof(name, below, above, center):
    nb, na = len(below), len(above)
    gb = center * 10.0 ** (-np.arange(1, nb + 1) / 3.0)
    ga = center * 10.0 ** (np.arange(1, na + 1) / 3.0)
    return pd.DataFrame({"side": ["below"] * nb + ["above"] * na,
                         "grid_value_physical": list(gb) + list(ga),
                         "objective_value": list(below) + list(above),
                         "convergence_status": ["converged"] * (nb + na), "parameter_name": name})


def _inputs(*, usable=True, status="converged", rebuild_delta=0.0, unstable=(), data_fit=1.05, prior=0.25):
    theta = _inv_sp(PHYS)
    xl, xu = _inv_sp([1e-3] * 4), _inv_sp([1e3] * 4)
    theta_ref = _inv_sp([1.1, 2.0, 0.45, 3.0])
    summary = pd.concat([
        _prof("p0", [1.05, 1.15], [1.3, 3.0], 1.1),           # two-sided
        _prof("p1", [1.0, 1.01], [1.02, 1.0], 2.0),           # flat
        _prof("p2", [1.0, 1.01], [1.3, 3.0], 0.45),           # upper limit only
        _prof("p3", [0.99, 1.2], [1.3, 3.0], 3.0),            # one point beats the reference
    ], ignore_index=True)
    reference = {"f_ref": 1.0, "threshold": 0.1, "status": status, "converged": usable, "usable": usable,
                 "theta_ref": theta_ref.tolist(), "f_at_theta_hat": data_fit + rebuild_delta, "n_eff": 50,
                 "reference_start": "theta_hat", "starts": [{"start": "theta_hat", "f": 1.0, "status": status}]}
    refinement = {"rounds": 3 if unstable else 0, "max_rounds": 3, "tolerance": 1e-5,
                  "unstable_parameters": list(unstable), "history": []}
    best_f = data_fit + prior
    return dict(summary=summary, reference=reference, refinement=refinement, theta=theta, xl=xl, xu=xu,
                best_f=best_f, breakdown={"prior": prior, "scalar_total": best_f})


def _legacy_runner(profile_summary, profile_reference, profile_refinement, parameter_names, theta_best, xl, xu,
                   best_f, loss_breakdown, n_total_obs):
    """runner.py before P1 (the identifiability block), verbatim apart from logging and the inputs."""
    from phoskintime.networkmodel.utils import PROFILE_LABEL_RULE, PROFILE_RULE, identifiability_from_profile

    _ident, _ident_meta, _profile_info, _fit_gap = {}, {"profiles_run": False}, {}, None
    if profile_summary is not None and len(profile_summary) and profile_reference is not None:
        _f_ref, _thr = float(profile_reference["f_ref"]), float(profile_reference["threshold"])
        _details, _better = {}, []
        _ref_status = str(profile_reference.get("status", ""))
        _th_ref = np.asarray(profile_reference.get("theta_ref", theta_best), dtype=float)
        from phoskintime.networkmodel.model import parameterisation as _param2

        _sp = lambda _x: _param2.to_physical_np(_x, "logaddexp")  # noqa: E731
        if profile_reference.get("usable", profile_reference.get("converged", False)):
            _profile_info = {_n: {"value_data_only": float(_sp(_th_ref[_k]))} for _k, _n in enumerate(parameter_names)}
        for _pname, _pdf in profile_summary.groupby("parameter_name"):
            _j = list(parameter_names).index(_pname)
            _r = identifiability_from_profile(_pdf, f_ref=_f_ref, threshold=_thr, reference_status=_ref_status,
                                              center_physical=float(_sp(_th_ref[_j])),
                                              bounds_physical=(float(_sp(xl[_j])), float(_sp(xu[_j]))))
            _ident[_pname] = _r["label"]
            _details[_pname] = {"sides": _r["sides"], "n_usable": _r["n_usable"], "n_converged": _r["n_converged"],
                                "approximate": _r["approximate"], "interval": list(_r["interval"])}
            if _pname in _profile_info:
                _profile_info[_pname].update(lower=_r["interval"][0], upper=_r["interval"][1])
            _better += _r["better_points"]
        from phoskintime.networkmodel.utils import UNSTABLE_REFERENCE_LABEL

        for _pname in (profile_refinement or {}).get("unstable_parameters", []):
            if _pname in _ident:
                _ident[_pname] = UNSTABLE_REFERENCE_LABEL
                if _pname in _profile_info:
                    _profile_info[_pname].update(lower=float("nan"), upper=float("nan"))
        _bd = loss_breakdown or {}
        _data_fit = float(best_f) - float(_bd.get("prior", 0.0))
        _data_rebuild = float(profile_reference.get("f_at_theta_hat", float("nan")))
        _rebuild_ok = bool(np.isfinite(_data_rebuild) and abs(_data_rebuild - _data_fit) <= 1e-8 * max(1.0, abs(_data_fit)))
        if not _rebuild_ok:
            _ident = {k: "not assessed" for k in _ident}
            _profile_info = {}
        elif profile_reference.get("usable", profile_reference.get("converged", False)):
            _fit_gap = {"data_fit": _data_fit, "f_ref": _f_ref, "threshold": _thr}
        _ident_meta = {"profiles_run": True, "threshold": _thr, "f_ref": _f_ref,
                       "reference_refinement": profile_refinement,
                       "rebuild_check": {"data_terms_fit": _data_fit, "data_terms_rebuild": _data_rebuild,
                                         "ok": _rebuild_ok, "tolerance": "1e-8 relative"},
                       "f_at_theta_hat_data_only": float(profile_reference.get("f_at_theta_hat", float("nan"))),
                       "reference_status": profile_reference.get("status"),
                       "reference_converged": bool(profile_reference.get("converged", False)),
                       "reference_usable": bool(profile_reference.get("usable", profile_reference.get("converged", False))),
                       "reference_start": profile_reference.get("reference_start"),
                       "reference_starts": profile_reference.get("starts"),
                       "n_eff": int(profile_reference.get("n_eff", 0)), "n_obs_incl_baseline": int(n_total_obs),
                       "rule": PROFILE_LABEL_RULE,  # the rule text, unbounded bound sides included (2026-12-02)
                       "labels": _ident, "sides": _details, "better_than_reference": _better}
    elif profile_summary is not None and len(profile_summary):
        _ident_meta = {"profiles_run": True, "error": "no data-only reference; every label 'not assessed'"}
    return _ident, _ident_meta, _profile_info, _fit_gap


def _canon(x):
    """NaN-safe comparison form (NaN != NaN in dict equality)."""
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return x


def _report(i, **kw):
    from phoskintime.networkmodel.utils import identifiability_report

    return identifiability_report(i["summary"], i["reference"], i["refinement"], NAMES, i["theta"], i["xl"], i["xu"],
                                  data_fit=i["best_f"] - i["breakdown"]["prior"], **kw)


CASES = {
    "plain": {},
    "unstable parameter": {"unstable": ("p1", "p3")},
    "unusable reference": {"usable": False, "status": "not_converged"},
    "rebuild mismatch": {"rebuild_delta": 1e-3},
    "fit outside": {"data_fit": 1.2},
    "near-converged reference": {"status": "near_converged"},
}


@pytest.mark.parametrize("case", list(CASES))
def test_report_reproduces_the_runner_block(case):
    i = _inputs(**CASES[case])
    ident, meta, info, gap = _legacy_runner(i["summary"], i["reference"], i["refinement"], NAMES, i["theta"],
                                            i["xl"], i["xu"], i["best_f"], i["breakdown"], 123)
    rep = _report(i, n_obs_incl_baseline=123)
    assert rep["labels"] == ident
    assert _canon(rep["profile_info"]) == _canon(info)
    assert _canon(rep["fit_gap"]) == _canon(gap)
    assert _canon(rep["meta"]) == _canon(meta)
    assert list(rep["meta"]) == list(meta)  # same key order in metadata.json


def test_parameter_status_is_unchanged_for_a_representative_run():
    from phoskintime.networkmodel.utils import parameter_status

    i = _inputs(unstable=("p3",))
    ident, _, info, gap = _legacy_runner(i["summary"], i["reference"], i["refinement"], NAMES, i["theta"],
                                         i["xl"], i["xu"], i["best_f"], i["breakdown"], 10)
    rep = _report(i, n_obs_incl_baseline=10)
    sl = {"x": slice(0, 4)}
    old = parameter_status(NAMES, i["theta"], i["xl"], i["xu"], sl, None, identifiability=ident, profile_info=info,
                           fit_gap=gap)
    new = parameter_status(NAMES, i["theta"], i["xl"], i["xu"], sl, None, identifiability=rep["labels"],
                           profile_info=rep["profile_info"], fit_gap=rep["fit_gap"])
    pd.testing.assert_frame_equal(old, new)
    assert old.set_index("parameter").loc["p0", "label"] == "estimate (two-sided)"


def test_without_profiles_or_without_reference():
    from phoskintime.networkmodel.utils import identifiability_report

    i = _inputs()
    args = (NAMES, i["theta"], i["xl"], i["xu"])
    none = identifiability_report(None, i["reference"], None, *args, data_fit=1.0)
    assert none["labels"] == {} and none["meta"] == {"profiles_run": False} and none["fit_gap"] is None
    noref = identifiability_report(i["summary"], None, None, *args, data_fit=1.0)
    assert noref["meta"] == {"profiles_run": True, "error": "no data-only reference; every label 'not assessed'"}
    assert noref["labels"] == {} and noref["fit_inside_interval"] is None


def test_report_table_and_verdicts():
    rep = _report(_inputs(unstable=("p1",)))
    tab = rep["table"].set_index("parameter")
    assert list(tab.index) == ["p0", "p1", "p2", "p3"]
    assert tab.loc["p1", "label"] == "not assessed (reference unstable)"
    assert np.isnan(tab.loc["p1", "lower"]) and np.isnan(tab.loc["p1", "upper"])
    assert tab.loc["p0", "label"] == "estimate (two-sided)" and np.isfinite(tab.loc["p0", "lower"])
    assert rep["fit_inside_interval"] is True and bool(tab["fit_inside_interval"].all())
    assert tab.loc["p3", "better_points"] == 1
    bad = _report(_inputs(rebuild_delta=1e-3))
    assert bad["rebuild_check"]["ok"] is False and bad["fit_inside_interval"] is None
    assert set(bad["table"]["label"]) == {"not assessed"} and "rebuild" in bad["note"]
    unusable = _report(_inputs(usable=False, status="not_converged"))
    assert unusable["fit_inside_interval"] is None and "not usable" in unusable["note"]
    assert _report(_inputs(data_fit=1.2))["fit_inside_interval"] is False


def test_runner_uses_the_shared_report():
    from pathlib import Path

    import phoskintime.networkmodel.run.runner as runner

    src = Path(runner.__file__).read_text(encoding="utf-8")
    assert "identifiability_report(" in src
    assert "identifiability_from_profile" not in src and "UNSTABLE_REFERENCE_LABEL" not in src
