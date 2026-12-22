"""Every shipped prior over a range of observation grids (owner decision 2026-12-22, finding D of the second shared
study): the prior keeps MIN_MASS of its mass inside the design bounds, its centre lies inside them, and the start
value of a group the file declares lies inside them, for each shipped mechanism file and priors file.

Before the change the shipped k_basal prior (lognormal, centre 0.1, width 2.0) held 0.774 of its mass inside the
bounds of the grid 0, 5, ..., 240 min, so a study with a site that lost all its kinases stopped in ``study run``
after ``study check`` had passed. ``study check`` now builds the prior (``test_study_check_builds_the_prior``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phoskintime.networkmodel.fit import priors as P
from phoskintime.networkmodel.model import bound_rules as br
from phoskintime.networkmodel.model import mechanism as M

ROOT = Path(__file__).resolve().parents[1]
MECHANISMS = sorted([*ROOT.glob("models/*.toml"), *ROOT.glob("models/examples/*.toml")])
PRIOR_FILES = sorted(ROOT.glob("configs/priors_*.toml"))

#: observation grids in minutes: fine, coarse, long, short, uneven (TFOpt's study 2 grid among them)
GRIDS = {
    "tfopt_study_2": [0, 5, 10, 20, 30, 60, 90, 120, 240],
    "fine": [0, 0.5, 1, 2, 4, 8, 16],
    "minutes": [0, 1, 2, 5, 10, 15, 30, 60],
    "coarse": [0, 30, 60, 120, 240, 480],
    "day": [0, 60, 120, 240, 480, 720, 1440],
    "two_days_hourly": [float(t) for t in range(0, 2881, 60)],
    "short": [0, 2, 4, 6],
    "uneven": [0, 0.5, 15, 16, 240, 1440],
    "synthetic_study": [0.0, 0.5, 1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 240.0],
}


def _quantities(grid, drive_var):
    q = br.quantities(type("Idx", (), {"N": 4, "kinases": ("K1",), "n_sites": [2, 1, 0, 0]})(), tf_mat=np.eye(2),
                      time_points={"protein": grid, "rna": grid, "phospho": grid}, has_data=False)
    q.values.update({"R_lo": 0.2, "R_hi": 5.0, "P_lo": 0.2, "P_hi": 5.0,
                     "kinase_drive": np.array([[1.0, 1.0 + drive_var, 1.0 - drive_var]])})
    q.has_data = True
    return q


def _groups_and_bounds(path, grid, drive_var):
    mech = M.load(path)
    rules = M.bound_rules_of(mech)
    bounds, _ = br.evaluate(rules, _quantities(grid, drive_var))
    return mech, bounds


def _check(spec, bounds, values, where):
    """Resolve one parameter per group with a prior entry; return the failures (a message each)."""
    bad = []
    for grp, entry in (spec.get("group") or {}).items():
        if grp not in bounds or entry.get("family", "flat") == "flat":
            continue
        if entry.get("center") == "kinopt_beta":
            entry = {**entry, "center": entry.get("center_fallback", "design_geomean")}
            entry.pop("center_fallback", None)
            entry.pop("center_floor", None)
        if entry.get("pooling") in ("fixed_tau", "empirical_bayes"):
            entry = {k: v for k, v in entry.items() if k not in ("pooling", "tau", "group_by")}
        lo, hi = bounds[grp]
        one = {"global": {**spec["global"], "mode": spec["global"].get("mode", "penalty")}, "group": {grp: entry}}
        try:
            P.resolve(one, [f"{grp}[x]"], [lo], [hi], pseudo_observation_weight=1.0, regularization_lambda=1.0)
        except P.PriorSpecError as err:
            bad.append(f"{where} {grp} [{lo:.4g}, {hi:.4g}]: {err}")
        v = values.get(grp)
        if v is not None and not lo <= v <= hi:
            bad.append(f"{where} {grp}: start value {v} outside [{lo:.4g}, {hi:.4g}]")
    return bad


@pytest.mark.parametrize("grid_name", sorted(GRIDS))
def test_every_shipped_prior_holds_on_this_grid(grid_name):
    grid = GRIDS[grid_name]
    failures = []
    for drive_var in (0.0, 0.05, 0.5):
        for path in MECHANISMS:
            mech, bounds = _groups_and_bounds(path, grid, drive_var)
            declared = {g: d for g, d in (mech.declared or {}).items() if d.get("prior")}
            values = {g: d["value"] for g, d in (mech.declared or {}).items() if d.get("value") is not None}
            spec = {"global": {"mode": "penalty", "source": "test"}, "group": {g: d["prior"] for g, d in declared.items()}}
            failures += _check(spec, bounds, values, f"{path.relative_to(ROOT)} (drive var {drive_var})")
        # the priors files, on the bounds of the built-in distributive file
        _, bounds = _groups_and_bounds(ROOT / "models" / "distributive.toml", grid, drive_var)
        for pf in PRIOR_FILES:
            failures += _check(P.load_spec(pf), bounds, {}, f"{pf.relative_to(ROOT)} (drive var {drive_var})")
    assert not failures, "\n".join(sorted(set(failures)))


OLD_PRIOR = 'value = 0.1\nprior = { family = "lognormal", center = 0.1, width = 2.0, source = "the former prior" }'


@pytest.mark.parametrize("grid_name", ["tfopt_study_2", "coarse"])
def test_study_check_builds_the_prior_and_the_start_lies_inside_the_bounds(tmp_path, monkeypatch, grid_name):
    """A study without a network: every site has k_basal. With the shipped prior the check passes and k_basal starts
    at the geometric middle of its bounds; with the former prior the check reports what study run would stop on."""
    import re

    import tests.study_synthetic as syn
    from phoskintime.networkmodel.run import api
    from phoskintime.study import check, folder, materialize

    monkeypatch.setattr(syn, "TIMES", [float(t) for t in GRIDS[grid_name]])
    root = syn.write_study(tmp_path / "s", network=False)
    rep = check(root)
    assert rep["ok"], rep["validation"]
    from phoskintime.networkmodel.model.params import _to_phys

    conf = materialize.materialize(folder.load(root), tmp_path / "work")
    prob = api.problem(conf, work_dir=tmp_path / "p")
    k = [i for i, n in enumerate(map(str, prob.parameter_names)) if n.startswith("k_basal[")]
    assert len(k) == 3  # every site of a study without a network
    lo, hi = _to_phys(prob.design_lower)[k], _to_phys(prob.design_upper)[k]  # θ's raw coordinates -> physical
    start = _to_phys(prob.theta_start)[k]
    assert np.allclose(start, np.sqrt(lo * hi), rtol=1e-9) and np.all((lo <= start) & (start <= hi))
    mech = root / "mechanism.toml"
    text = mech.read_text(encoding="utf-8")
    text, n = re.subn(r'(?m)^value = "design_geomean"\nprior = \{[^\n]*design_range/4[^\n]*\}$', OLD_PRIOR, text)
    assert n == 1
    mech.write_text(text, encoding="utf-8")
    rep = check(root)
    assert not rep["ok"]
    assert any("prior" in str(e) and "k_basal" in str(e) for e in rep["validation"]["errors"]), rep["validation"]
