"""Bundle schema 1.3 (mechanism v2 step 6b): a model without data, the inputs, the value provenance, PEtab files.

A 1.3 bundle of a fitted run only adds fields: relabelled 1.2 it still checks (when it carries no PEtab files, the one
new file kind). A model without data (phoskintime build) makes a bundle with no observations, fitted false, the
inputs marked as inputs and every parameter group's provenance, which the checker accepts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from phoskintime.common.bundle import BUNDLE_SCHEMA, check_bundle, make_bundle  # noqa: E402
from phoskintime.common.bundle.synthetic import write_synthetic_run  # noqa: E402

COMMIT = "a" * 40
EXPR = '''
[[inputs]]
id = "kinase_drive"
kind = "expr"
value = "1 + 2 * exp(-0.1 * t)"
grid = [0, 5, 10, 30, 60]
source = "user"
'''
VALUES = {"A_i": 0.1, "B_i": 0.1, "C_i": 0.1, "D_i": 0.05, "E_i": 0.2, "c_k": 0.5, "tf_scale": 1.0, "Dp_i": 0.05}


def _manifest(bundle: Path) -> dict:
    return json.loads((bundle / "manifest.json").read_text())


def _table(bundle: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(bundle / "tables" / f"{name}.parquet")


def test_a_fitted_run_writes_1_3_and_checks_as_1_2(tmp_path):
    run = write_synthetic_run(tmp_path / "run", git_commit=COMMIT)
    out = make_bundle(run, tmp_path / "b.pkt")
    m = _manifest(out)
    assert BUNDLE_SCHEMA == "1.3" and m["bundle_schema"] == "1.3"
    assert check_bundle(out).ok, check_bundle(out).errors
    assert m["fitted"] is True and m["observations"] > 0
    assert set(m["value_provenance"]) == {"fitted"}
    assert m["value_provenance"]["fitted"] == len(_table(out, "parameter_provenance"))
    assert "model_inputs" not in m  # the data drive
    m["bundle_schema"] = "1.2"
    (out / "manifest.json").write_text(json.dumps(m))
    assert check_bundle(out).ok, check_bundle(out).errors


def test_a_run_with_a_petab_problem_carries_it(tmp_path):
    run = write_synthetic_run(tmp_path / "run", git_commit=COMMIT)
    for v in ("v1", "v2"):
        (run / "problem" / f"petab_{v}").mkdir(parents=True)
        (run / "problem" / f"petab_{v}" / "problem.yaml").write_text(f"format_version: {v[1]}\n")
    out = make_bundle(run, tmp_path / "b.pkt")
    files = {f["path"]: f["kind"] for f in _manifest(out)["files"]}
    assert files["petab/v1/problem.yaml"] == files["petab/v2/problem.yaml"] == "petab"
    assert check_bundle(out).ok, check_bundle(out).errors


@pytest.fixture()
def unfitted(tmp_path):
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model import unfitted as U

    mech = tmp_path / "m.toml"
    mech.write_text((M.MODELS_DIR / "distributive.toml").read_text() + EXPR)
    kin = pd.DataFrame({"protein": ["A", "A", "B", "K1"], "psite": ["S_1", "S_2", "Y_4", "T_3"],
                        "kinase": ["K1", "K2", "K1", "K2"], "alpha": 1.0})
    tf = pd.DataFrame({"tf": ["T1", "A"], "target": ["A", "B"], "alpha": 1.0})
    given = {g: v for g, v in VALUES.items() if g not in ("A_i", "B_i")}  # A_i and B_i drawn from their prior
    prov = {g: ({"label": "literature", "reference": "pmid:12345"} if g in ("D_i", "E_i") else "estimate")
            for g in given}
    model = U.build(mech, kin, tf, parameters=given, provenance=prov, kinase_source="uniform", draw=U.Draw(seed=1))
    model.write(tmp_path / "model")
    return tmp_path / "model", model


def test_a_model_without_data_makes_a_bundle(unfitted, tmp_path):
    folder, model = unfitted
    out = make_bundle(folder, tmp_path / "u.pkt")
    check = check_bundle(out)
    assert check.ok, check.errors
    m = _manifest(out)
    assert m["fitted"] is False and m["observations"] == 0
    pp = _table(out, "parameter_provenance")
    given = pd.read_csv(folder / "parameters.tsv", sep="\t")
    assert sorted(pp["parameter"]) == sorted(given["parameter"])
    assert m["value_provenance"] == {k: int(v) for k, v in pp["provenance"].value_counts().items()}
    grp = {(g, p) for g, p in zip(pp["group"], pp["provenance"])}
    assert grp == {("D_i", "literature"), ("E_i", "literature"), ("A_i", "prior_draw"), ("B_i", "prior_draw"),
                   *((g, "estimate") for g in VALUES if g not in ("A_i", "B_i", "D_i", "E_i"))}
    assert set(pp.loc[pp["provenance"] == "literature", "reference"]) == {"pmid:12345"}
    assert m["model_inputs"][0]["role"] == "input" and m["model_inputs"][0]["observed"] is False
    assert m["model_inputs"][0]["value"] == "1 + 2 * exp(-0.1 * t)"
    assert m["initial_state"]["policy"] == "model_defaults"
    missing = {x["artifact"]: x["reason"] for x in m["missing"]}
    assert "needs observations" in missing["metrics"] and "needs observations" in missing["profile_likelihood"]
    traj = _table(out, "trajectories")
    assert traj["value_obs"].isna().all() and (traj["role"] == "unobserved").all()
    assert set(traj["scenario"]) == {"prediction"} and np.isfinite(traj["value_pred"]).all()
    assert set(traj["layer"]) == {"rna", "protein", "phospho"}
    params = _table(out, "parameters")
    given = pd.read_csv(folder / "parameters.tsv", sep="\t")
    assert set(params["scenario"]) == {"prediction"} and sorted(params["name"]) == sorted(given["parameter"])
    kinds = {f["path"]: f["kind"] for f in m["files"]}
    assert {"petab/v1/model.xml", "petab/v1/parameters.tsv", "petab/v1/measurements.tsv"} <= set(kinds)


def test_the_unfitted_predictions_are_the_model_s(unfitted):
    """model_trajectories.csv equals the SBML model's own fold changes (sim.simulate) at the recorded times."""
    from phoskintime.networkmodel import sim

    folder, _ = unfitted
    rows = pd.read_csv(folder / "model_trajectories.csv")
    fm = sim.load(folder / "model.xml")
    res = sim.simulate(fm, sim.preset("timecourse", fm, times=tuple(sorted(rows["time"].unique()))))
    tr = res.trajectories
    for kind, var in (("RNA", "R_A"), ("Protein", "Ptotal_A")):
        mine = rows[(rows["type"] == kind) & (rows["protein"] == "A")].sort_values("time")["fc_pred"].to_numpy()
        theirs = tr[tr["variable"] == var].sort_values("time")["fold_change"].to_numpy()
        np.testing.assert_allclose(mine, theirs, rtol=1e-6)
    site = rows[(rows["type"] == "Phosphorylation") & (rows["psite"] == "S_1")].sort_values("time")["fc_pred"]
    theirs = tr[tr["variable"] == "X_A_S_1"].sort_values("time")["fold_change"].to_numpy()
    np.testing.assert_allclose(site.to_numpy(), theirs, rtol=1e-6)


def test_the_unfitted_petab_problem_has_no_measurements(unfitted):
    folder, model = unfitted
    pt = folder / "problem" / "petab_v1"
    par = pd.read_csv(pt / "parameters.tsv", sep="\t")
    assert (par["estimate"] == 0).all() and np.allclose(par["nominalValue"], par["lowerBound"])
    assert len(pd.read_csv(pt / "measurements.tsv", sep="\t")) == 0
    obs = pd.read_csv(pt / "observables.tsv", sep="\t")
    assert "R4_" not in " ".join(obs["observableFormula"])  # the fitted export's reference event is not here
    import libsbml

    doc = libsbml.readSBMLFromFile(str(pt / "model.xml"))
    ids = {p.getId() for p in doc.getModel().getListOfParameters()}
    assert set(par["parameterId"]) <= ids
