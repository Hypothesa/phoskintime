"""Bundle schema 1.4 (phase 3b): generated forms and State series.

A run of a shipped form set without State series is written as 1.3, exactly as before. A model with generated forms
(``F_<gene>_<code>``) or with State series (``model_trajectories.csv`` rows with a ``state_pattern``) is written as
1.4: the table ``forms``, the column ``state_pattern`` and the State series' own states. A 1.4 bundle relabelled
1.3 still checks (1.3 readers ignore the additions).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from phoskintime.common.bundle import BUNDLE_SCHEMA, check_bundle, make_bundle  # noqa: E402
from phoskintime.common.bundle.build import build_tables, schema_for  # noqa: E402
from phoskintime.common.bundle.contract import LATEST_SCHEMA, SUPPORTED_SCHEMAS  # noqa: E402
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
GRID = np.array([0.0, 5.0, 10.0, 30.0])


def _manifest(bundle: Path) -> dict:
    return json.loads((bundle / "manifest.json").read_text())


def _table(bundle: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(bundle / "tables" / f"{name}.parquet")


def _relabel(bundle: Path, version: str) -> None:
    m = _manifest(bundle)
    m["bundle_schema"] = version
    (bundle / "manifest.json").write_text(json.dumps(m))


def test_versions():
    assert BUNDLE_SCHEMA == "1.3" and LATEST_SCHEMA == "1.4" and "1.4" in SUPPORTED_SCHEMAS


def test_a_run_of_shipped_forms_without_state_series_is_written_as_before(tmp_path):
    run = write_synthetic_run(tmp_path / "run", git_commit=COMMIT)
    assert schema_for(run) == "1.3"
    out = make_bundle(run, tmp_path / "b.pkt")
    m = _manifest(out)
    assert m["bundle_schema"] == "1.3" and "forms" not in m and "state_patterns" not in m
    assert "state_pattern" not in _table(out, "trajectories").columns
    assert "state_pattern" not in _table(out, "state_index").columns
    assert not (out / "tables" / "forms.parquet").exists()
    assert "forms" not in {x["artifact"] for x in m["missing"]}
    assert check_bundle(out).ok


# ---- generated forms -------------------------------------------------------------------------------------------------
def _unfitted(tmp_path, example="methylation_chain.toml"):
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model import unfitted as U
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = tmp_path / "m.toml"
    mech.write_text((M.MODELS_DIR / "examples" / example).read_text() + EXPR)
    kin = pd.DataFrame({"protein": ["H3", "H3", "B"], "psite": ["K_4", "K_9", "K_1"], "kinase": "KMT", "alpha": 1.0})
    tf = pd.DataFrame({"tf": ["T1"], "target": ["H3"], "alpha": 1.0})
    groups = [g.id for g in ParameterTable.of(M.load(mech)).groups]
    values = {"D_i": 0.05, "E_i": 0.2, "c_k": 0.5, "tf_scale": 1.0, "Dp_i": 0.05}
    given = {g: values.get(g, 0.1) for g in groups}
    model = U.build(mech, kin, tf, parameters=given, provenance={g: "estimate" for g in given},
                    kinase_source="uniform")
    model.write(tmp_path / "model")
    return tmp_path / "model", model


def test_a_model_with_generated_forms_is_written_as_1_4(tmp_path):
    folder, model = _unfitted(tmp_path)
    assert (folder / "forms.tsv").is_file() and schema_for(folder) == "1.4"
    out = make_bundle(folder, tmp_path / "g.pkt")
    check = check_bundle(out)
    assert check.ok, check.errors
    m = _manifest(out)
    assert m["bundle_schema"] == "1.4" and m["state_patterns"] == 0
    # H3: 4^2 forms, B: 4, T1 (no sites): one (KMT is a kinase only, not a protein of the model)
    assert m["forms"] == {"sets": "generated", "count": 16 + 4 + 1, "id_scheme": "F_<gene>_<code>"}
    forms = _table(out, "forms")
    h3 = forms[forms["protein"] == "H3"]
    assert h3["form"].nunique() == 16 and set(h3["site"]) == {"K_4", "K_9"}
    # F_H3_9: K_4 in me1 and K_9 in me2 (9 = 1 + 4 * 2), its SBML name lists the modified sites
    f9 = h3[h3["form"] == "F_H3_9"].set_index("site")
    assert f9.loc["K_4", "state"] == "me1" and f9.loc["K_9", "state"] == "me2"
    assert f9.loc["K_4", "digit"] == 1 and f9.loc["K_9", "digit"] == 2 and set(f9["code"]) == {9}
    assert set(f9["name"]) == {"K_4:me1 K_9:me2"} and set(f9["ptm"]) == {"methyl"}
    # the positions follow the protein's block of the state vector (after its mRNA): the plan's order
    table = model.sys.idx.table(model.sys.idx.p2i["H3"])
    assert list(h3.drop_duplicates("form")["code"]) == [int(c) for c in table.codes]
    assert list(h3.drop_duplicates("form")["position"]) == list(range(16))
    # the forms are the SBML species of the model
    xml = (folder / "model.xml").read_text()
    assert all(f'id="{f}"' in xml for f in forms["form"].unique())
    # a protein without sites in the network (T1): one form, one row with no site
    t1 = forms[forms["protein"] == "T1"]
    assert len(t1) == 1 and t1["site"].isna().all() and t1["digit"].isna().all()


def test_a_1_4_bundle_relabelled_1_3_still_checks(tmp_path):
    folder, _ = _unfitted(tmp_path)
    out = make_bundle(folder, tmp_path / "g.pkt")
    _relabel(out, "1.3")
    check = check_bundle(out)
    assert check.ok, check.errors
    assert any("forms" in w for w in check.warnings)  # a table 1.3 does not know: allowed, not checked


def test_the_forms_come_from_the_sbml_names_without_forms_tsv(tmp_path):
    folder, _ = _unfitted(tmp_path)
    (folder / "forms.tsv").unlink()
    out = make_bundle(folder, tmp_path / "g.pkt")
    assert check_bundle(out).ok
    m = _manifest(out)
    assert "forms_from_sbml" in {w["code"] for w in m["warnings"]}
    forms = _table(out, "forms")
    f9 = forms[forms["form"] == "F_H3_9"]
    assert dict(zip(f9["site"], f9["state"])) == {"K_4": "me1", "K_9": "me2"} and f9["ptm"].isna().all()
    assert forms.loc[forms["form"] == "F_H3_0", "site"].isna().all()


def test_two_ptm_types_on_one_protein(tmp_path):
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model import unfitted as U
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    mech = tmp_path / "m.toml"
    mech.write_text((M.MODELS_DIR / "examples" / "two_site_groups.toml").read_text() + EXPR)
    kin = pd.DataFrame({"protein": ["H3", "H3", "H3"], "psite": ["K_4", "S_10", "T_11"], "kinase": "K1",
                        "alpha": 1.0})
    groups = [g.id for g in ParameterTable.of(M.load(mech)).groups]
    given = {g: 0.1 for g in groups}
    model = U.build(mech, kin, None, parameters=given, provenance={g: "estimate" for g in given},
                    kinase_source="uniform")
    model.write(tmp_path / "model")
    out = make_bundle(tmp_path / "model", tmp_path / "g.pkt")
    assert check_bundle(out).ok
    forms = _table(out, "forms")
    h3 = forms[forms["protein"] == "H3"]
    assert {p: set(g["site"]) for p, g in h3.groupby("ptm")} == {"methyl": {"K_4"}, "phospho": {"S_10", "T_11"}}


# ---- State series ----------------------------------------------------------------------------------------------------
def _with_state_series(run: Path) -> pd.DataFrame:
    """Add a State series of G001 S_10 (pattern me2-like ``S_10:modified+Y_20:modified``) to the synthetic run."""
    traj = pd.read_csv(run / "model_trajectories.csv")
    times = sorted(traj.loc[traj["type"] == "Phosphorylation", "time"].unique())
    extra = pd.DataFrame({"type": "Phosphorylation", "protein": "G001", "psite": "S_10", "time": times,
                          "fc_obs": np.linspace(1.0, 1.6, len(times)), "fc_pred": np.linspace(1.0, 1.5, len(times)),
                          "state_pattern": "S_10:modified+Y_20:modified"})
    out = pd.concat([traj.assign(state_pattern=np.nan), extra], ignore_index=True)
    out.to_csv(run / "model_trajectories.csv", index=False)
    return traj


def test_state_series_have_their_own_state(tmp_path):
    run = write_synthetic_run(tmp_path / "run", git_commit=COMMIT)
    before = make_bundle(run, tmp_path / "before.pkt")
    _with_state_series(run)
    assert schema_for(run) == "1.4"
    out = make_bundle(run, tmp_path / "b.pkt")
    check = check_bundle(out)
    assert check.ok, check.errors
    m = _manifest(out)
    assert m["bundle_schema"] == "1.4" and m["state_patterns"] == 1 and "forms" not in m
    assert {x["artifact"]: x["reason"] for x in m["missing"]}["forms"].startswith("the shipped form sets")
    traj = _table(out, "trajectories")
    st = traj[traj["state_pattern"].notna()]
    assert set(st["state"]) == {"G001_S_10|S_10:modified+Y_20:modified"} and set(st["psite"]) == {"S_10"}
    assert set(st["role"]) == {"observed"} and set(st["layer"]) == {"phospho"}
    # the marginal rows are the 1.3 bundle's, value for value, with a null pattern
    old = _table(before, "trajectories")
    marg = traj[traj["state_pattern"].isna()].drop(columns=["state_pattern"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(marg, old)
    idx = _table(out, "state_index")
    assert list(idx["state"][: len(_table(before, "state_index"))]) == list(_table(before, "state_index")["state"])
    assert idx["state_pattern"].notna().sum() == 1
    # metrics count the State rows as observations of their protein's phospho layer
    assert m["observations"] == _manifest(before)["observations"] + len(st)


def test_a_state_series_without_observations_is_unobserved(tmp_path):
    run = write_synthetic_run(tmp_path / "run", git_commit=COMMIT)
    traj = pd.read_csv(run / "model_trajectories.csv")
    extra = pd.DataFrame({"type": "Phosphorylation", "protein": "G002", "psite": "T_5", "time": [0.0, 10.0],
                          "fc_obs": np.nan, "fc_pred": [1.0, 1.2], "state_pattern": "T_5:modified"})
    pd.concat([traj.assign(state_pattern=np.nan), extra]).to_csv(run / "model_trajectories.csv", index=False)
    built = build_tables(run)
    t = built.tables["trajectories"]
    assert set(t.loc[t["state_pattern"].notna(), "role"]) == {"unobserved"}
    assert "unobserved" not in set(t.loc[(t["psite"] == "T_5") & t["state_pattern"].isna(), "role"])


# ---- the runner's State series (sim.trajectory, run.export) -----------------------------------------------------------
def _methylation_index():
    from phoskintime.networkmodel.model import mechanism as M
    from phoskintime.networkmodel.model.network import Index

    mech = M.load(M.MODELS_DIR / "examples" / "methylation_chain.toml")
    kin = pd.DataFrame({"protein": ["H3", "H3"], "psite": ["K_4", "K_9"], "kinase": ["KMT", "KMT"]})
    return Index(kin, forms=mech.forms)


def test_the_state_series_are_the_objective_s_predictions():
    from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from phoskintime.networkmodel.sim.trajectory import measure_state_series

    idx = _methylation_index()
    rows = pd.DataFrame([("H3", "K_4", t, fc, st) for t, fc, st in
                         [(0.0, 1.0, ""), (10.0, 1.7, ""), (0.0, 1.0, "me2"), (10.0, 1.4, "me2"), (30.0, 0.8, "me2"),
                          (30.0, 0.8, "K_9:me3"), (10.0, 1.1, "K_4:me1+K_9:modified")]],
                        columns=["protein", "psite", "time", "fc", "state"])
    Y = np.random.default_rng(3).uniform(0.05, 1.0, size=(GRID.size, idx.state_dim))
    out = measure_state_series(Y, idx, GRID, rows, baseline_times={"phospho": 0.0})
    ld = prepare_fast_loss_data(idx, None, None, rows, GRID)
    ld["pho_base_idx"] = 0
    pred = predict_observables(Y, ld, SimpleNamespace(fit_phospho=True, fit_protein=False, fit_mrna=False))["phospho"][0]
    state = rows["state"].ne("").to_numpy()
    assert np.array_equal(out["fc_pred"].to_numpy(), pred[state])  # the objective's own arithmetic, bit for bit
    assert list(out["state_pattern"]) == ["K_4:me2"] * 3 + ["K_9:me3", "K_4:me1+K_9:modified"]
    assert list(out["fc_obs"]) == list(rows.loc[state, "fc"])


def test_the_trajectory_file_gains_the_state_series_after_unchanged_marginals():
    from phoskintime.networkmodel.run.export import trajectory_table

    obs_p = pd.DataFrame({"protein": ["A", "A"], "time": [0.0, 5.0], "fc": [1.0, 1.2]})
    pred_p = pd.DataFrame({"protein": ["A", "A"], "time": [0.0, 5.0], "pred_fc": [1.0, 1.1]})
    obs_ph = pd.DataFrame({"protein": ["A", "A"], "psite": ["S_1", "S_1"], "time": [0.0, 5.0], "fc": [1.0, 1.5]})
    pred_ph = pd.DataFrame({"protein": ["A", "A"], "psite": ["S_1", "S_1"], "time": [0.0, 5.0], "pred_fc": [1.0, 1.4]})
    empty = pd.DataFrame(columns=["protein", "time", "fc"])
    base = trajectory_table(obs_p, empty, obs_ph, pred_p, empty.rename(columns={"fc": "pred_fc"}), pred_ph)
    assert list(base.columns) == ["type", "protein", "psite", "time", "fc_obs", "fc_pred"]
    none = trajectory_table(obs_p, empty, obs_ph, pred_p, empty.rename(columns={"fc": "pred_fc"}), pred_ph,
                            state_series=pd.DataFrame(columns=["protein", "psite", "state_pattern", "time", "fc_obs",
                                                               "fc_pred"]))
    pd.testing.assert_frame_equal(base, none)
    st = pd.DataFrame({"protein": "A", "psite": "S_1", "state_pattern": "S_1:modified", "time": [5.0, 0.0],
                       "fc_obs": [1.3, 1.0], "fc_pred": [1.25, 1.0]})
    full = trajectory_table(obs_p, empty, obs_ph, pred_p, empty.rename(columns={"fc": "pred_fc"}), pred_ph,
                            state_series=st)
    pd.testing.assert_frame_equal(full.iloc[: len(base)].drop(columns=["state_pattern"]), base.reset_index(drop=True))
    tail = full.iloc[len(base):]
    assert list(tail["time"]) == [0.0, 5.0] and set(tail["state_pattern"]) == {"S_1:modified"}


def test_without_state_rows_nothing_is_simulated():
    from phoskintime.networkmodel.sim.trajectory import simulate_state_series

    rows = pd.DataFrame({"protein": ["A"], "psite": ["S_1"], "time": [0.0], "fc": [1.0]})
    assert simulate_state_series(None, None, rows, [0.0], [0.0], [0.0]).empty
    assert simulate_state_series(None, None, rows.assign(state=""), [0.0], [0.0], [0.0]).empty


def test_examples_are_copied_unchanged(tmp_path):
    """The bundle writer reads the run folder only."""
    folder, _ = _unfitted(tmp_path)
    before = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    make_bundle(folder, tmp_path / "g.pkt")
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before
    shutil.rmtree(tmp_path / "g.pkt")
