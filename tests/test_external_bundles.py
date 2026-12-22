"""S7 (GitHub issue #79): the readers for the KinOpt/TFOpt **run bundles**, beside the workbook readers.

PhosKinTime reads a bundle only as data (CLAUDE.md hard rule 3: the tools are external). A bundle carries both its
result workbook and the tables derived from it, so the two readings of one bundle must agree -- that is what these
tests check, on a synthetic bundle of the published shape here and on the real bundles in ``data/`` when a checkout
has them (they hold unpublished data and are never committed).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from phoskintime.common.external_results import (
    KINOPT_BUNDLE,
    TFOPT_BUNDLE,
    ExternalResultsError,
    ExternalResultsMissing,
    bundle_contract_for,
    read_external_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
REAL = {"KinOpt": ROOT / "data" / "run.kinopt.zip", "TFOpt": ROOT / "data" / "tfopt_v0.2.0_reference.tfopt.zip"}


@pytest.fixture(autouse=True)
def _quiet_logger(monkeypatch):
    import phoskintime.networkmodel.data.io as io_mod

    monkeypatch.setattr(io_mod, "logger", logging.getLogger("test_external_bundles"))


# --------------------------------------------------------------------------------------------------------------------
# a synthetic bundle of the published shape (one root folder, manifest.json, tables/, arrays/, provenance/)
# --------------------------------------------------------------------------------------------------------------------
def _tables(tool: str) -> dict[str, pd.DataFrame]:
    """The α and β tables of a small bundle: two edges of one site (two kinases) or of one target (two TFs), a
    regulator-level β row per regulator (``component`` null) and one site-level row."""
    if tool == "KinOpt":
        return {
            "edge_weights": pd.DataFrame({"protein": ["A", "A"], "psite": ["S_1", "S_1"], "kinase": ["K1", "K2"],
                                          "alpha": [0.75, 0.25]}),
            "regulator_weights": pd.DataFrame({"kinase": ["K1", "K2", "K1"], "component": [None, None, "T_3"],
                                               "beta": [0.4, 1.0, 0.6]}),
        }
    return {
        "edge_weights": pd.DataFrame({"mrna": ["A", "A"], "tf": ["T1", "T2"], "alpha": [0.6, 0.4]}),
        "regulator_weights": pd.DataFrame({"tf": ["T1", "T2", "T1"], "component": [None, None, "S_9"],
                                           "beta": [-0.5, 1.0, 1.5], "source": ["protein", "mrna", "site"]}),
    }


def _workbook_bytes(tool: str, tables: dict[str, pd.DataFrame]) -> bytes:
    """The result workbook of the same run: the same α and β in the sheets of the file contract."""
    ew, rw = tables["edge_weights"], tables["regulator_weights"]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        if tool == "KinOpt":
            ew.rename(columns={"protein": "Gene", "psite": "Psite", "kinase": "Kinase", "alpha": "Alpha"}).to_excel(
                w, sheet_name="Alpha Values", index=False)
            rw.rename(columns={"kinase": "Kinase", "component": "Psite", "beta": "Beta"}).to_excel(
                w, sheet_name="Beta Values", index=False)
            pd.DataFrame({"Gene": ["A"], "Psite": ["S_1"]}).to_excel(w, sheet_name="Estimated", index=False)
        else:
            ew.rename(columns={"mrna": "mRNA", "tf": "TF", "alpha": "Value"}).to_excel(
                w, sheet_name="Alpha Values", index=False)
            rw.rename(columns={"tf": "TF", "component": "PSite", "beta": "Value", "source": "Source"}).to_excel(
                w, sheet_name="Beta Values", index=False)
            pd.DataFrame({"mRNA": ["A"]}).to_excel(w, sheet_name="Estimated", index=False)
    return buf.getvalue()


def _bundle(folder: Path, tool: str, *, break_hash: bool = False, schema: str = "1.0",
            drop: str | None = None, drop_column: str | None = None) -> Path:
    """Write a bundle of the published shape and return its path."""
    contract = KINOPT_BUNDLE if tool == "KinOpt" else TFOPT_BUNDLE
    root = "run.kinopt" if tool == "KinOpt" else "run.tfopt"
    tables = _tables(tool)
    if drop_column:
        tables["edge_weights"] = tables["edge_weights"].drop(columns=[drop_column])
    members: dict[str, bytes] = {}
    for name, df in tables.items():
        if drop == name:
            continue
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        members[f"tables/{name}.parquet"] = buf.getvalue()
    members[f"provenance/{Path(contract.workbook).name}"] = _workbook_bytes(tool, tables)
    buf = io.BytesIO()
    np.save(buf, np.zeros((2, 3)))
    members["arrays/multistart_params.npy"] = buf.getvalue()
    manifest = {
        "bundle_schema": schema,
        "bundle_id": f"{tool.lower()}-0123456789abcdef",
        "created_utc": "2026-11-30T14:56:03Z",
        "producer": {f"{tool.lower()}_version": "9.9.9", "git_commit": "0" * 40, "doi": "10.5281/zenodo.0000000"},
        "model": {"model_id": "test"},
        "config": {"results_dir": "results"},
        "selected_start": 7,
        "parameter_order_sha256": "f" * 64,
        "inputs": [{"name": "input1", "sha256": "a" * 64, "bytes": 10, "path": "provenance/inputs/input1.csv",
                    "copied": True}],
        "files": [{"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                   "kind": "table" if rel.startswith("tables/") else "provenance"}
                  for rel, data in members.items()],
        "missing": [], "skipped": [], "warnings": [],
    }
    if break_hash:
        manifest["files"][0]["sha256"] = "b" * 64
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"run{contract.suffix}"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{root}/manifest.json", json.dumps(manifest))
        for rel, data in members.items():
            zf.writestr(f"{root}/{rel}", data)
    return path


# --------------------------------------------------------------------------------------------------------------------
# the contract-level reader
# --------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tool", ["KinOpt", "TFOpt"])
def test_read_external_bundle_reads_the_tables_and_the_manifest(tmp_path, tool):
    contract = KINOPT_BUNDLE if tool == "KinOpt" else TFOPT_BUNDLE
    res = read_external_bundle(_bundle(tmp_path, tool), contract)
    assert res.tool == tool and res.root.startswith("run.")
    assert sorted(res.tables) == ["edge_weights", "regulator_weights"]
    assert res.version == "9.9.9" and res.doi == "10.5281/zenodo.0000000"
    assert len(res.sha256) == 64 and sorted(res.verified) == sorted(res.tables and
                                                                    [f"tables/{t}.parquet" for t in res.tables])
    assert [i["name"] for i in res.input_files()] == ["input1"]
    prov = res.provenance(role="unit test")
    assert prov["status"] == "loaded" and prov["form"] == "bundle"
    assert prov["metadata"]["bundle_id"] == res.manifest["bundle_id"]
    assert prov["metadata"]["selected_start"] == 7


def test_bundle_contract_is_chosen_by_the_suffix(tmp_path):
    assert bundle_contract_for("run.kinopt.zip") is KINOPT_BUNDLE
    assert bundle_contract_for("x/y/REF.TFOPT.ZIP") is TFOPT_BUNDLE
    assert bundle_contract_for("kinopt_results.xlsx") is None and bundle_contract_for(None) is None


def test_a_bundle_whose_member_hash_differs_is_refused(tmp_path):
    with pytest.raises(ExternalResultsError, match="SHA-256"):
        read_external_bundle(_bundle(tmp_path, "KinOpt", break_hash=True), KINOPT_BUNDLE)


def test_an_unsupported_schema_a_missing_table_and_a_missing_column_are_refused(tmp_path):
    with pytest.raises(ExternalResultsError, match="bundle_schema"):
        read_external_bundle(_bundle(tmp_path / "a", "KinOpt", schema="2.0"), KINOPT_BUNDLE)
    with pytest.raises(ExternalResultsError, match="missing"):
        read_external_bundle(_bundle(tmp_path / "b", "KinOpt", drop="regulator_weights"), KINOPT_BUNDLE)
    with pytest.raises(ExternalResultsError, match="missing required column"):
        read_external_bundle(_bundle(tmp_path / "c", "KinOpt", drop_column="alpha"), KINOPT_BUNDLE)


def test_a_missing_or_unreadable_bundle_is_named(tmp_path):
    with pytest.raises(ExternalResultsMissing, match="run bundle not found"):
        read_external_bundle(tmp_path / "nope.kinopt.zip", KINOPT_BUNDLE)
    plain = tmp_path / "plain.kinopt.zip"
    plain.write_text("not a zip", encoding="utf-8")
    with pytest.raises(ExternalResultsError, match="not a zip"):
        read_external_bundle(plain, KINOPT_BUNDLE)
    with pytest.raises(KeyError):
        read_external_bundle(_bundle(tmp_path, "KinOpt"), KINOPT_BUNDLE, ("no_such_table",))


# --------------------------------------------------------------------------------------------------------------------
# the two readings of one bundle agree
# --------------------------------------------------------------------------------------------------------------------
def _read_both(path, tool, folder):
    """(α, β) of a bundle read from its tables, and of the workbook it carries."""
    import phoskintime.networkmodel.data.io as io_mod

    contract = KINOPT_BUNDLE if tool == "KinOpt" else TFOPT_BUNDLE
    workbook = read_external_bundle(path, contract).extract_workbook(folder)
    if tool == "KinOpt":
        return (io_mod.read_kinopt(path, None, {}), io_mod.read_kinopt(str(workbook), None, {}),
                ["protein", "psite", "kinase"])
    return io_mod.read_tfopt(path, {}), io_mod.read_tfopt(str(workbook), {}), ["target", "tf"]


@pytest.mark.parametrize("tool", ["KinOpt", "TFOpt"])
def test_the_bundle_and_its_workbook_give_the_same_weights(tmp_path, tool):
    """The real check: α and β read from the bundle's tables equal those read from the workbook in the same
    bundle, so the bundle reader can stand in for the workbook reader."""
    (alpha_b, beta_b), (alpha_w, beta_w), keys = _read_both(_bundle(tmp_path, tool), tool, tmp_path / "wb")
    pd.testing.assert_frame_equal(alpha_b[keys + ["alpha"]].sort_values(keys).reset_index(drop=True),
                                  alpha_w[keys + ["alpha"]].sort_values(keys).reset_index(drop=True),
                                  check_exact=True)
    assert beta_b == beta_w


@pytest.mark.parametrize("tool", ["KinOpt", "TFOpt"])
@pytest.mark.skipif(not all(p.is_file() for p in REAL.values()),
                    reason="the real KinOpt/TFOpt bundles (data/, unpublished) are not in this checkout")
def test_the_real_bundles_agree_with_their_workbooks(tmp_path, tool):
    """The same, on the bundles of a real KinOpt and TFOpt run (counts only, no values)."""
    (alpha_b, beta_b), (alpha_w, beta_w), keys = _read_both(REAL[tool], tool, tmp_path / "wb")
    pd.testing.assert_frame_equal(alpha_b[keys + ["alpha"]].sort_values(keys).reset_index(drop=True),
                                  alpha_w[keys + ["alpha"]].sort_values(keys).reset_index(drop=True),
                                  check_exact=True)
    assert beta_b == beta_w and len(beta_b) > 0 and len(alpha_b) > 0


@pytest.mark.skipif(not REAL["KinOpt"].is_file(),
                    reason="the real KinOpt bundle (data/, unpublished) is not in this checkout")
def test_the_real_bundle_carries_what_the_contract_expects():
    """Nothing in the published bundles contradicts the contract of phoskintime/common/external_results.py."""
    res = read_external_bundle(REAL["KinOpt"], KINOPT_BUNDLE)
    assert str(res.manifest["bundle_schema"]).startswith("1.")
    assert res.version and res.manifest["bundle_id"].startswith("kopt-")
    assert {"input1", "input2"} <= {i["name"] for i in res.input_files()}
    assert len(res.verified) == 2  # both tables checked against the manifest's SHA-256
    # the regulator-level β rows are the ones without a component, as the workbook's are the rows without a Psite
    rw = res.tables["regulator_weights"]
    assert rw["component"].isna().any() and rw["component"].notna().any()


# --------------------------------------------------------------------------------------------------------------------
# a bundle as a networkmodel input
# --------------------------------------------------------------------------------------------------------------------
def test_load_data_accepts_bundles_as_the_kinopt_and_tfopt_inputs(tmp_path):
    """``kinopt`` / ``tfopt`` may name a run bundle instead of a workbook; the tables and the provenance say which
    form was read."""
    import phoskintime.networkmodel.data.io as io_mod

    kin = tmp_path / "kin.csv"
    pd.DataFrame({"GeneID": ["A"], "Psite": ["S_1"], "Kinase": ["{K1, K2}"]}).to_csv(kin, index=False)
    tf = tmp_path / "tf.csv"
    pd.DataFrame({"Source": ["T1", "T2"], "Target": ["A", "A"]}).to_csv(tf, index=False)
    ms = tmp_path / "ms.csv"
    pd.DataFrame({"GeneID": ["A", "A", "K1", "K2"], "Psite": ["", "S_1", "", ""], "0": [2.0] * 4,
                  "1": [3.0] * 4}).to_csv(ms, index=False)
    rna = tmp_path / "rna.csv"
    pd.DataFrame({"GeneID": ["A"], "0": [1.0], "1": [2.0]}).to_csv(rna, index=False)
    args = SimpleNamespace(kinase_net=str(kin), tf_net=str(tf), ms=str(ms), rna=str(rna),
                           kinopt=str(_bundle(tmp_path / "kb", "KinOpt")),
                           tfopt=str(_bundle(tmp_path / "tb", "TFOpt")),
                           scaling_method="raw", time_points_protein=np.array([0.0, 1.0]), time_unit="min",
                           time_points_rna=np.array([0.0, 1.0]), missing_alpha_policy="one")
    df_kin, df_tf, *_rest, kin_beta, tf_beta = io_mod.load_data(args)
    assert sorted(zip(df_kin["kinase"], df_kin["alpha"])) == [("K1", 0.75), ("K2", 0.25)]
    assert sorted(zip(df_tf["tf"], df_tf["alpha"])) == [("T1", 0.6), ("T2", 0.4)]
    assert kin_beta == {"K1": 0.4, "K2": 1.0} and tf_beta == {"T1": -0.5, "T2": 1.0}
    assert [p["form"] for p in io_mod.EXTERNAL_RESULTS_PROVENANCE] == ["bundle", "bundle"]
    assert io_mod.INPUT_REPORT["kinopt"]["tool_version"] == "9.9.9"
    assert io_mod.INPUT_REPORT["tfopt"]["bundle_schema"] == "1.0"
    # and the manifest of such a dataset records the bundle, with the tool's version from the bundle's producer
    manifest = io_mod.LAST_DATASET.manifest()
    assert manifest["files"]["kinopt"]["adapter"] == "kinopt_bundle"
    assert manifest["files"]["tfopt"]["adapter"] == "tfopt_bundle"
    assert manifest["tools"]["KinOpt"]["version"] == "9.9.9"


def test_validate_inputs_reads_a_run_bundle_as_the_run_does(tmp_path):
    """study check / phoskintime validate read kinopt / tfopt as a workbook only, so every run bundle was INVALID
    ("could not be read as an Excel workbook"; found by TFOpt's end-to-end test, 2026-12-22). A bundle is now
    validated as the run reads it; a bundle with a broken member is still an error."""
    import re

    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "project", n_starts=1, cores=1)
    kb, tb = _bundle(tmp_path / "kb", "KinOpt"), _bundle(tmp_path / "tb", "TFOpt")
    text = conf.read_text()
    text = re.sub(r'(?m)^kinopt\s*=.*$', f'kinopt = "{kb}"', text, count=1)
    text = re.sub(r'(?m)^tfopt\s*=.*$', f'tfopt = "{tb}"', text, count=1)
    conf.write_text(text)
    rep = api.validate_inputs(conf)
    assert not [e for e in rep.errors if "Excel workbook" in str(e) or str(e).startswith(("kinopt:", "tfopt:"))]
    broken = _bundle(tmp_path / "bad", "KinOpt", break_hash=True)
    conf.write_text(re.sub(r'(?m)^kinopt\s*=.*$', f'kinopt = "{broken}"', text, count=1))
    rep = api.validate_inputs(conf)
    assert any(str(e).startswith("kinopt:") and "SHA-256" in str(e) for e in rep.errors), rep.errors


def test_known_issues_source_has_no_commit_outside_git(monkeypatch):
    """TFOpt's end-to-end test (2026-12-22): from a source export without git the bundle was INVALID, because
    known_issues_source.commit was null and the schema wants a string. The key is now left out (it is optional)."""
    from phoskintime.common import results
    from phoskintime.common.bundle.build import known_issues

    monkeypatch.setattr(results, "git_commit", lambda *a, **k: None)
    _, src = known_issues(ROOT)
    assert src is not None and "commit" not in src and len(src["sha256"]) == 64


def test_a_run_refuses_a_kinopt_bundle_that_fits_other_kinase_edges(tmp_path):
    """Owner decision 2026-12-22, through the engine: the example project with a KinOpt run bundle whose
    kinase_data drops an edge the run keeps is INVALID; allow_network_mismatch = true takes it, recorded; a bundle
    that drops the run's own edges matches."""
    import re

    from phoskintime.networkmodel.run import api
    from phoskintime.study.ids import from_engine

    def bundle(dropped, name):
        b = _bundle(tmp_path / name, "KinOpt")
        with zipfile.ZipFile(b) as z:
            members = {n: z.read(n) for n in z.namelist()}
        man = json.loads(members["run.kinopt/manifest.json"])
        man["kinase_data"] = {"fallback": "drop", "dropped_edges": [
            {"source_id": k, "target_id": from_engine(p, s)} for p, s, k in dropped]}
        members["run.kinopt/manifest.json"] = json.dumps(man).encode()
        with zipfile.ZipFile(b, "w") as z:
            for n, v in members.items():
                z.writestr(n, v)
        return b

    conf = api.write_example(tmp_path / "project", n_starts=1, cores=1)
    base = conf.read_text()

    def use(b, allow=False):
        t = re.sub(r'(?m)^kinopt\s*=.*$', f'kinopt = "{b}"', base, count=1)
        if allow:
            t = re.sub(r"(?m)^\[networkmodel\]\n", "[networkmodel]\nallow_network_mismatch = true\n", t, count=1)
        conf.write_text(t)
        return api.validate_inputs(conf)

    kept = _tables("KinOpt")["edge_weights"].iloc[0]  # an edge KinOpt fitted, and the run keeps
    other = [(str(kept["protein"]), str(kept["psite"]), str(kept["kinase"]))]
    rep = use(bundle(other, "x"))
    assert not rep.ok and any("fit different kinase edges" in str(e) for e in rep.errors), rep.errors
    rep = use(bundle(other, "y"), allow=True)
    assert rep.ok, rep.errors
    rec = rep.counts.get("kinopt_kinase_fallback") or {}
    assert rec.get("status") == "mismatch_allowed" and len(rec["only_kinopt"]) == 1, rec
    own = [tuple(e) for e in rec["only_phoskintime"]]  # the run's own dropped edges on KinOpt's sites
    rep = use(bundle(own, "z"))
    assert rep.ok and (rep.counts.get("kinopt_kinase_fallback") or {}).get("status") == "match", rep.errors
