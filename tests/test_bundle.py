"""Run bundles (phoskintime/common/bundle): writer, checker, contract copies, CLI (contracts/phoskintime/1.2; 1.0 and 1.1 still checked)."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from phoskintime.common.bundle import BUNDLE_SCHEMA, BundleError, check_bundle, load_contract, make_bundle  # noqa: E402
from phoskintime.common.bundle.synthetic import write_synthetic_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a" * 40


def _tree_hash(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture()
def run(tmp_path):
    return write_synthetic_run(tmp_path / "run", git_commit=COMMIT)


def _read(bundle: Path, name: str) -> bytes:
    if bundle.is_file():
        with zipfile.ZipFile(bundle) as zf:
            return zf.read(f"{bundle.name[:-4]}/{name}")
    return (bundle / name).read_bytes()


@pytest.mark.parametrize("as_zip", [False, True])
def test_round_trip_is_valid(run, tmp_path, as_zip):
    out = tmp_path / ("b.pkt.zip" if as_zip else "b.pkt")
    path = make_bundle(run, out, zip=as_zip)
    res = check_bundle(path)
    assert res.ok, res.errors
    m = res.manifest
    assert m["bundle_schema"] == BUNDLE_SCHEMA and m["workflows"] == ["networkmodel"]
    assert m["producer"]["git_commit"] == COMMIT
    tables = {f["table"] for f in m["files"] if f["kind"] == "table"}
    assert {"trajectories", "parameters", "state_index", "metrics", "multistart", "profile_likelihood",
            "kinase_activity", "matrix_labels"} <= tables
    declared = {x["artifact"] for x in m["missing"] + m["skipped"]}
    assert tables | declared >= set(load_contract()["tables"])  # every contract table present or declared
    assert "embeddings" in declared


def test_zip_entries_are_under_the_bundle_folder(run, tmp_path):
    path = make_bundle(run, tmp_path / "net.pkt.zip", zip=True)
    with zipfile.ZipFile(path) as zf:
        assert all(n.startswith("net.pkt/") for n in zf.namelist())
        assert "net.pkt/manifest.json" in zf.namelist()


def test_run_folder_is_not_modified(run, tmp_path):
    before = _tree_hash(run)
    make_bundle(run, tmp_path / "b.pkt")
    assert _tree_hash(run) == before


def test_existing_output_is_refused(run, tmp_path):
    make_bundle(run, tmp_path / "b.pkt")
    with pytest.raises(BundleError, match="exists"):
        make_bundle(run, tmp_path / "b.pkt")


def test_a_run_without_a_git_commit_or_a_fingerprint_cannot_be_bundled(run, tmp_path):
    meta = json.loads((run / "metadata.json").read_text())
    meta["code"]["git_commit"] = None
    meta["git_commit"] = None
    meta["code"]["code_fingerprint"] = None
    (run / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(BundleError, match="neither a git commit nor a code fingerprint"):
        make_bundle(run, tmp_path / "b.pkt")


def test_missing_observation_is_null_not_zero(run, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = make_bundle(run, tmp_path / "b.pkt")
    traj = pq.read_table(pa.BufferReader(_read(path, "tables/trajectories.parquet")), use_threads=False)
    obs = traj.column("value_obs").to_pylist()
    assert None in obs and 0.0 not in obs
    assert str(traj.schema.field("time").type) == "double"
    ka = pq.read_table(pa.BufferReader(_read(path, "tables/kinase_activity.parquet")), use_threads=False)
    assert set(ka.column("representation").to_pylist()) == {"rhs_pchip"}


def test_order_hashes_match_the_tables(run, tmp_path):
    path = make_bundle(run, tmp_path / "b.pkt")
    m = json.loads((path / "manifest.json").read_text())
    params = [p["name"] for p in m["parameters"]]
    assert hashlib.sha256("\n".join(params).encode()).hexdigest() == m["parameter_order_sha256"]
    assert m["config_sha256"] == hashlib.sha256((path / "provenance/config_resolved.yaml").read_bytes()).hexdigest()


def test_tampered_unlisted_and_missing_files_are_errors(run, tmp_path):
    path = make_bundle(run, tmp_path / "b.pkt")
    (path / "tables" / "metrics.parquet").write_bytes(b"x")
    (path / "extra.txt").write_text("x")
    (path / "provenance" / "command.txt").unlink()
    errors = " | ".join(check_bundle(path).errors)
    assert "metrics.parquet: sha256 does not match" in errors
    assert "extra.txt: file is not listed" in errors
    assert "command.txt: listed in the manifest but missing" in errors


def test_an_absent_table_must_be_declared_missing(run, tmp_path):
    path = make_bundle(run, tmp_path / "b.pkt")
    m = json.loads((path / "manifest.json").read_text())
    m["missing"] = [x for x in m["missing"] if x["artifact"] != "embeddings"]
    (path / "manifest.json").write_text(json.dumps(m))
    res = check_bundle(path)
    assert not res.ok and any("table embeddings is neither present nor declared missing" in e for e in res.errors)


def test_schema_violations_are_reported(run, tmp_path):
    path = make_bundle(run, tmp_path / "b.pkt")
    m = json.loads((path / "manifest.json").read_text())
    m["workflows"] = ["protwise"]
    m["producer"]["git_commit"] = "not-a-commit"
    (path / "manifest.json").write_text(json.dumps(m))
    errors = " | ".join(check_bundle(path).errors)
    assert "workflows[0]" in errors and "git_commit" in errors


def test_published_contract_copies_are_identical_and_docs_in_sync():
    for version in ("1.0", "1.1", BUNDLE_SCHEMA, "1.4"):  # the earlier versions stay published, unchanged
        src = ROOT / "phoskintime" / "common" / "bundle" / "contract" / version
        for name in ("manifest.schema.json", "tables.json"):
            assert (ROOT / "contracts" / "phoskintime" / version / name).read_bytes() == (src / name).read_bytes()
        assert (ROOT / "phoskintime" / "common" / "bundle" / "schema" / f"manifest-{version}.schema.json"
                ).read_bytes() == (src / "manifest.schema.json").read_bytes()
    from tools.build_contract import targets
    for path, content in targets().items():
        assert path.read_text(encoding="utf-8") == content, f"{path} is out of date: run pixi run build-contract"


def test_cli_create_verify_inspect(run, tmp_path):
    from typer.testing import CliRunner

    import phoskintime.config.cli as cli

    runner = CliRunner()
    out = tmp_path / "c.pkt.zip"
    res = runner.invoke(cli.app, ["bundle", "create", str(run), "--zip", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert runner.invoke(cli.app, ["bundle", "verify", str(out)]).exit_code == 0
    res = runner.invoke(cli.app, ["bundle", "inspect", str(out)])
    assert res.exit_code == 0 and "trajectories" in res.output and "embeddings" in res.output
    bad = tmp_path / "bad.pkt"
    make_bundle(run, bad)
    (bad / "extra.txt").write_text("x")
    assert runner.invoke(cli.app, ["bundle", "verify", str(bad)]).exit_code == 1


def test_synthetic_fixtures_command(tmp_path):
    from typer.testing import CliRunner

    import phoskintime.config.cli as cli

    res = CliRunner().invoke(cli.app, ["bundle", "create", "--synthetic-fixtures", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
    for name in ("network.pkt", "network.pkt.zip"):
        r = check_bundle(tmp_path / name)
        assert r.ok, r.errors
        assert any(w.get("code") == "synthetic" for w in r.manifest["warnings"])


def test_sensitivity_and_steady_state_tables(run, tmp_path):
    from phoskintime.common.bundle import build_tables

    built = build_tables(run)
    sens = built.tables["sensitivity"]
    assert set(sens["output"]) == {"total_signal"} and sens["protein"].isna().all()
    assert list(sens.columns[:4]) == ["workflow", "protein", "output", "parameter"]
    ss = built.tables["steady_state"]
    assert set(ss["state"]) == {"R", "P_unphos", "P_phos", "P_total"} and set(ss["time"]) == {20160.0}
    assert ss["dydt_abs"].isna().all()


def test_steady_state_without_time_is_declared_missing(run):
    import pandas as pd

    from phoskintime.common.bundle import build_tables

    p = run / "steady_state_summary" / "steady_state_protein_summary.csv"
    pd.read_csv(p).drop(columns=["time"]).to_csv(p, index=False)
    (run / "sensitivity_indices.csv").unlink()
    built = build_tables(run)
    reasons = {m["artifact"]: m["reason"] for m in built.missing}
    assert "time column" in reasons["steady_state"] and "not run" in reasons["sensitivity"]


def test_the_1_1_columns_and_the_check_of_1_0_bundles(run, tmp_path):
    """Contract 1.1: identifiability columns of parameters and profile_likelihood; a 1.0 bundle is still checked
    against the published 1.0 contract."""
    import json

    new, old = load_contract("1.1"), load_contract("1.0")

    def cols(contract, table):
        return {x["name"] for x in contract["tables"][table]["columns"]}

    assert {"identifiability_label", "profile_lower", "profile_upper"} <= cols(new, "parameters") - cols(old, "parameters")
    assert {"side", "convergence_status", "threshold"} <= cols(new, "profile_likelihood") - cols(old, "profile_likelihood")
    out = make_bundle(run, tmp_path / "b.pkt")
    assert check_bundle(out).ok
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["bundle_schema"] = "1.0"  # the same files, checked as a 1.0 bundle (extra columns are allowed)
    (out / "manifest.json").write_text(json.dumps(manifest))
    assert check_bundle(out).ok, check_bundle(out).errors
