"""phoskintime.common.bundle on the synthetic run folder: what the writer does with incomplete or changed runs, and what the checker
reports for a bundle that breaks the contract."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")

from phoskintime.common.bundle import BundleError, check_bundle, make_bundle  # noqa: E402
from phoskintime.common.bundle.build import build_tables  # noqa: E402
from phoskintime.common.bundle.contract import BundleSource, validate_manifest  # noqa: E402
from phoskintime.common.bundle.synthetic import write_synthetic_run  # noqa: E402


@pytest.fixture(scope="module")
def pristine(tmp_path_factory):
    run = write_synthetic_run(tmp_path_factory.mktemp("cov_fit_bundle") / "run", git_commit="c" * 40)
    return run


@pytest.fixture()
def run(pristine, tmp_path):
    shutil.copytree(pristine, tmp_path / "run")
    return tmp_path / "run"


def _find(run, name):
    return next(run.rglob(name))


def _gone(run, name):
    for p in list(run.rglob(name)):
        p.unlink()


def _declared(built):
    return {m["artifact"] for m in built.missing + built.skipped}


def test_a_run_without_trajectories_is_not_a_finished_run(run):
    moved = _find(run, "model_trajectories.csv")
    (run / "tables").mkdir(exist_ok=True)
    df = pd.read_csv(moved)
    moved.unlink()
    extra = pd.concat([df, df.iloc[:1].assign(type="Mystery")])
    extra.to_csv(run / "tables" / "model_trajectories.csv", index=False)
    built = build_tables(run)
    assert len(built.tables["trajectories"]) == len(df)
    assert [w["code"] for w in built.warnings if w["code"] == "unknown_layer"] and "Mystery" in str(built.warnings)
    _gone(run, "model_trajectories.csv")
    with pytest.raises(BundleError, match="model_trajectories.csv not found"):
        build_tables(run)


def test_absent_artefacts_are_declared_not_invented(run):
    full = build_tables(run)
    gone = {"multistart": "multistart_summary.csv", "profile_likelihood": "profile_likelihood_summary.csv",
            "kinase_activity": "dense_kinase_drive.csv", "matrix_W_site_kinase": "network_W_global.csv",
            "matrix_tf_target_tf": "network_tf_mat.csv", "steady_state": "steady_state_protein_summary.csv",
            "sensitivity": "sensitivity_indices.csv", "posterior_draws": "posterior_samples.csv"}
    for name in gone.values():
        _gone(run, name)
    built = build_tables(run)
    for artefact in gone:
        assert artefact not in built.tables and artefact not in built.arrays and artefact in _declared(built), artefact
    assert set(built.tables) <= set(full.tables)
    out = make_bundle(run, run.parent / "partial.pkt")
    assert check_bundle(out).ok


def test_posterior_draws_need_chains_and_mark_unsampled_parameters(run):
    params = build_tables(run).tables["parameters"]
    names = list(params.loc[params["sample_id"] == "best", "name"])
    post = run / "posterior"
    post.mkdir(exist_ok=True)
    pd.DataFrame({names[0]: [1.0, 2.0]}).to_csv(post / "posterior_samples.csv", index=False)
    built = build_tables(run)
    assert "posterior_draws" not in built.arrays and "no chain column" in str(built.skipped)
    pd.DataFrame({"chain": [0, 0, 1, 1, 1], names[0]: [1.0, 2.0, 3.0, 4.0, 5.0]}).to_csv(
        post / "posterior_samples.csv", index=False)
    built = build_tables(run)
    arr, axes, _unit = built.arrays["posterior_draws"]
    assert arr.shape == (2, 2, len(names)) and axes == ["chain", "draw", "parameter"]
    assert np.array_equal(arr[:, :, 0], [[1.0, 2.0], [3.0, 4.0]]) and np.isnan(arr[:, :, 1:]).all()
    assert any(w["code"] == "posterior_fixed_parameters" for w in built.warnings)


def test_the_writer_refuses_a_run_without_its_provenance(run, tmp_path):
    meta = json.loads((run / "metadata.json").read_text())
    (run / "metadata.json").write_text(json.dumps({**meta, "git_commit": None, "code": {}}))
    with pytest.raises(BundleError, match="neither a git commit nor a code fingerprint"):
        make_bundle(run, tmp_path / "a.pkt")
    (run / "metadata.json").write_text(json.dumps(meta))
    _gone(run, "config_resolved.yaml")
    with pytest.raises(BundleError, match="config_resolved.yaml not found"):
        make_bundle(run, tmp_path / "b.pkt")
    (run / "metadata.json").unlink()
    with pytest.raises(BundleError, match="no metadata.json"):
        make_bundle(run, tmp_path / "c.pkt")


def test_inputs_are_copied_only_if_unchanged_and_small_and_mcmc_summaries_travel(run, tmp_path):
    same, changed, big = tmp_path / "same.csv", tmp_path / "changed.csv", tmp_path / "big.csv"
    for p in (same, changed, big):
        p.write_bytes(b"x" * (2000 if p == big else 10))

    def item(p, data):
        return {"path": str(p), "resolved_path": str(p), "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data)}

    meta = json.loads((run / "metadata.json").read_text())
    meta["inputs"] = [item(same, same.read_bytes()), item(changed, b"before"), item(big, big.read_bytes()),
                      item(tmp_path / "gone.csv", b"g"), {"path": "no-hash"}]
    (run / "metadata.json").write_text(json.dumps(meta))
    job = run / "mcmc" / "A"
    job.mkdir(parents=True)
    for name in ("diagnostics.json", "corner.png", "chain_0_seg0.h5"):
        (job / name).write_text("{}")
    out = make_bundle(run, tmp_path / "net", zip=False, max_input_mb=1000 / 2 ** 20)
    assert out.name == "net"
    res = check_bundle(out)
    assert res.ok, res.errors
    copied = {i["name"]: i["copied"] for i in res.manifest["inputs"]}
    assert copied == {"same.csv": True, "changed.csv": False, "big.csv": False, "gone.csv": False}
    messages = " ".join(w["message"] for w in res.manifest["warnings"])
    assert "changed since the run" in messages and "is larger than" in messages and "is not found" in messages
    assert any("referenced by sha256" in w for w in res.warnings)
    listed = {f["path"] for f in res.manifest["files"]}
    assert {"provenance/mcmc/A/diagnostics.json", "provenance/mcmc/A/corner.png"} <= listed
    assert not any("chain_0" in p for p in listed)
    # a copy that is changed or removed afterwards
    copy = next(i["path"] for i in res.manifest["inputs"] if i["copied"])
    (out / copy).write_bytes(b"other")
    assert any("copy does not match" in e for e in check_bundle(out).errors)
    (out / copy).unlink()
    assert any("copy" in e and "is missing" in e for e in check_bundle(out).errors)


def _rewrite(bundle, edit):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest))


def _replace_table(bundle, name, transform):
    import pyarrow.parquet as pq

    p = bundle / "tables" / f"{name}.parquet"
    table = transform(pq.read_table(p))
    buf = io.BytesIO()
    pq.write_table(table, buf)
    p.write_bytes(buf.getvalue())

    def edit(m):
        for f in m["files"]:
            if f["path"] == f"tables/{name}.parquet":
                f.update(sha256=hashlib.sha256(buf.getvalue()).hexdigest(), bytes=len(buf.getvalue()))

    _rewrite(bundle, edit)


@pytest.fixture(scope="module")
def good(pristine, tmp_path_factory):
    return make_bundle(pristine, tmp_path_factory.mktemp("cov_fit_good") / "g.pkt")


@pytest.fixture()
def bundle(good, tmp_path):
    shutil.copytree(good, tmp_path / "g.pkt")
    return tmp_path / "g.pkt"


def test_the_checker_reports_broken_tables(bundle):
    assert check_bundle(bundle).ok

    def _break(t):
        t = t.drop_columns(["workflow"])
        i = t.column_names.index("grid_value") if "grid_value" in t.column_names else 0
        return t.set_column(i, t.column_names[i], pa.array(["text"] * t.num_rows))

    _replace_table(bundle, "profile_likelihood", _break)
    _replace_table(bundle, "trajectories", lambda t: t.set_column(0, t.column_names[0],
                                                                   pa.nulls(t.num_rows, t.schema.field(0).type)))
    errors = "\n".join(check_bundle(bundle).errors)
    assert "column workflow is missing" in errors and "has dtype string" in errors
    assert "has nulls but is not nullable" in errors


def test_the_checker_reports_order_hashes_sizes_and_unreadable_tables(bundle):
    def edit(m):
        m["parameter_order_sha256"] = "0" * 64
        m["state_order_sha256"] = "0" * 64
        for f in m["files"]:
            if f["path"] == "tables/metrics.parquet":
                f["bytes"] += 1
            if f["path"] == "tables/multistart.parquet":
                f["table"] = "not_in_the_contract"
        m["files"].append({"path": "gone.bin", "sha256": "0" * 64, "bytes": 1, "kind": "provenance"})

    _rewrite(bundle, edit)
    (bundle / "tables" / "kinase_activity.parquet").write_bytes(b"not parquet")
    res = check_bundle(bundle)
    errors = "\n".join(res.errors)
    for text in ("parameter_order_sha256 does not match", "state_order_sha256 does not match", "size",
                 "gone.bin: listed in the manifest but missing", "not a readable Parquet file",
                 "multistart is neither present nor declared missing", "sha256 does not match"):
        assert text in errors, text
    assert any("not in the contract" in w for w in res.warnings)


def test_a_folder_or_archive_without_a_manifest_is_not_a_bundle(tmp_path):
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as z:
        z.writestr("a.txt", "x")
    for target in (tmp_path / "e.zip", tmp_path):
        with pytest.raises(FileNotFoundError, match="not a PhosKinTime run bundle"):
            BundleSource(target)
        res = check_bundle(target)
        assert not res.ok and "not a PhosKinTime run bundle" in res.errors[0]


SCHEMA = {"type": "object", "required": ["kind"], "additionalProperties": False, "$defs": {"n": {"type": "integer",
                                                                                                 "minimum": 2}},
          "properties": {"kind": {"const": "k"}, "mode": {"enum": ["a"]}, "id": {"type": "string", "pattern": "^x",
                                                                                 "minLength": 2},
                         "n": {"$ref": "#/$defs/n"}, "items": {"type": "array", "minItems": 1,
                                                               "items": {"type": ["string", "null"]}}},
          "allOf": [{"if": {"required": ["mode"]}, "then": {"required": ["n"]}}, {"required": ["kind"]}]}


@pytest.mark.parametrize("manifest, expected", [
    ({"kind": "k"}, []),
    ({"kind": "z"}, ["must be 'k'"]),
    ({"kind": "k", "mode": "b", "n": 2}, ["is not one of"]),
    ({"kind": "k", "mode": "a"}, ["missing required field 'n'"]),
    ({"kind": "k", "id": "y"}, ["does not match", "shorter than 2"]),
    ({"kind": "k", "n": 1}, ["1 < 2"]),
    ({"kind": "k", "items": []}, ["fewer than 1 items"]),
    ({"kind": "k", "items": [3]}, ["expected string or null, got int"]),
    ({"kind": "k", "other": 1}, ["unexpected field 'other'"]),
    ([], ["expected object, got list"]),
])
def test_the_manifest_schema_checker(manifest, expected):
    errors = validate_manifest(manifest, SCHEMA)
    assert bool(errors) == bool(expected), errors
    for text in expected:
        assert any(text in e for e in errors), (text, errors)


def test_a_remote_schema_reference_is_not_followed():
    assert "unsupported $ref" in validate_manifest({}, {"$ref": "http://x"})[0]
